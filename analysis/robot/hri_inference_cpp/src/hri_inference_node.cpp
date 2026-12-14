// hri_inference_node.cpp: rclcpp node that runs the HRI inference by calling
// the Python code of hri_inference_backend.py through an embedded interpreter.
//
// WHY IT EXISTS
//   The callback channel is needed. The LTTng tracepoints ros2:callback_start
//   and ros2:callback_end are emitted by the rclcpp executor, in C++. An rclpy
//   node does not produce them: measured on the May data, the Python nodes of
//   the repo have 0 callbacks over 5021 rows, while /move_group, which is C++,
//   has 18.8 million. With the Python node the HRI regime shows only on cpu,
//   rss, threads and ctx; with this one it shows also on cb_count, cb_mean_us,
//   cb_p95_us and cb_p99_us, that is on the channel that is the specifically
//   ROS part of the contribution.
//
//   The inference logic however is NOT rewritten: it lives in
//   robot/hri_inference_backend.py and this node calls it.
//   A single implementation, two nodes, no divergence.
//
// HOW IT WORKS
//   At start-up: Py_Initialize, the backend folder added to sys.path, import of
//   the module, call to create(backend, conv_levels).
//   For every frame admitted by the rate limiter: a memoryview is built on the
//   message buffer (no copy) and engine.infer(buf, h, w, enc) is called.
//   The GIL is taken and released around every call.
//
//   IMPORTANT: the subscription is rclcpp, so the callback tracepoint fires
//   anyway, and its DURATION includes the time spent in Python. It is exactly
//   what we want to measure: cb_mean_us becomes the real cost of the inference
//   per frame.
//
// PARAMETERS (ROS 2, not argv, so it can be launched from a launch file)
//   topic          default /head_front_camera/color/image_raw
//   rate_hz        default 10.0    frames processed per second
//   backend        default "both"  haar | conv | both
//   conv_levels    default 3       raises the cost of the conv backend
//   backend_dir    default ""      folder of hri_inference_backend.py;
//                                  if empty the known paths are searched
//   duration_s     default 0.0     0 = until Ctrl+C
//   log_file       default ""      JSON summary at the end of the run
//
// The node name, the parameter names and the keys of the JSON log keep their
// names; so does the text of the "note" field, which is written to disk.
//
// EXAMPLE
//   ros2 run hri_inference_cpp hri_inference_node --ros-args \
//     -p backend_dir:=/path/to/repo/robot \
//     -p rate_hz:=10.0 -p backend:=both -p duration_s:=3600.0 \
//     -p log_file:=/tmp/hri_cpp.json

#include <Python.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "std_msgs/msg/string.hpp"

using namespace std::chrono_literals;

namespace
{
/// Paths where hri_inference_backend.py is looked for if backend_dir is empty.
const std::vector<std::string> kBackendCandidates = {
  "robot",
  "../robot",
  "/home/user/repo/robot",
};
}  // namespace

class HriInferenceCpp : public rclcpp::Node
{
public:
  HriInferenceCpp()
  : Node("hri_perception_cpp")
  {
    topic_ = declare_parameter<std::string>("topic", "/head_front_camera/color/image_raw");
    rate_hz_ = declare_parameter<double>("rate_hz", 10.0);
    backend_ = declare_parameter<std::string>("backend", "both");
    conv_levels_ = declare_parameter<int>("conv_levels", 3);
    backend_dir_ = declare_parameter<std::string>("backend_dir", "");
    duration_s_ = declare_parameter<double>("duration_s", 0.0);
    log_file_ = declare_parameter<std::string>("log_file", "");

    min_period_ = 1.0 / std::max(rate_hz_, 0.01);
    t0_ = std::chrono::steady_clock::now();

    if (!init_python()) {
      RCLCPP_FATAL(get_logger(), "Python backend not initialised: exiting");
      throw std::runtime_error("python backend init failed");
    }

    result_pub_ = create_publisher<std_msgs::msg::String>("~/result", 10);
    sub_ = create_subscription<sensor_msgs::msg::Image>(
      topic_, rclcpp::SensorDataQoS(),
      std::bind(&HriInferenceCpp::on_image, this, std::placeholders::_1));
    stats_timer_ = create_wall_timer(10s, std::bind(&HriInferenceCpp::on_stats, this));

    RCLCPP_INFO(
      get_logger(),
      "topic=%s backend=%s(effective %s) rate=%.1fHz conv_levels=%d duration=%.0fs",
      topic_.c_str(), backend_.c_str(), effective_backend_.c_str(),
      rate_hz_, conv_levels_, duration_s_);
  }

  ~HriInferenceCpp() override
  {
    write_log();
    if (Py_IsInitialized()) {
      PyGILState_STATE g = PyGILState_Ensure();
      Py_XDECREF(engine_);
      Py_XDECREF(module_);
      PyGILState_Release(g);
      Py_FinalizeEx();
    }
  }

  bool expired() const
  {
    if (duration_s_ <= 0.0) return false;
    return elapsed() >= duration_s_;
  }

private:
  double elapsed() const
  {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count();
  }

  // -- interpreter bootstrap ---------------------------------------------

  bool init_python()
  {
    Py_InitializeEx(0);  // 0 = do not install the signal handlers: ROS wants them

    std::vector<std::string> dirs;
    if (!backend_dir_.empty()) dirs.push_back(backend_dir_);
    dirs.insert(dirs.end(), kBackendCandidates.begin(), kBackendCandidates.end());

    PyObject * sys_path = PySys_GetObject("path");  // borrowed
    for (const auto & d : dirs) {
      PyObject * s = PyUnicode_FromString(d.c_str());
      PyList_Insert(sys_path, 0, s);
      Py_DECREF(s);
    }

    module_ = PyImport_ImportModule("hri_inference_backend");
    if (!module_) {
      log_python_error("import of hri_inference_backend");
      RCLCPP_ERROR(
        get_logger(),
        "module not found. Pass -p backend_dir:=<folder of "
        "hri_inference_backend.py>");
      return false;
    }

    PyObject * create = PyObject_GetAttrString(module_, "create");
    if (!create || !PyCallable_Check(create)) {
      log_python_error("create() not found in the module");
      Py_XDECREF(create);
      return false;
    }
    PyObject * args = Py_BuildValue("(si)", backend_.c_str(), conv_levels_);
    engine_ = PyObject_CallObject(create, args);
    Py_DECREF(args);
    Py_DECREF(create);
    if (!engine_) {
      log_python_error("create() raised an exception");
      return false;
    }

    // The backend can demote haar->conv if the cascade is missing: we record
    // it, because it changes the cost and so the observed regime.
    effective_backend_ = backend_;
    PyObject * stats = PyObject_CallMethod(engine_, "stats", nullptr);
    if (stats) {
      PyObject * be = PyDict_GetItemString(stats, "backend_effective");  // borrowed
      if (be && PyUnicode_Check(be)) effective_backend_ = PyUnicode_AsUTF8(be);
      Py_DECREF(stats);
    } else {
      PyErr_Clear();
    }
    return true;
  }

  void log_python_error(const std::string & what)
  {
    if (!PyErr_Occurred()) {
      RCLCPP_ERROR(get_logger(), "%s: unspecified error", what.c_str());
      return;
    }
    PyObject *type = nullptr, *value = nullptr, *tb = nullptr;
    PyErr_Fetch(&type, &value, &tb);
    PyErr_NormalizeException(&type, &value, &tb);
    std::string msg = "(no message)";
    if (value) {
      PyObject * str = PyObject_Str(value);
      if (str) {
        msg = PyUnicode_AsUTF8(str);
        Py_DECREF(str);
      }
    }
    RCLCPP_ERROR(get_logger(), "%s: %s", what.c_str(), msg.c_str());
    Py_XDECREF(type);
    Py_XDECREF(value);
    Py_XDECREF(tb);
  }

  // -- traced callback -----------------------------------------------------

  void on_image(const sensor_msgs::msg::Image::SharedPtr msg)
  {
    // This function IS the callback of the rclcpp executor: here
    // ros2:callback_start and ros2:callback_end fire, and their difference ends
    // up in cb_mean_us. Everything we do in here is measured.
    frames_seen_++;
    const double now = elapsed();
    if (now - last_proc_ < min_period_) return;  // rate limiter
    last_proc_ = now;

    long found = 0;
    {
      PyGILState_STATE gil = PyGILState_Ensure();
      // memoryview on the message buffer: no copy towards Python.
      PyObject * buf = PyMemoryView_FromMemory(
        reinterpret_cast<char *>(const_cast<uint8_t *>(msg->data.data())),
        static_cast<Py_ssize_t>(msg->data.size()), PyBUF_READ);
      PyObject * res = nullptr;
      if (buf) {
        res = PyObject_CallMethod(
          engine_, "infer", "Oiis", buf,
          static_cast<int>(msg->height), static_cast<int>(msg->width),
          msg->encoding.c_str());
        Py_DECREF(buf);
      }
      if (res) {
        found = PyLong_AsLong(res);
        Py_DECREF(res);
      } else {
        py_errors_++;
        if (py_errors_ <= 3) log_python_error("infer()");
        PyErr_Clear();
      }
      PyGILState_Release(gil);
    }

    frames_processed_++;
    detections_ += (found > 0 ? found : 0);

    std_msgs::msg::String out;
    out.data = "{\"frame\":" + std::to_string(frames_processed_) +
               ",\"found\":" + std::to_string(found) + "}";
    result_pub_->publish(out);
  }

  void on_stats()
  {
    const double el = elapsed();
    const double hz = el > 0 ? frames_processed_ / el : 0.0;
    double med = 0.0;
    {
      PyGILState_STATE gil = PyGILState_Ensure();
      PyObject * s = PyObject_CallMethod(engine_, "stats", nullptr);
      if (s) {
        PyObject * v = PyDict_GetItemString(s, "inference_us_median");  // borrowed
        if (v) med = PyFloat_AsDouble(v);
        Py_DECREF(s);
      } else {
        PyErr_Clear();
      }
      PyGILState_Release(gil);
    }
    RCLCPP_INFO(
      get_logger(), "t=%.0fs seen=%ld processed=%ld (%.1f Hz) median_inference=%.0fus",
      el, frames_seen_, frames_processed_, hz, med);
  }

  void write_log()
  {
    if (log_file_.empty()) return;
    std::string py_stats = "{}";
    if (engine_ && Py_IsInitialized()) {
      PyGILState_STATE gil = PyGILState_Ensure();
      PyObject * s = PyObject_CallMethod(engine_, "stats", nullptr);
      if (s) {
        PyObject * json = PyImport_ImportModule("json");
        if (json) {
          PyObject * dumps = PyObject_CallMethod(json, "dumps", "O", s);
          if (dumps) {
            py_stats = PyUnicode_AsUTF8(dumps);
            Py_DECREF(dumps);
          }
          Py_DECREF(json);
        }
        Py_DECREF(s);
      }
      PyErr_Clear();
      PyGILState_Release(gil);
    }
    std::ofstream f(log_file_);
    if (!f) return;
    const double el = elapsed();
    f << "{\n";
    f << "  \"schema\": \"hri-inference-activity-v1\",\n";
    f << "  \"impl\": \"rclcpp+python_embedded\",\n";
    f << "  \"node_name\": \"" << get_name() << "\",\n";
    f << "  \"pid\": " << getpid() << ",\n";
    f << "  \"topic\": \"" << topic_ << "\",\n";
    f << "  \"duration_s\": " << el << ",\n";
    f << "  \"frames_seen\": " << frames_seen_ << ",\n";
    f << "  \"frames_processed\": " << frames_processed_ << ",\n";
    f << "  \"effective_hz\": " << (el > 0 ? frames_processed_ / el : 0.0) << ",\n";
    f << "  \"detections_total\": " << detections_ << ",\n";
    f << "  \"python_errors\": " << py_errors_ << ",\n";
    f << "  \"backend_stats\": " << py_stats << ",\n";
    f << "  \"note\": \"nodo rclcpp: le callback SONO tracciate da LTTng, "
         "cb_mean_us include il costo dell'inferenza Python\"\n";
    f << "}\n";
    RCLCPP_INFO(get_logger(), "log written to %s", log_file_.c_str());
  }

  std::string topic_, backend_, effective_backend_, backend_dir_, log_file_;
  double rate_hz_ = 10.0, min_period_ = 0.1, duration_s_ = 0.0, last_proc_ = -1e9;
  int conv_levels_ = 3;
  long frames_seen_ = 0, frames_processed_ = 0, detections_ = 0, py_errors_ = 0;
  std::chrono::steady_clock::time_point t0_;

  PyObject * module_ = nullptr;
  PyObject * engine_ = nullptr;

  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr sub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr result_pub_;
  rclcpp::TimerBase::SharedPtr stats_timer_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  int rc = 0;
  try {
    auto node = std::make_shared<HriInferenceCpp>();
    rclcpp::executors::SingleThreadedExecutor exec;
    exec.add_node(node);
    while (rclcpp::ok() && !node->expired()) {
      exec.spin_some(100ms);
    }
    exec.remove_node(node);
  } catch (const std::exception & e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    rc = 1;
  }
  rclcpp::shutdown();
  return rc;
}
