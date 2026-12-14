// degrading_node.cpp: fault injector as an rclcpp NODE (C++).
//
// Why it exists, besides the Python version.
//   degrading_node.py is a real ROS node and is discovered by the collector,
//   but it is rclpy: the LTTng tracepoints ros2:callback_start /
//   ros2:callback_end are emitted by the rclcpp executor (C++), not by rclpy.
//   Measured on the May data: /hri_dialogue_node, /perception_logic,
//   /logger_backend, /task_scheduler, /ipc_bridge, /slow_processor,
//   /hungry_subscriber have 0 callbacks over 5021 rows, while /move_group (C++)
//   has 18.8 million. Consequence: with a Python injector the 8 cb_*/pub_count
//   metrics of the guilty node stay identically at zero, that is half of the
//   Step feature space is blind precisely on the node we care about.
//
//   This node is rclcpp, so its callbacks go through the executor and generate
//   real tracepoints. It unlocks two things that are impossible in Python:
//     - the callback channel of the guilty node (cb_count, cb_mean_us, cb_p95...)
//     - the "slow callback" fault, which by definition lives in there.
//
// Modes (one per observable channel, as in the Python version):
//   mem      progressive leak               -> rss_mb_mean
//   cpu      busy loop on a thread           -> cpu_pct_mean
//   io       writes with fsync               -> io_write_kbs
//   threads  spawn of sleeping threads       -> num_threads_mean
//   ctx      storm of micro-sleeps           -> vol_ctx_per_s
//   cb_slow  callback that slows down        -> cb_mean_us, cb_p95_us, cb_p99_us
//   corr_qos CONTRACT that does not form     -> normal pub_count, cb_count of
//            the downstream dummy node DOWN: BEST_EFFORT offered against RELIABLE
//            requested, and it is the middleware that certifies the bite
//   corr_coda single-slot queue                -> received/expected below 0.5
//   corr_relay relays what it receives          -> brick of the three-node chain
//   corr     CORRELATION ANOMALY             -> the pair (cb_mean_us, cb_p95_us)
//            changes the shape of the distribution without changing its
//            level: both metrics stay INSIDE the Step band, only their
//            combination becomes impossible. It is the only fault a univariate
//            detector cannot see by construction, and it serves to show that
//            Broken Correlation catches what Step cannot.
//   ramp     CPU ramp at +X%/min             -> cpu_pct_mean, SLOWLY
//   satura_cpu / satura_mem  the MACHINE towards near saturation, with the
//            load inside this process (satura_regolatore.hpp)
//            -> cpu_pct_mean or rss_mb_mean
//            of the dummy node, global_cpu_pct or global_ram_avail_mb, and the
//            latencies of the other nodes
//
// The ramp mode is the creep case: no window is ever out of band (+2%/min with
// 10 s windows is +0.33% per window), so neither Step nor a per-window Broken
// Correlation sees it. It is the experiment that discriminates the Broken
// Correlation / Slow Drift proposals and that was never run.
//
// Same time structure as the Python version: clean baseline of --baseline-s
// seconds (the node exists, publishes and is discovered), then degradation for
// --degrade-s. The JSON log delimits ONLY the degradation, so it stays
// compatible with the labeller and with relabel_from_anomaly_log.py.
//
// Safety: every mode has an explicit ceiling and an abort on low resources.
// The defaults are calibrated for a ROBOT, not for a container: much more
// conservative than those of the Python version.
//
// Two rules that hold for every mode, with no exception.
//
//   EFFECTIVENESS CHECK WITH DEMOTION. An injection that did not bite is not a
//   positive: the process exits 3 and the log says why. Exiting 0 without
//   having bitten hands build_dataset a window labelled positive and empty
//   inside, which is the most silent way of dirtying a campaign. The log
//   always carries meccanismo, meccanismo_effettivo, ripiego and efficacia,
//   besides start_ns/end_ns.
//
//   OSCILLATING BASES. If a channel sits at zero during the clean part and
//   switches on at the label, its mere PRESENCE reveals the label: the model
//   learns that and not the fault. For mem, io and cb_slow the channel has a
//   non-null base that oscillates (triangular sweep) in ALL the phases,
//   including the clean tail; the fault is the increase, never the switch-on.
//
// The JSON keys of the log, the mode names and the command-line options are an
// interface (read by the injector, build_dataset and run_block.sh) and keep
// their names, as do the identifiers of this file.

#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <algorithm>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <random>
#include <thread>
#include <vector>

#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/int64.hpp"

#include "satura_regolatore.hpp"

using namespace std::chrono_literals;

namespace
{

std::atomic<bool> g_stop{false};

void signal_handler(int) { g_stop.store(true); }

int64_t now_ns()
{
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
           std::chrono::system_clock::now().time_since_epoch())
    .count();
}

/// MemAvailable in MB from /proc/meminfo. -1 if unreadable.
double free_ram_mb()
{
  std::ifstream f("/proc/meminfo");
  std::string key;
  long value = 0;
  std::string unit;
  while (f >> key >> value >> unit) {
    if (key == "MemAvailable:") return static_cast<double>(value) / 1024.0;
  }
  return -1.0;
}

/// Free space in MB on the filesystem that contains `path`. -1 if unknown.
double free_disk_mb(const std::string & path)
{
  std::string cmd = "df -Pm " + path + " 2>/dev/null | tail -1 | awk '{print $4}'";
  FILE * p = popen(cmd.c_str(), "r");
  if (!p) return -1.0;
  char buf[64] = {0};
  double mb = -1.0;
  if (fgets(buf, sizeof(buf), p)) mb = atof(buf);
  pclose(p);
  return mb;
}

}  // namespace

class DegradingNode : public rclcpp::Node
{
public:
  // Queue depth for all the topics of the dummy node: it must exceed corr_n_max,
  // otherwise the node discards its own messages.
  static constexpr int QDEPTH = 400;


  struct Params
  {
    std::string mode = "cpu";
    std::string node_name = "degrading_node";
    double baseline_s = 300.0;
    double degrade_s = 90.0;
    double heartbeat_hz = 5.0;
    // mem
    long target_mb = 300;
    // A double, because the truncation of a long to integer makes the slow
    // drift IMPOSSIBLE: the catalogue asks for 0.025-0.27 MB/min, that is less
    // than 0.005 MB/s, which static_cast<long> sends to zero, and the dummy node
    // would run, allocate no byte and exit 0, so the run would enter the
    // positives without any fault inside. The unallocated fraction
    // accumulates in mem_resto_mb_ until it is worth a whole block.
    double growth_mb_per_s = 10.0;
    double min_free_mb = 1500.0;
    // Allocation grain. 1 MB by default because it is above the glibc mmap
    // threshold: so the block goes back to the system when it is freed, and the
    // oscillating base really makes the RSS go down instead of leaving it at the
    // maximum reached. Below 128 KB the descent would not show.
    long mem_block_kb = 1024;
    // OSCILLATING BASE (anti-oracle rule). Without it, the rss of the dummy node sits
    // still in the clean part and moves only on the label: the mere presence of
    // movement on the channel reveals the onset, and the model learns that
    // instead of the fault. The base does the triangular sweep in ALL the
    // phases; the leak adds to it.
    double mem_base_min_mb = 20.0;
    double mem_base_max_mb = 60.0;
    // io
    // Same defect as the memory, with an aggravating factor: the minimum
    // representable was 1 MB/s, that is twice the peak the catalogue asks for
    // (450 KB/s) and a thousand times the floor (50 KB/s).
    double io_mb_per_s = 5.0;
    double io_total_mb = 200.0;
    std::string io_dir = "/var/tmp";
    double min_disk_mb = 2048.0;
    // OSCILLATING write BASE, 50 +- 20 KB/s as the catalogue asks: the file is
    // open and writes ALREADY in the clean part, so the degradation is the
    // increase of the rate and not the switch-on of the channel. It is also the
    // only way to answer the known debt on io_write (6/6 -> 1/6 with the
    // channel off).
    double io_base_min_kbs = 30.0;
    double io_base_max_kbs = 70.0;
    // The file rewinds when it gets here: the rate is sustained for hours
    // without growing the disk, which is at 93%.
    double io_file_max_mb = 256.0;
    // How the dose rises above the base: step (historical) or ramp following
    // --forma. The disk drift of the catalogue (50 -> 450 KB/s in 90 min) is
    // this one with --io-modo rampa and --io-mb-per-s 0.4.
    std::string io_modo = "gradino";
    // threads
    int n_threads = 50;
    double threads_per_s = 2.0;
    // cb_slow
    double cb_slow_ms = 50.0;
    // OSCILLATING BASE of the callback (anti-oracle rule): in the clean part
    // the callback already costs something, and that something varies. Without
    // it, cb_mean_us sleeps in the baseline and wakes up on the label; and it is
    // also the base the geometric variant multiplies.
    double cb_base_min_ms = 2.0;
    double cb_base_max_ms = 8.0;
    // How the delay grows in degradation:
    //   gradino     sharp jump to cb_slow_ms (historical behaviour)
    //   rampa       from 0 to cb_slow_ms following --forma
    //   geometrica  base*(1+r)^(t/60): the only naturally MULTIPLICATIVE
    //               drift of the catalogue, the one that tests an e-process
    //               with additive increments
    std::string cb_slow_modo = "gradino";
    double cb_slow_rate_per_min = 0.05;
    // Hard ceiling: the delay sits inside the callback and the executor is
    // single-threaded, so beyond a certain point the node stops publishing and
    // the fault becomes a step on pub_count instead of a drift.
    double cb_slow_max_ms = 500.0;
    // corr: CORRELATION anomaly. It changes the SHAPE of the distribution of
    // the callback durations without changing its level, so that cb_mean_us
    // and cb_p95_us BOTH stay inside their Step band while their PAIR becomes
    // impossible. It is the only fault of the catalogue a univariate detector
    // cannot see by construction.
    //   baseline: every corr_period_s a scale s is drawn in
    //             [corr_scale_min, corr_scale_max]; every callback lasts
    //             U[0.75s, 1.25s]. mean and p95 vary TOGETHER -> wide
    //             marginals and a well defined relation p95 ~ 1.22*mean.
    //   degrade : bimodal distribution, corr_slow_frac of the callbacks at
    //             corr_p95_us and the rest at the value that keeps the mean at
    //             corr_mean_us. The marginals do not move, the pair does.
    double corr_scale_min = 18.0;
    double corr_scale_max = 40.0;
    double corr_period_s = 20.0;
    double corr_mean_us = 24.0;
    double corr_p95_us = 48.0;
    double corr_slow_frac = 0.10;
    int corr_msgs_per_tick = 10;
    // corr_* family: the same idea applied to different pairs. The principle
    // is always the same, in two moves.
    //   1) in the baseline a common quantity is made to vary WIDELY (here the
    //      number of messages per tick, n): both metrics of the pair follow
    //      it, so each gets a wide Step band and a tight relation is born
    //      between them.
    //   2) in degradation the two metrics are kept at DIFFERENT points of
    //      their band: taken one at a time each is a value already seen, taken
    //      as a pair it is a combination that does not exist.
    // Only the pair that breaks changes, and with it the boundary between the
    // two data sources the model must be able to cross.
    double corr_n_min = 5.0;        // messages per tick, low end
    double corr_n_max = 15.0;       // high end
    double corr_n_degrade = -1.0;   // <0 = chosen by the mode (see corr_n_deg())
    double corr_cb_us = 20.0;       // callback cost, with jitter: it serves NOT
                                    // to leave cb_mean_us degenerate (MAD = 0)
    double corr_keep_frac = 0.35;   // corr_pub: share republished in degradation
    double corr_work_us = 40.0;     // corr_cpu/corr_thr: CPU per worker cycle
    double corr_work_mult = 2.1;    // corr_cpu/corr_thr: factor in degradation
    double corr_route_frac = 0.42;  // corr_chain: share that reaches the consumer
    // corr_qos: the link does not form because a CONTRACT is missing, not a
    // resource. The second topic (~/keep) stays compatible forever, and it is
    // not a detail: without it, the cb_count of the downstream dummy node would go
    // to EXACT zero, and the exact zero is the indicator of the label.
    int corr_qos_keep_n = 2;        // messages per tick on the compatible topic
    // corr_coda: insufficient queue depth on a real flow.
    int corr_coda_depth_base = 10;  // in the clean part it loses only when n exceeds 10
    int corr_coda_depth_deg = 1;    // in degradation it keeps a single message
    double corr_coda_cb_us = 3000.0;  // added cost: the callback cannot keep up
                                      // with the interarrival, and that is where
                                      // the short queue starts discarding
    std::string coda_in;            // REAL topic to listen to; empty = flow
                                    // generated by us (exact denominator)
    bool coda_ref = false;          // deep reference subscription: bench only,
                                    // it MASKS the drop of cb_count
    // corr_relay: relays what it receives. It is the brick of the three-node
    // chain (A -> B -> C) used to measure the propagation: A degrades, B and C
    // are victims known by construction.
    double corr_relay_frac = 0.42;  // share relayed at the end of the degradation
    std::string relay_in;           // upstream topic; empty = it is the head
    // corr_sink
    std::string sink_in;            // topic to listen to; empty = <name>/work
    bool sink_keep = false;         // also listens to <name>/keep (corr_qos)
    // corr_chain does NOT fork, and that is the default because fork() is
    // broken for tracing: LTTng-UST registers the application when the library
    // is loaded and the child inherits a registration valid for the parent's
    // PID. Measured on the robot: the consumer visible to psutil,
    // 271 windows, ZERO callbacks. As a separate process instead it emits
    // (157 012 callbacks in the following test). --fork-sink brings back the old
    // behaviour, but there is no reason to use it.
    bool no_fork = true;            // corr_chain: the consumer is a process of its own.
                                    // For the dummy nodes, which start it separately with
                                    // --mode corr_sink: see the comment on the
                                    // fork in main().
    // ramp (the creep). The ramp adds to a BASE LOAD THAT VARIES, and the
    // variation is not an embellishment: it is what makes the fault a creep.
    //
    // Step compares every window with median +- k*MAD, with a minimum floor.
    // With a flat baseline the MAD is ~0, the floor dominates
    // (absolute_floor = 5.0 for cpu_pct_mean) and the band is five percentage
    // points wide: at +2%/min it is left in two and a half minutes. Measured on
    // the battery, ramp_fast: Step fires at window 197, that is
    // at 2.7 minutes on a sixty-minute ramp. The sequential level needs 30
    // windows just to activate, so it would ALWAYS come second and there would
    // be no experiment.
    //
    // With the load oscillating between ramp_base_min and ramp_base_max the MAD
    // becomes large, the band widens accordingly, and the ramp stays inside it
    // for much longer: every window taken alone is normal, only the trend over
    // time is not. It is also more realistic, because a real node does not
    // consume a constant amount of CPU.
    //
    //   flat base,       +2.0%/min  -> band  5 points -> Step at  2.7 min
    //   base 5-25%,      +0.5%/min  -> band ~30 points -> Step at ~60 min
    double ramp_pct_per_min = 2.0;
    double ramp_max_pct = 60.0;
    double ramp_base_min = 5.0;     // base load, low end
    double ramp_base_max = 25.0;    // high end; with base_min=base_max the
                                    // baseline goes back to flat as before
    // SHAPE of the drift. It is not an embellishment: each of these shapes is a
    // different question to Slow Drift, and with the linear ramp alone they
    // cannot be asked.
    //   lineare    the usual one
    //   plateau    rises up to forma_frazione, then stays flat. It asks whether
    //              the e-process is a TREND detector or a LEVEL detector in
    //              disguise: if it keeps accumulating on the flat part, the
    //              justification of Slow Drift must be rewritten
    //   triangolo  rises and then goes DOWN again to zero. The wealth of an
    //              e-process does not go back: it attacks Ville's inequality at
    //              the point where it hurts most
    //   scalini    rises in discrete steps: the shape on which Step and Slow
    //              Drift must give DIFFERENT answers
    // The intensity stays between 0 and ramp_max_pct in every shape.
    std::string forma = "lineare";
    double forma_frazione = 0.5;    // where the climb stops (plateau,
                                    // triangolo): fraction of the length
    int n_scalini = 4;              // (scalini) how many steps in all
    // Clean tail after the degradation (anti-oracle protocol).
    // With post_s > 0 the node does NOT exit at the end of the degradation: it
    // goes back to the baseline behaviour and stays alive until it is stopped
    // from outside or this ceiling expires. Reason: if the dummy node dies with the
    // end of the label, the disappearance of its columns is a perfect detector
    // and falsifies any metric. The JSON log is written when the degradation
    // ends, while the process keeps living: the injector waits for it without
    // waiting for the death of the process.
    // Meant for the modes corr* / ramp / cb_slow, which go back clean by
    // themselves; for mem and io the tail frees the memory and closes the file,
    // for threads the sleepers stay (do not use post_s with that mode).
    double post_s = 0.0;
    // satura_cpu / satura_mem: the regulator of satura_regolatore.hpp. The ramp
    // lasts satura_rampa_s; --degrade-s acts as the outer ceiling (ramp + hold
    // + margin) and the degradation ends when the regulator has released.
    // end_ns of the log is the NEAR DEATH, not the release.
    double satura_rampa_s = 1800.0;
    double satura_tetto_cpu = 0.85;
    double satura_pavimento_mem_mb = 4096.0;
    double satura_swap_max_mb = 256.0;
    double satura_temp_max_c = 88.0;
    double satura_tenuta_s = 60.0;
    double satura_media_tetto_cpu_s = 1.0;
    std::string log_file;
    std::string stats_file;
  };

  explicit DegradingNode(const Params & p)
  : Node(p.node_name), p_(p)
  {
    t0_ = now_ns();
    // The step of the oscillating-base channels starts from NOW. Leaving it at
    // zero meant that at the first tick dt was the epoch in seconds (1.8
    // billion) and the io dummy node tried to write tens of terabytes in one go.
    last_base_ns_ = t0_;
    hb_pub_ = create_publisher<std_msgs::msg::Int64>("~/heartbeat", QDEPTH);

    // An internal topic + a subscription: it is what makes the callbacks
    // visible to LTTng. The callback is the point where the cb_slow mode lives,
    // and in the other modes it stays light.
    // In corr_qos the publisher of the work topic is born with a DECLARED
    // profile (RELIABLE) and with the callback on the incompatible QoS events:
    // it is the middleware, not us, that certifies the bite.
    if (p_.mode == "corr_qos") work_pub_ = crea_pub_work(true);
    else work_pub_ = create_publisher<std_msgs::msg::Int64>("~/work", QDEPTH);
    // In corr_chain the producer does NOT listen to its own topic: if it did,
    // the drop of the routed messages would also show in its cb_count and the
    // break would be readable inside a single node. This way instead the only
    // thing that breaks is the ARC between the two nodes, which is the point of
    // the experiment.
    if (p_.mode == "corr_coda") {
      // Here the short queue IS the fault, so the subscription makes it by
      // itself: in the clean part corr_coda_depth_base deep, in degradation 1.
      crea_sub_coda(p_.corr_coda_depth_base);
      if (p_.coda_ref) {
        // Deep reference on the SAME topic, to count how many messages would
        // have arrived. BEST_EFFORT too: with RELIABLE it would apply
        // backpressure to a real publisher, which is another fault and not this
        // one. Bench only: inside the process it adds its callbacks to those of
        // the dummy node and MASKS the drop of cb_count.
        rclcpp::QoS qref{rclcpp::KeepLast(static_cast<size_t>(QDEPTH))};
        qref.best_effort();
        coda_ref_sub_ = create_subscription<std_msgs::msg::Int64>(
          topic_coda(), qref,
          [this](std_msgs::msg::Int64::SharedPtr) {
            coda_ref_.fetch_add(1);
            cb_count_.fetch_add(1);
          });
      }
    } else if (!senza_auto_sub(p_.mode)) {
      // Queue as deep as needed NOT to discard. With the default depth (10) and
      // more than 10 messages per tick the node loses the excess messages,
      // cb_count gets capped and the variation that must carve the Step band
      // disappears: measured, n=14 published and 10 consumed.
      work_sub_ = create_subscription<std_msgs::msg::Int64>(
        "~/work", QDEPTH,
        [this](std_msgs::msg::Int64::SharedPtr msg) { this->on_work(msg); });
    }

    if (p_.mode == "corr_pub") {
      // The output of the node. In the baseline every message received
      // generates one, in degradation only a share: pub_count goes down but
      // stays inside the band the variation of n carved for it.
      out_pub_ = create_publisher<std_msgs::msg::Int64>("~/out", QDEPTH);
    }
    if (p_.mode == "corr_chain") {
      // The consumer is a SEPARATE PROCESS (see the fork in main), not a second
      // node in here. Reason, measured on the archive: out of
      // 171 PIDs hosting more than one node, 104 with non-null counts, there
      // is NOT a single case in which two nodes of the same process both have
      // callbacks or publishes. One takes everything, the others stay at
      // zero, even pairs that really work, like /behavior_server and
      // /global_behavior_server. With the two nodes in a single process, the
      // consumer would have ended at zero and the pair to measure would have
      // disappeared.
      //
      // The diverted traffic goes on a topic nobody listens to, so the
      // producer keeps publishing exactly as much as before.
      alt_pub_ = create_publisher<std_msgs::msg::Int64>("~/spill", QDEPTH);
    }
    if (p_.mode == "corr_qos") {
      // The topic that stays compatible for the whole run. It serves one thing
      // only, and an important one: the cb_count of the downstream dummy node must
      // GO DOWN, not go to zero. An exact zero is an indicator function of the
      // label, that is an oracle, and would make the type unusable.
      rclcpp::QoS qkeep{rclcpp::KeepLast(static_cast<size_t>(QDEPTH))};
      qkeep.best_effort();
      keep_pub_ = create_publisher<std_msgs::msg::Int64>("~/keep", qkeep);
    }
    if (p_.mode == "corr_relay" && !p_.relay_in.empty()) {
      // Relay in the middle of the chain: everything it publishes comes from
      // upstream. The upstream topic is passed by whoever launches the chain.
      relay_sub_ = create_subscription<std_msgs::msg::Int64>(
        p_.relay_in, QDEPTH,
        [this](std_msgs::msg::Int64::SharedPtr msg) { this->on_work(msg); });
    }
    if (p_.mode == "corr_relay") {
      // The head of the chain too keeps its pub_count constant: what it does
      // not route ends up on a topic nobody listens to, exactly as in
      // corr_chain. What breaks is the ARC, not the producer.
      alt_pub_ = create_publisher<std_msgs::msg::Int64>("~/spill", QDEPTH);
    }
    // The oscillating-base channels must already be on here, that is BEFORE
    // the baseline: it is the whole point of the anti-oracle rule.
    if (p_.mode == "io") open_io();
    if (p_.mode == "mem") step_mem_base();
    if (p_.mode == "corr_cpu") start_corr_worker();
    // The ramp thread starts at once: during the baseline it produces the
    // variable load, in degradation the drift adds to it.
    // satura_*: the same base as the ramp (5-25% of a core, triangular sweep)
    // in all the phases. It is the signature of the clean /creep_probe that
    // runs in the head baseline: without it, before the onset the dummy node would
    // sit at zero and would be a different dummy node from the reference one.
    if (p_.mode == "ramp" || is_satura()) start_ramp();
    if (!p_.stats_file.empty()) {
      stats_file_ = std::fopen(p_.stats_file.c_str(), "w");
      if (stats_file_) {
        std::fprintf(stats_file_, "t_rel,dt_s,pub_count,cb_count,sink_cb_count,degrade,cb_mean_us,cb_p95_us\n");
        stats_last_ns_ = t0_;
      }
    }

    const auto period = std::chrono::duration<double>(1.0 / p_.heartbeat_hz);
    timer_ = create_wall_timer(
      std::chrono::duration_cast<std::chrono::nanoseconds>(period),
      [this]() { this->on_tick(); });

    RCLCPP_INFO(
      get_logger(), "mode=%s baseline=%.0fs degrade=%.0fs -> degradation from t=%.0fs",
      p_.mode.c_str(), p_.baseline_s, p_.degrade_s, p_.baseline_s);
  }

  ~DegradingNode() override { cleanup(); }

  void write_log()
  {
    // The effectiveness verdict must exist also when we get here by expiry and
    // not from the end of the degradation: it is the field that says whether
    // the run is a positive or a sham control.
    valuta_efficacia();
    if (p_.log_file.empty()) return;
    if (p_.degrade_s <= 0.0) {
      RCLCPP_INFO(get_logger(),
                  "clean dummy node (--degrade-s 0): no anomaly_log to write");
      return;
    }
    std::ofstream f(p_.log_file);
    if (!f) {
      RCLCPP_ERROR(get_logger(), "cannot write %s", p_.log_file.c_str());
      return;
    }
    // Schema identical to degrading_node.py: start_ns/end_ns delimit ONLY the
    // degradation, so relabel_from_anomaly_log.py works unchanged.
    f << "{\n  \"anomalies\": [\n    {\n";
    f << "      \"anomaly_type\": \"degrading_node_cpp_" << p_.mode << "\",\n";
    f << "      \"process_name\": \"" << p_.node_name << "\",\n";
    f << "      \"pid\": " << getpid() << ",\n";
    f << "      \"start_ns\": " << degrade_start_ns_ << ",\n";
    // satura: the label ends at NEAR DEATH; the release is kept separately.
    const int64_t fine_ns = (is_satura() && satura_esito_.quasi_morte_ns)
      ? satura_esito_.quasi_morte_ns : degrade_end_ns_;
    f << "      \"end_ns\": " << fine_ns << ",\n";
    if (is_satura()) {
      f << "      \"rilascio_ns\": " << degrade_end_ns_ << ",\n";
      f << "      \"saturazione\": " << satura::esito_json(satura_par_, satura_esito_) << ",\n";
    }
    // EXACT GROUND TRUTH: what was really done, with which mechanism, with
    // which fallback if the first one was not available, and whether it bit.
    // The census found five values in all inside
    // meccanismo_effettivo over forty-four faults: without these fields the
    // dataset cannot tell a fault from a fallback.
    f << "      \"meccanismo\": \"" << p_.mode << "\",\n";
    f << "      \"meccanismo_effettivo\": \"" << meccanismo_effettivo_ << "\",\n";
    f << "      \"ripiego\": \"" << ripiego_ << "\",\n";
    f << "      \"efficacia\": \"" << (non_morso_ ? "non_morde" : "morde") << "\",\n";
    f << "      \"motivo_non_morso\": \"" << motivo_non_morso_ << "\",\n";
    f << "      \"forma\": \"" << p_.forma << "\",\n";
    f << "      \"forma_frazione\": " << p_.forma_frazione << ",\n";
    f << "      \"n_scalini\": " << p_.n_scalini << ",\n";
    f << "      \"cb_slow_modo\": \"" << p_.cb_slow_modo << "\",\n";
    f << "      \"io_modo\": \"" << p_.io_modo << "\",\n";
    f << "      \"io_dose_mb\": " << io_deg_mb_ << ",\n";
    f << "      \"cb_media_base_ms\": " << cb_media_base_ms_ << ",\n";
    f << "      \"cb_media_degrado_ms\": " << cb_media_deg_ms_ << ",\n";
    f << "      \"coda_rapporto_ricevuti_su_attesi\": " << coda_rapporto_ << ",\n";
    f << "      \"qos_eventi_incompatibili\": " << qos_eventi_.load() << ",\n";
    f << "      \"qos_sottoscrittori_prima\": " << qos_sub_prima_ << ",\n";
    f << "      \"qos_sottoscrittori_dopo\": " << qos_sub_dopo_ << ",\n";
    f << "      \"relay_scartati\": " << scartati_deg_ << ",\n";
    f << "      \"deriva_max_pct\": " << deriva_max_vista_ << ",\n";
    f << "      \"degrade_s\": " << p_.degrade_s << ",\n";
    f << "      \"baseline_s\": " << p_.baseline_s << ",\n";
    f << "      \"peak_mb_allocated\": " << allocated_mb_ << ",\n";
    f << "      \"peak_io_written_mb\": " << io_written_mb_ << ",\n";
    f << "      \"peak_threads_spawned\": " << spawned_ << ",\n";
    f << "      \"final_duty_pct\": " << current_duty_pct_ << ",\n";
    f << "      \"callbacks_executed\": " << cb_count_.load() << ",\n";
    f << "      \"sink_callbacks\": " << sink_count_.load() << ",\n";
    f << "      \"aborted_low_ram\": " << (aborted_ram_ ? "true" : "false") << ",\n";
    f << "      \"aborted_low_disk\": " << (aborted_disk_ ? "true" : "false") << "\n";
    f << "    }\n  ]\n}\n";
    RCLCPP_INFO(get_logger(), "log written to %s", p_.log_file.c_str());
  }

  bool finished() const { return phase_ == Phase::DONE; }
  // CONSTRAINT 2 OF THE PROTOCOL: an aborted injection is not a positive.
  // Before this fix aborted_ram_/aborted_disk_ ended up only in the json and
  // the process exited 0, so build_dataset counted the run among the faults
  // to detect instead of demoting it to a sham control.
  bool aborted() const { return aborted_ram_ || aborted_disk_; }
  // Same constraint, second half: an injection that did not BITE is not a
  // positive. The caller must make the process exit with 3.
  bool ha_morso() const { return !non_morso_; }
  const std::string & motivo() const { return motivo_non_morso_; }

private:
  enum class Phase { BASELINE, DEGRADE, TAIL, DONE };

  std::mt19937 rng_{12345};
  std::uniform_real_distribution<double> uni_{0.0, 1.0};
  double corr_scale_ = 24.0;
  double corr_last_ = -1e9;
  double corr_n_ = 10.0;

  // Active wait: below ~50 us the granularity of sleep_for is too coarse and
  // the distribution would come out distorted. The CPU cost is negligible (at
  // 100 Hz and 24 us it is 0.24% of a core) and it must stay so: if it moved
  // cpu_pct_mean the anomaly would become marginally visible, which is
  // exactly what we do NOT want.
  // Every call to publish() emits an rclcpp_publish event, which is what the
  // collector derives pub_count from. Going through here, the internal counter
  // and the dataset column measure the same thing by construction.
  void pub(const rclcpp::Publisher<std_msgs::msg::Int64>::SharedPtr & p,
           const std_msgs::msg::Int64 & m)
  {
    p->publish(m);
    pub_count_.fetch_add(1);
  }

  // Counts per 10 s window, the same the collector aggregates. It serves to
  // validate the design of the anomaly where the tracing stack is not there.
  void step_stats()
  {
    if (!stats_file_) return;
    const int64_t t = now_ns();
    if (t - stats_last_ns_ < 10'000'000'000LL) return;
    const double dt = (t - stats_last_ns_) / 1e9;
    stats_last_ns_ = t;
    const long p1 = pub_count_.load(), c1 = cb_count_.load(), s1 = sink_count_.load();
    // Mean and 95th percentile of the callback durations of the window: they
    // are the two columns the corr anomaly must move in discordant ways.
    double mean_us = 0.0, p95_us = 0.0;
    if (!durate_.empty()) {
      std::sort(durate_.begin(), durate_.end());
      double acc = 0.0;
      for (float v : durate_) acc += v;
      mean_us = acc / durate_.size();
      p95_us = durate_[static_cast<size_t>(0.95 * (durate_.size() - 1))];
      durate_.clear();
    }
    std::fprintf(stats_file_, "%.1f,%.2f,%ld,%ld,%ld,%d,%.3f,%.3f\n",
                 (t - t0_) / 1e9, dt, p1 - stats_pub_, c1 - stats_cb_,
                 s1 - stats_sink_, phase_ == Phase::DEGRADE ? 1 : 0,
                 mean_us, p95_us);
    std::fflush(stats_file_);
    stats_pub_ = p1; stats_cb_ = c1; stats_sink_ = s1;
  }

  static void busy_wait_us(double us)
  {
    if (us <= 0.0) return;
    const auto t0 = std::chrono::steady_clock::now();
    const auto d = std::chrono::nanoseconds(static_cast<long>(us * 1000.0));
    while (std::chrono::steady_clock::now() - t0 < d) { /* spin */ }
  }

  double draw_corr_us()
  {
    if (phase_ == Phase::DEGRADE) {
      // bimodal: the slow fraction ends above the 95th percentile and sets
      // cb_p95_us, the fast one keeps the mean at the wanted value
      const double f = p_.corr_slow_frac;
      const double fast = (p_.corr_mean_us - f * p_.corr_p95_us) / (1.0 - f);
      if (uni_(rng_) < f) { corr_lente_deg_.fetch_add(1); return p_.corr_p95_us; }
      return fast;
    }
    // baseline: a scale that varies slowly, mean and p95 move together
    return corr_scale_ * (0.75 + 0.5 * uni_(rng_));
  }

  static bool is_corr(const std::string & m)
  {
    return m.rfind("corr", 0) == 0;
  }

  // Where n is kept during the degradation. Every mode chooses the point of the
  // band that breaks the pair while leaving both marginals plausible.
  double corr_n_deg() const
  {
    if (p_.corr_n_degrade >= 0.0) return p_.corr_n_degrade;
    const double lo = p_.corr_n_min, hi = p_.corr_n_max, w = hi - lo;
    if (p_.mode == "corr_chain") return lo + 0.85 * w;  // publishes a lot...
    if (p_.mode == "corr_cpu") return lo + 0.15 * w;    // ...consumes little
    if (p_.mode == "corr_thr") return lo + 0.85 * w;    // many threads, still
    return lo + 0.50 * w;                               // pub/ctx: stays in the middle
  }

  double corr_n_now() const
  {
    return (phase_ == Phase::DEGRADE) ? corr_n_deg() : corr_n_;
  }

  // The worker that produces CPU load and voluntary switches. It lives outside
  // the callback on purpose: if the cost were inside, it would move cb_mean_us
  // and the fault would become visible to a univariate detector.
  // corr_thr: a POOL of threads. In the baseline its size varies and every
  // thread always works at the same pace, so the CPU is proportional to the
  // number of threads. In degradation the threads stay many but almost stop
  // working: it is the pool that LEAKS workers, which is the real fault -
  // std::async without join, a group of callbacks that creates one per
  // request, a pool that resizes up and never down. The threads are there, they
  // do nothing, and the CPU stays at that of a small pool.
  //
  // It replaces the attempt on vol_ctx_per_s, which does not work: measured on
  // That column sits at 18600/s and is dominated by the wait of the
  // rclcpp executor, not by the worker. It stayed flat while the CPU varied, so
  // in the baseline no relation to break was born (negative slope, residual at
  // 6% of the scale, break at only 3.9 deviations).
  void step_corr_threads()
  {
    const int voluti = static_cast<int>(std::lround(corr_n_now()));
    thr_work_us_.store(p_.corr_work_us /
                       (phase_ == Phase::DEGRADE ? p_.corr_work_mult : 1.0));
    if (phase_ == Phase::DEGRADE) thr_work_deg_us_ = thr_work_us_.load();
    else thr_work_base_us_ = thr_work_us_.load();
    if (voluti == pool_target_.load()) return;
    pool_target_.store(voluti);
    while (static_cast<int>(pool_.size()) < voluti) {
      const int idx = static_cast<int>(pool_.size());
      pool_.emplace_back([this, idx]() {
        while (!busy_stop_.load() && idx < pool_target_.load()) {
          busy_wait_us(thr_work_us_.load());
          std::this_thread::sleep_for(std::chrono::microseconds(400));
        }
      });
    }
    while (static_cast<int>(pool_.size()) > voluti) {
      if (pool_.back().joinable()) pool_.back().join();
      pool_.pop_back();
    }
  }

  void start_corr_worker()
  {
    busy_ = std::thread([this]() {
      const double dt_tick = 1.0 / p_.heartbeat_hz;
      while (!busy_stop_.load()) {
        const bool deg = (phase_ == Phase::DEGRADE);
        // corr_cpu : n goes down, the work per cycle goes up -> high CPU, low cb
        // corr_ctx : the cycles go down, the work per cycle goes up -> high CPU,
        //            low vol_ctx. n stays in the middle, so cb_count does not
        //            move at all and the break is all psutil-on-psutil.
        const double cycles = deg ? (p_.corr_n_min + 0.15 *
                                     (p_.corr_n_max - p_.corr_n_min))
                                  : corr_n_;   // corr_cpu only
        const double w = p_.corr_work_us * (deg ? p_.corr_work_mult : 1.0);
        for (int i = 0; i < static_cast<int>(cycles) && !busy_stop_.load(); ++i) {
          busy_wait_us(w);
          if (deg) { corr_us_deg_.fetch_add(static_cast<long>(w)); corr_cicli_deg_.fetch_add(1); }
          else     { corr_us_base_.fetch_add(static_cast<long>(w)); corr_cicli_base_.fetch_add(1); }
          // The sleep is what produces the VOLUNTARY switch: it is the gesture
          // of the thread yielding the processor. Removing it would be the other
          // half of the fault, but it would make vol_ctx_per_s null and so out
          // of band: here it thins out, it does not disappear.
          std::this_thread::sleep_for(std::chrono::microseconds(60));
        }
        std::this_thread::sleep_for(
          std::chrono::microseconds(static_cast<long>(dt_tick * 1e6 * 0.2)));
      }
    });
  }

  void on_work(const std_msgs::msg::Int64::SharedPtr & msg)
  {
    cb_count_.fetch_add(1);
    if (p_.mode == "corr") {
      const double us = draw_corr_us();
      if (stats_file_) durate_.push_back(static_cast<float>(us));
      busy_wait_us(us);
      return;
    }
    if (is_corr(p_.mode)) {
      // Light cost with jitter: it keeps cb_mean_us away from the degenerate
      // case (with MAD = 0 the Step band collapses on the absolute floor and any
      // deviation makes Step fire, which here is exactly what we do not want).
      busy_wait_us(p_.corr_cb_us * (0.75 + 0.5 * uni_(rng_)));
      if (p_.mode == "corr_pub") {
        const double q = (phase_ == Phase::DEGRADE) ? p_.corr_keep_frac : 1.0;
        if (uni_(rng_) < q) pub(out_pub_, *msg);
        else if (phase_ == Phase::DEGRADE) corr_pub_scartati_deg_.fetch_add(1);
      }
      if (p_.mode == "corr_coda") {
        // The message ARRIVED: this is the numerator of the bite. In
        // degradation the callback costs more than the interarrival, and that
        // is where a single-slot queue starts throwing away.
        if (phase_ == Phase::DEGRADE) {
          cb_work_deg_.fetch_add(1);
          busy_wait_us(p_.corr_coda_cb_us);
        } else {
          cb_work_base_.fetch_add(1);
        }
      }
      if (p_.mode == "corr_relay") {
        // Partial relay: in degradation the share goes down following --forma,
        // so the three nodes of the chain do NOT cross the same 10 s window and
        // the order of propagation exists in the data. With a step they would
        // be simultaneous and there would be nothing to attribute.
        const double q = quota_relay();
        if (uni_(rng_) < q) {
          pub(work_pub_, *msg);
        } else if (phase_ == Phase::DEGRADE) {
          ++scartati_deg_;
          if (alt_pub_) pub(alt_pub_, *msg);   // pub_count unchanged
        }
      }
      return;
    }
    if (p_.mode == "cb_slow") {
      // The fault lives INSIDE the callback: it is what the executor measures
      // and what ends up in cb_mean_us / cb_p95_us / cb_p99_us. In rclpy this
      // fault is literally not measurable.
      //
      // The base is NOT zero and NOT constant even in the clean part: without
      // it, the channel sleeps in the baseline and switches on at the onset,
      // and then the mere presence of the delay reveals the label. The
      // degradation adds to (or multiplies, in the geometric variant) a base
      // that already oscillates.
      const double ms = std::max(0.0, std::min(p_.cb_slow_max_ms,
                                 cb_base_ms_.load() + cb_extra_ms_.load()));
      if (phase_ == Phase::DEGRADE) { cb_ms_deg_ += ms; ++cb_n_deg_; }
      else { cb_ms_base_ += ms; ++cb_n_base_; }
      if (stats_file_) durate_.push_back(static_cast<float>(ms * 1000.0));
      if (ms > 0.0) {
        std::this_thread::sleep_for(
          std::chrono::microseconds(static_cast<long>(ms * 1000.0)));
      }
    }
  }

  void on_tick()
  {
    const double elapsed = (now_ns() - t0_) / 1e9;
    // Time step of the OSCILLATING-BASE channels. A separate one from
    // last_step_ns_ is needed because those must be moved in all the phases,
    // not only in degradation, while last_step_ns_ is born at the start of the
    // degradation.
    const int64_t t_ora = now_ns();
    // Capped at two seconds: if the tick lagged behind (CPU starvation, a
    // scheduler pause) the dummy node must skip the backlog, not recover it all at
    // once in a burst that would itself be a fault different from the
    // declared one.
    const double dt_base =
      std::min(2.0, std::max(0.0, (t_ora - last_base_ns_) / 1e9));
    last_base_ns_ = t_ora;
    const double in_deg = (phase_ == Phase::DEGRADE)
      ? (t_ora - degrade_start_ns_) / 1e9 : 0.0;

    // Subscribers attached to the downstream arc DURING the degradation
    // (corr_chain). With nobody listening there is no arc to break, and routing
    // elsewhere is not a fault: scartati_deg_ alone counts the DECISION to
    // route even when nobody listens.
    // The GRAPH is queried and not the publisher: get_subscription_count() does
    // not see the subscriber of another process. And the MAXIMUM seen is kept,
    // because the discovery can arrive a few instants after the onset.
    if (p_.mode == "corr_chain" && phase_ == Phase::DEGRADE && work_pub_) {
      const long n = static_cast<long>(
        count_subscribers(work_pub_->get_topic_name()));
      if (n > chain_sub_prima_) chain_sub_prima_ = n;
    }

    std_msgs::msg::Int64 hb;
    hb.data = static_cast<int64_t>(elapsed * 1000);
    pub(hb_pub_, hb);
    // The timer is itself a traced callback: it must be counted as such,
    // otherwise cb_count here does not match what LTTng reports.
    cb_count_.fetch_add(1);
    // The timer callback is itself traced: with ONE work per tick the measured
    // distribution would be half that of the timer. We publish n of them so
    // that the work callback dominates and the shape we inject survives the
    // aggregation.
    int n_work = 1;
    if (p_.mode == "corr") n_work = p_.corr_msgs_per_tick;
    else if (is_corr(p_.mode)) n_work = static_cast<int>(std::lround(corr_n_now()));
    // The relay in the middle of the chain generates no traffic of its own: if
    // it did, the flow reaching downstream would be partly its own and the
    // propagation could no longer be read.
    if (p_.mode == "corr_relay" && !p_.relay_in.empty()) n_work = 0;
    // The real flow is published by somebody else: here we only listen.
    if (p_.mode == "corr_coda" && !p_.coda_in.empty()) n_work = 0;

    if (p_.mode == "corr_chain" ||
        (p_.mode == "corr_relay" && p_.relay_in.empty())) {
      // The producer always publishes n messages: its pub_count does not know
      // that something is wrong. Only WHERE they end up changes.
      const double route = (p_.mode == "corr_chain")
        ? ((phase_ == Phase::DEGRADE) ? p_.corr_route_frac : 1.0)
        : quota_relay();
      for (int i = 0; i < n_work; ++i) {
        if (uni_(rng_) < route) {
          pub(work_pub_, hb);
        } else {
          pub(alt_pub_, hb);
          if (phase_ == Phase::DEGRADE) ++scartati_deg_;
        }
      }
    } else {
      for (int i = 0; i < n_work; ++i) pub(work_pub_, hb);
      // Denominator of the corr_coda bite: how many we really sent. With
      // --coda-in the flow belongs to somebody else and this stays at zero, and
      // then the criterion becomes the ratio of the rates (see
      // valuta_efficacia).
      if (p_.mode == "corr_coda") {
        if (phase_ == Phase::DEGRADE) pub_work_deg_.fetch_add(n_work);
        else pub_work_base_.fetch_add(n_work);
      }
    }
    if (p_.mode == "corr_qos" && keep_pub_) {
      // The channel that never breaks. See the comment at its creation: it
      // exists so that the cb_count of the downstream dummy node does not reach zero.
      for (int i = 0; i < p_.corr_qos_keep_n; ++i) pub(keep_pub_, hb);
    }
    if (p_.mode == "corr_qos" && phase_ == Phase::DEGRADE && work_pub_) {
      // How many subscribers stay attached: it is the fallback of the
      // effectiveness check when the middleware does not expose the QoS event.
      qos_sub_dopo_ = static_cast<long>(work_pub_->get_subscription_count());
    }

    step_stats();

    // The oscillating-base channels are moved in ALL the phases: in the
    // baseline they are the base, in degradation they are what the fault adds
    // to, in the clean tail they are what remains. If they moved only in
    // degradation, their mere switch-on would say where the label is.
    if (p_.mode == "mem") step_mem_base();
    else if (p_.mode == "io") step_io(dt_base, in_deg);
    else if (p_.mode == "cb_slow") step_cb_slow(in_deg);

    // The TAIL (clean tail after the degradation, --post-s) behaves EXACTLY
    // like the baseline: same variation, same load. The only difference is
    // that from there it never goes back into degradation.
    if (phase_ == Phase::BASELINE || phase_ == Phase::TAIL) {
      // RESTORE. Commit f3f6f25 had
      // removed the lines below by mistake, and the consequences were two, both
      // silent: (1) the oscillating base of corr, corr_*, ramp and corr_thr no
      // longer moved in the baseline nor in the tail, so the creep started from
      // a flat baseline and switched on as a step at the onset (measured
      // on the TIAGo in sim: /creep_probe from 9.8% with deviation 0.64
      // to 24.6% in the first degradation window, and the same step in block
      // 16 of the Pro); (2) without the TAIL branch the clean
      // tail never ended and at the first call after "FINE DEGRADO" the dummy node
      // WENT BACK into degradation (log: INIZIO DEGRADO 200 ms
      // after FINE DEGRADO), that is the "clean tail" labelled as clean was a
      // continuous degradation until the kill.
      if (p_.mode == "corr") step_corr();   // the scale varies HERE, not in degradation
      else if (is_corr(p_.mode)) step_corr_n();
      // The base of the ramp must vary ALREADY in the baseline: it is there
      // that Step computes the MAD, and so the width of the band inside which
      // the drift will then have to hide. Without this line the baseline stays
      // flat, the MAD is ~0, the floor dominates and the band is five points
      // wide: the drift leaves it in two and a half minutes and there is no
      // creep to detect.
      else if (p_.mode == "ramp" || is_satura()) step_ramp(0.0);
      if (p_.mode == "corr_thr") step_corr_threads();
      if (phase_ == Phase::TAIL) {
        if ((now_ns() - degrade_end_ns_) / 1e9 >= p_.post_s) finish();
        return;
      }
      if (elapsed < p_.baseline_s) return;
      // --degrade-s 0 = CLEAN DUMMY NODE: the node exists, publishes and behaves
      // normally, but never degrades. It serves to make the dummy node appear also
      // in the REFERENCE sessions (00_baseline of the block, long session on
      // another power-on). Without it, for protocols P1 and P2 the guilty node
      // would be missing from the reference: no Step band to stay inside of,
      // and the experiment would lose its meaning.
      if (p_.degrade_s <= 0.0) return;
      phase_ = Phase::DEGRADE;
      degrade_start_ns_ = now_ns();
      last_step_ns_ = degrade_start_ns_;
      RCLCPP_WARN(get_logger(), "=== DEGRADATION START (%s) ===", p_.mode.c_str());
      if (p_.mode == "cpu") start_busy();
      if (is_satura()) avvia_satura();
      if (p_.mode == "io") open_io();
      if (p_.mode == "corr_qos") rompi_qos();
      // From here on the queue keeps a single message: under load it loses.
      if (p_.mode == "corr_coda") crea_sub_coda(p_.corr_coda_depth_deg);
      return;
    }

    if (phase_ == Phase::DEGRADE) {
      const double in_degrade = (now_ns() - degrade_start_ns_) / 1e9;
      const bool satura_finita = is_satura() && satura_ && satura_->finito();
      if (in_degrade >= p_.degrade_s || g_stop.load() || satura_finita) {
        if (p_.post_s > 0.0 && !g_stop.load()) entra_in_coda();
        else finish();
        return;
      }
      const double dt = (now_ns() - last_step_ns_) / 1e9;
      last_step_ns_ = now_ns();
      if (p_.mode == "mem") step_mem(dt);
      else if (p_.mode == "threads") step_threads(dt);
      else if (p_.mode == "ctx") step_ctx();
      else if (p_.mode == "ramp") step_ramp(in_degrade);
      else if (is_satura()) step_ramp(0.0);   // only the base: the rest belongs to the regulator
      else if (p_.mode == "corr_thr") step_corr_threads();
    }
  }

  // -- corr: correlation anomaly ------------------------------------------
  void step_corr()
  {
    if (phase_ == Phase::DEGRADE) return;   // in degradation the scale is not needed
    corr_scale_ = p_.corr_scale_min + tri() * (p_.corr_scale_max - p_.corr_scale_min);
  }

  // The number of messages per tick during the baseline. It is the common
  // source of variation: all the metrics of the pair follow it, and from it
  // they take both the wide band and the tight relation the degradation will
  // break.
  void step_corr_n()
  {
    corr_n_ = p_.corr_n_min + tri() * (p_.corr_n_max - p_.corr_n_min);
  }

  // Triangular sweep between 0 and 1, period 2*corr_period_s.
  //
  // It replaces the random draw every corr_period_s. With that, in 180 s of
  // baseline there are 9 draws: if they happen to cluster the MAD is small,
  // the Step band narrows and the degradation point leaves it - measured on
  // Pub_count at 14507 with band [18396, 31604] and Step firing. It
  // was not a defect of the anomaly but of the luck of the sampling, and on the
  // robot it would happen the same. The sweep covers the interval by
  // construction, so the band is always the full range.
  double tri() const
  {
    const double u = std::fmod((now_ns() - t0_) / 1e9 / p_.corr_period_s, 2.0);
    return (u < 1.0) ? u : (2.0 - u);
  }

  // -- shape of the drift --------------------------------------------------
  // NORMALISED profile: 0 at the start of the degradation, 1 at the end-of-ramp
  // value. All four shapes lie in [0, 1] by construction, so the intensity
  // never exceeds the declared maximum, and the "lineare" shape reproduces
  // exactly the historical formula (amplitude*frac equals
  // ramp_pct_per_min * t/60).
  double forma_norm(double in_degrade) const
  {
    if (in_degrade <= 0.0 || p_.degrade_s <= 0.0) return 0.0;
    const double frac = std::min(1.0, in_degrade / p_.degrade_s);
    const double f = std::min(1.0, std::max(0.05, p_.forma_frazione));
    if (p_.forma == "plateau") {
      // Rises up to f, then stops. The flat part must be longer than the memory
      // of the e-process, otherwise the question is not asked.
      return (frac <= f) ? frac : f;
    }
    if (p_.forma == "triangolo") {
      // Rises up to f and goes DOWN again to zero: the wealth of an e-process
      // does not go back, and this is the shape that asks it to.
      if (frac <= f) return frac;
      if (f >= 1.0) return f;
      return f * (1.0 - (frac - f) / (1.0 - f));
    }
    if (p_.forma == "scalini") {
      // Discrete steps of equal height: the first must not leave the Step
      // floor, otherwise Step is measured and not Slow Drift.
      const int n = std::max(1, p_.n_scalini);
      int k = static_cast<int>(std::floor(frac * static_cast<double>(n))) + 1;
      if (k > n) k = n;
      return static_cast<double>(k) / static_cast<double>(n);
    }
    return frac;   // lineare
  }

  // -- new modes: common hooks ---------------------------------------------
  // Modes in which the producer does NOT listen to its own topic. In corr_chain
  // and corr_qos what breaks is the ARC between two nodes: if the producer were
  // also a consumer, the drop would show inside a single node and the pair to
  // measure would disappear. corr_relay makes its subscription by itself on
  // the upstream topic, and if it also listened to its own it would relay the
  // messages forever.
  static bool senza_auto_sub(const std::string & m)
  {
    return m == "corr_chain" || m == "corr_qos" || m == "corr_relay";
  }

  std::string topic_coda() const
  {
    return p_.coda_in.empty() ? std::string("~/work") : p_.coda_in;
  }

  // The publisher of the work topic with a declared profile. The callback on
  // the incompatible QoS events is the best effectiveness check of the
  // catalogue, because it is the middleware and not us that says the link did
  // not form.
  rclcpp::Publisher<std_msgs::msg::Int64>::SharedPtr crea_pub_work(bool affidabile)
  {
    rclcpp::QoS qos{rclcpp::KeepLast(static_cast<size_t>(QDEPTH))};
    if (affidabile) qos.reliable();
    else qos.best_effort();
    rclcpp::PublisherOptions opts;
    opts.event_callbacks.incompatible_qos_callback =
      [this](auto & info) { qos_eventi_.fetch_add(info.total_count_change); };
    try {
      return create_publisher<std_msgs::msg::Int64>("~/work", qos, opts);
    } catch (const std::exception & e) {
      // Not every rmw exposes the event. It falls back on the count of the
      // attached subscribers, which is always there; the fallback must be
      // DECLARED in the log, otherwise in the dataset it cannot be told from the
      // case in which the event arrived.
      ripiego_ = "evento_qos_non_supportato_uso_conteggio_sottoscrittori";
      RCLCPP_WARN(get_logger(),
                  "incompatible_qos event not available (%s): falling back on "
                  "the count of the subscribers", e.what());
      return create_publisher<std_msgs::msg::Int64>("~/work", qos);
    }
  }

  // The contract breaks HERE: the offer goes down to BEST_EFFORT while
  // downstream a RELIABLE request remains. A request stronger than the offer
  // cannot be satisfied, the link does not form and the middleware says so.
  // NOTE: the direction is this one and not the opposite. A RELIABLE publisher
  // with a BEST_EFFORT subscriber is COMPATIBLE by the DDS RxO rule (the offer
  // is stronger than the request), so it would break nothing.
  void rompi_qos()
  {
    qos_sub_prima_ = work_pub_
      ? static_cast<long>(work_pub_->get_subscription_count()) : 0;
    work_pub_ = crea_pub_work(false);
    RCLCPP_WARN(get_logger(),
                "corr_qos: offer brought to BEST_EFFORT, subscribers "
                "attached before=%ld", qos_sub_prima_);
  }

  // The subscription of the queue dummy node: always BEST_EFFORT, depth that
  // changes. BEST_EFFORT is mandatory: with RELIABLE the short queue would
  // apply BACKPRESSURE to the publisher, which is another fault (the source
  // would be degraded) and not this one.
  void crea_sub_coda(int depth)
  {
    rclcpp::QoS qos{rclcpp::KeepLast(static_cast<size_t>(std::max(1, depth)))};
    qos.best_effort();
    work_sub_ = create_subscription<std_msgs::msg::Int64>(
      topic_coda(), qos,
      [this](std_msgs::msg::Int64::SharedPtr msg) { this->on_work(msg); });
  }

  // Share relayed by the chain. In the clean part everything passes; in
  // degradation it goes down to corr_relay_frac following --forma. The descent
  // is gradual on purpose: with a step the three nodes of the chain would cross
  // the same 10 s window and the ORDER of the propagation would not exist in
  // the data, which is exactly what the three-node chain serves to measure.
  double quota_relay() const
  {
    if (phase_ != Phase::DEGRADE || degrade_start_ns_ == 0) return 1.0;
    const double t = (now_ns() - degrade_start_ns_) / 1e9;
    return 1.0 - (1.0 - p_.corr_relay_frac) * forma_norm(t);
  }

  // -- mem ----------------------------------------------------------------
  // A block touched byte by byte: without writing into it the page is not
  // resident and rss_mb_mean does not move by one MB.
  std::vector<char> nuovo_blocco() const
  {
    const size_t n = static_cast<size_t>(std::max(1L, p_.mem_block_kb)) * 1024u;
    return std::vector<char>(n, 1);
  }

  // OSCILLATING BASE of the memory: triangular sweep between mem_base_min_mb
  // and mem_base_max_mb, in all the phases. It is the part of the channel that
  // exists even when there is no fault, and without it rss is an oracle.
  void step_mem_base()
  {
    const double voluti_mb = std::max(0.0, p_.mem_base_min_mb +
      tri() * (p_.mem_base_max_mb - p_.mem_base_min_mb));
    const double blocco_mb =
      static_cast<double>(std::max(1L, p_.mem_block_kb)) / 1024.0;
    const size_t blocchi = static_cast<size_t>(voluti_mb / blocco_mb);
    while (base_mem_.size() < blocchi) base_mem_.push_back(nuovo_blocco());
    while (base_mem_.size() > blocchi) base_mem_.pop_back();
  }

  void step_mem(double dt)
  {
    if (allocated_mb_ >= static_cast<double>(p_.target_mb)) return;
    if (ram_scarsa()) return;   // it has already marked the abort and closed
    // REMAINDER ACCUMULATOR. The fraction of MB that is not enough for a block
    // is not thrown away, it adds to the next step. It is what makes the rates
    // of the catalogue representable (0.025-0.27 MB/min), where the truncation
    // to integer gave zero forever and the run came out clean but labelled
    // positive.
    mem_resto_mb_ += p_.growth_mb_per_s * dt;
    const double blocco_mb =
      static_cast<double>(std::max(1L, p_.mem_block_kb)) / 1024.0;
    while (mem_resto_mb_ >= blocco_mb &&
           allocated_mb_ < static_cast<double>(p_.target_mb)) {
      leak_.push_back(nuovo_blocco());
      mem_resto_mb_ -= blocco_mb;
      allocated_mb_ += blocco_mb;
    }
  }

  // The safety check costs a read of /proc: at 5 Hz for eight hours it is our
  // own noise inside our own metrics. Every 5 s is enough.
  bool ram_scarsa()
  {
    const int64_t t = now_ns();
    if (t - ultimo_check_ram_ns_ < 5'000'000'000LL) return false;
    ultimo_check_ram_ns_ = t;
    const double freem = free_ram_mb();
    if (freem >= 0 && freem < p_.min_free_mb) {
      RCLCPP_ERROR(get_logger(), "ABORT: free RAM %.0f MB < %.0f", freem, p_.min_free_mb);
      aborted_ram_ = true;
      finish();
      return true;
    }
    return false;
  }

  // -- cpu ----------------------------------------------------------------
  // The busy loop also checks the phase: with --post-s the node enters the
  // clean tail instead of exiting, and the load of the degradation must stop
  // by itself.
  void start_busy()
  {
    busy_ = std::thread([this]() {
      volatile double acc = 0.0;
      while (!busy_stop_.load() && phase_ == Phase::DEGRADE) {
        for (int i = 0; i < 100000; ++i) acc += std::sqrt(static_cast<double>(i));
      }
    });
  }

  // -- ramp: the creep ----------------------------------------------------
  // A thread with a growing duty cycle. The CPU of the process rises by
  // ramp_pct_per_min per minute: no single sample is anomalous.
  void start_ramp()
  {
    ramp_thread_ = std::thread([this]() {
      volatile double acc = 0.0;
      const auto slice = 100ms;  // duty-cycle window
      while (!busy_stop_.load()) {
        const double duty = current_duty_pct_.load() / 100.0;
        const auto busy_time =
          std::chrono::duration_cast<std::chrono::microseconds>(slice * duty);
        const auto t_end = std::chrono::steady_clock::now() + busy_time;
        while (std::chrono::steady_clock::now() < t_end && !busy_stop_.load()) {
          for (int i = 0; i < 5000; ++i) acc += std::sqrt(static_cast<double>(i));
        }
        std::this_thread::sleep_for(slice - busy_time);
      }
    });
  }

  void step_ramp(double in_degrade)
  {
    // Base load: deterministic triangular sweep between base_min and base_max,
    // the same the corr_* dummy nodes use. Deterministic and not random because with
    // few draws the MAD is a lottery and the Step band can come out narrow or
    // wide by chance.
    const double base = p_.ramp_base_min +
      tri() * (p_.ramp_base_max - p_.ramp_base_min);

    // The drift ADDS to the base and keeps oscillating: it is the real creep, a
    // load that varies as always but whose centre moves slowly.
    //
    // The end-of-ramp amplitude is the declared slope for the declared length;
    // the SHAPE says how it gets there. With --forma lineare this formula is
    // exactly ramp_pct_per_min * in_degrade/60, that is the usual behaviour.
    const double ampiezza = p_.ramp_pct_per_min * (p_.degrade_s / 60.0);
    const double deriva = std::max(0.0, ampiezza * forma_norm(in_degrade));
    if (deriva > deriva_max_vista_) deriva_max_vista_ = deriva;
    const double pct = std::max(0.0, std::min(p_.ramp_max_pct, base + deriva));
    current_duty_pct_.store(pct);
    if (in_degrade > 0.0 && static_cast<int>(in_degrade) % 60 == 0) {
      RCLCPP_INFO(get_logger(),
                  "ramp[%s]: t=%.0fs base=%.1f%% drift=%.1f%% duty=%.1f%%",
                  p_.forma.c_str(), in_degrade, base, deriva, pct);
    }
  }

  // -- cb_slow -------------------------------------------------------------
  // Updates base and surplus of the callback delay. It sits here and not inside
  // the callback because tri() and the shapes want the time of the tick, and
  // because the callback must stay as far as possible only a wait: it is its
  // DURATION that ends up in the dataset.
  void step_cb_slow(double in_degrade)
  {
    const double base = std::max(0.0, p_.cb_base_min_ms +
      tri() * (p_.cb_base_max_ms - p_.cb_base_min_ms));
    cb_base_ms_.store(base);
    double extra = 0.0;
    if (in_degrade > 0.0) {
      if (p_.cb_slow_modo == "rampa") {
        extra = p_.cb_slow_ms * forma_norm(in_degrade);
      } else if (p_.cb_slow_modo == "geometrica") {
        // cb(t) = base * (1+r)^(t/60). It is the only naturally MULTIPLICATIVE
        // drift of the catalogue: in logarithm the band is a ratio band, and
        // that is how an e-process with additive increments is put to the
        // test.
        const double g = std::pow(1.0 + p_.cb_slow_rate_per_min, in_degrade / 60.0);
        extra = base * (g - 1.0);
      } else {
        extra = p_.cb_slow_ms;   // gradino: historical behaviour
      }
    }
    cb_extra_ms_.store(std::max(0.0, extra));
  }

  // -- io -----------------------------------------------------------------
  // Idempotent: the file is opened at CONSTRUCTION, because the base must
  // already write during the clean part. The call at the start of the
  // degradation stays for the case in which the opening failed back then.
  void open_io()
  {
    if (io_file_) return;
    io_path_ = p_.io_dir + "/" + p_.node_name + "_ioflood.bin";
    io_file_ = std::fopen(io_path_.c_str(), "wb");
    if (!io_file_) RCLCPP_ERROR(get_logger(), "cannot open %s", io_path_.c_str());
  }

  // Oscillating base plus the degradation dose, with a BYTE ACCUMULATOR.
  // Truncating to whole MB would make 1 MB/s the minimum representable,
  // that is twice the peak the catalogue asks for and a thousand times the
  // floor: the unit is the byte and the fraction accumulates.
  void step_io(double dt, double in_degrade)
  {
    if (!io_file_ || dt <= 0.0) return;
    if (disco_scarso()) return;
    // The base is always there, in the clean part and in the tail too: the
    // degradation is the INCREASE of the rate, not the switch-on of the channel.
    // Without this line io_write_kbs sits at zero until the onset and is a
    // presence oracle.
    const double base_kbs = std::max(0.0, p_.io_base_min_kbs +
      tri() * (p_.io_base_max_kbs - p_.io_base_min_kbs));
    double byte_voluti = base_kbs * 1024.0 * dt;
    if (in_degrade > 0.0 && io_deg_mb_ < p_.io_total_mb) {
      double dose = p_.io_mb_per_s * 1024.0 * 1024.0 * dt;
      if (p_.io_modo == "rampa") dose *= forma_norm(in_degrade);
      // The ceiling applies to the DOSE, not to the base: the base must be able
      // to write for the whole session.
      const double resta = (p_.io_total_mb - io_deg_mb_) * 1024.0 * 1024.0;
      dose = std::max(0.0, std::min(dose, resta));
      byte_voluti += dose;
      io_deg_mb_ += dose / (1024.0 * 1024.0);
    }
    io_resto_byte_ += byte_voluti;
    if (io_resto_byte_ < 4096.0) return;   // below one page it makes no sense
    // Ceiling per step: no tick can turn into a burst. The remainder stays in
    // the accumulator and goes out at the next step.
    static const double MAX_PER_PASSO = 16.0 * 1024.0 * 1024.0;
    long da_scrivere = static_cast<long>(std::min(io_resto_byte_, MAX_PER_PASSO));
    io_resto_byte_ -= static_cast<double>(da_scrivere);
    // A single buffer for the whole life of the process: allocating one at
    // every tick would move the rss of the dummy node, that is another channel.
    static const std::vector<char> buf(256u * 1024u, 0);
    while (da_scrivere > 0) {
      const size_t n = static_cast<size_t>(
        std::min<long>(da_scrivere, static_cast<long>(buf.size())));
      std::fwrite(buf.data(), 1, n, io_file_);
      da_scrivere -= static_cast<long>(n);
      const double mb = static_cast<double>(n) / (1024.0 * 1024.0);
      io_written_mb_ += mb;
      io_pos_mb_ += mb;
      if (io_pos_mb_ >= p_.io_file_max_mb) {
        // It rewinds instead of growing: the rate is sustained for hours without
        // filling the volume, which is at 93% and also hosts the LTTng trace.
        std::fseek(io_file_, 0, SEEK_SET);
        io_pos_mb_ = 0.0;
      }
    }
    std::fflush(io_file_);
    ::fsync(fileno(io_file_));  // without this io_write_kbs stays at zero
  }

  // free_disk_mb opens a pipe and forks a shell: at 5 Hz for eight hours it
  // would be a load of ours inside our own metrics. Every 10 s is enough.
  bool disco_scarso()
  {
    const int64_t t = now_ns();
    if (t - ultimo_check_disco_ns_ < 10'000'000'000LL) return false;
    ultimo_check_disco_ns_ = t;
    const double freed = free_disk_mb(p_.io_dir);
    if (freed >= 0 && freed < p_.min_disk_mb) {
      RCLCPP_ERROR(get_logger(), "ABORT: free disk %.0f MB < %.0f", freed, p_.min_disk_mb);
      aborted_disk_ = true;
      finish();
      return true;
    }
    return false;
  }

  // -- threads ------------------------------------------------------------
  void step_threads(double dt)
  {
    // REMAINDER ACCUMULATOR. With int(threads_per_s*dt) and dt=0.2 s any rate
    // below 5 threads/s truncated to zero: with the default (2/s) this mode
    // NEVER created a thread, and num_threads_mean stayed flat while the run
    // counted as a positive.
    thr_resto_ += p_.threads_per_s * dt;
    while (thr_resto_ >= 1.0 && spawned_ < p_.n_threads) {
      thr_resto_ -= 1.0;
      sleepers_.emplace_back([this]() {
        while (!busy_stop_.load()) std::this_thread::sleep_for(500ms);
      });
      ++spawned_;
    }
    if (spawned_ >= p_.n_threads) thr_resto_ = 0.0;   // do not accumulate for nothing
  }

  // -- ctx ----------------------------------------------------------------
  // The storm stays in the leader thread: psutil reads num_ctx_switches only
  // from /proc/<pid>/status of the leader, so in a worker it would be invisible.
  void step_ctx()
  {
    const auto t_end = std::chrono::steady_clock::now() + 120ms;
    while (std::chrono::steady_clock::now() < t_end) {
      std::this_thread::sleep_for(100us);
    }
  }

  // -- clean tail (--post-s) -----------------------------------------------
  // End of the degradation WITHOUT death of the process. The log must be
  // written HERE, because the injector waits for it while the dummy node keeps
  // living; degrade_end_ns_ stays this instant even when the stop signal
  // arrives later, so the label delimits only the degradation as always.
  // -- satura: the machine towards near saturation -----------------------
  bool is_satura() const { return p_.mode == "satura_cpu" || p_.mode == "satura_mem"; }

  void avvia_satura()
  {
    satura::Parametri sp;
    sp.risorsa = p_.mode == "satura_cpu" ? "cpu" : "mem";
    sp.durata_rampa_s = p_.satura_rampa_s;
    sp.tetto_cpu = p_.satura_tetto_cpu;
    sp.pavimento_mem_mb = p_.satura_pavimento_mem_mb;
    sp.swap_max_mb = p_.satura_swap_max_mb;
    sp.temp_max_c = p_.satura_temp_max_c;
    sp.tenuta_s = p_.satura_tenuta_s;
    sp.media_tetto_cpu_s = p_.satura_media_tetto_cpu_s;
    satura_par_ = sp;
    satura_ = std::make_unique<satura::Regolatore>(sp, [this](const std::string & r) {
      RCLCPP_INFO(get_logger(), "%s", r.c_str());
    });
    satura_->avvia();
  }

  // Stops the regulator and keeps its outcome: it is needed both at the end of
  // the degradation and on a TERM that arrived earlier.
  void chiudi_satura()
  {
    if (!satura_) return;
    satura_->ferma();
    satura_esito_ = satura_->esito();
    satura_.reset();
  }

  void entra_in_coda()
  {
    chiudi_satura();
    degrade_end_ns_ = now_ns();
    phase_ = Phase::TAIL;
    RCLCPP_WARN(get_logger(),
                "=== DEGRADATION END: clean tail, staying alive (ceiling --post-s %.0fs) ===",
                p_.post_s);
    // The stateful degradations must be reabsorbed, not left hanging: the tail
    // must resemble the baseline in the psutil metrics too.
    if (p_.mode == "mem") leak_.clear();   // the BASE stays: it is the clean channel
    // RESTORE. The clean tail must resemble the baseline in the contracts too,
    // not only in the metrics: the RELIABLE offer is put back and the deep queue
    // restored. If they stayed broken, the "clean tail" would still be the
    // fault and the anti-oracle would be useless.
    if (p_.mode == "corr_qos") work_pub_ = crea_pub_work(true);
    if (p_.mode == "corr_coda") crea_sub_coda(p_.corr_coda_depth_base);
    if (p_.mode == "io" && io_file_) {
      // The file is emptied but NOT closed: in the clean tail the base must keep
      // writing as in the baseline. Closing here would put io_write_kbs back to
      // zero exactly at the end of the label, which is the same thing as
      // switching it on at the start.
      std::fflush(io_file_);
      if (::ftruncate(fileno(io_file_), 0) != 0) {
        RCLCPP_WARN(get_logger(), "ftruncate of the io file failed");
      }
      std::fseek(io_file_, 0, SEEK_SET);
      io_pos_mb_ = 0.0;
    }
    valuta_efficacia();
    write_log();
  }

  void finish()
  {
    if (phase_ == Phase::DONE) return;
    phase_ = Phase::DONE;
    chiudi_satura();
    if (degrade_end_ns_ == 0) degrade_end_ns_ = now_ns();
    RCLCPP_WARN(get_logger(), "=== DEGRADATION END ===");
    valuta_efficacia();
    cleanup();
  }

  // EFFECTIVENESS CHECK (constraint 2 of the protocol). Every mode declares how
  // it acted and with what it was verified; if it did not act, the process will
  // have to exit 3 and the run must be demoted to a sham control instead of
  // entering the positives. Here it is decided once only: entra_in_coda and
  // finish both call it, but the first one wins, so the verdict is that of the
  // end of the DEGRADATION and not that of a TERM arriving later.
  // The meccanismo_effettivo values and the motivo_non_morso texts go into the
  // JSON log and are kept as they were.
  void valuta_efficacia()
  {
    if (efficacia_valutata_) return;
    efficacia_valutata_ = true;

    const std::string & m = p_.mode;
    if (m == "mem") meccanismo_effettivo_ = "allocazione_toccata_nel_processo";
    else if (m == "cpu") meccanismo_effettivo_ = "busy_loop_su_thread";
    else if (m == "io") meccanismo_effettivo_ = "fwrite_piu_fsync_su_file:" + p_.io_modo;
    else if (m == "threads") meccanismo_effettivo_ = "thread_dormienti";
    else if (m == "ctx") meccanismo_effettivo_ = "storm_di_micro_sleep";
    else if (m == "cb_slow") meccanismo_effettivo_ = "attesa_dentro_la_callback:" + p_.cb_slow_modo;
    else if (m == "ramp") meccanismo_effettivo_ = "duty_cycle_crescente:" + p_.forma;
    else if (m == "satura_cpu") meccanismo_effettivo_ = "regolatore_cpu_di_macchina_dentro_la_sonda";
    else if (m == "satura_mem") meccanismo_effettivo_ = "regolatore_memoria_di_macchina_dentro_la_sonda";
    else if (m == "corr_qos") meccanismo_effettivo_ = "offerta_best_effort_contro_richiesta_reliable";
    else if (m == "corr_coda") meccanismo_effettivo_ = "keep_last_1_best_effort";
    else if (m == "corr_relay") meccanismo_effettivo_ = "instradamento_parziale_a_rampa:" + p_.forma;
    else meccanismo_effettivo_ = "rottura_di_correlazione:" + m;

    if (aborted()) {
      non_morso_ = true;
      motivo_non_morso_ = "iniezione abortita da un cancello di sicurezza";
      return;
    }
    if (p_.degrade_s <= 0.0) {
      // Declared CLEAN dummy node: there is nothing that must bite, and it is not a
      // positive. It is the only case in which it exits silently.
      meccanismo_effettivo_ = "sonda_pulita_nessun_degrado";
      return;
    }
    if (degrade_start_ns_ == 0) {
      // The degradation was planned and NEVER started: process stopped in the
      // baseline, early expiry, or SIGTERM before the onset. Before, this case
      // fell into the branch above and exited ZERO, that is a run without
      // injection ended among the positives to detect. It is exactly the way of
      // failing constraint 2 exists to prevent.
      non_morso_ = true;
      motivo_non_morso_ =
        "il degrado non e' mai iniziato: processo fermato prima dell'onset";
      return;
    }

    auto non_morde = [this](const std::string & perche) {
      non_morso_ = true;
      motivo_non_morso_ = perche;
    };

    if (m == "mem") {
      if (allocated_mb_ <= 0.0) {
        non_morde("nessun MB allocato in tutto il degrado: tasso troppo basso "
                  "per la durata, oppure tetto gia' raggiunto");
      }
    } else if (m == "io") {
      if (io_deg_mb_ <= 0.0) non_morde("nessun byte scritto oltre la base");
    } else if (m == "threads") {
      if (spawned_ <= 0) non_morde("nessun thread creato");
    } else if (is_satura()) {
      if (satura_esito_.quasi_morte_ns == 0) {
        non_morde("la rampa non e' arrivata alla quasi morte: " +
                  (satura_esito_.motivo.empty() ? std::string("fermata prima") : satura_esito_.motivo));
      }
    } else if (m == "ramp") {
      if (deriva_max_vista_ <= 0.5) {
        non_morde("la deriva non ha mai superato mezzo punto percentuale");
      }
    } else if (m == "cb_slow") {
      // It bites if the mean callback duration in degradation exceeds that of
      // the base measurably. The base is not zero, so the comparison is a RATIO
      // and not a switch-on.
      const double mb = (cb_n_base_ > 0)
        ? cb_ms_base_ / static_cast<double>(cb_n_base_) : 0.0;
      const double md = (cb_n_deg_ > 0)
        ? cb_ms_deg_ / static_cast<double>(cb_n_deg_) : 0.0;
      cb_media_base_ms_ = mb;
      cb_media_deg_ms_ = md;
      if (cb_n_deg_ <= 0) non_morde("nessuna callback eseguita durante il degrado");
      else if (md <= 1.2 * mb) {
        non_morde("il ritardo in degrado non supera del 20% quello di base");
      }
    } else if (m == "corr_coda") {
      const long cbd = cb_work_deg_.load(), pbd = pub_work_deg_.load();
      if (!p_.coda_in.empty()) {
        // Somebody else's flow: we do not have the exact denominator, so the
        // reception RATES of the two phases are compared. It is a fallback and
        // as such must be declared in the log.
        ripiego_ = ripiego_.empty() ? "criterio_su_tassi_di_baseline" : ripiego_;
        const double tb = (degrade_start_ns_ - t0_) / 1e9;
        const int64_t fine = (degrade_end_ns_ != 0) ? degrade_end_ns_ : now_ns();
        const double td = (fine - degrade_start_ns_) / 1e9;
        const double rb = (tb > 0.0) ? cb_work_base_.load() / tb : 0.0;
        const double rd = (td > 0.0) ? cbd / td : 0.0;
        coda_rapporto_ = (rb > 0.0) ? rd / rb : -1.0;
        if (rb <= 0.0) non_morde("nessun messaggio ricevuto in baseline: topic sbagliato?");
        else if (coda_rapporto_ >= 0.5) {
          non_morde("il tasso di ricezione non e' sceso sotto meta' di quello "
                    "di baseline");
        }
      } else {
        coda_rapporto_ = (pbd > 0) ? static_cast<double>(cbd) /
                                     static_cast<double>(pbd) : -1.0;
        if (pbd <= 0) non_morde("nessun messaggio pubblicato durante il degrado");
        else if (coda_rapporto_ >= 0.5) {
          non_morde("ricevuti/pubblicati sopra 0,5: la coda corta non ha "
                    "scartato abbastanza");
        }
      }
    } else if (m == "corr_qos") {
      if (qos_sub_prima_ <= 0) {
        non_morde("nessun sottoscrittore agganciato prima del degrado: la "
                  "sonda a valle (--mode corr_sink con lo stesso --node-name) "
                  "non era viva, e senza collegamento non c'e' niente da "
                  "rompere");
      } else if (qos_eventi_.load() > 0) {
        // The good case: it is the middleware that says the contract cannot be
        // satisfied.
        meccanismo_effettivo_ += ":evento_offered_incompatible_qos";
      } else if (qos_sub_dopo_ == 0) {
        ripiego_ = ripiego_.empty() ? "conteggio_sottoscrittori" : ripiego_;
        meccanismo_effettivo_ += ":caduta_del_conteggio_sottoscrittori";
      } else {
        non_morde("nessun evento di QoS incompatibile e sottoscrittori ancora "
                  "agganciati: il collegamento NON si e' rotto");
      }
    } else if (m == "corr_relay" || m == "corr_chain") {
      // corr_chain added. The data was already there and ready:
      // scartati_deg_ is 1614 in a typical run, but the branch filtered only
      // corr_relay, so corr_chain exited ZERO anyway. Verified:
      // --mode corr_chain WITHOUT any live corr_sink, that is with the arc to
      // break nonexistent, exited 0 and the run entered the positives.
      if (m == "corr_chain" && chain_sub_prima_ <= 0) {
        // With nobody attached downstream there is no arc to break: routing
        // elsewhere is not a fault, it is a tree falling in the forest.
        // scartati_deg_ alone is not enough, because it counts the DECISION to
        // route even when nobody listens.
        non_morde("nessun sottoscrittore agganciato a valle all'onset: la "
                  "sonda corr_sink non era viva, e senza arco non c'e' niente "
                  "da rompere");
      } else if (scartati_deg_ <= 0) {
        non_morde("nessun messaggio tolto dall'arco a valle");
      }
    } else if (m == "corr") {
      // corr makes the duration bimodal: a fraction of the callbacks ends on the
      // p95. If that fraction is zero (the degenerate case of the bench) the
      // distribution does not move and the mode did not bite.
      if (corr_lente_deg_.load() <= 0) {
        non_morde("nessuna callback portata sul p95 durante il degrado: "
                  "--corr-slow-frac a zero, oppure nessuna callback eseguita");
      }
    } else if (m == "corr_pub") {
      // Added: before, it exited 0 anyway. The criterion looks at
      // the REAL discards, not at the counters cb_work_/pub_work_, which in the
      // code exist only for corr_coda and for corr_pub stay at zero: it is the
      // reason why the first attempt rejected the good case too.
      if (corr_pub_scartati_deg_.load() <= 0) {
        non_morde("nessuna ripubblicazione scartata durante il degrado: "
                  "--corr-keep-frac a 1.0, oppure nessun messaggio in arrivo");
      }
    } else if (m == "corr_cpu") {
      // Added. The criterion is the same as cb_slow: a RATIO
      // between the phases, not an absolute value. The first attempt looked at
      // current_duty_pct_, which however belongs to the ramp mode and for
      // corr_cpu stays at zero: it rejected the good case too.
      const long cd = corr_cicli_deg_.load(), cb = corr_cicli_base_.load();
      const double wd = (cd > 0) ? corr_us_deg_.load() / static_cast<double>(cd) : 0.0;
      const double wb = (cb > 0) ? corr_us_base_.load() / static_cast<double>(cb) : 0.0;
      if (cd <= 0) {
        non_morde("il worker non ha fatto nessun ciclo durante il degrado");
      } else if (wb <= 0.0) {
        non_morde("nessun costo per ciclo misurato in baseline");
      } else if (wd <= 1.2 * wb) {
        non_morde("il costo per ciclo in degrado non supera del 20% quello di "
                  "base: --corr-work-mult troppo vicino a 1");
      }
    } else if (m == "corr_thr") {
      // The comparison is with the NOMINAL value, not with a baseline
      // measurement: step_corr_threads() runs only during the degradation, so a
      // "cost per thread in baseline" does not exist and looking for it rejected
      // the good case. The mode divides the cost by --corr-work-mult: with 1.0
      // the cost stays corr_work_us and nothing happened.
      if (pool_target_.load() <= 0 && spawned_ <= 0) {
        non_morde("nessun thread nel pool durante il degrado");
      } else if (thr_work_deg_us_ <= 0.0) {
        non_morde("il worker dei thread non e' mai partito durante il degrado");
      } else if (thr_work_deg_us_ >= 0.8 * p_.corr_work_us) {
        non_morde("il costo per thread in degrado non e' sceso di almeno il "
                  "20% sotto il nominale: --corr-work-mult troppo vicino a 1");
      }
    } else if (m == "cpu" || m == "ctx") {
      // These two have no quantity of their own measured inside the process:
      // they burn CPU or do micro-sleeps, and the effect is visible only from
      // outside. The minimum standard is therefore that the degradation really
      // happened and lasted: it is less than a real effectiveness check, and it
      // must be declared as such instead of leaving the exit silent at zero.
      // Added.
      ripiego_ = ripiego_.empty() ? "criterio_solo_su_durata_del_degrado" : ripiego_;
      const int64_t fine = (degrade_end_ns_ != 0) ? degrade_end_ns_ : now_ns();
      const double durata = (fine - degrade_start_ns_) / 1e9;
      if (durata < 0.5 * p_.degrade_s) {
        non_morde("il degrado e' durato meno della meta' di quanto dichiarato");
      }
    }
  }

  void cleanup()
  {
    chiudi_satura();
    busy_stop_.store(true);
    if (busy_.joinable()) busy_.join();
    if (ramp_thread_.joinable()) ramp_thread_.join();
    pool_target_.store(0);
    for (auto & t : pool_) {
      if (t.joinable()) t.join();
    }
    pool_.clear();
    for (auto & t : sleepers_) {
      if (t.joinable()) t.join();
    }
    sleepers_.clear();
    leak_.clear();
    if (stats_file_) { std::fclose(stats_file_); stats_file_ = nullptr; }
    if (io_file_) {
      std::fclose(io_file_);
      io_file_ = nullptr;
      ::unlink(io_path_.c_str());
    }
  }

  Params p_;
  // Atomic because the corr_cpu/corr_ctx worker reads it from its own thread
  // while the executor writes it: without it, it is a race.
  std::atomic<Phase> phase_{Phase::BASELINE};
  int64_t t0_ = 0, degrade_start_ns_ = 0, degrade_end_ns_ = 0, last_step_ns_ = 0;

  rclcpp::Publisher<std_msgs::msg::Int64>::SharedPtr hb_pub_, work_pub_;
  rclcpp::Publisher<std_msgs::msg::Int64>::SharedPtr out_pub_, alt_pub_;
  rclcpp::Publisher<std_msgs::msg::Int64>::SharedPtr keep_pub_;
  rclcpp::Subscription<std_msgs::msg::Int64>::SharedPtr work_sub_, sink_sub_;
  rclcpp::Subscription<std_msgs::msg::Int64>::SharedPtr coda_ref_sub_, relay_sub_;
  rclcpp::Node::SharedPtr sink_;
  std::atomic<long> sink_count_{0};
  rclcpp::TimerBase::SharedPtr timer_;

  std::vector<std::vector<char>> leak_;
  // The oscillating base lives in a container of ITS OWN: the clean tail frees
  // the leak and leaves the base in place, which is how it behaved in the
  // baseline.
  std::vector<std::vector<char>> base_mem_;
  double allocated_mb_ = 0.0, io_written_mb_ = 0.0;
  // Remainders of the accumulators: here lives the fraction that the old
  // truncation to integer threw away at every step.
  double mem_resto_mb_ = 0.0, io_resto_byte_ = 0.0, thr_resto_ = 0.0;
  double io_pos_mb_ = 0.0;     // position in the file, for the rewind
  double io_deg_mb_ = 0.0;     // dose written beyond the base (ceiling io_total_mb)
  int64_t last_base_ns_ = 0, ultimo_check_ram_ns_ = 0, ultimo_check_disco_ns_ = 0;
  double deriva_max_vista_ = 0.0;
  std::unique_ptr<satura::Regolatore> satura_;
  satura::Parametri satura_par_;
  satura::Esito satura_esito_;
  // cb_slow: base and surplus are written by the tick and read by the
  // callback, which in the single-thread executor is the same thread; atomic so
  // as not to depend on that detail if one day the executor becomes
  // multithreaded.
  std::atomic<double> cb_base_ms_{0.0}, cb_extra_ms_{0.0};
  double cb_ms_base_ = 0.0, cb_ms_deg_ = 0.0;
  long cb_n_base_ = 0, cb_n_deg_ = 0;
  double cb_media_base_ms_ = 0.0, cb_media_deg_ms_ = 0.0;
  // corr_qos: the event arrives from a middleware thread.
  std::atomic<long> qos_eventi_{0};
  long qos_sub_prima_ = 0, qos_sub_dopo_ = -1;
  // corr_coda: numerator and denominator of the bite, per phase.
  // Callbacks brought to the p95 by the corr mode during the degradation. It is
  // the quantity corr really acts on: it does not change the COUNTS, it changes
  // the DISTRIBUTION of the durations. Without this counter the mode had
  // nothing to measure, and in fact it exited 0 anyway (defect D2).
  std::atomic<long> corr_lente_deg_{0};
  // Republications removed by corr_pub during the degradation. It is the
  // quantity corr_pub acts on: it breaks the publications/callbacks link by
  // discarding a fraction of the outputs. With --corr-keep-frac 1.0 it discards
  // nothing, and the mode did not bite.
  std::atomic<long> corr_pub_scartati_deg_{0};
  // Cost per cycle of the corr_cpu worker, in the two phases. It is the
  // quantity corr_cpu acts on: it multiplies the work per message
  // (corr_work_mult). With --corr-work-mult 1.0 the cost does not change and the
  // mode did not bite.
  std::atomic<long> corr_us_deg_{0}, corr_us_base_{0};
  std::atomic<long> corr_cicli_deg_{0}, corr_cicli_base_{0};
  // Work per thread in the two phases (corr_thr). The mode divides the cost per
  // thread and raises the number of threads: with --corr-work-mult 1.0 the cost
  // does NOT change, and it is the degenerate case. Looking at the size of the
  // pool is not enough, because the pool moves anyway.
  double thr_work_base_us_ = 0.0, thr_work_deg_us_ = 0.0;
  // Subscribers attached to the downstream arc before the degradation
  // (corr_chain). With nobody listening there is no arc to break, and routing
  // elsewhere is not a fault: it is exactly the "without ANY sink" case of the
  // bench.
  long chain_sub_prima_ = -1;
  std::atomic<long> pub_work_deg_{0}, pub_work_base_{0};
  std::atomic<long> cb_work_deg_{0}, cb_work_base_{0}, coda_ref_{0};
  double coda_rapporto_ = -1.0;
  // corr_relay: how many messages were removed from the downstream arc.
  long scartati_deg_ = 0;
  // Outcome of the effectiveness check, and how it was reached.
  bool efficacia_valutata_ = false, non_morso_ = false;
  std::string motivo_non_morso_, meccanismo_effettivo_, ripiego_;
  int spawned_ = 0;
  std::atomic<long> cb_count_{0}, pub_count_{0};
  int64_t stats_last_ns_ = 0;
  long stats_pub_ = 0, stats_cb_ = 0, stats_sink_ = 0;
  std::FILE * stats_file_ = nullptr;
  std::vector<float> durate_;
  std::atomic<double> current_duty_pct_{0.0};
  std::atomic<bool> busy_stop_{false};
  std::thread busy_, ramp_thread_;
  std::vector<std::thread> pool_;
  std::atomic<int> pool_target_{0};
  std::atomic<double> thr_work_us_{40.0};
  std::vector<std::thread> sleepers_;
  std::FILE * io_file_ = nullptr;
  std::string io_path_;
  bool aborted_ram_ = false, aborted_disk_ = false;
};

/// The corr_chain consumer: a process of its own, with its own PID and its own
/// ROS node, so that LTTng attributes the callbacks to it without ambiguity.
/// It does nothing but receive and count: everything that moves in its data
/// comes from the other end of the arc.
static int run_sink(const DegradingNode::Params & p, int argc, char ** argv)
{
  // The child must have a short name DIFFERENT from the parent, or the
  // collector does not find it. discovery.py resolves node -> PID by looking
  // for the node name inside the command line; after a fork() the command line
  // is identical to that of the parent and says '--node-name corr_link', so
  // 'corr_link_sink' appears nowhere and the PID is never resolved. Measured on
  // block 12: /corr_link_sink present in 2 windows out of 37,
  // all the rest ended under 'unknown_6821', with the right data but the wrong
  // name.
  //
  // _find_node_pid also accepts the exact match with comm, the short name of
  // the process, which the kernel truncates to 15 characters: 'corr_link_sink'
  // has 14 and fits. With longer node names the truncation loses the match
  // again, and then the sink falls back on 'unknown_<pid>' as before, which
  // still remains a readable degradation and not a loss of data.
  const std::string comm = p.node_name + "_sink";
  prctl(PR_SET_NAME, comm.c_str(), 0, 0, 0);

  rclcpp::init(argc, argv);
  auto node = std::make_shared<rclcpp::Node>(p.node_name + "_sink");
  std::atomic<long> n{0};
  auto conta = [&n](std_msgs::msg::Int64::SharedPtr) { n.fetch_add(1); };
  // Normally it listens to the topic of the producer with the same name;
  // --sink-in serves the three-node chain, where the last link listens to the
  // RELAY and not to the head.
  const std::string topic_in =
    p.sink_in.empty() ? ("/" + p.node_name + "/work") : p.sink_in;
  // The subscription is RELIABLE (the rclcpp default): it is the REQUEST that
  // in corr_qos becomes unsatisfiable when the producer lowers its own offer to
  // BEST_EFFORT. Here the events the middleware emits at that moment are
  // counted: they are the certification of the bite seen from the side that
  // suffers it.
  std::atomic<long> incompat{0};
  rclcpp::SubscriptionOptions sopts;
  sopts.event_callbacks.incompatible_qos_callback =
    [&incompat, node](auto & info) {
      incompat.fetch_add(info.total_count_change);
      RCLCPP_WARN(node->get_logger(),
                  "INCOMPATIBLE requested QoS: the link did not "
                  "form (events=%ld)", incompat.load());
    };
  rclcpp::Subscription<std_msgs::msg::Int64>::SharedPtr sub;
  try {
    sub = node->create_subscription<std_msgs::msg::Int64>(
      topic_in, DegradingNode::QDEPTH, conta, sopts);
  } catch (const std::exception & e) {
    // rmw without QoS events: the certification is lost, not the dummy node.
    RCLCPP_WARN(node->get_logger(),
                "incompatible_qos event not available (%s)", e.what());
    sub = node->create_subscription<std_msgs::msg::Int64>(
      topic_in, DegradingNode::QDEPTH, conta);
  }
  // The channel that stays compatible for the whole run (corr_qos). Without
  // it, the cb_count of this dummy node would go to EXACT zero on the label, and an
  // exact zero is an oracle: that would be learnt and not the fault.
  rclcpp::Subscription<std_msgs::msg::Int64>::SharedPtr keep_sub;
  if (p.sink_keep) {
    rclcpp::QoS qk{rclcpp::KeepLast(static_cast<size_t>(DegradingNode::QDEPTH))};
    qk.best_effort();
    keep_sub = node->create_subscription<std_msgs::msg::Int64>(
      "/" + p.node_name + "/keep", qk, conta);
  }

  std::FILE * f = nullptr;
  if (!p.stats_file.empty()) {
    f = std::fopen((p.stats_file + ".sink").c_str(), "w");
    if (f) std::fprintf(f, "t_rel,dt_s,sink_cb_count\n");
  }
  const int64_t t0 = now_ns();
  int64_t last = t0;
  long prev = 0;
  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node);
  // The consumer lives as long as it is told: it is a process of its own and is
  // stopped by whoever started it. With --degrade-s 0 (clean dummy node) the sum
  // baseline+degrade would be an arbitrary expiry. post_s is added for
  // consistency with the producer that survives the degradation.
  const double vita_s = p.baseline_s + p.degrade_s + p.post_s + 10.0;
  const auto deadline = std::chrono::steady_clock::now() +
    std::chrono::milliseconds(static_cast<long>(vita_s * 1000));
  while (rclcpp::ok() && !g_stop.load() &&
         std::chrono::steady_clock::now() < deadline)
  {
    exec.spin_some(100ms);
    const int64_t t = now_ns();
    if (f && t - last >= 10'000'000'000LL) {
      const long cur = n.load();
      std::fprintf(f, "%.1f,%.2f,%ld\n", (t - t0) / 1e9, (t - last) / 1e9, cur - prev);
      std::fflush(f);
      prev = cur;
      last = t;
    }
  }
  if (f) std::fclose(f);
  exec.remove_node(node);
  rclcpp::shutdown();
  return 0;
}

static void usage(const char * prog)
{
  std::printf(
    "Usage: %s --mode <mem|cpu|io|threads|ctx|cb_slow|ramp|\n"
    "                 corr|corr_pub|corr_cpu|corr_thr|corr_chain|\n"
    "                 corr_qos|corr_coda|corr_relay|corr_sink> --node-name NAME\n"
    "  The corr_* modes are CORRELATION anomalies: they break a pair of\n"
    "  metrics while leaving each of the two inside its own Step band.\n"
    "    corr        cb_p95_us  <-> cb_mean_us       (occasional stalls)\n"
    "    corr_pub    pub_count  <-> cb_count         (output discards)\n"
    "    corr_cpu    cpu_pct    <-> cb_count         (cost per message)\n"
    "    corr_thr    cpu_pct    <-> num_threads      (pool leaking workers)\n"
    "    corr_chain  pub_count  <-> others' cb_count (broken link, 2 nodes)\n"
    "    corr_qos    pub_count  <-> others' cb_count (broken CONTRACT, 2 nodes):\n"
    "                once the degradation starts the offer goes down to\n"
    "                BEST_EFFORT while downstream a RELIABLE request remains,\n"
    "                the link does not form and the middleware certifies it.\n"
    "                It wants the downstream dummy node (--mode corr_sink --sink-keep,\n"
    "                same --node-name): without it there is no link to break\n"
    "                and it exits 3\n"
    "    corr_coda   cb_count   <-> others' pub_count (single-slot queue):\n"
    "                KEEP_LAST(1) BEST_EFFORT on a real flow, the messages are\n"
    "                lost under load. It bites if received/expected < 0.5\n"
    "    corr_relay  relays what it receives: it is the brick of the THREE-NODE\n"
    "                CHAIN (A -> B -> C) the propagation is measured with. The\n"
    "                head degrades as a RAMP (follows --forma), B and C are victims\n"
    "    corr_sink   the consumer: a SEPARATE process, to be launched with the\n"
    "                same --node-name as the producer\n"
    "  --corr-n-min/-max N   default 5/15  width of the band in the baseline\n"
    "  --corr-n-degrade N    default auto  where n is kept in degradation\n"
    "  --corr-keep-frac F    default 0.35  (corr_pub)\n"
    "  --corr-work-mult F    default 2.1   (corr_cpu, corr_thr)\n"
    "  --corr-route-frac F   default 0.42  (corr_chain)\n"
    "  --corr-qos-keep-n N   default 2     (corr_qos) messages per tick on the\n"
    "                        topic that stays compatible: it serves NOT to send\n"
    "                        the cb_count of the downstream dummy node to exact zero\n"
    "  --coda-depth-base N   default 10    (corr_coda) depth in the clean part\n"
    "  --coda-depth-deg N    default 1     (corr_coda) depth in degradation\n"
    "  --coda-cb-us US       default 3000  (corr_coda) added cost of the\n"
    "                        callback in degradation: it is what overflows\n"
    "  --coda-in TOPIC       (corr_coda) REAL flow to listen to. Without it, the\n"
    "                        dummy node generates the flow by itself and the\n"
    "                        denominator of the bite is exact; with it, the\n"
    "                        criterion becomes the ratio of the rates of the two\n"
    "                        phases (fallback)\n"
    "  --coda-ref            (corr_coda) deep reference subscription on the\n"
    "                        same topic. BENCH ONLY: inside the same process its\n"
    "                        callbacks add to those of the dummy node and mask the\n"
    "                        drop of cb_count\n"
    "  --relay-in TOPIC      (corr_relay) upstream topic. Without it, the node is\n"
    "                        the HEAD of the chain and generates the traffic itself\n"
    "  --relay-frac F        default 0.42  (corr_relay) share relayed at the end\n"
    "                        of the degradation; reached as a ramp, not a step\n"
    "  --sink-in TOPIC       (corr_sink) topic to listen to, default <name>/work\n"
    "  --sink-keep           (corr_sink) also listens to <name>/keep: mandatory\n"
    "                        in the dummy node downstream of corr_qos\n"
    "    corr_sink   the only consumer of corr_chain, a process of its own\n"
    "  --no-fork             (corr_chain) do not spawn the consumer: IT IS THE\n"
    "                        DEFAULT. It must be launched apart with --mode corr_sink\n"
    "  --fork-sink           (corr_chain) old behaviour with fork(): the\n"
    "                        consumer is SILENT to the tracepoints, do not use it\n"
    "                        For the DUMMY NODES, which start before the LTTng\n"
    "                        session: there the child of a fork() is not\n"
    "                        traced and the reference would come out at zero.\n"
    "                        The consumer is started apart with corr_sink.\n"
    "  --baseline-s S        default 300   clean baseline before the fault\n"
    "  --degrade-s S         default 90    length of the fault; 0 = clean dummy node,\n"
    "                        the node runs normally and never degrades (references)\n"
    "  --post-s S            default 0     clean tail AFTER the degradation: the\n"
    "                        node does not exit, it goes back to the baseline\n"
    "                        behaviour and stays alive up to S seconds or until\n"
    "                        stopped from outside. The JSON log is written at the\n"
    "                        end of the degradation. Anti-oracle: the death of the\n"
    "                        dummy node must not coincide with the end of the label\n"
    "  --heartbeat-hz H      default 5\n"
    "  --target-mb MB        default 300   (mem) ceiling\n"
    "  --growth-mb-per-s MB  default 10    (mem) NOW A DOUBLE: 0.0005 is\n"
    "                        0.03 MB/min, and the fraction accumulates instead of\n"
    "                        being truncated to zero as before\n"
    "  --mem-block-kb KB     default 1024  (mem) allocation grain\n"
    "  --mem-base-min-mb MB  default 20    (mem) oscillating base, minimum\n"
    "  --mem-base-max-mb MB  default 60    (mem) maximum: the rss of the dummy node\n"
    "                        varies already in the clean part, the leak adds on top\n"
    "  --min-free-mb MB      default 1500  (mem) abort below this free RAM\n"
    "  --io-mb-per-s MB      default 5     (io) DOUBLE: 0.4 = 400 KB/s\n"
    "  --io-base-min-kbs K   default 30    (io) oscillating base, minimum\n"
    "  --io-base-max-kbs K   default 70    (io) maximum. The file is open and\n"
    "                        writes ALREADY in the clean part: the degradation is\n"
    "                        the increase of the rate, not the switch-on of the channel\n"
    "  --io-file-max-mb MB   default 256   the file rewinds here instead of\n"
    "                        growing: the rate is sustained for hours\n"
    "  --io-modo M           default gradino | rampa (the ramp follows --forma)\n"
    "  --io-total-mb MB      default 200   (io) ceiling\n"
    "  --io-dir DIR          default /var/tmp\n"
    "  --corr-msgs-per-tick N default 10   (corr) messages per tick: without it,\n"
    "                        half of the measured callbacks are the timer's\n"
    "  --corr-mean-us US     default 24    (corr) mean callback duration\n"
    "  --corr-p95-us US      default 48    (corr) value of the slow mode\n"
    "  --corr-slow-frac F    default 0.06  (corr) fraction of slow callbacks\n"
    "  --corr-scale-min F    default ...   (corr) minimum scale in the baseline\n"
    "  --corr-scale-max F    default ...   (corr) maximum scale in the baseline\n"
    "  --corr-period-s S     default ...   (corr) period of variation\n"
    "  --n-threads N         default 50    (threads) ceiling\n"
    "  --threads-per-s N     default 2\n"
    "  --cb-slow-ms MS       default 50    (cb_slow) delay in the callback\n"
    "  --cb-base-min-ms MS   default 2     (cb_slow) oscillating base, minimum\n"
    "  --cb-base-max-ms MS   default 8     (cb_slow) maximum. The callback costs\n"
    "                        something already in the clean part, and that\n"
    "                        something varies: without it, cb_mean_us switches on\n"
    "                        at the label\n"
    "  --cb-slow-modo M      default gradino | rampa | geometrica\n"
    "                        rampa      from 0 to --cb-slow-ms following --forma\n"
    "                        geometrica base*(1+r)^(t/60): MULTIPLICATIVE drift\n"
    "  --cb-slow-rate-per-min R default 0.05  (geometrica) the rate r\n"
    "  --cb-slow-max-ms MS   default 500   hard ceiling of the total delay\n"
    "  --ramp-pct-per-min P  default 2.0   (ramp) THE CREEP\n"
    "  --ramp-max-pct P      default 60\n"
    "  --ramp-base-min P     default 5    (ramp) base load, minimum\n"
    "  --ramp-base-max P     default 25   (ramp) maximum. The load oscillates\n"
    "                        between the two ALREADY in the baseline: it is what\n"
    "                        widens the Step band and makes the drift a real creep\n"
    "  --forma F             default lineare | plateau | triangolo | scalini\n"
    "                        It applies to ramp, to --cb-slow-modo rampa and to\n"
    "                        --io-modo rampa. The intensity stays between 0 and\n"
    "                        the declared maximum in every shape.\n"
    "                        plateau   rises and stops: is Slow Drift a TREND\n"
    "                                  detector or a disguised LEVEL one?\n"
    "                        triangolo rises and goes DOWN again to zero: the\n"
    "                                  wealth of an e-process does not go back\n"
    "                        scalini   discrete steps: Step and Slow Drift must\n"
    "                                  give different answers\n"
    "  --forma-frazione F    default 0.5   where the rise stops (plateau,\n"
    "                        triangolo). 0.333 gives 1/3 ramp and 2/3 flat\n"
    "  --n-scalini N         default 4     (forma scalini)\n"
    "  --satura-rampa-s S    default 1800  (satura_*) length of the ramp\n"
    "  --satura-tetto-cpu F  default 0.85  fraction of the machine\n"
    "  --satura-pavimento-mem-mb M  default 4096  MemAvailable at the end of the ramp\n"
    "  --satura-swap-max-mb M default 256  swap growth that stops the rise\n"
    "  --satura-temp-max-c C default 88    0 switches the limit off\n"
    "  --satura-tenuta-s S   default 60    hold at near death, then release\n"
    "  --satura-media-tetto-cpu-s S  default 1  seconds of CPU mean for the ceiling\n"
    "  --log-file PATH       ground truth JSON\n"
    "  --stats-file PATH     counts per 10 s window (validation)\n",
    prog);
}

int main(int argc, char ** argv)
{
  DegradingNode::Params p;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&](double & dst) { if (i + 1 < argc) dst = atof(argv[++i]); };
    auto nextl = [&](long & dst) { if (i + 1 < argc) dst = atol(argv[++i]); };
    auto nexti = [&](int & dst) { if (i + 1 < argc) dst = atoi(argv[++i]); };
    auto nexts = [&](std::string & dst) { if (i + 1 < argc) dst = argv[++i]; };
    if (a == "--mode") nexts(p.mode);
    else if (a == "--node-name") nexts(p.node_name);
    else if (a == "--baseline-s") next(p.baseline_s);
    else if (a == "--degrade-s") next(p.degrade_s);
    else if (a == "--heartbeat-hz") next(p.heartbeat_hz);
    else if (a == "--target-mb") nextl(p.target_mb);
    else if (a == "--growth-mb-per-s") next(p.growth_mb_per_s);
    else if (a == "--mem-block-kb") nextl(p.mem_block_kb);
    else if (a == "--mem-base-min-mb") next(p.mem_base_min_mb);
    else if (a == "--mem-base-max-mb") next(p.mem_base_max_mb);
    else if (a == "--min-free-mb") next(p.min_free_mb);
    else if (a == "--io-mb-per-s") next(p.io_mb_per_s);
    else if (a == "--io-total-mb") next(p.io_total_mb);
    else if (a == "--io-base-min-kbs") next(p.io_base_min_kbs);
    else if (a == "--io-base-max-kbs") next(p.io_base_max_kbs);
    else if (a == "--io-file-max-mb") next(p.io_file_max_mb);
    else if (a == "--io-modo") nexts(p.io_modo);
    else if (a == "--io-dir") nexts(p.io_dir);
    else if (a == "--n-threads") nexti(p.n_threads);
    else if (a == "--threads-per-s") next(p.threads_per_s);
    else if (a == "--cb-slow-ms") next(p.cb_slow_ms);
    else if (a == "--cb-base-min-ms") next(p.cb_base_min_ms);
    else if (a == "--cb-base-max-ms") next(p.cb_base_max_ms);
    else if (a == "--cb-slow-modo") nexts(p.cb_slow_modo);
    else if (a == "--cb-slow-rate-per-min") next(p.cb_slow_rate_per_min);
    else if (a == "--cb-slow-max-ms") next(p.cb_slow_max_ms);
    else if (a == "--corr-scale-min") next(p.corr_scale_min);
    else if (a == "--corr-scale-max") next(p.corr_scale_max);
    else if (a == "--corr-period-s") next(p.corr_period_s);
    else if (a == "--corr-mean-us") next(p.corr_mean_us);
    else if (a == "--corr-p95-us") next(p.corr_p95_us);
    else if (a == "--corr-slow-frac") next(p.corr_slow_frac);
    else if (a == "--corr-msgs-per-tick") nexti(p.corr_msgs_per_tick);
    else if (a == "--corr-n-min") next(p.corr_n_min);
    else if (a == "--corr-n-max") next(p.corr_n_max);
    else if (a == "--corr-n-degrade") next(p.corr_n_degrade);
    else if (a == "--corr-cb-us") next(p.corr_cb_us);
    else if (a == "--corr-keep-frac") next(p.corr_keep_frac);
    else if (a == "--corr-work-us") next(p.corr_work_us);
    else if (a == "--corr-work-mult") next(p.corr_work_mult);
    else if (a == "--corr-route-frac") next(p.corr_route_frac);
    else if (a == "--corr-qos-keep-n") nexti(p.corr_qos_keep_n);
    else if (a == "--coda-depth-base") nexti(p.corr_coda_depth_base);
    else if (a == "--coda-depth-deg") nexti(p.corr_coda_depth_deg);
    else if (a == "--coda-cb-us") next(p.corr_coda_cb_us);
    else if (a == "--coda-in") nexts(p.coda_in);
    else if (a == "--coda-ref") p.coda_ref = true;
    else if (a == "--relay-in") nexts(p.relay_in);
    else if (a == "--relay-frac") next(p.corr_relay_frac);
    else if (a == "--sink-in") nexts(p.sink_in);
    else if (a == "--sink-keep") p.sink_keep = true;
    else if (a == "--no-fork") p.no_fork = true;
    else if (a == "--fork-sink") p.no_fork = false;
    else if (a == "--post-s") next(p.post_s);
    else if (a == "--ramp-pct-per-min") next(p.ramp_pct_per_min);
    else if (a == "--ramp-max-pct") next(p.ramp_max_pct);
    else if (a == "--ramp-base-min") next(p.ramp_base_min);
    else if (a == "--ramp-base-max") next(p.ramp_base_max);
    else if (a == "--forma") nexts(p.forma);
    else if (a == "--forma-frazione") next(p.forma_frazione);
    else if (a == "--n-scalini") nexti(p.n_scalini);
    else if (a == "--satura-rampa-s") next(p.satura_rampa_s);
    else if (a == "--satura-tetto-cpu") next(p.satura_tetto_cpu);
    else if (a == "--satura-pavimento-mem-mb") next(p.satura_pavimento_mem_mb);
    else if (a == "--satura-swap-max-mb") next(p.satura_swap_max_mb);
    else if (a == "--satura-temp-max-c") next(p.satura_temp_max_c);
    else if (a == "--satura-tenuta-s") next(p.satura_tenuta_s);
    else if (a == "--satura-media-tetto-cpu-s") next(p.satura_media_tetto_cpu_s);
    else if (a == "--log-file") nexts(p.log_file);
    else if (a == "--stats-file") nexts(p.stats_file);
    else if (a == "-h" || a == "--help") { usage(argv[0]); return 0; }
  }

  static const std::vector<std::string> modes =
    {"mem", "cpu", "io", "threads", "ctx", "cb_slow", "ramp",
     "corr", "corr_pub", "corr_cpu", "corr_thr", "corr_chain", "corr_sink",
     "corr_qos", "corr_coda", "corr_relay", "satura_cpu", "satura_mem"};
  if (std::find(modes.begin(), modes.end(), p.mode) == modes.end()) {
    std::fprintf(stderr, "unknown mode: %s\n", p.mode.c_str());
    usage(argv[0]);
    return 2;
  }
  // A wrong shape name must NOT silently degrade to lineare: a run would be
  // recorded with one shape declared in the manifest and another in the data,
  // which is the quickest way to ruin a campaign.
  static const std::vector<std::string> forme =
    {"lineare", "plateau", "triangolo", "scalini"};
  if (std::find(forme.begin(), forme.end(), p.forma) == forme.end()) {
    std::fprintf(stderr, "unknown shape: %s\n", p.forma.c_str());
    usage(argv[0]);
    return 2;
  }
  static const std::vector<std::string> modi_cb = {"gradino", "rampa", "geometrica"};
  if (std::find(modi_cb.begin(), modi_cb.end(), p.cb_slow_modo) == modi_cb.end()) {
    std::fprintf(stderr, "unknown --cb-slow-modo: %s\n", p.cb_slow_modo.c_str());
    return 2;
  }
  if (p.io_modo != "gradino" && p.io_modo != "rampa") {
    std::fprintf(stderr, "unknown --io-modo: %s\n", p.io_modo.c_str());
    return 2;
  }

  std::signal(SIGINT, signal_handler);
  std::signal(SIGTERM, signal_handler);

  // The short name of the process becomes the node name. It serves the
  // collector, which resolves node -> PID with three priority levels: exact
  // comm, __node:= token, and finally substring in the cmdline. Without the
  // rename it always ends at the third, and the third goes wrong when two
  // processes carry the same name in their arguments: measured on the robot on
  // The consumer was launched with "--node-name corr_link" and won
  // the substring search for /corr_link, so producer and consumer both ended
  // on the PID of the consumer and the counts of the producer in
  // unknown_<pid>.
  //
  // With exact comm the match is unique: /corr_link finds the producer and
  // /corr_link_sink the consumer, whatever is in the cmdline. The kernel
  // truncates comm to 15 characters, so the dummy node names must fit:
  // corr_link_sink has 14 and is the longest.
  if (p.mode != "corr_sink") {
    prctl(PR_SET_NAME, p.node_name.c_str(), 0, 0, 0);
  }

  // The consumer as a process of its own, WITHOUT fork. It serves the clean
  // dummy nodes, which start BEFORE the collector opens the LTTng session.
  //
  // Measured on two independent collections: when the parent
  // process starts before the tracing session, the child of the fork() emits
  // no event. In reference session D the sink has PID 1882, sane psutil
  // metrics (15.5% CPU, 9 threads) and ZERO events in 22 GB of trace; in the
  // 00_baseline of block 12 it does not appear at all, while the five parents
  // are all there. In the injection runs instead the sink is perfectly
  // visible, because there the process starts with the session already open.
  //
  // The practical consequence is that the reference would have cb_count at
  // zero for the sink, and the band to compare corr_broken_link with would be
  // [0, 0]: the run would be visible to Step when it is not. P0 would keep
  // working, P1 and P2 not, that is two thirds of the experiment on that type.
  //
  // With --mode corr_sink the consumer is a normal process that registers with
  // UST like all the others. To be used only for the dummy nodes: in the injection
  // the fork is fine, there the session is already open.
  if (p.mode == "corr_sink") {
    return run_sink(p, argc, argv);
  }

  // corr_chain wants TWO processes. The fork sits here, before rclcpp::init:
  // forking afterwards, with the middleware threads already started, is the
  // classic way to end up with a child with inherited locks in an inconsistent
  // state.
  pid_t sink_pid = -1;
  if ((p.mode == "corr_chain" || p.mode == "corr_qos") && !p.no_fork) {
    // The dummy node downstream of corr_qos must listen ALSO to the compatible
    // topic, otherwise its cb_count goes to exact zero on the label.
    if (p.mode == "corr_qos") p.sink_keep = true;
    sink_pid = fork();
    if (sink_pid == 0) return run_sink(p, argc, argv);
    if (sink_pid < 0) {
      std::fprintf(stderr, "fork of the consumer failed: %s makes no sense "
                           "with a single process\n", p.mode.c_str());
      return 3;
    }
    std::this_thread::sleep_for(2s);   // the consumer must be there FIRST
  }

  rclcpp::init(argc, argv);
  auto node = std::make_shared<DegradingNode>(p);
  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node);
  const auto deadline =
    std::chrono::steady_clock::now() +
    std::chrono::milliseconds(
      static_cast<long>((p.baseline_s + p.degrade_s + p.post_s + 3.0) * 1000));
  while (rclcpp::ok() && !g_stop.load() && !node->finished() &&
         std::chrono::steady_clock::now() < deadline)
  {
    exec.spin_some(100ms);
  }
  node->write_log();
  const bool abortita = node->aborted();
  // The forked consumer must be REAPED here. Before, it stayed alive until its
  // own expiry: the dummy node shutdown at the end of the recording stopped it, but
  // inside the run it was an orphan that kept consuming and appearing in the
  // metrics.
  if (sink_pid > 0) {
    kill(sink_pid, SIGTERM);
    int stato_figlio = 0;
    waitpid(sink_pid, &stato_figlio, 0);
  }
  const bool morso = node->ha_morso();
  const std::string motivo = node->motivo();   // copied before the shutdown
  exec.remove_node(node);
  rclcpp::shutdown();
  if (abortita) {
    std::fprintf(stderr,
                 "exit 3: injection ABORTED (RAM or disk below the safety "
                 "threshold), the run is not a positive\n");
    return 3;
  }
  if (!morso) {
    // DEMOTION. Exiting 0 here would mean handing build_dataset a run labelled
    // positive inside which nothing happened: it is the quietest way we have of
    // dirtying the campaign.
    std::fprintf(stderr,
                 "exit 3: injection WITHOUT BITE (%s), the run is not a "
                 "positive\n", motivo.c_str());
    return 3;
  }
  return 0;
}
