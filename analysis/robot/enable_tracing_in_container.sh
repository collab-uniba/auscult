#!/usr/bin/env bash
# Enables ROS 2 tracing inside the simulation container.
#
# WHY IT IS NEEDED. The `tiago-gz` container cannot produce the cb_* columns as
# it is, and the reasons are THREE, not one. Found and solved.
#
#   1. LTTng is not installed.  It is installed with apt: that is the easy part.
#
#   2. The distributed libtracetools.so is BUILT WITHOUT TRACING. It is the
#      silent build ROS 2 ships in the binaries: `nm -D` shows not a single
#      lttng symbol, and the functions weigh FIVE bytes, that is they are just
#      `ret`. Installing LTTng is useless as long as the library that should
#      emit is empty. Luckily there is NO need to rebuild rclcpp: librclcpp.so
#      already has the references `U ros_trace_callback_start`, so the call
#      sites are in the binary and replacing that single library is enough.
#      Rebuilt from source it weighs 148 bytes per function and exports the same
#      31 symbols: no ABI regression.
#
#   3. /dev/shm is 64 MB.  It is Docker's default, and it is the block that
#      costs most time because it gives NO error: the session starts, the
#      tracepoints register, and the trace contains only `metadata`. The LTTng
#      buffers (512 KB x 4 sub-buffers x n_core) do not fit, and the events are
#      discarded in silence. It is solved with smaller buffers, or (better, if
#      you can relaunch the container) with `docker run --shm-size=2g`.
#
# USAGE:   ./enable_tracing_in_container.sh [container_name]
set -euo pipefail
C="${1:-tiago-gz}"

echo "== 1/3  LTTng e babeltrace2"
docker exec "$C" bash -lc 'command -v lttng >/dev/null || apt-get install -y --no-install-recommends \
  lttng-tools liblttng-ust-dev babeltrace2 >/dev/null; lttng --version | head -1'

echo "== 2/3  tracetools rebuilt with tracing on"
docker exec "$C" bash -lc '
  set -e
  if [ ! -f /tmp/tr_ws/install/tracetools/lib/libtracetools.so ]; then
    source /opt/ros/humble/setup.bash
    cd /tmp && rm -rf ros2_tracing tr_ws
    git clone -q --depth 1 -b humble https://github.com/ros2/ros2_tracing.git
    mkdir -p tr_ws/src && cp -r ros2_tracing/tracetools tr_ws/src/
    cd tr_ws && colcon build --packages-select tracetools --cmake-args -DCMAKE_BUILD_TYPE=Release 2>&1 | grep -i "tracing enabled" || true
  fi
  H=$(nm -S -D /tmp/tr_ws/install/tracetools/lib/libtracetools.so | grep -m1 ros_trace_callback_start | cut -d" " -f2)
  # no awk strtonum: mawk does not have it, and with set -e it aborted the
  # script BEFORE point 3, that is before lttng-sessiond was started.
  D=$((16#${H:-0}))
  echo "   ros_trace_callback_start: $D bytes (5 = silent, >100 = instrumented)"'

echo "== 3/3  end-to-end test"
docker exec "$C" bash -lc '
  source /opt/ros/humble/setup.bash
  export LD_LIBRARY_PATH=/tmp/tr_ws/install/tracetools/lib:$LD_LIBRARY_PATH
  pgrep -x lttng-sessiond >/dev/null || { lttng-sessiond --daemonize; sleep 3; }
  rm -rf /tmp/tr_check
  lttng create verifica --output=/tmp/tr_check >/dev/null
  # The small buffers are MANDATORY as long as /dev/shm is 64 MB.
  lttng enable-channel -u canale --subbuf-size 65536 --num-subbuf 4 >/dev/null 2>&1
  lttng enable-event -u "ros2:*" -c canale >/dev/null
  lttng start >/dev/null
  ros2 run demo_nodes_cpp talker >/dev/null 2>&1 & sleep 8
  lttng stop >/dev/null 2>&1; lttng destroy >/dev/null 2>&1
  pkill -f demo_nodes_cpp 2>/dev/null || true
  N=$(babeltrace2 /tmp/tr_check 2>/dev/null | wc -l)
  echo "   events captured: $N"
  [ "$N" -gt 0 ] && echo "   TRACING WORKS" || { echo "   NO EVENT: read point 3 above again"; exit 1; }'

cat <<'NOTA'

== To use it in a real session ==
   export LD_LIBRARY_PATH=/tmp/tr_ws/install/tracetools/lib:$LD_LIBRARY_PATH
   ...and launch the collector. Every process started AFTER this export sees
   the instrumented library; those already alive do not, they must be restarted.

   The simulation:
   ros2 launch tiago_gazebo tiago_gazebo.launch.py world_name:=empty is_public_sim:=True

== Measured on 31 August 2026 ==
   demo talker+listener, 12 s ..........      518 events
   live TIAGo simulation, 24 nodes, 20 s .. 1,278,486 events (~64k/s)
     callback_start 100.569 | callback_end 100.569 | rmw_publish 22.732
NOTA
