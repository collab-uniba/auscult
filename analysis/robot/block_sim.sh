# block_sim.sh: the test block in simulation, with the parameters already inside.
#
# It exists only so that a very long line does not have to be pasted into the
# container terminal, which breaks it halfway and loses the environment
# variables without saying so: the block starts anyway but with the default
# values, that is 125 minutes and 23 GB instead of 60 minutes and 6 GB.
#
# Usage:
#   bash robot/block_sim.sh --dry-run    # checks only
#   bash robot/block_sim.sh              # records
#   bash robot/block_sim.sh 2            # block number 2
#
# For the ROBOT do not use this: there the full lengths are needed, so
# run_block.sh directly.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

# The collector sits next to analysis/, in collector/ of the repository, not in ~. If one day it moves, change it
# here or export COLLECTOR_DIR before launching.
export COLLECTOR_DIR="${COLLECTOR_DIR:-$(cd "$REPO_DIR/.." && pwd)/collector}"

# Reduced lengths: in simulation this is a mechanical test of the chain, not a
# measurement. They serve to check that the injections start, that the window
# falls inside the recording and that verify_run.py sees them.
export PRE_MIN="${PRE_MIN:-2}"
export POST_MIN="${POST_MIN:-2}"
export BASELINE_MIN="${BASELINE_MIN:-5}"

# Without tf_publisher_drop: in simulation arm_left_kinematics_publisher is a
# plugin inside gz_ros2_control, not a process, so there is nothing to freeze.
# On the robot it must be put back.
# Without network_throttle_60s: its turn comes at minute 60 and by then the
# sudo permission has expired, so it would pass the check and fail the
# injection.
export TIPI="${TIPI:-hri_memory_leak node_cpu_runaway callback_slowdown topic_subscriber_storm cpu_burst_60s cpu_pulse_15s topic_spike ram_exhaust_90s io_disk_90s}"

BLOCCO=1
ARGS=()
for a in "$@"; do
  case "$a" in
    [0-9]*) BLOCCO="$a" ;;
    *)      ARGS+=("$a") ;;
  esac
done

# The ROS and colcon setup scripts read variables they did not define, for
# example COLCON_TRACE and AMENT_TRACE_SETUP_FILES. With "set -u" on bash stops
# there and the block does not even start: it happens only when the overlay
# exists, that is exactly when it is needed. So the check is turned off for the
# time of the source and turned back on right after.
set +u
[ -z "${ROS_DISTRO:-}" ] && [ -f /opt/ros/humble/setup.bash ] && . /opt/ros/humble/setup.bash

# The overlay with degrading_node_cpp, if built. Without it the C++ node exists
# on disk but "ros2 run" does not find it, and the injector silently falls back
# on the Python version, which produces no traceable callbacks.
DEGRADING_WS="${DEGRADING_WS:-$HOME/anomaly_ws}"
if [ -f "$DEGRADING_WS/install/setup.bash" ]; then
  . "$DEGRADING_WS/install/setup.bash"
  echo "overlay: $DEGRADING_WS"
fi
set -u

echo "block $BLOCCO in simulation: $(echo "$TIPI" | wc -w) types, ${PRE_MIN}+${POST_MIN} min per run, baseline ${BASELINE_MIN} min"
echo "collector: $COLLECTOR_DIR"
echo

exec bash "$SCRIPT_DIR/run_block.sh" "$BLOCCO" ${ARGS+"${ARGS[@]}"}
