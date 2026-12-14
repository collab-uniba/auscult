#!/usr/bin/env bash
# tf_publisher_drop.sh: fault injection, a non-critical tf publisher stopped for N seconds.
#
# Simulated scenario:
#     A node that publishes a secondary transform (e.g. arm_kinematics_publisher,
#     head_kinematics_publisher) freezes for 30 seconds. All the downstream
#     nodes that use that tf see stale data or "transform not available"
#     errors. Typical ROS bug: internal deadlock, blocking I/O in the publisher.
#
# Strategy: kill -STOP of the target process for N seconds, then kill -CONT.
#
# Differences vs `freeze_node_30s` (synthetic one of Phase 3):
#     - freeze_node_30s freezes the twist_marker (arbitrary test, not realistic).
#     - tf_publisher_drop freezes a tf publisher that has cascading effects on
#       many downstream nodes (more realistic, more impactful).
#
# CRITICAL SAFETY:
#     - Do NOT use with critical publishers: base_link, base_footprint,
#       odom_to_base, map_to_odom. They can put the robot in an unstable state
#       or make it fall.
#     - SAFE candidates on TIAGo Pro:
#         * arm_left_kinematics_publisher
#         * arm_right_kinematics_publisher
#         * head_kinematics_publisher
#         * gripper_kinematics_publisher
#     - TO BE VALIDATED with the TIAGo team before Phase 5.
#
# Usage:
#     ./tf_publisher_drop.sh                              # default: arm_left
#     ./tf_publisher_drop.sh arm_right_kinematics_publisher 30
#     ./tf_publisher_drop.sh head_kinematics_publisher 60 /tmp/anomaly.json
#
# Output:
#     - Logs progress to stdout/stderr.
#     - If a third argument is passed, writes a JSON with start_ns/end_ns.
#
# Guaranteed cleanup:
#     - Trap on EXIT/INT/TERM: guarantees SIGCONT to the target process even
#       if the script is interrupted.

set -uo pipefail

# --- Defaults ---
TARGET_NODE="${1:-arm_left_kinematics_publisher}"
DURATION_S="${2:-30}"
LOG_FILE="${3:-}"

# --- Safety check: list of CRITICAL publishers we must never freeze ---
CRITICAL_PUBLISHERS=(
    "base_link"
    "base_footprint"
    "odom_to_base"
    "map_to_odom"
    "robot_state_publisher"
    "joint_state_broadcaster"
    "ros2_control_node"
    "controller_manager"
)

for crit in "${CRITICAL_PUBLISHERS[@]}"; do
    if [[ "$TARGET_NODE" == *"$crit"* ]]; then
        echo "ERROR: $TARGET_NODE matches critical publisher $crit, REFUSING TO PROCEED" >&2
        echo "Use a non-critical tf publisher (e.g. arm_left_kinematics_publisher)" >&2
        exit 2
    fi
done

# --- Find PID ---
# pgrep -f matches the FULL command line, which includes pgrep itself.
# We iterate by hand over the candidates to filter out:
#  - pgrep itself (and the other search tools)
#  - this script (called with the pattern as an argument)
#  - the parent bash that has the pattern among its arguments
SELF_PID=$$
PARENT_PID=$PPID
CANDIDATES=$(pgrep -f -- "$TARGET_NODE" 2>/dev/null || true)

# Choice of the process, and it is the delicate part.
#
# "pgrep -f" searches the FULL command line, so on a PAL robot it also finds
# the start-up wrapper, which is a bash like
#     bash -c set -o pipefail; unbuffer ros2 launch expressive_eyes ... | multilog
# That bash has the node name among its arguments but it is not the node:
# freezing it stops nothing. Measured on the TIAGo Pro: the
# SIGSTOP went to PID 10244, which was the wrapper, and /robot_face/expressive_eyes
# carried on undisturbed with 2285 callbacks per window before and 2284
# during. The run looked successful and it was not.
#
# So shells, launchers and log tools are discarded, and among what is left the
# process with the most resident memory is taken: the real node is always
# orders of magnitude heavier than its wrapper.
PID=""
MIGLIORE_RSS=0
SCARTATI=""
for cand in $CANDIDATES; do
    [[ "$cand" == "$SELF_PID" || "$cand" == "$PARENT_PID" ]] && continue
    kill -0 "$cand" 2>/dev/null || continue

    CAND_COMM=$(ps -p "$cand" -o comm= 2>/dev/null || echo "")
    CAND_CMD=$(ps -p "$cand" -o args= 2>/dev/null || echo "")
    CAND_RSS=$(ps -p "$cand" -o rss= 2>/dev/null | tr -dc '0-9')
    [ -z "$CAND_CMD" ] && continue

    case "$CAND_COMM" in
        bash|sh|dash|zsh|pgrep|ps|tee|unbuffer|multilog|timeout|env|su|sudo|python3.10)
            SCARTATI="$SCARTATI $cand($CAND_COMM)"; continue ;;
    esac
    case "$CAND_CMD" in
        *pgrep*|*tf_publisher_drop.sh*|*"ros2 launch"*|*multilog*|*unbuffer*)
            SCARTATI="$SCARTATI $cand(launcher)"; continue ;;
    esac

    if [ "${CAND_RSS:-0}" -gt "$MIGLIORE_RSS" ]; then
        MIGLIORE_RSS="$CAND_RSS"
        PID="$cand"
    fi
done
[ -n "$SCARTATI" ] && echo "[tf_publisher_drop] discarded as launchers or shells:$SCARTATI" >&2

# A real ROS node takes tens of MB. Below 10 MB we have almost certainly taken
# a shell again, and freezing it would produce nothing: better to fail now
# than with the run over.
if [ -n "$PID" ] && [ "$MIGLIORE_RSS" -lt 10240 ]; then
    echo "ERROR: the candidate PID=$PID takes only $((MIGLIORE_RSS/1024)) MB: it is almost certainly a wrapper, not the node. Choose another target." >&2
    exit 5
fi

if [[ -z "$PID" ]]; then
    echo "ERROR: process matching '$TARGET_NODE' not found (is the robot running?)" >&2
    exit 1
fi

PROCESS_INFO=$(ps -p "$PID" -o comm=,args= 2>/dev/null | head -1)
echo "[tf_publisher_drop] Target: PID=$PID"
echo "                    process: $PROCESS_INFO"
echo "                    duration: ${DURATION_S}s"

# --- Cleanup trap: guarantees SIGCONT even on interruption ---
cleanup() {
    local exit_code=$?
    if kill -0 "$PID" 2>/dev/null; then
        echo "[tf_publisher_drop] Cleanup: sending SIGCONT to PID $PID" >&2
        kill -CONT "$PID" 2>/dev/null || true
    fi
    exit "$exit_code"
}
trap cleanup EXIT INT TERM

# --- Inject ---
START_NS=$(date +%s%N)
echo "[tf_publisher_drop] Sending SIGSTOP to PID $PID at $(date -Iseconds)"
kill -STOP "$PID"
if ! kill -0 "$PID" 2>/dev/null; then
    echo "ERROR: process disappeared after SIGSTOP" >&2
    exit 3
fi

# Counts the time checking every second that the process is still STOPPED
ELAPSED=0
while [[ $ELAPSED -lt $DURATION_S ]]; do
    sleep 1
    ELAPSED=$((ELAPSED + 1))
    # Sanity: the process must still be alive (even if in state T)
    if ! kill -0 "$PID" 2>/dev/null; then
        echo "ERROR: process $PID died during freeze (was killed externally?)" >&2
        exit 4
    fi
    # Log every 10 seconds
    if [[ $((ELAPSED % 10)) -eq 0 ]]; then
        echo "[tf_publisher_drop] frozen for ${ELAPSED}s / ${DURATION_S}s"
    fi
done

# --- Resume ---
echo "[tf_publisher_drop] Sending SIGCONT to PID $PID at $(date -Iseconds)"
kill -CONT "$PID"
END_NS=$(date +%s%N)

DURATION_REAL_S=$(echo "scale=3; ($END_NS - $START_NS) / 1000000000" | bc -l)
echo "[tf_publisher_drop] Done: target=$TARGET_NODE, frozen for ${DURATION_REAL_S}s"

# --- Optional log JSON ---
if [[ -n "$LOG_FILE" ]]; then
    cat > "$LOG_FILE" <<EOF
{
  "anomaly_type": "tf_publisher_drop",
  "target_node": "$TARGET_NODE",
  "target_pid": $PID,
  "start_ns": $START_NS,
  "end_ns": $END_NS,
  "duration_s": $DURATION_REAL_S,
  "duration_requested_s": $DURATION_S
}
EOF
    echo "[tf_publisher_drop] Stats written to $LOG_FILE"
fi

# Disable trap (already cleaned up successfully)
trap - EXIT INT TERM
exit 0
