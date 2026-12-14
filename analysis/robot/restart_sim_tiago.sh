#!/bin/bash
# restart_sim_tiago.sh - restart of the TIAGo simulation in its container,
# as RIAVVIO_PILA_CMD of run_block.sh (remedy P2, creation session of 16
#): in simulation it does what 'sudo systemctl restart
# pal_startup' does on the robot, that is it stops the WHOLE stack and
# relaunches it inside the LTTng creation session, so the rcl_node_init of the 24 nodes
# end up in the trace.
#
# WHY 'pkill -f "ros2 launch tiago_gazebo"' IS NOT ENOUGH:
#   1. pkill -f matches the pattern against the command line of EVERY process,
#      including the shell 'bash -c "$RIAVVIO_PILA_CMD"' that is running it,
#      whose line contains both the pattern and the relaunch command: the
#      shell kills itself, exits 143, and run_block.sh stops the block.
#   2. ros2 launch with SIGTERM does NOT stop its children: launch_service.py
#      prints "using SIGTERM can result in orphaned processes" and cancels the
#      task. the launch process (pid 43950) died and ign gazebo plus
#      eight nodes stayed alive with ppid 1, and 'ros2 node list' still counted
#      24: the "restarted" sim was the old one, without rcl_node_init in the
#      creation session. The signal with which launch stops its children one by one is
#      SIGINT (Ctrl-C), BUT a sim launched with '&' from a non-interactive
#      shell (the manual command of prepare_container_tiago.sh, and this script)
#      is born with SIGINT ignored (bash sets SIG_IGN on asynchronous commands
#      without job control: SigIgn of /proc/<pid>/status with bit 0x2,
#      measured on launch 52077, and Python installs no handler on an
#      ignored signal). So: SIGINT for a few seconds, for the case where the
#      sim was born with job control, then SIGTERM to the WHOLE tree (launch
#      and descendants together, so nobody is left orphaned: nine processes
#      dead in less than 5 s, three tests), and SIGKILL to whoever is
#      left. The relaunch below uses 'set -m' so the new sim does receive
#      SIGINT.
#   3. block_tiago.sh exports RCLPY_TRACING=0 for the collector, and the
#      relaunch from inside run_block.sh would inherit it: the rclpy_tracing
#      .pth reads that variable when the interpreter starts and
#      joystick_relay.py would be born WITHOUT the module (empty cb_* for the
#      whole block, without errors: it is the check block_tiago.sh does before,
#      not after). Here the variable is removed with env -u.
#
# USAGE (inside the container, as user, from run_block.sh or by hand):
#   RIAVVIO_PILA_CMD="bash robot/restart_sim_tiago.sh"
# Exits 0 if the new 'ros2 launch' is alive after the relaunch; run_block.sh
# then waits for the nodes (NODI_ATTESI) with its 10 s loop. Exits 1 if the
# old stack does not die or the relaunch dies at once. Prints the times.
#
# Variables: SIM_LOG=/tmp/sim_tiago.log, SIM_ATTESA_SPEGNIMENTO_S=15 (the time
# launch is given to stop its children with SIGINT before the SIGTERM to the
# tree; on a sim that ignores SIGINT they are 15 s lost, on one that receives
# it launch closes the children in order), WS_TIAGO=/opt/tiago_gz_ws.

set -uo pipefail
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/machine_env.sh"
SIM_LOG="${SIM_LOG:-/tmp/sim_tiago.log}"
SIM_ATTESA_SPEGNIMENTO_S="${SIM_ATTESA_SPEGNIMENTO_S:-15}"
WS_TIAGO="${WS_TIAGO:-/opt/tiago_gz_ws}"
# The pattern with the square bracket: the command line of this script and of
# the shell that calls it contain the string with the bracket, which the
# pattern (that wants the bare letter) does not match. Same trick as
# prepare_container_tiago.sh, step 3.
PATTERN_LAUNCH='tiago_gazebo[.]launch[.]py'
t0=$(date +%s)
echo "restart of the TIAGo sim: $(date -Iseconds)"

# The environment: if the caller did not source the workspace (by hand from
# docker exec), it is done here; ROS_DOMAIN_ID comes from the workspace
# setup.bash (the block of the campaign at the end, prepare_container_tiago.sh step 10).
if [ -z "${ROS_DISTRO:-}" ] || [ -z "${ROS_DOMAIN_ID:-}" ]; then
  set +u; . "$WS_TIAGO/install/setup.bash"; set -u
fi
[ "${ROS_DOMAIN_ID:-}" = "38" ] || echo "   warning: ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-empty}, the TIAGo campaign uses 38"

# 1. The tree of the old stack, BEFORE touching it: the launch and its
#    descendants, plus the orphans of a previous restart that went wrong
#    (ppid 1, executables of the sim). It serves to know who must disappear
#    and to kill by hand whoever is left.
descendants() { local p; for p in $(ps -o pid= --ppid "$1" 2>/dev/null); do echo "$p"; descendants "$p"; done; }
pid_launch="$(pgrep -f -o "$PATTERN_LAUNCH" || true)"
albero=""
[ -n "$pid_launch" ] && albero="$pid_launch $(descendants "$pid_launch" | tr '\n' ' ')"
orfani="$(ps -u "$(id -un)" -o pid=,ppid=,cmd= --no-headers | awk '$2==1' \
  | grep -E 'ign gazebo|/opt/ros/humble/lib/|/opt/pal/alum/lib/|/opt/tiago_gz_ws/' | awk '{print $1}' | tr '\n' ' ')"
echo "   old launch: ${pid_launch:-none}; processes of the tree: $(echo $albero | wc -w); orphans of a previous restart: $(echo $orfani | wc -w)"

# 2. SIGINT to the launch and wait: launch stops its children and then exits.
if [ -n "$pid_launch" ]; then
  kill -INT "$pid_launch" 2>/dev/null
  for i in $(seq 1 "$SIM_ATTESA_SPEGNIMENTO_S"); do
    kill -0 "$pid_launch" 2>/dev/null || break
    sleep 1
  done
  if kill -0 "$pid_launch" 2>/dev/null; then
    echo "   the launch $pid_launch did not exit within ${SIM_ATTESA_SPEGNIMENTO_S}s after SIGINT (does it ignore it? SigIgn $(awk '/^SigIgn/ {print $2}' /proc/$pid_launch/status 2>/dev/null)): SIGTERM to it and to the whole tree"
  else
    echo "   launch exited after SIGINT in ${i}s"
  fi
fi

# 3. Whoever is left of the tree or of the orphans: SIGTERM, 5 s, SIGKILL.
vivi=""
for p in $albero $orfani; do kill -0 "$p" 2>/dev/null && vivi="$vivi $p"; done
if [ -n "$vivi" ]; then
  echo "   still alive:$vivi -> SIGTERM"
  kill -TERM $vivi 2>/dev/null
  for i in 1 2 3 4 5; do sleep 1; ancora=""; for p in $vivi; do kill -0 "$p" 2>/dev/null && ancora="$ancora $p"; done; [ -z "$ancora" ] && break; done
  if [ -n "${ancora:-}" ]; then echo "   still alive:$ancora -> SIGKILL"; kill -KILL $ancora 2>/dev/null; sleep 1; fi
fi
if pgrep -f "$PATTERN_LAUNCH" >/dev/null || pgrep -f 'ign gazeb[o]' >/dev/null; then
  echo "   STOP: the old stack does not die (launch or ign gazebo still alive)"; exit 1
fi
t_spenta=$(( $(date +%s) - t0 ))
echo "   old stack stopped in ${t_spenta}s"

# 4. The relaunch: 'set -m' (job control) in the subshell, so the launch
#    starts in a process group of its own and a Ctrl-C to run_block.sh does
#    not reach it; and a passing python3 that puts SIGINT back to the default
#    handler before the exec of ros2 launch. Why the python: bash cannot
#    re-enable a signal it inherited as ignored, and run_block.sh runs under
#    nohup from a non-interactive shell (SIGINT already at SIG_IGN): with
#    set -m alone the launch of block 64 was born with SigIgn ...007, that is
#    SIGINT still ignored (riavvio.log), and the next restart would
#    have gone through the SIGTERM fallback. With the default handler launch
#    installs its own and stops the children in order (point 2 of the header).
#    nohup and log to file as in the manual command of
#    prepare_container_tiago.sh, env -u for point 3. The old log is kept with a
#    suffix.
[ -f "$SIM_LOG" ] && mv -f "$SIM_LOG" "$SIM_LOG.prima_del_riavvio_$(date +%H%M%S)" 2>/dev/null
( set -m; env -u RCLPY_TRACING nohup python3 -c 'import os, signal, sys
signal.signal(signal.SIGINT, signal.SIG_DFL)
os.execvp(sys.argv[1], sys.argv[1:])' ros2 launch tiago_gazebo tiago_gazebo.launch.py \
    gazebo_version:=gazebo world_name:=empty gzclient:=False > "$SIM_LOG" 2>&1 < /dev/null & ) 2>/dev/null
sleep 3
pid_nuovo="$(pgrep -f -n "$PATTERN_LAUNCH" || true)"
if [ -z "$pid_nuovo" ]; then
  echo "   STOP: the new ros2 launch is not alive after 3 s, look at $SIM_LOG"; tail -5 "$SIM_LOG"; exit 1
fi
if tr '\0' '\n' < "/proc/$pid_nuovo/environ" 2>/dev/null | grep -qx 'RCLPY_TRACING=0'; then
  echo "   STOP: the new launch has RCLPY_TRACING=0 in its environment, joystick_relay.py would be born without the module"; exit 1
fi
sigign="$(awk '/^SigIgn/ {print $2}' /proc/$pid_nuovo/status 2>/dev/null)"
if [ $(( 16#${sigign:-0} & 2 )) -ne 0 ]; then sigint_txt="SIGINT ignored (SigIgn $sigign): the next restart will go through SIGTERM"; else sigint_txt="SIGINT receivable (SigIgn $sigign)"; fi
echo "   new launch pid $pid_nuovo, RCLPY_TRACING not in the environment, $sigint_txt, log $SIM_LOG"
echo "   restart launched in $(( $(date +%s) - t0 ))s in total; the caller waits for the nodes (60 s for 24 nodes, measured on 13/9)"
exit 0
