# block_tiago.sh - one block of campaign 2 on the TIAGo in simulation, in
# the simulation container of the TIAGo, with the environment already inside.
#
# It exists for the same reason as block_sim.sh: inside the container the
# launch line is long (three sources, eight variables) and a terminal that
# breaks it starts the block with the Pro defaults without saying so. Here the
# variables are written once, and before handing over to run_block.sh the
# things that inside the container get lost at every restart or at every
# relaunch of the simulation are checked (right user, lttng-sessiond, cgroups
# writable on the four files, +cpu left in the root, silent tracing library,
# Python node born without rclpy_tracing).
#
# ##############################################################
# # MANDATORY ORDER             #
# ##############################################################
#   1. from the HOST:  bash robot/prepare_container_tiago.sh
#      (rsync of the copies in exchange/<copy>, instrumented libtracetools
#      in /opt/ros/humble/lib, rclpy_tracing in the user site, ROS_DOMAIN_ID=38
#      appended to the workspace setup.bash; it must end with "checks NO: 0")
#   2. from the HOST, by hand, the simulation, with the command that
#      prepare_container_tiago.sh prints at the end:
#      docker exec -u user <container> bash -c 'source /opt/tiago_gz_ws/install/setup.bash; export ROS_DOMAIN_ID=38; nohup ros2 launch tiago_gazebo tiago_gazebo.launch.py gazebo_version:=gazebo world_name:=empty gzclient:=False > /tmp/sim_tiago.log 2>&1 &'
#   3. inside the container, as user, this file.
#   Why this order: a live process rereads neither a shared library nor the
#   Python site. A simulation born BEFORE step 1 has a silent libtracetools and
#   the Python node (joystick_relay.py) without rclpy_tracing, and the block
#   records empty cb_* columns without any error: the checks below recognise
#   it and stop, the remedy is to relaunch it.
#
# ##############################################################
# # USAGE (inside the simulation container, as user user)    #
# ##############################################################
#   docker exec -u user <container> bash     (NEVER -u root: first check below)
#   cd /home/<user>/exchange/<copy>/analysis
#   1. only the checks, records nothing:
#      TIPI="..." SEME_POSIZIONE=401 bash robot/block_tiago.sh 60 --dry-run
#   2. choose the seed: the shortest plan under the 168-minute ceiling
#      for s in 401 409 419 421 431 433 439 443 449 457; do TIPI="..." SEME_POSIZIONE=$s bash robot/block_tiago.sh 60 --list 2>&1 | grep -E '^   sitting'; done
#   3. record (with nohup, the block lasts up to 168 minutes):
#      TIPI="..." SEME_POSIZIONE=401 nohup bash robot/block_tiago.sh 60 > /tmp/blocco60_tiago.log 2>&1 &
#   The next block is 61, then 62, with the seed chosen again from the list.
#
# Block numbers: 60-69 are reserved for the TIAGo
# in simulation, 70-79 for the TIAGo robot, disjoint from those of the Pro (1-32
# of campaign 1, 40-49 and 21-2x of campaign 2) because the block number is the
# key of the folders and of INDICE.tsv, and a reused number reopens the folder
# in append mode. A number outside 60-69 here is a warning, not an error: the
# override is written in the block's NOTE.md.
#
# Seeds (SEME_POSIZIONE, list decided): for the TIAGo in
# simulation choose among 401 409 419 421 431 433 439 443 449 457 (for the
# robot: 503 509 521 523 541 547 557 563 569 571). The seeds of the Pro (307
# 311 313 317 331 337 347 349 and the masters 17 47 73 of campaign 1) and
# those of the simulation laptop (223 227 229 233 239 241 251 257) are NOT reused:
# the seed fixes the order and the positions of the runs, and two blocks with
# the same seed would be the same draw on two machines, not two draws. Among
# the ten take the shortest plan under the ceiling (--list, point 2 above); the
# chosen seed stays written in the block's INDICE.tsv.
#
# The three TIPI lists of campaign 2, copied verbatim from the launches on the
# Pro (only the robot changes, not the protocol):
#   step block:      TIPI="finta_nodo_vero congelamento_nodo_vero cpu_impulso_nodo_vero node_cpu_runaway callback_slowdown"
#   creep block:     TIPI="cpu_creep creep_nodo_vero cpu_gradino_nodo_vero"
#   long baseline:   BASELINE_MIN=120 TIPI="finta_nodo_vero"
#
# From the environment these pass through as they are, read by run_block.sh:
# PRE_MIN, POST_MIN, BASELINE_MIN (default 4/4/15 as on the Pro, which does not
# export them), TIPI (mandatory, see above), TARGETS and
# SCENARIO (TIAGo defaults chosen by run_block.sh with ROBOT=$ROBOT_TIAGO),
# SEME_POSIZIONE, MODO_POSIZIONE, PAUSA_S, SONDE, OUT_BASE, MINUTI_GIA_SPESI.
#
# The copy in exchange/<copy> must be regenerated from the HOST every time
# the repo is touched (rsync of the context, or prepare_container_tiago.sh, which
# also does the rest). If prepare_container_tiago.sh is rerun after the
# simulation was born, the simulation must be relaunched (mandatory order
# above).
#
# On the PHYSICAL the TIAGo do not use this file: there GEMELLE_ROBOT_FISICO=1
# and the robot shell are needed, so run_block.sh directly with ROBOT=$ROBOT_TIAGO.

set -uo pipefail

# Prefixed names, not RED/GRN/YEL/NC as in run_block.sh: sourcing the
# workspace goes through /opt/pal/alum/share/cyclone_dev_cfg/environment/cyclone_dev_cfg.sh,
# which at line 4 reassigns RED='\033[0;31m' (with the literal backslash, for
# echo -e), and the STOP line came out with the sequence written in plain text
# (measured in the simulation container).
C_ROSSO=$'\033[0;31m'; C_VERDE=$'\033[0;32m'; C_GIALLO=$'\033[0;33m'; C_FINE=$'\033[0m'
ok()   { echo "   ${C_VERDE}ok${C_FINE}   $*"; }
warn() { echo "   ${C_GIALLO}!${C_FINE}    $*"; }
die()  { echo "   ${C_ROSSO}STOP${C_FINE} $*"; exit 1; }

# ── First of all: not as root ──
# It sits here, before any source and any lttng: further down this file starts
# lttng-sessiond if it is missing, and the daemon is born with the uid of
# whoever launches it. A root sessiond captures the sessions of the
# applications and those created by user see no tracepoint (sixth trap:
# collector and nodes must have the same uid, otherwise the merge of the traces
# fails and cb_count stays empty). A block launched by root would split the
# trace over two uids without any error. The check is on id -u, not on $USER,
# which docker exec does not set.
[ "$(id -u)" -ne 0 ] || die "you are root: enter with docker exec -u user <container> bash (and then cd into the copy of the repository under /home/<user>/exchange). An lttng-sessiond started by root would capture the sessions and the trace would split over two uids"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$SCRIPT_DIR/machine_env.sh"
# In the container it resolves to /home/<user>/exchange/<copy>/analysis
# (the working copy regenerated with rsync), and the collector to its sibling collector/.
export REPO_DIR="${REPO_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
export COLLECTOR_DIR="${COLLECTOR_DIR:-$(cd "$REPO_DIR/.." && pwd)/collector}"

# The robot: from this run_block.sh takes the TIAGo catalogue and the TIAGo
# background and turns on the catalogue-versus-graph check of the preflight.
[ -n "${ROBOT_TIAGO:-}" ] || die "ROBOT_TIAGO is not set: name the local file of the machines in AUSCULT_ROBOT_ENV (example: robot/machine.example.env)"
export ROBOT="$ROBOT_TIAGO"

# Outside the copied repo, so the rsync with --delete never touches it.
[ -n "${OUT_BASE:-}" ] || [ -n "${EXCHANGE_COPY:-}" ] || die "EXCHANGE_COPY is not set in the local file of the machines, and OUT_BASE is not given"
export OUT_BASE="${OUT_BASE:-/home/${CONTAINER_USER:-user}/exchange/$EXCHANGE_COPY/risultati_prova}"

# As on the Pro: the Python nodes inside the collector must
# not be wrapped by rclpy_tracing (RCLPY_TRACING=0 applies to the collector
# shell: the flag file ~/.rclpy_tracing_on stays on for the simulation), the
# dummy nodes are baptised in the 00_baseline (SONDE=1 requires BASELINE_MIN >= 13;
# for a short mechanical test pass SONDE=0 from the environment), and the
# ceiling starts from zero minutes spent. POSTPROCESS=0: we only record, the
# analysis is on the server (sim_session.sh does the same).
export RCLPY_TRACING=0
export SONDE="${SONDE:-1}"
export MINUTI_GIA_SPESI="${MINUTI_GIA_SPESI:-0}"
export POSTPROCESS=0

# GEMELLE_ROBOT_FISICO is NOT exported: we are in simulation, and the degrader
# recognises it by itself (IGN_PARTITION=<container>-campagna and TIAGO_GZ_WS
# come from the docker run and from the source). If it comes from the
# environment it is a copy-paste from the Pro: it is removed, and that is said.
if [ -n "${GEMELLE_ROBOT_FISICO:-}" ]; then
  warn "GEMELLE_ROBOT_FISICO was in the environment: removed, here we are in simulation"
  unset GEMELLE_ROBOT_FISICO
fi

# No fallback list: the July default in run_block.sh is the Pro's
# (tf_publisher_drop on expressive_eyes, hri_memory_leak) and makes no sense
# on the TIAGo. The three lists of campaign 2 are at the head of this file.
[ -n "${TIPI:-}" ] || die "export TIPI: step block, creep block or long baseline (the three lines at the head of block_tiago.sh)"
export TIPI

BLOCCO=""
ARGS=()
for a in "$@"; do
  case "$a" in
    [0-9]*) BLOCCO="$a" ;;
    *)      ARGS+=("$a") ;;
  esac
done
# A block is a power-on and its folder is reopened in append mode
# (INDICE.tsv): no default number, it must be given every time.
[ -n "$BLOCCO" ] || die "the block number is missing. Usage: bash robot/block_tiago.sh 60 --dry-run"
# The numbers reserved for the TIAGo in simulation are 60-69 (decision of 13
# See the header): out of range we warn and go on, because a
# wanted override (for example a mechanical test) is declared in the block's
# NOTE.md, not prevented.
case "$BLOCCO" in
  6[0-9]) ok "block $BLOCCO: in the range 60-69 reserved for the TIAGo in simulation" ;;
  *) warn "block $BLOCCO OUTSIDE 60-69 (reserved for the TIAGo in simulation; 70-79 for the TIAGo robot; 1-32, 40-49 and 21-2x belong to the Pro): a Pro number would reopen its folder in append mode. If it is wanted, write it in the block's NOTE.md" ;;
esac

# The ROS and colcon setup scripts read variables they did not define
# (COLCON_TRACE, AMENT_TRACE_SETUP_FILES): with "set -u" bash stops there. The
# check is turned off for the time of the sources, as in block_sim.sh.
# The workspace setup is ALWAYS sourced, even if ROS_DISTRO is already
# defined: it is the file that carries ROS_DOMAIN_ID=38 (the block of the campaign
# appended only in the simulation container), and a shell that sourced only
# /opt/ros/humble/setup.bash would stay on domain 1.
set +u
WS_TIAGO="${WS_TIAGO:-/opt/tiago_gz_ws}"
[ -f "$WS_TIAGO/install/setup.bash" ] || { set -u; die "simulation workspace not found: $WS_TIAGO/install/setup.bash (are we in the simulation container?)"; }
. "$WS_TIAGO/install/setup.bash"

# The overlay with degrading_node_cpp, built in
# exchange/tmp_build. Without it, the injector silently falls back on the
# Python scripts and the cb_* columns of the guilty node stay empty: cpu_creep
# would be rejected by the preflight, node_cpu_runaway and callback_slowdown
# would not, and they would be lost runs. So here it is an error, not a
# warning.
DEGRADING_WS="${DEGRADING_WS:-/home/${CONTAINER_USER:-user}/exchange/tmp_build}"
[ -f "$DEGRADING_WS/install/setup.bash" ] || { set -u; die "degrading_node_cpp overlay not found: $DEGRADING_WS/install/setup.bash"; }
. "$DEGRADING_WS/install/setup.bash"
set -u
echo "overlay: $DEGRADING_WS"

# The INSTRUMENTED libtracetools (rebuilt, 148 bytes on
# ros_trace_callback_start against the 5 of the silent build in
# /opt/ros/humble/lib, measured with nm -S -D). It serves the degrading_node
# dummy nodes the injector starts during the block: only the processes started
# AFTER this export see it.
TRACETOOLS_LIB="${TRACETOOLS_LIB:-/home/${CONTAINER_USER:-user}/exchange/tracing_build/install/tracetools/lib}"
if [ -d "$TRACETOOLS_LIB" ]; then
  export LD_LIBRARY_PATH="$TRACETOOLS_LIB:${LD_LIBRARY_PATH:-}"
else
  warn "folder of the instrumented libtracetools missing ($TRACETOOLS_LIB): the system one is used"
fi

# ── Seventh trap: two simulations on the same domain ──
# tiago-gz (the user's) and the simulation container of the TIAGo both run with --network host and PAL's
# cyclone_dev_cfg.sh forces ROS_DOMAIN_ID=1 at every source: on domain 1 the
# two simulations see each other (38 nodes, duplicate names, "jump back in
# time" on the two /clock) and every command to the head or the gripper would
# ALSO reach the robot of the other container. The setup of the simulation container carries
# 38. ROS_DOMAIN_ID_TIAGO is the same variable read by prepare_container_tiago.sh
# (which writes the domain at the end of setup.bash and prints it in the
# simulation launch command): whoever changes domain exports it once for both.
DOMAIN_TIAGO="${DOMAIN_TIAGO:-${ROS_DOMAIN_ID_TIAGO:-38}}"
case "${ROS_DOMAIN_ID:-}" in
  "$DOMAIN_TIAGO") ok "ROS_DOMAIN_ID=$ROS_DOMAIN_ID" ;;
  1|'') die "ROS_DOMAIN_ID='${ROS_DOMAIN_ID:-}': it is PAL's domain, shared with the user's container tiago-gz. The block of ${TIAGO_CAMPAIGN:-the campaign} at the end of $WS_TIAGO/install/setup.bash must export ROS_DOMAIN_ID=$DOMAIN_TIAGO" ;;
  *) warn "ROS_DOMAIN_ID=$ROS_DOMAIN_ID, expected $DOMAIN_TIAGO: the simulation must run on the same domain, otherwise the preflight sees 0 nodes" ;;
esac

# ── Is the library the dummy nodes will load the instrumented one? ──
# The first libtracetools.so in LD_LIBRARY_PATH is looked up (it is the one
# the dynamic linker will pick for a new process) and the symbol is measured,
# as enable_tracing_in_container.sh does: 5 bytes = silent, over 100 =
# instrumented.
LIB_VISTA=""
IFS=: read -r -a _dirs <<< "${LD_LIBRARY_PATH:-}"
for d in "${_dirs[@]}"; do
  if [ -n "$d" ] && [ -f "$d/libtracetools.so" ]; then LIB_VISTA="$d/libtracetools.so"; break; fi
done
[ -n "$LIB_VISTA" ] || LIB_VISTA="/opt/ros/humble/lib/libtracetools.so"
H="$(nm -S -D "$LIB_VISTA" 2>/dev/null | awk '/ ros_trace_callback_start$/ {print $2}')"
BYTE_CB=$((16#${H:-0}))
if [ "$BYTE_CB" -gt 100 ]; then
  ok "instrumented libtracetools: $LIB_VISTA (ros_trace_callback_start $BYTE_CB bytes)"
else
  die "SILENT libtracetools: $LIB_VISTA (ros_trace_callback_start $BYTE_CB bytes, more than 100 are needed). The dummy nodes would be born without tracepoints. From the host: bash robot/prepare_container_tiago.sh"
fi
# The simulation, already alive, loaded its copy BEFORE this shell: we look at
# what /move_group (the target of the overt faults) has mapped. It is a hint,
# not a proof: nm reads today's file, not the mapped inode.
PID_MG="$(pgrep -x move_group | head -1)"
if [ -n "$PID_MG" ]; then
  LIB_MG="$(grep -m1 -o '/[^ ]*libtracetools\.so[^ ]*' "/proc/$PID_MG/maps" 2>/dev/null)"
  if [ -n "$LIB_MG" ]; then
    H="$(nm -S -D "$LIB_MG" 2>/dev/null | awk '/ ros_trace_callback_start$/ {print $2}')"
    if [ $((16#${H:-0})) -gt 100 ]; then
      ok "the simulation (move_group pid $PID_MG) has mapped $LIB_MG, instrumented"
    else
      die "the simulation (move_group pid $PID_MG) has mapped $LIB_MG which today is SILENT: relaunch it after replacing the library, otherwise all the cb_* of the stack nodes stay empty"
    fi
  else
    warn "move_group (pid $PID_MG) has no libtracetools in its maps: no tracepoints from the stack"
  fi
else
  warn "no move_group process: is the simulation not up? run_block.sh will say so by counting the nodes"
fi

# ── Was the Python node of the simulation born AFTER rclpy_tracing? ──
# joystick_relay.py (PAL's twist_mux, launched by tiago_bringup) is the rclpy
# node of the TIAGo simulation (measured in the container:
# pgrep -af joystick_relay.py, pid 4262). The rclpy_tracing module enters
# through the rclpy_tracing.pth of the user site when the interpreter starts,
# if the flag file ~/.rclpy_tracing_on exists at that moment: a python3 already
# alive does not reread the site, so a simulation born before
# prepare_container_tiago.sh (step 9: .pth, module, flag file) runs without the
# module and the cb_* of the node stay empty for the whole block, without
# errors. /proc/<pid>/maps cannot be used: a .py module is read with read(),
# not mapped (grep -c rclpy_tracing /proc/4262/maps
# gives 0 even in the process that loaded it). So the birth instant of the
# process (field starttime of /proc/<pid>/stat, in ticks since boot, plus
# btime of /proc/stat) is compared with the most recent date of the three
# files of the module, and its environment is read: RCLPY_TRACING=0 or
# PYTHONNOUSERSITE in the process turn off the .pth (the same checks as
# tools/rclpy_tracing/verify_robot.sh, point b). First, the module must be
# installed and armable in this shell: --check with RCLPY_TRACING removed from
# the environment, because above it is exported as 0 for the collector.
SITE_UTENTE="$(python3 -c 'import site; print(site.getusersitepackages())' 2>/dev/null)"
PTH_RT="$SITE_UTENTE/rclpy_tracing.pth"; MOD_RT="$SITE_UTENTE/rclpy_tracing.py"; SENT_RT="$HOME/.rclpy_tracing_on"
[ -f "$PTH_RT" ] && [ -f "$MOD_RT" ] || die "rclpy_tracing not installed in the site of $(id -un) ($SITE_UTENTE): the Python nodes would emit no callback_start. From the host: bash robot/prepare_container_tiago.sh (step 9), then relaunch the simulation"
[ -f "$SENT_RT" ] || die "flag file $SENT_RT missing: the .pth stays inert and the Python nodes emit no callback_start. From the host: prepare_container_tiago.sh (step 9), then relaunch the simulation"
CHECK_RT="$(env -u RCLPY_TRACING python3 -m rclpy_tracing --check 2>/dev/null | python3 -c '
import json, sys
d = json.load(sys.stdin); s = d.get("state") or {}
ok = d.get("imported_by_pth") and s.get("library", {}).get("ready") and s.get("node_wrapped") and s.get("executor_wrapped")
print("ok" if ok else "no", s.get("library", {}).get("path"), s.get("library", {}).get("reason"))' 2>/dev/null)"
case "$CHECK_RT" in
  ok*) ok "rclpy_tracing installed and armable: ${CHECK_RT#ok }" ;;
  *)   die "rclpy_tracing --check does not pass (${CHECK_RT:-no output}): module, .pth or library not ready. From the host: prepare_container_tiago.sh (steps 8 and 9)" ;;
esac
PID_PY="$(pgrep -f -o 'joystick_relay[.]py' 2>/dev/null)"
if [ -z "$PID_PY" ]; then
  warn "no live joystick_relay.py: the simulation is not up, or it is not the TIAGo's (the Python node comes from tiago_bringup/twist_mux)"
else
  BTIME="$(awk '/^btime/ {print $2}' /proc/stat)"
  TICK="$(getconf CLK_TCK 2>/dev/null || echo 100)"
  # starttime is field 22 of /proc/<pid>/stat; "pid (comm)" is cut away and
  # the 20th remaining field is taken, so a comm with spaces does not shift
  # the fields.
  START_TICK="$(sed 's/.*) //' "/proc/$PID_PY/stat" 2>/dev/null | awk '{print $20}')"
  NATO=$(( BTIME + ${START_TICK:-0} / TICK ))
  PIU_RECENTE="$(stat -c %Y "$PTH_RT" "$MOD_RT" "$SENT_RT" | sort -n | tail -1)"
  ENV_PY="$(tr '\0' '\n' < "/proc/$PID_PY/environ" 2>/dev/null)"
  if [ "$NATO" -lt "$PIU_RECENTE" ]; then
    die "the simulation was born BEFORE rclpy_tracing: relaunch it. joystick_relay.py (pid $PID_PY) started at $(date -d "@$NATO" +%H:%M:%S), the module files (.pth, .py, flag file) are from $(date -d "@$PIU_RECENTE" +%H:%M:%S): a live python3 does not reread the site, so it runs without the module and its cb_* would stay empty"
  elif printf '%s\n' "$ENV_PY" | grep -qx 'RCLPY_TRACING=0'; then
    die "joystick_relay.py (pid $PID_PY) has RCLPY_TRACING=0 in its environment: the .pth does not wrap it (was the simulation started from a collector shell?). Relaunch it from a clean shell, as in the command at the head of this file"
  elif printf '%s\n' "$ENV_PY" | grep -q '^PYTHONNOUSERSITE='; then
    die "joystick_relay.py (pid $PID_PY) has PYTHONNOUSERSITE in its environment: the user site, and the .pth with it, is not read. Relaunch the simulation without that variable"
  elif ! printf '%s\n' "$ENV_PY" | grep -qx "HOME=$HOME"; then
    warn "joystick_relay.py (pid $PID_PY) has a HOME other than $HOME: the flag file and the site it read belong to another home, I cannot tell whether rclpy_tracing is in"
  else
    ok "joystick_relay.py (pid $PID_PY) born at $(date -d "@$NATO" +%H:%M:%S), after the rclpy_tracing files ($(date -d "@$PIU_RECENTE" +%H:%M:%S)), clean environment: the module is in"
  fi
fi

# ── cgroup: writable on the four files and without +cpu in the root ──
# The degrader's fame_cpu writes cpu.max in a child cgroup of the target's: in
# the container the root must be remounted rw by root at every restart
# (without it, seven runs out of seven exited 0 in silence).
# And the fifth trap: a "+cpu" left in the root's cgroup.subtree_control gets
# the injectors killed before the onset, without errors. The degrader sets it
# and removes it by itself (FameCgroup), but if a previous block died badly it
# may be left there.
# The FOUR files, not one: the folder for the mkdir of the child cgroup,
# cgroup.procs to move the pids into it, cgroup.subtree_control for the +cpu,
# cgroup.threads to move the TIDs back on restore (it is the one people forget:
# without it, the run exits rc=5, see prepare_container_tiago.sh step 5).
# A single -w on subtree_control passed with the other three still owned by root.
CG=/sys/fs/cgroup
SUBTREE=$CG/cgroup.subtree_control
NON_SCRIVIBILI=""
for f in "$CG" "$CG/cgroup.procs" "$SUBTREE" "$CG/cgroup.threads"; do
  [ -w "$f" ] || NON_SCRIVIBILI="$NON_SCRIVIBILI $f"
done
if [ -z "$NON_SCRIVIBILI" ]; then
  ok "cgroup: the four files are writable by $(id -un)"
else
  die "cgroup not delegated to $(id -un), not writable:$NON_SCRIVIBILI. From the host: docker exec -u root <container> bash -c 'mount -o remount,rw /sys/fs/cgroup && chown user /sys/fs/cgroup /sys/fs/cgroup/cgroup.procs $SUBTREE /sys/fs/cgroup/cgroup.threads' (it is step 5 of prepare_container_tiago.sh)"
fi
CONTENUTO_SUBTREE="$(tr -d '\n' < "$SUBTREE")"
case " $CONTENUTO_SUBTREE " in
  *" cpu "*) die "the root's cgroup.subtree_control contains '$CONTENUTO_SUBTREE': with +cpu on the root the injectors die before the onset (fifth trap). Remedy: echo -cpu > $SUBTREE" ;;
  "  ") ok "cgroup: the root's subtree_control is empty" ;;
  *) warn "the root's cgroup.subtree_control is not empty ('$CONTENUTO_SUBTREE'): it is not cpu, but find out who put it there" ;;
esac

# ── lttng: user's sessiond, no orphan relayd, a test create ──
# Copied from sim_session.sh (lines 311-347, measured in
# simulation): the daemon is missing at every restart, an orphan relayd jams the
# first create, and a sessiond alive but jammed only shows with a test
# create/destroy. A ROOT sessiond captures the user's sessions:
# prepare_container_tiago.sh removes it, here we only check.
if pgrep -x lttng-sessiond -u 0 >/dev/null 2>&1; then
  die "there is a root lttng-sessiond (pid $(pgrep -x lttng-sessiond -u 0 | head -1)): it would capture the user's sessions. From the host: docker exec -u root <container> pkill -u root -x lttng-sessiond"
fi
if ! pgrep -x lttng-sessiond -u "$(id -u)" >/dev/null 2>&1; then
  warn "lttng-sessiond not running, starting it"
  lttng-sessiond --daemonize >/dev/null 2>&1
  sleep 3
  pgrep -x lttng-sessiond -u "$(id -u)" >/dev/null 2>&1 || die "cannot start lttng-sessiond: without it, every recording comes out empty"
fi
if pgrep -x lttng-relayd >/dev/null 2>&1; then
  warn "orphan lttng-relayd found: removing it (ghost of a previous crash)"
  pkill -9 -x lttng-relayd 2>/dev/null; sleep 1
  pgrep -x lttng-relayd >/dev/null 2>&1 && die "the orphan relayd does not die: restart the container"
fi
if timeout 10 lttng create preflight_$$ --snapshot >/dev/null 2>&1; then
  lttng destroy preflight_$$ >/dev/null 2>&1
  ok "lttng-sessiond running (pid $(pgrep -x lttng-sessiond -u "$(id -u)" | head -1)), test create/destroy ok"
else
  lttng destroy preflight_$$ >/dev/null 2>&1
  die "lttng does not answer the test create: jammed daemons. Remedy: pkill -9 lttng-sessiond lttng-relayd and relaunch, or restart the container"
fi

# The ros2cli daemon keeps a list of nodes that can be stale (nodes of a
# previous simulation, or of the wrong domain): it is stopped, and the first
# "ros2 node list" of the preflight rebuilds it from the live graph.
ros2 daemon stop >/dev/null 2>&1 || true

echo
echo "block $BLOCCO on the TIAGo (simulation container): $(echo "$TIPI" | wc -w) types"
echo "   types    : $TIPI"
echo "   robot    : $ROBOT (catalogue ${TARGETS:-robot default}, background ${SCENARIO:-robot default})"
echo "   collector: $COLLECTOR_DIR"
echo "   output   : $OUT_BASE"
echo "   run      : ${PRE_MIN:-4}+${POST_MIN:-4} min per run, baseline ${BASELINE_MIN:-15} min, sonde=$SONDE"
echo

exec bash "$SCRIPT_DIR/run_block.sh" "$BLOCCO" ${ARGS+"${ARGS[@]}"}
