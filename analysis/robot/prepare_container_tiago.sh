#!/usr/bin/env bash
# prepare_container_tiago.sh: brings the container of the TIAGo campaign up to "ready for a trace".
#
# WHY IT EXISTS. The simulation container of the TIAGo is born from the image
# tiago-gz-sim:alum-25.01, the same as the user's tiago-gz container, and as it is it CANNOT
# record a block: the six environment traps listed between and
# (64 MB shm, ulimit, silent tracetools, root cgroups, cgroup.subtree_control with +cpu, different
# uid between collector and nodes) plus a seventh found (the two containers
# share the loopback and DDS domain 1, see step 10) all do the same damage: the recording starts,
# gives no errors, and the data are useless. This script puts everything back in place, it is
# idempotent (it can be rerun as many times as you like, also after a restart of the container,
# which loses the cgroup delegation) and prints READY/NO for every check.
#
# It does NOT launch the simulation, and neither does block_tiago.sh: the user launches it BY HAND,
# AFTER this script has ended with "checks NO: 0", with the exact command printed at the end
# (docker exec -u user ... source of the workspace, export ROS_DOMAIN_ID, nohup ros2 launch ...).
# The order is mandatory: prepare_container_tiago.sh -> simulation by hand -> block_tiago.sh, because
# a live process rereads neither the libtracetools replaced in step 8 nor the Python site of step
# 9: a simulation born before runs with the silent library and without rclpy_tracing, and the
# block records empty cb_* without errors (block_tiago.sh recognises it and stops). If this script
# is rerun with the simulation alive, the last check says whether it must be relaunched.
#
# USAGE (on the host, as a user in the docker group, from the repository):
#   bash robot/prepare_container_tiago.sh
# Environment variables, with the defaults of the docker run:
#   CONTAINER_TIAGO=<container>  IMAGE_TIAGO=tiago-gz-sim:alum-25.01  EXCH_TIAGO=<exchange folder of the host>
#   ROS_DOMAIN_ID_TIAGO=38  (the DDS domain of the TIAGo campaign, see step 10; block_tiago.sh reads the same variable)
# Exits with the number of NO checks (0 = everything READY).

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$SCRIPT_DIR/machine_env.sh"
for v in CONTAINER_TIAGO EXCHANGE_COPY TIAGO_CAMPAIGN; do
  [ -n "${!v:-}" ] || { echo "STOP: $v is not set: name the local file of the machines in AUSCULT_ROBOT_ENV (example: robot/machine.example.env)"; exit 1; }
done
CONTAINER="$CONTAINER_TIAGO"
IMMAGINE="${IMAGE_TIAGO:-tiago-gz-sim:alum-25.01}"
EXCH="${EXCH_TIAGO:-$HOME/exchange}"
DOMINIO="${ROS_DOMAIN_ID_TIAGO:-38}"

# The two parts of the repository on the host: this script sits in analysis/robot, the collector is
# collector/, the sibling of analysis/, as in block_sim.sh.
REPO_DIR="${REPO_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
COLLECTOR_DIR="${COLLECTOR_DIR:-$(cd "$REPO_DIR/.." && pwd)/collector}"

# Guard: never from the copy in exchange/<copy>. Step 4 does rsync --delete of REPO_DIR and
# COLLECTOR_DIR into $EXCH/$EXCHANGE_COPY: launched from the copy, rsync would copy the folder onto
# itself (source and destination coincide) and the container's working copy would have to be
# redone. The resolved paths are compared (readlink -f), so a symbolic link does not fool the check.
COPIA_EXCH="$(readlink -f "$EXCH/$EXCHANGE_COPY" 2>/dev/null || echo "$EXCH/$EXCHANGE_COPY")"
for d in "$REPO_DIR" "$COLLECTOR_DIR"; do
  case "$(readlink -f "$d")/" in
    "$COPIA_EXCH"/*) echo "STOP: launch it from the repo in Documents, not from the copy ($d is under $COPIA_EXCH): rsync would copy the folder onto itself"; exit 1 ;;
  esac
done

# Inside the container the exchange is mounted here (docker run -v $EXCH:/home/<user>/exchange:rw).
EXCH_C=/home/${CONTAINER_USER:-user}/exchange
# The tracetools rebuilt with tracing on (humble branch of ros2_tracing, colcon build of
# "LTTng found: tracing enabled"), already in the exchange.
TRACETOOLS_OK="$EXCH_C/tracing_build/install/tracetools/lib/libtracetools.so"
# The overlay with degrading_node_cpp built.
OVERLAY_C="$EXCH_C/tmp_build/install"
# The rclpy_tracing module, in the working copy of the collector inside the exchange.
RCLPY_TR_C="$EXCH_C/$EXCHANGE_COPY/collector/tools/rclpy_tracing"
# The file the container source runs last: that is where the DDS domain goes.
SETUP_C=/opt/tiago_gz_ws/install/setup.bash

as_root() { docker exec -u root "$CONTAINER" bash -c "$1"; }
as_user() { docker exec -u user "$CONTAINER" bash -c "$1"; }

ESITI=()
NO=0
mark() {   # mark "name" 0|1 "detail"
  if [ "$2" -eq 0 ]; then ESITI+=("READY   $1: $3"); else ESITI+=("NO      $1: $3"); NO=$((NO + 1)); fi
}
step() { echo; echo "== $*"; }

# ---------------------------------------------------------------------------------------------
step "1/13 does the container $CONTAINER exist?"
# EXACTLY the docker run, line by line:
#   --network host      the simulation and the collector speak DDS on the host loopback
#   --gpus all + the three variables __NV/__GLX/__EGL   Gazebo rendering goes to the GPU
#   --shm-size=2g       third trap: with the default 64 MB LTTng discards the
#                       events in silence and the trace contains only "metadata"
#   --ulimit nofile=65536:524288   fourth trap: 37 sessions lost to open files
#   --cap-add SYS_ADMIN + apparmor=unconfined   needed to remount /sys/fs/cgroup writable
#                       (step 5) and for the cgroups of the CPU overt faults
#   LOCAL_USER_ID=5001  the entrypoint creates 'user' with the same uid as the user on the host:
#                       sixth trap, collector and nodes must have the same uid or the merge of
#                       the traces fails and cb_count stays empty
#   IGN_PARTITION       separates Gazebo's transport from that of the tiago-gz container
#   ROS_LOCALHOST_ONLY=1   for DDS; note that PAL's cyclone_dev_cfg.sh hook resets it at every
#                       source, it is cyclone_config.xml that keeps DDS on "lo" only
if ! docker container inspect "$CONTAINER" >/dev/null 2>&1; then
  echo "   does not exist: creating it"
  docker run -dit --name "$CONTAINER" --network host --gpus all --shm-size=2g \
    --ulimit nofile=65536:524288 --cap-add SYS_ADMIN --security-opt apparmor=unconfined \
    -v "$EXCH:$EXCH_C:rw" \
    -e __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json \
    -e LOCAL_USER_ID="$(id -u)" -e LOCAL_GROUP_ID="$(id -g)" -e LOCAL_GROUP_NAME="$(id -gn)" \
    -e IGN_PARTITION="${CONTAINER}-campagna" -e ROS_LOCALHOST_ONLY=1 \
    -e __NV_PRIME_RENDER_OFFLOAD=1 -e __GLX_VENDOR_LIBRARY_NAME=nvidia \
    -e NVIDIA_DRIVER_CAPABILITIES=all -e NVIDIA_VISIBLE_DEVICES=all \
    "$IMMAGINE" bash || { echo "docker run failed"; exit 1; }
else
  echo "   exists"
fi

step "2/13 is the container running?"
# After a restart of the host the container stays stopped and every docker exec fails with an
# unclear message; and when it restarts it loses the cgroup delegation (step 5), so the rest of
# the script must be redone anyway.
if [ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER")" != "true" ]; then
  echo "   stopped: starting it"; docker start "$CONTAINER" >/dev/null || { echo "docker start failed"; exit 1; }
else
  echo "   running"
fi
# The entrypoint /gz_entrypoint.sh creates the user 'user' from LOCAL_USER_ID at the first
# start: a few seconds, and without waiting the docker exec -u user exit with "unable to find
# user".
for i in $(seq 1 30); do as_root 'id user' >/dev/null 2>&1 && break; sleep 1; done
as_root 'id user' >/dev/null 2>&1 || { echo "the user 'user' does not appear in the container"; exit 1; }

step "3/13 no block recording in the container?"
# Step 4 regenerates with --delete the copy run_block.sh is running and step 11 deletes
# /var/run/lttng and the spawner lock: done with a block alive they break the recording without
# errors. We look for run_block.sh or the collector (run_block.sh starts it as "python3 -m
# ros2_collector"). The square brackets in the pattern are needed because the "bash -c" of the
# docker exec carries the pattern itself in its own command line and pgrep -f would find itself
# (without them, the pid found was the shell of the check).
IN_CORSO="$(as_user "pgrep -af 'run_block[.]sh|-m ros2_collecto[r]'" 2>/dev/null)"
if [ -n "$IN_CORSO" ]; then
  echo "   STOP: a block is recording: no rsync and no cleaning now"
  echo "$IN_CORSO" | sed 's/^/   /'
  exit 1
fi
echo "   none"

step "4/13 rsync of the two repos into $EXCH/$EXCHANGE_COPY"
# The working copy the container sees. It goes BEFORE rclpy_tracing (step 9), which is installed
# precisely from this copy. The exclusions are those of the context: --delete
# does not enter the excluded folders, so experiments/results and the results recorded in the
# container stay; the sibling folders (risultati_prova, prova_traccia) are not touched because
# rsync deletes only inside the two destinations.
rsync -a --delete --exclude .venv --exclude '*/.venv' --exclude .git --exclude __pycache__ \
  --exclude 'experiments/results' --exclude traces --exclude 'dataset*' --exclude ycb-benchmarks \
  --exclude aws --exclude awscliv2.zip --exclude build --exclude '*/visualizer' \
  "$REPO_DIR" "$COLLECTOR_DIR" "$EXCH/$EXCHANGE_COPY/" \
  && echo "   done" || echo "   rsync reported errors (rc=$?)"

step "5/13 cgroup v2 writable and delegated to user"
# Trap: /sys/fs/cgroup belongs to root, the degrader's mkdir returns EACCES, it
# falls back on the competing processes and the CPU starvation does NOT bite (measured:
# /move_group from 12.78% to 13.06%). The FOUR files, and cgroup.threads is the one people
# forget: without it, the restore does not move the TIDs back and the run exits rc=5. The
# delegation does not survive a restart of the container. Fifth trap: +cpu left in
# cgroup.subtree_control makes the injectors end before the onset (bench from 62 OK to 48 OK):
# it must stay EMPTY, the degrader turns it on and off by itself.
as_root '
  mount | grep " /sys/fs/cgroup " | grep -q "(rw" || mount -o remount,rw /sys/fs/cgroup
  chown user /sys/fs/cgroup /sys/fs/cgroup/cgroup.procs /sys/fs/cgroup/cgroup.subtree_control /sys/fs/cgroup/cgroup.threads
  grep -q cpu /sys/fs/cgroup/cgroup.subtree_control && echo "-cpu" > /sys/fs/cgroup/cgroup.subtree_control
  echo "   mount: $(mount | grep " /sys/fs/cgroup " | grep -o "([a-z,]*" | cut -c1-4)  subtree_control=[$(cat /sys/fs/cgroup/cgroup.subtree_control)]"'

step "6/13 apt packages: lttng-tools liblttng-ust-dev babeltrace2 stress-ng"
# First trap: the image has no LTTng. stress-ng is used by the load overt faults.
# The container network reaches the Ubuntu and PAL repos (checked).
as_root '
  manca=""
  for c in lttng lttng-sessiond babeltrace2 stress-ng; do command -v "$c" >/dev/null || manca="$manca $c"; done
  dpkg -s liblttng-ust-dev >/dev/null 2>&1 || manca="$manca liblttng-ust-dev"
  if [ -n "$manca" ]; then
    echo "   missing:$manca, installing"
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq >/dev/null 2>&1
    apt-get install -y -qq --no-install-recommends lttng-tools liblttng-ust-dev babeltrace2 stress-ng >/dev/null 2>&1 && echo "   installed" || echo "   apt-get install FAILED"
  else
    echo "   already there: $(lttng --version | head -1)"
  fi'

step "7/13 python3: yaml and psutil"
# The preflight and the injectors of the collector import both; the image has them (5.4.1 and
# 5.9.0), the check stays for a different image.
as_root 'python3 -c "import yaml, psutil" 2>/dev/null && echo "   present" || { echo "   missing, installing"; export DEBIAN_FRONTEND=noninteractive; apt-get install -y -qq --no-install-recommends python3-yaml python3-psutil >/dev/null 2>&1; }'

step "8/13 instrumented libtracetools.so in place of the silent one"
# Second trap: the libtracetools.so of the ROS 2 binaries is built WITHOUT
# tracing, the functions weigh 5 bytes (just ret). librclcpp.so already has the references
# U ros_trace_callback_start, so replacing this single library is enough: the rebuilt one weighs
# 0x94 = 148 bytes on ros_trace_callback_start and exports the same 31 T symbols (measured with
# nm -S -D, no ABI regression). It goes into /opt/ros/humble/lib and not into
# LD_LIBRARY_PATH because this way the processes that do not go through the collector shell see
# it too (the simulation, the Python nodes). The original stays next to it as .muta.
as_root '
  # The hexadecimal number of nm is converted in bash: mawk has no strtonum.
  hexsize() { nm -S -D "$1" 2>/dev/null | awk "/ ros_trace_callback_start\$/ {print \$2}"; }
  inst=$((16#$(hexsize /opt/ros/humble/lib/libtracetools.so || echo 0)))
  if [ "$inst" -lt 100 ]; then
    [ -f /opt/ros/humble/lib/libtracetools.so.muta ] || cp -p /opt/ros/humble/lib/libtracetools.so /opt/ros/humble/lib/libtracetools.so.muta
    cp '"$TRACETOOLS_OK"' /opt/ros/humble/lib/libtracetools.so && echo "   replaced (it was $inst bytes)"
    inst=$((16#$(hexsize /opt/ros/humble/lib/libtracetools.so || echo 0)))
  fi
  nT=$(nm -D /opt/ros/humble/lib/libtracetools.so | grep -c " T ")
  echo "   ros_trace_callback_start: $inst bytes, T symbols: $nT"'

step "9/13 rclpy_tracing in the user site of user"
# The Python nodes (joystick_relay.py in the TIAGo sim) emit no callback_start by themselves: the
# module wraps them without touching them (COLL/tools/rclpy_tracing, README). It is installed as
# user because the nodes read the user's site; expected md5 88f847d7e0fcf5d4f7662f8af78a2bd4,
# version 2.0.0, the English translation of version 1.0.0 (md5 8e2e87fb48f123dcf517a849a1c2c8be,
# the one that recorded the data) with the same events. The default flag file
# (slots=1 reemit=0 log=0 symbol=1 skip_node_prefix=collector_,_ros2cli) is the one used on the
# Pro. A live python3 does not reread the site: the nodes must be (re)launched AFTER this step.
as_user '
  SITE=$(python3 -c "import site; print(site.getusersitepackages())")
  vuole=$(md5sum '"$RCLPY_TR_C"'/rclpy_tracing.py | cut -d" " -f1)
  ha=$(md5sum "$SITE/rclpy_tracing.py" 2>/dev/null | cut -d" " -f1)
  if [ "$ha" != "$vuole" ] || [ ! -f "$SITE/rclpy_tracing.pth" ]; then
    bash '"$RCLPY_TR_C"'/install_in_home.sh --install | sed "s/^/   /"
  else
    echo "   already installed, md5 $ha"
  fi
  [ -f "$HOME/.rclpy_tracing_on" ] && echo "   flag file present" || bash '"$RCLPY_TR_C"'/install_in_home.sh --on | sed "s/^/   /"'

step "10/13 separate DDS domain: ROS_DOMAIN_ID=$DOMINIO after the source"
# Seventh trap, measured: tiago-gz (the user's) and this container both run
# with --network host, PAL's cyclone_config.xml limits DDS to "lo" (no multicast, localhost peer)
# and the hook /opt/pal/alum/share/cyclone_dev_cfg/environment/cyclone_dev_cfg.sh (lines 11-23)
# resets ROS_LOCALHOST_ONLY and forces ROS_DOMAIN_ID=1 at EVERY source. With both simulations on,
# "ros2 node list --count-nodes" gave 38 with the duplicate-names warning, and the log of the TIAGo
# sim filled up with "Detected jump back in time" for the two /clock; every command to
# /head_controller would have reached both robots. The hook skips if CYCLONEDDS_URI is already
# set, but a docker exec does not add variables to a container already created, so the override
# goes into the last file of the source chain, which the shells of the recipe ("source
# /opt/tiago_gz_ws/install/setup.bash; ...") read anyway. Only in this container: tiago-gz is
# not touched. To go back, remove the block between the two markers. After a domain change the
# simulation must be relaunched.
# The block below is written as is into the container's setup.bash (its first marker line is
# what this step looks for), so its text is kept as it was.
BLOCCO_TMP="$EXCH/$EXCHANGE_COPY/dominio_dds_tiago.bash"
cat > "$BLOCCO_TMP" <<BLOCCO

# --- $TIAGO_CAMPAIGN (aggiunto da robot/prepare_container_tiago.sh) ---
# The two simulation containers run with --network host, so they share the
# loopback: cyclone_config.xml of PAL limits DDS to "lo" and the hook
# cyclone_dev_cfg.sh (line 20) sets ROS_DOMAIN_ID=1 at every source. With the
# same domain the two simulators see each other (38 nodes counted, a warning of
# duplicate names, two /clock and "jump back in time" in the log) and every
# command to /head_controller would reach both robots. The domain $DOMINIO
# keeps the campaign of the TIAGo on a DDS network of its own.
export ROS_DOMAIN_ID=$DOMINIO
# --- fine $TIAGO_CAMPAIGN ---
BLOCCO
as_root '
  if grep -q "^# --- '"$TIAGO_CAMPAIGN"'" '"$SETUP_C"'; then
    if grep -q "^export ROS_DOMAIN_ID='"$DOMINIO"'$" '"$SETUP_C"'; then echo "   block already there"
    else sed -i "s/^export ROS_DOMAIN_ID=[0-9]*$/export ROS_DOMAIN_ID='"$DOMINIO"'/" '"$SETUP_C"'; echo "   domain updated to '"$DOMINIO"'"; fi
  else
    cat '"$EXCH_C"'/'"$EXCHANGE_COPY"'/dominio_dds_tiago.bash >> '"$SETUP_C"' && echo "   block appended to '"$SETUP_C"'"
  fi'
rm -f "$BLOCCO_TMP"

step "11/13 root leftovers"
# A root lttng-sessiond (or its sockets in /var/run/lttng and /root/.lttng) captures the
# registrations of the applications and the sessions created by user see no tracepoint, without
# errors. The ros2_control spawner lock stays after a Gazebo crash and makes "spawner" fail with
# "another instance is running".
as_root '
  pkill -u root -x lttng-sessiond 2>/dev/null && echo "   stopped a root lttng-sessiond"
  rm -rf /root/.lttng /var/run/lttng /tmp/ros2-control-controller-spawner.lock
  echo "   cleaned /root/.lttng /var/run/lttng /tmp/ros2-control-controller-spawner.lock"'

step "12/13 user's lttng-sessiond"
# The collector creates the sessions as user: the daemon must be its own. Starting it here avoids
# the registration delay of the first session. No session is created.
as_user 'pgrep -x -u user lttng-sessiond >/dev/null && echo "   already running, pid $(pgrep -x -u user lttng-sessiond | head -1)" || { lttng-sessiond --daemonize && sleep 2 && echo "   started, pid $(pgrep -x -u user lttng-sessiond | head -1)"; }'

step "13/13 final checks"
# Every line measures the real state of the container, not the one the steps above should have
# left: it is the only way to notice a docker exec that failed halfway.
v=$(docker inspect -f '{{.HostConfig.ShmSize}}' "$CONTAINER");            mark "shm 2G" "$([ "$v" = 2147483648 ]; echo $?)" "$v bytes"
v=$(as_user 'ulimit -n' 2>/dev/null | tr -d '[:space:]');              mark "ulimit -n 65536" "$([ "$v" = 65536 ]; echo $?)" "$v"
v=$(as_root 'mount | grep " /sys/fs/cgroup " | grep -o "([a-z]*" | head -1' 2>/dev/null); mark "cgroup rw" "$([ "$v" = "(rw" ]; echo $?)" "$v"
v=$(as_user '[ -w /sys/fs/cgroup ] && [ -w /sys/fs/cgroup/cgroup.procs ] && [ -w /sys/fs/cgroup/cgroup.subtree_control ] && [ -w /sys/fs/cgroup/cgroup.threads ] && echo si || echo no' 2>/dev/null); mark "cgroup delegated to user (4 files)" "$([ "$v" = si ]; echo $?)" "$v"
v=$(as_root 'cat /sys/fs/cgroup/cgroup.subtree_control' 2>/dev/null);   mark "subtree_control empty" "$([ -z "$v" ]; echo $?)" "[$v]"
v=$(as_root 'command -v lttng lttng-sessiond babeltrace2 stress-ng | wc -l' 2>/dev/null | tr -d '[:space:]'); mark "lttng, sessiond, babeltrace2, stress-ng" "$([ "$v" = 4 ]; echo $?)" "$v/4 executables"
v=$(as_root 'H=$(nm -S -D /opt/ros/humble/lib/libtracetools.so | awk "/ ros_trace_callback_start\$/ {print \$2}"); echo $((16#${H:-0}))' 2>/dev/null); mark "instrumented libtracetools (148 bytes)" "$([ "$v" = 148 ]; echo $?)" "ros_trace_callback_start=$v bytes"
v=$(as_user 'source '"$SETUP_C"' >/dev/null 2>&1; python3 -m rclpy_tracing --check 2>/dev/null | python3 -c "
import json,sys
d=json.load(sys.stdin); s=d.get(\"state\") or {}
ok=d.get(\"imported_by_pth\") and s.get(\"library\",{}).get(\"ready\") and s.get(\"node_wrapped\") and s.get(\"executor_wrapped\")
print(\"ok\" if ok else \"no\", s.get(\"library\",{}).get(\"path\"), s.get(\"rclpy_version\"))"' 2>/dev/null); mark "rclpy_tracing --check" "$([ "${v%% *}" = ok ]; echo $?)" "$v"
v=$(as_user 'md5sum $(python3 -c "import site; print(site.getusersitepackages())")/rclpy_tracing.py 2>/dev/null | cut -d" " -f1'); mark "rclpy_tracing.py md5 of version 2.0.0" "$([ "$v" = 88f847d7e0fcf5d4f7662f8af78a2bd4 ]; echo $?)" "$v"
v=$(as_root 'python3 -c "import yaml, psutil; print(yaml.__version__, psutil.__version__)"' 2>/dev/null); mark "python3 yaml and psutil" "$([ -n "$v" ]; echo $?)" "$v"
v=$(as_user 'source '"$SETUP_C"' >/dev/null 2>&1; source '"$OVERLAY_C"'/setup.bash >/dev/null 2>&1; p=$(ros2 pkg prefix degrading_node_cpp 2>/dev/null); [ -x "$p/lib/degrading_node_cpp/degrading_node" ] && echo "$p"' 2>/dev/null); mark "degrading_node_cpp overlay" "$([ -n "$v" ]; echo $?)" "${v:-not found}"
v=$(as_user 'source '"$SETUP_C"' >/dev/null 2>&1; echo "$ROS_DOMAIN_ID"' 2>/dev/null | tr -d '[:space:]'); mark "ROS_DOMAIN_ID=$DOMINIO after the source" "$([ "$v" = "$DOMINIO" ]; echo $?)" "$v"
v=$(as_user 'pgrep -x -u user lttng-sessiond | head -1' 2>/dev/null | tr -d '[:space:]'); mark "user's lttng-sessiond running" "$([ -n "$v" ]; echo $?)" "pid ${v:-none}"
v=$(as_user 'lttng list 2>&1 | tail -1' 2>/dev/null);                  mark "no leftover lttng session" "$(echo "$v" | grep -q "no available" ; echo $?)" "$v"
v=$(as_user 'ls '"$EXCH_C/$EXCHANGE_COPY"'/analysis/robot/run_block.sh '"$EXCH_C/$EXCHANGE_COPY"'/collector/tools/rclpy_tracing/rclpy_tracing.py 2>/dev/null | wc -l' | tr -d '[:space:]'); mark "copies in exchange/$EXCHANGE_COPY seen by the container" "$([ "$v" = 2 ]; echo $?)" "$v/2 test files"
# Space: a 168-minute block weighs about 23 GB (measured in the container:
# 134.6 MB/min on block 101, 119 on 102, 140 on the baseline alone, 1819 MB in 780 s;
# run_block.sh estimates 94 from the August line, which underestimates here). The results go to
# OUT_BASE, inside the exchange (block_tiago.sh: $EXCH/$EXCHANGE_COPY/risultati_prova), so that
# filesystem is measured.
GB_BLOCCO=23
v=$(df -BG --output=avail "$EXCH" 2>/dev/null | tail -1 | tr -dc '0-9'); mark "space in $EXCH for at least one block ($GB_BLOCCO GB)" "$([ "${v:-0}" -ge "$GB_BLOCCO" ]; echo $?)" "${v:-?} GB free, about $(( ${v:-0} / GB_BLOCCO )) blocks of 168 min at $GB_BLOCCO GB each"
# Live simulation: was it born AFTER the library (step 8) and the three rclpy_tracing files
# (step 9)? A live process rereads neither; block_tiago.sh redoes the same check and stops, here it
# is said at once. Birth = btime of /proc/stat + starttime (field 22 of /proc/<pid>/stat) / CLK_TCK.
v=$(as_user 'PID=$(pgrep -f -o "tiago_gazebo[.]launch[.]py"); [ -n "$PID" ] || { echo "spenta"; exit 0; }
  NATO=$(( $(awk "/^btime/ {print \$2}" /proc/stat) + $(sed "s/.*) //" /proc/$PID/stat | awk "{print \$20}") / $(getconf CLK_TCK) ))
  SITE=$(python3 -c "import site; print(site.getusersitepackages())")
  REC=$(stat -c %Y "$SITE/rclpy_tracing.pth" "$SITE/rclpy_tracing.py" "$HOME/.rclpy_tracing_on" /opt/ros/humble/lib/libtracetools.so 2>/dev/null | sort -n | tail -1)
  if [ "$NATO" -ge "${REC:-0}" ]; then echo "viva (pid $PID, born $(date -d @$NATO +%H:%M:%S), after library and module of $(date -d @${REC:-0} +%H:%M:%S))"; else echo "MUST BE RELAUNCHED: pid $PID born $(date -d @$NATO +%H:%M:%S), before library or module of $(date -d @${REC:-0} +%H:%M:%S)"; fi' 2>/dev/null)
SIM_STATO=altro
case "$v" in
  spenta) SIM_STATO=spenta; mark "simulation" 0 "off: launch it now with the command below" ;;
  viva*)  SIM_STATO=viva;   mark "simulation born after library and rclpy_tracing" 0 "alive ${v#viva }" ;;
  *)      mark "simulation born after library and rclpy_tracing" 1 "${v:-could not read /proc in the container}" ;;
esac

echo
echo "==================== SUMMARY $CONTAINER ===================="
printf '%s\n' "${ESITI[@]}"
echo "checks NO: $NO"
echo
# The launch command, always printed: the domain variant is the same block_tiago.sh requires
# (DOMAIN_TIAGO, which reads ROS_DOMAIN_ID_TIAGO like this script, default 38). The workspace
# source already carries the domain from the block of the campaign of step 10, the explicit export
# after the source is belt and braces: if the block at the end of setup.bash were missing, the
# cyclone_dev_cfg.sh hook would leave the simulation on domain 1 together with the user's.
# With nohup and "&" the docker exec returns at once; the log is in /tmp/sim_tiago.log inside the
# container.
if [ "$NO" -ne 0 ]; then
  echo "with $NO NO checks the simulation must not be launched; once they are fixed, the command is:"
elif [ "$SIM_STATO" = viva ]; then
  echo "READY: the simulation is already alive and born after library and module, go on with block_tiago.sh in the container; to relaunch it, from the host:"
else
  echo "READY: now the simulation, by hand, from the host (then block_tiago.sh inside the container):"
fi
echo "  docker exec -u user $CONTAINER bash -c 'source $SETUP_C; export ROS_DOMAIN_ID=$DOMINIO; nohup ros2 launch tiago_gazebo tiago_gazebo.launch.py gazebo_version:=gazebo world_name:=empty gzclient:=False > ${SIM_LOG:-/tmp/sim_tiago.log} 2>&1 &'"
echo "  (a simulation already alive but born before this script must be stopped first: docker exec -u user $CONTAINER pkill -f 'tiago_gazebo[.]launch[.]py')"
exit "$NO"
