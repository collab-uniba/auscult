#!/usr/bin/env bash
# run_session.sh: runs ONE collection session end to end.
#
# It ties together the four pieces that until now had to be launched by hand
# and remembered one by one:
#   1. provenance       capture_provenance.py  (hardware, simulator, fingerprint)
#   2. collector        ros2_collector
#   3. scenario         orchestrator_v2.py     (commands to the robot + phases)
#   4. extra load       hri_inference_node.py  (session C only)
# and at the end it writes a manifest with everything needed to read the
# session again six months from now.
#
# Why it exists: without provenance nobody knows whether two sessions are
# comparable. In the repo 199 Gazebo Classic sessions taken on the simulation laptop
# live next to a container running Ignition Fortress on another machine, and
# nothing flags it. Here the compatibility fingerprint makes it explicit.
#
# USAGE
#   bash run_session.sh A                     # idle 130 min
#   bash run_session.sh B                     # safe motion 60 min
#   bash run_session.sh C                     # HRI with inference 60 min
#   bash run_session.sh D                     # like A, another power-on
#   bash run_session.sh B --dry-run           # test without commanding the robot
#   DURATION_OVERRIDE=120 bash run_session.sh B   # short version, to try it out
#
# VARIABLES
#   COLLECTOR_DIR   default collector/ of the repository, next to analysis/
#   REPO_DIR        default: the parent of the folder of this script
#   OUT_BASE        default $REPO_DIR/experiments/results/sessions
#   SCENARIO_DIR    default: the scenarios/ of the baseline_orchestrator in the repo
#
# BLOCKING PREREQUISITE
#   Plan 0 must have passed on this machine:
#       bash experiments/realistic_anomalies/session0_collector_check.sh
#   (that script is not part of the current layout of the repository.)
#   If it has not passed, the data will not be usable and this script says so.

set -uo pipefail

SESSION="${1:-}"
shift || true
EXTRA_ARGS=("$@")

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
. "$SCRIPT_DIR/machine_env.sh"
COLLECTOR_DIR="${COLLECTOR_DIR:-$(cd "$REPO_DIR/.." && pwd)/collector}"
OUT_BASE="${OUT_BASE:-$REPO_DIR/experiments/results/sessions}"
SCENARIO_DIR="${SCENARIO_DIR:-$REPO_DIR/ros2/baseline_orchestrator/scenarios}"
ORCH="$REPO_DIR/ros2/baseline_orchestrator/baseline_orchestrator/orchestrator_v2.py"
PROV="$SCRIPT_DIR/capture_provenance.py"
HRI="$SCRIPT_DIR/hri_inference_node.py"
PRESENCE="$SCRIPT_DIR/hri_presence_logger.py"

RED=$'\033[0;31m'; GRN=$'\033[0;32m'; YEL=$'\033[0;33m'; BLD=$'\033[1m'; NC=$'\033[0m'
say()  { echo "${BLD}==${NC} $*"; }
ok()   { echo "   ${GRN}ok${NC}   $*"; }
warn() { echo "   ${YEL}!${NC}    $*"; }
die()  { echo "   ${RED}STOP${NC} $*"; exit 1; }

# DESC goes into the provenance note (provenance_pre.json): its values are
# kept as they were.
CREEP_ON=0
HRI_ON_ENV="${HRI_ON:-}"
case "$SESSION" in
  A) SCEN="session_a_idle_130min";      DESC="idle pulito 130 min";           HRI_ON=0 ;;
  B) SCEN="session_b_safe_motion_60min"; DESC="movimento sicuro 60 min";       HRI_ON=0 ;;
  C) SCEN="session_c_hri_60min";        DESC="HRI con inferenza 60 min";      HRI_ON=1 ;;
  D) SCEN="session_d_idle_control_45min"; SCEN_RICADUTA="session_a_idle_130min"
     DESC="idle di controllo, altra accensione"; HRI_ON=0 ;;
  E) SCEN="__generato__";               DESC="creep (degrado lento)";          HRI_ON=0; CREEP_ON=1 ;;
  *) echo "Usage: bash run_session.sh {A|B|C|D|E} [--dry-run] [other orchestrator flags]"
     echo "  A  clean idle 130 min        (calibration + LTTng validation beyond 120 min)"
     echo "  B  safe motion 60 min        (5 regimes, each visited twice)"
     echo "  C  HRI with inference 60 min (2 regimes, 3 episodes each)"
     echo "  D  control idle, another power-on (comparison between power-ons)"
     echo "  E  creep: slow degradation with ground truth (see run_creep_battery.sh)"
     echo
     echo "General variables:"
     echo "  ROBOT   which robot: the name of the TIAGo in the local file of the machines (ROBOT_TIAGO or ROBOT_TIAGO_SHORT) uses <scenario>_tiago.yaml"
     echo "          and stops if the variant is missing; tiago_pro (or tiagopro) uses the"
     echo "          generic one, which is the Pro's. Without ROBOT the generic applies, as always."
     echo "          The joint limits change between robots: without this the robot is"
     echo "          commanded out of limits and the controller truncates in silence."
     echo
     echo "Variables for session E:"
     echo "  CREEP_MODE        ramp | mem | none   (none = CONTROL run, no fault)"
     echo "  CREEP_NODE_NAME   default creeping_node"
     echo "  CREEP_BASELINE_S  default 1800   clean baseline before the degradation"
     echo "  CREEP_DEGRADE_S   default 3600   length of the degradation"
     echo "  CREEP_TAIL_S      default 600    tail after the degradation"
     echo "  CREEP_PCT_PER_MIN default 2.0    (ramp) slope in CPU points per minute"
     echo "  CREEP_MAX_PCT     default 70     (ramp) ceiling"
     echo "  CREEP_MB_PER_S    default 5      (mem) RSS growth"
     echo "  CREEP_TARGET_MB   default 400    (mem) ceiling"
     exit 2 ;;
esac

# On the physical robot PAL's ros4hri stack is already there
# (/humans/faces/tracked, /humans/bodies/tracked, ...) and it is the REAL load:
# there that one is switched on and ours off with HRI_ON=0, noting in the
# manifest which one was used. In simulation our node is instead the only
# source of HRI load.
[ -n "$HRI_ON_ENV" ] && HRI_ON="$HRI_ON_ENV"

# ------------------------------------------------------- creep parameters (E)
CREEP_MODE="${CREEP_MODE:-ramp}"
CREEP_NODE_NAME="${CREEP_NODE_NAME:-creeping_node}"
CREEP_BASELINE_S="${CREEP_BASELINE_S:-1800}"
CREEP_DEGRADE_S="${CREEP_DEGRADE_S:-3600}"
CREEP_TAIL_S="${CREEP_TAIL_S:-600}"
CREEP_PCT_PER_MIN="${CREEP_PCT_PER_MIN:-2.0}"
CREEP_MAX_PCT="${CREEP_MAX_PCT:-70}"
CREEP_MB_PER_S="${CREEP_MB_PER_S:-5}"
CREEP_TARGET_MB="${CREEP_TARGET_MB:-400}"

STAMP="$(date -u +%Y%m%d_%H%M%S)"
RUN_DIR="$OUT_BASE/session_${SESSION}_${STAMP}"
mkdir -p "$RUN_DIR" 2>/dev/null

if [ "$CREEP_ON" = "1" ]; then
  # Session E has no fixed scenario: the length depends on the creep
  # parameters, which are the object of the experiment. It is generated here,
  # with phases that mark the timeline (pre / degradation in four quarters /
  # tail). The robot stays STILL: the only thing that changes in the session
  # must be the creep. The generated file is written as it always was.
  SCEN_FILE="$RUN_DIR/scenario_generato.yaml"
  Q=$(( CREEP_DEGRADE_S / 4 ))
  DESC="creep ${CREEP_MODE} (baseline ${CREEP_BASELINE_S}s, degrado ${CREEP_DEGRADE_S}s)"
  {
    echo "# Generato da run_session.sh per la sessione E. Non modificare a mano."
    echo "# Il robot non viene comandato: le fasi marcano solo la timeline."
    echo "name: session_e_creep_${CREEP_MODE}"
    echo "description: >"
    echo "  Creep ${CREEP_MODE}. Baseline pulita ${CREEP_BASELINE_S}s, degrado"
    echo "  ${CREEP_DEGRADE_S}s, coda ${CREEP_TAIL_S}s. Robot fermo per tutta la durata."
    echo "loop: false"
    echo "phases:"
    echo "  - name: \"E00_baseline_pulita\""
    echo "    duration_seconds: ${CREEP_BASELINE_S}"
    echo "    description: >"
    echo "      Nessun guasto in corso. E' la finestra su cui si calibrano soglie e"
    echo "      riferimenti: se il creep iniziasse qui, sarebbe gia' dentro il modello."
    for i in 1 2 3 4; do
      echo "  - name: \"E0${i}_degrado_q${i}\""
      echo "    duration_seconds: ${Q}"
      echo "    description: >"
      echo "      Quarto ${i} di 4 del degrado. Nessuna finestra singola e' fuori banda:"
      echo "      il segnale esiste solo nell'accumulo."
    done
    echo "  - name: \"E05_coda\""
    echo "    duration_seconds: ${CREEP_TAIL_S}"
    echo "    description: >"
    echo "      Degrado finito. Serve a vedere se gli allarmi rientrano e in quanto tempo."
  } > "$SCEN_FILE"
else
  # Resolution of the scenario file, in three attempts.
  #
  # The joint limits and the controller names change from robot to robot, and
  # not by a little: on the TIAGo Pro the gripper reaches 0.07 m and there are
  # gripper_left_controller and gripper_right_controller, on the classic TIAGo
  # TIAGo the gripper stops at 0.045 and there is a single gripper_controller. A
  # scenario written for one, launched on the other, commands out of limits:
  # the controller truncates or refuses, the session looks normal, and the
  # data do not match what the scenario says it did.
  #
  # ROBOT carries the canonical name of run_block.sh ($ROBOT_TIAGO, tiago_pro) or
  # the suffix spelling ($ROBOT_TIAGO_SHORT, tiagopro): from it comes SUFFISSO, the piece
  # of file name (<scenario>_tiago.yaml). The Pro has no suffix, because the
  # generic one is its own for historical reasons. Any other value stops the
  # session, as run_block.sh does. Without ROBOT nothing changes.
  if [ -n "${ROBOT:-}" ] && { [ "$ROBOT" = "${ROBOT_TIAGO:-}" ] || [ "$ROBOT" = "${ROBOT_TIAGO_SHORT:-}" ]; }; then
    SUFFISSO="tiago"
  else
    case "${ROBOT:-}" in
      tiago_pro|tiagopro|'') SUFFISSO="" ;;
      *) die "ROBOT must be tiago_pro (also tiagopro) or the name of the TIAGo in the local file of the machines (ROBOT_TIAGO, ROBOT_TIAGO_SHORT), not '$ROBOT'" ;;
    esac
  fi
  # With a suffix the variants of that robot are looked for first, of the
  # scenario and of its fallback (SCEN_RICADUTA serves session D, which on some
  # robots has no scenario of its own and reuses the one of A on another
  # power-on); the generic names come after, in the usual order.
  SCEN_FILE=""
  for cand in ${SUFFISSO:+"${SCEN}_${SUFFISSO}"} \
              ${SUFFISSO:+${SCEN_RICADUTA:+"${SCEN_RICADUTA}_${SUFFISSO}"}} \
              "$SCEN" ${SCEN_RICADUTA:-}; do
    if [ -f "$SCENARIO_DIR/$cand.yaml" ]; then
      SCEN_FILE="$SCENARIO_DIR/$cand.yaml"
      break
    fi
  done
  [ -n "$SCEN_FILE" ] || SCEN_FILE="$SCENARIO_DIR/$SCEN.yaml"

  # If ROBOT has a suffix and the chosen file does not carry it, it is the
  # scenario of ANOTHER robot: a joint would be commanded beyond its real limits
  # (on the TIAGo the gripper stops at 0.045 m: the controller refuses the goal or
  # truncates without complaining) and the session would look normal. It is
  # exactly the case where the wrong robot is commanded, so it stops. Without ROBOT (or with the
  # Pro, which has no suffix) nothing changes.
  if [ -n "$SUFFISSO" ]; then
    case "$SCEN_FILE" in
      *"_${SUFFISSO}.yaml") ;;
      *) die "ROBOT=$ROBOT but ${SCEN}_${SUFFISSO}.yaml does not exist in $SCENARIO_DIR${SCEN_RICADUTA:+ (nor ${SCEN_RICADUTA}_${SUFFISSO}.yaml)}: the generic $(basename "$SCEN_FILE") is written for another robot and would command out of limits. Write the variant and check it with: python3 robot/validate_scenario.py <file>" ;;
    esac
  fi
fi

say "Session $SESSION: $DESC"
echo "   scenario : $SCEN_FILE"
echo "   output   : $RUN_DIR"
echo

# ----------------------------------------------------------------- checks
[ -f "$SCEN_FILE" ] || die "scenario not found: $SCEN_FILE"
[ -f "$ORCH" ]      || die "orchestrator_v2.py not found: $ORCH"
[ -f "$PROV" ]      || die "capture_provenance.py not found: $PROV"
[ -z "${ROS_DISTRO:-}" ] && die "ROS not sourced (source /opt/ros/humble/setup.bash)"
command -v ros2 >/dev/null || die "ros2 not in PATH"

if ! python3 -c "import ros2_collector" 2>/dev/null; then
  export PYTHONPATH="$COLLECTOR_DIR/src:${PYTHONPATH:-}"
  python3 -c "import ros2_collector" 2>/dev/null \
    || die "ros2_collector not importable (COLLECTOR_DIR=$COLLECTOR_DIR)"
  ok "collector via PYTHONPATH"
else
  ok "collector importable"
fi

pgrep -x lttng-sessiond >/dev/null || die "lttng-sessiond not running. Start it first:
        lttng-sessiond --daemonize && lttng-relayd -d"
pgrep -x lttng-relayd  >/dev/null || warn "lttng-relayd not running: the collector will try to start it"
ok "LTTng daemons running"

TRACE_STATUS="$(ros2 run tracetools status 2>&1 | head -1)"
case "$TRACE_STATUS" in
  *[Ee]nabled*) ok "tracing: $TRACE_STATUS" ;;
  *) warn "tracing: ${TRACE_STATUS:-unknown}"
     warn "the cb_* and pub_count columns will stay at ZERO (half of the Step features)" ;;
esac

mkdir -p "$RUN_DIR" || die "cannot create $RUN_DIR"

# --------------------------------------------------------- 1. PRE provenance
say "1/4 provenance"
python3 "$PROV" --out "$RUN_DIR/provenance_pre.json" \
  --collector-dir "$COLLECTOR_DIR" --repo-dir "$REPO_DIR" \
  --note "sessione $SESSION: $DESC" 2>&1 | sed 's/^/   /'
FP="$(python3 -c "import json;print(json.load(open('$RUN_DIR/provenance_pre.json'))['compatibility_fingerprint'])" 2>/dev/null)"
echo

# ----------------------------------------------------------- 2. collector
say "2/4 collector"
COLL_OUT="$RUN_DIR/traces"
mkdir -p "$COLL_OUT"
# exec is mandatory: without it, $! is the pid of the subshell and SIGINT does
# not reach the collector, which then does not write session_info.json.
( cd "$COLLECTOR_DIR" && exec python3 -m ros2_collector \
    --config "$COLLECTOR_DIR/config.yaml" \
    --output-dir "$COLL_OUT" \
    --description "session_${SESSION}_${STAMP}" \
    > "$RUN_DIR/collector.log" 2>&1 ) &
COLL_PID=$!
sleep 12
kill -0 $COLL_PID 2>/dev/null || { tail -20 "$RUN_DIR/collector.log"; die "collector died at start-up"; }
ok "collector started (pid $COLL_PID)"

# ------------------------------------------------- 3z. PAL HRI modules
# On the TIAGo Pro the ros4hri stack exists but is usually only LOADED, that
# is installed and stopped: the topics do not exist and the HRI regime would be
# an idle with the camera off. Nobody would notice until the session is over,
# an hour later. Here it stops before. With pal missing (simulation) the check
# is skipped.
if [ "$SESSION" = "C" ] && command -v pal >/dev/null 2>&1; then
  say "HRI modules"
  # sed: pal colours the state with ANSI sequences, so the field is not
  # "RUNNING" but "\033[32mRUNNING\033[0m". On screen it reads the same, in the
  # comparison it does not, and the check rejected modules that were running
  # perfectly well.
  PAL_LIST="$(pal module list 2>/dev/null | sed 's/\x1b\[[0-9;]*m//g')"
  # 'rgbd' RUNNING is NOT required: that module starts the driver and then
  # exits, so it shows FINISHED even with a perfectly working camera. The real
  # criterion is the publisher on the image topic, checked below.
  HRI_NEEDED="hri_face_detect hri_body_detect hri_face_body_matcher hri_person_manager hri_engagement"
  # These command the head by themselves and would conflict with the scenario,
  # which commands the head itself: two entities on the same controller make
  # the hri_track regime uninterpretable.
  HRI_CONFLICT="gaze_manager attention_manager task_emotion_mirror"
  HRI_MISSING=""

  for mod in $HRI_NEEDED; do
    # tr -d: pal's output carries carriage returns and invisible spaces, and
    # without cleaning them the comparison fails on a string that on screen
    # looks identical ("RUNNING (RUNNING needed)").
    st="$(echo "$PAL_LIST" | awk -v m="$mod" '$1==m {print $2}' | tr -d '\r[:space:]')"
    case "$st" in
      RUNNING) ok "$mod: RUNNING" ;;
      "")      warn "$mod: not present on this robot"; HRI_MISSING="$HRI_MISSING $mod" ;;
      *)       warn "$mod: $st (RUNNING needed)"; HRI_MISSING="$HRI_MISSING $mod" ;;
    esac
  done

  for mod in $HRI_CONFLICT; do
    st="$(echo "$PAL_LIST" | awk -v m="$mod" '$1==m {print $2}' | tr -d '\r[:space:]')"
    [ "$st" = "RUNNING" ] && warn "$mod is RUNNING: it commands the head and conflicts with the scenario. Stop it: pal module stop $mod"
  done

  CAM_PUB="$(ros2 topic info /head_front_camera/color/image_raw 2>/dev/null | awk '/Publisher count/ {print $3}')"
  if [ "${CAM_PUB:-0}" -gt 0 ] 2>/dev/null; then
    ok "camera: $CAM_PUB publishers on /head_front_camera/color/image_raw"
  else
    warn "no publisher on the camera: without images the face detection runs idle"
    HRI_MISSING="$HRI_MISSING camera"
  fi

  if [ -n "$HRI_MISSING" ]; then
    echo
    warn "modules to switch on:$HRI_MISSING"
    for mod in $HRI_MISSING; do
      if [ "$mod" = "camera" ]; then
        echo "     nobody publishes images: pal module start rgbd"
        echo "     (rgbd shows FINISHED even when it works: look at the publisher)"
      else
        echo "     pal module start $mod"
      fi
    done
    echo "     then check that you are in frame:"
    echo "       python3 $PRESENCE --check 10"
    echo
    if [ "${SKIP_HRI_CHECK:-0}" = "1" ]; then
      warn "SKIP_HRI_CHECK=1: carrying on anyway, the HRI regime will be poor"
    else
      die "session C without an active HRI stack: an hour wasted. Switch the modules on, or SKIP_HRI_CHECK=1 if it is intended."
    fi
  fi
  echo
fi

# --------------------------------------------------- 3a. presence log
# Who sees the robot, noted by the robot itself. It serves session C: the
# difference between hri_watch and hri_track exists only if somebody is in
# front of it, and no column of the CSV says "at 10:23 somebody came in". It
# runs also with our HRI node off (HRI_ON=0), because ros4hri publishes the
# topics.
PRESENCE_PID=""
if [ "$SESSION" = "C" ] && [ -f "$PRESENCE" ]; then
  python3 "$PRESENCE" --out "$RUN_DIR/hri_presence.jsonl" \
      > "$RUN_DIR/hri_presence.log" 2>&1 &
  PRESENCE_PID=$!
  sleep 2
  if kill -0 $PRESENCE_PID 2>/dev/null; then
    ok "presence log started (pid $PRESENCE_PID)"
  else
    warn "presence log did not start: see $RUN_DIR/hri_presence.log"
    PRESENCE_PID=""
  fi
fi

# ------------------------------------------------------------- 3. HRI load
HRI_PID=""
HRI_IMPL=""
# On the physical robot PAL's ros4hri stack is already there
# (/humans/faces/tracked, /humans/bodies/tracked, ...) and it is the REAL load:
# there that one is switched on and ours off with HRI_ON=0, noting in the
# manifest which one was used. In simulation instead our node is the only
# source of HRI load.
if [ "$HRI_ON" = "1" ]; then
  say "3/4 HRI load with inference"

  # The rclcpp node is preferred: it is the only one that emits the callback
  # tracepoints, so the HRI regime shows also on cb_count / cb_mean_us /
  # cb_p95_us / cb_cpu_share. Measured at equal work: Python node 0 rows out
  # of 7 with cb_count, C++ node 7 out of 7.
  # The real inference stays in Python anyway (hri_inference_backend.py): the
  # C++ is only the shell that calls it, and must not be touched to change
  # model. If the package is not built we fall back on the rclpy node, which
  # loses the 4 cb_* columns but keeps cpu, rss, threads, ctx and pub_count.
  HRI_CPP_EXE="${HRI_CPP_EXE:-}"
  if [ -z "$HRI_CPP_EXE" ]; then
    for c in \
      "$(command -v ros2 >/dev/null && ros2 pkg prefix hri_inference_cpp 2>/dev/null)/lib/hri_inference_cpp/hri_inference_node" \
      "$HOME/inj_ws/install/hri_inference_cpp/lib/hri_inference_cpp/hri_inference_node" \
      "$REPO_DIR/../inj_ws/install/hri_inference_cpp/lib/hri_inference_cpp/hri_inference_node"
    do
      [ -x "$c" ] && { HRI_CPP_EXE="$c"; break; }
    done
  fi

  if [ -n "$HRI_CPP_EXE" ] && [ -x "$HRI_CPP_EXE" ]; then
    HRI_IMPL="rclcpp+python_embedded"
    "$HRI_CPP_EXE" --ros-args \
      -r __node:=hri_perception \
      -p backend_dir:="$SCRIPT_DIR" \
      -p rate_hz:=10.0 -p backend:=both \
      -p log_file:="$RUN_DIR/hri_activity.json" > "$RUN_DIR/hri.log" 2>&1 &
    HRI_PID=$!
    sleep 8
    if kill -0 $HRI_PID 2>/dev/null; then
      ok "rclcpp HRI node started (pid $HRI_PID), callback channel ACTIVE"
    else
      tail -10 "$RUN_DIR/hri.log"
      warn "C++ node did not start, falling back on the Python node"
      HRI_PID=""; HRI_IMPL=""
    fi
  else
    warn "hri_inference_cpp not built: using the Python node (cb_* will stay at zero)"
    warn "to build it: colcon build --packages-select hri_inference_cpp"
  fi

  if [ -z "$HRI_PID" ]; then
    HRI_IMPL="rclpy"
    python3 "$HRI" --node-name hri_perception --rate-hz 10 --backend both \
      --log-file "$RUN_DIR/hri_activity.json" > "$RUN_DIR/hri.log" 2>&1 &
    HRI_PID=$!
    sleep 8
    kill -0 $HRI_PID 2>/dev/null && ok "rclpy HRI node started (pid $HRI_PID)" \
      || { tail -10 "$RUN_DIR/hri.log"; warn "HRI node did not start: the session goes on without it"; HRI_PID=""; HRI_IMPL="nessuno"; }
  fi
  echo "$HRI_IMPL" > "$RUN_DIR/.hri_impl"
elif [ "$CREEP_ON" = "1" ]; then
  say "3/4 degrading node (creep)"
  if [ "$CREEP_MODE" = "none" ]; then
    ok "CONTROL run: no fault injected"
    echo "none" > "$RUN_DIR/.creep_mode"
  else
    # We look for the rclcpp node: it is the one with the ramp mode and that
    # also emits the callback tracepoints. The .py has no ramp.
    CREEP_EXE="${CREEP_EXE:-}"
    if [ -z "$CREEP_EXE" ]; then
      for c in \
        "$(command -v ros2 >/dev/null && ros2 pkg prefix degrading_node_cpp 2>/dev/null)/lib/degrading_node_cpp/degrading_node" \
        "$HOME/inj_ws/install/degrading_node_cpp/lib/degrading_node_cpp/degrading_node"
      do
        [ -x "$c" ] && { CREEP_EXE="$c"; break; }
      done
    fi
    [ -x "${CREEP_EXE:-}" ] || die "degrading_node_cpp not built.
        colcon build --packages-select degrading_node_cpp
        or pass CREEP_EXE=/path/degrading_node"

    CREEP_ARGS=(--node-name "$CREEP_NODE_NAME"
                --baseline-s "$CREEP_BASELINE_S" --degrade-s "$CREEP_DEGRADE_S"
                --log-file "$RUN_DIR/anomaly_log.json")
    case "$CREEP_MODE" in
      ramp) CREEP_ARGS+=(--mode ramp --ramp-pct-per-min "$CREEP_PCT_PER_MIN"
                         --ramp-max-pct "$CREEP_MAX_PCT") ;;
      mem)  CREEP_ARGS+=(--mode mem --growth-mb-per-s "$CREEP_MB_PER_S"
                         --target-mb "$CREEP_TARGET_MB") ;;
      *)    die "invalid CREEP_MODE: $CREEP_MODE (ramp | mem | none)" ;;
    esac

    "$CREEP_EXE" "${CREEP_ARGS[@]}" > "$RUN_DIR/creep.log" 2>&1 &
    CREEP_PID=$!
    sleep 8
    kill -0 $CREEP_PID 2>/dev/null \
      && ok "creep node started (pid $CREEP_PID, mode $CREEP_MODE, node /$CREEP_NODE_NAME)" \
      || { tail -10 "$RUN_DIR/creep.log"; die "creep node did not start"; }
    echo "$CREEP_MODE" > "$RUN_DIR/.creep_mode"
  fi
else
  say "3/4 no extra load for this session"
fi

# --------------------------------------------------------------- 4. scenario
say "4/4 scenario"
ORCH_ARGS=(--scenario "$SCEN_FILE" --log-file "$RUN_DIR/activity.json")
[ ${#EXTRA_ARGS[@]} -gt 0 ] && ORCH_ARGS+=("${EXTRA_ARGS[@]}")
python3 "$ORCH" "${ORCH_ARGS[@]}" 2>&1 | tee "$RUN_DIR/orchestrator.log" | sed 's/^/   /'
ORCH_RC=${PIPESTATUS[0]}

# ------------------------------------------------------------------ closing
say "closing"
[ -n "$HRI_PID" ] && { kill -INT "$HRI_PID" 2>/dev/null; sleep 3; kill -9 "$HRI_PID" 2>/dev/null; }
# SIGTERM, not -9: the presence log must be able to write its summary.
[ -n "$PRESENCE_PID" ] && { kill -TERM "$PRESENCE_PID" 2>/dev/null; sleep 4; kill -9 "$PRESENCE_PID" 2>/dev/null; }
[ -n "${CREEP_PID:-}" ] && { kill -INT "$CREEP_PID" 2>/dev/null; sleep 4; kill -9 "$CREEP_PID" 2>/dev/null; }
kill -INT "$COLL_PID" 2>/dev/null
# Closing the collector is slow, and forcing it earlier means throwing away the
# tail of the session. Three waits add up:
#   - up to ~2 min in the /proc scan of the node rediscovery;
#   - up to drain_timeout_seconds (300 by default) for the consumer to read
#     what is still in the relay: it is minutes behind live, and that delay IS
#     the tail of the session;
#   - the final flush of the remaining windows.
# With the 150 s used before, session B lost the last 62
# windows, about 10 minutes, with zero callbacks.
COLL_STOP_WAIT="${COLL_STOP_WAIT:-1200}"
for _ in $(seq 1 "$COLL_STOP_WAIT"); do kill -0 "$COLL_PID" 2>/dev/null || break; sleep 1; done
if kill -0 "$COLL_PID" 2>/dev/null; then
  warn "collector still alive after ${COLL_STOP_WAIT}s, forcing it: the tail of the session will be incomplete"
  kill -9 "$COLL_PID" 2>/dev/null
fi
sleep 3
ok "collector stopped"

python3 "$PROV" --out "$RUN_DIR/provenance_post.json" \
  --collector-dir "$COLLECTOR_DIR" --repo-dir "$REPO_DIR" \
  --note "post sessione $SESSION" --quiet 2>/dev/null

# --------------------------------------------------- offline analysis (disk)
# With capture_mode=disk nobody decodes the events during the session: the
# robot writes only raw CTF. The cb_* and pub_count columns stay empty until
# the post-processor runs, which uses all the cores. Without this step the
# manifest below would say "callback channel DEAD" on healthy data.
SESSION_DIR="$(ls -dt "$COLL_OUT"/session_* 2>/dev/null | head -1)"
if [ -n "$SESSION_DIR" ] && [ -d "$SESSION_DIR/ctf" ] && [ "${POSTPROCESS:-1}" = "0" ]; then
  # Collection and analysis separated: the robot captures, another machine
  # analyses. It makes sense when the robot is needed at once for another
  # session, or when there are more cores elsewhere. The session is
  # self-contained: the folder holds ctf/, the CSVs with the psutil columns and
  # session_info.json with t0.
  say "offline analysis: POSTPONED (POSTPROCESS=0)"
  echo "   raw trace: $(du -sh "$SESSION_DIR/ctf" | cut -f1)"
  echo "   take the session away and analyse it wherever you want:"
  echo "     rsync -a --info=progress2 $SESSION_DIR user@host:/path/"
  echo "     PYTHONPATH=<collector>/src python3 -m ros2_collector.postprocess /path/$(basename "$SESSION_DIR")"
  echo "   until you do, the cb_* and pub_count columns stay at zero."
  echo
elif [ -n "$SESSION_DIR" ] && [ -d "$SESSION_DIR/ctf" ]; then
  say "offline analysis"
  echo "   raw trace: $(du -sh "$SESSION_DIR/ctf" | cut -f1)"
  if ( cd "$COLLECTOR_DIR" && python3 -m ros2_collector.postprocess "$SESSION_DIR" ); then
    ok "trace columns rebuilt"
    echo "   the raw trace can be deleted: rm -rf $SESSION_DIR/ctf"
  else
    warn "post-processing failed: the CSVs have only the psutil columns."
    warn "The raw trace is intact, you can retry with:"
    warn "  cd $COLLECTOR_DIR && python3 -m ros2_collector.postprocess $SESSION_DIR"
  fi
  echo
fi

# ------------------------------------------------------------------ manifest
python3 - "$RUN_DIR" "$SESSION_DIR" "$SESSION" "$SCEN" "$FP" "$ORCH_RC" <<'PYEOF'
import csv, glob, json, os, sys
from pathlib import Path

run_dir, sess_dir, name, scen, fp, orch_rc = sys.argv[1:7]
m = {
    "schema": "session-manifest-v1",
    "session": name, "scenario": scen,
    "compatibility_fingerprint": fp,
    "orchestrator_returncode": int(orch_rc),
    "run_dir": run_dir, "collector_session": sess_dir,
}
if sess_dir and Path(sess_dir, "session_info.json").is_file():
    d = json.loads(Path(sess_dir, "session_info.json").read_text())
    m["collector"] = {
        "total_events_processed": d.get("total_events_processed"),
        "clock_offset_ns": d.get("clock_offset_ns"),
        "total_windows_flushed": d.get("total_windows_flushed"),
        "n_nodes_discovered": len(d.get("nodes_discovered", {}) or {}),
        "late_events_after_flush": d.get("late_events_after_flush"),
        "warnings": (d.get("warnings") or [])[:10],
    }
    rows = []
    for f in glob.glob(os.path.join(sess_dir, "aggregated_*.csv")):
        with open(f) as fh:
            rows += list(csv.DictReader(fh))
    def nz(c):
        return sum(1 for r in rows if (r.get(c) or "0") not in ("", "0", "0.0"))
    # (window_id, node_name) must be unique. Session B had up to
    # 17 partial rows per key because a flushed window was re-created by late
    # events. Summable columns could be recovered, cb_p95_us could not.
    keys = set((r["window_id"], r["node_name"]) for r in rows)
    m["data"] = {
        "rows": len(rows),
        "unique_window_node": len(keys),
        "duplicate_rows": len(rows) - len(keys),
        "nodes": len(set(r["node_name"] for r in rows)),
        "windows": len(set(r["window_id"] for r in rows)),
        "rows_with_cb_count": nz("cb_count"),
        "rows_with_pub_count": nz("pub_count"),
        "rows_with_cpu": nz("cpu_pct_mean"),
    }
    m["usable"] = (bool(rows)
                   and m["data"]["rows_with_cpu"] > 0
                   and m["data"]["duplicate_rows"] == 0)
    m["callback_channel_alive"] = m["data"]["rows_with_cb_count"] > 0

# Presences detected during session C. The last line of the JSONL is the
# summary written by the log when it closes.
pres = Path(run_dir, "hri_presence.jsonl")
if pres.is_file():
    try:
        lines = [l for l in pres.read_text().splitlines() if l.strip()]
        summ = json.loads(lines[-1]) if lines else {}
        if summ.get("event") == "summary":
            m["hri_presence"] = {
                "with_face_s": summ.get("with_face_s"),
                "with_face_pct": summ.get("with_face_pct"),
                "transitions": summ.get("transitions"),
                "missing_topics": summ.get("missing_topics"),
                "n_intervals": len(summ.get("intervals_with_face") or []),
            }
    except Exception as e:
        m["hri_presence"] = {"error": str(e)}

act = Path(run_dir, "activity.json")
if act.is_file():
    a = json.loads(act.read_text())
    m["phases"] = [
        {"name": p["name"], "start_ns": p["start_ns"], "end_ns": p["end_ns"],
         "skipped": p.get("skipped", False)}
        for p in a.get("phases", [])
    ]
    m["skipped_for_portability"] = a.get("skipped", [])

hri = Path(run_dir, "hri_activity.json")
if hri.is_file():
    m["hri"] = json.loads(hri.read_text())
# --- GROUND TRUTH of the creep -------------------------------------------
# The degrading node writes start_ns/end_ns of the degradation ONLY. Here they
# are converted into window_id using the start instant of the collector and
# the window length, so the ground truth is ready for the labeller and no
# separate relabel step is needed.
alog = Path(run_dir, "anomaly_log.json")
cmode = Path(run_dir, ".creep_mode")
if cmode.is_file():
    m["creep_mode"] = cmode.read_text().strip()
    m["is_control_run"] = m["creep_mode"] == "none"
if alog.is_file() and sess_dir:
    a = json.loads(alog.read_text())
    an = (a.get("anomalies") or [{}])[0]
    info = Path(sess_dir, "session_info.json")
    if info.is_file() and an.get("start_ns"):
        from datetime import datetime
        d0 = json.loads(info.read_text())
        w = float((d0.get("config") or {}).get("window_seconds") or 10.0)
        t0 = datetime.fromisoformat(d0["start_time"].replace("Z", "+00:00")).timestamp() * 1e9
        w_ns = w * 1e9
        w_start = int((an["start_ns"] - t0) // w_ns)
        w_end = int((an["end_ns"] - t0) // w_ns)
        m["ground_truth"] = {
            "anomaly_type": an.get("anomaly_type"),
            "node": an.get("process_name"),
            "start_ns": an["start_ns"], "end_ns": an["end_ns"],
            "start_s_from_session": round((an["start_ns"] - t0) / 1e9, 3),
            "end_s_from_session": round((an["end_ns"] - t0) / 1e9, 3),
            "anomaly_windows": [w_start, w_end],
            "n_anomaly_windows": max(0, w_end - w_start + 1),
            "window_size_s": w,
            "final_duty_pct": an.get("final_duty_pct"),
            "peak_mb_allocated": an.get("peak_mb_allocated"),
            "labeller_time_range": f"{(an['start_ns']-t0)/1e9:.3f}-{(an['end_ns']-t0)/1e9:.3f}",
        }

impl = Path(run_dir, ".hri_impl")
if impl.is_file():
    m["hri_impl"] = impl.read_text().strip()
    m["hri_callback_channel"] = m["hri_impl"].startswith("rclcpp")

Path(run_dir, "manifest.json").write_text(json.dumps(m, indent=2))

d = m.get("data", {})
print(f"   rows {d.get('rows','?')} | nodes {d.get('nodes','?')} | "
      f"windows {d.get('windows','?')}")
print(f"   LTTng events {m.get('collector',{}).get('total_events_processed','?')} | "
      f"rows with cb_count>0: {d.get('rows_with_cb_count','?')}")
dup = d.get("duplicate_rows", 0)
if dup:
    print(f"   \033[0;31mSTOP\033[0m {dup} duplicate rows on (window,node): "
          f"windows rewritten in pieces, raise grace_period_seconds")
late = m.get("collector", {}).get("late_events_after_flush") or 0
if late:
    tot = m.get("collector", {}).get("total_events_processed") or 1
    print(f"   \033[0;33m!\033[0m    {late} events discarded because late "
          f"({100.0*late/tot:.3f}%): if it is not negligible raise grace_period_seconds")
hp = m.get("hri_presence")
if hp and "with_face_pct" in hp:
    print(f"   presences: face in frame for {hp['with_face_s']}s "
          f"({hp['with_face_pct']}%), {hp['transitions']} transitions")
    if (hp.get("with_face_pct") or 0) < 5:
        print("   \033[0;33m!\033[0m    almost no face: the HRI regime is in fact an idle")
if not m.get("callback_channel_alive", False):
    print("   \033[0;33m!\033[0m    callback channel DEAD: half of the Step features are zero")
if not m.get("usable", False):
    print("   \033[0;31mSTOP\033[0m session NOT usable")
gt = m.get("ground_truth")
if gt:
    print(f"   ground truth: windows {gt['anomaly_windows'][0]}-{gt['anomaly_windows'][1]} "
          f"({gt['n_anomaly_windows']} out of {m.get('data',{}).get('windows','?')}) "
          f"node {gt['node']}")
    print(f"   labeller    : --anomaly-time-range {gt['labeller_time_range']}")
elif m.get("is_control_run"):
    print("   CONTROL run: no anomaly expected, the ground truth is 'all clean'")
PYEOF

echo
say "done"
echo "   manifest    : $RUN_DIR/manifest.json"
echo "   fingerprint : $FP"
echo "   traces      : $SESSION_DIR"
echo
echo "   Note by hand in the lab notebook what the robot was doing, whether"
echo "   somebody came into the room, and every unscheduled event: they are the"
echo "   regime labels that Slow Drift needs and that no tool derives by itself."
exit $ORCH_RC
