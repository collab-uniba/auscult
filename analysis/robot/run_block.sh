# run_block.sh: one block of runs with anomaly injection, from start to end.
#
# ##############################################################
# # WHAT A BLOCK IS                                            #
# ##############################################################
# One block = one power-on of the robot. ALL the anomaly types go through it,
# once each. Repetitions are different blocks, that is different power-ons.
#
# This is not an organisational detail, it is the design of the experiment.
# If all 3 repetitions of node_cpu_runaway ran in one power-on and all 3 of
# callback_slowdown in another, the effect of the anomaly type and the effect
# of the power-on would be the same thing and could not be separated.
# One full round of types per block separates them.
#
# ##############################################################
# # WHAT A RUN LOOKS LIKE                                      #
# ##############################################################
#   0:00   the collector starts (disk mode) together with the constant background
#   0:00   PRE_MIN minutes of clean data. For the dummy node family (corr_* and
#          cpu_creep) the injector ALSO starts here, with --anticipo-s equal to
#          the clean seconds: the dummy node is BORN with the recording and the
#          clean part sits inside its warm-up (check (c) of block
#          15: the life of the dummy node must not correlate with the label). For
#          every other type the clean part is a sleep, as always.
#   4:00   degradation onset for the classic types; for the dummy nodes the onset
#          falls where the anti-position protocol puts it (see below)
#          recovery tail; the dummy nodes stay ALIVE until here and are stopped
#          only AFTER the recording stops
#  ~11:00  stop
#
# ##############################################################
# # ANTI-POSITION PROTOCOL                        #
# ##############################################################
# The jitter randomises the onset but not the POSITION of the fault
# inside the recording, because the tail after the fault was fixed at
# POST_MIN=2 minutes: the two shifts cancel out. In the 30 honest runs the
# segment always ends 12 or 13 windows from the end and always lasts 31
# windows, and an oracle that knows only the typical shape of the labels
# scores 1.0000 VUS-PR without looking at any data.
#
# For the dummy node family, therefore, the tail is NOT POST_MIN: it is a
# draw, like the wait and the degradation length. The three draws are
# independent, each has its own seed, the injector makes them (it is the only
# one that can write them into the log and therefore into the manifest) and
# this script READS them from the plan with `anomaly_injector --piano-json`,
# which is a pure computation and touches nothing.
#
# Variables:
#   MODO_POSIZIONE=completo   wait + length + tail drawn
#   MODO_POSIZIONE=economico  only the tail: costs about 6 extra minutes per
#                             recording instead of 17, and already brings
#                             almost all of the gain
#   MODO_POSIZIONE=fisso      protocol, tail = POST_MIN
#   SEME_POSIZIONE=<n>        master seed of the block: replays the block
#                             identically (without it, one is drawn and written
#                             into the block's piano_posizione.tsv)
#
# THE DEFAULT IS completo, chosen on the measured menu (position oracle 0.687
# against 0.874 for economico). It is not
# written here: the targets yaml declares it, key
# protocollo_posizione.modo_predefinito, and the injector and
# check_fault_position.py read it from there too. One default per file meant
# four places to keep in agreement by hand.
#
# REPEATABILITY (repaired, defect measured by the adversarial check).
# In economico and fisso the wait also depends on the 0-200 jitter,
# which nobody seeded: three calls with the same SEME_POSIZIONE gave three
# different waits. Now that jitter is derived from the master seed like the
# three draws, so SEME_POSIZIONE alone replays the block identically in ALL
# THREE modes, and the plan printed below is also the one that will really be
# recorded.
#
# For the types that are NOT in the dummy node family the tail stays POST_MIN: they
# have no "protocollo" field in their anomaly_log.json, so a draw would not
# reach the manifest and nobody could tell any more which protocol they were
# collected with. This is written in the SUMMARY as a declared limit.
#
# ##############################################################
# # TWIN ARMS                                     #
# ##############################################################
# The objection, and it is a fair one: in the whole honest corpus (blocks
# 15-20) the node that gets sick is ALWAYS one of our dummy nodes. They are real
# ROS 2 nodes, but we added them, and two measurable consequences follow:
# when one of our dummy nodes gets sick nobody downstream reacts (we see nothing of
# the PROPAGATION), and a dummy node written by us has a steadier normal than a
# production node, so it is easier to model.
#
# The answer is NOT "do it on a real node": it is the TWIN-ARM COMPARISON.
# To the seven recordings of a dummy node block we add TWO on a real node, which
# repeat the SAME fault under the same protocol:
#
#   creep_nodo_vero       twin of cpu_creep         ramped CPU starvation
#                                                   on /move_group
#   corr_link_nodo_vero   twin of corr_broken_link  message delay
#                                                   on /move_group
#
# WHAT MAKES THE COMPARISON PAIRED, and without this it is worth nothing: the
# twin draws nothing on its own. It takes the plan of the dummy node it is paired
# with using THE SAME RUN SEED, so it inherits the same wait, the same
# degradation length and the same tail, to the tenth of a second. Between the
# two rows only one thing changes: who gets sick. If the twin dummy node is not in
# the block, the preflight rejects the twin instead of recording it unpaired
# (explicit override: GEMELLE_SPAIATE=1).
#
# HOW A STACK NODE GETS SICK WITHOUT TOUCHING ITS CODE: from the outside, on
# its process, with ros2_anomaly/injection/real_node_degradation.py (quota on
# the control group, netem on its UDP ports). The ground truth stays EXACT: we
# know which process we throttled and at which nanosecond. The choice of
# /move_group is justified in the targets yaml, with the numbers of the
# 00_baseline of block 20 next to it.
#
# THE STRUCTURAL ADVANTAGE, which must be declared and not hidden: a stack
# node is alive from BEFORE the recording starts and stays alive AFTER the
# stop, so for it the presence oracle (the one that cost us the first
# withdrawn result) CANNOT EXIST BY CONSTRUCTION. It was not made smaller: it
# is simply not there. check_protocol.py says so by itself on these runs,
# "nessuna sonda: controlli a/b/c non applicabili".
#
# Variables:
#   BERSAGLIO_GEMELLE=/play_motion2_executor   overrides the target node,
#                            also the drawn one of the overt faults with
#                            bersagli_ammessi: in that case it says so
#                            loudly and writes it into the record of the run
#   GEMELLE_SPAIATE=1        records a twin without its dummy node: the paired
#                            comparison will NOT be possible, write it in
#                            NOTE.md
#   GEMELLE_ROBOT_FISICO=1   passes --conferma-robot-fisico to the degrader.
#                            Outside simulation it refuses without this, and
#                            rightly so: first read the list of the 23
#                            forbidden targets in real_node_degradation.py
#
# ##############################################################
# # THE SITTING CEILING                           #
# ##############################################################
# A sitting is one power-on, and a power-on does not exceed 2h48. The ceiling
# comes from a measurement, not from generic caution: on session A, 163
# continuous minutes, the CPU frequency went down from 3.80 to 3.60 GHz and
# then settled. Beyond 163 minutes there is NO data at all, so a recording
# that lives there has nothing to be compared with.
#
# With the anti-position protocol the length of a sitting is a draw: a
# correlation recording can reach 59 minutes and a slow degradation 99, and
# with a block of seven dummy node runs plus the TWO real-node twins the half
# sitting that holds the slow degradation exceeds the ceiling in about one
# block out of five, and a script that only printed the real length of the
# plan would let you find out at the end, with the power-on already spent.
#
# So the plan is computed before recording (it is a pure computation, the
# injector makes the three draws) and if the sitting exceeds the ceiling the
# script REFUSES to start, saying by how much and what the three remedies are:
# another seed, splitting the block while keeping the twin pairs together, or
# the economico mode. The fourth is to exceed on purpose with SFORA_TETTO=1,
# which is legitimate as long as it ends up in NOTE.md.
#
# No baseline inside the run: the Step bands come from the archived sessions
# A/B/C/D of the archive, which are hours of clean data instead of the
# 10 minutes the original plan foresaw here. At the start of the block
# BASELINE_MIN minutes of clean data are recorded, once, to check that this
# power-on sits where the baselines say.
#
# No analysis in here: we only record. Step, Broken Correlation and Slow Drift
# run later, on the server, on the raw traces. On the robot the collector in
# disk mode costs 0.0% CPU (measured in session C).
#
# ##############################################################
# # USAGE                                                      #
# ##############################################################
#   bash run_block.sh 1                    # whole block 1 (baseline + all types)
#   bash run_block.sh 1 --dry-run          # only the checks, records nothing
#   bash run_block.sh 1 --list             # what it would do, with the times
#   bash run_block.sh 1 --tetto            # does it fit the ceiling? exits 0 or 3
#
# --list prints and always exits 0, for a human reader. --tetto answers the
# same question with an exit code (0 fits, 3 exceeds, 0 with SFORA_TETTO=1),
# for whoever has to decide FROM A SCRIPT before switching anything on: this is
# how sim_session.sh avoids discovering the refusal after it has already
# recorded the 45-minute reference D on the same power-on. Both are pure
# computations: they do not start the collector, do not touch ROS, do not
# create folders.
#   bash run_block.sh 2 --only node_cpu_runaway
#   bash run_block.sh 2 --from tf_publisher_drop     # resumes from there on
#   bash run_block.sh 3 --no-baseline
#
# Useful variables:
#   TIPI="a b c"      replaces the list of types
#   PRE_MIN=4         minutes of clean data before the injection
#   POST_MIN=4        minutes of recovery after it
#   BASELINE_MIN=15   baseline at the head of the block
#   PAUSA_S=60        pause between one run and the next (cool-down)
#   SCENARIO=none     no background, robot still
#   COLLECTOR_DIR     default collector/ of the repository, next to analysis/
#   ROBOT=$ROBOT_TIAGO   which robot: picks the defaults of TARGETS
#                     and SCENARIO and turns on the catalogue-versus-graph
#                     check of the preflight (on the physical robot, with
#                     GEMELLE_ROBOT_FISICO, also hostname against
#                     robot.hostname_atteso). $ROBOT_TIAGO_SHORT and tiagopro are
#                     accepted too, the suffix spelling of run_session.sh.
#                     Without it, tiago_pro applies and nothing changes.
#                     See the section THE ROBOT further down
#   TARGETS=<yaml>    the fault catalogue; wins over the robot default
#
# The sitting ceiling (see the section below):
#   TETTO_MIN=168        maximum minutes of one power-on (2h48). 0 turns the
#                        check off, which is worse than exceeding and saying so
#   MINUTI_GIA_SPESI=45  minutes already recorded on THIS power-on before the
#                        block is launched (for example the reference D of
#                        sim_session.sh): the ceiling applies to the power-on,
#                        not to this invocation, and nobody in here can know it
#   SFORA_TETTO=1        records anyway, exceeding. The override exists, it is
#                        declared, and it must be written in the block's NOTE.md
#
# ##############################################################
# # THE FOUR REMEDIES                      #
# ##############################################################
# Written for the paired test on the Pro, which measures how
# much the data change with the protocol fixes missing from campaign 2. The
# Pro defaults do NOT change: without the variables below --list and --tetto
# come out byte for byte as before (checked with three diffs, see the REMEDIES
# section in the body). Each remedy has its own section with the reason and
# the numbers.
#
#   PILA_NELLA_TRACCIA=1   LTTng CREATION SESSION per power-on: it opens before
#                          the baseline, the robot stack is restarted inside it
#                          (RIAVVIO_PILA_CMD, default 'sudo systemctl
#                          restart pal_startup'), it stays open for the whole
#                          block and closes at the end. The reason: the trace
#                          starts AFTER the stack, so the rcl_node_init events
#                          of the nodes born at power-on are missing and about
#                          90 nodes out of 179 do not appear by name (68-69
#                          named, 19-20 unknown_<pid>); a restart
#                          inside the trace gave 223 rcl_node_init and 200 names
#                          over 101 processes.
#     RIAVVIO_PILA_CMD     the restart command (in simulation: the one that
#                          relaunches the sim, or 'echo riavvio finto' for a test)
#     NODI_ATTESI          how many nodes must come back (default: those counted
#                          before the restart); RIAVVIO_TETTO_S=600 the maximum
#                          time; ASSESTAMENTO_MIN=5 the settling minutes
#     DELEGA_CGROUP_PATHS  the six files/folders to chown to the user after the
#                          restart (the restart recreates pal_startup.service
#                          and the delegation is lost); empty in simulation
#   TESTIMONE=0            TURNS OFF the motion witness (default on): an rclpy
#                          node (motion_witness.py) that measures the excursion
#                          of the head and gripper joints and says whether the
#                          robot really moves. The reason: block 23 went on with
#                          the emergency stop released, the background was
#                          publishing and the robot was still, and nobody
#                          noticed until the next day.
#     GIUNTI_TESTIMONE     the joints to watch (default per robot, see the
#                          section); SOGLIA_TESTIMONE_RAD=0.05
#   GUARDIA_MEMORIA=0      TURNS OFF the memory guard (default on): a sampler
#                          every 10 s writes <run>/memoria.tsv and at the end of
#                          the run marks it 'contaminata' in the INDEX if
#                          MemAvailable went below MEM_MIN_MB=1500 or a process
#                          exceeded RSS_MAX_MB=5120. The reason: in blocks 23
#                          and 26 statsdcc grew from 0.9 to 27 GB and RAM went
#                          to 99 per cent, and the sentinel said QUIETA because
#                          it judges only the processes foreign to the stack.
#   SONDE_SORTEGGIATE=1    alias of remedy P1 (section "Dummy node family with
#                          lead"): forces node_cpu_runaway and
#                          callback_slowdown into the lead family with draws
#                          even if the catalogue does not declare them
#
# After the paired test, two more remedies:
#   PONTE_SUBBUF_SIZE=262144 PONTE_NUM_SUBBUF=4  creation session buffers eight times
#                          smaller: test 92 (1 MiB x 8) had +217 MB of rss on
#                          every traced process. The reduction comes from the
#                          size, NOT from --buffers-uid, which is already the
#                          lttng default for user space (checked on
#                          blocks 64 and 65: from +286 to +38 MiB per process
#                          at 32 cpus; on the Pro at 24 cpus about +30). The
#                          per-process offset is about
#                          (num_subbuf + 1) x subbuf x cpu, measured, and adds
#                          to the 864 MiB of the collector's main channel
#                          (4 MiB x 8 per cpu), constant within a campaign and
#                          declared in the paper. The events discarded by the
#                          creation session are counted at closing time and end up in
#                          riavvio.json and in the INDEX.
#   the shutdown (Ctrl-C, kill -INT/-TERM, die): stop_everything stops, in
#                          order, dummy nodes, motion witness, memory guard, orchestrator,
#                          collector (INT and wait), creation session, and checks with
#                          pgrep that nothing is left. The reason is in the
#                          section "THE SHUTDOWN": the guard of run 01 of block
#                          90 survived a Ctrl-C by three hours.
#
# On the laptop in simulation launch it whole. On the robot run --dry-run
# first, then the block, with the emergency stop within reach.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
. "$SCRIPT_DIR/machine_env.sh"
COLLECTOR_DIR="${COLLECTOR_DIR:-$(cd "$REPO_DIR/.." && pwd)/collector}"
OUT_BASE="${OUT_BASE:-$REPO_DIR/experiments/results/blocchi}"
SCENARIO_DIR="${SCENARIO_DIR:-$REPO_DIR/ros2/baseline_orchestrator/scenarios}"
ORCH="$REPO_DIR/ros2/baseline_orchestrator/baseline_orchestrator/orchestrator_v2.py"
PROV="$SCRIPT_DIR/capture_provenance.py"
# The injector and the degrader are modules of the ros2_anomaly package. The
# robots have no editable install, so every call runs them with
# "python3 -m" with REPO_DIR prepended to PYTHONPATH on that command only.
# INJECTOR and DEGRADER stay as file paths for the existence checks.
INJECTOR="$REPO_DIR/ros2_anomaly/injection/anomaly_injector.py"
INJECTOR_MOD="ros2_anomaly.injection.anomaly_injector"
DEGRADER="$REPO_DIR/ros2_anomaly/injection/real_node_degradation.py"
DEGRADER_MOD="ros2_anomaly.injection.real_node_degradation"
# TARGETS is resolved further down, in the section THE ROBOT: the
# default depends on the robot, and "die" exists only from there on. The first
# use of TARGETS is in default_mode_from_catalogue, after the arguments.

# ── THE PROBERS TO STOP AT THE END OF A RECORDING ──────────────────────────
# The dummy nodes rename their own process (corr_probe, corr_link_sink, ...), so a
# search by NAME does not find them: we search the COMMAND LINE, where the
# path of the binary stays. The trailing space in the patterns is deliberate.
# The Python probers live in ros2_anomaly/injection/. Today the injector starts
# them by FILE PATH (command line ".../injection/<name>.py"); started as a
# module the command line would be "python3 -m ros2_anomaly.injection.<name>".
# Each pattern is ONE extended regex that matches both forms ("<name>.py" or
# "injection.<name>", where "." matches the "/" of the path too), so a
# process is counted once. None of them can match the command line of this
# script: a bare "<name>" could ("--only hri_memory_leak"), and pkill -f below
# would then kill the block itself.
#
# WHY A LIST AND NOT A SINGLE PATTERN. there was only
# 'degrading_node ' here: every prober written in another language or with
# another binary SURVIVED the recording and ended up inside the first
# injection of the next run, mixing the counts without saying anything.
#
# RULE: every new prober is added HERE in the same commit that writes it, and
# its NODE prefix is added to PROBE_PREFIXES in
# ros2_anomaly/data/check_protocol.py. The two lists must be kept in step.
DUMMY_NODE_PATTERNS=(
  'degrading_node '          # the five corr_*, the creep, and the new modes
  'hri_memory_leak.py|injection.hri_memory_leak'    # dummy node memory leak
  'io_probe.py|injection.io_probe'                  # I/O step and drift
  'param_flood.py|injection.param_flood'            # prober of the parameter service
  'harmless_prober.py|injection.harmless_prober'    # the paired control of the flood
  'python_probe.py|injection.python_probe'          # rclpy dummy nodes for the wire observer
  'satura_ombra '            # saturation outside ROS (satura_*_ombra)
)

# Counts the processes of ALL the declared probers.
count_dummy_nodes() {
  local n=0 c
  for pat in "${DUMMY_NODE_PATTERNS[@]}"; do
    c="$(pgrep -cf "$pat" 2>/dev/null | head -1)"; c="${c:-0}"
    n=$(( n + c ))
  done
  printf '%s' "$n"
}

# Stops ALL the declared probers: first with TERM, then with KILL.
stop_dummy_nodes() {
  for pat in "${DUMMY_NODE_PATTERNS[@]}"; do pkill -f "$pat" 2>/dev/null; done
  sleep 3
  for pat in "${DUMMY_NODE_PATTERNS[@]}"; do
    pgrep -f "$pat" >/dev/null 2>&1 && pkill -9 -f "$pat" 2>/dev/null
  done
  return 0
}

# df wants a folder that exists, and OUT_BASE is created only when recording
# starts: during the checks it is not there yet. We climb up to the first
# ancestor that already exists. Without this the disk-space check for
# io_disk_90s receives an empty string and rejects the type with a message
# that has no number.
DISK_REF="$OUT_BASE"
while [ ! -d "$DISK_REF" ] && [ "$DISK_REF" != "/" ]; do
  DISK_REF="$(dirname "$DISK_REF")"
done

RED=$'\033[0;31m'; GRN=$'\033[0;32m'; YEL=$'\033[0;33m'; BLD=$'\033[1m'; NC=$'\033[0m'
say()  { echo "${BLD}==${NC} $*"; }
ok()   { echo "   ${GRN}ok${NC}   $*"; }
warn() { echo "   ${YEL}!${NC}    $*"; }
bad()  { echo "   ${RED}KO${NC}   $*"; }
die()  { echo "   ${RED}STOP${NC} $*"; exit 1; }

# ── THE ROBOT ──
# tiago_pro is the default and leaves everything as it was: on the Pro
# campaign 2 is running with these same scripts (block 22 in progress while
# this is written) and no line of what it prints or records may change.
# $ROBOT_TIAGO changes ONLY the defaults of TARGETS and SCENARIO: the TIAGo is a
# classic TIAGo (one arm, a single gripper with two joints,
# gripper_right_finger_joint and gripper_left_finger_joint, travel 0..0.045 m,
# from limits_tiago.yaml), so the Pro catalogue (/move_group exists on
# both, but gripper_left_*, arm_left_*, hri_*, expressive_eyes do not) and the
# Pro background (gripper_finger_joint at 0.06 m: the TIAGo controller rejects
# every goal and the background runs "head only" without saying so, because
# the topic is optional) cannot be reused. Whoever passes TARGETS or SCENARIO
# from the environment wins anyway; the preflight checks that the catalogue
# declares the same robot (key robot.nome) and that the expected controllers
# are in the graph, so a wrong catalogue stops before recording. ROBOT_ORIGIN
# tells "declared" from "default": the extra lines (summary,
# piano_posizione.tsv, provenance note) come out only if ROBOT was declared,
# so as not to change a single byte of the Pro output.
if [ -n "${ROBOT:-}" ]; then ROBOT_ORIGIN="ambiente"; else ROBOT="tiago_pro"; ROBOT_ORIGIN="predefinito"; fi
# The spelling without underscore ($ROBOT_TIAGO_SHORT, tiagopro) is accepted too: it is
# the suffix run_session.sh uses to name the scenarios (<scenario>_tiago.yaml)
# and whoever copies it from there must not be stopped. It is normalised here,
# once, so every comparison below sees the canonical name. Any other value
# stops the block, in the case that follows.
case "$ROBOT" in
  tiagopro) ROBOT="tiago_pro" ;;
esac
[ -n "${ROBOT_TIAGO_SHORT:-}" ] && [ "$ROBOT" = "$ROBOT_TIAGO_SHORT" ] && ROBOT="${ROBOT_TIAGO:-$ROBOT}"
# ROBOT_KIND is the machine behind the name: tiago_pro, or tiago for the name that the local file of
# the machines gives to the TIAGo (ROBOT_TIAGO). Every comparison below looks at the kind; the name is
# what gets written.
if [ "$ROBOT" = "tiago_pro" ]; then ROBOT_KIND="tiago_pro"
elif [ -n "${ROBOT_TIAGO:-}" ] && [ "$ROBOT" = "$ROBOT_TIAGO" ]; then ROBOT_KIND="tiago"
else ROBOT_KIND=""
fi
case "$ROBOT_KIND" in
  tiago_pro)
    TARGETS_DEFAULT="$REPO_DIR/configs/faults/tiago_pro.yaml"
    SCENARIO_DEFAULT="anomaly_run_constant.yaml"
    # The tf publisher that tf_publisher_drop freezes when the catalogue does
    # not declare one: it is the name hard-wired since July, and it belongs to
    # the Pro.
    TF_DROP_DEFAULT="arm_left_kinematics_publisher" ;;
  tiago)
    TARGETS_DEFAULT="$REPO_DIR/configs/faults/tiago.yaml"
    SCENARIO_DEFAULT="anomaly_run_constant_tiago.yaml"
    # No default: on the TIAGo arm_left_kinematics_publisher does not exist, and
    # the placeholder of the catalogue (diagnostic_aggregator) matches
    # by PATH the process add_analyzer, which lives in
    # /opt/ros/humble/lib/diagnostic_aggregator/ (seen in the container
    # simulation container): better to reject the type than to freeze
    # the wrong process. The right target is TO BE CHECKED ON THE TIAGo.
    TF_DROP_DEFAULT="" ;;
  *) die "ROBOT must be tiago_pro (or tiagopro) or the name of the TIAGo in the local file of the machines (ROBOT_TIAGO, or ROBOT_TIAGO_SHORT), not '$ROBOT'" ;;
esac
if [ -z "${BRIGLIA_MEMORIA:-}" ]; then
  # statsdcc is OFF on the
  # robots and the bridle has nothing left to hold; it stays in the code
  # (BRIGLIA_MEMORIA=1) for whoever records with statsdcc alive (STATSDCC_VIVO=1).
  BRIGLIA_MEMORIA=0
fi
TARGETS="${TARGETS:-$TARGETS_DEFAULT}"

# ── Arguments ──
BLOCK_NUMBER="${1:-}"; shift 2>/dev/null || true
ONLY_TYPE=""; FROM_TYPE=""; DRY=0; LIST_ONLY=0; CEILING_ONLY=0; DO_BASELINE=1
while [ $# -gt 0 ]; do
  case "$1" in
    --only)        ONLY_TYPE="$2"; shift 2 ;;
    --from)        FROM_TYPE="$2"; shift 2 ;;
    --dry-run)     DRY=1; shift ;;
    --list)        LIST_ONLY=1; shift ;;
    --tetto)       CEILING_ONLY=1; shift ;;
    --no-baseline) DO_BASELINE=0; shift ;;
    *) die "unknown option: $1" ;;
  esac
done
case "$BLOCK_NUMBER" in
  ''|*[!0-9]*) die "the block number is missing. Usage: bash run_block.sh 1" ;;
esac

PRE_MIN="${PRE_MIN:-4}"
POST_MIN="${POST_MIN:-4}"
BASELINE_MIN="${BASELINE_MIN:-15}"
PAUSA_S="${PAUSA_S:-60}"
COLL_STOP_WAIT="${COLL_STOP_WAIT:-1200}"
SCENARIO="${SCENARIO:-$SCENARIO_DEFAULT}"

# ── Anti-position protocol ──
#
# The default mode is declared by the CATALOGUE, not by this file: the key
# protocollo_posizione.modo_predefinito of the targets yaml sits next to the
# intervals it describes, and the injector and check_fault_position.py read
# it the same way. Before, each of the three carried its own home-made
# "completo": as long as they agree nobody notices, and the day one of them
# changes and the others do not, a campaign is collected with a protocol other
# than the one we believe. MODO_POSIZIONE from the environment wins anyway, and
# the mode really used ends up in the manifest, run by run.
# Prints the declared mode, or nothing if the catalogue does not declare it,
# or "!<value>" if it declares a wrong one, or "?<reason>" if the catalogue
# could not even be read. The three cases must be kept apart: "not declared"
# is legitimate and has a fallback, "declared with a typo" does not (falling
# back there would mean collecting with a mode other than the one written in
# the file), and "unreadable" is a third case again.
#
# THE THIRD CASE IS A FIX FROM THE ADVERSARIAL CHECK. Before, a
# missing file, a file with a syntax error and a missing yaml module all ended
# in the branch "the catalogue does not declare the key", which is FALSE: the
# summary announced "modo completo" while the injector, reading the same
# missing file, did not even find the intervals and recorded with the protocol
# OFF (mode fisso in the manifest). That is exactly the gap between the mode
# believed and the mode collected that this key exists to remove. The error
# must be stated with its true cause. The same holds for the injector, which
# on an unreadable targets file behaves as on a targets file without the key.
default_mode_from_catalogue() {
  python3 - "$TARGETS" <<'PYEOF' 2>/dev/null || echo "?python3 could not read the catalogue (is the yaml module missing?)"
import sys, yaml
try:
    d = yaml.safe_load(open(sys.argv[1])) or {}
except Exception as e:
    # On a single line: this text ends up inside a STOP message, and a yaml
    # syntax error brings three or four lines with it.
    print("?" + f"{type(e).__name__}: {e}".replace("\n", " "))
    raise SystemExit(0)
m = (d.get("protocollo_posizione") or {}).get("modo_predefinito")
if m is None:
    print("")
elif str(m).strip() in ("completo", "economico", "fisso"):
    print(str(m).strip())
else:
    print(f"!{m}")
PYEOF
}
if [ -n "${MODO_POSIZIONE:-}" ]; then
  MODE_ORIGIN="environment variable"
else
  MODO_POSIZIONE="$(default_mode_from_catalogue)"
  MODE_ORIGIN="declared in $(basename "$TARGETS")"
  case "$MODO_POSIZIONE" in
    '!'*) die "protocollo_posizione.modo_predefinito is '${MODO_POSIZIONE#!}' in $TARGETS, which is not one of the three modes (completo, economico, fisso). Fix the catalogue: a typo here would change the protocol of a whole campaign" ;;
    '?'*) die "the catalogue $TARGETS cannot be read (${MODO_POSIZIONE#?}): without a catalogue we know neither which mode to use nor which intervals to draw from, and the injector would record with the position protocol OFF while this summary announces the default mode. Fix the path (TARGETS=) or the file" ;;
    '')
      # The yaml exists, reads, and does not declare the key: same fallback
      # as the injector, said out loud instead of assumed in silence.
      MODO_POSIZIONE="completo"
      MODE_ORIGIN="fallback: $(basename "$TARGETS") does not declare protocollo_posizione.modo_predefinito" ;;
  esac
fi
case "$MODO_POSIZIONE" in
  completo|economico|fisso) ;;
  *) die "MODO_POSIZIONE must be completo, economico or fisso, not '$MODO_POSIZIONE'" ;;
esac

# ── The sitting ceiling ──
# 168 minutes = 2h48. See the section at the head of the file for the
# measurement it comes from. It can be raised or turned off (TETTO_MIN=0), but
# not in silence: the value used is printed next to the verdict.
# The number is measured on the Pro (session A, 163 minutes, 3.80 -> 3.60 GHz)
# and on the TIAGo it is kept the same for comparability, but its frequency
# under long load is TO BE CHECKED ON THE TIAGo; in simulation in
# the container it means nothing, the CPU is the server's.
TETTO_MIN="${TETTO_MIN:-168}"
MINUTI_GIA_SPESI="${MINUTI_GIA_SPESI:-0}"
case "$TETTO_MIN" in
  ''|*[!0-9]*) die "TETTO_MIN must be a number of minutes, not '$TETTO_MIN'" ;;
esac
case "$MINUTI_GIA_SPESI" in
  ''|*[!0-9]*) die "MINUTI_GIA_SPESI must be a number of minutes, not '$MINUTI_GIA_SPESI'" ;;
esac

# ── THE STACK INSIDE THE TRACE: creation session (remedy P2) ──
# See the header. Here only the knobs and the estimate for the ceiling: the
# creation session opens in the section "THE CREATION SESSION" after the preflight, never in
# --list, --tetto or --dry-run.
PILA_NELLA_TRACCIA="${PILA_NELLA_TRACCIA:-0}"
RIAVVIO_PILA_CMD="${RIAVVIO_PILA_CMD:-sudo systemctl restart pal_startup}"
# Ceiling on the wait for the nodes to come back and settling minutes after.
# all 223 rcl_node_init fell in the first minute after the restart
# 600 s is ten times that, and the 5
# settling minutes are the number to MEASURE in the paired test (same file,
# §5: "if it is five minutes it is adopted everywhere").
RIAVVIO_TETTO_S="${RIAVVIO_TETTO_S:-600}"
ASSESTAMENTO_MIN="${ASSESTAMENTO_MIN:-5}"
# The silent partial stack (148 and 175 on the TIAGo, 176, 185 and 191 on
# the Pro) leaves one sign only, at the start of the block: fewer than 7
# /eulero_db_client_impl after the restart, and then eulero_manager,
# docking_manager and global_behavior_server at zero callbacks for the whole
# block. The comparison with "before" is not enough: block 192 started with
# 135 nodes, the stack still climbing. We count "after" against an absolute
# minimum, only where the family exists (the simulation has no eulero). 0
# turns the check off.
EULERO_MINIMI="${EULERO_MINIMI:-7}"
# The six chowns of campaign 2 on the Pro (done by hand before every block
#): the system.slice folder with its three control files,
# and the two files of pal_startup.service. The restart recreates the service
# folder, so the delegation must be redone AFTER, not before. In simulation
# the variable is passed empty: the container delegates the root
# (prepare_container_tiago.sh, step 5) and no restart touches it.
DELEGA_CGROUP_PATHS="${DELEGA_CGROUP_PATHS-/sys/fs/cgroup/system.slice /sys/fs/cgroup/system.slice/cgroup.procs /sys/fs/cgroup/system.slice/cgroup.subtree_control /sys/fs/cgroup/system.slice/cgroup.threads /sys/fs/cgroup/system.slice/pal_startup.service/cgroup.procs /sys/fs/cgroup/system.slice/pal_startup.service/cgroup.threads}"
# The initialisation and linking events: they are the ones the postprocess
# uses to rebuild node -> pid (rcl_node_init with vpid), callback ->
# subscription -> node and timer -> node.
# No callback_start/end, rcl_publish or rmw_take: those are recorded by the
# collector of every run, and in the creation session they would cost 200 MB/min for 168
# minutes. The timer_init stay: they are about 570 per second on the Pro
# (342,598 in 10 minutes), that is half a GB in a whole block, and
# that is the price for attaching to their node the timers created after the
# restart.
PONTE_EVENTI="${PONTE_EVENTI:-ros2:rcl_node_init ros2:rcl_subscription_init ros2:rclcpp_subscription_init ros2:rclcpp_subscription_callback_added ros2:rcl_publisher_init ros2:rcl_timer_init ros2:rclcpp_timer_link_node ros2:rclcpp_timer_callback_added ros2:rcl_service_init ros2:rclcpp_service_callback_added}"
# The buffers of the creation session channel (remedy 2a). In test
# 92 the channel was 8 sub-buffers of 1 MiB per cpu (8 x 1 MiB x 24 cpu = 192
# MiB) and EVERY traced process showed +217 MB of rss_mb_mean against block 90
# (49 processes out of 49, the dummy node too: 891.9 -> 1108.1 MB). The buffers were already per user
# (lttng_list.txt of 92: "Buffering scheme: per-user", the lttng default for
# user space), that is one physical copy per uid, but lttng-ust maps that whole
# copy into every traced process and the shared page counts in the VmRSS of
# each, which is what psutil reads: the offset only drops by reducing the
# size. The measured flow of the creation session is 75 kB/s (1600 events/s x 47 bytes,
# 0 discarded; SCR/costi_rischi/ponte_conta.json): 4 sub-buffers of 256 KiB
# per cpu = 1 MiB per cpu (24 MiB on the Pro at 24 cpus, 32 MiB in the
# container at 32) hold 14 s of the WHOLE flow on a single cpu, and the burst
# of the restart (23,708 timer_init and 247 node_init in minute 0, that is 400
# events/s, ponte_conta.json) stays below the steady state. The count of the
# discarded events in close_creation_session is the check that the choice holds.
PONTE_SUBBUF_SIZE="${PONTE_SUBBUF_SIZE:-262144}"
PONTE_NUM_SUBBUF="${PONTE_NUM_SUBBUF:-4}"
case "$PILA_NELLA_TRACCIA" in 0|1) ;; *) die "PILA_NELLA_TRACCIA must be 0 or 1, not '$PILA_NELLA_TRACCIA'" ;; esac
case "$PONTE_SUBBUF_SIZE$PONTE_NUM_SUBBUF" in *[!0-9]*) die "PONTE_SUBBUF_SIZE and PONTE_NUM_SUBBUF must be integers (${PONTE_SUBBUF_SIZE}, ${PONTE_NUM_SUBBUF})" ;; esac
case "$RIAVVIO_TETTO_S$ASSESTAMENTO_MIN" in *[!0-9]*) die "RIAVVIO_TETTO_S and ASSESTAMENTO_MIN must be integers (${RIAVVIO_TETTO_S}, ${ASSESTAMENTO_MIN})" ;; esac
# What the creation session costs, for the sitting ceiling: it is power-on time spent
# BEFORE the baseline. 120 s of restart and return of the nodes (twice the
# minute measured), 30 s of required stability, plus the settling.
# The REAL time is measured and written in ponte/riavvio.json; if it exceeds
# the estimate this is said after the creation session.
SEC_CREATION_SESSION_ESTIMATE=0
[ "$PILA_NELLA_TRACCIA" = "1" ] && SEC_CREATION_SESSION_ESTIMATE=$(( 120 + 30 + ASSESTAMENTO_MIN * 60 ))

# ── THE MOTION WITNESS (remedy P4) ──
# The orchestrator publishes the commands to the head and the gripper and does
# not check whether the robot executes them: with the emergency stop released
# the controllers reject everything in silence and the recording is of a still
# robot that believes it is moving (block 23, excluded by hand
# the next day). The motion witness is a separate rclpy node (motion_witness.py, next
# to this file) that subscribes to /joint_states and measures the excursion of
# the joints for 60 s: it exits 0 if the robot moves, 3 if it is still, 2 on
# error, and writes a JSON. The name of the node is
# collector_testimone_movimento: with the prefix collector_ rclpy_tracing skips
# it (skip_node_prefix in rclpy_tracing.py, line 35) and it does not enter the
# stack nodes.
#
# The measurements run in the BACKGROUND and do not move the onset path by a
# second: in the head baseline the only thing that changes is that the 900 s
# of sleep are split in two (150 + the rest) so the block can be stopped at
# 150 s if the robot is still, instead of after 15 minutes of lost power-on.
# 90 s after the background starts because the first goals must reach the
# controllers and the head must make at least one full sweep (4 s per command
# in the constant background, excursion 0.8 rad).
TESTIMONE="${TESTIMONE:-1}"
WITNESS_PY="$SCRIPT_DIR/motion_witness.py"
WITNESS_DELAY_S=90
WITNESS_DURATION_S=60
SOGLIA_TESTIMONE_RAD="${SOGLIA_TESTIMONE_RAD:-0.05}"
# The joints: on the Pro the head (the left gripper is optional in the
# background and the Pro has it, but the emergency stop already shows from the
# head); on the TIAGo the gripper too, which has a single commanded joint,
# gripper_left_finger_joint (limits_tiago.yaml).
case "$ROBOT_KIND" in
  tiago)     WITNESS_JOINTS_DEFAULT="head_1_joint,head_2_joint,gripper_left_finger_joint" ;;
  *)         WITNESS_JOINTS_DEFAULT="head_1_joint,head_2_joint" ;;
esac
GIUNTI_TESTIMONE="${GIUNTI_TESTIMONE:-$WITNESS_JOINTS_DEFAULT}"
case "$TESTIMONE" in 0|1) ;; *) die "TESTIMONE must be 0 or 1, not '$TESTIMONE'" ;; esac

# ── THE MEMORY GUARD (remedy P5) ──
# In blocks 23 and 26 (run cpu_gradino_nodo_vero, and in 23 already from run
# creep_nodo_vero) PAL's metrics daemon statsdcc grew from 0.9 to 13 and then
# 27 GB in 400 s, the RAM of the machine went to 99 per cent with 177-351 MB
# available (19-23 windows above 80 per cent), then statsdcc died and RAM went
# back to 21 per cent. The cohabitation sentinel said QUIETA (d_ram_pp 77)
# because it judges the processes FOREIGN to the stack, and statsdcc belongs
# to the stack. It is a real grey failure of the robot, not injected, and it
# contaminates the run: a machine that is reclaiming pages is a different
# machine.
#
# The thresholds are a priori, declared on the numbers above and on
# those of the clean runs of blocks 24 and 27 (RAM at 28-30 per cent,
# 22.3-22.8 GB available, largest process /rgbd_container at 1.0-1.3 GB):
# MemAvailable below 1500 MB (the same threshold as memory_monitor.sh, written
# when statsdcc held 26 GB with 431 MiB available) or a process
# above 5 GB of rss (four times the largest legitimate one, a fifth of the
# first sick statsdcc). The sampling is the one of memory_monitor.sh
# (MemAvailable from /proc/meminfo, the top process by rss from ps, which reads
# /proc/*/status), here every 10 s and into a tsv next to the run.
GUARDIA_MEMORIA="${GUARDIA_MEMORIA:-1}"
# ── OUR PROCESSES WAIT FOR THE TRACER UP TO 30 S (block 101) ──
# liblttng-ust, when a process starts, waits for the sessiond to finish
# registering it for at most LTTNG_UST_REGISTER_TIMEOUT milliseconds (3000 by
# default), then goes on: the events emitted before the registration are lost.
# On the Pro, with 114 registered applications, our background
# (/orchestrator_v2, Python, started 12 s after the collector) lost its
# ros2:rcl_node_init in 2 runs out of 6 of block 101 and in run 00 of test 92:
# the creation session lacks its pid 42775 and the one of run 3, while
# collector_graph_snapshot and the motion witness are always there, and in block 50
# in simulation (30 applications) nothing is missing. Without init the node is
# anonymous (unknown_<pid>) in that run. With a 30 s wait the process waits
# for the sessiond instead of losing the event; if the sessiond is dead it
# waits 30 s and then starts, and the block says so anyway (lttng-sessiond
# active is a preflight check). It applies to the child processes of this
# script (collector, background, motion witness, dummy nodes, degrader), NOT to the robot
# stack, which systemd starts with its own environment. The position of the
# onsets does not change: the injector counts the wait, from the start of the
# recording.
export LTTNG_UST_REGISTER_TIMEOUT="${LTTNG_UST_REGISTER_TIMEOUT:-30000}"
MEM_MIN_MB="${MEM_MIN_MB:-1500}"
RSS_MAX_MB="${RSS_MAX_MB:-5120}"
MEM_OGNI_S="${MEM_OGNI_S:-10}"
# The types that allocate memory ON PURPOSE: for them the rss threshold would
# fire on the injection itself (stress-ng --vm, the leaking dummy node, the target
# inflated by the degrader), so the guard records and warns but does not mark
# the run contaminated. The list is declared here and must be kept in step
# with the catalogue.
TYPES_THAT_ALLOCATE="ram_exhaust_90s hri_memory_leak pressione_memoria_nodo_vero finta_pressione_memoria_nodo_vero satura_mem satura_mem_ombra"
# ── STACK GUARD (from block 101) ──
# In run 02 of block 101 the statsdcc memory crisis made the kernel kill the
# laser drivers and the navigation too, which did not restart: `ros2 node
# list` still saw them (180 nodes), but from run 03 on the callbacks per window
# were 102 thousand instead of 267 thousand and the trace 107 MB/min instead
# of 250. No live check saw it and the block recorded two more hours on half a
# stack. The guard measures, in every recording, how much the run's ctf grows
# between PILA_T0 and PILA_T1 seconds (a stretch that is always clean: the
# draws put every onset beyond 400 s) and compares it with the flow of the head
# baseline of the SAME block, measured the same way
# (stato_pila_baseline.json): outside PILA_TOLL the stack has changed, and the
# block stops the same way as on Ctrl-C (stop_everything), because the runs
# after it would be recorded on another machine. The ctf flow is the right
# signal because in disk mode the live CSV has no callbacks (they come with
# the postprocess), while the volume of the trace is made almost entirely of
# callbacks and publications: it is the count that is missing live, read from
# disk. It calibrates itself per machine (Pro 250, TIAGo 150-180, sim 100
# MB/min) because the reference is the block's baseline. Without a baseline in
# the block (BASELINE_MIN=0) the guard measures and writes but does not judge.
# The per-run verdict is in <run>/flusso_ctf.json and in the "# pila:" line of
# the INDEX; the recorded data does not change.
GUARDIA_PILA="${GUARDIA_PILA:-1}"
PILA_T0="${PILA_T0:-60}"
PILA_T1="${PILA_T1:-180}"
PILA_TOLL="${PILA_TOLL:-0.30}"
STACK_PID=""; STACK_PID_LAST=""
# ── MEMORY BRIDLE ON statsdcc (blocks 23, 26, 101, 105) ──
# PAL's metrics daemon swells up to 27 GB in one power-on out of two on the Pro
# and the kernel, to free memory, kills the stack nodes and our background
# (101: half a stack for two hours). memory_bridle.py puts the process into a
# sibling cgroup (system.slice/briglia_statsdcc, like the degrader for CPU
# starvation) with memory.max at BRIGLIA_TETTO and swap at zero: when it
# overflows IT dies and only it, pal_startup brings it back, and the bridle
# takes it again. Its death stays in the data (it already did: 15 rebirths in
# 11 runs out of 36 in campaign 2), the machine crisis does not. It is a
# remedy of the environment, declared in the pre-registration and in the paper.
# On by default on the physical robots (Pro and TIAGo); BRIGLIA_MEMORIA=0 turns
# it off, and that must be written in NOTE.md. Log in
# <block>/briglia_statsdcc.log (one JSON line per event: briglia, morto,
# rinato).
BRIGLIA_MEMORIA="${BRIGLIA_MEMORIA-}"
BRIGLIA_PROCESSO="${BRIGLIA_PROCESSO:-statsdcc}"
BRIGLIA_TETTO="${BRIGLIA_TETTO:-3G}"
BRIDLE_PID=""; BRIDLE_PID_LAST=""
case "$GUARDIA_MEMORIA" in 0|1) ;; *) die "GUARDIA_MEMORIA must be 0 or 1, not '$GUARDIA_MEMORIA'" ;; esac
case "$MEM_MIN_MB$RSS_MAX_MB$MEM_OGNI_S" in *[!0-9]*) die "MEM_MIN_MB, RSS_MAX_MB and MEM_OGNI_S must be integers" ;; esac
# The master seed of the BLOCK. From it the master seed of every run is
# derived (master + sequence number of the run), and from the run seed the
# injector derives the three seeds of the three draws. One single number to
# note down to replay a block identically, and the three seeds per run are
# still written one by one in the manifest.
if [ -z "${SEME_POSIZIONE:-}" ]; then
  SEME_POSIZIONE="$(od -An -N4 -tu4 /dev/urandom 2>/dev/null | tr -dc '0-9')"
  SEME_POSIZIONE="${SEME_POSIZIONE:-$$}"
fi
case "$SEME_POSIZIONE" in
  ''|*[!0-9]*) die "SEME_POSIZIONE must be an integer, not '$SEME_POSIZIONE'" ;;
esac

# BAPTISM of the dummy nodes. The d30_* columns of a dummy node become valid
# only after 30 windows of life, and to give sensible statistics in the
# reference AT LEAST 45 valid observations are needed (the minimum support
# that check_protocol.py demands). So every clean dummy node must live inside the
# 00_baseline for at least 30+45=75 windows of 10 s, that is 12.5 minutes: the
# default of 15 gives 90. Whoever lowers BASELINE_MIN with the dummy nodes on
# produces a reference in which the d30 of the dummy nodes have almost no support,
# which is the recipient flaw documented.
BAPTISM_WINDOWS=75
if [ "${SONDE:-0}" = "1" ] && [ $(( BASELINE_MIN * 6 )) -lt "$BAPTISM_WINDOWS" ]; then
  die "SONDE=1 with BASELINE_MIN=${BASELINE_MIN}: at least $(( (BAPTISM_WINDOWS + 5) / 6 )) minutes of baseline are needed for the baptism of the dummy nodes (${BAPTISM_WINDOWS} windows = 30 of d30 latency + 45 of support)"
fi

# Order of the types inside the block. Three criteria, in this order.
#
# 1. network_throttle_60s FIRST, because it is the only one that uses sudo and
#    the permission expires after a quarter of an hour: at the end of a two-hour
#    block it would pass the preflight and fail the injection.
#
# 2. The anomalies that can leave the machine WORSE than they found it go
#    last: memory and disk pressure. On the TIAGo Pro
#    hri_memory_leak was the first run, and right after it PAL's metrics
#    daemon `statsdcc` held 26 GB out of 31 with swap at 88%: from that moment
#    every following run would have measured a swapping machine. If something
#    like that has to happen, better that it happens when the other ten are
#    already safe.
#
# 3. Among the rest, the node-level ones before the synthetic ones: they are
#    the ones the localisation claim rests on, and if the block stops halfway
#    it is better to have lost a synthetic one already seen in simulation than
#    one never collected.
DEFAULT_TYPES="network_throttle_60s node_cpu_runaway callback_slowdown tf_publisher_drop topic_subscriber_storm topic_spike cpu_burst_60s cpu_pulse_15s io_disk_90s ram_exhaust_90s hri_memory_leak"
TIPI="${TIPI:-$DEFAULT_TYPES}"

[ -n "$ONLY_TYPE" ] && TIPI="$ONLY_TYPE"
if [ -n "$FROM_TYPE" ]; then
  TIPI="$(echo "$TIPI" | tr ' ' '\n' | sed -n "/^${FROM_TYPE}\$/,\$p" | tr '\n' ' ')"
  [ -n "$(echo "$TIPI" | tr -d ' ')" ] || die "'$FROM_TYPE' is not in the list of types"
fi

# How long each injection type lasts, to estimate the times. These are the
# values of the targets yaml: if you change them there, change them here too,
# they only serve the estimate.
#
# this function is the FALLBACK. For the dummy node family the
# degradation length is drawn by the injector and the estimate uses the real
# plan (position_plan), not the numbers below: these remain for the classic
# types and for when the plan cannot be read.
injection_duration() {
  case "$1" in
    hri_memory_leak)        echo 90 ;;
    node_cpu_runaway)       echo 60 ;;
    callback_slowdown)      echo 60 ;;
    tf_publisher_drop)      echo 30 ;;
    topic_subscriber_storm) echo 60 ;;
    cpu_burst_60s)          echo 60 ;;
    cpu_pulse_5s)           echo 5 ;;
    cpu_pulse_15s)          echo 15 ;;
    cpu_drift_5min)         echo 305 ;;
    ram_exhaust_90s)        echo 90 ;;
    io_disk_90s)            echo 90 ;;
    network_throttle_60s)   echo 60 ;;
    # corr_* family: the anti-oracle protocol does 400 s of
    # minimum warm-up + uniform jitter 0-200 s + 300 s of degradation. Here is
    # the WORST CASE (400+200+300=900), because the time estimate must hold for
    # any draw of the jitter. The long baseline is NOT padding, it is the
    # mechanism: it serves to carve wide Step bands; the jitter keeps the d30_*
    # from being born in phase with the onset; the 300 s of degradation serve
    # the sequential methods (with 60 s there were 7 labelled windows, and no
    # method accumulates evidence in 7 windows: measured, 0/25).
    #
    # NOTE on the lead: for these types the injector starts at
    # the beginning of the run and absorbs the PRE_MIN clean minutes into the
    # warm-up (--anticipo-s), so the injector PROCESS lives PRE_MIN*60+900 s in
    # the worst case. Here, though, it stays 900: the SEC_RUN estimate already
    # adds PRE_MIN separately, and the TOTAL length of the run does not change
    # (the onset is where it was, the dummy node only starts earlier).
    callback_correlation|corr_publish_ratio|corr_cpu_per_message)  echo 900 ;;
    corr_thread_leak|corr_broken_link)                             echo 900 ;;
    # The creep: 10 min of baseline + jitter 0-200 s + 20 of ramp (worst case
    # 600+200+1200=2000, plus the lead which is already counted in PRE_MIN:
    # see the note above). Long for two reasons: the ramp must get out of the
    # band by itself so that the DETECTION lead of Slow Drift over Step is
    # measurable (a different lead, nothing to do with --anticipo-s), and the
    # baseline must be enough to calibrate the p-values.
    cpu_creep)              echo 2000 ;;
    # the drawn ramp reaches 2100 s, plus the 60 s hold
    satura_cpu|satura_mem|satura_cpu_ombra|satura_mem_ombra) echo 2160 ;;
    # The four overt faults on a real node: the length is drawn
    # by the injector from their interval, these are only the worst cases of
    # the fallback, that is the upper end declared in the catalogue.
    cpu_impulso_nodo_vero)      echo 40 ;;
    cpu_gradino_nodo_vero)      echo 90 ;;
    congelamento_nodo_vero)     echo 60 ;;
    strozzatura_rete_nodo_vero) echo 90 ;;
    # The fake recording covers the interval of all four.
    finta_nodo_vero)            echo 90 ;;
    *)                      echo 60 ;;
  esac
}

# ── Dummy node family with lead ──
# The six types of the anti-oracle protocol. For them the injector starts at
# the BEGINNING of the recording with --anticipo-s equal to the clean seconds:
# the dummy node is born with the recording (check (c) of the verifier: its life
# must not correlate with the label) and the onset stays at clean + baseline
# + jitter. The other types are NOT here on purpose: for them the injection IS
# the onset, so the clean part stays a sleep before the injector, as always.
#
# ── ELIGIBILITY IS SET BY THE CATALOGUE, NOT BY A HARD-WIRED LIST (P1) ──
# The defect, measured on blocks 21 and 25 of campaign 2: the two dummy nodes on an
# injected node (node_cpu_runaway, busy loop in the perception_logic process;
# callback_slowdown, delay in the callback of slow_processor) have a FIXED
# position, onset at 288-298 s and length 60 s, the node appears at window
# 22-24 and disappears at 34-35 out of 60. That is, the position oracle that
# the protocol removes from all the other families is still there for
# them. The cause is twofold: the gate of the injector (anomaly_injector.py,
# line ~511) turns the draws on only for the types that declare
# post_run_seconds > 0 or porta_il_protocollo_nel_log, and this function asked
# for the plan only for the six names above. The Pro catalogue declares
# nothing for the two dummy nodes, so even adding them here they would not have
# entered: both gates were closed, and in two different places.
#
# The remedy: a type is a "dummy node with lead and draws" if it is in the
# historical list OR if the TARGETS catalogue declares post_run_seconds > 0 or
# porta_il_protocollo_nel_log: true for it, that is THE SAME criterion as the
# injector gate, read from the same file. Left out, by construction, are the
# types injected with the degrader (family franco_nodo_vero, and the two twins
# with gemella_di): they declare porta_il_protocollo_nel_log too, but for them
# the wait is slept by this script and not by a dummy node, and in record() the
# real-node branch must stay theirs. The catalogue is read only once and kept
# in a cache, like MARGINS_CACHE.
#
# With today's Pro catalogue (configs/faults/tiago_pro.yaml) the computed set
# is EXACTLY the historical list: --list and --tetto come out byte for byte as
# before (checked with three diffs, seeds 317, 421 and 337). With the
# test catalogue (anomaly_targets_tiago_pro_PROVA_20260916.yaml, which declares
# for the two dummy nodes node_baseline_seconds 400, jitter 200, post_run_seconds
# 1800 and porta_il_protocollo_nel_log) the two dummy nodes enter by themselves,
# without touching this file: seed 457, wait/length/tail 483/316/716 and
# 1382/268/522.
#
# SONDE_SORTEGGIATE=1 is the ALIAS of the same thing for the two types, added
# before the remedy: it forces node_cpu_runaway and
# callback_slowdown into the family even if the catalogue does not declare
# them. If the catalogue does not declare them the injector keeps them fixed
# anyway (its gate reads the catalogue, not this variable) and the preflight
# says so; the right road is to declare them in the catalogue.
CATALOGUE_DUMMY_NODES_CACHE=""
list_catalogue_dummy_nodes() {
  if [ -z "$CATALOGUE_DUMMY_NODES_CACHE" ]; then
    CATALOGUE_DUMMY_NODES_CACHE="$(python3 -c "
import yaml
d = yaml.safe_load(open('$TARGETS')) or {}
out = []
for k, v in d.items():
    if not isinstance(v, dict):
        continue
    if v.get('famiglia') == 'franco_nodo_vero' or v.get('gemella_di'):
        continue
    try:
        post = float(v.get('post_run_seconds') or 0)
    except (TypeError, ValueError):
        post = 0.0
    if post > 0 or bool(v.get('porta_il_protocollo_nel_log')):
        out.append(k)
print(' '.join(sorted(out)))
" 2>/dev/null)"
    # "-" means "read, and nobody is there" (or unreadable catalogue: the
    # fallback is the historical list, as for the overt faults). Without the
    # sentinel value an empty cache would reread the yaml at every call.
    [ -n "$CATALOGUE_DUMMY_NODES_CACHE" ] || CATALOGUE_DUMMY_NODES_CACHE="-"
  fi
  echo "$CATALOGUE_DUMMY_NODES_CACHE"
}

is_lead_dummy_node() {
  local f
  case "$1" in
    callback_correlation|corr_publish_ratio|corr_cpu_per_message|corr_thread_leak|corr_broken_link|cpu_creep)
      return 0 ;;
    node_cpu_runaway|callback_slowdown)
      [ "${SONDE_SORTEGGIATE:-0}" = "1" ] && return 0 ;;
  esac
  for f in $(list_catalogue_dummy_nodes); do
    [ "$1" = "$f" ] && return 0
  done
  return 1
}
# The cache is filled HERE, in the parent process: inside
# "$(list_catalogue_dummy_nodes)" the assignment would happen in a subshell and be
# lost at every call (that is the case for MARGINS_CACHE, which is reread every
# time). One read only.
list_catalogue_dummy_nodes >/dev/null

# ── The twins on a real node ──
# They are not injector types: the injector knows one thing only, switching a
# dummy node on. These two are injected with real_node_degradation.py, which
# degrades a stack node from the outside without touching its code. Everything
# else in the run is identical: same collector, same background, same INDEX,
# and above all the SAME THREE position DRAWS of the twin dummy node.
is_twin() {
  case "$1" in
    creep_nodo_vero|corr_link_nodo_vero) return 0 ;;
  esac
  return 1
}

# ── The four overt faults on a real node ──
# These are injected with the degrader too, but they are NOT twins of
# anything: they do not inherit the plan from a dummy node, they have it made for
# themselves with their own run seed, and their three draw intervals are in
# their catalogue entry (wait U(520,1200), length from 15 to 90 depending on
# the type, tail U(60,600)). Why they exist and the choice of the four types
# are in the targets yaml, above the entry cpu_impulso_nodo_vero.
#
# The list is NOT written here: it is read from the catalogue, key
# `famiglia: franco_nodo_vero`, so adding or removing one is a change in one
# place only. The fallback is for when the yaml cannot be read, and it is the
# same job twin_of() does for the two twins.
MARGINS_CACHE=""
list_overt_faults() {
  if [ -z "$MARGINS_CACHE" ]; then
    MARGINS_CACHE="$(python3 -c "
import yaml
d = yaml.safe_load(open('$TARGETS')) or {}
print(' '.join(sorted(k for k, v in d.items()
                      if isinstance(v, dict)
                      and v.get('famiglia') == 'franco_nodo_vero')))
" 2>/dev/null)"
    [ -n "$MARGINS_CACHE" ] || MARGINS_CACHE="cpu_impulso_nodo_vero cpu_gradino_nodo_vero congelamento_nodo_vero strozzatura_rete_nodo_vero"
  fi
  echo "$MARGINS_CACHE"
}

is_overt_real_node() {
  local f
  for f in $(list_overt_faults); do
    [ "$1" = "$f" ] && return 0
  done
  return 1
}

# The FAKE RECORDING: it belongs to the overt-fault family, so it
# goes through every road they go through (drawn plan, preflight, degrader,
# leftover check), but the degrader launches it with --finta and the target is
# not touched. It serves as a negative control with the same shape and the
# same length distribution as the positives: the reason is in the targets
# yaml, above the entry finta_nodo_vero.
is_fake() {
  [ "$(twin_key "$1" finta)" = "True" ]
}

# The EXPECTED exit code for a type, from the yaml (key `rc_atteso`).
# Empty if not declared, and then the default applies: 0.
#
# WHY IT EXISTS. Some types have a negative outcome that is EXPECTED and
# pre-registered: `declassamento_priorita` does not bite on an idle machine,
# and that is written in black and white in the yaml. Without this key an
# expected rc=3 ended up in the INDEX as `iniezione_fallita`, and
# archive_block.sh counted it as a problem: a negative result declared in
# advance was recorded as an incident. Declaring it here is the difference
# between a verified prediction and an error to explain.
expected_rc_of() {
  twin_key "$1" rc_atteso
}

# Everything injected with the degrader: the two twins plus the four overt
# faults. It is the right predicate for the preflight, for the wait slept by
# this script and for the leftover check after the run; is_twin remains for
# the part that concerns the pairing only.
is_real_node() {
  is_twin "$1" || is_overt_real_node "$1"
}

# Which dummy node this is the twin of. It is not a table written here: it is in
# the targets yaml, key gemella_di, so whoever changes the pair changes one
# place only. The fallback is only for when the yaml cannot be read.
twin_of() {
  local p
  p="$(twin_key "$1" gemella_di)"
  if [ -n "$p" ]; then echo "$p"; return 0; fi
  case "$1" in
    creep_nodo_vero)     echo "cpu_creep" ;;
    corr_link_nodo_vero) echo "corr_broken_link" ;;
    *)                   echo "" ;;
  esac
}

twin_key() {
  python3 -c "
import sys, yaml
d = yaml.safe_load(open('$TARGETS')) or {}
v = (d.get('$1') or {}).get('$2')
sys.stdout.write('' if v is None else str(v))
" 2>/dev/null
}

# The target node of a twin, with the command-line override. An overt fault
# whose catalogue declares bersagli_ammessi has its target DRAWN by the
# injector, read from the plan into PLAN_TARGET: it wins over the nodo key.
# The same holds for the twin of the correlation: it takes the plan of the
# dummy node, with the seed of the pair, but draws the target among the
# bersagli_ammessi of its own entry (--bersagli-di). A twin without the key
# keeps its node. BERSAGLIO_GEMELLE stays the override and wins over
# everything; when it overrides a draw, the printed plan and inject_twin say
# so, not this function, which runs inside $(...) and would be called at every
# line.
twin_target() {
  if [ -n "${BERSAGLIO_GEMELLE:-}" ]; then echo "$BERSAGLIO_GEMELLE"; return 0; fi
  if [ "${PLAN_TARGET[$1]:--}" != "-" ]; then echo "${PLAN_TARGET[$1]}"; return 0; fi
  twin_key "$1" nodo
}

# True if BERSAGLIO_GEMELLE overrides the drawn target of this type.
override_beats_draw() {
  [ -n "${BERSAGLIO_GEMELLE:-}" ] && [ "${PLAN_TARGET[$1]:--}" != "-" ] && \
    [ "$BERSAGLIO_GEMELLE" != "${PLAN_TARGET[$1]}" ]
}

# The piece of label that --list adds to the node: empty without a draw, so
# the list of a catalogue without bersagli_ammessi does not change.
draw_label() {
  if override_beats_draw "$1"; then
    printf ' (OVERRIDE BERSAGLIO_GEMELLE, drawn %s)' "${PLAN_TARGET[$1]}"
  elif [ "${PLAN_TARGET[$1]:--}" != "-" ]; then
    printf ' drawn'
  fi
}

# The parameters of the mechanism, from the yaml to the degrader command line.
# One by one and not as an opaque block: if tomorrow a parameter is added to
# the degrader, one line is added here and one in the yaml, and nobody has to
# remember to touch the call.
twin_args() {
  python3 -c "
import sys, yaml
MAPPING = [('rampa_per_minuto', '--rampa-per-minuto'),
         ('intensita_iniziale', '--intensita-iniziale'),
         ('intensita_massima', '--intensita-massima'),
         ('intensita_fissa', '--intensita-fissa'),
         ('passo_rampa_s', '--passo-rampa-s'),
         ('ritardo_ms', '--ritardo-ms'),
         ('ritardo_jitter_ms', '--ritardo-jitter-ms'),
         # perdita_pct came in with the adversarial check: without it,
         # the correlation twin only delays the packets, and a constant delay
         # does not change a count per 10 s window (measured: 2403 delayed
         # packets, downstream consumer steady at 20 msg/s).
         ('perdita_pct', '--perdita-pct'),
         ('max_porte', '--max-porte'),
         ('quota_minima_frac', '--quota-minima-frac'),
         ('strozzature_al_s_minime', '--strozzature-al-s-minime'),
         ('secondi_riferimento', '--secondi-riferimento'),
         # Added with the overt-fault work.
         # stop_ms/periodo_ms are the cycle of the freezes, and without them
         # congelamento_nodo_vero would run with the default 20% stopped cycle
         # instead of the 95% declared in the catalogue.
         # frazione_misura decides at what point of the degradation the
         # effectiveness is measured: with the default 0.7 an injection of 15 s
         # ends before the measurement is closed, the driver falls back to a
         # 3 s measurement taken after the cycle and those 3 s stretch the
         # degradation beyond the drawn length. See the comment next to the
         # key in the yaml.
         ('stop_ms', '--stop-ms'),
         ('periodo_ms', '--periodo-ms'),
         ('frazione_misura', '--frazione-misura'),
         # Added with the lifecycle. ciclo_topic is the most
         # important: without a witness topic the effectiveness criterion
         # would shrink to the state the node declares ABOUT ITSELF, and a node
         # that declares itself inactive while it keeps publishing would pass
         # for a successful fault. Measured: the two managed nodes
         # of the TIAGo simulation (play_motion2_mgr and _executor) are based on
         # ACTIONS and publish NO work topic, so the target must be chosen among
         # the managed nodes that really publish, not at random.
         ('ciclo_topic', '--ciclo-topic'),
         ('ciclo_finestra_topic_s', '--ciclo-finestra-topic-s'),
         ('ciclo_silenzio_frac', '--ciclo-silenzio-frac'),
         ('ciclo_attesa_stato_s', '--ciclo-attesa-stato-s'),
         ('ciclo_attesa_testimone_s', '--ciclo-attesa-testimone-s'),
         ('ciclo_timeout_s', '--ciclo-timeout-s')]
# The fake recording: the degrader does everything and does not
# touch the target. The key is in the catalogue, like everything else, so
# adding or removing a negative control stays one line in the yaml.
FLAGS = [('con_concorrenza', '--con-concorrenza'),
            ('finta', '--finta')]
c = (yaml.safe_load(open('$TARGETS')) or {}).get('$1') or {}
out = []
for k, flag in MAPPING:
    if c.get(k) is not None:
        out += [flag, str(c[k])]
for k, flag in FLAGS:
    if c.get(k):
        out.append(flag)
sys.stdout.write(' '.join(out))
" 2>/dev/null
}

# ── The position plan of a run ──
# Asks the injector for the three drawn values WITHOUT launching anything
# (--piano-json is a pure computation). Prints five tab-separated fields:
#   attesa_s  durata_s  coda_s  modo  bersaglio
# With "-" instead of a number when that draw does not exist (mode fisso,
# mode economico for wait and length, types outside the dummy node family).
# The fifth field is the node drawn by the injector, "-" when the catalogue
# declares no bersagli_ammessi for the type. The fourth argument, optional, is
# the type whose bersagli_ammessi decide the fifth field: the twin asks for the
# plan of the dummy node ($1) but draws among its own nodes. Empty, $1 decides.
#
# The seeds are NOT passed one by one: the master seed of the run is passed
# and the injector derives the three in a stable way, so this script handles a
# single number and the manifest still receives four.
#
# EXIT CODE (from the adversarial check). The injector exits 2 when
# it REFUSES the intervals of the yaml because a guarantee breaks. Before,
# that 2 ended in the same branch as "the plan cannot be read", that is a
# yellow warning, and the block started anyway with the protocol: the
# declared guarantee ("an unacceptable interval stops the block instead of
# ruining it") was not true. Now the 2 leaves from here as a distinct code and
# the caller stops the block.
position_plan() {
  local fault_type="$1" run_seed="$2" lead="$3" targets_of="${4:-}" out rc
  out="$(PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}" python3 -m "$INJECTOR_MOD" --type "$fault_type" \
           --targets-yaml "$TARGETS" \
           --modo-posizione "$MODO_POSIZIONE" \
           --seme-posizione "$run_seed" \
           --anticipo-s "$lead" \
           ${targets_of:+--bersagli-di "$targets_of"} \
           --piano-json 2>/dev/null)"
  rc=$?
  [ "$rc" -ne 0 ] && return "$rc"
  printf '%s' "$out" | python3 -c '
import json, sys
try:
    p = json.load(sys.stdin)
except Exception:
    sys.exit(1)
def f(v):
    return "-" if v is None else f"{float(v):.1f}"
print("\t".join([f(p.get("attesa_s")), f(p.get("durata_degrado_s")),
                 f(p.get("coda_s")), str(p.get("modo_posizione", "?")),
                 str(p.get("bersaglio_nodo") or "-")]))
'
}

# The EFFECTIVE tail of a run, read from the log the injector has just
# written. It is the same source from which build_dataset copies the field
# "protocollo" into the manifest, so it is the only number that can be read
# back later: if here and there disagreed, the manifest would say one thing
# and the recording would contain another.
tail_from_log() {
  python3 - "$1" <<'PYEOF' 2>/dev/null
import json, sys
from pathlib import Path
try:
    a = json.loads(Path(sys.argv[1]).read_text())["anomalies"][0]
    c = (a.get("protocollo") or {}).get("coda_s")
except Exception:
    c = None
# int() and not round(): the comparison with the plan's tail truncates the
# same way (${coda%.*} in bash), and with rounding 778.6 would become 779
# against 778, that is a divergence warning on a tail that matches.
print("" if c is None else int(float(c)))
PYEOF
}

# ── The REAL wait of the twin dummy node ──
# We read the wait the dummy node REALLY slept, from the log of its run, which at
# this point of the block is already closed (in the TIPI list the twin comes
# right after its dummy node). If the log is not there yet, we go back to the plan
# and declare it in the manifest (attesa_fonte).
#
# HISTORY OF THIS FUNCTION, worth knowing before simplifying it.
# In economico and fisso the wait is lead + baseline + jitter, and the jitter
# is derived from the position master seed (repair (2) of repeatability, in
# anomaly_injector.py), so plan and recording agree in ALL THREE modes and the
# fallback to the plan shifts nothing. A twin that slept a wait different from
# its dummy node's, by up to 200 seconds, that is up to 20 windows, would differ
# from it in two things instead of one, which is exactly what the paired
# comparison exists to avoid. The function reads the log anyway, and it is not
# redundancy: the log is what HAPPENED, the plan is what was
# expected. If one day they diverge again (a --jitter-seed passed by hand, an
# injection redone, a binary that does not respect the plan) here we take the
# real number and the manifest declares it instead of telling the other one.
#
# KNOWN DEFECT, NOT FIXED (P9): what is read here is the wait DECLARED
# by the dummy node (protocollo.attesa_s), not the REALISED instant of its onset.
# The dummy node sleeps the wait inside its own process, which starts after the
# collector and the background and pays the rclcpp start-up before it starts
# counting; the twin instead sleeps the same number from record(), right
# after the background starts. Measured on campaign 2 of the Pro: the twin
# (creep_nodo_vero) starts about 17 s AFTER the dummy node, that is almost two
# windows. The remedy, to do once the campaign is decided: read from the
# dummy node's log the realised instant (onset_ns minus the start of the recording,
# which the collector writes in session_info.json) and sleep that, with
# attesa_fonte="istante realizzato della sonda" in the manifest. Not today: the
# paired test measures the other remedies and this one would shift the
# twin rows with respect to blocks 21-28 already collected.
wait_from_dummy_node() {
  local dummy_node="$1" f
  f="$(ls -1 "$BLOCK_DIR"/*_"$dummy_node"/anomaly_log.json 2>/dev/null | head -1)"
  [ -n "$f" ] || return 1
  python3 - "$f" <<'PYEOF' 2>/dev/null
import json, sys
from pathlib import Path
try:
    a = json.loads(Path(sys.argv[1]).read_text())["anomalies"][0]
    v = (a.get("protocollo") or {}).get("attesa_s")
except Exception:
    v = None
print("" if v is None else int(float(v)))
PYEOF
}

# ── Existence of a topic ──
# WARNING, no "ros2 topic list | grep -q". With set -o pipefail on, grep -q
# exits at the first match, ros2 dies of SIGPIPE (code 141) and the pipeline
# reports FAILURE even when the topic was there. On the robot,
# this rejected callback_slowdown and topic_spike saying that /joint_states
# and /head_controller/joint_trajectory did not exist, while both were in
# "ros2 topic list". In simulation it did not show: the list is short and
# ros2 finished before grep closed the pipe.
#
# Here the list is taken once into a variable and compared without a
# pipeline. With 180 nodes "ros2 topic list" costs a few seconds, so the cache
# also avoids repeating it for every type.
NODES_CACHE=""
node_exists() {
  local sep=$'\n'
  [ -n "$NODES_CACHE" ] || NODES_CACHE="$(timeout 30 ros2 node list 2>/dev/null)"
  case "${sep}${NODES_CACHE}${sep}" in
    *"${sep}${1}${sep}"*) return 0 ;;
  esac
  return 1
}

TOPICS_CACHE=""
topic_exists() {
  local sep=$'\n'
  [ -n "$TOPICS_CACHE" ] || TOPICS_CACHE="$(timeout 30 ros2 topic list 2>/dev/null)"
  case "${sep}${TOPICS_CACHE}${sep}" in
    *"${sep}${1}${sep}"*) return 0 ;;
  esac
  return 1
}

# ── Per-type preflight ──
# They ALL run before recording anything. The point is to know in advance
# which runs will fail, instead of finding out after burning 11 minutes of
# robot on each.
preflight_type() {
  local t="$1" topic pid_target

  # The external tools first of all. Without this check the injection starts,
  # returns rc=127 (command not found) and the run is lost: verified in
  # simulation, four runs out of nine thrown away because
  # stress-ng was not installed in the container.
  case "$t" in
    cpu_burst_60s|cpu_pulse_5s|cpu_pulse_15s|cpu_drift_5min|ram_exhaust_90s|io_disk_90s)
      command -v stress-ng >/dev/null || {
        echo "stress-ng not installed: sudo apt install stress-ng"; return 1; }
      ;;
  esac

  # The corr_* exist only as modes of degrading_node_cpp. Without the built
  # package the injector returns "not available", the run is recorded clean
  # and looks successful: the worst kind of failure, because it is silent.
  case "$t" in
    callback_correlation|corr_publish_ratio|corr_cpu_per_message|corr_thread_leak|corr_broken_link|cpu_creep)
      if ! ros2 pkg prefix degrading_node_cpp >/dev/null 2>&1; then
        echo "degrading_node_cpp not built: colcon build --packages-select degrading_node_cpp"
        return 1
      fi
      # The anti-oracle protocol wants the dummy node ALIVE after the degradation
      # (--post-s). An old binary ignores the option in silence, exits at the
      # end of the degradation and the death of the dummy node coincides with the
      # label again: the worst failure, because it is invisible until
      # check_protocol.py. Better to reject here.
      local binp help_text
      binp="$(ros2 pkg prefix degrading_node_cpp 2>/dev/null)/lib/degrading_node_cpp/degrading_node"
      # NO "| grep -q" here: with set -o pipefail grep exits at the first
      # match, the binary dies of SIGPIPE (141) and the pipeline fails PRECISELY
      # when the option is there. It is the same trap as node_exists (see
      # above), which rejected existing topics. Measured again on
      # on the robot: --post-s present in the binary and the type
      # rejected anyway.
      if [ -x "$binp" ]; then
        help_text="$("$binp" --help 2>/dev/null || true)"
        case "$help_text" in
          *--post-s*) ;;
          *) echo "degrading_node binary WITHOUT --post-s: the dummy node would die with the end of the label (oracle). Rebuild degrading_node_cpp"
             return 1 ;;
        esac
      fi
      ;;
  esac

  # The saturation wants the new binary: a
  # degrading_node without the satura_* modes would exit 2 ("modo sconosciuto")
  # with the recording already started, and the _ombra ones want satura_ombra
  # next to it.
  case "$t" in
    satura_cpu|satura_mem|satura_cpu_ombra|satura_mem_ombra)
      local pref_s
      pref_s="$(ros2 pkg prefix degrading_node_cpp 2>/dev/null)/lib/degrading_node_cpp"
      if [ ! -x "$pref_s/degrading_node" ]; then
        echo "degrading_node_cpp not built: colcon build --packages-select degrading_node_cpp"
        return 1
      fi
      case "$("$pref_s/degrading_node" --help 2>/dev/null || true)" in
        *--satura-rampa-s*) ;;
        *) echo "degrading_node binary WITHOUT the satura_* modes: rebuild degrading_node_cpp"
           return 1 ;;
      esac
      case "$t" in
        *_ombra)
          [ -x "$pref_s/satura_ombra" ] || {
            echo "satura_ombra missing in $pref_s: rebuild degrading_node_cpp"
            return 1; } ;;
      esac
      ;;
  esac

  # ── The twins on a real node ──
  # Four ways to fail, all four silent unless checked now: without the tool,
  # without the dummy node to pair with, without the target node alive, or with a
  # target the degrader will refuse. Each would cost a whole recording,
  # discovered after the fact.
  if is_real_node "$t"; then
    local node_g mech_g dummy_node_g dry_output rc_dry
    [ -f "$DEGRADER" ] || {
      echo "real_node_degradation.py not found at $DEGRADER"; return 1; }

    dummy_node_g="$(twin_of "$t")"
    # The pairing check applies ONLY to the two twins: an overt fault on a
    # real node is nobody's twin and must not be rejected for having no dummy node
    # to pair with.
    if is_twin "$t" && \
       [ "${PLAN_PAIR[$t]:-SPAIATA}" = "SPAIATA" ] && [ "${GEMELLE_SPAIATE:-0}" != "1" ]; then
      echo "the twin dummy node ($dummy_node_g) is not in this block: without it the three draws are not paired and the twin-arm comparison, which is the only reason for this run, cannot be made. Put it in TIPI, or set GEMELLE_SPAIATE=1 and write it in NOTE.md"
      return 1
    fi

    node_g="$(twin_target "$t")"
    mech_g="$(twin_key "$t" meccanismo)"
    [ -n "$node_g" ] || { echo "no target node declared for $t in the targets yaml (key 'nodo')"; return 1; }
    if ! node_exists "$node_g"; then
      if [ "${PLAN_TARGET[$t]:--}" = "$node_g" ]; then
        echo "node $node_g, drawn among the bersagli_ammessi of $t, is not in the ROS graph: the degrader would have nothing to attach to. Remove it from the list and choose the block seeds again"
      else
        echo "node $node_g is not in the ROS graph: the degrader would have nothing to attach to. Change $t.nodo in the targets yaml, or set BERSAGLIO_GEMELLE=<node>"
      fi
      return 1
    fi

    # The dry run of the degrader: it resolves the node to its pid with the
    # same convention as the collector, reports the environment, applies the
    # list of the 23 forbidden targets and, for the message delay, lists the
    # UDP ports. It touches nothing. Exit 2 = safety refusal, 6 = target not
    # found.
    # No --mappa-nodi here, and it is a declared gap: the real launch passes
    # it, but takes it from traces/session_*/node_pid_map.json INSIDE the
    # folder of the run, which the collector writes only once the recording is
    # open. At the preflight that folder does not exist yet, and a map of
    # another power-on would give dead pids. The attachment stays the one by
    # name of find_node_pid, the same the real launch uses when the map does
    # not have the node.
    dry_output="$(PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}" python3 -m "$DEGRADER_MOD" --nodo "$node_g" \
                      --meccanismo "${mech_g:-fame_cpu}" --dry-run \
                      ${GEMELLE_ROBOT_FISICO:+--conferma-robot-fisico} 2>&1)"
    rc_dry=$?
    case "$rc_dry" in
      0) ;;
      2) echo "the degrader REFUSES $node_g: $(printf '%s' "$dry_output" | grep -i 'RIFIUTO' | head -1)"
         return 1 ;;
      6) echo "the degrader does not resolve $node_g to any process (the node is in the graph but its pid does not attach): see 'PYTHONPATH=$REPO_DIR python3 -m $DEGRADER_MOD --nodo $node_g --dry-run'"
         return 1 ;;
      *) echo "dry run of the degrader exited $rc_dry on $node_g"; return 1 ;;
    esac
    # same reason as in node_exists: no pipeline with grep -q under pipefail
    if [ "$mech_g" = "ritardo_messaggi" ] && case "$dry_output" in *"porte UDP"*NESSUNA*) true ;; *) false ;; esac; then
      echo "$node_g has no open UDP ports: its DDS does not go through loopback (shared-memory transport) and netem would not bite. It would fall back to micro-freezes, which delay the PROCESSING and not the TRANSMISSION, that is another anomaly"
      return 1
    fi
    return 0
  fi

  case "$t" in
    callback_slowdown)
      topic="$(python3 -c "
import yaml;d=yaml.safe_load(open('$TARGETS')) or {}
print((d.get('callback_slowdown') or {}).get('target_topic','/joint_states'))" 2>/dev/null)"
      if ! topic_exists "$topic"; then
        echo "topic $topic does not exist: the node would subscribe to nothing and the run would be clean"
        return 1
      fi
      if ! timeout 8 ros2 topic echo --once "$topic" >/dev/null 2>&1; then
        echo "$topic exists but does not publish: no callback would be slowed down"
        return 1
      fi
      ;;
    topic_spike)
      topic="$(python3 -c "
import yaml;d=yaml.safe_load(open('$TARGETS')) or {}
print((d.get('topic_spike') or {}).get('topic','/head_controller/joint_trajectory'))" 2>/dev/null)"
      topic_exists "$topic" || { echo "topic $topic does not exist"; return 1; }
      ;;
    tf_publisher_drop)
      pid_target="$(python3 -c "
import yaml;d=yaml.safe_load(open('$TARGETS')) or {}
print((d.get('tf_publisher_drop') or {}).get('target_node','$TF_DROP_DEFAULT'))" 2>/dev/null)"
      # The default is decided by the robot (section THE ROBOT): for the TIAGo it
      # is empty on purpose, and a pgrep -f with an empty pattern would match
      # EVERY process.
      [ -n "$pid_target" ] || {
        echo "tf_publisher_drop.target_node not declared in the targets yaml and no default for $ROBOT (arm_left_kinematics_publisher belongs to the Pro)"
        return 1; }
      pgrep -f -- "$pid_target" >/dev/null 2>&1 || {
        echo "no process looks like '$pid_target': change tf_publisher_drop.target_node in the targets yaml"
        return 1; }
      ;;
    ram_exhaust_90s|hri_memory_leak)
      local free_mb cap
      free_mb="$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)"
      cap=3000
      [ "$t" = "hri_memory_leak" ] && cap=2500
      [ "${free_mb:-0}" -gt "$cap" ] || {
        echo "only ${free_mb}MB of RAM available, at least ${cap} are needed: risk of the OOM killer on the ROS nodes"
        return 1; }
      ;;
    io_disk_90s)
      local free_gb
      free_gb="$(df -BG --output=avail "$DISK_REF" 2>/dev/null | tail -1 | tr -dc '0-9')"
      [ "${free_gb:-0}" -ge 5 ] || {
        echo "only ${free_gb}GB free: stress-ng --hdd would fill the disk that is writing the trace"
        return 1; }
      ;;
    network_throttle_60s)
      sudo -n tc qdisc show dev lo >/dev/null 2>&1 || {
        echo "tc not usable without a password: run 'sudo -v' once before the block"
        return 1; }
      ;;
  esac
  return 0
}

# ── Plan and estimate ──
#
# With the anti-position protocol the estimate is no longer a worst case: the
# three draws are made HERE, before recording, by asking the injector with the
# seed of every run, and the length of the block is the real one. It is also
# the way to notice BEFORE that an interval declared in the yaml is
# unacceptable: if the injector refuses the plan, the block does not start.
N_TYPES="$(echo "$TIPI" | wc -w)"
declare -A PLAN_WAIT PLAN_DURATION PLAN_TAIL PLAN_MODE PLAN_SEED
declare -A PLAN_PAIR PLAN_ARM PLAN_SEC PLAN_TARGET

# ── The seeds, and how the twins inherit them ──
# First every type gets its run seed (master + sequence number), then the
# twins REPLACE theirs with that of the dummy node they are paired with. That is the
# whole mechanism of the paired comparison: same seed equals same wait, same
# length, same tail, to the tenth of a second. If a twin kept its own seed, the
# two rows would differ in two things (who gets sick AND where the fault
# falls) and the difference could no longer be attributed.
#
# A separate pass is needed because the twin dummy node can come AFTER the twin in
# the list of types, and then inside a single loop its seed would not be known
# yet.
#
# ── THE RUN SEED COMES FROM THE NAME OF THE TYPE, NOT FROM ITS PLACE IN THE QUEUE ──
#
# The run seed is not SEME_POSIZIONE + sequence number INSIDE THIS
# INVOCATION: a block is recorded over several power-ons, and the sequence
# number RESTARTS FROM ONE at every invocation, so the first type of every
# group would receive the very same master seed.
#
# And the three draws are derived from the master with
# sha256(master:draw_name), where the name is "attesa", "durata" or "coda"
# and the type does NOT enter. The same master therefore means the same
# quantiles, and for two types that declare the same interval it means the
# very same number. Measured with `run_block.sh --list`, seed 20260901, block
# of four groups:
#
#     position 1 of every group    tail 784.2 s  (callback_correlation,
#                                  corr_thread_leak, cpu_impulso_nodo_vero)
#     position 2 of every group    tail 720.9 s  (corr_publish_ratio,
#                                  corr_broken_link, cpu_gradino_nodo_vero)
#     position 3 of every group    tail 558.6 s  (corr_cpu_per_message,
#                                  congelamento_nodo_vero)
#
# That is, a block of thirteen recordings would have had FOUR distinct tails
# instead of twelve, and the four corr with the same intervals would have
# repeated in pairs in the wait too. Criterion (2) of the verifier asks for at
# least ten distinct tail values and the dry check promised 56 over 84
# recordings: that check generates the seeds on a single queue and could not
# see this. It would have been a block more regular than the manifest would
# have told, that is the worst possible defect for this campaign.
#
# The remedy keeps everything there was: the seed is derived from the master
# AND from the name of the type, with the same sha256 as the injector. So
# SEME_POSIZIONE alone still replays the block identically, the seed no longer
# depends on how the types are spread over the groups (moving an overt fault
# from one group to another no longer changes its geometry), and the twins
# keep inheriting the seed of their dummy node right below, which is what makes
# them paired.
seed_of_type() {
  python3 -c "
import hashlib, sys
h = hashlib.sha256(f'{int(sys.argv[1])}:tipo:{sys.argv[2]}'.encode()).digest()
print(int.from_bytes(h[:4], 'big'))
" "$SEME_POSIZIONE" "$1" 2>/dev/null
}

i=0
for t in $TIPI; do
  i=$((i+1))
  PLAN_SEED[$t]="$(seed_of_type "$t")"
  # Fallback, if python3 does not answer: the old count by position. Worse
  # than the new one, but better than an empty seed, and it shows in the
  # printed plan.
  [ -n "${PLAN_SEED[$t]}" ] || PLAN_SEED[$t]="$(( SEME_POSIZIONE + i ))"
  PLAN_PAIR[$t]="-"
  if is_real_node "$t"; then PLAN_ARM[$t]="nodo_vero"; else PLAN_ARM[$t]="sonda"; fi
done
for t in $TIPI; do
  is_twin "$t" || continue
  twin_dummy_node="$(twin_of "$t")"
  if [ -n "$twin_dummy_node" ] && [ -n "${PLAN_SEED[$twin_dummy_node]:-}" ]; then
    PLAN_SEED[$t]="${PLAN_SEED[$twin_dummy_node]}"
    PLAN_PAIR[$t]="b${BLOCK_NUMBER}_${twin_dummy_node}"
    PLAN_PAIR[$twin_dummy_node]="b${BLOCK_NUMBER}_${twin_dummy_node}"
  else
    # Without the dummy node in the block there is nothing to pair with: the twin
    # keeps its own seed and is marked SPAIATA. The preflight rejects it,
    # unless explicitly overridden.
    PLAN_PAIR[$t]="SPAIATA"
  fi
done

SEC_RUN=0
i=0
for t in $TIPI; do
  i=$((i+1))
  run_seed="${PLAN_SEED[$t]}"
  PLAN_WAIT[$t]="-"; PLAN_DURATION[$t]="-"; PLAN_TAIL[$t]="-"
  PLAN_MODE[$t]="fisso"; PLAN_TARGET[$t]="-"
  # The type the plan comes from: itself for everyone, the TWIN DUMMY NODE for the
  # two real-node twins. It is needed already here, because the fallback of
  # the estimate (injection_duration) too must be the twin dummy node's and not the
  # generic 60 s default.
  plan_type="$t"
  is_twin "$t" && plan_type="$(twin_of "$t")"
  # Who decides the target: for the twin its own entry, not the dummy node's; for
  # all the others nobody, that is the type of the plan.
  targets_of=""
  is_twin "$t" && targets_of="$t"
  # Seconds of this run, in the protocol: clean + worst-case
  # degradation + recovery + pause. It is also the fallback if the plan cannot
  # be read.
  sec_wait=$(( PRE_MIN * 60 ))
  sec_degradation="$(injection_duration "${plan_type:-$t}")"
  sec_tail=$(( POST_MIN * 60 ))
  # The plan is asked ONLY for the dummy node family and its twins: for the other
  # types the field "protocollo" does not exist in their log, so a draw would
  # not reach the manifest and the length of the injection is decided by the
  # tool (stress-ng, tc), not by the yaml.
  #
  # A twin asks for the plan OF ITS DUMMY NODE (tipo_piano) with the dummy node's seed:
  # that is how the three values come out identical. The degrader then
  # receives that same plan as a file and copies it into its own log, so the
  # manifest too will say the same thing for the two rows.
  # Who is entitled to a drawn plan: the dummy node family (which sleeps it inside
  # the dummy node's warm-up), the two twins (which take their dummy node's) and
  # the four overt faults on a real node, which ask for the plan OF
  # THEMSELVES. For them the condition is not "you are a dummy node", it is "your
  # log will carry the protocollo field into the manifest": the degrader
  # always writes it, so the three draws arrive where they must. For the
  # classic types everything stays as it was, POST_MIN tail included.
  if [ -f "$INJECTOR" ] && [ -n "$plan_type" ] && \
     { is_lead_dummy_node "$plan_type" || is_overt_real_node "$plan_type"; }; then
    row="$(position_plan "$plan_type" "$run_seed" "$(( PRE_MIN * 60 ))" "$targets_of" 2>/dev/null)"
    rc_plan=$?
    if [ "$rc_plan" = "2" ]; then
      # The injector REFUSED the intervals of the targets yaml: an existing
      # guarantee breaks (wait below the minimum, tail beyond the dummy node's
      # survival, inverted bounds). It is not an unreadable plan and recording
      # is pointless: every injection of the dummy node family would fail with the
      # same error. The computation is rerun with the error in plain sight (it
      # is a pure computation, it touches nothing) and the block stops.
      echo
      PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}" python3 -m "$INJECTOR_MOD" --type "$plan_type" \
        --targets-yaml "$TARGETS" \
        --modo-posizione "$MODO_POSIZIONE" \
        --seme-posizione "$run_seed" \
        --anticipo-s "$(( PRE_MIN * 60 ))" \
        ${targets_of:+--bersagli-di "$targets_of"} \
        --piano-json >/dev/null || true
      die "the position intervals declared in $TARGETS are not acceptable for $plan_type (message above): fix the yaml, or start with MODO_POSIZIONE=fisso and write it in NOTE.md"
    fi
    if [ -n "$row" ]; then
      PLAN_WAIT[$t]="$(printf '%s' "$row" | cut -f1)"
      PLAN_DURATION[$t]="$(printf '%s' "$row" | cut -f2)"
      PLAN_TAIL[$t]="$(printf '%s' "$row" | cut -f3)"
      PLAN_MODE[$t]="$(printf '%s' "$row" | cut -f4)"
      # The drawn target holds for the overt faults, which ask for the plan of
      # themselves, and for the twins, which draw it among their own
      # bersagli_ammessi with the seed of the pair. Without the key the fifth
      # field is "-" and the twin keeps its node. The dummy node stays out: it is
      # not on a real node and its entry has no such key.
      if is_real_node "$t"; then
        PLAN_TARGET[$t]="$(printf '%s' "$row" | cut -f5)"
        [ -n "${PLAN_TARGET[$t]}" ] || PLAN_TARGET[$t]="-"
      fi
      # The plan's attesa_s is already the total from the start of the
      # recording to the onset, lead included: PRE_MIN must not be added
      # again.
      sec_wait="${PLAN_WAIT[$t]%.*}"
      sec_degradation="${PLAN_DURATION[$t]%.*}"
      [ "${PLAN_TAIL[$t]}" != "-" ] && sec_tail="${PLAN_TAIL[$t]%.*}"
    else
      warn "position plan not readable for $t: the protocol of 12/8 is used"
    fi
  fi
  # The seconds of THIS recording, pause included. They serve the ceiling
  # check: when a sitting exceeds, the first thing to know is
  # which recording makes it exceed, because that is the one to move to
  # another power-on.
  PLAN_SEC[$t]=$(( sec_wait + sec_degradation + sec_tail + PAUSA_S ))
  SEC_RUN=$(( SEC_RUN + PLAN_SEC[$t] ))
done
SEC_TOT=$SEC_RUN
[ "$DO_BASELINE" = "1" ] && SEC_TOT=$(( SEC_TOT + BASELINE_MIN*60 ))
# How much the raw trace weighs, as a function of the nodes of the ROS GRAPH,
# which is the quantity this script measures with "ros2 node list".
# Measurements in disk mode:
#   session B, simulation, graph   30 nodes   5.8 GB / 60.3 min =  98 MB/min
#   session C, robot,      graph  199 nodes   9.7 GB / 50.5 min = 192 MB/min
#
# Line through the two points: 81 + 0.56 per node. There is a large fixed
# share, so a plain proportion is badly wrong.
# On the TIAGo in simulation the line does NOT hold: with the 24 nodes of the
# graph (counted in the simulation container) it gives 94
# MB/min, but a test in the simulation container
# measured 134.6 MB/min on block 101, 119 on block 102 and 140 on the baseline
# alone (1819 MB in 780 s): one and a half times the line. The 92-98 MB/min
# this comment quoted were not measured on the TIAGo. So
# with ROBOT=$ROBOT_TIAGO the estimate is MB_PER_MIN_TIAGO=140, the highest of the
# three measured (a block of 168 minutes makes about 23 GB), and the line is
# used only if it gives more, that is on the physical TIAGo, where the number of
# nodes is TO BE CHECKED ON THE TIAGo and the estimate stays an estimate. With
# ROBOT not declared the line is the usual one, identical.
#
# WARNING, mistake already made: a first version mixed the nodes
# of the graph (30, from simulation) with the nodes DISCOVERED by the collector
# (86 and 68, from the robot), which on the robot are less than half of the
# graph because one process hosts many nodes. It gave 347 MB/min at 180 nodes
# against the real 181, and the disk-space check blocked a block that fitted
# perfectly well. The two quantities are not interchangeable.
#
# Until the number of nodes is known the worst case is used: 192 is session C
# on the Pro; for the TIAGo it is the baseline, 140 (see above),
# which is also the number the 23 GB ceiling was decided with.
MB_PER_MIN_TIAGO=140
MB_PER_MIN=192
[ "$ROBOT_KIND" = "tiago" ] && MB_PER_MIN=$MB_PER_MIN_TIAGO
MB_TOT=$(( SEC_TOT / 60 * MB_PER_MIN ))

echo
echo "${BLD}Block $BLOCK_NUMBER${NC}  ($N_TYPES types)"
echo "   scenario : $SCENARIO"
[ "$ROBOT_ORIGIN" = "ambiente" ] && echo "   robot    : $ROBOT (catalogue $(basename "$TARGETS"))"
echo "   run      : ${PRE_MIN} min clean + injection + ${POST_MIN} min recovery"
echo "   position : mode $MODO_POSIZIONE ($MODE_ORIGIN), master seed of the block $SEME_POSIZIONE"
[ "$DO_BASELINE" = "1" ] && echo "   baseline : ${BASELINE_MIN} min at the head of the block"
[ "$PILA_NELLA_TRACCIA" = "1" ] && echo "   creation session   : stack restarted inside an LTTng creation session before the baseline ('$RIAVVIO_PILA_CMD', about $(( SEC_CREATION_SESSION_ESTIMATE / 60 )) min of power-on)"
echo "   duration : about $(( SEC_TOT / 60 )) minutes"
echo "   disk     : about $(( MB_TOT / 1024 )) GB of raw trace"
echo "   output   : $OUT_BASE/blocco$BLOCK_NUMBER"
echo

# The drawn plan, run by run. It must be looked at BEFORE starting: it is the
# only moment when a 25-minute tail can still be refused.
show_plan() {
  local t
  printf "   %-22s %9s %9s %9s  %-9s %-10s %s\n" \
    "type" "wait" "degrad." "tail" "mode" "arm" "pair"
  for t in $TIPI; do
    printf "   %-22s %8ss %8ss %8ss  %-9s %-10s %s\n" "$t" \
      "${PLAN_WAIT[$t]}" "${PLAN_DURATION[$t]}" "${PLAN_TAIL[$t]}" \
      "${PLAN_MODE[$t]}" "${PLAN_ARM[$t]}" "${PLAN_PAIR[$t]}"
  done
  echo
  echo "   the three draws are independent and their seeds go into the manifest,"
  echo "   run by run. To replay this block identically: SEME_POSIZIONE=$SEME_POSIZIONE"
  # The two rows of a pair must have the same three numbers: it is the only
  # thing to look at in this table before starting a twin-arm block. If they
  # do not match, the paired comparison does not hold and there is no later
  # moment to notice it.
  for t in $TIPI; do
    is_twin "$t" || continue
    local s; s="$(twin_of "$t")"
    if [ "${PLAN_PAIR[$t]}" = "SPAIATA" ]; then
      warn "$t is UNPAIRED (SPAIATA): $s is not in the block, the paired comparison will not be possible"
    elif [ "${PLAN_WAIT[$t]}" = "${PLAN_WAIT[$s]:-}" ] && \
         [ "${PLAN_DURATION[$t]}" = "${PLAN_DURATION[$s]:-}" ] && \
         [ "${PLAN_TAIL[$t]}" = "${PLAN_TAIL[$s]:-}" ]; then
      ok "pair ${PLAN_PAIR[$t]}: $s and $t have the same three draws (seed ${PLAN_SEED[$t]})"
    else
      warn "pair ${PLAN_PAIR[$t]}: $s and $t do NOT have the same three draws. The paired comparison does not hold: stop and find out why"
    fi
  done
}
if [ "$MODO_POSIZIONE" != "fisso" ]; then
  show_plan
  echo
fi

# The override of the drawn target. It is said here, outside show_plan,
# because it must appear in every position mode and also with --list: whoever
# goes through the seeds must see that the printed target is not the draw.
# Without BERSAGLIO_GEMELLE it prints nothing.
for t in $TIPI; do
  override_beats_draw "$t" && \
    warn "BERSAGLIO_GEMELLE=$BERSAGLIO_GEMELLE overrides the drawn target of $t (${PLAN_TARGET[$t]}): the run does not follow the draw, and the record will write it in protocollo.bersaglio_deroga. Write it in NOTE.md"
done

# ── REFUSING A SITTING THAT EXCEEDS ──
#
# The plan is already computed and it is not an estimate: the three draws are
# the ones that will be recorded, so the length of this sitting is known now,
# BEFORE switching the collector on. If it exceeds, the only useful moment to
# notice is this one: afterwards, the power-on is spent.
#
# WHAT GOES INTO THE COUNT, and why SEC_TOT is not enough.
#
#   the plan                 wait + degradation + tail + PAUSA_S for every
#                            recording, head baseline included.
#                            the recordings are NINE and not seven: the two
#                            real-node twins last as long as the dummy nodes they
#                            are paired with, because they inherit the three
#                            draws, and they count like all the others.
#   the fixed costs          SEC_TOT counts the sleeps and not the rest. Every
#                            recording pays the start of the collector (12 s),
#                            the start of the background (5 s), the stop of the
#                            background and of the collector and the copy of
#                            graph.json. That is about half a minute per
#                            recording, which over nine makes five minutes:
#                            neglecting them would mean passing sittings that
#                            then really exceed, that is a check that behaves
#                            well only with the easy cases.
#   the minutes already spent the ceiling applies to the POWER-ON. In
#                            sim_session.sh sitting 1 first records the
#                            reference D (45 min) and then the block, on the
#                            same power-on: from in here this cannot be known,
#                            so the caller declares it with MINUTI_GIA_SPESI.
#
# WHAT DOES NOT GO IN, declared: the human time between one sitting and the
# next, the post-processing (which is not done here, POSTPROCESS=0) and the
# relaunches after a failure. The count is for the good case where everything
# goes right at the first try.
#
# THE COUNT IS OVER ALL THE TYPES, not only over those that will pass the
# per-type preflight, because the refusal comes before it: if a type cannot be
# run the sitting will be shorter than this and the check will have refused a
# sitting that would have fitted. It is the error on the right side, and in any
# case a type that does not pass the preflight is something to fix, not to
# budget for.
# MEASURED, not estimated (adversarial check): set by eye from the two
# `sleep`s of record() it would be the weakest piece of the count, so it is
# measured on the 30 honest runs already collected
# (blocks 16-20 of the simulation): for each one the
# difference between durata_s of INDICE.tsv, which is timed, and the plan
# declared in its anomaly_log.json (baseline_totale_s + duration_seconds +
# POST_MIN at 120 s) averages 29.8 s, standard deviation 1.4, from 27.7 to
# 33.6. It does not grow with the length of the recording (correlation 0.07 on
# runs from 18 to 40 minutes), because in disk mode the collector decodes
# nothing at closing time. The six head baselines cost 26-28 s with the same
# count. 30 s is therefore the right value, with a hair of margin.
# One case stays uncovered: the longest recording measured is 40 minutes and
# with mode completo up to 57 are foreseen. If the final flush grew with the
# trace, the count would be optimistic by a few tens of seconds per recording;
# the null correlation says it does not grow, but the sample does not reach
# that far.
FIXED_COST_PER_RUN_S=30
N_RECORDINGS="$N_TYPES"
[ "$DO_BASELINE" = "1" ] && N_RECORDINGS=$(( N_RECORDINGS + 1 ))
SEC_COSTS=$(( N_RECORDINGS * FIXED_COST_PER_RUN_S ))
# The creation session (remedy P2) is power-on spent before the baseline: it enters the
# count with its estimate, zero when it is off.
SEC_SITTING=$(( SEC_TOT + SEC_COSTS + MINUTI_GIA_SPESI * 60 + SEC_CREATION_SESSION_ESTIMATE ))
MIN_SITTING=$(( SEC_SITTING / 60 ))

# The longest recording of the plan: when the sitting exceeds it is the one to move.
LONGEST_TYPE=""; SEC_LONGEST=0
for t in $TIPI; do
  if [ "${PLAN_SEC[$t]:-0}" -gt "$SEC_LONGEST" ]; then
    SEC_LONGEST="${PLAN_SEC[$t]}"; LONGEST_TYPE="$t"
  fi
done

# The group of types to keep together when splitting: a twin pair cannot be
# split over two sittings, because the three draws are inherited from the
# dummy node's run seed and that depends on the position in the TIPI list of THIS
# invocation. In two different invocations the numbers would differ and the
# two rows would differ in two things instead of one.
suggest_split() {
  local t s group="" margins=""
  for t in $TIPI; do
    if is_twin "$t"; then
      s="$(twin_of "$t")"
      [ -n "$s" ] && group="$group $s $t"
    elif is_overt_real_node "$t"; then
      margins="$margins $t"
    fi
  done
  [ -n "$group" ] && echo "        the pairs NOT to split:$(echo " $group" | tr -s ' ')"
  # The four overt faults instead can be split at will: they are not paired
  # with anything and their run seed does not depend on who sits next to
  # them... actually it does: it depends on the POSITION in the TIPI list.
  # That is, moving them changes the draw, it does not break it. They sit well
  # together because they are the four shortest recordings of the block, and
  # four short ones make a power-on that fits comfortably.
  [ -n "$margins" ] && echo "        the overt faults on a real node (movable, not paired):$(echo " $margins" | tr -s ' ')"
}

check_ceiling() {
  local refuse="$1" beyond
  if [ "$TETTO_MIN" = "0" ]; then
    warn "sitting ceiling OFF (TETTO_MIN=0): the sitting lasts ${MIN_SITTING} minutes and nobody will stop it. Write it in NOTE.md"
    return 0
  fi
  local already=""
  [ "$MINUTI_GIA_SPESI" != "0" ] && already=" + ${MINUTI_GIA_SPESI} already spent on this power-on"
  [ "$SEC_CREATION_SESSION_ESTIMATE" != "0" ] && already="$already + $(( SEC_CREATION_SESSION_ESTIMATE / 60 )) of creation session (stack restart, estimate)"
  echo "   sitting  : ${MIN_SITTING} min = $(( SEC_TOT / 60 )) of plan + $(( SEC_COSTS / 60 )) of fixed costs${already} (ceiling ${TETTO_MIN})"
  if [ "$MIN_SITTING" -le "$TETTO_MIN" ]; then
    ok "the sitting stays under the ceiling of ${TETTO_MIN} minutes ($(( TETTO_MIN - MIN_SITTING )) to spare)"
    return 0
  fi
  beyond=$(( MIN_SITTING - TETTO_MIN ))
  bad "the sitting EXCEEDS the ceiling by ${beyond} minutes: ${MIN_SITTING} against ${TETTO_MIN} (2h48)"
  echo "        the longest recording is $LONGEST_TYPE, $(( SEC_LONGEST / 60 )) minutes"
  suggest_split
  echo "        the ceiling comes from a measurement: on session A, 163 continuous minutes,"
  echo "        the CPU went down from 3.80 to 3.60 GHz. Beyond that there is no data at all."
  echo "        The remedies, in order of preference:"
  echo "          1. another seed: SEME_POSIZIONE=<n> bash $0 $BLOCK_NUMBER --list, until it fits"
  echo "          2. split into two or three sittings with TIPI=\"...\", keeping every"
  echo "             twin pair together and ALTERNATING from one block to the next which"
  echo "             half each one is in, otherwise type and power-on are confounded again"
  echo "          3. MODO_POSIZIONE=economico, the declared lever for when machine time"
  echo "             is not enough (position oracle 0.874 instead of 0.687: time is"
  echo "             bought by paying in quality, and it must be written in NOTE.md)"
  echo "          4. exceed on purpose: SFORA_TETTO=1, and write it in NOTE.md"
  if [ "$refuse" != "rifiuta" ]; then
    return 1
  fi
  if [ "${SFORA_TETTO:-0}" = "1" ]; then
    warn "SFORA_TETTO=1: recording anyway, exceeding by ${beyond} minutes. WRITE IT IN the block's NOTE.md"
    return 0
  fi
  die "sitting refused before starting: it exceeds by ${beyond} minutes (see the four remedies above). Nothing was recorded and no power-on was spent"
}

# ── --tetto: the same question as --list, but as an exit code ──
# (adversarial check.)
#
# --list prints the verdict and always exits 0, which is fine for a person
# reading. But whoever needs to know is not only a person: sim_session.sh
# records the 45-minute reference D BEFORE calling run_block, and without an
# answer readable by a script it noticed the refusal with three quarters of an
# hour of power-on already spent, that is the refusal came halfway through the
# sitting instead of before it. Here: 0 = fits, 3 = exceeds. SFORA_TETTO=1
# brings it back to 0, because the override applies to this question too. It
# does not print the list of runs and touches nothing: it is the same pure
# computation as --list.
if [ "$CEILING_ONLY" = "1" ]; then
  if check_ceiling avvisa; then
    exit 0
  fi
  [ "${SFORA_TETTO:-0}" = "1" ] && exit 0
  exit 3
fi

if [ "$LIST_ONLY" = "1" ]; then
  i=0
  for t in $TIPI; do
    i=$((i+1))
    if [ "${PLAN_TAIL[$t]}" != "-" ]; then
      arm_label=""
      is_twin "$t" && arm_label="  [real node $(twin_target "$t")$(draw_label "$t"), twin of $(twin_of "$t")]"
      is_overt_real_node "$t" && arm_label="  [real node $(twin_target "$t")$(draw_label "$t"), overt fault $(twin_key "$t" meccanismo)]"
      printf "   %2d. %-24s wait %ss, degradation %ss, tail %ss%s\n" \
        "$i" "$t" "${PLAN_WAIT[$t]}" "${PLAN_DURATION[$t]}" "${PLAN_TAIL[$t]}" \
        "$arm_label"
    else
      printf "   %2d. %-24s injection %3ds, run %d min\n" \
        "$i" "$t" "$(injection_duration "$t")" \
        "$(( (PRE_MIN*60 + $(injection_duration "$t") + POST_MIN*60) / 60 ))"
    fi
  done
  echo
  # --list is "what it would do": it says whether the sitting exceeds and by
  # how much, but it refuses nothing, because there is nothing to refuse, and
  # it ALWAYS exits 0. It is also the way to try one seed after another until
  # one that fits comes out, without switching the robot on. Whoever wants the
  # same answer as an exit code uses --tetto, below.
  check_ceiling avvisa || true
  exit 0
fi

# ── General preflight ──
say "checks"
# The sitting ceiling is the very first check, even before ROS: refusing here
# costs nothing, and every check further on costs at least the time of asking
# the graph.
check_ceiling rifiuta
[ -f "$INJECTOR" ] || die "anomaly_injector.py not found at $INJECTOR"
if [ ! -f "$TARGETS" ]; then
  # The code defaults are the Pro's (/move_group, gripper_left_*,
  # arm_left_kinematics_publisher): on another robot they are not a fallback,
  # they are an error. On the Pro the usual warning stays.
  if [ "$ROBOT" = "tiago_pro" ]; then
    warn "targets yaml missing ($TARGETS): the code defaults are used"
  else
    die "targets yaml missing ($TARGETS): with ROBOT=$ROBOT the code defaults are the Pro's, nothing is recorded"
  fi
fi
[ -z "${ROS_DISTRO:-}" ] && die "ROS not sourced (source /opt/ros/humble/setup.bash)"
command -v ros2 >/dev/null || die "ros2 not in PATH"

if ! python3 -c "import ros2_collector" 2>/dev/null; then
  export PYTHONPATH="$COLLECTOR_DIR/src:${PYTHONPATH:-}"
  python3 -c "import ros2_collector" 2>/dev/null \
    || die "ros2_collector not importable (COLLECTOR_DIR=$COLLECTOR_DIR)"
fi
ok "collector importable"

grep -qE "^capture_mode:[[:space:]]*disk" "$COLLECTOR_DIR/config.yaml" \
  || warn "capture_mode is not 'disk': the collector will analyse during the collection and will cost the robot CPU"

# Honest mode (schema 2: attribution_source, NA against zero, tombstones,
# generation, graph.json). When it is off the CSVs come out in the old format:
# legitimate but almost never wanted, so it is said loudly.
awk '/^onesta:/{f=1;next} f&&/^[^[:space:]]/{f=0} f&&/enabled:[[:space:]]*true/{ok=1} END{exit !ok}' \
    "$COLLECTOR_DIR/config.yaml" \
  || warn "honest mode OFF in the collector config: the CSVs will come out in schema 1 (turn on onesta.enabled in $COLLECTOR_DIR/config.yaml)"

pgrep -x lttng-sessiond >/dev/null || die "lttng-sessiond not running: lttng-sessiond --daemonize"
ok "lttng-sessiond running"

# The alias SONDE_SORTEGGIATE=1 (remedy P1) without the catalogue behind it:
# run_block would treat the two dummy nodes as the lead family but the injector,
# which reads the catalogue, would keep them fixed. It is said, it does not
# stop: it is a recordable block, only not the one the variable promises.
if [ "${SONDE_SORTEGGIATE:-0}" = "1" ]; then
  for t in node_cpu_runaway callback_slowdown; do
    case " $(list_catalogue_dummy_nodes) " in
      *" $t "*) ;;
      *) case " $TIPI " in *" $t "*) warn "SONDE_SORTEGGIATE=1 but $(basename "$TARGETS") declares neither post_run_seconds nor porta_il_protocollo_nel_log for $t: the injector will keep it FIXED (onset at clean + 60 s). Declare it in the catalogue, as in anomaly_targets_tiago_pro_PROVA_20260916.yaml" ;; esac ;;
    esac
  done
fi

# The C++ node is the only one that produces real callback tracepoints.
# Without it, the three node-level types fall back on the Python scripts: they
# run, give no error, and leave the eight cb_* columns empty on the guilty
# node. Silent and useless, so it must be said here.
if ros2 pkg executables degrading_node_cpp >/dev/null 2>&1; then
  ok "degrading_node_cpp available: the callback channels will be measurable"
else
  warn "degrading_node_cpp NOT built: hri_memory_leak, node_cpu_runaway and"
  warn "callback_slowdown will fall back on the Python version, which creates no"
  warn "traceable callbacks. Build it first if you need the localisation:"
  warn "  mkdir -p ~/anomaly_ws/src && ln -sfn $REPO_DIR/robot/degrading_node_cpp ~/anomaly_ws/src/"
  warn "  cd ~/anomaly_ws && colcon build --packages-select degrading_node_cpp && . install/setup.bash"
fi

NODE_COUNT="$(timeout 15 ros2 node list 2>/dev/null | grep -c . || echo 0)"
[ "$NODE_COUNT" -gt 3 ] || die "only $NODE_COUNT ROS nodes visible: switch the robot or the simulation on first"
ok "$NODE_COUNT ROS nodes visible"

# statsdcc (second pass): PAL's metrics daemon has a memory bug of its
# own (race on the flush, patch sent to PAL) and in the second pass it is OFF
# on the physical robots: the stack is the same in every block and no node
# dies and comes back by itself. If it is alive the block stops here, before
# spending the power-on; STATSDCC_VIVO=1 records anyway (first pass).
check_statsdcc_off() {
  local where="$1" pids
  [ -n "${GEMELLE_ROBOT_FISICO:-}" ] || return 0
  pids="$(pgrep -x statsdcc | tr '\n' ' ')"
  if [ -z "$pids" ]; then
    ok "statsdcc off ($where)"
    return 0
  fi
  if [ "${STATSDCC_VIVO:-0}" = "1" ]; then
    warn "statsdcc ALIVE ($where, pid $pids) and STATSDCC_VIVO=1: recording with the first-pass stack, write it in NOTE.md"
    return 0
  fi
  die "statsdcc is ALIVE ($where, pid $pids): the second pass wants it off persistently; or STATSDCC_VIVO=1 to record anyway"
}
check_statsdcc_off "before the block"

# ── Creation session preflight (remedy P2): sudo, lttng, available events ──
# What the creation session will use in a minute is checked HERE, before any recording:
# 'sudo -n' because the restart and the chowns cannot ask for a password
# halfway through the block (on the Pro: 'sudo -v' before launching), the lttng
# command, and which of the initialisation events the registered applications
# declare ('lttng list -u' sees only the live processes with lttng-ust: after
# the restart the new ones declare the same). With --dry-run it stops here and
# prints what it would do: no session, no restart.
CREATION_SESSION_EVENTS_OK=""
if [ "$PILA_NELLA_TRACCIA" = "1" ]; then
  sudo -n true 2>/dev/null || die "PILA_NELLA_TRACCIA=1 but 'sudo -n true' fails: the stack restart and the cgroup delegation would ask for the password halfway through the block. Run 'sudo -v' first, or set PILA_NELLA_TRACCIA=0"
  command -v lttng >/dev/null || die "PILA_NELLA_TRACCIA=1 but the lttng command is missing: without it no creation session can be opened"
  command -v babeltrace2 >/dev/null || warn "babeltrace2 missing: at the end of the block the creation session will be summarised by its size on disk, not by the number of events"
  [ -n "$RIAVVIO_PILA_CMD" ] || die "RIAVVIO_PILA_CMD is empty: without a restart command the creation session would record a stack already born"
  EVENTS_SEEN="$(timeout 30 lttng list -u 2>/dev/null | grep -o 'ros2:[A-Za-z_]*' | sort -u | tr '\n' ' ')"
  CREATION_SESSION_EVENTS_MISSING=""
  for ev in $PONTE_EVENTI; do
    case " $EVENTS_SEEN " in
      *" $ev "*) CREATION_SESSION_EVENTS_OK="$CREATION_SESSION_EVENTS_OK $ev" ;;
      *) CREATION_SESSION_EVENTS_MISSING="$CREATION_SESSION_EVENTS_MISSING $ev" ;;
    esac
  done
  CREATION_SESSION_EVENTS_OK="${CREATION_SESSION_EVENTS_OK# }"
  if [ -z "$CREATION_SESSION_EVENTS_OK" ]; then
    die "none of the creation session events is declared by the applications registered with lttng-ust ('lttng list -u' sees $(echo "$EVENTS_SEEN" | wc -w) ros2:* events): either the stack is not instrumented (silent libtracetools) or the sessiond does not belong to this user. A creation session without events is useless"
  fi
  ok "creation session: $(echo "$CREATION_SESSION_EVENTS_OK" | wc -w) events out of $(echo "$PONTE_EVENTI" | wc -w) declared by the live applications"
  [ -n "$CREATION_SESSION_EVENTS_MISSING" ] && warn "creation session: events not declared by any live application, they will not be enabled:$CREATION_SESSION_EVENTS_MISSING"
  if [ -n "$DELEGA_CGROUP_PATHS" ]; then
    MISSING_CGROUPS=""
    for p in $DELEGA_CGROUP_PATHS; do [ -e "$p" ] || MISSING_CGROUPS="$MISSING_CGROUPS $p"; done
    if [ -n "$MISSING_CGROUPS" ]; then
      warn "creation session: cgroup paths to delegate that do not exist today (after the restart they must exist, otherwise the block stops):$MISSING_CGROUPS"
    else
      ok "creation session: the $(echo "$DELEGA_CGROUP_PATHS" | wc -w) cgroup paths to delegate to $(id -un) exist"
    fi
  else
    ok "creation session: no cgroup delegation to redo (DELEGA_CGROUP_PATHS empty: simulation)"
  fi
  if [ "$DRY" = "1" ]; then
    echo "        with the creation session on, before the baseline I would:"
    echo "          1. lttng create auscult_ponte_blocco$BLOCK_NUMBER --output $OUT_BASE/blocco$BLOCK_NUMBER/ponte/ctf"
    echo "             channel --buffers-uid --subbuf-size $PONTE_SUBBUF_SIZE --num-subbuf $PONTE_NUM_SUBBUF ($(( PONTE_SUBBUF_SIZE * PONTE_NUM_SUBBUF * $(nproc) / 1048576 )) MiB per user on $(nproc) cpus), events: $CREATION_SESSION_EVENTS_OK"
    echo "             contexts vpid vtid procname, lttng start"
    echo "          2. $RIAVVIO_PILA_CMD"
    echo "          3. wait until 'ros2 node list' is back to ${NODI_ATTESI:-$NODE_COUNT (counted now)} nodes, stable for 30 s, ceiling ${RIAVVIO_TETTO_S}s"
    echo "          4. ${ASSESTAMENTO_MIN} min of settling, times in ponte/riavvio.json"
    [ -n "$DELEGA_CGROUP_PATHS" ] && echo "          5. sudo chown $(id -un) on the $(echo "$DELEGA_CGROUP_PATHS" | wc -w) cgroup paths, then check that they are writable"
    echo "          6. at the end of the block lttng stop/destroy of the creation session, count of the events and of the discarded events (in riavvio.json and in the INDEX)"
  fi
fi

# ── Robot, catalogue and graph must say the same thing ──
# A Pro catalogue launched on the TIAGo gives no errors by itself: /move_group
# exists on both, and the differences (single gripper with two joints, no
# hri_*, no expressive_eyes) would show only once the data are collected. The
# catalogue declares the robot (robot.nome) and the controllers it expects in
# the graph (robot.controller_attesi: every ros2_control controller is also
# the node /<controller>), and here they are compared with ROBOT and with the
# node cache. The Pro catalogue does NOT declare the key and on the Pro ROBOT
# is not declared: without ROBOT the check is skipped IN SILENCE, because the
# Pro preflight must stay identical line by line to the one of the running
# campaign (until a warning line came out here, removed the same
# day). With ROBOT declared the key is mandatory: a catalogue without
# robot.nome is compared with nothing, and nothing is recorded. The graph is
# read and not "ros2 control list_controllers" because the node cache is
# already there, and because on the TIAGo the presence of ros2controlcli in
# the campaign shell is TO BE CHECKED ON THE TIAGo; in the simulation
# container the seven active controllers are also nodes of the graph (24
# nodes counted).
read_robot() {
  python3 -c "
import sys, yaml
d = yaml.safe_load(open('$TARGETS')) or {}
r = d.get('robot') or {}
v = r.get(sys.argv[1])
if isinstance(v, list): print(' '.join(str(x) for x in v))
elif v is not None: print(v)
" "$1" 2>/dev/null
}
CATALOGUE_ROBOT="$(read_robot nome)"
if [ "$ROBOT_ORIGIN" = "predefinito" ] && [ -z "$CATALOGUE_ROBOT" ]; then
  : # the Pro with its catalogue: nothing to compare, and nothing to print
elif [ -z "$CATALOGUE_ROBOT" ]; then
  die "$(basename "$TARGETS") does not declare robot.nome (or cannot be read): with ROBOT=$ROBOT declared the consistency check between catalogue and graph cannot be made, and without it nothing is recorded (on the Pro ROBOT is not declared: the default is already tiago_pro)"
elif [ "$CATALOGUE_ROBOT" != "$ROBOT_KIND" ]; then
  die "ROBOT=$ROBOT (the ${ROBOT_KIND:-?}) but $(basename "$TARGETS") declares robot.nome=$CATALOGUE_ROBOT: catalogue and robot do not match"
else
  # Is the machine the one the catalogue describes? It is checked only on the
  # PHYSICAL robot (GEMELLE_ROBOT_FISICO in the environment, the same
  # condition under which the degrader receives --conferma-robot-fisico) and
  # only with ROBOT declared: in simulation the hostname is the server's,
  # because the container runs with net=host, and it
  # says nothing about the robot. robot.hostname_atteso starts as DA_VERIFICARE
  # in the TIAGo catalogue: until the real name is written there we only warn;
  # once written, a different name stops the block, because it is the
  # catalogue of one robot launched on the other, with the wrong targets.
  if [ "$ROBOT_ORIGIN" = "ambiente" ] && [ -n "${GEMELLE_ROBOT_FISICO:-}" ]; then
    EXPECTED_HOSTNAME="${TIAGO_HOSTNAME:-}"
    HOSTNAME_HERE="$(hostname 2>/dev/null || echo "${HOSTNAME:-}")"
    case "$EXPECTED_HOSTNAME" in
      ''|DA_VERIFICARE) warn "TIAGO_HOSTNAME is not set in the local file of the machines: write the real name after the first hostname on the robot (here it is '$HOSTNAME_HERE')" ;;
      "$HOSTNAME_HERE") ok "hostname $HOSTNAME_HERE: it is the machine $(basename "$TARGETS") describes" ;;
      *) die "this catalogue ($(basename "$TARGETS")) is for $EXPECTED_HOSTNAME, the machine is $HOSTNAME_HERE" ;;
    esac
  fi
  MISSING_CONTROLLERS=""
  for c in $(read_robot controller_attesi); do
    node_exists "/$c" || MISSING_CONTROLLERS="$MISSING_CONTROLLERS /$c"
  done
  [ -z "$MISSING_CONTROLLERS" ] || die "controllers expected by $(basename "$TARGETS") missing from the graph:$MISSING_CONTROLLERS (visible nodes: $NODE_COUNT). Wrong robot, stack not up yet, or 'ros2 daemon stop' to do"
  # The names of the other robot: if one shows up, we are not on the machine
  # the catalogue describes, whatever ROBOT says. The TIAGo catalogue calls them
  # controller_estranei; controller_assenti is the
  # name from the work plan, both are read.
  for c in $(read_robot controller_assenti) $(read_robot controller_estranei); do
    node_exists "/$c" && die "node /$c is in the graph but $(basename "$TARGETS") says it must not exist on $ROBOT: this is not the robot the catalogue describes"
  done
  # Every type of the block must have its entry in the catalogue: without it,
  # the plan cannot be read and the injector rejects the type (rc 2) with the
  # recording already started, that is a lost run. On the Pro it is not
  # checked (no robot key), and indeed the TIAGo catalogue had only
  # eight entries.
  TYPES_WITHOUT_ENTRY="$(python3 -c "
import sys, yaml
d = yaml.safe_load(open('$TARGETS')) or {}
print(' '.join(t for t in sys.argv[1:] if not isinstance(d.get(t), dict)))
" $TIPI 2>/dev/null)"
  [ -z "$TYPES_WITHOUT_ENTRY" ] || die "types without an entry in $(basename "$TARGETS"): $TYPES_WITHOUT_ENTRY. The injector would reject them (rc 2) with the recording started: add them to the catalogue or remove them from TIPI"
  ok "robot $ROBOT: $(basename "$TARGETS") and graph match ($(read_robot controller_attesi | wc -w) expected controllers, all in the graph)"
fi

# Now that the nodes are known, the space estimate can be tightened. On the
# TIAGo the line underestimates (94 against the 119-140 measured in sim,
# see the comment above MB_PER_MIN_TIAGO): the measured value is kept,
# and the line only if it gives more (the physical TIAGo, with the nodes TO BE
# CHECKED ON THE TIAGo).
MB_PER_MIN=$(( 81 + 56 * NODE_COUNT / 100 ))
ESTIMATE_NOTE=""
if [ "$ROBOT_KIND" = "tiago" ] && [ "$MB_PER_MIN" -lt "$MB_PER_MIN_TIAGO" ]; then
  ESTIMATE_NOTE=" (measured in sim on 13 September: the line at $NODE_COUNT nodes would give $MB_PER_MIN)"
  MB_PER_MIN=$MB_PER_MIN_TIAGO
fi
MB_TOT=$(( SEC_TOT / 60 * MB_PER_MIN ))
ok "estimated trace: ${MB_PER_MIN} MB/min with $NODE_COUNT nodes, about $(( MB_TOT / 1024 )) GB in all${ESTIMATE_NOTE}"

SCEN_FILE=""; SCEN_LONG_BASELINE_FILE=""
if [ "$SCENARIO" != "none" ]; then
  SCEN_FILE="$SCENARIO_DIR/$SCENARIO"
  [ -f "$SCEN_FILE" ] || die "scenario not found: $SCEN_FILE"
  [ -f "$ORCH" ] || die "orchestrator not found: $ORCH"
  # The controllers the catalogue declares forbidden (robot.controller_vietati:
  # on the TIAGo arm, torso and base, because the robot must NOT move in the
  # room, only head and gripper) must not appear in the topics of the
  # background, and neither must cmd_vel. On the Pro the key is not there and
  # the loop does not run.
  # The file is checked WITHOUT the comments: anomaly_run_constant_tiago.yaml
  # names /arm_controller/ precisely in the comment that says not to use it.
  # And no "sed | grep -q": it is the SIGPIPE trap under pipefail (see
  # node_exists), the comparison is made on the string.
  SCEN_NO_COMMENTS="$(sed 's/#.*//' "$SCEN_FILE")"
  for c in $(read_robot controller_vietati); do
    case "$SCEN_NO_COMMENTS" in
      *"/${c}/"*) die "the background $SCENARIO commands /$c/, which $(basename "$TARGETS") declares forbidden: the robot must not move" ;;
    esac
  done
  if [ -n "$CATALOGUE_ROBOT" ]; then
    case "$SCEN_NO_COMMENTS" in
      *cmd_vel*) die "the background $SCENARIO names cmd_vel outside the comments: the base is not commanded" ;;
    esac
  fi
  # The Pro background on the TIAGo gives no errors: the gripper has other
  # joints and another travel, the controller rejects the goals and the
  # recording is "head only" without knowing it. With ROBOT=$ROBOT_TIAGO a
  # background written for it is required.
  if [ "$ROBOT_KIND" = "tiago" ]; then
    case "$SCENARIO" in
      *_tiago.yaml) ;;
      *) die "with ROBOT=$ROBOT the background must be written for the TIAGo (name ending in _tiago.yaml: gripper with two joints, travel 0.045 m): $SCENARIO is not" ;;
    esac
  fi
  ok "background: $SCENARIO"
  # ── THE BACKGROUND OF THE LONG CLEAN RUN ON THE PRO ──
  # On the TIAGo Pro the 120-minute baseline with the continuous background
  # stopped the head pan twice out of two (blocks 102 and 104): at 150 s it
  # moved, at the end it did not, tilt and gripper moving, servo without
  # errors, and from PAL's interface the head answered without a restart. It
  # is not the motor: it is the continuous flow of our trajectories, which
  # after an hour and a half the controller stops executing on the pan. In the
  # run blocks, where the background restarts at every run after a minute of
  # pause and the longest continuous stretch is 45 minutes, the pan always
  # answered. So ONLY the head baseline, when it is long (BASELINE_MIN >=
  # SCENARIO_LUNGA_DA_MIN), uses the variant with the very same regime broken
  # by 90 s pauses every 30 minutes (anomaly_run_constant_long_clean.yaml: same
  # topics, amplitudes and periods, checked equal to anomaly_run_constant.yaml);
  # the pauses are "riposo_N" phases in activity.json and build_dataset removes
  # them from the reference. The fault runs and the fake one use the usual
  # background. It applies only where declared: by default on the Pro, because
  # the TIAGo (block 71) and the simulation (block 51) held the 120 continuous
  # minutes. SCENARIO_BASELINE_LUNGA=none turns the variant off on the Pro too.
  SCENARIO_LUNGA_DA_MIN="${SCENARIO_LUNGA_DA_MIN:-60}"
  if [ "$ROBOT" = "tiago_pro" ]; then
    SCENARIO_BASELINE_LUNGA="${SCENARIO_BASELINE_LUNGA:-anomaly_run_constant_long_clean.yaml}"
  else
    SCENARIO_BASELINE_LUNGA="${SCENARIO_BASELINE_LUNGA:-none}"
  fi
  SCEN_LONG_BASELINE_FILE=""
  if [ "$SCENARIO_BASELINE_LUNGA" != "none" ] && [ "${BASELINE_MIN:-15}" -ge "$SCENARIO_LUNGA_DA_MIN" ]; then
    SCEN_LONG_BASELINE_FILE="$SCENARIO_DIR/$SCENARIO_BASELINE_LUNGA"
    [ -f "$SCEN_LONG_BASELINE_FILE" ] || die "background of the long clean run not found: $SCEN_LONG_BASELINE_FILE (SCENARIO_BASELINE_LUNGA=none to record with the continuous one, and write it in NOTE.md)"
    SCEN_LONG_NO_COMMENTS="$(sed 's/#.*//' "$SCEN_LONG_BASELINE_FILE")"
    for c in $(read_robot controller_vietati); do
      case "$SCEN_LONG_NO_COMMENTS" in
        *"/${c}/"*) die "the background of the long clean run $SCENARIO_BASELINE_LUNGA commands /$c/, forbidden by the catalogue" ;;
      esac
    done
    ok "background of the long baseline (${BASELINE_MIN} min): $SCENARIO_BASELINE_LUNGA, same regime with 90 s rest pauses every 30 min (the pauses leave the reference); the fake run uses $SCENARIO"
  fi
else
  warn "no background: the robot stays still, the comparison is with baseline A"
fi

# ── The motion witness (remedy P4): it is there, and it has a background to watch ──
# Without a background the robot is still by design and the motion witness has
# nothing to say: it turns itself off and says so. Without the file, with
# TESTIMONE=1, nothing is recorded: it would be block 23 again, and the
# override is explicit.
if [ "$TESTIMONE" = "1" ] && [ -z "$SCEN_FILE" ]; then
  warn "motion witness off: without a background the robot is still by design (SCENARIO=none)"
  TESTIMONE=0
elif [ "$TESTIMONE" = "1" ]; then
  [ -f "$WITNESS_PY" ] || die "motion_witness.py not found at $WITNESS_PY: without it, a released emergency stop would go unnoticed as in block 23. Put it next to run_block.sh, or set TESTIMONE=0 and write it in NOTE.md"
  ok "motion witness: $GIUNTI_TESTIMONE, threshold ${SOGLIA_TESTIMONE_RAD} rad, ${WITNESS_DURATION_S}s at ${WITNESS_DELAY_S}s from the background start"
else
  warn "motion witness OFF (TESTIMONE=0): nobody checks that the robot really moves. Write it in NOTE.md"
fi
if [ "$GUARDIA_MEMORIA" = "1" ]; then
  ok "memory guard: every ${MEM_OGNI_S}s, contaminated below ${MEM_MIN_MB} MB available or above ${RSS_MAX_MB} MB of rss"
  if [ "$BRIGLIA_MEMORIA" = "1" ]; then ok "memory bridle: $BRIGLIA_PROCESSO with memory.max $BRIGLIA_TETTO in a sibling cgroup under system.slice, for the whole block (it dies, not the machine)"; else warn "memory bridle off (BRIGLIA_MEMORIA=$BRIGLIA_MEMORIA): on this machine statsdcc is not kept in check"; fi
  if [ "$GUARDIA_PILA" = "1" ]; then ok "stack guard: ctf flow between ${PILA_T0} and ${PILA_T1} s of every run against the block baseline, tolerance ${PILA_TOLL}; if the stack has changed the block stops"; else warn "stack guard OFF (GUARDIA_PILA=0): half a stack after a crisis would go unnoticed as in block 101"; fi
else
  warn "memory guard OFF (GUARDIA_MEMORIA=0): a growth of statsdcc as in blocks 23 and 26 would not be marked. Write it in NOTE.md"
fi

FREE_GB="$(df -BG --output=avail "$DISK_REF" 2>/dev/null | tail -1 | tr -dc '0-9')"
if [ "${FREE_GB:-0}" -lt $(( MB_TOT / 1024 + 5 )) ]; then
  die "not enough space: ${FREE_GB}GB free, about $(( MB_TOT / 1024 + 5 )) needed"
fi
ok "space: ${FREE_GB}GB free, about $(( MB_TOT / 1024 )) needed"

echo
say "per-type checks"
TYPES_OK=""; N_KO=0
for t in $TIPI; do
  if msg="$(preflight_type "$t")"; then
    ok "$t"
    TYPES_OK="$TYPES_OK $t"
  else
    bad "$t: $msg"
    N_KO=$((N_KO+1))
  fi
done
echo
if [ "$N_KO" -gt 0 ]; then
  warn "$N_KO types cannot run now: they will be skipped"
  warn "fix them first if you need them, otherwise that block stays without them"
fi
# A block with ZERO types stays legitimate (form A1: a long
# baseline that changes regime, no injection). Without this guard the loop of
# per-type checks does not run, TYPES_OK stays empty and the block dies here,
# before recording a byte. With N_TYPES greater than zero the behaviour does
# not change: if no type passes the preflight, it dies as before.
[ "$N_TYPES" -eq 0 ] || [ -n "$(echo "$TYPES_OK" | tr -d ' ')" ] || die "no type can run"

if [ "$DRY" = "1" ]; then
  echo "${GRN}DRY RUN${NC}: checks finished, nothing was recorded"
  exit $(( N_KO > 0 ? 1 : 0 ))
fi

# ── Recording ──
BLOCK_DIR="$OUT_BASE/blocco$BLOCK_NUMBER"
mkdir -p "$BLOCK_DIR" || die "cannot create $BLOCK_DIR"
INDEX_TSV="$BLOCK_DIR/INDICE.tsv"
# the INDEX has one more column at the end, 'movimento'
# (si/no/-/?, the verdict of the motion witness, remedy P4), and the first line
# declares the protocol of the block: pila_nella_traccia (remedy P2), motion witness
# and memory guard. It is in the INDEX because archive_block.sh copies it
# verbatim into NOTE.md, so whoever reads the block six months from now sees
# which protocol it was collected with without opening anything else.
# column -t shows the comment line as a single line, and no script reads the
# INDEX by column (checked: archive_block.sh copies it and prints it,
# that is all).
# An INDEX that already exists (block resumed on another power-on) with the
# old header gets the new column at the end of the header: the old rows stay
# at seven fields and are read all the same.
if [ ! -f "$INDEX_TSV" ]; then
  {
    printf '# pila_nella_traccia=%s testimone=%s guardia_memoria=%s statsdcc=%s\n' \
      "$( [ "$PILA_NELLA_TRACCIA" = "1" ] && echo si || echo no )" \
      "$( [ "$TESTIMONE" = "1" ] && echo si || echo no )" \
      "$( [ "$GUARDIA_MEMORIA" = "1" ] && echo si || echo no )" \
      "$( [ -z "${GEMELLE_ROBOT_FISICO:-}" ] && echo assente || { pgrep -x statsdcc >/dev/null && echo vivo || echo spento; } )"
    printf 'run\ttipo\tinizio\tdurata_s\tfinestre\tesito\tcartella\tmovimento\n'
  } > "$INDEX_TSV"
elif ! grep -q $'\tmovimento$' "$INDEX_TSV"; then
  sed -i '/^run\ttipo\t/s/$/\tmovimento/' "$INDEX_TSV"
  printf '# pila_nella_traccia=%s testimone=%s guardia_memoria=%s (da questa accensione in poi)\n' \
    "$( [ "$PILA_NELLA_TRACCIA" = "1" ] && echo si || echo no )" \
    "$( [ "$TESTIMONE" = "1" ] && echo si || echo no )" \
    "$( [ "$GUARDIA_MEMORIA" = "1" ] && echo si || echo no )" >> "$INDEX_TSV"
fi

# The position plan next to the trace. The source of truth stays the
# anomaly_log.json of every run, which is what ends up in the manifest: this
# file serves whoever looks at the block on the laptop before transferring it,
# and to find the master seed again without going back through the scrollback.
POSITION_PLAN_TSV="$BLOCK_DIR/piano_posizione.tsv"
{
  printf '# modo=%s seme_master_blocco=%s generato=%s%s pila_nella_traccia=%s\n' \
    "$MODO_POSIZIONE" "$SEME_POSIZIONE" "$(date -Iseconds)" \
    "$( [ "$ROBOT_ORIGIN" = "ambiente" ] && printf ' robot=%s' "$ROBOT" )" \
    "$( [ "$PILA_NELLA_TRACCIA" = "1" ] && echo si || echo no )"
  printf 'tipo\tseme_run\tattesa_s\tdurata_degrado_s\tcoda_s\tmodo\tbraccio\tcoppia\tbersaglio\n'
  for t in $TIPI; do
    target_t="-"
    # The overt faults too, drawn or not: the target of an overt fault is not
    # always the nodo key of the catalogue, and this file is the first place
    # where one looks for it. The same for the twin with bersagli_ammessi:
    # here is the drawn node, not /move_group.
    is_real_node "$t" && target_t="$(twin_target "$t")"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$t" "${PLAN_SEED[$t]}" \
      "${PLAN_WAIT[$t]}" "${PLAN_DURATION[$t]}" "${PLAN_TAIL[$t]}" \
      "${PLAN_MODE[$t]}" "${PLAN_ARM[$t]}" "${PLAN_PAIR[$t]}" \
      "$target_t"
  done
} > "$POSITION_PLAN_TSV"

# ##############################################################
# # THE SHUTDOWN (remedy 2b)              #
# ##############################################################
# Ctrl-C, kill -INT or -TERM to the run_block process, and every die after the
# start of the recording go through stop_everything, which stops, in order,
# dummy nodes and injectors, motion witness, memory guard, orchestrator, collector (INT and
# wait), creation session, leftovers of the degrader, and at the end CHECKS with pgrep
# that nothing is left. Children are killed before parents.
#
# The reason, measured on run 01 of block 90: the Ctrl-C during the
# drawn wait left the memory guard alive for three hours (1100 lines in
# memoria.tsv, from 14:22 to 17:26 UTC, across the whole of block 92) and the
# motion witness started anyway at 14:23:26, at the instant of the Ctrl-C, and wrote
# its .rc at 14:24:26. The block log (blocco90.log) lacks the line
# "interrotto: fermo collector e sfondo" that the trap should have printed
# first. The chain, reproduced on the server with a test script
# the block runs as
# 'bash run_block.sh 90 2>&1 | tee blocco90.log'; the terminal's Ctrl-C sends
# SIGINT to the WHOLE process group, so to tee too, which dies; the INT trap
# starts with 'echo' on the now broken pipe, bash receives SIGPIPE and DIES
# before reaching stop_everything. The same group SIGINT killed the 'sleep'
# children of the two background subshells (bash sets SIG_IGN on SIGINT in an
# asynchronous subshell but NOT in the external commands it launches), and the
# subshells, alive, carried on: the guard with its loop, the motion witness with
# python3 after the sleep. MEM_PID and WITNESS_PIDS were global and correct:
# nobody read them, because the trap was already dead.
# The remedies: SIGPIPE ignored inside the shutdown, the messages also on
# <block>/arresto.log (the terminal may be gone), a second Ctrl-C does not
# interrupt the shutdown, the subshells are frozen (STOP) before killing their
# children, so they cannot launch the next command in the meantime, and the
# long waits go through pause_for(), which a kill -INT to the bash process
# alone interrupts at once (bash runs the trap at the end of the foreground
# command: with 'sleep 1800' in the foreground a kill -INT from another
# terminal would wait half an hour).
COLL_PID=""; ORCH_PID=""; STOP_EVERYTHING_DONE=0; SLEEP_PID=""; GUARD_PID_LAST=""
ARRESTO_COLL_WAIT_S="${ARRESTO_COLL_WAIT_S:-180}"
# A shutdown message: on the terminal (if it is still there) and on arresto.log.
note_shutdown() {
  echo "   $*" 2>/dev/null
  # On file without the terminal colours (sed removes the ESC[...m sequences).
  [ -n "${BLOCK_DIR:-}" ] && [ -d "${BLOCK_DIR:-}" ] && \
    printf '%s %s\n' "$(date -Iseconds)" "$*" | sed 's/\x1b\[[0-9;]*m//g' >> "$BLOCK_DIR/arresto.log" 2>/dev/null
  return 0
}
# An interruptible wait: sleep in the background and wait, which a trapped
# signal interrupts at once (the trap then exits, so we never come back here).
# On the normal path it sleeps exactly like 'sleep'.
pause_for() {
  sleep "$1" & SLEEP_PID=$!
  wait "$SLEEP_PID"; local rc=$?
  SLEEP_PID=""
  return "$rc"
}
stop_everything() {
  [ "$STOP_EVERYTHING_DONE" = "1" ] && return 0
  STOP_EVERYTHING_DONE=1
  # From here on a broken pipe (tee dead with the Ctrl-C) no longer kills the
  # script, and a second Ctrl-C does not interrupt the shutdown halfway.
  trap '' PIPE INT TERM
  [ -n "$SLEEP_PID" ] && { kill "$SLEEP_PID" 2>/dev/null; SLEEP_PID=""; }
  note_shutdown "shutdown: stopping, in order, dummy nodes, motion witness, guard, background, collector, creation session"
  # 1. Dummy nodes and probers (our processes degrading_node, hri_memory_leak,
  #    ...): they are extra nodes in the graph and must not stay outside the
  #    recording. The python injectors run in the foreground and at this
  #    point have already exited (bash runs the trap at the end of the command).
  local n_dummy_nodes; n_dummy_nodes="$(count_dummy_nodes)"
  if [ "$n_dummy_nodes" != "0" ]; then stop_dummy_nodes; note_shutdown "dummy nodes: $n_dummy_nodes processes stopped"; fi
  # 2. Motion witness and 3. guard: the background subshells, children before parents.
  stop_motion_witnesses
  stop_memory_guard
  stop_stack_guard
  stop_bridle
  # 4. The background, with INT as on the normal path, then KILL.
  if [ -n "$ORCH_PID" ]; then
    kill -INT "$ORCH_PID" 2>/dev/null
    local i; for i in 1 2 3 4 5; do kill -0 "$ORCH_PID" 2>/dev/null || break; sleep 1; done
    kill -0 "$ORCH_PID" 2>/dev/null && kill -9 "$ORCH_PID" 2>/dev/null
    note_shutdown "background (orchestrator_v2 pid $ORCH_PID) stopped"
    ORCH_PID=""
  fi
  # 5. The collector: INT and wait, because on stop it closes the LTTng
  #    session of the run and writes session_info.json; if it does not exit
  #    within ARRESTO_COLL_WAIT_S it is forced, and the run stays without
  #    session_info.
  if [ -n "$COLL_PID" ]; then
    kill -INT "$COLL_PID" 2>/dev/null
    local t; for t in $(seq 1 "$ARRESTO_COLL_WAIT_S"); do kill -0 "$COLL_PID" 2>/dev/null || break; sleep 1; done
    if kill -0 "$COLL_PID" 2>/dev/null; then
      kill -9 "$COLL_PID" 2>/dev/null
      note_shutdown "collector (pid $COLL_PID) did NOT exit within ${ARRESTO_COLL_WAIT_S}s: killed with KILL, check the lttng session of the run (lttng list)"
    else
      note_shutdown "collector (pid $COLL_PID) exited"
    fi
    COLL_PID=""
  fi
  # 6. The creation session, without counting the events with babeltrace2 (whoever
  #    interrupts wants out): 'lttng list' gives the discarded ones before
  #    the stop.
  close_creation_session veloce
  # 7. Safety net for the twins. The degrader already has three of its own
  #    (signal handler, finally block, detached guardian that keeps the
  #    recipe on disk), and a Ctrl-C in this terminal reaches it too because
  #    it is a foreground child. This is the fourth and costs nothing: if
  #    something is left, a quota on a cgroup or a qdisc on the loopback would
  #    survive the block and falsify everything that comes after.
  [ -f "$DEGRADER" ] && PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}" python3 -m "$DEGRADER_MOD" --ripristina-orfani >/dev/null 2>&1
  # 8. The check: what of this block is still alive. The patterns are
  #    restricted to THIS block where possible (folder or description), so a
  #    collector of another block on the same machine does not count.
  local leftovers="" pat
  sleep 1
  for pat in "${DUMMY_NODE_PATTERNS[@]}"; do pgrep -f "$pat" >/dev/null 2>&1 && leftovers="$leftovers sonda[$pat]"; done
  pgrep -f "motion_witness.py .*${BLOCK_DIR:-/nessuna/}" >/dev/null 2>&1 && leftovers="$leftovers motion_witness"
  [ -n "$GUARD_PID_LAST" ] && kill -0 "$GUARD_PID_LAST" 2>/dev/null && leftovers="$leftovers memory_guard(pid $GUARD_PID_LAST)"
  [ -n "${STACK_PID_LAST:-}" ] && kill -0 "$STACK_PID_LAST" 2>/dev/null && leftovers="$leftovers stack_guard(pid $STACK_PID_LAST)"
  [ -n "${BRIDLE_PID_LAST:-}" ] && kill -0 "$BRIDLE_PID_LAST" 2>/dev/null && leftovers="$leftovers memory_bridle(pid $BRIDLE_PID_LAST)"
  pgrep -f "orchestrator_v2.py .*${BLOCK_DIR:-/nessuna/}" >/dev/null 2>&1 && leftovers="$leftovers orchestrator_v2"
  pgrep -f "ros2_collector .*blocco${BLOCK_NUMBER}_" >/dev/null 2>&1 && leftovers="$leftovers ros2_collector"
  # no "lttng list | grep -q": under pipefail grep -q exits at the first
  # match and the pipeline can fail with SIGPIPE (the trap described at
  # node_exists). Everything is read into a variable and searched with case.
  if [ -n "$CREATION_SESSION_NAME" ]; then
    case "$(lttng list 2>/dev/null)" in *"$CREATION_SESSION_NAME"*) leftovers="$leftovers creation_session($CREATION_SESSION_NAME)" ;; esac
  fi
  if [ -n "$leftovers" ]; then
    note_shutdown "${RED}${BLD}SOMETHING IS LEFT after the shutdown${NC}:$leftovers. Kill it by hand (pgrep -af) before the next block"
  else
    note_shutdown "shutdown: nothing left (dummy nodes, motion witness, guard, background, collector, creation session)"
  fi
  return 0
}

# ##############################################################
# # THE REMEDIES: creation session, motion witness, guard        #
# ##############################################################

# ── THE CREATION SESSION (remedy P2): one LTTng session per power-on ──
# "Double session" design. The creation session records ONLY the initialisation and
# linking events (PONTE_EVENTI), on disk, with small buffers, and stays open
# for the whole block; the stack is restarted ONCE inside the creation session, at the
# start; the collector of every run opens as usual its own 'ros2_monitoring'
# session (lttng_session.py destroys ONLY its own session by name, lines 61
# and 131: checked, the creation session survives) and the postprocess of every
# run receives --ponte <ctf dir> and consumes FIRST the events of the creation session,
# filling the maps node -> pid, subscription -> node and timer -> node, THEN
# the trace of the run. The pids stay stable within the power-on because
# there is only one restart.
#
# Costs to MEASURE in the paired test, not estimated: the transient after the
# restart (ASSESTAMENTO_MIN), the events lost by the channel (lttng stop says
# them, and they end up in ponte/lttng_stop.log), and the duplicate rows of the
# nodes that share the real-time control process (46 nodes in one
# pid): the duplicate rows are already foreseen by the collector design
# (attribution_source psutil_condiviso, cb_cpu_share).
CREATION_SESSION_NAME=""; CREATION_SESSION_DIR=""; CREATION_SESSION_ACTIVE=0; CREATION_SESSION_BUFFERS=""; CREATION_SESSION_LTTNG_SCHEMA=""

open_creation_session() {
  CREATION_SESSION_DIR="$BLOCK_DIR/ponte"
  CREATION_SESSION_NAME="auscult_ponte_blocco$BLOCK_NUMBER"
  local ev_csv ev rc
  mkdir -p "$CREATION_SESSION_DIR/ctf" || die "cannot create $CREATION_SESSION_DIR/ctf"
  # A session with the same name left over by a block that died badly must
  # be removed first: 'lttng create' with the same name would fail.
  lttng destroy "$CREATION_SESSION_NAME" >/dev/null 2>&1
  lttng create "$CREATION_SESSION_NAME" --output "$CREATION_SESSION_DIR/ctf" > "$CREATION_SESSION_DIR/lttng_create.log" 2>&1 \
    || die "lttng create $CREATION_SESSION_NAME failed: $(tail -1 "$CREATION_SESSION_DIR/lttng_create.log")"
  # From here on every exit, even a die of the following steps, destroys the
  # session: a creation session left open would have the same name at the next block
  # and would keep writing to disk.
  CREATION_SESSION_ACTIVE=1
  # The closing on every exit is done by stop_everything (EXIT trap set at the
  # start of the recording): a creation session left open would have the same name at
  # the next block and would keep writing to disk.
  #
  # Discard mode (without --overwrite): with the channel full the NEW events
  # are lost and the counter says so ('lttng list', read in close_creation_session).
  # Per-user buffers (--buffers-uid, which in lttng is the default for user
  # space but is declared here, so it is written in the log and does not
  # depend on a default) and small: PONTE_SUBBUF_SIZE x PONTE_NUM_SUBBUF per
  # cpu, the arithmetic is next to the two variables. If this lttng does not
  # know --buffers-uid (it does since 2.x, checked on the 2.13.4 of the
  # container) it falls back to per-pid with the same size and says so.
  CREATION_SESSION_BUFFERS="per-uid"
  # lttng does not repeat the options in its output ("ust channel
  # pontechannel enabled" and that is all: checked on block 65 on the evening
  #), so the command is written into the log by hand, before running
  # it: it is the only way to read back from lttng_create.log which buffers the
  # creation session was born with.
  echo "# comando: lttng enable-channel -u pontechannel -s $CREATION_SESSION_NAME --buffers-uid --subbuf-size=$PONTE_SUBBUF_SIZE --num-subbuf=$PONTE_NUM_SUBBUF" >> "$CREATION_SESSION_DIR/lttng_create.log"
  if ! lttng enable-channel -u pontechannel -s "$CREATION_SESSION_NAME" --buffers-uid \
       --subbuf-size="$PONTE_SUBBUF_SIZE" --num-subbuf="$PONTE_NUM_SUBBUF" >> "$CREATION_SESSION_DIR/lttng_create.log" 2>&1; then
    # Only the lttng output is read, not the "# comando" line written above
    # (it contains "buffers-uid" and would trigger the fallback on every
    # error). No "grep | grep -q" under pipefail (SIGPIPE): filter into a
    # variable and test with grep -qiE on the text.
    lttng_output="$(grep -v '^# comando' "$CREATION_SESSION_DIR/lttng_create.log" 2>/dev/null)"
    if printf '%s' "$lttng_output" | grep -qiE 'unknown option|unrecognized|invalid option|buffers-uid'; then
      warn "this lttng does not accept --buffers-uid: falling back to per-pid buffers ($(( PONTE_SUBBUF_SIZE * PONTE_NUM_SUBBUF * $(nproc) / 1048576 )) MiB mapped into EVERY traced process). Write it in NOTE.md"
      CREATION_SESSION_BUFFERS="per-pid (ripiego: --buffers-uid non accettato)"
      lttng enable-channel -u pontechannel -s "$CREATION_SESSION_NAME" --buffers-pid \
        --subbuf-size="$PONTE_SUBBUF_SIZE" --num-subbuf="$PONTE_NUM_SUBBUF" >> "$CREATION_SESSION_DIR/lttng_create.log" 2>&1 \
        || die "lttng enable-channel of the creation session failed per pid too: $(tail -1 "$CREATION_SESSION_DIR/lttng_create.log")"
    else
      die "lttng enable-channel of the creation session failed: $(tail -1 "$CREATION_SESSION_DIR/lttng_create.log")"
    fi
  fi
  ev_csv="$(echo "$CREATION_SESSION_EVENTS_OK" | tr ' ' ',')"
  lttng enable-event -u -c pontechannel -s "$CREATION_SESSION_NAME" "$ev_csv" >> "$CREATION_SESSION_DIR/lttng_create.log" 2>&1 \
    || die "lttng enable-event of the creation session failed: $(tail -1 "$CREATION_SESSION_DIR/lttng_create.log")"
  # vpid is the field with which rcl_node_init ties the name to the process:
  # without it, the creation session would only say that a node was born, not where
  # (same reason as the collector, lttng_session.py "CRITICAL for PID
  # extraction").
  for ev in vpid vtid procname; do
    lttng add-context -u -c pontechannel -s "$CREATION_SESSION_NAME" -t "$ev" >> "$CREATION_SESSION_DIR/lttng_create.log" 2>&1 \
      || die "lttng add-context $ev of the creation session failed"
  done
  lttng start "$CREATION_SESSION_NAME" >> "$CREATION_SESSION_DIR/lttng_create.log" 2>&1 \
    || die "lttng start of the creation session failed: $(tail -1 "$CREATION_SESSION_DIR/lttng_create.log")"
  lttng list "$CREATION_SESSION_NAME" > "$CREATION_SESSION_DIR/lttng_list.txt" 2>&1
  # What lttng really applied, from its listing: it is the line that in 92
  # said "per-user" with 1048576 x 8.
  CREATION_SESSION_LTTNG_SCHEMA="$(grep -m1 'Buffering scheme' "$CREATION_SESSION_DIR/lttng_list.txt" | sed 's/.*: *//')"
  ok "creation session open: session $CREATION_SESSION_NAME, $(echo "$CREATION_SESSION_EVENTS_OK" | wc -w) events, channel ${CREATION_SESSION_LTTNG_SCHEMA:-?} $PONTE_SUBBUF_SIZE x $PONTE_NUM_SUBBUF per cpu ($(( PONTE_SUBBUF_SIZE * PONTE_NUM_SUBBUF * $(nproc) / 1048576 )) MiB on $(nproc) cpus), ctf in $CREATION_SESSION_DIR/ctf"
}

# The minimum of /eulero_db_client_impl after the stack restart (see
# EULERO_MINIMI). Below the minimum the block stops here, before the baseline:
# stop_everything closes the creation session, and the robot must be restarted
# completely.
check_euler_after_restart() {
  local n_euler_before n_euler_after
  [ "${EULERO_MINIMI}" = "0" ] && return 0
  case "$EULERO_MINIMI" in ''|*[!0-9]*) die "EULERO_MINIMI must be a number, not '$EULERO_MINIMI'" ;; esac
  n_euler_before="$(grep -c '^/eulero_db_client_impl' "$CREATION_SESSION_DIR/nodi_prima.txt" 2>/dev/null || true)"
  n_euler_after="$(grep -c '^/eulero_db_client_impl' "$CREATION_SESSION_DIR/nodi_dopo.txt" 2>/dev/null || true)"
  n_euler_before="${n_euler_before:-0}"; n_euler_after="${n_euler_after:-0}"
  # no eulero before nor after: a stack without eulero (the simulation)
  [ "$n_euler_before" -eq 0 ] && [ "$n_euler_after" -eq 0 ] && return 0
  if [ "$n_euler_after" -lt "$EULERO_MINIMI" ]; then
    die "partial stack: $n_euler_after /eulero_db_client_impl after the restart (before $n_euler_before, minimum $EULERO_MINIMI), as in 176, 185 and 191. Restart the robot completely and relaunch the same block"
  fi
  ok "eulero complete after the restart: $n_euler_after /eulero_db_client_impl (minimum $EULERO_MINIMI)"
}

# The stack restart inside the creation session, the wait for the nodes to come back,
# the settling minutes, the cgroup delegation. Writes ponte/riavvio.json.
restart_stack_in_creation_session() {
  local n_before n_expected t0 t_restart t_back t_end n_now n_stable stable_since \
        elapsed all_back="false" delegated="" p rc
  # The ros2cli daemon (/_ros2cli_daemon_*) shows up in 'ros2 node list'
  # and was counted on its own here, while a little further down the script
  # stops it: the "before" count was 31 and all the "after" ones 30, and
  # criterion 4a of the gate rejected healthy blocks (126 and 127 of the
  # simulation). It is always excluded, before and after, and the names are
  # kept so that we can say WHO is missing.
  timeout 30 ros2 node list 2>/dev/null | grep -v '^/_ros2cli_daemon' | sort > "$CREATION_SESSION_DIR/nodi_prima.txt" || true
  n_before="$(grep -c . "$CREATION_SESSION_DIR/nodi_prima.txt" || echo 0)"
  n_expected="${NODI_ATTESI:-$n_before}"
  case "$n_expected" in ''|*[!0-9]*) die "NODI_ATTESI must be a number, not '$n_expected'" ;; esac
  say "stack restart inside the creation session: '$RIAVVIO_PILA_CMD'"
  echo "        nodes before the restart: $n_before, expected after: $n_expected (ceiling ${RIAVVIO_TETTO_S}s, then ${ASSESTAMENTO_MIN} min of settling)"
  t_restart="$(date -Iseconds)"; t0="$(date +%s)"
  bash -c "$RIAVVIO_PILA_CMD" > "$CREATION_SESSION_DIR/riavvio.log" 2>&1
  rc=$?
  [ "$rc" = "0" ] || die "the restart command exited $rc: $(tail -3 "$CREATION_SESSION_DIR/riavvio.log" | tr '\n' ' '). The creation session has been closed, the stack is in a state to check BY HAND before relaunching"
  # The ros2cli daemon keeps a list of nodes that is stale after a restart:
  # it is stopped, and the first 'ros2 node list' rebuilds it.
  ros2 daemon stop >/dev/null 2>&1 || true
  # Loop with a ceiling and a check, never a bare sleep: every 10 s we count,
  # and we leave when the count is at least n_attesi and has not changed for
  # 30 s.
  n_stable=-1; stable_since=0; t_back=""
  while :; do
    sleep 10
    timeout 30 ros2 node list 2>/dev/null | grep -v '^/_ros2cli_daemon' | sort > "$CREATION_SESSION_DIR/nodi_dopo.txt" || true
    n_now="$(grep -c . "$CREATION_SESSION_DIR/nodi_dopo.txt" || echo 0)"
    elapsed=$(( $(date +%s) - t0 ))
    if [ "$n_now" = "$n_stable" ]; then
      stable_since=$(( stable_since + 10 ))
    else
      n_stable="$n_now"; stable_since=0
    fi
    printf '        %4ds: %s nodes\n' "$elapsed" "$n_now"
    if [ "$n_now" -ge "$n_expected" ] && [ "$stable_since" -ge 30 ]; then
      all_back="true"; break
    fi
    if [ "$elapsed" -ge "$RIAVVIO_TETTO_S" ]; then
      [ "$n_now" -gt 3 ] || die "${RIAVVIO_TETTO_S}s after the restart there are $n_now nodes: the stack did not come back. Look at $CREATION_SESSION_DIR/riavvio.log and at the state of pal_startup before relaunching"
      warn "after ${RIAVVIO_TETTO_S}s $n_now nodes came back out of $n_expected expected (stable for ${stable_since}s): carrying on, but it must be written in NOTE.md and riavvio.json has tornati_tutti=false"
      break
    fi
  done
  t_back="$(date -Iseconds)"
  # Second fix: half of the names of this stack end with a memory
  # address or a pid (/transform_listener_impl_7f03f4012940, /launch_ros_2318,
  # /move_group_private_94638387952480), which change at every start by
  # construction. Comparing the bare names gave 44 "missing" ones, all back
  # under another name: the NORMALISED names are compared, that is without the
  # variable suffix, and the occurrences per family are counted.
  if [ -s "$CREATION_SESSION_DIR/nodi_prima.txt" ] && [ -s "$CREATION_SESSION_DIR/nodi_dopo.txt" ]; then
    sed -E 's/_[0-9a-f]{6,}$//; s/_[0-9]+$//' "$CREATION_SESSION_DIR/nodi_prima.txt" | sort | uniq -c | awk '{print $2" "$1}' | sort > "$CREATION_SESSION_DIR/.fam_prima"
    sed -E 's/_[0-9a-f]{6,}$//; s/_[0-9]+$//' "$CREATION_SESSION_DIR/nodi_dopo.txt"  | sort | uniq -c | awk '{print $2" "$1}' | sort > "$CREATION_SESSION_DIR/.fam_dopo"
    join -a1 -e 0 -o 0,1.2,2.2 "$CREATION_SESSION_DIR/.fam_prima" "$CREATION_SESSION_DIR/.fam_dopo" \
      | awk '$3 < $2 {print $1" (prima "$2", dopo "$3")"}' > "$CREATION_SESSION_DIR/nodi_mancanti.txt" || true
    rm -f "$CREATION_SESSION_DIR/.fam_prima" "$CREATION_SESSION_DIR/.fam_dopo"
    if [ -s "$CREATION_SESSION_DIR/nodi_mancanti.txt" ]; then
      warn "node families with fewer members after the restart: $(tr '\n' ' ' < "$CREATION_SESSION_DIR/nodi_mancanti.txt")"
    fi
  fi
  check_euler_after_restart
  ok "nodes back: $n_now after $(( $(date +%s) - t0 ))s"
  # A non-persistent switch-off would bring it back right here, with the
  # stack restart: better to stop now than to find out at the gate.
  check_statsdcc_off "after the stack restart"
  # The nodes come back before they are at steady state (controllers being
  # activated, DDS discovery converging): ASSESTAMENTO_MIN minutes before the
  # baseline, in 30 s slices with a check that the stack does not fall again.
  echo "        settling for ${ASSESTAMENTO_MIN} min..."
  local settle_end=$(( $(date +%s) + ASSESTAMENTO_MIN * 60 ))
  while [ "$(date +%s)" -lt "$settle_end" ]; do
    sleep 30
    # With a long settling (ASSESTAMENTO_MIN=22) the sudo permission (15
    # minutes on the robot) expired before the chowns below and the block
    # stopped: it is renewed at every turn, while it is still valid.
    sudo -n -v 2>/dev/null || true
    n_now="$(timeout 30 ros2 node list 2>/dev/null | grep -c . || echo 0)"
    [ "$n_now" -gt 3 ] || die "during the settling the nodes dropped to $n_now: the stack fell again"
  done
  t_end="$(date -Iseconds)"
  # The cgroup delegation, AFTER the restart: pal_startup.service is recreated
  # and the chowns made by hand before the block no longer hold. Then we check
  # that they are really writable, because a successful chown on a file that
  # systemd remounts is not enough (fifth trap, cgroup.subtree_control).
  if [ -n "$DELEGA_CGROUP_PATHS" ]; then
    local not_writable=""
    # The sudo permission expires a quarter of an hour after the last use and
    # up to 15 minutes may have passed here since the restart (ceiling 600 s
    # plus the settling): it is renewed before the chowns, and if it cannot be,
    # this is said now, not with a failed chown in the middle of the list.
    sudo -n -v 2>/dev/null || die "sudo no longer valid after the restart and the settling: the cgroup chowns cannot be done. Relaunch with 'sudo -v' right before, or raise the sudo timeout"
    for p in $DELEGA_CGROUP_PATHS; do
      sudo -n chown "$(id -un)" "$p" >> "$CREATION_SESSION_DIR/riavvio.log" 2>&1 || not_writable="$not_writable $p(chown)"
      [ -w "$p" ] || not_writable="$not_writable $p"
      delegated="$delegated $p"
    done
    [ -z "$not_writable" ] || die "after the restart the cgroups are not writable by $(id -un):$not_writable. Without delegation the CPU starvation of the degrader fails in silence (cgroups not writable, 18 August)"
    ok "cgroups delegated to $(id -un) after the restart: $(echo "$delegated" | wc -w) writable paths"
  fi
  # The minutes of the creation session add to those already spent: the ceiling applies
  # to the power-on and these are power-on. The count was made with the
  # estimate; if reality exceeds it, we say by how much.
  local sec_creation_session=$(( $(date +%s) - t0 ))
  MINUTI_GIA_SPESI=$(( MINUTI_GIA_SPESI + (sec_creation_session + 59) / 60 ))
  if [ "$sec_creation_session" -gt "$SEC_CREATION_SESSION_ESTIMATE" ] && [ "$TETTO_MIN" != "0" ]; then
    local overrun=$(( (SEC_TOT + SEC_COSTS + MINUTI_GIA_SPESI * 60) / 60 - TETTO_MIN ))
    if [ "$overrun" -gt 0 ]; then
      warn "the creation session took ${sec_creation_session}s against the ${SEC_CREATION_SESSION_ESTIMATE}s estimated: the sitting now exceeds the ceiling by ${overrun} minutes. Carrying on because the power-on is already in use: WRITE IT IN NOTE.md"
    else
      warn "the creation session took ${sec_creation_session}s against the ${SEC_CREATION_SESSION_ESTIMATE}s estimated (the sitting still stays under the ceiling)"
    fi
  fi
  python3 - "$CREATION_SESSION_DIR/riavvio.json" "$t_restart" "$t_back" "$t_end" "$n_before" "$n_now" \
             "$n_expected" "$all_back" "$sec_creation_session" "$RIAVVIO_PILA_CMD" "$CREATION_SESSION_NAME" \
             "$CREATION_SESSION_DIR/ctf" "$CREATION_SESSION_EVENTS_OK" "$delegated" "$ASSESTAMENTO_MIN" \
             "$CREATION_SESSION_BUFFERS" "${CREATION_SESSION_LTTNG_SCHEMA:-?}" "$PONTE_SUBBUF_SIZE" "$PONTE_NUM_SUBBUF" "$(nproc)" <<'PYEOF' 2>/dev/null \
    || warn "riavvio.json not written"
import json, sys
a = sys.argv
json.dump({
    "pila_nella_traccia": True,
    "t_riavvio": a[2], "t_nodi_tornati": a[3], "t_fine_assestamento": a[4],
    "n_nodi_prima": int(a[5]), "n_nodi_dopo": int(a[6]), "n_nodi_attesi": int(a[7]),
    "tornati_tutti": a[8] == "true",
    "secondi_ponte_prima_della_baseline": int(a[9]),
    "assestamento_min": int(a[15]),
    "comando_riavvio": a[10], "sessione_lttng": a[11], "ctf": a[12],
    "eventi_abilitati": a[13].split(),
    "cgroup_delegati": a[14].split(),
    # The creation session channel (remedy 2a): as requested and as lttng declares it,
    # with the memory mapped per cpu; close_creation_session adds eventi_scartati.
    "canale": {"buffers": a[16], "buffering_scheme_lttng": a[17],
               "subbuf_size_bytes": int(a[18]), "num_subbuf": int(a[19]), "cpu": int(a[20]),
               "mib_per_utente": round(int(a[18]) * int(a[19]) * int(a[20]) / 1048576, 1)},
    "eventi_scartati": None,
}, open(a[1], "w"), indent=2, sort_keys=True)
PYEOF
  ok "creation session: stack restarted, ${sec_creation_session}s of power-on spent before the baseline (riavvio.json written)"
}

# Closes the creation session (idempotent) and summarises its content: lttng stop says
# the lost events, babeltrace2 counts them if it is there, otherwise the size
# on disk remains. CREATION_SESSION_SUMMARY is the line for the final summary.
# With "veloce" (Ctrl-C, die) nothing is counted: reading a 168-minute creation session
# can take tens of seconds and whoever interrupts wants out.
CREATION_SESSION_SUMMARY=""; CREATION_SESSION_DISCARDED=""
close_creation_session() {
  [ "$CREATION_SESSION_ACTIVE" = "1" ] || return 0
  CREATION_SESSION_ACTIVE=0
  local lost_line n dim closing="normale" discarded_list discarded_stop
  [ "${1:-}" = "veloce" ] && closing="interruzione"
  # The discarded events (remedy 2a): the counter lives in the session and
  # disappears with the destroy, so it is read BEFORE the stop, from 'lttng
  # list' (line "Discarded events: N" of the channel, sum over the streams);
  # the stop of lttng 2.13 repeats them as a warning if they are more than
  # zero, and if the two numbers disagree the larger is kept.
  lttng list "$CREATION_SESSION_NAME" > "$CREATION_SESSION_DIR/lttng_list_fine.txt" 2>&1
  discarded_list="$(grep -i 'Discarded events' "$CREATION_SESSION_DIR/lttng_list_fine.txt" 2>/dev/null | tr -dc '0-9\n' | awk '{s += $1} END {print s + 0}')"
  lttng stop "$CREATION_SESSION_NAME" > "$CREATION_SESSION_DIR/lttng_stop.log" 2>&1
  lttng destroy "$CREATION_SESSION_NAME" >> "$CREATION_SESSION_DIR/lttng_stop.log" 2>&1
  lost_line="$(grep -iE 'discard|lost' "$CREATION_SESSION_DIR/lttng_stop.log" 2>/dev/null | head -1)"
  discarded_stop="$(printf '%s' "$lost_line" | grep -oE '[0-9]+ events? (were )?discarded' | tr -dc '0-9')"
  CREATION_SESSION_DISCARDED="${discarded_list:-0}"
  [ -n "$discarded_stop" ] && [ "$discarded_stop" -gt "$CREATION_SESSION_DISCARDED" ] && CREATION_SESSION_DISCARDED="$discarded_stop"
  dim="$(du -sh "$CREATION_SESSION_DIR/ctf" 2>/dev/null | cut -f1)"
  if [ "$closing" = "interruzione" ]; then
    CREATION_SESSION_SUMMARY="creation session: $CREATION_SESSION_DIR/ctf, ${dim:-?} on disk (closed on interruption, events not counted), discarded events $CREATION_SESSION_DISCARDED"
  elif command -v babeltrace2 >/dev/null; then
    # The third source, from the .idx indexes of the trace: babeltrace2 warns
    # on stderr "discarded N events" when a packet declares some.
    n="$(timeout 600 babeltrace2 "$CREATION_SESSION_DIR/ctf" 2> "$CREATION_SESSION_DIR/babeltrace2_stderr.log" | wc -l)"
    local discarded_bt2
    discarded_bt2="$(grep -oiE 'discarded [0-9]+ event' "$CREATION_SESSION_DIR/babeltrace2_stderr.log" 2>/dev/null | tr -dc '0-9\n' | awk '{s += $1} END {print s + 0}')"
    [ -n "$discarded_bt2" ] && [ "$discarded_bt2" -gt "$CREATION_SESSION_DISCARDED" ] && CREATION_SESSION_DISCARDED="$discarded_bt2"
    CREATION_SESSION_SUMMARY="creation session: $CREATION_SESSION_DIR/ctf, ${n:-?} events (${dim:-?} on disk), discarded events $CREATION_SESSION_DISCARDED"
  else
    CREATION_SESSION_SUMMARY="creation session: $CREATION_SESSION_DIR/ctf, ${dim:-?} on disk (babeltrace2 missing, events not counted), discarded events $CREATION_SESSION_DISCARDED"
  fi
  [ -n "$lost_line" ] && CREATION_SESSION_SUMMARY="$CREATION_SESSION_SUMMARY; lttng stop: $lost_line"
  echo "   $CREATION_SESSION_SUMMARY"
  # In riavvio.json (if the restart wrote it) and in the INDEX, as a comment
  # line: nobody reads the INDEX by column (checked) and
  # archive_block.sh copies it into NOTE.md, so the number travels with the
  # block. Above zero it is red: it means the creation session channel is too small for
  # this machine and the nodes born at that moment may be missing from the
  # name -> pid map.
  [ -f "$CREATION_SESSION_DIR/riavvio.json" ] && python3 - "$CREATION_SESSION_DIR/riavvio.json" "$CREATION_SESSION_DISCARDED" "$closing" "$(date -Iseconds)" "${n:-}" "${dim:-}" <<'PYEOF' 2>/dev/null
import json, sys
a = sys.argv
d = json.load(open(a[1]))
d["eventi_scartati"] = int(a[2])
d["chiusura"] = a[3]
d["t_chiusura"] = a[4]
d["eventi_contati_babeltrace2"] = int(a[5]) if a[5].isdigit() else None
d["dimensione_ctf"] = a[6] or None
json.dump(d, open(a[1], "w"), indent=2, sort_keys=True)
PYEOF
  [ -f "${INDEX_TSV:-}" ] && printf '# ponte: eventi_scartati=%s canale=%s %sx%s chiusura=%s\n' \
    "$CREATION_SESSION_DISCARDED" "${CREATION_SESSION_BUFFERS:-?}" "$PONTE_SUBBUF_SIZE" "$PONTE_NUM_SUBBUF" "$closing" >> "$INDEX_TSV"
  # The line of the per-cpu ctf streams (evening): one entry per run,
  # read from flussi_ctf.json; 'fermi:<names>' is a run to quarantine.
  if [ -f "${INDEX_TSV:-}" ]; then
    local flows_row="" fd fv fname
    for fd in "$BLOCK_DIR"/[0-9][0-9]_*/; do
      [ -f "$fd/flussi_ctf.json" ] || continue
      fname="${fd%/}"; fname="${fname##*/}"
      fv="$(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(('fermi:'+'+'.join(d['fermi'])) if d['fermi'] else 'ok:'+str(d['flussi']))" "$fd/flussi_ctf.json" 2>/dev/null || echo '?')"
      flows_row="$flows_row $fname=$fv"
    done
    [ -n "$flows_row" ] && printf '# flussi: soglia=0.5 della mediana%s\n' "$flows_row" >> "$INDEX_TSV"
    case "$flows_row" in *fermi:*) echo "   ${RED}${BLD}CTF STREAMS STOPPED${NC} in at least one run (line # flussi of the INDEX): those runs go into quarantine for the counts" ;; esac
  fi
  # The stack-guard line: one entry per run,
  # <folder>=<verdict>:<MB/min>:<ratio>, read from flusso_ctf.json.
  if [ "$GUARDIA_PILA" = "1" ] && [ -f "${INDEX_TSV:-}" ]; then
    local stack_row="" d v changed=0
    local name
    for d in "$BLOCK_DIR"/[0-9][0-9]_*/; do
      [ -f "$d/flusso_ctf.json" ] || continue
      name="${d%/}"; name="${name##*/}"
      v="$(run_stack_verdict "${d%/}")"
      stack_row="$stack_row $name=$(echo $v | tr ' ' ':')"
      [ "${v%% *}" = "pila_cambiata" ] && changed=$(( changed + 1 ))
    done
    printf '# pila: tolleranza=%s finestra_s=%s-%s%s\n' "$PILA_TOLL" "$PILA_T0" "$PILA_T1" "$stack_row" >> "$INDEX_TSV"
    echo "   stack: ctf flow per run (verdict:MB/min:ratio to the baseline):$stack_row"
    bridle_summary
    if [ "$changed" != "0" ]; then
      echo "   ${RED}${BLD}STACK CHANGED in $changed runs${NC}: the runs from that one on are on another stack and do not count as positives (note of 18/9). Write it in NOTE.md and in the REGISTER"
    fi
  fi
  if [ "$CREATION_SESSION_DISCARDED" != "0" ]; then
    echo "   ${RED}${BLD}CREATION SESSION: $CREATION_SESSION_DISCARDED EVENTS DISCARDED${NC} (channel ${CREATION_SESSION_BUFFERS:-?} $PONTE_SUBBUF_SIZE x $PONTE_NUM_SUBBUF per cpu): the name -> pid map may have holes. Raise PONTE_NUM_SUBBUF at the next block and write it in NOTE.md"
  fi
  return 0
}

# ── THE MOTION WITNESS (remedy P4) ──
# Every measurement is a background process that sleeps its delay and then
# launches the node for WITNESS_DURATION_S: the main path never waits, except
# in the head baseline where we want to stop the block early.
# Outcome in files: <out>.rc with the code (0 moving, 3 still, 2 error),
# <out>.log with the node's output, <out> with the motion witness JSON.
WITNESS_PIDS=""
motion_witness_in_background() {
  local out="$1" delay="$2"
  [ "$TESTIMONE" = "1" ] || return 0
  rm -f "$out" "${out%.json}.rc"
  ( sleep "$delay"
    python3 "$WITNESS_PY" --durata-s "$WITNESS_DURATION_S" \
      --giunti "$GIUNTI_TESTIMONE" --soglia-rad "$SOGLIA_TESTIMONE_RAD" \
      --out "$out" > "${out%.json}.log" 2>&1
    echo $? > "${out%.json}.rc" ) &
  WITNESS_PIDS="$WITNESS_PIDS $!"
}
# Waits for the background motion witnesses, at most $1 seconds, then stops them.
wait_motion_witnesses() {
  local ceiling="$1" i p alive
  for i in $(seq 1 "$ceiling"); do
    alive=0
    for p in $WITNESS_PIDS; do kill -0 "$p" 2>/dev/null && alive=1; done
    [ "$alive" = "1" ] || break
    sleep 1
  done
  stop_motion_witnesses
}
# Freezes a background subshell, kills its children, then it. The order
# matters twice: kill the parent first and python3 is reparented to init and
# pkill -P no longer finds it (tested); kill the child first with the
# parent still alive and the parent launches the next command AT ONCE (in 90
# the motion witness started at the instant its sleep died), and the kill to the
# parent orphans that new child. With STOP the parent cannot launch anything,
# TERM stays queued and CONT delivers it.
stop_subshell() {
  local p="$1"
  kill -0 "$p" 2>/dev/null || return 0
  kill -STOP "$p" 2>/dev/null
  pkill -P "$p" 2>/dev/null
  kill -TERM "$p" 2>/dev/null
  kill -CONT "$p" 2>/dev/null
  return 0
}
stop_motion_witnesses() {
  local p
  for p in $WITNESS_PIDS; do stop_subshell "$p"; done
  WITNESS_PIDS=""
  return 0
}
# The verdict of ONE measurement: si (moving), no (still), ? (the motion witness
# failed: its own error, not the robot's), - (not measured).
motion_witness_verdict() {
  local rcf="${1%.json}.rc"
  [ -f "$rcf" ] || { echo "-"; return 0; }
  case "$(tr -dc '0-9' < "$rcf")" in
    0) echo "si" ;;
    3) echo "no" ;;
    *) echo "?" ;;
  esac
}
# The verdict of a run from its measurements: one "no" is enough to say no
# (the robot stopped at some point of the run), otherwise a "si" counts as si.
run_motion_verdict() {
  local v1 v2
  v1="$(motion_witness_verdict "$1")"; v2="$(motion_witness_verdict "$2")"
  case "$v1$v2" in
    *no*) echo "no" ;;
    *si*) echo "si" ;;
    *\?*) echo "?" ;;
    *)    echo "-" ;;
  esac
}

# ── THE MEMORY GUARD (remedy P5) ──
# One background sampler per run: every MEM_OGNI_S seconds a line with the
# timestamp in ns (it aligns with the collector windows with the label
# formula, like memory_monitor.sh), MemAvailable, used swap and the process
# with the highest rss. At the end of the run judge_memory() says whether the
# thresholds were exceeded.
MEM_PID=""
start_memory_guard() {
  local out="$1"
  [ "$GUARDIA_MEMORIA" = "1" ] || return 0
  printf 't_ns\tavailable_mb\tswap_used_mb\ttop_rss_mb\ttop_nome\ttop_pid\n' > "$out"
  (
    while :; do
      read -r avail swap_used <<EOF
$(awk '/^MemAvailable:/ {a=$2} /^SwapTotal:/ {st=$2} /^SwapFree:/ {sf=$2} END {printf "%d %d", a/1024, (st-sf)/1024}' /proc/meminfo)
EOF
      read -r rss pid name <<EOF
$(ps -eo rss=,pid=,comm= --sort=-rss 2>/dev/null | head -1)
EOF
      printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$(date +%s%N)" "${avail:-0}" "${swap_used:-0}" \
        "$(( ${rss:-0} / 1024 ))" "${name:-?}" "${pid:-?}" >> "$out"
      sleep "$MEM_OGNI_S"
    done
  ) &
  MEM_PID=$!
}
stop_memory_guard() {
  [ -n "$MEM_PID" ] && { GUARD_PID_LAST="$MEM_PID"; stop_subshell "$MEM_PID"; }
  MEM_PID=""
  stop_guardian
  return 0
}

# ── THE SATURATION GUARDIAN ──
# Second safety level, independent of the dummy node's regulator: every
# GUARDIAN_EVERY_S seconds it reads the machine and, if a HARD ceiling is
# exceeded, kills with SIGKILL the process that carries the load (by PID, read
# from the command line of the binary) and writes ARRESTO DI SICUREZZA. It runs
# only in the runs of the four satura_* types. The soft ceilings of the
# regulator sit below these: if the guardian fires, the regulator got it wrong
# and the run must be looked at.
# On the TIAGo (15 GB of RAM, floor of the dummy node at 2048 in its catalogue) the
# hard ceiling scales with the same ratio as on the TIAGo Pro, 2560/4096: 1280
# MB. With 2560 the guardian would kill every satura_mem before near death.
case "$ROBOT_KIND" in
  tiago)     GUARDIANO_DISP_MIN_MB="${GUARDIANO_DISP_MIN_MB:-1280}" ;;
  *)         GUARDIANO_DISP_MIN_MB="${GUARDIANO_DISP_MIN_MB:-2560}" ;;
esac
GUARDIANO_SWAP_MAX_MB="${GUARDIANO_SWAP_MAX_MB:-512}"
GUARDIANO_CPU_MAX="${GUARDIANO_CPU_MAX:-95}"
GUARDIANO_CPU_S="${GUARDIANO_CPU_S:-15}"
# On the TIAGo the maximum is 98 on the mean of one minute: while recording
# the TIAGo already sits at 87-93 degrees and with 96 no margin was left
# (critical 100), with the dummy node at 95 in its catalogue; on the TIAGo Pro it
# stays 92. In simulation 98 is exported.
case "$ROBOT_KIND" in
  tiago)     GUARDIANO_TEMP_MAX_C="${GUARDIANO_TEMP_MAX_C:-98}" ;;
  *)         GUARDIANO_TEMP_MAX_C="${GUARDIANO_TEMP_MAX_C:-92}" ;;
esac
GUARDIAN_EVERY_S=2
GUARDIAN_PID=""
is_saturation() {
  case "$1" in satura_cpu|satura_mem|satura_cpu_ombra|satura_mem_ombra) return 0 ;; esac
  return 1
}
# By exact PROCESS NAME (pgrep -x), never by command line: with -f the
# pattern also finds every shell that carries it among its arguments, and a
# SIGKILL there kills whoever launched it (it happened in a check
# on the server). satura_ombra is called that; the dummy node renames
# itself with the node name (creep_probe), and is kept only if its command line
# has a satura_ mode.
saturation_pid() {
  local p c
  for p in $(pgrep -x satura_ombra 2>/dev/null); do echo "$p"; done
  for p in $(pgrep -x creep_probe 2>/dev/null); do
    c="$(tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null)"
    case "$c" in *"--mode satura_"*) echo "$p" ;; esac
  done
  return 0
}
start_guardian() {
  local out="$1"
  (
    swap0="$(awk '/^SwapTotal:/ {st=$2} /^SwapFree:/ {sf=$2} END {printf "%d", (st-sf)/1024}' /proc/meminfo)"
    read -r o0 t0 <<EOF
$(awk '/^cpu / {o=$2+$3+$4+$7+$8+$9; print o, o+$5+$6}' /proc/stat)
EOF
    above=0; last_t=""
    printf 't_ns\tdisp_mb\tswap_cresciuto_mb\tcpu_pct\ttemp_c\n' > "$out"
    while :; do
      sleep "$GUARDIAN_EVERY_S"
      read -r o1 t1 <<EOF
$(awk '/^cpu / {o=$2+$3+$4+$7+$8+$9; print o, o+$5+$6}' /proc/stat)
EOF
      cpu=$(( t1 > t0 ? 100 * (o1 - o0) / (t1 - t0) : 0 )); o0=$o1; t0=$t1
      read -r avail_mb swap <<EOF
$(awk '/^MemAvailable:/ {a=$2} /^SwapTotal:/ {st=$2} /^SwapFree:/ {sf=$2} END {printf "%d %d", a/1024, (st-sf)/1024}' /proc/meminfo)
EOF
      # The CPU, like the regulator: the x86_pkg/cpu/coretemp/k10temp zones if
      # they exist, otherwise the highest one. A disk zone must not kill the run.
      temp=0; temp_all=0
      for z in /sys/class/thermal/thermal_zone*; do
        v="$(cat "$z/temp" 2>/dev/null)"; v=$(( ${v:-0} / 1000 ))
        [ "$v" -gt "$temp_all" ] && temp_all=$v
        case "$(cat "$z/type" 2>/dev/null)" in
          *x86_pkg*|*cpu*|*coretemp*|*k10temp*) [ "$v" -gt "$temp" ] && temp=$v ;;
        esac
      done
      [ "$temp" -gt 0 ] || temp=$temp_all
      # The mean of the last 30 readings is judged (one minute), like the
      # regulator: on the laptop of the simulation x86_pkg_temp jumps by 15
      # degrees in a few seconds and a single reading would kill the run on a
      # peak.
      last_t="$(echo $last_t $temp | awk '{for (i = (NF > 30 ? NF - 29 : 1); i <= NF; i++) printf "%s ", $i}')"
      temp_mean="$(echo $last_t | awk '{s = 0; for (i = 1; i <= NF; i++) s += $i; printf "%d", s / NF}')"
      printf '%s\t%s\t%s\t%s\t%s\n' "$(date +%s%N)" "$avail_mb" "$(( swap - swap0 ))" "$cpu" "$temp" >> "$out"
      if [ "$cpu" -gt "$GUARDIANO_CPU_MAX" ]; then above=$(( above + GUARDIAN_EVERY_S )); else above=0; fi
      # The reason is written as is into the .arresto file next to the run.
      reason=""
      [ "$avail_mb" -lt "$GUARDIANO_DISP_MIN_MB" ] && reason="MemAvailable ${avail_mb} MB < ${GUARDIANO_DISP_MIN_MB}"
      [ $(( swap - swap0 )) -gt "$GUARDIANO_SWAP_MAX_MB" ] && reason="swap cresciuto di $(( swap - swap0 )) MB > ${GUARDIANO_SWAP_MAX_MB}"
      [ "$above" -ge "$GUARDIANO_CPU_S" ] && reason="CPU ${cpu}% per ${above} s > ${GUARDIANO_CPU_MAX}%"
      [ "$temp_mean" -gt "$GUARDIANO_TEMP_MAX_C" ] && reason="temperatura ${temp_mean} C (media di un minuto) > ${GUARDIANO_TEMP_MAX_C}"
      if [ -n "$reason" ]; then
        pids="$(saturation_pid | tr '\n' ' ')"
        [ -n "$pids" ] && kill -9 $pids 2>/dev/null
        echo "   ${RED}${BLD}SAFETY STOP${NC} $(date +%H:%M:%S): $reason, SIGKILL to: ${pids:-none}"
        echo "ARRESTO DI SICUREZZA $(date -Iseconds) $reason pid ${pids:-nessuno}" >> "${out%.tsv}.arresto"
        sleep 10
      fi
    done
  ) &
  GUARDIAN_PID=$!
}
stop_guardian() {
  [ -n "$GUARDIAN_PID" ] && stop_subshell "$GUARDIAN_PID"
  GUARDIAN_PID=""
  return 0
}
# Stack guard: measures the flow of the run's ctf between PILA_T0 and PILA_T1
# s from the start of the collector and compares it with the block baseline.
# $1 = run folder, $2 = "baseline" (writes the reference) or "run" (judges).
# It runs in the background; if the stack has changed it sends INT to the main
# script, which goes through `interrupted` and `stop_everything`.
start_stack_guard() {
  local run_dir="$1" role="$2" main_pid=$$
  [ "$GUARDIA_PILA" = "1" ] || return 0
  rm -f "$run_dir/flusso_ctf.json"
  (
    sleep "$PILA_T0"
    local ctf; ctf="$(ls -d "$run_dir"/traces/session_*/ctf 2>/dev/null | head -1)"
    [ -n "$ctf" ] || { printf '{"verdetto": "?", "motivo": "ctf non trovato a %ss"}\n' "$PILA_T0" > "$run_dir/flusso_ctf.json"; exit 0; }
    local b0 b1 t0 t1; b0=$(du -sb --apparent-size "$ctf" 2>/dev/null | cut -f1); t0=$(date +%s)
    sleep $(( PILA_T1 - PILA_T0 ))
    b1=$(du -sb --apparent-size "$ctf" 2>/dev/null | cut -f1); t1=$(date +%s)
    python3 - "$run_dir" "$role" "$BLOCK_DIR/stato_pila_baseline.json" "${b0:-0}" "${b1:-0}" "$t0" "$t1" "$PILA_TOLL" "$PILA_T0" "$PILA_T1" <<'PY_PILA'
import json, os, sys
run_dir, role, ref_file, b0, b1, t0, t1, tol, p0, p1 = sys.argv[1:]
b0, b1, t0, t1, tol = int(b0), int(b1), int(t0), int(t1), float(tol)
mb_min = (b1 - b0) / 1048576.0 / max(1, t1 - t0) * 60.0
outcome = {"mb_min": round(mb_min, 1), "byte_t0": b0, "byte_t1": b1, "secondi": t1 - t0,
           "finestra_s": [int(p0), int(p1)], "tolleranza": tol, "ruolo": role}
if role == "baseline":
    outcome["verdetto"] = "riferimento"
    with open(ref_file, "w") as fh:
        json.dump({"mb_min": round(mb_min, 1), "run": os.path.basename(run_dir), "finestra_s": [int(p0), int(p1)]}, fh)
elif os.path.isfile(ref_file):
    ref = json.load(open(ref_file))["mb_min"]
    ratio = mb_min / ref if ref > 0 else 0.0
    outcome.update({"riferimento_mb_min": ref, "rapporto": round(ratio, 3)})
    outcome["verdetto"] = "ok" if abs(ratio - 1.0) <= tol else "pila_cambiata"
else:
    outcome["verdetto"] = "senza_riferimento"
with open(os.path.join(run_dir, "flusso_ctf.json"), "w") as fh:
    json.dump(outcome, fh, indent=1)
PY_PILA
    local v; v="$(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(d.get('verdetto'), d.get('mb_min'), d.get('rapporto','-'), d.get('riferimento_mb_min','-'))" "$run_dir/flusso_ctf.json" 2>/dev/null)"
    case "${v%% *}" in
      ok)          echo "   ${GRN}ok${NC}   stack guard: trace at ${v#* }: flow, ratio, reference MB/min (between ${PILA_T0} and ${PILA_T1} s)" ;;
      riferimento) echo "   ${GRN}ok${NC}   stack guard: block reference written, $(echo $v | cut -d' ' -f2) MB/min (between ${PILA_T0} and ${PILA_T1} s of the baseline)" ;;
      pila_cambiata)
        echo; echo "   ${RED}${BLD}STACK CHANGED${NC}: the trace of this run grows at $(echo $v | cut -d' ' -f2) MB/min against the $(echo $v | cut -d' ' -f4) of the block baseline (ratio $(echo $v | cut -d' ' -f3), tolerance ${PILA_TOLL})"
        echo "        nodes dead in silence after a crisis (statsdcc?), or a stack restarted halfway: the runs from here on would be on another machine."
        echo "        details in $run_dir/flusso_ctf.json and in memoria.tsv. Stopping the block; the power-on is burnt, restart the robot and redo it with the next number."
        # The INT trap of the main script fires only when the foreground
        # command ends, that is the injector of the run, which stays up for the
        # whole run: an INT to the main pid alone stops nothing (in block 201 the
        # memory saturation would have gone on over a block already burnt). We do as Ctrl-C does: INT to the whole group of the script,
        # injector included. If the script has no group of its own (launched
        # without job control), INT to its direct children and then to it.
        local pg_main pg_parent
        pg_main="$(ps -o pgid= -p "$main_pid" 2>/dev/null | tr -d ' ')"
        pg_parent="$(ps -o pgid= -p "$(ps -o ppid= -p "$main_pid" 2>/dev/null | tr -d ' ')" 2>/dev/null | tr -d ' ')"
        if [ -n "$pg_main" ] && [ "$pg_main" != "$pg_parent" ]; then
          kill -INT -- "-$pg_main" 2>/dev/null
        else
          pkill -INT -P "$main_pid" 2>/dev/null; kill -INT "$main_pid" 2>/dev/null
        fi ;;
      senza_riferimento) echo "   ${YEL}!${NC}    stack guard: no reference in the block (no head baseline): measured $(echo $v | cut -d' ' -f2) MB/min, no judgement" ;;
      *) echo "   ${YEL}!${NC}    stack guard: no measurement ($v)" ;;
    esac
  ) &
  STACK_PID=$!
}
stop_stack_guard() {
  [ -n "$STACK_PID" ] && { STACK_PID_LAST="$STACK_PID"; stop_subshell "$STACK_PID"; }
  STACK_PID=""
  return 0
}
# Memory bridle: starts after the creation session (statsdcc is reborn with the stack
# restart) and lives for the whole block; SIGTERM stops it cleanly.
start_bridle() {
  [ "$BRIGLIA_MEMORIA" = "1" ] || return 0
  local py="$SCRIPT_DIR/memory_bridle.py"
  [ -f "$py" ] || { warn "memory_bridle.py not found in $SCRIPT_DIR: statsdcc without a memory ceiling (write it in NOTE.md)"; return 0; }
  python3 "$py" --processo "$BRIGLIA_PROCESSO" --tetto "$BRIGLIA_TETTO" --ogni 5 --log "$BLOCK_DIR/briglia_${BRIGLIA_PROCESSO}.log" &
  BRIDLE_PID=$!
  sleep 3
  if ! kill -0 "$BRIDLE_PID" 2>/dev/null; then
    wait "$BRIDLE_PID" 2>/dev/null; local rc=$?
    BRIDLE_PID=""
    warn "memory bridle NOT active (rc $rc): $(tail -1 "$BLOCK_DIR/briglia_${BRIGLIA_PROCESSO}.log" 2>/dev/null | cut -c1-160). The block goes on without a ceiling: write it in NOTE.md"
    return 0
  fi
  local row; row="$(grep -m1 '"ev": "briglia"' "$BLOCK_DIR/briglia_${BRIGLIA_PROCESSO}.log" 2>/dev/null)"
  if [ -n "$row" ]; then
    ok "memory bridle: $BRIGLIA_PROCESSO in the cgroup $(echo "$row" | sed 's/.*"cgroup": "\([^"]*\)".*/\1/') with memory.max $BRIGLIA_TETTO and swap at zero (pid $(echo "$row" | sed 's/.*"pid": \([0-9]*\).*/\1/'))"
  else
    warn "memory bridle started but $BRIGLIA_PROCESSO not seen yet: it attaches as soon as it appears (log in $BLOCK_DIR/briglia_${BRIGLIA_PROCESSO}.log)"
  fi
}
stop_bridle() {
  [ -n "$BRIDLE_PID" ] && { BRIDLE_PID_LAST="$BRIDLE_PID"; kill -TERM "$BRIDLE_PID" 2>/dev/null; sleep 1; kill -0 "$BRIDLE_PID" 2>/dev/null && kill -9 "$BRIDLE_PID" 2>/dev/null; }
  BRIDLE_PID=""
  return 0
}
bridle_summary() {
  local f="$BLOCK_DIR/briglia_${BRIGLIA_PROCESSO}.log"
  [ "$BRIGLIA_MEMORIA" = "1" ] && [ -f "$f" ] || return 0
  local n_b n_m; n_b=$(grep -c '"ev": "briglia"' "$f"); n_m=$(grep -c '"ev": "morto"' "$f")
  echo "   bridle: $BRIGLIA_PROCESSO attached $n_b times, died $n_m times (ceiling $BRIGLIA_TETTO): $f"
  [ -f "${INDEX_TSV:-}" ] && printf '# briglia: processo=%s tetto=%s agganci=%s morti=%s\n' "$BRIGLIA_PROCESSO" "$BRIGLIA_TETTO" "$n_b" "$n_m" >> "$INDEX_TSV"
  return 0
}
# Per-cpu CTF streams of the run (evening, block 73 of the TIAGo, run
# 02): a ros2channel_N stream that stops halfway through the run lowers every
# count by 1/16 and no lttng counter says so ('eventi scartati 0'). With the
# collector stopped we look at the size of every stream of the session: below
# half of the median it is stopped. Writes <run>/flussi_ctf.json and warns
# loudly; the gate (criterion 9) redoes the same count on the server.
check_run_streams() {
  local run_dir="$1" ctf outcome
  ctf="$(ls -d "$run_dir"/traces/session_*/ctf 2>/dev/null | head -1)"
  [ -n "$ctf" ] || return 0
  outcome="$(python3 - "$ctf" "$run_dir/flussi_ctf.json" <<'PYEOF' 2>/dev/null
import glob, json, os, statistics, sys
files = glob.glob(os.path.join(sys.argv[1], "ust", "uid", "*", "64-bit", "ros2channel_*"))
if not files:
    print("nessun_flusso"); sys.exit(0)
sizes = {os.path.basename(f): os.path.getsize(f) for f in files}
med = statistics.median(sizes.values())
stopped = sorted(k for k, v in sizes.items() if v < 0.5 * med)
json.dump({"flussi": len(sizes), "mediana_mb": round(med / 1e6, 1), "min_mb": round(min(sizes.values()) / 1e6, 1),
           "fermi": stopped, "soglia": 0.5, "verdetto": "fermi" if stopped else "ok"}, open(sys.argv[2], "w"), indent=2)
print(("fermi " + ",".join(stopped)) if stopped else "ok %d streams, median %.0f MB" % (len(sizes), med / 1e6))
PYEOF
)"
  case "$outcome" in
    ok*) echo "        per-cpu ctf streams: $outcome" ;;
    fermi*) echo "   ${RED}${BLD}CTF STREAM STOPPED${NC} in this run: ${outcome#fermi }: the counts from that point on are low by one cpu out of $(nproc) and the gate will quarantine it (block 73 of the TIAGo, run 02)" ;;
    *) warn "per-cpu ctf streams: check failed ($outcome)" ;;
  esac
  return 0
}
# The verdict of the stack guard for the run, for the INDEX and the summary.
run_stack_verdict() {
  python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(d.get('verdetto','-'), d.get('mb_min','-'), d.get('rapporto','-'))" "$1/flusso_ctf.json" 2>/dev/null || echo "- - -"
}
# Prints five tab-separated fields: verdict (ok, contaminata, -), the minimum
# of MemAvailable in MB, the maximum rss in MB, the name and the pid of the
# process that reached it.
judge_memory() {
  [ -s "$1" ] || { printf -- '-\t-\t-\t-\t-\n'; return 0; }
  awk -F'\t' -v min="$MEM_MIN_MB" -v max="$RSS_MAX_MB" '
    NR > 1 { if (min_a == "" || $2 < min_a) min_a = $2
             if ($4 > max_r) { max_r = $4; nome = $5; pid = $6 } }
    END { if (NR <= 1) { printf "-\t-\t-\t-\t-\n"; exit }
          v = (min_a < min || max_r > max) ? "contaminata" : "ok"
          printf "%s\t%d\t%d\t%s\t%s\n", v, min_a, max_r, nome, pid }' "$1"
}
# Closes the guard of a run: judges, writes memoria.json next to the tsv,
# warns loudly if contaminated. Leaves the verdict in MEMORY_VERDICT and the
# detail line in MEMORY_DETAIL for whoever writes the INDEX.
MEMORY_VERDICT="-"; MEMORY_DETAIL=""
close_memory_guard() {
  local run_dir="$1" fault_type="$2" row min_a max_r name pid
  stop_memory_guard
  stop_stack_guard
  MEMORY_VERDICT="-"; MEMORY_DETAIL=""
  [ "$GUARDIA_MEMORIA" = "1" ] || return 0
  row="$(judge_memory "$run_dir/memoria.tsv")"
  MEMORY_VERDICT="$(printf '%s' "$row" | cut -f1)"
  min_a="$(printf '%s' "$row" | cut -f2)"; max_r="$(printf '%s' "$row" | cut -f3)"
  name="$(printf '%s' "$row" | cut -f4)"; pid="$(printf '%s' "$row" | cut -f5)"
  MEMORY_DETAIL="MemAvailable min ${min_a} MB, rss max ${max_r} MB (${name} pid ${pid})"
  python3 - "$run_dir/memoria.json" "$MEMORY_VERDICT" "$min_a" "$max_r" "$name" "$pid" \
             "$MEM_MIN_MB" "$RSS_MAX_MB" "$MEM_OGNI_S" <<'PYEOF' 2>/dev/null || true
import json, sys
a = sys.argv
def num(x):
    try: return int(x)
    except ValueError: return None
json.dump({"verdetto": a[2], "mem_available_min_mb": num(a[3]), "rss_max_mb": num(a[4]),
           "processo_rss_max": a[5], "pid_rss_max": num(a[6]),
           "soglie": {"mem_available_min_mb": int(a[7]), "rss_max_mb": int(a[8]),
                      "dichiarate_il": "2026-09-16",
                      "fonte": "blocchi 23 e 26 (statsdcc 13-27 GB, 177-351 MB disponibili) contro 24 e 27 puliti (22 GB disponibili, rgbd_container 1,3 GB)"},
           "campionamento_s": int(a[9])}, open(a[1], "w"), indent=2, sort_keys=True)
open(a[1], "a").write("\n")
PYEOF
  if [ "$MEMORY_VERDICT" = "contaminata" ]; then
    case " $TYPES_THAT_ALLOCATE " in
      *" $fault_type "*)
        warn "memory: thresholds exceeded ($MEMORY_DETAIL) but $fault_type allocates memory on purpose: the run is NOT marked, check that the process is the injection's"
        MEMORY_VERDICT="ok" ;;
      *)
        echo "   ${RED}${BLD}RUN CONTAMINATED BY MEMORY${NC}: $MEMORY_DETAIL"
        echo "   ${RED}${BLD}                          ${NC}  thresholds: below ${MEM_MIN_MB} MB available or above ${RSS_MAX_MB} MB of rss (blocks 23 and 26: statsdcc)"
        echo "   ${RED}${BLD}                          ${NC}  the run stays recorded and marked 'contaminata' in the INDEX: details in $run_dir/memoria.tsv" ;;
    esac
  fi
  return 0
}

# ── Injection of a real-node twin ──
# Three things in a row, and the order matters.
#
# 1. The plan of the twin dummy node, asked from the injector with the same seed, is
#    WRITTEN NEXT TO THE RUN. It is a pure computation, it launches nothing.
#    It serves two purposes: the degrader copies it into the "protocollo"
#    field of its own log, and whoever looks at the folder six months from now
#    sees which plan this recording is the copy of.
# 2. The degrader receives the COLLECTOR MAP of this session, which is the
#    rank-4 attachment, the strongest. Without it, /move_group attaches anyway
#    by exact name (rank 3), but the fallback target (/play_motion2_executor)
#    would attach by substring, which is the weakest rank: rclpy nodes get
#    their name in the code, not in argv.
# 3. The degradation lasts the length DRAWN BY THE DUMMY NODE, not a length written
#    in the twin's yaml. That is the whole point of the pairing.
#
# The log comes out in the same anomaly_log.json the injector would write, with
# the same top-level keys, so the tail is read as always and build_dataset
# does not even know it is reading something else.
#
# THIS FUNCTION ALSO SERVES THE FOUR OVERT FAULTS, and only one
# thing changes: they ask for the plan for THEMSELVES instead of taking it from
# a dummy node. Everything else is identical, and must be, because the reason the
# twin writes the plan next to the run (the degrader copies it into the
# "protocollo" field of the log, and from there build_dataset copies it into
# the manifest) is exactly the reason an overt fault must do it too: without
# that file the three draws would not reach the manifest and the recording
# would be indistinguishable from one collected with the protocol off.
# An overt fault does NOT receive --coppia, because it is nobody's twin: the
# log will say appaiata=false and coppia=null, which is the truth.
inject_twin() {
  local fault_type="$1" run_dir="$2"
  local dummy_node node mech log_type duration pid_map extra rc plan_type pair_arg
  local targets_of

  dummy_node="$(twin_of "$fault_type")"
  if [ -n "$dummy_node" ]; then
    plan_type="$dummy_node"; pair_arg="${PLAN_PAIR[$fault_type]}"
    # The plan is the dummy node's, the target the twin's: this way
    # piano_gemella.json carries bersaglio_nodo and the degrader refuses a
    # different --nodo, as for the overt faults.
    targets_of="$fault_type"
  else
    plan_type="$fault_type"; pair_arg=""; targets_of=""
  fi
  node="$(twin_target "$fault_type")"
  mech="$(twin_key "$fault_type" meccanismo)"
  log_type="$(twin_key "$fault_type" tipo_anomalia_nel_log)"
  extra="$(twin_args "$fault_type")"
  duration="${PLAN_DURATION[$fault_type]:--}"
  if [ "$duration" = "-" ]; then
    duration="$(injection_duration "$plan_type")"
    warn "drawn length missing: using $duration s, the one of the protocol of 12/8"
  fi

  # tipo_anomalia_nel_log is NOT a whim: build_dataset.py is frozen and
  # discards every sim run whose anomaly_type is not in
  # CATALOGO_SIM_VALUTAZIONE, which is six fixed names. A twin called
  # creep_nodo_vero would be recorded, transferred and then thrown away. The
  # two arms stay distinguishable through target.process_name and
  # protocollo.braccio, which are both in the manifest.
  # An overt fault has NO tipo_anomalia_nel_log and must not have one: giving
  # it one of the six names of the frozen catalogue would make it enter the
  # dataset MIXED into the row of a dummy node, that is it would ruin exactly the
  # rows the campaign exists to measure. It keeps its own name, build_dataset
  # discards it, and the additive script
  # ros2_anomaly/data/extend_with_real_node_faults.py takes care of bringing it
  # into the dataset. The price is declared in the targets yaml.
  [ -n "$log_type" ] || log_type="${dummy_node:-$fault_type}"

  PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}" python3 -m "$INJECTOR_MOD" --type "$plan_type" \
    --targets-yaml "$TARGETS" \
    --modo-posizione "$MODO_POSIZIONE" \
    --seme-posizione "${PLAN_SEED[$fault_type]}" \
    --anticipo-s "$(( PRE_MIN * 60 ))" \
    ${pair_arg:+--coppia "$pair_arg"} \
    ${targets_of:+--bersagli-di "$targets_of"} \
    --piano-json > "$run_dir/piano_gemella.json" 2>/dev/null \
    || warn "plan not written: the log will say the draws are not there"

  # The wait REALLY slept, which in modes economico and fisso is not the
  # plan's (see wait_from_dummy_node). It must be written here, because this file
  # becomes the "protocollo" field of the log and therefore the manifest row:
  # if we left the plan's number, the manifest would say one thing and the
  # recording would contain another.
  python3 - "$run_dir/piano_gemella.json" "${TWIN_WAIT:-}" \
           "${TWIN_WAIT_SOURCE:-}" <<'PYEOF' 2>/dev/null
import json, sys
from pathlib import Path
p, wait_s, source = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
if wait_s:
    try:
        d = json.loads(p.read_text())
    except Exception:
        raise SystemExit(0)
    d["attesa_s"] = float(wait_s)
    d["attesa_fonte"] = source
    p.write_text(json.dumps(d, sort_keys=True))
PYEOF

  # The override of the drawn target. The plan states the drawn node, and the
  # degrader refuses (rc=2) a different --nodo: for BERSAGLIO_GEMELLE to hold,
  # the plan must be corrected here, and the correction is written into the
  # plan itself, which the degrader copies into the protocollo field of the
  # record. This way bersaglio_nodo stays the node hit, and
  # bersaglio_sorteggiato and bersaglio_deroga tell whoever reads the manifest
  # that it was not the drawn one.
  if override_beats_draw "$fault_type"; then
    warn "$fault_type: BERSAGLIO_GEMELLE=$BERSAGLIO_GEMELLE overrides the drawn target ${PLAN_TARGET[$fault_type]}, written into the record of the run (protocollo.bersaglio_deroga)"
    python3 - "$run_dir/piano_gemella.json" "$BERSAGLIO_GEMELLE" <<'PYEOF' 2>/dev/null
import json, sys
from pathlib import Path
p, override = Path(sys.argv[1]), sys.argv[2]
try:
    d = json.loads(p.read_text())
except Exception:
    raise SystemExit(0)
if d.get("bersaglio_nodo") and d["bersaglio_nodo"] != override:
    d["bersaglio_sorteggiato"] = d["bersaglio_nodo"]
    d["bersaglio_nodo"] = override
    d["bersaglio_deroga"] = f"BERSAGLIO_GEMELLE={override}"
    p.write_text(json.dumps(d, sort_keys=True))
PYEOF
  fi

  pid_map="$(ls -1 "$run_dir"/traces/session_*/node_pid_map.json 2>/dev/null | head -1)"

  if [ -n "$dummy_node" ]; then
    echo "        ${BLD}twin $fault_type${NC} $(date +%H:%M:%S): $mech on $node$(draw_label "$fault_type") for ${duration}s"
    echo "          pair ${PLAN_PAIR[$fault_type]}, same draws as $dummy_node (seed ${PLAN_SEED[$fault_type]})"
  elif is_fake "$fault_type"; then
    echo "        ${BLD}FAKE recording $fault_type${NC} $(date +%H:%M:%S): $node for ${duration}s, NOTHING is injected"
    echo "          negative control: same shape and same draws as an overt fault (seed ${PLAN_SEED[$fault_type]}), it will exit rc=3 and that is the right outcome"
  else
    echo "        ${BLD}overt fault on a real node $fault_type${NC} $(date +%H:%M:%S): $mech on $node for ${duration}s"
    echo "          own draws (seed ${PLAN_SEED[$fault_type]}), no pair: it is nobody's twin"
  fi
  # shellcheck disable=SC2086
  PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}" python3 -m "$DEGRADER_MOD" \
    --nodo "$node" \
    --meccanismo "$mech" \
    --durata-s "$duration" \
    --tipo-anomalia "$log_type" \
    --braccio nodo_vero \
    ${pair_arg:+--coppia "$pair_arg"} \
    --protocollo-file "$run_dir/piano_gemella.json" \
    --log-file "$run_dir/anomaly_log.json" \
    ${pid_map:+--mappa-nodi "$pid_map"} \
    ${GEMELLE_ROBOT_FISICO:+--conferma-robot-fisico} \
    $extra \
    > "$run_dir/injector.log" 2>&1
  rc=$?
  # rc=3 means "it did not bite" and it is NOT a lost run: build_dataset
  # demotes it by itself to a sham control (line 486, return_code other than
  # zero), so it does not enter as a positive and does not inflate the recall.
  # It must be said, not hidden and not turned into a success.
  # For the fake recording rc=3 is NOT a problem: it is the way the negative
  # control declares it is not a positive. The problem would be rc=0, that is a
  # target touched by a recording that was not supposed to touch it, and that
  # must be said loudly.
  if is_fake "$fault_type"; then
    case "$rc" in
      3) ok "fake recording: rc=3 as expected, the target was not touched" ;;
      0) warn "the FAKE recording exited 0: something really bit. Look at $run_dir/injector.log and do NOT use it as a negative control" ;;
      *) warn "fake recording exited rc=$rc: look at $run_dir/injector.log" ;;
    esac
    return "$rc"
  fi
  case "$rc" in
    0) ;;
    3) warn "the injection on the real node did NOT bite (rc=3): it stays as a sham control, not as a positive" ;;
    2) warn "the injection on the real node was refused or had no available mode (rc=2)" ;;
    5) warn "RESTORE FAILED (rc=5): look at $run_dir/injector.log BEFORE going on" ;;
  esac
  return "$rc"
}
# The interruption goes through here (section "THE SHUTDOWN"): first PIPE is
# ignored, because with the terminal's Ctrl-C tee is already dead and the first
# echo on the broken pipe would kill the script before stop_everything (it
# happened on block 90).
interrupted() {
  trap '' PIPE
  echo 2>/dev/null
  note_shutdown "${YEL}!${NC}    interrupted ($1): stopping dummy nodes, motion witness, guard, background, collector and creation session"
  stop_everything
  [ "$1" = "TERM" ] && exit 143
  exit 130
}
trap 'interrupted INT' INT
trap 'interrupted TERM' TERM

# Records one window: starts collector and background, waits, injects, waits,
# stops. With an empty type it is the head baseline of the block.
record() {
  local fault_type="$1" clean_duration="$2" run_dir="$3"
  local label="${fault_type:-baseline}"
  # Verdicts reset at every run: an early exit (collector not started) must
  # not leave the verdicts of the previous run in the INDEX.
  MEMORY_VERDICT="-"; MEMORY_DETAIL=""; MOTION_VERDICT="-"

  mkdir -p "$run_dir/traces"
  python3 "$PROV" --out "$run_dir/provenance_pre.json" \
    --collector-dir "$COLLECTOR_DIR" --repo-dir "$REPO_DIR" \
    --note "blocco $BLOCK_NUMBER, $label$( [ "$ROBOT_ORIGIN" = "ambiente" ] && printf ', robot %s' "$ROBOT" )" >/dev/null 2>&1

  # exec is mandatory: without it, $! is the pid of the subshell and SIGINT
  # does not reach the collector, which then does not write session_info.json.
  ( cd "$COLLECTOR_DIR" && exec python3 -m ros2_collector \
      --config "$COLLECTOR_DIR/config.yaml" \
      --output-dir "$run_dir/traces" \
      --description "blocco${BLOCK_NUMBER}_${label}" \
      > "$run_dir/collector.log" 2>&1 ) &
  COLL_PID=$!
  sleep 12
  kill -0 "$COLL_PID" 2>/dev/null || {
    tail -20 "$run_dir/collector.log"; COLL_PID=""; return 1; }
  # The memory guard (remedy P5) starts with the collector and covers the
  # whole recording: memoria.tsv next to the run.
  start_memory_guard "$run_dir/memoria.tsv"
  [ -n "$fault_type" ] && is_saturation "$fault_type" && start_guardian "$run_dir/guardiano.tsv"
  start_stack_guard "$run_dir" "$( [ -z "$fault_type" ] && echo baseline || echo run )"

  if [ -n "$SCEN_FILE" ]; then
    local scen_run="$SCEN_FILE"
    if [ -z "$fault_type" ] && [ -n "$SCEN_LONG_BASELINE_FILE" ]; then
      scen_run="$SCEN_LONG_BASELINE_FILE"
      echo "        background of the long baseline: $(basename "$scen_run") (90 s rest pauses every 30 min, same regime)"
    fi
    ( exec python3 "$ORCH" --scenario "$scen_run" \
        --log-file "$run_dir/activity.json" \
        > "$run_dir/orchestrator.log" 2>&1 ) &
    ORCH_PID=$!
    sleep 5
    kill -0 "$ORCH_PID" 2>/dev/null || {
      warn "background did not start, the run goes on with the robot still"
      tail -5 "$run_dir/orchestrator.log" | sed 's/^/        /'
      ORCH_PID=""; }
    # The motion witness (remedy P4), in the background, WITNESS_DELAY_S
    # after the start of the background: no extra sleep on the onset path. If
    # the background did not start there is nothing to witness.
    [ -n "$ORCH_PID" ] && motion_witness_in_background "$run_dir/movimento_inizio.json" "$WITNESS_DELAY_S"
  fi

  # LEAD: in the runs of the dummy node family there is no separate
  # sleep. The injector starts at once and the clean seconds become part of
  # the dummy node's warm-up (--anticipo-s): birth at the start of the recording,
  # onset unchanged. For the baseline (empty type) and for all the other types
  # the path is IDENTICAL to before, sleep included.
  local rc_inj=0 lead=""
  if [ -n "$fault_type" ] && is_lead_dummy_node "$fault_type"; then
    lead="$clean_duration"
    if [ "${PLAN_MODE[$fault_type]:-fisso}" = "completo" ]; then
      echo "        drawn wait ${PLAN_WAIT[$fault_type]}s inside the dummy node's warm-up"
    else
      echo "        clean for ${clean_duration}s inside the dummy node's warm-up (--anticipo-s)"
    fi
  elif [ -n "$fault_type" ] && is_real_node "$fault_type"; then
    # THE SAME WAIT AS THE TWIN DUMMY NODE, slept here. In the dummy node arm the wait
    # is the dummy node's warm-up and the injector sleeps it, starting together with
    # the recording; here there is no dummy node to warm up, because the target is
    # a stack node already alive from before. The number is the same, only who
    # holds the stopwatch changes, and so the position of the onset inside the
    # recording is identical: exactly what the paired comparison requires.
    local wait_g wait_source dummy_node_g
    dummy_node_g="$(twin_of "$fault_type")"
    if [ -n "$dummy_node_g" ]; then
      wait_g="$(wait_from_dummy_node "$dummy_node_g")"
    else
      # An overt fault on a real node has no dummy node to read the REAL wait
      # from: its wait is its own, drawn with its own run seed, and plan and
      # recording agree by construction (in mode completo the wait IS the draw;
      # in economico and fisso the jitter is derived from the same master seed
      #). The fallback below therefore takes the right number, and
      # the warning "log not found" makes no sense for it.
      wait_g=""
    fi
    # fonte_attesa ends up as attesa_fonte in piano_gemella.json, so in the
    # manifest: its text is kept as it was.
    if [ -n "$wait_g" ]; then
      wait_source="registro della run di $dummy_node_g"
    elif [ -z "$dummy_node_g" ]; then
      wait_g="${PLAN_WAIT[$fault_type]:--}"
      [ "$wait_g" = "-" ] && wait_g="$clean_duration"
      wait_g="${wait_g%.*}"
      wait_source="piano proprio (nessuna sonda gemella: e' un guasto franco)"
    else
      wait_g="${PLAN_WAIT[$fault_type]:--}"
      [ "$wait_g" = "-" ] && wait_g="$clean_duration"
      wait_g="${wait_g%.*}"
      wait_source="piano (registro di $dummy_node_g non trovato)"
      # plan and recording agree in economico and fisso too,
      # because the dummy node's jitter is derived from the same master seed: the
      # fallback to the plan does not shift the two rows. A warning remains,
      # not because the number is wrong, but because the log of the twin dummy node
      # is MISSING, and that is a fact to look at anyway.
      warn "log of $dummy_node_g not found: the wait comes from the plan. With the shared seed the two numbers agree, but check that the run of $dummy_node_g went well"
    fi
    if [ -n "$dummy_node_g" ]; then
      echo "        wait ${wait_g}s, the same as $dummy_node_g (source: $wait_source)..."
    else
      echo "        drawn wait ${wait_g}s (source: $wait_source)..."
    fi
    pause_for "$wait_g"
    TWIN_WAIT="$wait_g"; TWIN_WAIT_SOURCE="$wait_source"
  elif [ -z "$fault_type" ] && [ -n "$WITNESS_PIDS" ]; then
    # THE HEAD BASELINE WITH THE MOTION WITNESS (remedy P4): the sleep is the same,
    # split in two. We sleep until 150 s (90 of delay + 60 of measurement),
    # read the verdict and, if the robot is still, stop the block HERE, with
    # two and a half minutes of power-on spent instead of fifteen plus the
    # whole block (block 23 went on for hours with the emergency stop
    # released). The rest is computed from the clock, so the total length does
    # not change.
    local t_clean=$(( $(date +%s) )) first_at=$(( WITNESS_DELAY_S + WITNESS_DURATION_S )) verdict rest
    echo "        clean for ${clean_duration}s (the motion witness answers at ${first_at}s)..."
    [ "$first_at" -gt "$clean_duration" ] && first_at="$clean_duration"
    pause_for "$first_at"
    wait_motion_witnesses 30
    verdict="$(motion_witness_verdict "$run_dir/movimento_inizio.json")"
    case "$verdict" in
      si) ok "motion witness: the robot moves ($(python3 -c "
import json, sys
d = json.load(open(sys.argv[1]))
print(', '.join(f\"{k} {v.get('escursione')} {v.get('unita', '')}\" for k, v in (d.get('giunti') or {}).items()))" "$run_dir/movimento_inizio.json" 2>/dev/null || echo 'details in movimento_inizio.json'))" ;;
      no) stop_everything
          echo; bad "the robot does NOT move: the head and the gripper do not follow the commands of the background"
          echo "        details in $run_dir/movimento_inizio.json (and .log)"
          die "the robot does not move: emergency stop released? Re-arm it and relaunch the block. To record anyway, set TESTIMONE=0 and write it in NOTE.md" ;;
      \?) warn "the motion witness failed (not the robot): look at $run_dir/movimento_inizio.log. The baseline goes on without a verdict" ;;
      *)  warn "no motion witness verdict at ${first_at}s: the baseline goes on without one" ;;
    esac
    rest=$(( clean_duration - ( $(date +%s) - t_clean ) ))
    # A second measurement in the last 65 s, if the baseline is long enough
    # (the 120-minute long baseline needs it more than the short one).
    if [ "$rest" -ge 300 ]; then
      motion_witness_in_background "$run_dir/movimento_fine.json" $(( rest - WITNESS_DURATION_S - 5 ))
    fi
    [ "$rest" -gt 0 ] && pause_for "$rest"
  else
    echo "        clean for ${clean_duration}s..."
    pause_for "$clean_duration"
  fi

  if [ -n "$fault_type" ] && is_real_node "$fault_type"; then
    inject_twin "$fault_type" "$run_dir"
    rc_inj=$?
  elif [ -n "$fault_type" ]; then
    if [ -n "$lead" ]; then
      echo "        ${BLD}injector start $fault_type${NC} $(date +%H:%M:%S) (onset in ${PLAN_WAIT[$fault_type]:-?}s)"
    else
      echo "        ${BLD}injection $fault_type${NC} $(date +%H:%M:%S)"
    fi
    # The SAME run master seed passed to the plan: the injector derives the
    # three child seeds again and gets the same three values back. If the
    # seed here and in the plan were not the same, the tail slept and the tail
    # written in the manifest would diverge, that is the manifest would tell a
    # recording different from the one collected: the check right below
    # catches it.
    # --coppia only when this type really has a twin in the block: the string
    # is the same the degrader receives, and it is what lets whoever analyses
    # find the two rows to put side by side. A dummy node without a twin does not
    # need one and does not receive one, so the presence of the field in the
    # manifest means something.
    local pair_arg=""
    [ "${PLAN_PAIR[$fault_type]:--}" != "-" ] && \
      [ "${PLAN_PAIR[$fault_type]}" != "SPAIATA" ] && pair_arg="${PLAN_PAIR[$fault_type]}"
    PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}" python3 -m "$INJECTOR_MOD" --type "$fault_type" \
      --targets-yaml "$TARGETS" \
      --log-file "$run_dir/anomaly_log.json" \
      --modo-posizione "$MODO_POSIZIONE" \
      ${PLAN_SEED[$fault_type]:+--seme-posizione "${PLAN_SEED[$fault_type]}"} \
      ${pair_arg:+--coppia "$pair_arg"} \
      ${lead:+--anticipo-s "$lead"} \
      > "$run_dir/injector.log" 2>&1
    rc_inj=$?
    if [ "$rc_inj" -ne 0 ]; then
      warn "injection failed (rc=$rc_inj)"
      tail -5 "$run_dir/injector.log" | sed 's/^/        /'
    fi
    if [ -f "$run_dir/guardiano.arresto" ]; then
      warn "SAFETY STOP by the guardian: $(tail -1 "$run_dir/guardiano.arresto")"
      warn "  the regulator did not stop by itself: look at the run before the next one"
    fi
  fi

  # The tail applies to ALL the injections, dummy node or twin: it is the piece of
  # recording after the end of the fault, and it is the part of the
  # anti-position protocol that alone brings the stopwatch from 0.7235 to
  # 0.3162. It sits outside the branch on purpose, because the two twins must
  # have the SAME tail and not two tails written in two different places.
  if [ -n "$fault_type" ]; then
    # ── THE TAIL ──
    # The drawn tail is read from the log the injector has just written, not
    # from the plan: that is the source from which build_dataset copies the
    # "protocollo" field into the manifest, and the two must agree. If the log
    # does not say it (type outside the dummy node family, mode fisso, injection
    # that went wrong before writing), we go back to POST_MIN, which is the
    # behaviour.
    local tail_s planned_tail
    tail_s="$(tail_from_log "$run_dir/anomaly_log.json")"
    planned_tail="${PLAN_TAIL[$fault_type]:--}"
    if [ -z "$tail_s" ]; then
      tail_s=$(( POST_MIN * 60 ))
      [ "$planned_tail" != "-" ] && \
        warn "the drawn tail is not in the log: using POST_MIN (${tail_s}s). The run stays valid but the manifest will not be able to tell the tail"
    elif [ "$planned_tail" != "-" ] && \
         [ "${planned_tail%.*}" != "$tail_s" ]; then
      warn "planned tail ${planned_tail}s but ${tail_s}s in the log: sleeping the LOG's, which is the one that will end up in the manifest"
    fi
    echo "        tail for ${tail_s}s (until the recording stops)..."
    # The second witness measurement (remedy P4): in the last 65 s of the
    # tail, if the tail lasts at least 120 s. In the background: the tail
    # sleeps exactly coda_s as before.
    if [ -n "$ORCH_PID" ] && [ "$tail_s" -ge 120 ]; then
      motion_witness_in_background "$run_dir/movimento_fine.json" $(( tail_s - WITNESS_DURATION_S - 5 ))
    fi
    pause_for "$tail_s"
  fi

  # The motion witnesses still running have at most a few seconds to finish (the
  # measurement ends 5 s before the end of the tail): we wait for them a
  # little and then stop them, BEFORE stopping the background they watch.
  wait_motion_witnesses 15
  [ -n "$ORCH_PID" ] && { kill -INT "$ORCH_PID" 2>/dev/null; sleep 3
                          kill -9 "$ORCH_PID" 2>/dev/null; ORCH_PID=""; }
  kill -INT "$COLL_PID" 2>/dev/null
  for _ in $(seq 1 "$COLL_STOP_WAIT"); do
    kill -0 "$COLL_PID" 2>/dev/null || break; sleep 1
  done
  if kill -0 "$COLL_PID" 2>/dev/null; then
    warn "collector still alive after ${COLL_STOP_WAIT}s, forcing it"
    kill -9 "$COLL_PID" 2>/dev/null
  fi
  COLL_PID=""

  # graph.json: the collector writes it into its OWN session folder
  # (traces/session_*), not next to activity.json. Copying it here makes it
  # part of the run without depending on the internal layout of the collector.
  local graph_json
  graph_json=$(ls -1 "$run_dir"/traces/session_*/graph.json 2>/dev/null | head -1)
  [ -n "$graph_json" ] && cp "$graph_json" "$run_dir/graph.json"

  # SURVIVAL (anti-oracle protocol): the injector leaves the
  # dummy node ALIVE at the end of the degradation, on purpose, because its death
  # must not coincide with the end of the label. It must be stopped HERE,
  # after the recording stops: before would falsify the label, after the next
  # run would find a node with the same name and the counts would mix. Only in
  # the runs with an injection: in the head baseline the clean dummy nodes run, and
  # they have their own moment to be stopped (SONDE=1, further down).
  if [ -n "$fault_type" ] && [ "$(count_dummy_nodes)" != "0" ]; then
    echo "        stopping the dummy nodes that survived the recording"
    stop_dummy_nodes
  fi

  # In the twin runs there is no dummy node to stop, and that is the point: the
  # target is a stack node that must stay exactly as it was. Instead we check
  # that nothing is left on it, because a quota on a cgroup or a qdisc on the
  # loopback would survive the run and falsify all those after it.
  if [ -n "$fault_type" ] && is_real_node "$fault_type"; then
    local leftovers
    leftovers="$(PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}" python3 -m "$DEGRADER_MOD" --ripristina-orfani 2>/dev/null)"
    if [ "$leftovers" = "[]" ] || [ -z "$leftovers" ]; then
      echo "        no leftovers from the degrader: the target is back as it was"
    else
      warn "the degrader had to clean up some leftovers after the run:"
      printf '%s\n' "$leftovers" | sed 's/^/        /'
    fi
  fi

  # The verdicts of the two remedies of this recording, for the INDEX: memory
  # (MEMORY_VERDICT, remedy P5) and motion (MOTION_VERDICT, remedy P4).
  # They are closed here, with the collector stopped, so the memory tsv also
  # covers the final flush.
  close_memory_guard "$run_dir" "$fault_type"
  check_run_streams "$run_dir"
  MOTION_VERDICT="$(run_motion_verdict "$run_dir/movimento_inizio.json" "$run_dir/movimento_fine.json")"
  case "$MOTION_VERDICT" in
    no) echo "   ${RED}${BLD}THE ROBOT DID NOT MOVE${NC} in at least one motion witness measurement: look at $run_dir/movimento_*.json (emergency stop?)" ;;
    \?) warn "motion witness failed in one measurement (error of the motion witness, not of the robot): $run_dir/movimento_*.log" ;;
    si) echo "        motion witness: the robot moved ($(motion_witness_verdict "$run_dir/movimento_inizio.json") at the start, $(motion_witness_verdict "$run_dir/movimento_fine.json") at the end)" ;;
  esac
  return "$rc_inj"
}
MOTION_VERDICT="-"

# Reads from session_info.json how many windows came out. In disk mode the
# cb_* columns are empty until the post-processing: here we only care that the
# recording is there.
windows_of() {
  python3 - "$1" <<'PYEOF' 2>/dev/null || echo "?"
import json, sys, glob
from pathlib import Path
p = sorted(glob.glob(str(Path(sys.argv[1]) / "traces" / "session_*" / "session_info.json")))
if not p:
    print("?"); raise SystemExit
d = json.loads(Path(p[-1]).read_text())
# The right key is total_windows_flushed. The other two do not exist and the
# column of the block printed "?" on every row.
print(d.get("total_windows_flushed")
      or d.get("windows_written") or d.get("total_windows") or "?")
PYEOF
}

BLOCK_START="$(date +%s)"
N_CONTAMINATED=0
# From here every exit (die, exit, end of the INT trap) goes through
# stop_everything, which is idempotent: dummy nodes, motion witness, guard, background,
# collector, creation session. It is removed once the block is finished, after the
# creation session is closed (the shutdown and creation session functions are defined above, the
# trap goes AFTER them).
trap 'stop_everything' EXIT

# ── THE CREATION SESSION (remedy P2), before the head baseline ──
# The creation session is opened, the stack is restarted inside it, we wait for
# the nodes to come back, let them settle, redo the cgroup delegation. All of
# it BEFORE the baseline: the nodes the baseline measures must be those born
# inside the creation session, with their rcl_node_init recorded. With --dry-run and
# --list we never get here.
# ── THE TRACE MUST SURVIVE THE SATURATION ──
# With the machine at 85% the lttng daemons compete with the load and the
# consumer can discard events. In the blocks that contain a satura_* type
# sessiond and consumerd go to nice -5 BEFORE the creation session, so for all the
# recordings of the block, baseline included: the block stays comparable with
# itself. The consumerd born later inherit the nice from the sessiond.
for t in $TYPES_OK; do
  if is_saturation "$t"; then
    pids_lttng="$(pgrep -x lttng-sessiond; pgrep -x lttng-consumerd)"
    if [ -n "$pids_lttng" ] && sudo -n renice -n -5 -p $pids_lttng >/dev/null 2>&1; then
      ok "lttng at nice -5 for the saturation: pid $(echo $pids_lttng)"
    else
      warn "lttng NOT moved to nice -5 (sudo or processes missing): under saturation the trace can lose events"
    fi
    break
  fi
done

if [ "$PILA_NELLA_TRACCIA" = "1" ]; then
  echo
  say "creation session: the stack inside the trace"
  open_creation_session
  restart_stack_in_creation_session
  # The graph caches are from before the restart: they are emptied, so
  # whoever reads them again (node_exists, topic_exists) sees the new nodes.
  NODES_CACHE=""; TOPICS_CACHE=""
fi
start_bridle

if [ "$DO_BASELINE" = "1" ]; then
  echo
  say "head baseline of the block (${BASELINE_MIN} min)"
  BDIR="$BLOCK_DIR/00_baseline"

  # ── ONE BLOCK, FOUR POWER-ONS, A SINGLE 00_baseline FOLDER ──
  # (adversarial check.)
  #
  # a block no longer fits in a single power-on and is recorded in
  # three invocations;, with the four overt faults, in FOUR. All
  # four write into $OUT_BASE/blocco$BLOCCO, and each records its own head
  # baseline, which it really needs: with SONDE=1 that is where the clean
  # dummy nodes are baptised, and the dummy nodes die with the container.
  # The folder name however is fixed, and build_dataset.py (FROZEN) looks for
  # it by exact name: blocco/"00_baseline". So it cannot be renamed, and the
  # four baselines end up in the same folder.
  #
  # The TRACES are not lost, because the collector creates a subfolder
  # traces/session_<date> for every recording, and build_dataset reads
  # traces/*/aggregated_000.csv, that is it concatenates them. What was lost,
  # in silence, were the side files: provenance_pre.json (from which
  # build_dataset derives the POWER-ON of the fold), graph.json,
  # coabitazione.json (the outcome of the sentinel), collector.log and the
  # background logs. Every power-on overwrote those of the previous one, and at
  # the end only those of the fourth remained.
  #
  # The layout is not changed here, it is bound by the frozen code: what would
  # be overwritten is put aside, with a prefix that does NOT match the patterns
  # of SIDECAR_V2 (graph*.json and the like), so the dataset keeps taking the
  # side files of the right recording and the disk keeps the history of all
  # four. And it is said out loud, because the baseline of this block will be
  # the union of several power-ons and whoever reads the manifest must know.
  if [ -d "$BDIR" ]; then
    N_PREVIOUS_SESSIONS="$(ls -1d "$BDIR"/traces/session_* 2>/dev/null | wc -l | tr -d ' ')"
    warn "$BDIR already holds the baseline of ${N_PREVIOUS_SESSIONS} power-on(s) of this block: the 00_baseline of block $BLOCK_NUMBER will be the UNION of all of them (build_dataset concatenates traces/*/aggregated_000.csv). Write it in NOTE.md"
    for f in provenance_pre.json graph.json collector.log activity.json \
             orchestrator.log coabitazione.json node_pid_map.json; do
      [ -f "$BDIR/$f" ] && mv "$BDIR/$f" "$BDIR/accensione${N_PREVIOUS_SESSIONS}_$f"
    done
    echo "        the side files of the previous power-on were put aside as accensione${N_PREVIOUS_SESSIONS}_*"
  fi

  T0="$(date -Iseconds)"
  record "" $(( BASELINE_MIN * 60 )) "$BDIR"
  # The baseline too can be contaminated by memory (in block 23 statsdcc was
  # already at 13 GB in the second run): the outcome says so.
  OUTCOME_BASE="ok"
  [ "$MEMORY_VERDICT" = "contaminata" ] && { OUTCOME_BASE="contaminata"; N_CONTAMINATED=$(( N_CONTAMINATED + 1 )); }
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "00" "baseline" "$T0" "$(( BASELINE_MIN * 60 ))" "$(windows_of "$BDIR")" \
    "$OUTCOME_BASE" "${BDIR#$BLOCK_DIR/}" "$MOTION_VERDICT" >> "$INDEX_TSV"
  ok "baseline recorded"

  # The clean dummy nodes must be stopped HERE, as soon as the baseline is safe and
  # before the first injection creates a node with the same name. Until now a
  # person did it by watching the log: on the robot that means staying in
  # front of the terminal for fifteen minutes, and if the moment is wrong the
  # reference and the injection overlap, which makes the whole block useless.
  #
  # SONDE=1 does it by itself. Outside this point there is no right instant:
  # before, the baseline does not contain the dummy nodes, after, the injection
  # duplicates them.
  if [ "${SONDE:-0}" = "1" ]; then
    # pgrep -c prints 0 AND EXITS WITH CODE 1 when it finds nothing, so with
    # "|| echo 0" the variable becomes "0\n0", which is not equal to "0" and
    # triggers the warning on a healthy block. It happened on block 5 of the
    # robot: the dummy nodes were off and the message said the
    # opposite, halfway through two hours of recording. The count must be
    # taken without a fallback and cleaned of any multiple lines.
    #
    # The pattern has the trailing space on purpose: the dummy nodes rename their
    # own process (corr_probe, corr_link_sink, ...), so a search by NAME no
    # longer finds them. In the command line the path of the binary is still
    # there.
    n_before="$(count_dummy_nodes)"
    stop_dummy_nodes
    n_after="$(count_dummy_nodes)"
    if [ "$n_after" = "0" ]; then
      ok "dummy nodes off: ${n_before} processes stopped after the baseline"
    else
      warn "$n_after prober processes remain: the first injection will"
      warn "  overlap with a dummy node of the same name. Stop them by hand."
    fi
  fi
fi

i=0
for t in $TYPES_OK; do
  i=$((i+1))
  RDIR="$(printf '%s/%02d_%s' "$BLOCK_DIR" "$i" "$t")"
  echo
  say "run $i/$(echo "$TYPES_OK" | wc -w): $t"
  T0="$(date -Iseconds)"; TS0="$(date +%s)"
  record "$t" $(( PRE_MIN * 60 )) "$RDIR"; RC_RUN=$?
  # For the fake recording the right outcome is rc=3 (the degrader declares
  # it did not bite because it did not even try): calling it
  # "iniezione_fallita" in the INDEX would count a problem that is not there,
  # and archive_block.sh counts precisely that column.
  RC_ATTESO="$(expected_rc_of "$t")"; RC_ATTESO="${RC_ATTESO:-0}"
  if [ "$RC_RUN" = "0" ]; then
    OUTCOME="ok"
  elif is_fake "$t" && [ "$RC_RUN" = "3" ]; then
    OUTCOME="finta_ok"
  elif [ "$RC_RUN" = "$RC_ATTESO" ] && [ "$RC_ATTESO" != "0" ]; then
    # Negative outcome DECLARED BEFOREHAND in the yaml: it is a prediction
    # coming true, not a failure of the campaign.
    OUTCOME="atteso_ok"
  else
    OUTCOME="iniezione_fallita"
  fi
  # The memory contamination (remedy P5) takes the place of a good outcome:
  # the run stays recorded, but whoever reads the INDEX must see that the
  # machine was not the usual one. A failed injection stays such, the memory
  # detail is in memoria.json next to the run anyway.
  # The stop by the saturation guardian shows in the INDEX: the run exceeded a
  # hard ceiling, and whoever reads it must know before using it.
  [ -f "$RDIR/guardiano.arresto" ] && OUTCOME="arresto_sicurezza"
  if [ "$MEMORY_VERDICT" = "contaminata" ]; then
    case "$OUTCOME" in ok|finta_ok|atteso_ok) OUTCOME="contaminata" ;; esac
    N_CONTAMINATED=$(( N_CONTAMINATED + 1 ))
  fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$(printf '%02d' "$i")" "$t" "$T0" "$(( $(date +%s) - TS0 ))" \
    "$(windows_of "$RDIR")" "$OUTCOME" "${RDIR#$BLOCK_DIR/}" "$MOTION_VERDICT" >> "$INDEX_TSV"
  case "$OUTCOME" in
    ok)       ok "run $t completed" ;;
    finta_ok) ok "run $t completed (negative control: no injection, and that is how it must be)" ;;
    contaminata) warn "run $t recorded but CONTAMINATED by memory (injection rc $RC_RUN): see memoria.json" ;;
    *)        warn "run $t: $OUTCOME" ;;
  esac

  if [ "$i" -lt "$(echo "$TYPES_OK" | wc -w)" ]; then
    echo "        pause ${PAUSA_S}s"
    pause_for "$PAUSA_S"
  fi
done

trap - INT TERM
echo
say "block $BLOCK_NUMBER finished in $(( ($(date +%s) - BLOCK_START) / 60 )) minutes"
echo
# column is missing in the simulation container (the table
# disappeared in silence): without it, the INDEX is printed as it is.
{ column -t -s$'\t' "$INDEX_TSV" 2>/dev/null || cat "$INDEX_TSV"; } | sed 's/^/   /'
echo

# The three remedies in the summary: the creation session is closed HERE, with
# the block finished (it is the last thing that records), and its line says
# where it is and how many events it has; the runs contaminated by memory and
# those in which the robot did not move must be counted out loud, because the
# INDEX marks them but nobody rereads it before the transfer.
# The bridle covers "the whole block": the last run is over, it is stopped
# here (on the normal path stop_everything is not called; on the evening of
# the 18th, block 94, it stayed alive with the block finished).
stop_bridle
if [ "$PILA_NELLA_TRACCIA" = "1" ]; then
  echo "   pila_nella_traccia: si (riavvio.json in $BLOCK_DIR/ponte)"
  close_creation_session
else
  echo "   pila_nella_traccia: no"
fi
# The block is finished and everything is already stopped by the normal path:
# the exit must no longer go through stop_everything (which would have nothing
# to do here but would print its shutdown lines at the end of the summary).
trap - EXIT
if [ "$GUARDIA_MEMORIA" = "1" ]; then
  if [ "$N_CONTAMINATED" -gt 0 ]; then
    echo "   ${RED}${BLD}memory: $N_CONTAMINATED recordings CONTAMINATED${NC} (thresholds: below ${MEM_MIN_MB} MB available or above ${RSS_MAX_MB} MB of rss). They must be noted in REGISTRO_RACCOLTA.md"
  else
    ok "memory: no contaminated recording"
  fi
fi
if [ "$TESTIMONE" = "1" ]; then
  N_STILL="$(awk -F'\t' '!/^#/ && NR>1 && $NF=="no"' "$INDEX_TSV" 2>/dev/null | wc -l)"
  if [ "${N_STILL:-0}" -gt 0 ]; then
    echo "   ${RED}${BLD}motion: in $N_STILL recordings the robot did NOT move${NC} (movimento column of the INDEX): emergency stop? They must be noted in REGISTRO_RACCOLTA.md"
  else
    ok "motion: the motion witness saw the robot move in every measured recording"
  fi
fi
echo

# COHABITATION SENTINEL, arm B. No post-processing is needed
# here: the machine columns (global_cpu_pct, global_ram_pct, load_avg_1m) and
# the RSS of the nodes are written by psutil DURING the recording, so the
# judgement can be given at once, on the laptop, before the transfer. It serves
# to know it now, while a run can still be redone, not two days later.
#
# It is not fatal and throws nothing away: if a run is cohabited it is marked,
# the verdict ends up in coabitazione.json next to the run and travels with the
# archive. archive_block.sh reads it again and writes it in NOTE.md.
if [ "${SALTA_SENTINELLA:-0}" != "1" ] && [ -f "$SCRIPT_DIR/cohabitation_sentinel.py" ]; then
  python3 "$SCRIPT_DIR/cohabitation_sentinel.py" --verifica "$BLOCK_DIR" --silenzioso
  case "$?" in
    0) ok "sentinel: no cohabited run" ;;
    1) warn "sentinel: there is a SUSPECT run, look at coabitazione.json" ;;
    2) warn "sentinel: there is a run COHABITED by exogenous load on the laptop."
       warn "  Do not throw it away: it is marked. If you can, redo it on a quiet machine." ;;
    # 4 = CONTAMINATA, the new verdict (remedy P5a, in the sentinel):
    # machine RAM above 80 per cent in a window or a stack process above 5 GB.
    # It is the same failure the memory guard above has already marked live:
    # here it is confirmed from the CSVs.
    4) warn "sentinel: there is a CONTAMINATED run (machine RAM or a stack process beyond threshold): the INDEX already says so, coabitazione.json confirms it" ;;
    *) warn "sentinel: could not judge (unreadable or missing data)" ;;
  esac
  echo
fi

echo "   raw trace: $(du -sh "$BLOCK_DIR" 2>/dev/null | cut -f1)"
echo
echo "   There is nothing to analyse here. Bring $BLOCK_DIR to the server and run,"
echo "   for every run:"
if [ "$PILA_NELLA_TRACCIA" = "1" ]; then
  echo "     PYTHONPATH=<collector>/src python3 -m ros2_collector.postprocess <run>/traces/session_* --ponte $BLOCK_DIR/ponte/ctf"
  echo "   (--ponte: the postprocess consumes FIRST the initialisation events of the creation session, THEN the run)"
else
  echo "     PYTHONPATH=<collector>/src python3 -m ros2_collector.postprocess <run>/traces/session_*"
fi
