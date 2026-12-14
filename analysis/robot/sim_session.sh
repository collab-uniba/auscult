#!/usr/bin/env bash
# sim_session.sh: the simulation split into sittings, like the robot.
#
# ##############################################################
# # WHY SITTINGS                                               #
# ##############################################################
# On the robot the eleven hours are not done in a row: they are done in
# sittings that do not exceed 2h48, each on a different power-on. The ceiling
# comes from a measurement, not from generic caution: on session A, 163
# continuous minutes, the CPU frequency went down from 3.80 to 3.60 GHz and
# then settled. Beyond 163 minutes there is no data at all.
#
# The simulation must have the same shape, because the comparison between the
# two environments is worth something as a result only if both sides are built
# the same way. If on the robot every condition sits on its own power-on and
# in simulation they all sit in a row on a single one, the effect of the
# power-on stays confounded with the rest on one side and isolated on the
# other, and the two columns can no longer be put side by side.
#
# ##############################################################
# # THE FIVE SITTINGS                                          #
# ##############################################################
#   1  reference D with the dummy nodes + block of the six new anomalies
#      plus the TWO real-node twins                     ~6h 30
#   2  battery: ramp_fast + ramp_short                                2h 42
#   3  battery: ramp_slow                                             2h 40
#   4  battery: mem_leak                                              1h 40
#   5  battery: control                                               1h 40
#
# Sitting 1 grew with the anti-oracle protocol: dummy node warm-up
# 400 s + jitter 0-200 s, corr degradations of 300 s, block baseline of 15 min
# for the baptism of the dummy nodes. In the worst case the block alone lasts ~165
# min; with the 45-minute reference it reaches ~3h 30, above the 2h 48 ceiling
# of the robot shape. The proposed countermeasure (splitting the corr over two
# blocks) is in the RUNBOOK, protocol section it is not decided
# here in silence.
#
# ── AND IT GROWS AGAIN WITH THE ANTI-POSITION PROTOCOL ─────────
# Tail, wait and degradation length are drawn (see run_block.sh and the
# targets yaml): the average recording of a corr goes from ~19.6 to ~36
# minutes and that of the creep to ~51. A whole block of 6 types plus the
# baseline reaches about 4 hours, that is an hour and a half above the 2h 48
# ceiling, and the RUNBOOK countermeasure is not optional: the six corr
# must be split over TWO sittings, for example
#
#     TIPI="callback_correlation corr_publish_ratio corr_cpu_per_message"
#     TIPI="corr_thread_leak corr_broken_link cpu_creep"
#
# Whoever splits must ALTERNATE which types sit in which half from one block
# to the next: if the first three always sit in the first power-on and the
# other three always in the second, type and power-on are confounded again,
# which is exactly what the block design exists to avoid.
#
# If machine time is not enough: MODO_POSIZIONE=economico randomises only the
# tail, which is the part worth almost everything (measured: the stopwatch
# goes down from 0.7235 to 0.3162 with the tail alone). The average recording
# stays under 27 minutes and a whole block fits in about 3 hours.
#
# WARNING, the split in two above is SUPERSEDED by the twin arms (section right
# below): the second half as written would leave corr_broken_link without its
# twin and the preflight would reject it. The good split is in three, and it
# is further down in this same comment.
#
# ── AND IT GROWS AGAIN WITH THE TWIN ARMS ───────────────────────
# To the seven recordings of a block (baseline, five correlation breaks on the
# dummy nodes, one slow degradation on the dummy node) we add TWO on a REAL node of the
# stack, /move_group, with the same protocol and the SAME THREE DRAWS as the
# dummy node they are paired with:
#
#     corr_link_nodo_vero   twin of corr_broken_link
#     creep_nodo_vero       twin of cpu_creep
#
# It serves to answer the fair objection that the sick one is always one of
# our dummy nodes. The measurement is not "we also did a real node": it is the
# PAIRED DIFFERENCE between the two rows of every pair. Small gap, the work
# with the dummy nodes is justified backwards; large gap, we discovered something
# true. In both cases it is published, and that is why the machine time can be
# bought sight unseen.
#
# COST MEASURED, not estimated: 15 seeds passed through the real plan of
# run_block.sh --list, with PRE_MIN=4 POST_MIN=2 BASELINE_MIN=15 as below,
# baseline included. In brackets the minimum and the maximum seen.
#
#     mode         7 recordings        9 recordings        twins
#     fisso 153 min (150-158)   212 min (210-219)   +59 min
#     economico    189 min (173-202)   261 min (244-279)   +72 min
#     completo     250 min (217-303)   343 min (287-410)   +93 min
#
# On a campaign of 6 blocks, in mode completo: from 25h 00 to 34h 18, that is
# 9h 18 for the twelve twin recordings. In economico it is 7h 12.
#
# THE PAIR CANNOT BE SPLIT OVER TWO SITTINGS, and that is deliberate: the three
# draws are inherited from the run seed of the dummy node, which depends on the
# position in the TIPI list of THAT invocation. In two different invocations
# the numbers would differ and the two rows would differ in two things instead
# of one. The preflight rejects a twin without its dummy node (override:
# GEMELLE_SPAIATE=1, and then the paired comparison is not made).
#
# SPLITTING IN THREE, keeping every pair together. Measured on the same 15
# seeds:
#
#                                                   completo      economico
#     1a  callback_correlation corr_publish_ratio
#         corr_cpu_per_message                    119 (96-147)    91 (82-101)
#     1b  corr_thread_leak corr_broken_link
#         corr_link_nodo_vero                     117 (89-158)    92 (83-110)
#     1c  cpu_creep creep_nodo_vero               130 (97-178)   102 (93-116)
#
# MEASURED AGAIN ON 2000 SEEDS, and the fifteen seeds
# above were an optimistic sample: the average of the whole block is 366
# minutes instead of 343 and the tail reaches 502 instead of 410. How many
# times out of a hundred the sitting exceeds the ceiling, in mode completo: 1a
# 0.4%, 1b 1.6%, 1c 23.7%, the whole block 100% (and 100% also in economico
# and fisso, 270 and 218 minutes). In economico none of the three groups ever
# exceeds.
# The numbers of the 15 seeds above stay where they are: they are measured,
# and the comparison between the two samples is itself the warning.
#
# In completo 1a and 1b stay under the 2h48 ceiling on all 15 seeds, 1c does
# not: the creep tail is U(60,3000) and in the absolute worst case (wait 1500
# + degradation 1500 + tail 3000, twice) the sitting reaches 3h37. It is not
# decided here: either the excess is accepted and written in NOTE.md (beyond
# the 163 minutes of session A there is no data at all on the CPU frequency),
# or we switch to MODO_POSIZIONE=economico, where all three stay under two
# hours with the worst case seen at 116 minutes.
#
# Whoever splits must always ALTERNATE which types sit in which sitting from
# one block to the next, twins included.
#
# ── THE BLOCK HAS THIRTEEN RECORDINGS, AND THE GROUPS ARE FOUR ──
#
# To the nine of before the FOUR OVERT FAULTS on a real node are added
# (cpu_impulso_nodo_vero, cpu_gradino_nodo_vero, congelamento_nodo_vero,
# strozzatura_rete_nodo_vero). The reason is in the targets yaml, above the
# entry cpu_impulso_nodo_vero: Step is the only level whose job is the overt
# faults, and without these its only result would stay on the July data, which
# the anti-oracle verifier rejects.
#
# Measured on 2000 seeds with the real arithmetic of run_block.sh, mode
# completo, ceiling 168 minutes:
#
#     whole block, 13 recordings           495 min (353-658)   always exceeds
#     1a  three corr                       126 (80-173)          0.4%
#     1b  thrleak + broken_link pair       127 (71-187)          1.7%
#     1c  creep pair                       144 (74-212)         23.9%
#     1d  the four overt faults            145 (93-198)          7.0%
#
# With these four groups NONE exceeds in 73.2% of the seeds, and when one
# exceeds the remedy is free: `run_block.sh <n> --tetto` is a pure computation,
# try another SEME_POSIZIONE until it gives 0 on all four groups. The culprit
# is almost always 1c, which is a pair and cannot be split.
#
# The other distributions tried, and why not:
#     overt faults spread over the first two (THREE groups)   8.4% of the seeds without exceeding
#     overt faults split two and two (FOUR groups)           51.5%
#     five groups                                            75.8%, but it costs 1.6 hours
#                                                            more per campaign and buys
#                                                            2.6 points, because the
#                                                            culprit stays 1c
#
# The four overt faults, unlike the twins, CAN be moved from one group to
# another: they are not paired with anything. They sit together because they
# are the four shortest recordings of the block and four short ones make a
# comfortable power-on.
#
# Cost of the campaign of 6 blocks, mode completo: 54.1 hours against the 39.7
# of the block of nine. In economico 40.4 against 30.1.
#
# ── THE CEILING IS NOT JUST ADVICE ─────────────────────────
# run_block.sh computes the length of the sitting on the real plan, before
# recording, and REFUSES to start if it exceeds 2h48: case 1c above, which on
# the 15 seeds reaches 3h37 in the worst case, is stopped instead of
# discovered at the end of the sitting. It prints the remedies itself (another
# seed, splitting, mode economico, or SFORA_TETTO=1 declared in NOTE.md).
#
# Sitting 1 records the reference D (45 min) and the block on the SAME
# power-on, so the ceiling applies to the sum: this file passes
# MINUTI_GIA_SPESI=45 to run_block.sh, which by itself could not know it. With
# SALTA_RIFERIMENTO=1 they are zero. Practical consequence, and it must be
# faced: about 120 minutes are left for the block, that is less than two creep
# recordings cost in mode completo. The reference and group 1c want two
# different power-ons.
#
# Between one sitting and the next: take the block away, delete it from the
# laptop, restart the container. The restart is not pedantry, it is what makes
# the next sitting a different power-on.
#
# Sitting 5 is the control one, without any fault, and it is never cut: without
# a clean run of the same length, a method that alarms on the creep but also
# alarms on the clean run has detected nothing.
#
# Usage:
#   bash robot/sim_session.sh 1 14   # sitting 1, block number 14
#   bash robot/sim_session.sh 2      # sitting 2
#   bash robot/sim_session.sh        # only lists

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$SCRIPT_DIR/machine_env.sh"
REPO_DIR="${REPO_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
export REPO_DIR
export COLLECTOR_DIR="${COLLECTOR_DIR:-$(cd "$REPO_DIR/.." && pwd)/collector}"

BLD=$'\033[1m'; GRN=$'\033[0;32m'; YEL=$'\033[0;33m'; RED=$'\033[0;31m'; NC=$'\033[0m'
say()  { echo; echo "${BLD}== $*${NC}"; }
ok()   { echo "   ${GRN}ok${NC}   $*"; }
warn() { echo "   ${YEL}!${NC}    $*"; }
die()  { echo "   ${RED}STOP${NC} $*"; exit 1; }

SEDUTA="${1:-}"
BLOCCO="${2:-14}"

if [ -z "$SEDUTA" ]; then
  cat <<'FINE'

  The sittings of the simulation, one per power-on of the container:

    1   reference D + block of NINE recordings (six dummy nodes
        plus the two real-node twins)                         ~6h 30   ~52 GB
    2   battery: ramp_fast + ramp_short                          2h 42   ~16 GB
    3   battery: ramp_slow                                       2h 40   ~16 GB
    4   battery: mem_leak                                        1h 40   ~10 GB
    5   battery: control                                         1h 40   ~10 GB

  Sitting 1 grew three times: anti-oracle protocol of 12/8, anti-position
  protocol of 16/8 (tail, wait and length drawn) and twin arms of 16/8 (two
  more recordings on a real node of the stack). It does not fit in a single
  power-on: it must be split in three, keeping every twin pair in the SAME
  invocation. The groups and their measured times are in the comment at the
  head of this file.

    TIPI="callback_correlation corr_publish_ratio corr_cpu_per_message"
    TIPI="corr_thread_leak corr_broken_link corr_link_nodo_vero"
    TIPI="cpu_creep creep_nodo_vero"
    TIPI="cpu_impulso_nodo_vero cpu_gradino_nodo_vero congelamento_nodo_vero strozzatura_rete_nodo_vero"

  Since 17/8 sitting 1 ASKS FOR THE CEILING BEFORE switching on the dummy nodes and
  before recording the reference D: if the drawn plan exceeds 2h48 it stops
  there, without having spent anything of the power-on. With the whole block
  it always exceeds, so the TIPI lists above are not advice, they are the way
  to use it.

  Between one and the next: take the block away, delete it, restart the container.

  Before starting, the preflight watches the machine for 60 s with the
  cohabitation sentinel and stops if the laptop is busy with something else
  (blocks 19 and 20 of 14/8: exogenous load INSIDE the recording).
  Variables:
    SENTINELLA_S=120     how long to watch the machine (default 60 s)
    SENTINELLA=avvisa    prints the verdict and starts anyway
    SALTA_SENTINELLA=1   skips the check altogether, only in an emergency
                         (the recording is born marked: write it in NOTE.md)

FINE
  exit 0
fi

cd "$REPO_DIR" || die "REPO_DIR does not exist: $REPO_DIR"

# Post-processing is not done here. Decoding the trace on the laptop while
# Gazebo runs steals hours from the collection; the server does it on 27
# processes.
export POSTPROCESS=0

# ── Common checks ──
say "checks"

BIN=""
if command -v ros2 >/dev/null 2>&1; then
  P="$(ros2 pkg prefix degrading_node_cpp 2>/dev/null)"
  [ -n "$P" ] && BIN="$P/lib/degrading_node_cpp/degrading_node"
fi
[ -n "$BIN" ] && [ -x "$BIN" ] || die "degrading_node not found"

# rc=2 in the C++ always and only means 'unknown mode', that is an old binary.
# block 12 lost a run to it: 'ros2 pkg prefix' resolved to
# inj_ws while the new build was in anomaly_ws.
if "$BIN" --mode corr --baseline-s 0 --degrade-s 0 >/dev/null 2>&1; then
  ok "binary up to date: $BIN"
else
  die "$BIN does not know the corr mode: rebuild in anomaly_ws and copy again into inj_ws"
fi

# Anti-oracle protocol: the dummy node must SURVIVE the end of the
# degradation (--post-s), otherwise its death coincides with the end of the
# label and the mere disappearance of its columns is a perfect detector. An
# old binary ignores the option in silence: it must be rejected here, not
# discovered by check_protocol.py with the data already collected.
if "$BIN" --help 2>/dev/null | grep -q -- '--post-s'; then
  ok "binary with --post-s: the dummy nodes will survive the degradation"
else
  die "$BIN does not know --post-s: rebuild degrading_node_cpp (anti-oracle protocol)"
fi

# The dress rehearsal exists to test schema 2 of the collector: with honest
# mode off the CSVs would come out in the old format and the sitting would
# prove nothing new. Here it is an error, not a warning.
if awk '/^onesta:/{f=1;next} f&&/^[^[:space:]]/{f=0} f&&/enabled:[[:space:]]*true/{ok=1} END{exit !ok}' \
      "$COLLECTOR_DIR/config.yaml"; then
  ok "honest mode on: CSVs in schema 2, graph.json active"
else
  die "honest mode OFF: set onesta.enabled: true in $COLLECTOR_DIR/config.yaml"
fi

# After every restart of the container the LTTng daemon is not there.
# run_block.sh checks it, but run_session.sh and the battery do not: on
# sitting 2 started without it, and reference, ramp_fast and
# ramp_short came out FALLITA in a few seconds. The check is here because the
# sitting always starts right after a restart, which is exactly the moment it
# is missing.
if ! pgrep -x lttng-sessiond >/dev/null 2>&1; then
  warn "lttng-sessiond not running, starting it"
  lttng-sessiond --daemonize >/dev/null 2>&1
  sleep 3
  pgrep -x lttng-sessiond >/dev/null 2>&1 || die "cannot start lttng-sessiond: without it, every recording comes out empty"
fi

# During collection the collector must ONLY record (POSTPROCESS=0): in live
# mode it decodes during the sitting, steals CPU, and without bt2 on the laptop
# the callback channel comes out DEAD with the trace spooled by the relayd
# until /tmp is full (it happened: the whole of block 15 thrown away,
# /tmp full at runs 5 and 6). Here it is a fatal error, not a warning.
grep -qE "^capture_mode:[[:space:]]*disk" "$COLLECTOR_DIR/config.yaml" \
  || die "capture_mode is not 'disk' in the collector config: set capture_mode: disk in $COLLECTOR_DIR/config.yaml (during collection we only record)"

# An ORPHAN relayd (survivor of the crash of a previous collector) holds port
# 5344 and jams the first 'lttng create --live' of the sitting, even with a
# freshly born sessiond: measured at the second attempt of block 15.
# Here no collector must be running yet, so a live relayd is necessarily a
# ghost: it is simply removed.
if pgrep -x lttng-relayd >/dev/null 2>&1; then
  warn "orphan lttng-relayd found: removing it (ghost of a previous crash)"
  pkill -9 -x lttng-relayd 2>/dev/null; sleep 1
  pgrep -x lttng-relayd >/dev/null 2>&1 && die "the orphan relayd does not die: restart the container"
fi

# The sessiond can be ALIVE but jammed (it stays that way after a kill -9 of a
# previous session: measured, 'lttng create --live' stuck beyond 30 s
# at the second attempt of block 15). A test create/destroy with a timeout
# unmasks it HERE, in ten seconds, instead of halfway through the sitting.
if timeout 10 lttng create preflight_$$ --snapshot >/dev/null 2>&1; then
  lttng destroy preflight_$$ >/dev/null 2>&1
  ok "lttng answers: test create/destroy ok"
else
  lttng destroy preflight_$$ >/dev/null 2>&1
  die "lttng does not answer the test create: jammed daemons. Remedy: pkill -9 lttng-sessiond lttng-relayd and relaunch, or restart the container"
fi
ok "lttng-sessiond running"

LIBERI="$(df -BG --output=avail "$REPO_DIR" | tail -1 | tr -dc '0-9')"
# Sitting 1 is TWO recordings, the 45-minute reference and the 107-minute
# block: about 5 GB plus 15. The first count asked for 18 and counted them as
# one, so the check passed, the reference took the disk and the
# block stopped right after with 2 GB free.
# the block of sitting 1 lasts ~165 min in the worst case (it was
# 107): at ~140 MB/min that makes ~23 GB of block plus ~5 of reference.
# sitting 1 also depends on the anti-position protocol: with mode
# completo the block goes from ~165 to ~250 minutes, that is from ~23 to ~35
# GB, plus the ~5 of the reference. run_block.sh then redoes the exact count on
# the drawn plan and stops by itself if it does not fit: this is the first
# filter.
#
# (twin arms) the recordings of the block are NINE and not seven,
# and the average length measured on the real seeds goes from 255 to 337
# minutes with mode completo (192 -> 259 economico, 166 -> 228 fisso). The
# thresholds below are the same as before multiplied by that ratio, that is
# they stay calibrated on the prudent 140 MB/min this file has always used.
# The REAL rate measured in simulation is 92-98 MB/min with 20 nodes in the
# graph, so the real need is about 35 GB and the rest is declared margin: if
# the laptop is tight, the lever is MODO_POSIZIONE=economico, not lowering
# these numbers.
#
# The MODE is not decided by this file: a "${MODO_POSIZIONE:-completo}" here
# would be the fourth default of the chain after those of the injector, of
# run_block.sh and of the verifier, four copies of the same choice, and the day
# one changes and the others do not, the disk is estimated for one protocol and
# recording happens with another. The declaration is one and it sits in the
# targets yaml
# (protocollo_posizione.modo_predefinito), which is also the file holding the
# intervals of the three draws.
#
# THE THREE CASES ARE KEPT APART, as in run_block.sh and in the injector
# (fix from the adversarial check). Before, a typo in the
# catalogue ended up here in the same branch as the missing key and became
# "completo" in silence: the disk estimate would have promised 61 GB for a
# recipe that run_block would then have refused to use, and the file that
# declares the protocol would have been read in two different ways by two
# scripts of the same sitting. A typo is an error of the catalogue and is
# stopped here.
MODO_STIMA="${MODO_POSIZIONE:-}"
if [ -z "$MODO_STIMA" ]; then
  MODO_STIMA="$(python3 - "${TARGETS:-$REPO_DIR/configs/faults/tiago_pro.yaml}" <<'PYEOF' 2>/dev/null || echo "?python3 could not read the catalogue (is the yaml module missing?)"
import sys, yaml
try:
    d = yaml.safe_load(open(sys.argv[1])) or {}
except Exception as e:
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
)"
  case "$MODO_STIMA" in
    '!'*) die "protocollo_posizione.modo_predefinito is '${MODO_STIMA#!}' in the targets yaml, which is not one of the three modes (completo, economico, fisso). Fix the catalogue: run_block.sh would stop anyway, but after this sitting has already switched the dummy nodes on" ;;
    '?'*) die "the target catalogue cannot be read (${MODO_STIMA#?}): without it, the disk estimate and the collection mode would be two guesses" ;;
    '')   MODO_STIMA="completo"
          warn "the targets yaml does not declare protocollo_posizione.modo_predefinito: for the disk estimate the fallback 'completo' is used, the same as run_block.sh" ;;
  esac
fi
case "$SEDUTA" in
  1)     case "$MODO_STIMA" in
           completo)  SERVE=61 ;;
           economico) SERVE=48 ;;
           *)         SERVE=41 ;;
         esac ;;
  2|3)   SERVE=18 ;;
  *)     SERVE=12 ;;
esac
[ "${SALTA_RIFERIMENTO:-0}" = "1" ] && [ "$SEDUTA" = "1" ] && SERVE=$(( SERVE - 6 ))
# SERVE is calibrated on the WHOLE sitting 1 (nine recordings plus
# the reference). Since the block is split into groups with TIPI, a group of
# four recordings writes ~20 and this gate asks for 55. SPAZIO_MINIMO_GB
# overrides it explicitly, and it must be declared in NOTE.md. It is not a risk
# for the data: the EXACT check is in run_block.sh, which counts the real nodes
# of the graph, estimates the MB/min on them and demands the estimate plus
# 5 GB. This one is only the first filter.
if [ -n "${SPAZIO_MINIMO_GB:-}" ]; then
  warn "space: threshold overridden by hand, ${SPAZIO_MINIMO_GB}GB instead of ${SERVE}GB (DECLARE IT in NOTE.md). The exact check of run_block.sh stays active"
  SERVE="$SPAZIO_MINIMO_GB"
fi
[ "${LIBERI:-0}" -ge "$SERVE" ] || die "only ${LIBERI}GB free, ${SERVE} needed: take the previous block away"
ok "space: ${LIBERI}GB free"

# Leftovers of previous sittings: a degrading_node left on would falsify
# everything that comes after, and no check downstream would flag it.
if pgrep -f degrading_node >/dev/null 2>&1; then
  warn "there were degrading_node processes on, stopping them"
  pkill -f degrading_node; sleep 3
fi

# COHABITATION SENTINEL, arm A. Last check before starting, and it
# sits HERE, after the leftovers are stopped: a degrading_node still on would
# falsify the load measurement.
#
# Why it exists: the baselines of blocks 19 and 20 have sequential false alarms
# that are neither a node gone mad nor a flaw of the method, they are exogenous
# load on the LAPTOP during the recording (b19: from window 67, global CPU from
# 29 to 42%, RAM from 16.6 to 28%, load from 6.5 to 10.8, while the ROS nodes
# stay still; b20: the same signature inside the 52 calibration windows).
#
# Mind what it does NOT do: the gate only sees now. In block 19 the
# disturbance came eleven minutes AFTER the start, and there no preflight could
# have saved it: that half of the job is done by arm B, on the data, at the end
# of the block and in archive_block.sh.
if [ "${SALTA_SENTINELLA:-0}" = "1" ]; then
  warn "cohabitation sentinel SKIPPED (SALTA_SENTINELLA=1): the sitting is born"
  warn "  marked, write it in the block's NOTE.md"
elif [ ! -f "$SCRIPT_DIR/cohabitation_sentinel.py" ]; then
  # The file is new as and reaches the laptop by rsync: if it is
  # missing, 'python3 <missing file>' exits 2 and without this branch the
  # sitting would stop saying "the laptop is busy", which is the wrong
  # diagnosis. run_block.sh and archive_block.sh already have the same guard.
  die "$SCRIPT_DIR/cohabitation_sentinel.py is missing: copy it from the server next to this script (rsync of the robot folder), or start with SALTA_SENTINELLA=1 and write it in NOTE.md"
else
  SENT_ARG=""
  [ "${SENTINELLA:-}" = "avvisa" ] && SENT_ARG="--avvisa-e-basta"
  # argparse exits 2 on a wrong argument, and 2 is also the code for "busy
  # machine": without this check a mistyped SENTINELLA_S would be reported as a
  # busy laptop.
  case "${SENTINELLA_S:-60}" in
    ''|*[!0-9]*) die "SENTINELLA_S must be a number of seconds, not '${SENTINELLA_S:-}'" ;;
  esac
  python3 "$SCRIPT_DIR/cohabitation_sentinel.py" \
    --secondi "${SENTINELLA_S:-60}" $SENT_ARG
  SENT_RC=$?
  # 0 quiet, 2 busy, anything else = the sentinel did not measure (wrong
  # argument, broken python): it is not a verdict on the machine and must not
  # be reported as one.
  if [ "$SENT_RC" = "0" ]; then
    if [ -n "$SENT_ARG" ]; then
      warn "sentinel in warning mode (SENTINELLA=avvisa): starting anyway,"
      warn "  the real verdict is the one printed above"
    else
      ok "quiet machine: recording can start"
    fi
  elif [ "$SENT_RC" = "2" ]; then
    die "the laptop is busy: close what is not needed and relaunch. To start anyway: SENTINELLA=avvisa bash $0 $SEDUTA $BLOCCO, or SALTA_SENTINELLA=1 in an emergency"
  else
    die "the sentinel could not measure (exit $SENT_RC): it is not a verdict on the machine. Look at the error above, or start with SALTA_SENTINELLA=1 and write it in NOTE.md"
  fi
fi

start_dummy_nodes() {
  local D="$BIN --baseline-s 100000 --degrade-s 0 --heartbeat-hz 100"
  $D --mode corr       --node-name corr_probe    >/dev/null 2>&1 &
  $D --mode corr_pub   --node-name corr_pubratio >/dev/null 2>&1 &
  $D --mode corr_cpu   --node-name corr_cpumsg   >/dev/null 2>&1 &
  $D --mode corr_thr   --node-name corr_thrleak  >/dev/null 2>&1 &
  # corr_chain and its consumer as TWO separate processes, not a fork().
  # The dummy nodes are born before the collector opens the LTTng session, and in
  # those conditions the child of a fork() emits no event: verified on
  # on session D (sink with PID 1882, healthy psutil, zero events in
  # 22 GB of trace) and on the 00_baseline of block 12 (the sink does not
  # appear at all). The reference would have cb_count at zero for the sink, so
  # band [0, 0], and corr_broken_link would look visible to Step when it is not.
  $D --mode corr_chain --node-name corr_link --no-fork >/dev/null 2>&1 &
  $D --mode corr_sink  --node-name corr_link           >/dev/null 2>&1 &
  # The CREEP dummy node, baptised like the others (verdict (b) of
  # block 15: /creep_probe was ABSENT from every reference, so P1 and P2 on the
  # creep had no band to stay inside of). Clean dummy node = --degrade-s 0 (the node
  # exists and never degrades, see degrading_node.cpp): in ramp mode the
  # baseline is the load that oscillates between base_min and base_max,
  # identical to the real run before the onset. It does NOT use $D: the real
  # creep run runs at the default heartbeat (5 Hz, the injector does not pass
  # --heartbeat-hz for cpu_creep), and the reference dummy node must be identical.
  # Base 5-25% and period 20 s as in the targets yaml (base_min, base_max,
  # base_period_s of cpu_creep).
  $BIN --mode ramp --node-name creep_probe --baseline-s 100000 --degrade-s 0 \
       --ramp-base-min 5 --ramp-base-max 25 --corr-period-s 20 >/dev/null 2>&1 &
  sleep 15
  # Seven: the six of before (corr_chain makes two, and the consumer is the
  # head of the arc that corr_broken_link must break) plus creep_probe.
  local n
  n="$(ros2 node list 2>/dev/null | grep -cE '^/(corr_|creep_probe)')"
  if [ "$n" = "7" ]; then
    ok "seven dummy node nodes visible (six corr + creep_probe)"
  else
    warn "seen $n dummy node nodes instead of 7: corr_broken_link or cpu_creep might come out without a reference"
  fi
}

case "$SEDUTA" in

  1)
    say "sitting 1: reference D with the dummy nodes, then block $BLOCCO"

    # The two real-node twins sit RIGHT AFTER the dummy node they are paired with
    #. Adjacent and not at the end: the two rows of a pair must
    # see the machine in the most similar state possible, and half an hour
    # apart is less than two hours. In the same invocation, then, it is not a
    # preference but an obligation: the run seed from which the twin inherits
    # the three draws depends on the position in the list below.
    #
    # ${TIPI:-...} AND NOT A PLAIN ASSIGNMENT (adversarial check).
    # The whole list was written here over the environment variable, so the
    # TIPI passed by whoever launches was thrown away in silence: the remedy
    # written in the usage screen ("split it in three", with the three
    # TIPI="..." to copy) could never work. With the ceiling refusal it becomes
    # blocking, because the whole block exceeds in 100% of the seeds and
    # without this line sitting 1 can no longer run at all. Whoever passes TIPI
    # takes the responsibility of keeping the twin pairs together: the
    # preflight of run_block.sh rejects a twin without its dummy node, so the error
    # does not get through anyway.
    export TIPI="${TIPI:-callback_correlation corr_publish_ratio corr_cpu_per_message corr_thread_leak corr_broken_link corr_link_nodo_vero cpu_creep creep_nodo_vero cpu_impulso_nodo_vero cpu_gradino_nodo_vero congelamento_nodo_vero strozzatura_rete_nodo_vero}"

    MINUTI_SPESI_QUI=45
    [ "${SALTA_RIFERIMENTO:-0}" = "1" ] && MINUTI_SPESI_QUI=0

    # ── THE CEILING IS ASKED HERE, BEFORE SWITCHING ANYTHING ON ──
    # (fix from the adversarial check.)
    #
    # run_block.sh refuses a sitting that exceeds, but it does so when its turn
    # comes, and at that point the 45 minutes of the reference D are already on
    # this power-on. With the TIPI list above the refusal is not bad luck, it
    # is the rule: the block of nine recordings exceeds the ceiling in 100% of
    # the seeds in all three modes (366 minutes on average in completo against
    # 168), so `sim_session.sh 1` as it is would spend three quarters of an
    # hour of power-on and then stop. The refusal must come before recording,
    # not halfway.
    #
    # `run_block.sh --tetto` is a pure computation (it does not start the
    # collector, does not touch ROS, does not create folders) and answers with
    # an exit code: 0 fits, 3 exceeds. --list stays what it was, for whoever
    # reads.
    #
    # THE SEED MUST BE FIXED FIRST, otherwise question and answer talk about
    # two different sittings: without SEME_POSIZIONE every invocation of
    # run_block draws a new one, so the plan tested here and the one recorded
    # afterwards would not be the same three draws.
    if [ -z "${SEME_POSIZIONE:-}" ]; then
      SEME_POSIZIONE="$(od -An -N4 -tu4 /dev/urandom 2>/dev/null | tr -dc '0-9')"
      SEME_POSIZIONE="${SEME_POSIZIONE:-$$}"
      ok "position seed of the sitting: $SEME_POSIZIONE (drawn here, not by run_block, so the test and the recording are the same block)"
    fi
    export SEME_POSIZIONE
    # The same variables as the real call, SONDE=1 included: so the test is a
    # test of that very sitting and not of a similar one, and it also goes
    # through the baptism check (baseline under 13 minutes with the dummy nodes on).
    PRE_MIN=4 POST_MIN=2 BASELINE_MIN=15 SONDE=1 \
      MINUTI_GIA_SPESI="${MINUTI_GIA_SPESI:-$MINUTI_SPESI_QUI}" \
      bash robot/run_block.sh "$BLOCCO" --tetto 2>&1 | tail -30
    case "${PIPESTATUS[0]}" in
      0) ok "the sitting fits the ceiling: starting" ;;
      3) die "sitting 1 refused BEFORE recording (see the remedies above): with this TIPI list the block does not fit in one power-on, split it in three keeping the twin pairs together (TIPI=\"...\" bash $0 1 $BLOCCO), or change SEME_POSIZIONE, or SFORA_TETTO=1 and write it in NOTE.md. Nothing was recorded" ;;
      *) warn "the plan computation failed: carrying on, run_block will judge the ceiling when its turn comes" ;;
    esac

    start_dummy_nodes

    # The reference with the dummy nodes on is protocol P2: the band to compare the
    # marginals with when it comes from ANOTHER power-on. A node missing from
    # the reference has no band to stay inside of, and without the dummy nodes here
    # only P0 works, that is a third of the experiment.
    if [ "${SALTA_RIFERIMENTO:-0}" = "1" ]; then
      warn "reference skipped: you have already recorded it on this power-on"
    else
      bash robot/run_session.sh D 2>&1 | tail -25
    fi

    # SONDE=1: run_block.sh stops them as soon as the baseline is closed, which
    # is the only right instant. Before, the reference would not contain the
    # dummy nodes; after, the first injection would create a node with the same name
    # and the counts would mix.
    #
    # BASELINE_MIN=15, not 5: it is the BAPTISM of the dummy nodes. The d30_*
    # become valid after 30 windows and at least 45 valid observations are
    # needed in the reference, so every dummy node must live at least 75 windows
    # (12.5 min) inside the 00_baseline; 15 min = 90 windows. With 5 min the
    # reference had ZERO d30 observations for the dummy nodes. run_block.sh rejects
    # SONDE=1 with a baseline under 13 min anyway.
    # MODO_POSIZIONE and SEME_POSIZIONE pass through here untouched: the default
    # mode is declared by the targets yaml and read by run_block.sh, the seed if
    # missing is drawn and written into the block's piano_posizione.tsv.
    # POST_MIN stays 2 as a fallback, but with the anti-position protocol the
    # tail is decided by the draw, not by it.
    #
    # MINUTI_GIA_SPESI: the 2h48 ceiling applies to the POWER-ON,
    # and on this power-on the reference D has already recorded 45 minutes
    # before the block starts. run_block.sh cannot know it by itself, and
    # without this line it would check the ceiling on three quarters of the
    # real sitting, that is it would pass sittings that exceed. If the
    # reference was skipped the minutes already spent are zero.
    # MINUTI_SPESI_QUI was already computed above, because it was needed by the
    # ceiling test done before switching anything on: here the same number is
    # reused, not a second one.
    PRE_MIN=4 POST_MIN=2 BASELINE_MIN=15 SONDE=1 \
      MINUTI_GIA_SPESI="${MINUTI_GIA_SPESI:-$MINUTI_SPESI_QUI}" \
      bash robot/run_block.sh "$BLOCCO" 2>&1 | tail -60
    pkill -f degrading_node 2>/dev/null
    ;;

  2)
    # CON_RIFERIMENTO=1 puts at the head a session D with the CORRECTED dummy nodes,
    # that is with the consumer started as a process of its own instead of as
    # the child of a fork(). It serves to recover the P2 of corr_broken_link for
    # blocks 12 and 14, whose baselines have the sink at zero. Forty minutes,
    # and since the sitting starts anyway on a new power-on the reference is a
    # real P2 and not a second copy of P1.
    if [ "${CON_RIFERIMENTO:-0}" = "1" ]; then
      say "reference D with the corrected dummy nodes, before the battery"
      start_dummy_nodes
      bash robot/run_session.sh D 2>&1 | tail -25
      # The dummy nodes must be stopped BEFORE the battery: the creep measures the
      # CPU of a single node, and seven dummy nodes on (the corr at ~15% of a core
      # each, creep_probe between 5 and 25%) would shift the floor of the ramp.
      pkill -f degrading_node 2>/dev/null; sleep 3
      ok "dummy nodes off, the battery starts on a clean machine"
    fi

    say "sitting 2: ramp_fast and ramp_short"
    bash robot/run_creep_battery.sh ramp_fast  2>&1 | tail -20
    bash robot/run_creep_battery.sh ramp_short 2>&1 | tail -20
    ;;

  3) say "sitting 3: ramp_slow"
     bash robot/run_creep_battery.sh ramp_slow 2>&1 | tail -20 ;;

  4) say "sitting 4: mem_leak"
     bash robot/run_creep_battery.sh mem_leak 2>&1 | tail -20 ;;

  5) say "sitting 5: control, the run without a fault"
     bash robot/run_creep_battery.sh control 2>&1 | tail -20 ;;

  *) die "sitting '$SEDUTA' does not exist: they are 1..5" ;;
esac

say "sitting $SEDUTA finished"
if [ "$SEDUTA" = "1" ]; then
  echo "   REMEMBER: after building the dataset on the server, run the TWO"
  echo "   verifiers. Both must give PASS:"
  echo "     .venv/bin/python3 -m ros2_anomaly.data.check_protocol --dataset experiments/dataset"
  echo "     .venv/bin/python3 -m ros2_anomaly.data.check_fault_position  --dataset experiments/dataset"
  echo "   The second is new (16/8) and looks at WHERE the fault falls inside the"
  echo "   recording, not when it starts with respect to the power-on: on the"
  echo "   data collected before today it rejects, and that is right."
fi
cat <<FINE
   Now, in this order:

   1. take the data away
        cd $REPO_DIR/experiments/results
        rsync -avhz --compress-level=1 --partial --info=progress2 blocchi sessions ${SIM_COPY_HOST:-<user>@<host>}:blocchi_sim/

   2. check that they arrived, then delete them here
        ssh ${SIM_COPY_HOST:-<user>@<host>} "du -sh ~/blocchi_sim"
        rm -rf blocchi/* sessions/*

   3. restart the container, so the next sitting is another power-on
FINE
