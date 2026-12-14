#!/usr/bin/env bash
# run_creep_battery.sh: the battery of runs on the creep, that is the slow degradation.
#
# ##############################################################
# # WHY IT EXISTS                                              #
# ##############################################################
# The creep is the case the user set as the thought experiment of the
# project: a node that takes +2% CPU per minute, after an hour it is at 50%,
# and no single instant is anomalous.
#
# The number that explains everything: with 10 s windows, +2%/min is +0.33%
# PER WINDOW. Below any sensible threshold. So:
#   Step does not see it, because it compares every sample with a band and
#   never leaves it.
#   Broken Correlation does not see it, because it judges one window at a
#   time and each one is normal.
#   Only what ACCUMULATES evidence against a FROZEN reference sees it.
# And it is the case where fine-tuning is dangerous: if the model is retrained
# during the climb, it learns the ramp as the new normal and the fault becomes
# invisible forever.
#
# It is the only experiment that separates the Broken Correlation and Slow
# Drift proposals from each other. On abrupt faults (RAM exploding, CPU at
# 100%) more or less everybody wins, and that is what the part B benchmark
# measures. On the creep they do not.
#
# The anti-creep chain was designed but never measured end to end. This
# battery is that measurement.
#
# ##############################################################
# # THE CONDITIONS                                             #
# ##############################################################
# Five runs. The first four contain a fault, the fifth does not and it is the
# one that makes the others interpretable: without a CONTROL run of the same
# length, a method that alarms on the creep but also alarms on the clean run
# has detected nothing.
#
#   1 ramp_fast    +2.0 %/min for 60 min   the canonical case of the project
#   2 ramp_slow    +0.5 %/min for 120 min  four times slower: is there a
#                                          limit below which it is no longer seen?
#   3 mem_leak     +5 MB/s up to 400 MB    different channel: does it hold only
#                                          for the CPU or is it a general property?
#   4 ramp_short   +2.0 %/min for 20 min   degradation stopped early: how much
#                                          is needed for the evidence to accumulate?
#   5 control      no fault                false alarms at equal length
#
# Every run has a clean baseline BEFORE the degradation: that is where
# thresholds and references are calibrated. If the creep started at once, it
# would already be inside the model and the experiment would say nothing.
#
# ##############################################################
# # USAGE                                                      #
# ##############################################################
#   bash run_creep_battery.sh              # all five, ~7 hours
#   bash run_creep_battery.sh --list       # shows the conditions and exits
#   bash run_creep_battery.sh ramp_fast    # a single condition
#   SMOKE=1 bash run_creep_battery.sh      # 3-minute version to try it out
#
# The runs are SEQUENTIAL on purpose: two creeps together would contaminate
# each other. Between one run and the next there is a pause, to let the system
# go back to rest.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
OUT_BASE="${OUT_BASE:-$REPO_DIR/experiments/results/sessions}"
PAUSE_S="${PAUSE_S:-120}"
SMOKE="${SMOKE:-0}"

BLD=$'\033[1m'; GRN=$'\033[0;32m'; YEL=$'\033[0;33m'; RED=$'\033[0;31m'; NC=$'\033[0m'

# name|mode|baseline_s|degrade_s|tail_s|pct_per_min|mb_per_s|description
CONDITIONS=(
  "ramp_fast|ramp|1800|3600|600|2.0|0|+2.0%/min for 60 min: the canonical case"
  "ramp_slow|ramp|1800|7200|600|0.5|0|+0.5%/min for 120 min: four times slower"
  "mem_leak|mem|1800|3600|600|0|5|+5 MB/s up to 400 MB: memory channel"
  "ramp_short|ramp|1800|1200|600|2.0|0|+2.0%/min for only 20 min: degradation stopped early"
  "control|none|1800|3600|600|0|0|no fault: false alarms at equal length"
)

if [ "$SMOKE" = "1" ]; then
  # Version to try out: same structure, ridiculous times. It serves to check
  # that the chain holds, NOT to produce data.
  CONDITIONS=(
    "ramp_fast|ramp|30|60|20|40.0|0|SMOKE fast ramp"
    "control|none|30|60|20|0|0|SMOKE control"
  )
  PAUSE_S=10
fi

if [ "${1:-}" = "--list" ]; then
  echo "${BLD}Conditions of the creep battery${NC}"
  tot=0
  for c in "${CONDITIONS[@]}"; do
    IFS='|' read -r n m b d t p mb desc <<< "$c"
    dur=$(( b + d + t )); tot=$(( tot + dur + PAUSE_S ))
    printf "  %-11s %-5s %5d min   %s\n" "$n" "$m" $(( dur / 60 )) "$desc"
  done
  printf "\n  estimated total: %d hours %d minutes\n" $(( tot / 3600 )) $(( (tot % 3600) / 60 ))
  exit 0
fi

WANTED="${1:-}"
BATTERY_DIR="$OUT_BASE/creep_battery_$(date -u +%Y%m%d_%H%M%S)"
mkdir -p "$BATTERY_DIR"
SUMMARY="$BATTERY_DIR/battery_summary.csv"
echo "condizione,modo,baseline_s,degrade_s,pct_per_min,mb_per_s,run_dir,eventi_lttng,righe,finestre,finestre_anomale,cb_ok,esito" > "$SUMMARY"

echo "${BLD}Creep battery${NC}   output: $BATTERY_DIR"
echo

RUN_N=0
for c in "${CONDITIONS[@]}"; do
  IFS='|' read -r NAME MODE BASE DEG TAIL PCT MB DESC <<< "$c"
  [ -n "$WANTED" ] && [ "$WANTED" != "$NAME" ] && continue
  RUN_N=$(( RUN_N + 1 ))
  DUR=$(( BASE + DEG + TAIL ))

  echo "${BLD}[$RUN_N] $NAME${NC}: $DESC"
  echo "     length ~$(( DUR / 60 )) min   (baseline ${BASE}s, degradation ${DEG}s, tail ${TAIL}s)"

  CREEP_MODE="$MODE" \
  CREEP_NODE_NAME="creeping_node" \
  CREEP_BASELINE_S="$BASE" CREEP_DEGRADE_S="$DEG" CREEP_TAIL_S="$TAIL" \
  CREEP_PCT_PER_MIN="$PCT" CREEP_MB_PER_S="$MB" \
  OUT_BASE="$BATTERY_DIR" REPO_DIR="$REPO_DIR" \
    bash "$SCRIPT_DIR/run_session.sh" E > "$BATTERY_DIR/${NAME}.log" 2>&1
  RC=$?

  RUN_DIR="$(ls -dt "$BATTERY_DIR"/session_E_* 2>/dev/null | head -1)"
  if [ -n "$RUN_DIR" ] && [ -f "$RUN_DIR/manifest.json" ]; then
    mv "$RUN_DIR" "$BATTERY_DIR/$NAME" 2>/dev/null && RUN_DIR="$BATTERY_DIR/$NAME"
    python3 - "$RUN_DIR" "$NAME" "$MODE" "$BASE" "$DEG" "$PCT" "$MB" "$SUMMARY" <<'PYEOF'
import json, sys
from pathlib import Path
run_dir, name, mode, base, deg, pct, mb, summary = sys.argv[1:9]
m = json.loads(Path(run_dir, "manifest.json").read_text())
d = m.get("data", {}) or {}
gt = m.get("ground_truth") or {}
coll = m.get("collector", {}) or {}
# The outcome values are written into battery_summary.csv: kept as they were.
outcome = "ok" if m.get("usable") else "NON_USABILE"
if mode != "none" and not gt:
    outcome = "GT_MANCANTE"
row = [name, mode, base, deg, pct, mb, run_dir,
       coll.get("total_events_processed", 0), d.get("rows", 0),
       d.get("windows", 0), gt.get("n_anomaly_windows", 0),
       "si" if d.get("rows_with_cb_count", 0) > 0 else "no", outcome]
with open(summary, "a") as f:
    f.write(",".join(str(x) for x in row) + "\n")
col = "\033[0;32m" if outcome == "ok" else "\033[0;31m"
print(f"     {col}{outcome}\033[0m  rows {d.get('rows','?')} | windows {d.get('windows','?')}"
      f" | anomalous {gt.get('n_anomaly_windows', 0)}"
      f" | events {coll.get('total_events_processed','?')}")
if gt:
    print(f"     ground truth: windows {gt['anomaly_windows'][0]}-{gt['anomaly_windows'][1]}"
          f" on /{gt['node']}, final duty {gt.get('final_duty_pct')}")
PYEOF
  else
    echo "     ${RED}FAILED${NC} (rc=$RC), see $BATTERY_DIR/${NAME}.log"
    echo "$NAME,$MODE,$BASE,$DEG,$PCT,$MB,,,,,,no,FALLITA" >> "$SUMMARY"
  fi

  echo "     pause ${PAUSE_S}s"
  sleep "$PAUSE_S"
  echo
done

echo "${BLD}Battery finished${NC}"
echo "  summary   : $SUMMARY"
column -s, -t "$SUMMARY" 2>/dev/null | cut -c1-140 || cat "$SUMMARY"
echo
cat <<'NOTE'
HOW TO READ IT

  The comparison that matters is between the runs with a fault and the
  'control' run. A method that alarms on the creep but also alarms on the
  control has detected nothing: it only has a high false-alarm rate.

  For every run, the three numbers to look at:
    - at which window the first alarm fires, against the first anomalous
      window of the ground truth: that is the detection LATENCY;
    - how much the signal is worth in the tail, after the end of the
      degradation: it says whether the method comes back or stays stuck in
      alarm;
    - the alarm rate in the clean baseline, which is the false positive.

  The ground truth is already in every manifest.json under 'ground_truth',
  with the anomalous windows and the string to pass to the labeller:
      python3 -m shared.eval.labeller --gating <run>/gating.csv \
          --window-size-s 10.0 --anomaly-time-range <labeller_time_range>
NOTE
