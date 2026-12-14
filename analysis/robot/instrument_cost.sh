#!/bin/bash
# Measurement of the cost of the instrument, paired ABBA design within one power-on.
#
# WHY ABBA AND NOT A THEN B. In simulation a regime step has been measured
# (note gradino-regime-simulazione): around window 75-79 of every baseline the
# durations go up four to eight times and do NOT come back. With only two
# cells, first off and then on, that step would end up entirely inside the
# second cell and would be indistinguishable from the cost. The order off, on,
# on, off puts the two "on" cells in the middle and the two "off" ones at the
# ends: a monotone drift over time cancels out in the mean of the two ends.
#
# WHAT IT DOES NOT MEASURE, declared. It does not measure the application
# latency inside the nodes, because seeing it would need the tracepoints,
# which are not there in the off arm. It measures the machine (CPU, resident
# memory, bytes written) plus the durations of the background actions, which
# the orchestrator writes in activity.json in both arms in the same way.
#
# USAGE (inside the simulation container, stack already settled):
#   bash robot/instrument_cost.sh
# Variables: CELLA_MIN (12), ORDINE ("spento acceso acceso spento"; the two
#            arm names are also folder names),
#            GUARDIA_S (60), OUT, SCENARIO.
#
# The sampler is robot/cost_sampler.py: one file per cell,
# campione_<NN>_<arm>.tsv, with the names of the archive, which the deposit
# translates; ros2_anomaly/instrument/cost.py computes the cost from them.
set -u

REPO_DIR="${REPO_DIR:?REPO_DIR is required}"
COLLECTOR_DIR="${COLLECTOR_DIR:?COLLECTOR_DIR is required}"
SCENARIO="${SCENARIO:-anomaly_run_constant.yaml}"
CELLA_MIN="${CELLA_MIN:-12}"
GUARDIA_S="${GUARDIA_S:-60}"
ORDINE="${ORDINE:-spento acceso acceso spento}"
OUT="${OUT:-$REPO_DIR/experiments/results/costo_strumento/$(date +%Y%m%d_%H%M%S)}"

ORCH="$REPO_DIR/ros2/baseline_orchestrator/baseline_orchestrator/orchestrator_v2.py"
SCEN_FILE="$REPO_DIR/ros2/baseline_orchestrator/scenarios/$SCENARIO"
CAMP="$REPO_DIR/robot/cost_sampler.py"
CELLA_S=$(( CELLA_MIN * 60 ))

for f in "$ORCH" "$SCEN_FILE" "$CAMP" "$COLLECTOR_DIR/config.yaml"; do
  [ -f "$f" ] || { echo "MISSING: $f"; exit 1; }
done
python3 -c "import psutil" 2>/dev/null || { echo "psutil MISSING in the python3 that launches the sampler"; exit 1; }
pgrep -x lttng-sessiond >/dev/null || { echo "lttng-sessiond not running: the on arm could not trace"; exit 1; }
# the first measurement fell here: the two "acceso" cells came
# out with "No module named ros2_collector" because this script launched the
# collector as run_block.sh does (in record()) without first doing what
# run_block.sh does in its general preflight, that is putting
# <collector>/src in PYTHONPATH. The check sits BEFORE the measurement, not
# inside it, because a configuration failure must cost twelve seconds and not
# fifty-four minutes.
if ! python3 -c "import ros2_collector" 2>/dev/null; then
  export PYTHONPATH="$COLLECTOR_DIR/src:${PYTHONPATH:-}"
  python3 -c "import ros2_collector" 2>/dev/null \
    || { echo "ros2_collector not importable even with PYTHONPATH=$COLLECTOR_DIR/src (COLLECTOR_DIR=$COLLECTOR_DIR)"; exit 1; }
  echo "   PYTHONPATH extended with $COLLECTOR_DIR/src (as run_block.sh does)"
fi
mkdir -p "$OUT" || exit 1

n_celle=$(echo "$ORDINE" | wc -w)
echo "== cost of the instrument"
echo "   output   : $OUT"
echo "   cells    : $ORDINE  ($CELLA_MIN min each, guard ${GUARDIA_S}s)"
echo "   scenario : $SCENARIO (on for the whole measurement, in both arms)"
echo "   duration : about $(( (CELLA_S * n_celle + GUARDIA_S * n_celle + 120) / 60 )) minutes"
echo

( exec python3 "$ORCH" --scenario "$SCEN_FILE" --log-file "$OUT/activity.json" \
    > "$OUT/sfondo.log" 2>&1 ) &
ORCH_PID=$!
sleep 10
kill -0 "$ORCH_PID" 2>/dev/null || { echo "background did NOT start, see $OUT/sfondo.log"; tail -5 "$OUT/sfondo.log"; exit 1; }
echo "   background started (pid $ORCH_PID), 60 s of stabilisation"
sleep 60

on_interrupt() {
  echo; echo "interrupted: stopping collector and background"
  [ -n "${COLL_PID:-}" ] && kill -INT "$COLL_PID" 2>/dev/null
  kill -TERM "$ORCH_PID" 2>/dev/null
  exit 130
}
trap on_interrupt INT TERM

i=0
for braccio in $ORDINE; do
  i=$(( i + 1 ))
  et=$(printf '%02d_%s' "$i" "$braccio")
  echo "-- cell $et  $(date +%H:%M:%S)"
  python3 "$CAMP" --out "$OUT/campione_$et.tsv" --etichetta "$et" --secondi "$CELLA_S" &
  CAMP_PID=$!
  COLL_PID=""
  if [ "$braccio" = "acceso" ]; then
    mkdir -p "$OUT/$et/traces"
    ( cd "$COLLECTOR_DIR" && exec python3 -m ros2_collector \
        --config "$COLLECTOR_DIR/config.yaml" \
        --output-dir "$OUT/$et/traces" \
        --description "costo_$et" \
        > "$OUT/$et/collector.log" 2>&1 ) &
    COLL_PID=$!
    sleep 12
    kill -0 "$COLL_PID" 2>/dev/null || {
      echo "   collector did NOT start: cell $et is NOT valid"; tail -10 "$OUT/$et/collector.log"
      COLL_PID=""; }
    [ -n "$COLL_PID" ] && echo "   collector on (pid $COLL_PID)"
  fi
  wait "$CAMP_PID"
  if [ -n "$COLL_PID" ]; then
    kill -INT "$COLL_PID" 2>/dev/null
    for _ in $(seq 1 30); do kill -0 "$COLL_PID" 2>/dev/null || break; sleep 1; done
    kill -0 "$COLL_PID" 2>/dev/null && { echo "   collector did not exit within 30s: KILL"; kill -KILL "$COLL_PID" 2>/dev/null; }
    echo "   collector stopped, $(du -sh "$OUT/$et/traces" 2>/dev/null | cut -f1) of trace"
  fi
  kill -0 "$ORCH_PID" 2>/dev/null || echo "   WARNING: the background died during $et, the cell is not comparable"
  echo "   guard ${GUARDIA_S}s"
  sleep "$GUARDIA_S"
done

trap - INT TERM
kill -TERM "$ORCH_PID" 2>/dev/null
sleep 3
echo
echo "== end, cells in $OUT"
ls -1 "$OUT" | sed 's/^/   /'
