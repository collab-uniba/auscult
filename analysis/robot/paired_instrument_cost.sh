#!/usr/bin/env bash
# paired_instrument_cost.sh <output_folder> [minutes_per_phase]
#
# The measurement of the cost of the instrument, outside the campaign (17
#). On the same power-on, with the block background running in
# another pane for the whole time, three consecutive collector recordings of
# MIN minutes each (12 by default) with one minute of pause in between:
#   A   trace on (the campaign collector: LTTng in disk mode plus the system
#       metrics)
#   B   trace off (--no-trace: system metrics only; no LTTng session is
#       created, the sessiond stays alive and idle because on the Pro the
#       applications register only at birth)
#   A2  trace on again (checks that A and A2 look alike: if the cost of A is
#       "the first one", A2 unmasks it)
# In parallel measure_machine_cost.sh samples every 5 s the CPU of the
# machine, the CPU and the rss of sessiond, consumerd and collector, the disk
# writes and MemAvailable, with the phase written in every row. The test is valid only if the "off" arm
# has no trace (the collector can set the session up again): so arm B checks by itself that
# no session and no ctf exist.
# The phase names are folder names and values in the sample TSV: they are kept.
set -uo pipefail
OUT="$1"; MIN="${2:-12}"; SEC=$(( MIN * 60 ))
mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd)"   # absolute: the collector starts from COLLECTOR_DIR
COLL="${COLLECTOR_DIR:-$(cd "$(dirname "$0")/../.." && pwd)/collector}"
QUI="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$OUT"
export RCLPY_TRACING=0
echo "paired instrument cost: $OUT, $MIN min per phase, start $(date -u +%FT%TZ)" | tee "$OUT/riepilogo.txt"
pgrep -x lttng-sessiond >/dev/null || { echo "lttng-sessiond not running: start it first (lttng-sessiond --daemonize)"; exit 2; }
pgrep -f 'orchestrator_v[2]' >/dev/null || { echo "the background (orchestrator_v2) is not running: start it in the other pane first"; exit 2; }
lttng list 2>/dev/null | grep -q 'Recording session\|Tracing session' && { echo "there is already an LTTng session: lttng destroy -a"; exit 2; }
echo pre > /tmp/fase_costo
bash "$QUI/measure_machine_cost.sh" "$OUT/campione_macchina.tsv" 5 &
CAMP_PID=$!
trap 'echo fine > /tmp/fase_costo; kill $CAMP_PID 2>/dev/null' EXIT
sleep 30
record_phase() {  # phase name, extra options of the collector
  local fase="$1"; shift
  echo "$fase" > /tmp/fase_costo
  echo "== phase $fase: $(date -u +%T) for ${SEC}s $*" | tee -a "$OUT/riepilogo.txt"
  ( cd "$COLL" && PYTHONPATH=src timeout -s INT -k 90 "$SEC" python3 -m ros2_collector \
      --config "$COLL/config.yaml" --output-dir "$OUT/$fase/traces" \
      --description "costo_strumento_$fase" "$@" > "$OUT/$fase.log" 2>&1 )
  echo "   collector exited rc=$? at $(date -u +%T)" | tee -a "$OUT/riepilogo.txt"
  sleep 5
  local sess; sess=$(lttng list 2>/dev/null | grep -c 'Recording session\|Tracing session')
  local ctf; ctf=$(find "$OUT/$fase" -path '*/ctf/*' -type f 2>/dev/null | wc -l)
  echo "   after the phase: live LTTng sessions $sess, ctf files written $ctf, ctf on disk $(du -sh "$OUT/$fase" 2>/dev/null | cut -f1)" | tee -a "$OUT/riepilogo.txt"
  echo pausa > /tmp/fase_costo
  sleep 60
}
record_phase A_tracing_acceso
record_phase B_tracing_spento --no-trace
record_phase A2_tracing_acceso
echo fine > /tmp/fase_costo
sleep 6
kill $CAMP_PID 2>/dev/null; trap - EXIT
echo "== summary per phase (medians): machine cpu in equivalent cores, sessiond, consumerd, collector in % of a core, disk MB/s" | tee -a "$OUT/riepilogo.txt"
python3 - "$OUT/campione_macchina.tsv" <<'PY' | tee -a "$OUT/riepilogo.txt"
import csv, sys, statistics as st
rows = list(csv.DictReader(open(sys.argv[1]), delimiter="\t"))
for f in ("A_tracing_acceso", "B_tracing_spento", "A2_tracing_acceso"):
    r = [x for x in rows if x["fase"] == f and min(float(x["sessiond_pct"]), float(x["consumerd_pct"]), float(x["collector_pct"])) >= 0]
    if not r:
        print(f"   {f:18s} no sample"); continue
    m = lambda k: st.median(float(x[k]) for x in r)
    print(f"   {f:18s} samples {len(r):3d}  cpu_core_eq {m('cpu_core_eq'):.2f}  sessiond {m('sessiond_pct'):.1f}  consumerd {m('consumerd_pct'):.1f}  collector {m('collector_pct'):.1f}  disk_wr {m('disk_wr_mb_s'):.2f}  mem_avail {m('mem_avail_mb'):.0f}")
PY
echo "end $(date -u +%FT%TZ). Now Ctrl-C the background in the other pane." | tee -a "$OUT/riepilogo.txt"
