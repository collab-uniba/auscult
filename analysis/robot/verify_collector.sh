# Quick check of the collector: 8 minutes instead of an hour.
#
# No orchestrator and no scenario are needed: the simulation (or the robot)
# only has to be already on and producing events. The collector is started,
# left running, and stopped exactly as run_session.sh does.
#
# It checks the three defects found, one per fix:
#
#   1. duplicate rows on (window, node)
#      -> the window was rewritten in pieces by late events
#   2. late_events_after_flush
#      -> the windows closed on the wall clock instead of on trace time
#   3. callbacks in the LAST windows
#      -> at shutdown the consumer was cut off and the tail was lost
#
# The third is the one that really needs a quick check: the consumer delay
# grows over time, but a few minutes are enough for it to be a few windows,
# and those would be lost anyway without the drain.
#
# Usage:
#   export COLLECTOR_DIR=...            # default: collector/ of the repository
#   bash robot/verify_collector.sh          # 8 minutes
#   MINUTES=4 bash robot/verify_collector.sh
#
# Exit code: 0 all ok, 1 at least one check failed.

set -uo pipefail

MINUTES="${MINUTES:-8}"
COLLECTOR_DIR="${COLLECTOR_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/collector}"
OUT_DIR="${OUT_DIR:-/tmp/verify_collector_$(date +%H%M%S)}"

RED=$'\033[0;31m'; GRN=$'\033[0;32m'; YEL=$'\033[0;33m'; NC=$'\033[0m'
FAIL=0
ok()   { echo "   ${GRN}ok${NC}   $*"; }
bad()  { echo "   ${RED}KO${NC}   $*"; FAIL=$((FAIL+1)); }
warn() { echo "   ${YEL}!${NC}    $*"; }
die()  { echo "${RED}STOP${NC} $*" >&2; exit 1; }

[ -d "$COLLECTOR_DIR/src/ros2_collector" ] || die "collector not found in $COLLECTOR_DIR (set COLLECTOR_DIR)"

# The three fixes must be present, otherwise you are testing the old one.
for k in stream_stall_seconds drain_timeout_seconds; do
    grep -q "^$k:" "$COLLECTOR_DIR/config.yaml" \
        || die "config.yaml without '$k': the collector is not up to date, run git pull"
done
grep -q "stop_reading" "$COLLECTOR_DIR/src/ros2_collector/trace_consumer.py" \
    || die "trace_consumer.py without stop_reading: collector not up to date"

command -v ros2 >/dev/null || die "ros2 not in PATH"
NODES=$(timeout 15 ros2 node list 2>/dev/null | grep -c . || echo 0)
[ "$NODES" -gt 3 ] || die "only $NODES ROS nodes visible: switch the simulation on first"

mkdir -p "$OUT_DIR"
echo
echo "collector check: ${MINUTES} min, $NODES nodes, output in $OUT_DIR"
echo

export PYTHONPATH="$COLLECTOR_DIR/src:${PYTHONPATH:-}"
( cd "$COLLECTOR_DIR" && exec python3 -m ros2_collector \
    --config "$COLLECTOR_DIR/config.yaml" \
    --output-dir "$OUT_DIR" \
    --description "verify_$(date +%Y%m%d_%H%M%S)" \
    ) > "$OUT_DIR/collector.log" 2>&1 &
COLL_PID=$!
sleep 5
kill -0 $COLL_PID 2>/dev/null || { tail -20 "$OUT_DIR/collector.log"; die "collector died at start-up"; }
ok "collector started (pid $COLL_PID)"

SECS=$((MINUTES * 60))
DISK_MODE=0
grep -qE "^capture_mode:[[:space:]]*disk" "$COLLECTOR_DIR/config.yaml" && DISK_MODE=1
[ "$DISK_MODE" = "1" ] && echo "   disk mode: no analysis during the collection, only CTF writing"

for i in $(seq 1 "$MINUTES"); do
    sleep 60
    if [ "$DISK_MODE" = "1" ]; then
        # Here there is NO consumer, so no heartbeat either: the only thing to
        # watch is that the raw trace grows.
        sz=$(du -sm "$OUT_DIR"/session_*/ctf 2>/dev/null | awk '{s+=$1} END {print s+0}')
        echo "   minute $i/$MINUTES  trace on disk: ${sz} MB"
    else
        hb=$(grep trace_heartbeat "$OUT_DIR/collector.log" | tail -1 | grep -oE "windows_pending=[0-9]+" | cut -d= -f2)
        ev=$(grep trace_heartbeat "$OUT_DIR/collector.log" | tail -1 | grep -oE "total_events=[0-9]+" | cut -d= -f2)
        if [ -z "$ev" ]; then
            # The heartbeat comes out every 60 s but only while the consumer
            # runs. If it is missing, it is not a format detail: nothing arrives.
            echo "   minute $i/$MINUTES  no heartbeat: the consumer receives no events"
        else
            echo "   minute $i/$MINUTES  events=$ev  windows_pending=${hb:-0}"
        fi
    fi
done

echo
echo "closing (the drain can take a few minutes, do not interrupt)"
# The drain lasts at least as long as the consumer delay: if it is 35 windows
# of 10 s behind, there are 350 seconds of trace still to read, and at 23k
# events/s that is about 8 million events. Measured on the TIAGo Pro with 180
# nodes. It must be > drain_timeout_seconds of the config.
COLL_STOP_WAIT="${COLL_STOP_WAIT:-1200}"
T0=$(date +%s)
kill -INT "$COLL_PID" 2>/dev/null
for _ in $(seq 1 "$COLL_STOP_WAIT"); do kill -0 "$COLL_PID" 2>/dev/null || break; sleep 1; done
if kill -0 "$COLL_PID" 2>/dev/null; then
    warn "collector still alive after ${COLL_STOP_WAIT}s, forcing it: the tail will be incomplete"
    kill -9 "$COLL_PID" 2>/dev/null
fi
echo "   closing took $(( $(date +%s) - T0 ))s"
echo

SESS=$(find "$OUT_DIR" -maxdepth 1 -type d -name 'session_*' | head -1)
[ -n "$SESS" ] || { tail -30 "$OUT_DIR/collector.log"; die "no session produced"; }

# In disk mode nobody analyses the events during the collection: the cb_*
# columns are empty until the post-processor runs, which uses all the cores.
# Without this step the checks below would always fail.
if [ -d "$SESS/ctf" ] && [ "${POSTPROCESS:-1}" = "0" ]; then
    echo "   disk mode: raw trace $(du -sh "$SESS/ctf" | cut -f1)"
    echo "   analysis POSTPONED (POSTPROCESS=0): take it elsewhere and run"
    echo "     PYTHONPATH=<collector>/src python3 -m ros2_collector.postprocess <session>"
    echo "   the checks below on the cb_* columns will fail, that is expected."
    echo
elif [ -d "$SESS/ctf" ]; then
    echo "   disk mode: raw trace $(du -sh "$SESS/ctf" | cut -f1), offline analysis running"
    ( cd "$COLLECTOR_DIR" && python3 -m ros2_collector.postprocess "$SESS" ) \
        || die "post-processing failed"
    echo
fi

python3 - "$SESS" <<'PYEOF'
import csv, glob, json, sys, collections
from pathlib import Path

sess = Path(sys.argv[1])
rows = []
for f in sorted(glob.glob(str(sess / "aggregated_*.csv"))):
    with open(f) as fh:
        rows += list(csv.DictReader(fh))

RED, GRN, YEL, NC = "\033[0;31m", "\033[0;32m", "\033[0;33m", "\033[0m"
fail = 0
def ok(m):  print(f"   {GRN}ok{NC}   {m}")
def bad(m):
    global fail; fail += 1
    print(f"   {RED}KO{NC}   {m}")

if not rows:
    bad("no row written"); sys.exit(1)

# 1. uniqueness of the key
keys = collections.Counter((r["window_id"], r["node_name"]) for r in rows)
dup = len(rows) - len(keys)
if dup == 0:
    ok(f"no duplicate row ({len(rows)} rows, {len(keys)} keys)")
else:
    worst = keys.most_common(1)[0]
    bad(f"{dup} duplicate rows, worst {worst[0]} x{worst[1]}")

# 2. events discarded because late
info = sess / "session_info.json"
d = json.loads(info.read_text()) if info.is_file() else {}
late = d.get("late_events_after_flush", 0) or 0
tot = d.get("total_events_processed", 0) or 0
disk = (d.get("capture_mode") or "live") == "disk"
if disk:
    # In disk mode nobody decodes events during the collection, so
    # total_events_processed is zero BY CONSTRUCTION and says nothing. The
    # proof that the capture worked is that the post-processing found
    # callbacks, checked below on the rows.
    ok("disk mode: the events are counted afterwards, not during")
elif tot == 0:
    # No event captured: it is a failure upstream, not a question of
    # windows. On the robot the typical cause is that the ROS nodes were
    # already running when the sessiond was restarted: UST applications
    # register at birth and do not reattach by themselves.
    bad("ZERO trace events captured: the nodes are not registered with "
        "this sessiond. Restart them AFTER the daemons "
        "(sudo systemctl restart pal_startup), then repeat.")
else:
    pct = 100.0 * late / tot
    if pct < 0.5:
        ok(f"late events discarded: {late} out of {tot} ({pct:.3f}%)")
    else:
        bad(f"late events discarded: {late} out of {tot} ({pct:.2f}%)")

# 3. the tail of the session: it is the check that matters.
#    Compares the callbacks in the last 10% of windows with those of the first 50%.
wids = sorted(set(int(r["window_id"]) for r in rows))
cutoff = wids[int(len(wids) * 0.9)]
head = [r for r in rows if int(r["window_id"]) <= wids[len(wids) // 2]]
tail = [r for r in rows if int(r["window_id"]) >= cutoff]
def with_cb(rs):
    return sum(1 for r in rs if (r.get("cb_count") or "0") not in ("", "0"))
h_rate = with_cb(head) / max(1, len(head))
t_rate = with_cb(tail) / max(1, len(tail))
print(f"        windows {wids[0]}-{wids[-1]}, tail from {cutoff}")
if t_rate >= 0.5 * h_rate and t_rate > 0:
    ok(f"the tail has callbacks: {t_rate:.0%} of the final rows against {h_rate:.0%} of the initial ones")
else:
    bad(f"empty tail: {t_rate:.0%} of the final rows have callbacks against {h_rate:.0%} of the initial ones")

print(f"        max_windows_pending: {d.get('max_windows_pending', '?')}")
sys.exit(1 if fail else 0)
PYEOF
RC=$?

echo
if [ "$RC" -eq 0 ] && [ "$FAIL" -eq 0 ]; then
    echo "${GRN}CHECK OK${NC} the collector behaves well, you can launch a real session"
else
    echo "${RED}CHECK FAILED${NC} do not record: log in $OUT_DIR/collector.log"
fi
exit $(( RC + FAIL ))
