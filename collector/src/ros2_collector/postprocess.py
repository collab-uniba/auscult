"""
Offline aggregation of a capture_mode="disk" session.

WHY THIS EXISTS
---------------
Live mode analyses the trace while the run is going, and it is single-threaded by construction: one babeltrace iterator plus the GIL, about 23,000 events per second. A TIAGo Pro with 180 nodes emits about 38,000 events per second, so the consumer falls behind about 4 windows per minute and never recovers; on a 130-minute session the backlog would reach about 1.5 hours, and the drain at the end would take longer than the run.

In disk mode the robot only runs lttng-consumerd (C, one thread per core) and
writes raw CTF. This module does the decoding afterwards, in parallel, and
fills in the columns the live consumer would have produced.

Why it parallelises well: window boundaries are absolute (window_id is floor((ts - t0) / window_seconds)), so a time slice aligned to a window boundary owns its windows completely. Each worker can therefore compute finished rows on its own, and the parent only concatenates them: 296 million events take about 3.5 hours on one core and about 10 minutes on 24.

WHAT IT PRODUCES
----------------
The same `aggregated_*.csv` as live mode. The psutil columns are already in the files (they were sampled in real time on the robot and cannot be reconstructed offline); this module rewrites the trace columns (TRACE_COLUMNS: cb_count, cb_mean_us, cb_std_us, cb_min_us, cb_max_us, cb_p95_us, cb_p99_us, pub_count, cb_cpu_time_us, cb_cpu_share, take_count and the three take_lat_* columns) into aggregated_000.csv, and keeps the file written by the robot as aggregated_*.csv.psutil_only, which every later run reads instead of the aggregate. With the creation session it also writes `ponte.json` (what the creation session resolved, and what it could not) and, in schema 2, `processi_senza_nodo.csv` (the rows of traced processes that belong to no node).

USAGE
-----
    python3 -m ros2_collector.postprocess <session_dir> [--jobs N] [--ponte P]

`<session_dir>` is the directory created by the run: it contains `ctf/`,
the `aggregated_*.csv` files and `session_info.json`.

CREATION SESSION (--ponte)
--------------------------
On a robot the nodes are born at boot: their rcl_node_init, rcl_subscription_init and the like fired before any trace, so in a normal run they are not there (2 rcl_node_init out of 12 million events on a TIAGo Pro). Without those maps the take (rmw_take) is attributed to the process, the nodes of shared processes (46 nodes in one real-time control process) do not appear by name and the substring discovery can bind a name to the wrong PID. Restarting the stack INSIDE a trace gives them back (223 rcl_node_init and 200 names over 101 processes on the same robot). Hence two sessions: one creation session per boot, with only the events of BRIDGE_EVENTS (trace_consumer.py), opened before the restart of the stack and kept alive for the whole block, and one session per run as always. In the names of this module the creation session is the bridge, and the option is --ponte <dir>: the postprocess consumes FIRST the events of the creation session (maps only, no windows: the events precede t0) and THEN the trace of the run. The resulting maps go to every worker like the others. The name -> vpid map of the tracepoints WINS over the PID of the discovery via /proc: the rows written during the run with a different PID are corrected (pid) and their psutil columns, which belonged to another process, are either copied from the row of the right process in the same window (`sys=psutil_condiviso_ponte`) or emptied (`sys=assente_ponte`). The report is in ponte.json next to the CSVs.

KNOWN LIMITS
------------
A callback whose start and end straddle a slice boundary is dropped, because
the worker that sees the end has no record of the start. With 24 slices that
is at most a couple of dozen callbacks out of hundreds of millions. The count
is reported at the end so it is never silent.

Attribution of events to nodes relies on the `*_init` tracepoints, which are
emitted when a node is created, i.e. at the very beginning of the run. The
maps are therefore built by a short sequential pass over the first minutes
(--seed-seconds) and handed to every worker.
"""

import argparse
import copy
import csv
from collections import Counter, defaultdict
import glob
import json
import logging
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

from .config import AGG_COLUMNS, AGG_COLUMNS_V2
from .state import SharedState, is_placeholder, placeholder_pid
from .trace_consumer import BRIDGE_EVENTS

log = logging.getLogger("ros2_collector")

# Columns this module owns. Everything else in a row comes from psutil
# sampling done on the robot and is left untouched.
TRACE_COLUMNS = [
    "cb_count", "cb_mean_us", "cb_std_us", "cb_min_us", "cb_max_us",
    "cb_p95_us", "cb_p99_us", "pub_count", "cb_cpu_time_us", "cb_cpu_share",
    # Message take from the middleware. Without this line the workers compute the columns correctly but _merge does not copy them back, so they stay empty in all the MERGED rows and appear only in the ADDED rows: all the takes would sit on one unknown_<pid> and none on the named nodes, which looks like an ATTRIBUTION defect and is not.
    "take_count", "take_lat_mean_us", "take_lat_p95_us", "take_lat_max_us",
]

# Cores left free: saturating the machine makes everything else unusable (shell, editor, other analyses) for the whole duration, and the gain of the last cores is marginal because the bottleneck becomes memory. Overridden with --jobs.
RESERVED_CORES = 5

# Maps built from the *_init tracepoints, copied into every worker so that
# events in later slices can still be attributed to the right node.
ATTRIBUTION_MAPS = [
    "node_pid_map", "pid_node_map", "publisher_map", "publisher_topic_map",
    "subscription_node_map", "subscription_topic_map", "callback_node_map",
    "callback_topic_map", "node_handle_map", "timer_node_map",
    # The two maps of the take must travel too: the seed fills them, and a worker that did not receive them would attribute every rmw_take outside the slice that contained its rcl_subscription_init to the PID, which would cancel the gain of the creation session. The third is the service chain.
    "rmw_sub_node_map", "rmw_sub_topic_map", "service_node_map",
]

# The per-process psutil columns: those that a row corrected by the creation session (discovery pid different from the vpid of the tracepoint) cannot keep, because they measure another process. Same list as the flusher, per_field.
PSUTIL_FIELDS = [
    "cpu_pct_mean", "cpu_pct_max", "rss_mb_mean", "rss_mb_max", "vms_mb_mean",
    "num_threads_mean", "io_read_kbs", "io_write_kbs", "vol_ctx_per_s",
    "invol_ctx_per_s", "majflt_al_s", "minflt_al_s",
]

# Fields of the events of the creation session that are process pointers: the distinct values and the distinct (vpid, value) pairs are counted, because the maps of the state are indexed by the value alone and two processes can reuse the same address. The difference between the two counts is the number of collisions, reported in ponte.json: if it is not zero, the attribution by handle is ambiguous for those entries.
_BRIDGE_HANDLES = {
    "ros2:rcl_node_init": "node_handle",
    "ros2:rcl_subscription_init": "subscription_handle",
    "ros2:rcl_publisher_init": "publisher_handle",
    "ros2:rcl_timer_init": "timer_handle",
    "ros2:rclcpp_subscription_callback_added": "callback",
    "ros2:rclcpp_timer_callback_added": "callback",
    "ros2:rcl_service_init": "service_handle",
}


# ═══════════════════════════════════════════════════════════════════════════
# Trace access
# ═══════════════════════════════════════════════════════════════════════════

def find_trace_dirs(ctf_root: Path) -> list:
    """Return the directories babeltrace can open, i.e. those with `metadata`.

    LTTng nests the trace as <ctf_root>/ust/uid/<uid>/64-bit/, and the exact
    path depends on the buffering scheme, so it is discovered rather than
    assumed.
    """
    dirs = [str(Path(p).parent) for p in
            glob.glob(str(ctf_root / "**" / "metadata"), recursive=True)]
    return sorted(set(dirs))


def _ctf_fs_spec(trace_dirs: list):
    """Build the source spec for the on-disk CTF reader.

    Two incompatible babeltrace Python APIs are in the wild and both appear on
    the machines we use, so try them in order:
      * bt2 2.0.x wants the component CLASS object;
      * bt2 2.1+ accepts the plugin and class names as strings.
    Passing strings to 2.0.x fails with
    "'str' is not a source or filter component class".
    """
    import bt2
    params = {"inputs": trace_dirs}
    try:
        cls = bt2.find_plugin("ctf").source_component_classes["fs"]
        return bt2.ComponentSpec(cls, params=params)
    except (AttributeError, KeyError, TypeError):
        return bt2.ComponentSpec("ctf", "fs", params=params)


def _message_iterator(trace_dirs: list, begin_s=None, end_s=None):
    """Open the trace, optionally trimmed to [begin_s, end_s) in epoch seconds.

    Trimming is what makes the parallel pass possible: every worker opens the
    same trace and reads only its own slice.
    """
    import bt2
    specs = [_ctf_fs_spec(trace_dirs)]
    kwargs = {}
    if begin_s is not None:
        kwargs["begin"] = begin_s
    if end_s is not None:
        kwargs["end"] = end_s
    try:
        return bt2.TraceCollectionMessageIterator(specs, **kwargs)
    except TypeError:
        # Older bt2 without begin/end on the constructor: fall back to reading
        # the whole trace. Correct but sequential, so it costs the parallelism.
        if kwargs:
            log.warning("this babeltrace does not support trimming: the slice "
                        "will be filtered in Python and the parallel pass "
                        "loses most of its advantage")
        return bt2.TraceCollectionMessageIterator(specs)


def detect_clock_offset(trace_dirs, t0_ns, recorded_ns):
    """Work out the offset between trace timestamps and wall clock.

    It cannot be taken from session_info.json in disk mode: the value there is
    calibrated by the trace consumer, which in disk mode never runs, so it
    keeps its initial `wall_ns - mono_ns` and is a full epoch timestamp. Using
    it would shift every event by about 56 years.

    So it is measured: read the first event and see where it lands. babeltrace
    normally returns epoch-relative timestamps and the offset is 0; if instead
    they are monotonic, the first event is close to t0 and the difference is
    the offset.
    """
    import bt2
    evt_type = getattr(bt2, "_EventMessageConst",
                       getattr(bt2, "_EventMessage", None))
    first = None
    for msg in _message_iterator(trace_dirs):
        if evt_type and isinstance(msg, evt_type):
            first = msg.default_clock_snapshot.ns_from_origin
            break
    if first is None:
        raise RuntimeError("the trace contains no event")

    year_ns = 365 * 24 * 3600 * 1_000_000_000
    if abs(first - t0_ns) < year_ns:
        offset = 0
        log.info("trace timestamps are epoch-relative, offset 0 "
                 "(first event %+.1fs from t0)", (first - t0_ns) / 1e9)
    else:
        offset = t0_ns - first
        log.warning("trace timestamps are NOT epoch-relative: applying an "
                    "offset of %.1fs. Check the result.", offset / 1e9)
    if recorded_ns and abs(recorded_ns - offset) > year_ns:
        log.info("session_info.json records clock_offset_ns=%d: ignored, it "
                 "is the uncalibrated value of disk mode", recorded_ns)
    return offset


def _make_consumer(state):
    """A TraceConsumer used only for its event handlers.

    The clock is marked as already calibrated: offline, `time.time_ns()` is
    the time of the analysis, not of the capture, so letting the consumer
    calibrate would shift every timestamp by hours.
    """
    from .trace_consumer import TraceConsumer
    tc = TraceConsumer(state, "offline")
    tc._clock_calibrated = True
    return tc


def _replay(state, trace_dirs, begin_s, end_s):
    """Feed every event in the slice through the normal handlers.

    The range is enforced here as well as through the trimmer, so the result
    is the same whether or not this babeltrace supports trimming.
    """
    import bt2
    tc = _make_consumer(state)
    evt_type = getattr(bt2, "_EventMessageConst",
                       getattr(bt2, "_EventMessage", None))
    lo = int(begin_s * 1e9) if begin_s is not None else None
    hi = int(end_s * 1e9) if end_s is not None else None
    n = 0
    for msg in _message_iterator(trace_dirs, begin_s, end_s):
        if not (evt_type and isinstance(msg, evt_type)):
            continue
        if lo is not None or hi is not None:
            ts = msg.default_clock_snapshot.ns_from_origin
            if lo is not None and ts < lo:
                continue
            if hi is not None and ts >= hi:
                continue
        tc._process_event(msg)
        n += 1
    return n



def find_bridge_dirs(path: str) -> list:
    """The CTF directories of the creation session: accepts the session_dir (with ctf/), the ctf/ root or any folder above, and descends with find_trace_dirs."""
    base = Path(path).expanduser().resolve()
    if (base / "ctf").is_dir():
        base = base / "ctf"
    return find_trace_dirs(base)


def load_bridge(state, bridge_dirs: list) -> dict:
    """Consume the trace of the creation session into the attribution maps only.

    Uses TraceConsumer.consume_bridge_event, which applies the events of BRIDGE_EVENTS without counting windows, callbacks or takes; everything else in the trace is skipped. At the end it checks that the state has neither windows nor watermark: the events of the creation session precede the t0 of the run and a negative window in the CSV would be a silent error.

    The consumer log (one INFO line per discovered node) is raised to WARNING while the creation session is read: with 200 nodes there would be 200 lines; the detail ends up in ponte.json.

    Returns the report: events read and applied per type, nodes, distinct handles and collisions between processes.
    """
    import bt2
    tc = _make_consumer(state)
    evt_type = getattr(bt2, "_EventMessageConst",
                       getattr(bt2, "_EventMessage", None))
    applied = Counter()
    read = 0
    handles = defaultdict(set)          # field -> {value}
    handles_pid = defaultdict(set)      # field -> {(vpid, value)}
    level = log.level
    log.setLevel(logging.WARNING)
    try:
        for msg in _message_iterator(bridge_dirs):
            if not (evt_type and isinstance(msg, evt_type)):
                continue
            read += 1
            name = msg.event.name
            if name not in BRIDGE_EVENTS:
                continue
            field = _BRIDGE_HANDLES.get(name)
            if field is not None:
                try:
                    value = int(msg.event[field])
                    pid, _ = tc._extract_pid_tid(msg.event)
                    handles[field].add(value)
                    handles_pid[field].add((pid, value))
                except (KeyError, TypeError, ValueError):
                    pass
            if tc.consume_bridge_event(msg):
                applied[name] += 1
    finally:
        log.setLevel(level)

    if state.windows or state.watermark:
        raise RuntimeError("the creation session created windows: the "
                           "initialisation handlers must not touch the windows")

    return {
        "eventi_letti": read,
        "eventi_applicati": dict(sorted(applied.items())),
        "voci_caricate": {m: len(getattr(state, m)) for m in ATTRIBUTION_MAPS},
        "nodi_dal_ponte": dict(sorted(state.node_pid_map.items())),
        "pid_ambigui": sorted(state.ambiguous_pids),
        "manici": {
            field: {
                "distinti": len(handles[field]),
                "distinti_con_pid": len(handles_pid[field]),
                "collisioni_fra_processi":
                    len(handles_pid[field]) - len(handles[field]),
            }
            for field in sorted(handles)
        },
    }


# ═══════════════════════════════════════════════════════════════════════════
# Worker
# ═══════════════════════════════════════════════════════════════════════════

class _ListWriter:
    """Stands in for RollingCSVWriter so the flusher can be reused as is."""

    def __init__(self):
        self.rows = []

    def write_row(self, row):
        self.rows.append(row)

    def write_rows(self, rows):
        self.rows.extend(rows)

    def close(self):
        pass


def _build_state(config, t0_ns, clock_offset_ns, maps):
    state = SharedState(config)
    state.t0 = t0_ns
    state.clock_offset = clock_offset_ns
    for name in ATTRIBUTION_MAPS:
        seeded = maps.get(name)
        if seeded:
            getattr(state, name).update(seeded)
    state.ambiguous_pids.update(maps.get("ambiguous_pids", []))
    return state


def _process_slice(job):
    """Decode one time slice and return its finished rows.

    Runs in a separate process: everything it needs travels through `job`.
    """
    from .window_flusher import WindowFlusher

    config = job["config"]
    state = _build_state(config, job["t0_ns"], job["clock_offset_ns"],
                         job["maps"])
    try:
        n_events = _replay(state, job["trace_dirs"], job["begin_s"],
                           job["end_s"])
    except Exception as e:                      # noqa: BLE001
        return {"error": f"slice {job['index']}: {e}", "rows": [],
                "n_events": 0, "orphan_ends": 0}

    writer = _ListWriter()
    flusher = WindowFlusher(state, writer, None)
    # Only the windows that belong to this slice: the last one may be
    # incomplete because its events continue in the next slice, and the
    # worker that owns it will produce it.
    for wid in sorted(state.windows.keys()):
        if job["first_wid"] <= wid <= job["last_wid"]:
            flusher._flush_window(wid)

    return {
        "error": None,
        "rows": writer.rows,
        "n_events": n_events,
        "orphan_ends": len(state.active_callbacks),
        # By which route callbacks and takes were attributed (state.resolve_node).
        "via": {"cb": dict(state.stats["cb_via"]),
                "take": dict(state.stats["take_via"])},
    }


# ═══════════════════════════════════════════════════════════════════════════
# Merge
# ═══════════════════════════════════════════════════════════════════════════

def _read_existing(session_dir: Path):
    """Read the psutil rows written during the run, keyed by (window, node)."""
    # If the backups exist, they are the truth: they hold the psutil columns as the robot wrote them, with nothing recomputed.
    files = sorted(glob.glob(str(session_dir / "aggregated_*.csv.psutil_only")))
    if not files:
        files = sorted(glob.glob(str(session_dir / "aggregated_*.csv")))
    by_key, order = {}, []
    for f in files:
        with open(f) as fh:
            for row in csv.DictReader(fh):
                key = (row["window_id"], row["node_name"])
                if key not in by_key:
                    order.append(key)
                by_key[key] = row
    return files, by_key, order


def _set_cb_attr(row: dict, value: str):
    """Update the cb= part of attribution_source leaving the sys= part.

    The psutil columns of the row were written by the robot during the run, the cb part is filled by this module: each one declares its own half.
    """
    attr = str(row.get("attribution_source") or "cb=assente|sys=assente")
    parts = attr.split("|")
    sys_p = parts[1] if len(parts) > 1 else "sys=assente"
    row["attribution_source"] = f"cb={value}|{sys_p}"


def rename_unknown(maps: dict) -> int:
    """Replace the "unknown_<pid>" values of the maps with the name pid_node_map gives to that pid, and return how many entries were renamed.

    WHY. The creation session is loaded into a state that does not know the discovery via /proc: a process that in the creation session emits rcl_subscription_init, rcl_publisher_init or the timer chains but NOT an rcl_node_init (node born before the restart of the stack, or never restarted) is registered by resolve_for_registration as "unknown_<pid>", and that name stays hard-wired in the handle -> node maps for the whole run, even if the discovery of the run knows who it is: on one TIAGo Pro session /lifecycle_manager_navigation lost 20,000 callbacks per window to its "unknown_<pid>". Here, with the maps merged, the name of the discovery replaces the placeholder; for a pid the discovery does not know the placeholder stays.
    """
    pid_node = maps.get("pid_node_map") or {}
    n = 0

    def new(value):
        nonlocal n
        if isinstance(value, str) and value.startswith("unknown_"):
            try:
                pid = int(value[len("unknown_"):])
            except ValueError:
                return value
            name = pid_node.get(pid)
            # pid_node_map can itself say "unknown_<pid>": the discovery registers the traced processes without a name with that placeholder and session_info brings them here. It is not a rename: the name stays the placeholder, and it is not counted.
            if name and not is_placeholder(name):
                n += 1
                return name
        return value

    for m in ("subscription_node_map", "callback_node_map", "timer_node_map",
              "rmw_sub_node_map", "service_node_map", "node_handle_map"):
        d = maps.get(m) or {}
        for k, v in d.items():
            d[k] = new(v)
    d = maps.get("publisher_map") or {}
    for k, v in d.items():
        if isinstance(v, tuple) and len(v) == 2:
            d[k] = (new(v[0]), v[1])
    return n


def _set_attr_part(row: dict, key: str, value: str):
    """Rewrite the `key=` part of attribution_source leaving the others (cb=, pub=, sys=) in their place and in their order."""
    attr = str(row.get("attribution_source") or "cb=assente|sys=assente")
    parts = attr.split("|")
    found = False
    for i, p in enumerate(parts):
        if p.startswith(key + "="):
            parts[i] = f"{key}={value}"
            found = True
    if not found:
        parts.append(f"{key}={value}")
    row["attribution_source"] = "|".join(parts)


def pid_valid_at_window(node_history: list, t_ns: int):
    """The pid of a node at an instant: the last history entry born before it.

    node_history is the list of entries {pid, `da_quando_ns`} of a name, in order of birth (pid_history_from_tracepoints). Returns None if at that instant no tracepoint had seen the node yet (all the entries come after): the caller leaves the row as it is, because it has no better truth than the one written by the robot.

    The creation session covers the whole block, the vendor's metrics daemon (/statsdcc) restarts by itself 2-5 times per block and the background scenario (/orchestrator_v2) is reborn at every run, so the same name has several pids in it; with "the last one wins" the earlier runs would lose their psutil values (on one block 500 windows for /statsdcc and 587 for /orchestrator_v2).
    """
    pid = None
    for entry in node_history:
        if int(entry["da_quando_ns"]) <= t_ns:
            pid = int(entry["pid"])
        else:
            break
    return pid


def pid_history_from_tracepoints(*states) -> dict:
    """Merge the name -> [(pid, da_quando_ns)] histories of several SharedState.

    The creation session and then the seed of the run come in, in the given order; only the tracepoint entries remain (source "tracepoint_init"), because the discovery via /proc is exactly the match the tracepoints must correct and cannot be a witness of itself. Every list comes out sorted by birth; the same init seen by both sessions appears once.
    """
    history = defaultdict(list)
    for st in states:
        for name, entries in st.node_pid_history.items():
            for v in entries:
                if v.get("fonte") != "tracepoint_init":
                    continue
                history[name].append({"pid": int(v["pid"]),
                                      "da_quando_ns": int(v["da_quando_ns"])})
    for name, entries in history.items():
        entries.sort(key=lambda v: v["da_quando_ns"])
        compact = []
        for v in entries:
            if compact and compact[-1]["pid"] == v["pid"]:
                continue
            compact.append(v)
        history[name] = compact
    return dict(history)


def _bridge_psutil_label(pid, names_per_pid) -> str:
    """sys= of a row whose psutil values are copied from the donor row of process `pid`: "psutil_diretto_ponte" if that pid hosts ONE node name only (placeholders excluded), "psutil_condiviso_ponte" if it hosts more than one or if the count is not known, so that a single-node process whose pid the discovery got wrong does not come out shared."""
    try:
        pid_i = int(pid)
    except (TypeError, ValueError):
        return "psutil_condiviso_ponte"
    if names_per_pid and names_per_pid.get(pid_i) == 1:
        return "psutil_diretto_ponte"
    return "psutil_condiviso_ponte"


def correct_pids_from_bridge(by_key, tracepoint_nodes: dict,
                             discovery_mismatch: dict, honesty: bool,
                             history: dict = None, t0_ns: int = None,
                             window_ns: int = None,
                             names_per_pid: dict = None,
                             discovery_history: dict = None) -> dict:
    """The name -> vpid map of the tracepoints wins over the PID of the discovery.

    Exception: the creation session can be STALE for a name, when the new process lost its own rcl_node_init (the registration with the tracer arrived after the event: the background scenario, /orchestrator_v2, restarted at every run). Then the tracepoint history stops at the last pid seen (the one of the previous run, dead), while the discovery found the new pid. With `discovery_history` (name -> [{pid, `da_quando_ns`}] from node_pid_map.json of the collector) a row is left with the pid of the discovery and its psutil values, and counted in `righe_ponte_stantio`, when both hold in its window: the process of the last init has no sampled row in the window (no donor: it is dead), and the discovery found the pid of the row after that init and by the end of the window. The time of a discovery entry is the time of the scan, not the birth of the process, so it cannot decide alone: a launcher matched by substring at the start of the session is also found after the init of the node it names, while the process of that init is alive and sampled under another name (the /controller_manager and /laser case on the TIAGo); there the row is corrected like any other. Without this rule all the rows of a run with a dead process (160 in one simulation run) would end up with the pid of the dead process and the psutil emptied.

    For every row of a node in `discovery_mismatch` (vpid of the tracepoints, bridge plus rcl_node_init of the run, different from the PID the discovery wrote in session_info) whose pid is EXACTLY the one of the discovery:
      - pid <- vpid;
      - the psutil columns of the row measured ANOTHER process (the one the discovery had matched, by substring or otherwise): if in the same window there is a row sampled on process vpid, they are copied from there and the row declares `sys=psutil_condiviso_ponte` (they are the metrics of the process, identical on every name that shares it: the definition of `psutil_condiviso`); otherwise they are emptied and the row declares `sys=assente_ponte`.
    The rows ADDED by the merge (node seen only in the trace, never sampled) already have the vpid and empty psutil: if the donor row exists they are filled in the same way (`sys=psutil_condiviso_ponte`). The donor row keeps its own label: a `psutil_diretto` row stays the row on which the process was sampled during the run, even when the creation session puts other names on the same process.

    A row of the same node with a pid that is neither the vpid nor the one of the discovery (a node reborn during the run and matched again by the rediscovery) is NOT touched: it is counted as `righe_pid_non_riconosciuto`. The vpid of the creation session holds for the boot, not for a process reborn later.

    With schema 1 (honesty=False) there is nowhere to declare the correction, so nothing is touched: the rows that WOULD be corrected are counted and written in the log and in ponte.json.

    Placeholder donor. The collector also samples the traced processes without a name, under the name "unknown_<pid>" (discovery.discover_traced_processes): on a TIAGo Pro baseline the unknown_<pid> row of ros2_control_node has the psutil values of that process, and here it is a donor like the others, so the rows of the 37 nodes of the creation session with that vpid are filled (`righe_aggiunte_riempite`) and those of the corrected nodes are copied (`righe_psutil_copiate`) instead of being emptied: `righe_psutil_svuotate` drops to 0 when the placeholder row exists. With `names_per_pid` (pid -> how many real names share it) the label is `psutil_diretto_ponte` for a single-node pid and `psutil_condiviso_ponte` otherwise. In practice, with schema 2, the placeholder row has already been spread over the names of its pid BEFORE the merge (spread_placeholders) and the named rows created that way act as donors here; the placeholder-donor branch remains for schema 1 and for the tests.

    With `history` (name -> [{pid, `da_quando_ns`}], pid_history_from_tracepoints) the vpid is not the last one seen but the one valid AT THE WINDOW: the last one born before the start of the window (t0_ns + window_id * window_ns). With the creation session, which precedes t0, all the t_init of a node never reborn come before: the most recent holds, as without history. For a node reborn during the block (/statsdcc) or at every run (/orchestrator_v2) the new pid holds from its window on and the rows of the earlier windows keep the old pid and their psutil values. In the window in which the node is reborn two processes are alive: the row keeps the pid the robot wrote if it is one of the two (born at the start or at the end of the window). If at that window no tracepoint had seen the node yet (history all after) the row stays as it is and is counted in `righe_prima_della_nascita`. A row with a HISTORICAL pid of the node but not valid at the window (the rows added by the merge carry the last pid of the map) is corrected like those of the discovery, and is also counted in `righe_pid_storico_corretto`.
    """
    result = {"righe_pid_corrette": 0, "righe_psutil_copiate": 0,
              "righe_psutil_svuotate": 0, "righe_aggiunte_riempite": 0,
              "righe_pid_non_riconosciuto": 0,
              "righe_da_correggere_schema1": 0,
              "righe_prima_della_nascita": 0,
              "righe_pid_storico_corretto": 0, "righe_ponte_stantio": 0,
              "nodi_corretti": {}}
    if not tracepoint_nodes and not history:
        return result
    discovery_history = discovery_history or {}
    use_history = bool(history) and t0_ns is not None and bool(window_ns)

    # Donors: (window, pid) -> copy of the psutil columns of a row sampled on that pid. A copy and not a reference: a donor row could itself be corrected later in the loop.
    donors = {}
    for (wid, _name), r in by_key.items():
        pid = str(r.get("pid", ""))
        if pid in ("", "0") or str(r.get("cpu_pct_mean", "")) == "":
            continue
        donors.setdefault((wid, pid), {c: r.get(c, "") for c in PSUTIL_FIELDS})

    nodes = Counter()
    for (wid, name), r in by_key.items():
        node_history = history.get(name) if use_history else None
        if node_history:
            start = t0_ns + int(wid) * window_ns
            vpid = pid_valid_at_window(node_history, start)
            if vpid is None:
                result["righe_prima_della_nascita"] += 1
                continue
            # Rebirth window: the pid of the start and the one of the end are both alive.
            valid = {str(vpid),
                     str(pid_valid_at_window(node_history,
                                             start + window_ns))}
            historical_pids = {str(v["pid"]) for v in node_history}
        else:
            vpid = tracepoint_nodes.get(name)
            if not vpid or vpid <= 0:
                continue
            valid = {str(vpid)}
            historical_pids = set(valid)
        row_pid = str(r.get("pid", ""))
        psutil_full = str(r.get("cpu_pct_mean", "")) != ""
        if row_pid in valid:
            if psutil_full or not honesty:
                continue
            donor = donors.get((wid, row_pid))
            if donor is None:
                continue
            for c in PSUTIL_FIELDS:
                r[c] = donor[c]
            _set_attr_part(r, "sys",
                           _bridge_psutil_label(row_pid, names_per_pid))
            result["righe_aggiunte_riempite"] += 1
            continue
        expected = discovery_mismatch.get(name, {}).get("pid_discovery")
        if row_pid not in ("", "0") and str(expected) != row_pid \
                and row_pid not in historical_pids:
            result["righe_pid_non_riconosciuto"] += 1
            continue
        donor = donors.get((wid, str(vpid)))
        if node_history and row_pid not in ("", "0") and donor is None:
            disc_seen = [int(v["da_quando_ns"]) for v in
                         discovery_history.get(name, [])
                         if str(v.get("pid")) == row_pid
                         and v.get("da_quando_ns") is not None]
            # The init valid at this window is the last one BEFORE its start (the creation session covers the whole block: the inits of the later runs do not matter). The time of a discovery entry is the time of the scan that found the pid, not the birth of the process: a launcher started at boot is also found minutes after the init. So the scan time only says that the discovery found the pid of the row after that init and by the end of the window; the evidence that the creation session is stale is that the process of the init has no sample in this window (no donor row, checked above): it is dead.
            valid_init = max((int(v["da_quando_ns"]) for v in node_history
                              if int(v["da_quando_ns"]) <= start),
                             default=None)
            if disc_seen and valid_init is not None and \
                    valid_init < min(disc_seen) <= start + window_ns:
                result["righe_ponte_stantio"] += 1
                continue
        if not honesty:
            result["righe_da_correggere_schema1"] += 1
            nodes[name] += 1
            continue
        if donor is not None:
            for c in PSUTIL_FIELDS:
                r[c] = donor[c]
            _set_attr_part(r, "sys",
                           _bridge_psutil_label(vpid, names_per_pid))
            result["righe_psutil_copiate"] += 1
        elif psutil_full:
            for c in PSUTIL_FIELDS:
                r[c] = ""
            _set_attr_part(r, "sys", "assente_ponte")
            result["righe_psutil_svuotate"] += 1
        r["pid"] = vpid
        result["righe_pid_corrette"] += 1
        if row_pid in historical_pids:
            result["righe_pid_storico_corretto"] += 1
        nodes[name] += 1
    result["nodi_corretti"] = dict(sorted(nodes.items()))
    return result


def names_on_pid_at_window(pid: int, start_ns: int, window_ns: int,
                           history: dict, tracepoint_nodes: dict) -> set:
    """The node names that the tracepoints put on process `pid` in a window: those whose pid valid at the start OR at the end of the window (pid_valid_at_window, the rebirth window has two live processes) is `pid`. Without history (tracepoints of the seed only, without time) the name -> last vpid map holds."""
    if history:
        names = set()
        for n, entries in history.items():
            if pid_valid_at_window(entries, start_ns) == pid or \
                    pid_valid_at_window(entries, start_ns + window_ns) == pid:
                names.add(n)
        return names
    return {n for n, p in (tracepoint_nodes or {}).items() if p == pid}


def _detach_processes_without_node(by_key, order, explained_pids: set,
                                   session_dir, columns) -> dict:
    """Remove from the aggregate the unknown_<pid> rows of the processes that no tracepoint explains and that NEVER have a trace channel in the whole session (cb_count, pub_count, take_count always empty or zero), and write them to <session_dir>/processi_senza_nodo.csv with the same columns. A placeholder with even a single window of trace stays: it is a real anonymous node (a process with events but without rcl_node_init in the bridge, for example our background load when its registration with the tracer arrives late), and the gate counts it."""
    explained = {int(p) for p in explained_pids}
    per_pid = {}
    for key in by_key:
        pid = placeholder_pid(key[1])
        if pid is None or pid in explained:
            continue
        per_pid.setdefault(pid, []).append(key)
    to_remove = []
    removed_pids = []
    for pid, keys in sorted(per_pid.items()):
        with_trace = any(
            str(by_key[k].get(c, "")) not in ("", "0", "0.0")
            for k in keys for c in ("cb_count", "pub_count", "take_count"))
        if with_trace:
            continue
        removed_pids.append(pid)
        to_remove.extend(keys)
    result = {"pid_segnaposto_senza_nodo": removed_pids,
              "righe_segnaposto_senza_nodo_tolte": len(to_remove)}
    if not to_remove:
        return result
    removed = set(to_remove)
    rows = [by_key[k] for k in order if k in removed]
    with open(Path(session_dir) / "processi_senza_nodo.csv", "w",
              newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in columns})
    for k in to_remove:
        del by_key[k]
    order[:] = [k for k in order if k not in removed]
    return result


def spread_placeholders(by_key, order, explained_pids: set, history: dict,
                        tracepoint_nodes: dict, t0_ns: int, window_ns: int) -> dict:
    """The "unknown_<pid>" rows of the processes that the tracepoints explain pass to the names of that process, window by window.

    WHY. The collector writes a psutil row for every traced process without a name (the placeholder). With the creation session that process has a name, or thirty-seven, and its system metrics belong to the process, identical for every name that shares it (the definition of `psutil_condiviso`). Here, BEFORE the merge with the trace, for every placeholder row (window w, pid P) the names valid on P in w are taken (names_on_pid_at_window) and:
      - if the row (w, name) does not exist, it is CREATED with the psutil values of the placeholder (it is what a discovery by name would have written: the node exists, the process is sampled, the trace channel will be decided by the merge, with the live-channel rule: measured zero or NA);
      - if it exists with empty psutil (it does not happen before the merge, but the function is idempotent), it is filled;
      - if it exists and is full, it is left alone: they are already the same measurements.
    The label is `psutil_diretto_ponte` with a single name on the pid at the window, `psutil_condiviso_ponte` with more than one. The placeholder row is then removed: its substance lives in the named rows, and a name that is not a node must not enter the dataset. Without this step single-node processes that emit no events in a short session (node_checker, add_analyzer, the ros2cli daemon in a simulation container) would lose their measured psutil rows.

    These stay as they were, and are counted: the placeholder rows with trace events of their own (in disk mode it does not happen: the trace columns are written by the merge, later) and those whose pid has no valid name at the window (`righe_segnaposto_senza_nome_alla_finestra`: the pid is explained only in other windows). A placeholder on a pid that no tracepoint explains does not go through here: it is a traced process of which only the pid is known.
    """
    result = {"righe_segnaposto_sparse": 0, "righe_nominate_create": 0,
              "righe_nominate_riempite": 0, "righe_nominate_gia_piene": 0,
              "righe_nominate_ricorrette": 0,
              "righe_segnaposto_senza_nome_alla_finestra": 0,
              "righe_segnaposto_con_traccia_tenute": 0,
              "pid_segnaposto_sparsi": []}
    if not explained_pids:
        return result
    explained = {int(p) for p in explained_pids}
    to_remove = []
    spread = set()
    for key in list(by_key):
        wid, name = key
        pid = placeholder_pid(name)
        if pid is None or pid not in explained:
            continue
        r = by_key[key]
        if any(str(r.get(c, "")) not in ("", "0", "0.0")
               for c in ("cb_count", "pub_count", "take_count")):
            result["righe_segnaposto_con_traccia_tenute"] += 1
            continue
        start = t0_ns + int(wid) * window_ns
        names = names_on_pid_at_window(pid, start, window_ns, history,
                                       tracepoint_nodes)
        names.discard(name)
        if not names:
            result["righe_segnaposto_senza_nome_alla_finestra"] += 1
            continue
        label = ("psutil_diretto_ponte" if len(names) == 1
                 else "psutil_condiviso_ponte")
        for n in sorted(names):
            k = (wid, n)
            dest = by_key.get(k)
            if dest is None:
                dest = dict(r)
                dest["node_name"] = n
                dest["pid"] = pid
                _set_attr_part(dest, "sys", label)
                by_key[k] = dest
                order.append(k)
                result["righe_nominate_create"] += 1
            elif str(dest.get("cpu_pct_mean", "")) == "":
                for c in PSUTIL_FIELDS:
                    dest[c] = r.get(c, "")
                # The copied psutil values belong to process `pid`: the row must say so, otherwise a stale pid written by the robot (reborn node) makes correct_pids_from_bridge empty the row.
                dest["pid"] = pid
                _set_attr_part(dest, "sys", label)
                result["righe_nominate_riempite"] += 1
            elif str(dest.get("pid", "")) != str(pid):
                # The named row exists and is full, but of ANOTHER process: it is the wrong pid of the discovery (in a simulation block /head_controller/incrementer was written with the pid of its neighbour, while the tracepoints put it on a process that had only the placeholder row). If it were left "already full" here, the placeholder would be removed and the psutil values of the right process would disappear: correct_pids_from_bridge would no longer find the donor and would empty the row (267 rows over 3 nodes in that baseline). The psutil values of the placeholder are those of the process the tracepoints indicate: they win, and the pid with them.
                for c in PSUTIL_FIELDS:
                    dest[c] = r.get(c, "")
                dest["pid"] = pid
                _set_attr_part(dest, "sys", label)
                result["righe_nominate_ricorrette"] += 1
            else:
                result["righe_nominate_gia_piene"] += 1
        to_remove.append(key)
        spread.add(pid)
    for key in to_remove:
        del by_key[key]
    if to_remove:
        removed = set(to_remove)
        order[:] = [k for k in order if k not in removed]
    result["righe_segnaposto_sparse"] = len(to_remove)
    result["pid_segnaposto_sparsi"] = sorted(spread)
    return result


def _merge(by_key, order, trace_rows, columns=AGG_COLUMNS, honesty=False):
    """Overwrite the trace columns, keeping everything psutil measured."""
    filled = added = 0
    for row in trace_rows:
        key = (str(row["window_id"]), row["node_name"])
        target = by_key.get(key)
        if target is None:
            # A node seen in the trace but never sampled by psutil, typically
            # one that died before the first /proc scan. Keep it: its callback
            # metrics are real, the psutil columns stay at zero (or NA with
            # schema 2, which is what they are).
            target = {c: row.get(c, 0) for c in columns}
            by_key[key] = target
            order.append(key)
            added += 1
            continue
        for c in TRACE_COLUMNS:
            target[c] = row.get(c, 0)
        if honesty and "attribution_source" in row:
            attr = str(row.get("attribution_source") or "")
            cb_val = attr.split("|")[0][3:] if attr.startswith("cb=") \
                else "lttng_ust"
            _set_cb_attr(target, cb_val)
        if str(target.get("pid", "0")) in ("", "0"):
            target["pid"] = row.get("pid", 0)
        filled += 1

    if honesty:
        # Measured silence: during the recording in disk mode nobody decodes the trace, so the rows of the robot have cb NA. Now the trace has been read entirely: a node that emitted callbacks somewhere in the session has a live channel, and its windows without events are MEASURED zeros, not absence.
        nodes_cb, nodes_pub, nodes_take = set(), set(), set()
        for r in trace_rows:
            if str(r.get("cb_count", "")) not in ("", "0", "0.0"):
                nodes_cb.add(r["node_name"])
            if str(r.get("pub_count", "")) not in ("", "0", "0.0"):
                nodes_pub.add(r["node_name"])
            if str(r.get("take_count", "")) not in ("", "0", "0.0"):
                nodes_take.add(r["node_name"])
        for key, target in by_key.items():
            name = key[1]
            if name in nodes_cb and str(target.get("cb_count", "")) == "":
                target["cb_count"] = 0
                target["cb_cpu_time_us"] = 0
                target["cb_cpu_share"] = 0
                _set_cb_attr(target, "lttng_ust")
            if name in nodes_pub and str(target.get("pub_count", "")) == "":
                target["pub_count"] = 0
                _set_cb_attr(target, "lttng_ust")
            # Same rule for the take: if the node took at least one message somewhere in the session, the channel is alive and its windows without takes are worth a MEASURED zero. Not the latency: it stays empty, because the mean of zero messages does not exist.
            if name in nodes_take and str(target.get("take_count", "")) == "":
                target["take_count"] = 0
    return filled, added


def read_observations(jsonl_path):
    """Read osservatore.jsonl and sum the counts per (window, node).

    Only the lines of `tipo` "conteggio" with a unique attribution enter: with several publishers the count stays at topic level and is not split (no invented divisions). A partial line (observer started halfway through the window, cap exceeded, stop halfway through the window) invalidates the whole (window, node) pair: a node can publish on several topics and a sum with a truncated addend would look like a measurement without being one. For the same reason a cut by cap invalidates the node also for the windows AFTER the cut: from there on one of its topics is no longer observed and the sum of the others would be truncated without declaring it.
    """
    per_node = defaultdict(int)
    partials = set()
    cuts = {}      # publisher -> first window of the cut by cap
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if d.get("tipo") != "conteggio":
                continue
            if d.get("attribuzione") != "univoca" or not d.get("publisher"):
                continue
            key = (str(d["window_id"]), d["publisher"])
            if d.get("tetto_superato"):
                w = int(d["window_id"])
                prev = cuts.get(d["publisher"])
                cuts[d["publisher"]] = w if prev is None else min(prev, w)
            if d.get("parziale"):
                partials.add(key)
                continue
            per_node[key] += int(d.get("conteggio", 0))
    for key in partials:
        per_node.pop(key, None)
    for key in list(per_node):
        wid, publisher = key
        if publisher in cuts and int(wid) >= cuts[publisher]:
            del per_node[key]
    return dict(per_node)


def merge_observer(by_key, per_node):
    """Fill pub_count from the observed count and declare the third field.

    Rules:
      - the trace always wins: a pub_count cell already measured (a number, zero included) stays its own and is declared `pub=lttng_ust`;
      - the observer fills ONLY the row of a node with the trace channel absent (`cb=assente`) and the pub_count cell empty, when a count with a unique attribution exists for that window: `pub=osservato`;
      - everything else is `pub=assente`.
    attribution_source switches to the three-field format "cb=...|pub=...|sys=..." on ALL the rows, so inside a file there is only one format. It must be called only if osservatore.jsonl exists: without an observer the format stays at two fields.
    """
    filled = 0
    for key, row in by_key.items():
        attr = str(row.get("attribution_source") or "cb=assente|sys=assente")
        parts = attr.split("|")
        cb_p = parts[0] if parts and parts[0].startswith("cb=") else "cb=assente"
        sys_p = next((p for p in parts if p.startswith("sys=")), "sys=assente")
        pub_already = next((p for p in parts if p.startswith("pub=")), None)

        cell_empty = str(row.get("pub_count", "")) == ""
        if not cell_empty:
            pub_p = pub_already or "pub=lttng_ust"
        elif cb_p == "cb=assente" and key in per_node:
            row["pub_count"] = per_node[key]
            pub_p = "pub=osservato"
            filled += 1
        else:
            pub_p = pub_already or "pub=assente"
        row["attribution_source"] = f"{cb_p}|{pub_p}|{sys_p}"
    return filled


# The six machine columns (global CPU and RAM, load, frequency) are equal for all the rows of a window: the flusher writes them live for the sampled nodes. The rows that the creation session adds or fills for the nodes without a discovery of their own would have them EMPTY (23.7 per cent of the rows on the TIAGo Pro, 40 per cent on the TIAGo, 18 per cent in simulation), and a model reading global_* would see a striped hole. Here, after everything else, every window lends its values to the rows that do not have them.
GLOBAL_FIELDS = ("global_cpu_pct", "global_ram_pct", "global_ram_avail_mb",
                 "load_avg_1m", "load_avg_5m", "cpu_freq_ghz")


def fill_machine_columns(by_key, fields=GLOBAL_FIELDS):
    """Copy the machine columns, per window, into the rows that have them empty.

    Returns the number of rows filled. A window without any full row stays as it is (nothing is invented).
    """
    donors = {}
    for (wid, _name), r in by_key.items():
        if wid in donors:
            continue
        if all(str(r.get(c, "")) != "" for c in fields):
            donors[wid] = {c: r[c] for c in fields}
    filled = 0
    for (wid, _name), r in by_key.items():
        d = donors.get(wid)
        if d is None or all(str(r.get(c, "")) != "" for c in fields):
            continue
        for c in fields:
            if str(r.get(c, "")) == "":
                r[c] = d[c]
        filled += 1
    return filled


def _write_back(files, by_key, order, session_dir: Path, columns=AGG_COLUMNS):
    """Rewrite the aggregated CSVs, one file to keep it simple to read back."""
    for f in files:
        if f.endswith(".psutil_only"):
            continue          # already a backup, it stays where it is
        backup = f + ".psutil_only"
        if os.path.exists(backup):
            # Rerun on the same session: the existing backup is the only copy of the psutil columns as the robot wrote them. Overwriting it with an already processed file would lose them.
            os.remove(f)
        else:
            os.replace(f, backup)
    out = session_dir / "aggregated_000.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for key in sorted(order, key=lambda k: (int(k[0]), k[1])):
            w.writerow(by_key[key])
    return out


def session_schema_2(config: dict) -> bool:
    """Whether a session is output schema 2, from the configuration in its session_info.json.

    A session recorded with `onesta` enabled has the schema 2 columns and the empty cells, and the postprocess rewrites it with the same schema. A session without the key is read as schema 1, and the log says so: the data deposit translates the key to `honesty`, and a session in that format would otherwise be read as schema 1 without a word.
    """
    o = config.get("onesta")
    if o is None:
        if "honesty" in config:
            log.warning("session_info.json has the names of the data deposit "
                        "(`honesty` instead of `onesta`): the postprocess reads the "
                        "names the collector writes (docs/collector/DOCUMENTATION.md, section "
                        "11), so this session is read as schema 1 and the schema 2 "
                        "columns are lost. Restore the names of the collector first.")
        else:
            log.warning("session_info.json has no `onesta` section: the session is "
                        "read as output schema 1 (41 columns, zero where nothing "
                        "was measured)")
        return False
    return o if isinstance(o, bool) else bool(o.get("enabled"))


def deposit_column_names(row: dict) -> list:
    """The column names of the data deposit found in a row read from the aggregate: the deposit renames the two page-fault columns, and the postprocess writes the names of the collector."""
    return [c for c in ("majflt_per_s", "minflt_per_s") if c in row]


# ═══════════════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════════════

def main(argv=None):
    logging.basicConfig(
        level=logging.INFO, format="[%(asctime)s] %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S")

    p = argparse.ArgumentParser(
        description="Fill the trace columns of a disk-mode session.")
    p.add_argument("session_dir", help="directory containing ctf/ and the CSVs")
    p.add_argument("--jobs", type=int, default=0,
                   help="parallel workers (default: cores - RESERVED_CORES)")
    p.add_argument("--slice-factor", type=int, default=1,
                   help="slices per worker. On a 9.7 GB trace 1 is best, "
                        "see the comment on n_slices")
    p.add_argument("--seed-seconds", type=float, default=15.0,
                   help="sequential pass to build the attribution maps")
    p.add_argument("--ponte", type=str, default=None,
                   help="session_dir or ctf folder of the creation session "
                        "of the same boot (*_init events of the restart "
                        "of the stack): consumed before the run, maps only")
    args = p.parse_args(argv)

    session_dir = Path(args.session_dir).expanduser().resolve()
    info_path = session_dir / "session_info.json"
    if not info_path.is_file():
        log.error("session_info.json not found in %s", session_dir)
        return 1
    info = json.loads(info_path.read_text())

    if "t0_ns" not in info:
        log.error("session_info.json has no t0_ns: this session was recorded "
                  "with an older collector and its window grid cannot be "
                  "reproduced. Re-record with capture_mode=disk.")
        return 1

    ctf_root = session_dir / "ctf"
    trace_dirs = find_trace_dirs(ctf_root)
    if not trace_dirs:
        if info.get("trace_enabled", True) is False:
            # Session recorded with --no-trace (trace.enabled=false): nothing to decode, and the CSVs with only the system columns are already the final result. Exit 0 and no file touched.
            log.info("session without a trace by choice (trace_enabled=false, "
                     "reason: %s): nothing to do, the CSVs stay as they are",
                     info.get("trace_disabled_reason", "not declared"))
            return 0
        log.error("no CTF trace under %s (was capture_mode=disk?)", ctf_root)
        return 1
    log.info("trace: %s", ", ".join(trace_dirs))

    config = copy.deepcopy(info["config"])
    config["save_mode"] = "aggregated"      # never buffer raw events offline
    honesty_enabled = session_schema_2(config)
    columns = AGG_COLUMNS_V2 if honesty_enabled else AGG_COLUMNS
    t0_ns = int(info["t0_ns"])
    window_ns = int(config["window_seconds"]) * 1_000_000_000
    try:
        clock_offset_ns = detect_clock_offset(
            trace_dirs, t0_ns, int(info.get("clock_offset_ns", 0)))
    except Exception as e:                      # noqa: BLE001
        log.error("could not read the trace: %s", e)
        return 1

    files, by_key, order = _read_existing(session_dir)
    if not by_key:
        log.error("no aggregated_*.csv in %s", session_dir)
        return 1
    renamed = deposit_column_names(next(iter(by_key.values())))
    if renamed:
        log.warning("the aggregate has the column names of the data deposit (%s): "
                    "the postprocess writes the names of the collector (majflt_al_s, "
                    "minflt_al_s), so these columns would come out empty. Restore the "
                    "names of the collector first.", ", ".join(renamed))
    wids = sorted({int(k[0]) for k in by_key})
    first_wid, last_wid = wids[0], wids[-1]
    log.info("windows %d-%d, %d psutil rows", first_wid, last_wid, len(by_key))

    # ── Creation session: the maps of the boot, before anything else ──
    t_start = time.time()
    bridge_maps = {}
    bridge_report = None
    bridge_state = None
    if args.ponte:
        bridge_dirs = find_bridge_dirs(args.ponte)
        if not bridge_dirs:
            log.error("--ponte %s: no CTF trace found", args.ponte)
            return 1
        log.info("bridge: %s", ", ".join(bridge_dirs))
        bridge_state = _build_state(config, t0_ns, clock_offset_ns, {})
        try:
            bridge_report = load_bridge(bridge_state, bridge_dirs)
        except Exception as e:                  # noqa: BLE001
            log.error("bridge not readable: %s", e)
            return 1
        bridge_report["ponte"] = [str(Path(d)) for d in bridge_dirs]
        bridge_maps = {name: dict(getattr(bridge_state, name))
                       for name in ATTRIBUTION_MAPS}
        bridge_maps["ambiguous_pids"] = sorted(bridge_state.ambiguous_pids)
        log.info("bridge: %d events read, %d applied, %d nodes with vpid, "
                 "%d node_handle, %d subscription, %d rmw_sub, %d callback, "
                 "%d timer, %d services, in %.0fs",
                 bridge_report["eventi_letti"],
                 sum(bridge_report["eventi_applicati"].values()),
                 len(bridge_state.node_pid_map),
                 len(bridge_state.node_handle_map),
                 len(bridge_state.subscription_node_map),
                 len(bridge_state.rmw_sub_node_map),
                 len(bridge_state.callback_node_map),
                 len(bridge_state.timer_node_map),
                 len(bridge_state.service_node_map),
                 time.time() - t_start)
        for field, m in bridge_report["manici"].items():
            if m["collisioni_fra_processi"]:
                log.warning("bridge: %s reused by several processes in %d cases "
                            "(the maps are by value, not by (pid, "
                            "value)): ambiguous attribution for those entries",
                            field, m["collisioni_fra_processi"])

    # ── Seed pass: build the attribution maps ──
    # It starts from the maps of the creation session: the *_init events of the run (nodes reborn during the run) are more recent and overwrite its entries.
    seed_state = _build_state(config, t0_ns, clock_offset_ns, bridge_maps)
    begin_s = (t0_ns + first_wid * window_ns) / 1e9
    log.info("seed pass over the first %.0fs to map nodes and handles...",
             args.seed_seconds)
    try:
        n_seed = _replay(seed_state, trace_dirs, begin_s,
                         begin_s + args.seed_seconds)
    except Exception as e:                      # noqa: BLE001
        log.error("seed pass failed: %s", e)
        return 1
    maps = {name: dict(getattr(seed_state, name)) for name in ATTRIBUTION_MAPS}
    ambiguous = set(seed_state.ambiguous_pids)

    # Name -> vpid from the TRACEPOINTS (creation session plus rcl_node_init of the seed): at this point seed_state.node_pid_map contains only those, because the discovery comes in below. It is the truth about the process of a node and wins over the match via /proc.
    tracepoint_nodes = dict(seed_state.node_pid_map)
    discovery_mismatch = {}
    # Name -> [(pid, `da_quando_ns`)] from the tracepoints, creation session and seed: it says which pid was valid in every window. The nodes reborn after the seed and outside the creation session are not there: their rows stay as the robot wrote them (`righe_pid_non_riconosciuto`).
    history = pid_history_from_tracepoints(
        *([bridge_state] if bridge_state is not None else []), seed_state)

    # Seed from the /proc scan done during the run. On a robot without a creation session this is the ONLY source of attribution: the nodes are started at boot, long before the capture, so their rcl_node_init never appears in the trace (on a TIAGo Pro 2 publishers in 12 million events).
    #
    # Both directions are needed. node_pid_map (name -> pid) is used to group
    # by process when computing cb_cpu_share; pid_node_map (pid -> name) is
    # what actually names an event's node. Seeding only the first left every
    # event as "unknown_<pid>": 30 rows matched out of 4078.
    # The pids that the tracepoints explain (current vpids plus the historical ones): an "unknown_<pid>" placeholder of the discovery on one of these does NOT enter the maps as a name, because the process has a real name (or many) from the creation session; its psutil row passes to those names, window by window (spread_placeholders). A placeholder on a pid that no tracepoint explains enters as before: it is the name resolve_node gives anyway to the events of that pid, so psutil and trace stay on the same row.
    explained_pids = {int(p) for p in tracepoint_nodes.values() if p}
    for entries in history.values():
        explained_pids.update(int(v["pid"]) for v in entries)
    explained_placeholders = {}
    for name, d in (info.get("nodes_discovered") or {}).items():
        pid = int(d.get("pid", 0) or 0)
        ph_pid = placeholder_pid(name)
        if ph_pid is not None and ph_pid in explained_pids:
            explained_placeholders[name] = ph_pid
            continue
        if name in tracepoint_nodes:
            # The tracepoint has already said the process: the discovery entry does not enter the maps. If it says a different PID it is a wrong match (substring inside a remap, the twist_mux case) and the rows written with that PID are corrected after the merge.
            # A discovery PID that is one of the HISTORICAL pids of the node (statsdcc reborn: the discovery saw the one of that time) is not a wrong match: the history decides it per window.
            historical = {v["pid"] for v in history.get(name, [])}
            if pid > 0 and pid != tracepoint_nodes[name] \
                    and pid not in historical:
                discovery_mismatch[name] = {"pid_discovery": pid,
                                            "vpid": tracepoint_nodes[name]}
            continue
        maps["node_pid_map"].setdefault(name, pid)
        if pid <= 0:
            continue
        other = maps["pid_node_map"].get(pid)
        if other is None:
            maps["pid_node_map"][pid] = name
        elif other != name:
            # Several nodes in one process (component containers are full of
            # them): the PID alone cannot say which one, so mark it and let
            # the topic-based resolution decide.
            ambiguous.add(pid)
    maps["ambiguous_pids"] = sorted(ambiguous)
    # How many real names (placeholders excluded) share every pid: it decides the `psutil_diretto_ponte` / `psutil_condiviso_ponte` label of the rows filled from the donor (correct_pids_from_bridge).
    names_per_pid = Counter(int(p) for n, p in maps["node_pid_map"].items()
                            if p and not is_placeholder(n))
    if explained_placeholders:
        log.info("%d unknown_<pid> placeholders of the discovery have their pid "
                 "explained by the tracepoints: they do not enter the maps, their "
                 "psutil values go to the nodes of the creation session: %s",
                 len(explained_placeholders),
                 ", ".join(sorted(explained_placeholders)))
    n_renamed = rename_unknown(maps)
    if n_renamed:
        log.info("%d map entries moved from unknown_<pid> to the name of the "
                 "discovery", n_renamed)
    if discovery_mismatch:
        log.warning("%d nodes with a discovery PID different from the vpid of the "
                    "tracepoint: %s", len(discovery_mismatch),
                    ", ".join(f"{n} {v['pid_discovery']}->{v['vpid']}"
                              for n, v in sorted(discovery_mismatch.items())))
    seed_s = time.time() - t_start
    log.info("seed: %d events in %.0fs, %d nodes, %d pid->node, %d ambiguous "
             "pids, %d publishers", n_seed, seed_s, len(maps["node_pid_map"]),
             len(maps["pid_node_map"]), len(maps["ambiguous_pids"]),
             len(maps["publisher_map"]))
    if len(maps["publisher_map"]) < 10:
        log.info("almost no *_init event in the trace: the nodes were already "
                 "running when the capture started, so attribution rests on "
                 "the PID map. Lower --seed-seconds, it is not paying for "
                 "itself here.")

    # ── Parallel pass ──
    jobs_n = args.jobs or max(1, (os.cpu_count() or 4) - RESERVED_CORES)
    total_windows = last_wid - first_wid + 1
    # One slice per worker, and no more. Finer slices do not balance the load here, as a 9.7 GB session of 361 windows shows:
    #
    #     31 slices / 32 workers -> 353s, 703k ev/s, 35 callbacks lost
    #     91 slices / 27 workers -> 620s, 413k ev/s, 124 callbacks lost
    #
    # Every slice pays three fixed costs: it reopens the trace and rebuilds its index, it decodes again the 2 seconds of lead-in needed to pair the callbacks across the boundary (8 million extra events with 91 slices), and it loses the callbacks that boundary splits. The balance gained repays none of the three.
    n_slices = min(total_windows, jobs_n * args.slice_factor)
    per_job = max(1, -(-total_windows // n_slices))     # ceil
    jobs = []
    for i, lo in enumerate(range(first_wid, last_wid + 1, per_job)):
        hi = min(lo + per_job - 1, last_wid)
        jobs.append({
            "index": i,
            "config": config,
            "t0_ns": t0_ns,
            "clock_offset_ns": clock_offset_ns,
            "maps": maps,
            "trace_dirs": trace_dirs,
            "first_wid": lo,
            "last_wid": hi,
            # A small lead-in so callbacks that began just before the slice
            # are still paired; their windows belong to the previous worker
            # and are filtered out by first_wid/last_wid.
            "begin_s": (t0_ns + lo * window_ns) / 1e9 - 2.0,
            "end_s": (t0_ns + (hi + 1) * window_ns) / 1e9,
        })
    log.info("%d slices of %d windows on %d workers", len(jobs), per_job,
             jobs_n)

    t_par0 = time.time()
    trace_rows, n_events, orphans, errors = [], 0, 0, []
    via = {"cb": Counter(), "take": Counter()}
    if jobs_n == 1 or len(jobs) == 1:
        results = [_process_slice(j) for j in jobs]
    else:
        with mp.get_context("spawn").Pool(processes=jobs_n) as pool:
            # chunksize=1: every worker takes the next slice as soon as it is free, instead of receiving a fixed block in advance.
            results = pool.map(_process_slice, jobs, chunksize=1)
    for r in results:
        if r["error"]:
            errors.append(r["error"])
            continue
        trace_rows.extend(r["rows"])
        n_events += r["n_events"]
        orphans += r["orphan_ends"]
        for k in ("cb", "take"):
            via[k].update(r.get("via", {}).get(k, {}))

    for e in errors:
        log.error("%s", e)
    if errors and not trace_rows:
        return 1

    par_s = time.time() - t_par0
    rate = n_events / par_s if par_s > 0 else 0
    log.info("parallel pass: %d events in %.0fs (%.0f ev/s, %.0fx a single "
             "core)", n_events, par_s, rate, rate / 23000.0)
    log.info("total %.0fs, of which %.0fs of sequential seed",
             time.time() - t_start, seed_s)

    for k in ("cb", "take"):
        tot = sum(via[k].values())
        if tot:
            log.info("attribution %s: %s (of %d)", k,
                     ", ".join(f"{v} {n} ({100.0 * n / tot:.1f}%)"
                               for v, n in via[k].most_common()), tot)

    # ── The placeholder rows of the explained processes pass to their names ──
    # Before the merge, so that the named rows receive the trace columns and the live-channel rule like all the others (schema 2 only: in schema 1 there is nowhere to declare it, and the rows stay as they are).
    placeholder_result = {}
    if honesty_enabled:
        placeholder_result = spread_placeholders(by_key, order, explained_pids, history,
                                                 tracepoint_nodes, t0_ns, window_ns)
        if placeholder_result["righe_segnaposto_sparse"]:
            log.info("%d unknown_<pid> rows spread over the names of the creation session (pids: "
                     "%s): %d named rows created, %d filled, %d already "
                     "full, %d corrected again (they had the wrong pid of the "
                     "discovery)", placeholder_result["righe_segnaposto_sparse"],
                     ", ".join(str(p) for p in placeholder_result["pid_segnaposto_sparsi"]),
                     placeholder_result["righe_nominate_create"],
                     placeholder_result["righe_nominate_riempite"],
                     placeholder_result["righe_nominate_gia_piene"],
                     placeholder_result["righe_nominate_ricorrette"])
        if placeholder_result["righe_segnaposto_senza_nome_alla_finestra"]:
            log.info("%d unknown_<pid> rows kept: no valid name on "
                     "that pid in that window",
                     placeholder_result["righe_segnaposto_senza_nome_alla_finestra"])
        if placeholder_result["righe_segnaposto_con_traccia_tenute"]:
            log.warning("%d unknown_<pid> rows with trace events of their own "
                        "on a pid that the tracepoints explain: kept, to "
                        "look at",
                        placeholder_result["righe_segnaposto_con_traccia_tenute"])

    filled, added = _merge(by_key, order, trace_rows, columns, honesty_enabled)

    # ── The vpid of the tracepoints wins over the PID of the discovery (P6) ──
    discovery_history = {}
    npm_file = session_dir / "node_pid_map.json"
    if npm_file.is_file():
        try:
            with open(npm_file) as fh:
                npm = json.load(fh)
            npm_nodes = npm.get("nodi", npm) if isinstance(npm, dict) else {}
            for n, entries in npm_nodes.items():
                if isinstance(entries, list):
                    discovery_history[n] = [v for v in entries if isinstance(v, dict)]
        except (OSError, ValueError) as e:
            log.warning("node_pid_map.json unreadable (%s): without the history "
                        "of the discovery a stale bridge cannot be recognised", e)
    pid_result = correct_pids_from_bridge(by_key, tracepoint_nodes,
                                          discovery_mismatch, honesty_enabled,
                                          history, t0_ns, window_ns,
                                          names_per_pid, discovery_history)
    if pid_result["righe_ponte_stantio"]:
        log.warning("%d rows left with the pid of the discovery: the creation "
                    "session is stale for those names (the process of the last "
                    "rcl_node_init has no sample in the window, and the discovery "
                    "found the pid of the row after that init: late registration "
                    "with the tracer)",
                    pid_result["righe_ponte_stantio"])
    if pid_result["righe_pid_corrette"] or pid_result["righe_aggiunte_riempite"]:
        log.warning("pids corrected by the tracepoints: %d rows over %d nodes "
                    "(psutil copied from the right process: %d, emptied: %d); "
                    "added rows filled with the psutil of the process: %d",
                    pid_result["righe_pid_corrette"],
                    len(pid_result["nodi_corretti"]),
                    pid_result["righe_psutil_copiate"],
                    pid_result["righe_psutil_svuotate"],
                    pid_result["righe_aggiunte_riempite"])
    if pid_result["righe_da_correggere_schema1"]:
        log.warning("schema 1: %d rows over %d nodes have the PID of the "
                    "discovery different from the vpid of the tracepoint and are NOT "
                    "corrected (no column where to declare it)",
                    pid_result["righe_da_correggere_schema1"],
                    len(pid_result["nodi_corretti"]))
    if pid_result["righe_pid_non_riconosciuto"]:
        log.info("%d rows with a pid that is neither the one of the discovery "
                 "nor the vpid of the tracepoint (node reborn during the run?): "
                 "left as they are", pid_result["righe_pid_non_riconosciuto"])

    # ── Merge of the publication observer (schema 2 only) ──
    # If the session has an osservatore.jsonl, the pub_count of the nodes without a trace channel (cb=assente) are filled from the observed count with a unique attribution, and attribution_source switches to three fields "cb=...|pub=...|sys=...". The trace always wins over the observation.
    obs_file = session_dir / "osservatore.jsonl"
    if honesty_enabled and obs_file.is_file():
        per_node = read_observations(obs_file)
        n_obs = merge_observer(by_key, per_node)
        log.info("observer: %d pub_count cells filled from the wire "
                 "(unique attribution); attribution_source with three fields",
                 n_obs)

    if bridge_report is not None:
        bridge_report.update({
            "schema_version": 2,
            "sessione": str(session_dir),
            "discovery_diversa": discovery_mismatch,
            "voci_rinominate_da_unknown": n_renamed,
            # unknown_<pid> placeholders of the discovery (traced processes without a name) whose pid the tracepoints explain: psutil donors, then absorbed.
            "segnaposto_spiegati_dal_ponte": dict(sorted(
                explained_placeholders.items())),
            "righe": {**{k: v for k, v in pid_result.items()
                         if k != "nodi_corretti"},
                      **{k: v for k, v in placeholder_result.items()
                         if k != "pid_segnaposto_sparsi"}},
            "pid_segnaposto_sparsi": placeholder_result.get("pid_segnaposto_sparsi", []),
            "nodi_corretti": pid_result["nodi_corretti"],
            # The map with time: name -> [(pid, `da_quando_ns`)] from the tracepoints (creation session plus seed), the one used per window.
            "storia_pid": {n: v for n, v in sorted(history.items())},
            "nodi_rinati": sorted(n for n, v in history.items() if len(v) > 1),
            "attribuzione_via": {k: dict(v) for k, v in via.items()},
        })
        with open(session_dir / "ponte.json", "w") as fh:
            json.dump(bridge_report, fh, indent=2)
        log.info("creation session report written to %s", session_dir / "ponte.json")

    # ── The traced processes without a node leave the aggregate ──
    # An unknown_<pid> placeholder whose pid no tracepoint explains and that in the WHOLE session never has a trace channel (cb, pub, take) is not an anonymous node: it is a process that loaded liblttng-ust without creating nodes. The stack of the TIAGo Pro runs 35 python3 launch processes of the vendor (one `ros2 launch` per module), each with psutil rows only and a constant rss. In the dataset they would enter as 35 extra nodes, counted as anonymous. They go to processi_senza_nodo.csv next to the aggregate (nothing is thrown away) and into the report in ponte.json.
    no_node_result = {"pid_segnaposto_senza_nodo": [],
                      "righe_segnaposto_senza_nodo_tolte": 0}
    if honesty_enabled:
        no_node_result = _detach_processes_without_node(
            by_key, order, explained_pids, session_dir, columns)
        if no_node_result["righe_segnaposto_senza_nodo_tolte"]:
            log.info("%d rows of %d traced processes with neither a node nor "
                     "a trace (pids: %s) moved to processi_senza_nodo.csv",
                     no_node_result["righe_segnaposto_senza_nodo_tolte"],
                     len(no_node_result["pid_segnaposto_senza_nodo"]),
                     ", ".join(str(p) for p in
                               no_node_result["pid_segnaposto_senza_nodo"]))
        if bridge_report is not None:
            bridge_report["pid_segnaposto_senza_nodo"] = \
                no_node_result["pid_segnaposto_senza_nodo"]
            bridge_report["righe"]["righe_segnaposto_senza_nodo_tolte"] = \
                no_node_result["righe_segnaposto_senza_nodo_tolte"]
            with open(session_dir / "ponte.json", "w") as fh:
                json.dump(bridge_report, fh, indent=2)
    n_glob = fill_machine_columns(by_key)
    if n_glob:
        log.info("machine columns copied per window into %d rows (nodes without a discovery of their own)", n_glob)

    out = _write_back(files, by_key, order, session_dir, columns)
    log.info("%d rows filled, %d added, written to %s", filled, added, out)
    log.info("the psutil-only originals are kept as *.psutil_only")
    if orphans:
        log.info("%d callbacks left unpaired at slice boundaries (expected, "
                 "at most a few per boundary)", orphans)

    with_cb = sum(1 for k in by_key
                  if str(by_key[k].get("cb_count", "0")) not in ("", "0"))
    log.info("rows with cb_count > 0: %d / %d", with_cb, len(by_key))
    if with_cb == 0:
        log.error("no callback was attributed: check that the trace really "
                  "contains ros2:callback_start")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
