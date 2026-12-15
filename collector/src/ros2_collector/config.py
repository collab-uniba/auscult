"""
Configuration management for ros2_collector.

Handles three layers of configuration with decreasing priority:
    1. CLI arguments        (highest, override everything)
    2. config.yaml file     (user-defined settings)
    3. DEFAULT_CONFIG dict  (hardcoded fallback)

The config dict flows through the entire application: SharedState reads
window_seconds and node_filter, LTTngSession reads tracepoints and buffer
sizes, SystemMetricsCollector reads sample_interval_ms and gpu_metrics.
"""

import copy
import logging
from pathlib import Path
from typing import Optional

import yaml

log = logging.getLogger("ros2_collector")


# ═══════════════════════════════════════════════════════════════════════════
# Default configuration, every field documented
# ═══════════════════════════════════════════════════════════════════════════

DEFAULT_CONFIG = {
    # Name of the LTTng session. Must be unique on the system.
    # If a session with this name already exists, it is destroyed first.
    "session_name": "ros2_monitoring",

    # What to save: "raw" (one row per LTTng event), "aggregated" (one row
    # per node per window), or "both".
    "save_mode": "aggregated",

    # Where the trace events are analysed.
    #
    #   "live"  babeltrace reads the LTTng live stream while the run is going
    #           and the aggregated CSV is complete when the run ends.
    #
    #   "disk"  LTTng writes raw CTF to disk and nothing analyses it during
    #           the run. The collector only samples psutil. The trace columns
    #           are filled afterwards by `python3 -m ros2_collector.postprocess`.
    #
    # Live mode is single-threaded by construction: one babeltrace iterator
    # plus the GIL, measured at ~23k events/s. On a TIAGo Pro with 180 nodes
    # the robot produces ~38k events/s, so the consumer falls behind by ~4
    # windows per minute and never catches up: on a 130-minute session the
    # backlog would reach ~1.5 hours. Disk mode removes the problem, because
    # during the run the robot only runs lttng-consumerd (C, one thread per
    # core), and the analysis is parallel afterwards: CTF stores one stream
    # file per core, so 24 cores cut a 3.5-hour analysis to about 10 minutes.
    #
    # It also makes the aggregation repeatable: window_seconds can be changed
    # and the run re-analysed without occupying the robot again.
    "capture_mode": "disk",

    # Who decodes the trace in live mode.
    #
    #   "python"  the TraceConsumer. It crosses the C-Python boundary once per event: 40,411 events per second on a recorded trace.
    #
    #   "native"  the C++ aggregator in native/, experimental. It does the same work per event and hands back here one row per window and per group: 1,379,720 events per second on the same trace, 34 times as many, with the same numbers in output. It does not handle ros2:rmw_take, so with it the take columns stay empty.
    #
    # Why it matters: the LTTng channel runs in --overwrite, so a decoder that cannot keep up does not produce delay, it produces LOSS. A simulation container can emit about 58,000 events per second, above what the Python path decodes.
    #
    # The default is "python", the path that produced every recorded session.
    "trace_backend": "python",

    # Explicit path of the aggregator. If empty it is looked up in native/build/ and then in the PATH.
    "trace_agg_path": "",

    # Base directory for output. Each session creates a subdirectory
    # named session_YYYYMMDD_HHMMSS/ inside this path.
    "output_dir": "./traces",

    # CSV file rotation: every N minutes a new file is opened
    # (aggregated_000.csv, aggregated_001.csv, ...). 0 = no rotation.
    "rolling_minutes": 0,

    # Duration of each aggregation window in seconds: 10, the value of every recorded session.
    "window_seconds": 10,

    # Margin, in TRACE time, past a window's end before it is written: the
    # window is closed once the watermark (highest event timestamp seen)
    # reaches window_end + this. Wall clock plays no part, because babeltrace
    # delivers live events minutes behind real time at high event rates.
    # A window is sealed once written, so too small a value drops events:
    # watch late_events_after_flush.
    "grace_period_seconds": 30,

    # Wall-clock seconds without the watermark advancing before the flusher
    # assumes the stream is dead and writes whatever is pending. This is the
    # only wall-clock deadline left; it exists so a dead relay cannot pin
    # windows in memory forever. Must be well above any normal delivery gap.
    "stream_stall_seconds": 120,

    # Seconds granted, at the end of a run, for the consumer to read what is still buffered after tracing has stopped. The consumer lags the live stream by minutes at high event rates, and that lag is exactly the tail of the session. Should exceed the largest lag seen in the heartbeat's windows_pending. On a TIAGo Pro with about 180 nodes the steady lag is 35 windows, 350 s, that is about 8 million events to drain at 23,000 per second, so 900 s cover it with margin.
    "drain_timeout_seconds": 900,

    # Node filtering: "all" = track every node, "whitelist" = only nodes
    # listed in node_whitelist.
    "node_filter": "all",

    # List of node names to track when node_filter is "whitelist".
    "node_whitelist": [],

    # ── `discovery` section (hosted nodes): DELIBERATELY not here ──
    # The "discovery" key has no default in this dictionary, on purpose: with the section absent the discovery warns "Could not find PID" for every unmatched node at every cycle. Its presence, even empty, enables the warning once per node, the periodic summary and the `attribuzione_pid` block in session_info.json. If it had a default, every session would declare in session_info.json a choice the user did not make. Structure and comments of the fields (`ospiti`, `ospitati_ignoti`, `riepilogo_ogni_cicli`): config.yaml and discovery.py.

    # LTTng tracepoints to enable: the twelve of every recorded session (the shipped config.yaml lists them too).
    #   callback_start/end          when a subscription, timer or service callback runs
    #   rcl_publish                 when a message is published
    #   rcl_node_init               when a new node is created (for PID discovery)
    #   the *_init and *_added      the handles of subscriptions and timers, to bind callbacks to their node
    #   rmw_take                    when a message is taken from the middleware (the take columns)
    "tracepoints": [
        "ros2:callback_start",
        "ros2:callback_end",
        "ros2:rcl_publish",
        "ros2:rcl_node_init",
        "ros2:rcl_subscription_init",
        "ros2:rclcpp_subscription_init",
        "ros2:rclcpp_subscription_callback_added",
        "ros2:rcl_publisher_init",
        "ros2:rcl_timer_init",
        "ros2:rclcpp_timer_link_node",
        "ros2:rclcpp_timer_callback_added",
        "ros2:rmw_take",
    ],

    # ── LTTng trace on or off ──
    # enabled=false (or the --no-trace option): no lttng session is created, the consumer does not start, there is no ctf/, and the trace columns (cb_*, pub_count, take_*) stay unmeasured on every row (empty in schema 2, with `cb=assente` in attribution_source). Only the system columns (psutil) remain. It serves the measurement of the instrument's cost: paired recordings on the same load, with the trace and without. Stopping lttng-sessiond is not enough, because the lttng command restarts it by itself: that is why the switch lives here. session_info.json declares trace_enabled and the reason. The output format does not change: same columns, same schema.
    # It can also be a plain boolean (trace: false) in the YAML.
    "trace": {
        "enabled": True,
        # Free-text reason, written in session_info.json when enabled=false.
        "motivo": "",
    },

    "system_metrics": {
        # Master switch for system metrics collection.
        "enabled": True,

        # How often to sample psutil (milliseconds). 1000ms = 1 sample per
        # window-second. With 5s windows, each metric gets 5 samples that
        # are averaged at flush time.
        "sample_interval_ms": 1000,

        # Per-process metrics to collect. Each PID is sampled once per cycle;
        # the result is distributed identically to all nodes in that process.
        "per_pid": [
            "cpu_percent",    # CPU% (delta-based, one call per PID per cycle)
            "rss_mb",         # Resident Set Size in MB (physical memory)
            "vms_mb",         # Virtual Memory Size in MB
            "num_threads",    # Thread count
            "io_counters",    # Disk I/O read/write rates (KB/s)
            "ctx_switches",   # Context switch rates (voluntary + involuntary /s)
            # Page faults, read from /proc/PID/stat because psutil does not expose them on Linux. They show memory pressure: under memory.high the kernel RECLAIMS instead of denying, so rss can drop while the process slows down, and none of the other metrics shows the pressure.
            "page_faults",    # Major/minor page fault rates (/s)
        ],

        # Global system metrics (not per-process, same for all nodes).
        "global": [
            "cpu_percent_total",  # Total CPU% across all cores
            "ram_used_percent",   # RAM usage percentage
            "ram_available_mb",   # Available RAM in MB
            "load_average",       # 1-min and 5-min load averages
            "cpu_freq_ghz",       # Current CPU frequency
        ],

        # Where to read cpu_freq_ghz from (system_metrics.read_cpu_freq_ghz):
        #   auto     sysfs (median of scaling_cur_freq over the cores), if missing psutil (mean over the cores); /proc/cpuinfo is read only when forced, because its median and the mean of psutil differ on the same machine
        #   sysfs | cpuinfo | psutil   forces that single source
        # On the TIAGo Pro psutil gives a constant 1.891-1.900 GHz, the base frequency, while another reading of the same machine moves from 3.80 down to 3.60 GHz under load: the source used is in the startup log and in session_info.json.
        "cpu_freq_fonte": "auto",

        # ── psutil on ALL traced processes ──
        # The discovery matches processes by node name, so a process hosting nodes whose names differ from its executable (ros2_control_node on the TIAGo Pro, with 37 nodes) is never sampled by name: on one baseline 47 named nodes had a trace and no system metrics. With true, at every discovery cycle (20 s) the processes registered with lttng-sessiond ('lttng list -u') and those of the cgroup below that no name covers enter node_pid_map as "unknown_<pid>" (the same name the trace gives to their events) and are sampled like all the others (discovery.discover_traced_processes). With false, only the PIDs matched by name are sampled.
        "psutil_tutti_i_tracciati": True,

        # Second source of PIDs: a cgroup.procs file (one PID per line) with the processes of the stack. On the TIAGo Pro:
        #   /sys/fs/cgroup/system.slice/pal_startup.service/cgroup.procs
        # Empty = source off. It is the source that stays alive even with --no-trace (where 'lttng list -u' is not called, because the lttng command would restart the sessiond): it serves the paired measurement of the instrument's cost, which wants the same processes in both arms.
        "psutil_extra_cgroup": "",
        # Of the cgroup only the processes with liblttng-ust mapped (/proc/<pid>/maps) are kept, that is those that can emit tracepoints: it is the set of 'lttng list -u', read without calling lttng. With false all the pids of the cgroup enter, shells and supervisors included, each one a psutil row "unknown_<pid>" per window.
        "psutil_extra_cgroup_solo_strumentati": True,

        # GPU metrics via pynvml. Requires: pip3 install nvidia-ml-py
        # Only works with NVIDIA GPUs. If True but pynvml is not installed, the columns exist in the CSV and are empty in schema 2 (0 in schema 1).
        "gpu_metrics": True,
    },

    # ── Output schema 2 (the `onesta` section) ──
    # In schema 1 an unmeasured cell is written as zero, so a Python node without tracepoints, a callback channel that never worked and psutil metrics copied onto every node name of a process all look like measurements: in an early set of recordings 45.6% of the rows had such zeros in the callback fields. With enabled=true:
    #   - unmeasured fields come out EMPTY (NA), zero only if measured zero;
    #   - every row declares its provenance in attribution_source (format "cb=<source>|sys=<source>", see the comment on AGG_COLUMNS_V2);
    #   - the rows carry a generation counter that ticks when the nodes are reborn with new PIDs (restart of pal_startup) without splitting the session;
    #   - at the end of the session node_pid_map.json (name -> pid map with time validity) and tombstones.json (tombstones of the nodes that disappeared) are written.
    # With enabled=false the output format is schema 1 (schema_version 1), so sessions recorded in schema 1 are reprocessed as they are.
    # It can also be a plain boolean (onesta: true) in the YAML.
    "onesta": {
        "enabled": True,

        # Snapshot of the ROS graph at startup (graph.json): always attempted, even with enabled=false, because it is a new file that does not touch the schema. If rclpy is missing the collector says so and goes on: the graph is precious, not vital.
        "graph_snapshot": True,

        # Seconds of wait after creating the rclpy node so that DDS discovery fills the graph. One-off cost at the start of the recording: about graph_wait_seconds + 1s of init.
        "graph_wait_seconds": 2.0,

        # Minimum seconds between two ticks of the generation counter. A restart of pal_startup brings back dozens of nodes in a few seconds: without this gap every rebirth would tick the counter once per node instead of once per restart.
        "generation_gap_seconds": 60,

        # ── Publication observer (publication_observer.py), experimental ──
        # rclpy node (`collector_osservatore_pub`) that subscribes RAW and best effort to the topics of the target nodes and counts the messages per window, aligned to the collector's grid: pub_count from the wire for the Python nodes that emit no tracepoints. During recording it only counts and writes `osservatore.jsonl`; the merge with the CSVs happens in the postprocess. With enabled=false (default) it has no effect, and no recorded session used it.
        "osservatore": {
            "enabled": False,
            # fnmatch patterns on the names of the publisher nodes to cover (the targets are the rclpy nodes). Empty = nothing to observe, the observer says so and does not start.
            "nodi_bersaglio": [],
            # Patterns that exclude topics (by topic name) or publishers.
            "esclusioni": [],
            # Cap on the number of observed topics: beyond it, topics are dropped in alphabetical order and this is declared in the header of the jsonl.
            "max_topics": 40,
            # Cap on the observed rate per topic: beyond max_rate_hz * window_seconds messages in a window the subscription is dropped and declared, instead of saturating the CPU.
            "max_rate_hz": 50.0,
            # Depth of the QoS queue (keep last, best effort, volatile).
            "qos_depth": 5,
            # Wait for DDS discovery before reading the graph, like graph_wait_seconds of the graph snapshot.
            "attesa_grafo_s": 2.0,
        },
    },

    "lttng": {
        # Port for lttng-relayd (live streaming).
        "relay_port": 5344,

        # LTTng ring buffer configuration: subbuf_size * num_subbuf = total buffer per CPU core.
        # 4 MB * 8 = 32 MB per core, for sustained rates above 8,000 events per second over runs longer than about 30 minutes: with 1 MB per core in --overwrite mode the buffer silently overwrites events, and after about 98 minutes all tracepoint delivery stalled. 32 MB per core at about 80 bytes per event is about 400,000 events of headroom per CPU.
        "subbuf_size_bytes": 4194304,
        "num_subbuf": 8,

        # How often the live relay flushes data (microseconds).
        # 100ms = good balance between latency and overhead.
        # Smaller = lower latency but more IPC overhead.
        "live_timer_us": 100000,
    },
}


# ═══════════════════════════════════════════════════════════════════════════
# CSV column definitions
# ═══════════════════════════════════════════════════════════════════════════

AGG_COLUMNS = [
    # --- Identification ---
    "window_start",      # ISO 8601 UTC timestamp of window start
    "window_end",        # ISO 8601 UTC timestamp of window end
    "window_id",         # Integer index (0, 1, 2, ...)
    "node_name",         # Full ROS 2 node name (e.g. /amcl)
    "pid",               # Linux PID hosting this node

    # --- Trace metrics (from LTTng callback/publish events) ---
    "cb_count",          # Number of callbacks executed in this window
    "cb_mean_us",        # Mean callback duration (microseconds)
    "cb_std_us",         # Std dev of callback duration
    "cb_min_us",         # Fastest callback
    "cb_max_us",         # Slowest callback (outlier detector)
    "cb_p95_us",         # 95th percentile duration
    "cb_p99_us",         # 99th percentile duration
    "pub_count",         # Number of messages published

    # --- Message take from the middleware (from ros2:rmw_take) ---
    # A quantity different from cb_*: those say how long the callback ran, these say how long the message WAITED to arrive. A CPU-starved node can have a normal cb_mean_us and a take_lat that grows: in one starvation test take_lat_p95_us grew 468 times while cb_p95_us stayed at 0.97 times. They must be declared HERE as well as in the flusher and in postprocess.TRACE_COLUMNS: the CSV uses DictWriter with extrasaction="ignore", so a column that does not appear in this list is DROPPED SILENTLY.
    "take_count",        # Messages actually taken (taken=1)
    "take_lat_mean_us",  # Mean transport latency (take - source_timestamp)
    "take_lat_p95_us",   # 95th percentile of the latency
    "take_lat_max_us",   # Worst latency of the window

    # --- Per-node CPU estimation (from trace + system) ---
    "cb_cpu_time_us",    # Wall-clock time inside callbacks (sum of their durations), not processor time
    "cb_cpu_share",      # Share of the process's callback time that belongs to this node (0-1)

    # --- Per-process system metrics (from psutil) ---
    "cpu_pct_mean",      # Mean CPU% of the process (100% = 1 full core)
    "cpu_pct_max",       # Peak CPU% in this window
    "rss_mb_mean",       # Mean Resident Set Size in MB
    "rss_mb_max",        # Peak RSS in MB
    "vms_mb_mean",       # Mean Virtual Memory Size in MB
    "num_threads_mean",  # Mean thread count
    "io_read_kbs",       # Mean disk read rate (KB/s)
    "io_write_kbs",      # Mean disk write rate (KB/s)
    "vol_ctx_per_s",     # Voluntary context switches per second
    "invol_ctx_per_s",   # Involuntary context switches per second
    # Page faults. Same warning: declared HERE as well as in the flusher, otherwise the DictWriter drops them silently. The paper and the data deposit call them majflt_per_s and minflt_per_s.
    "majflt_al_s",       # Major page faults per second
    "minflt_al_s",       # Minor page faults per second

    # --- Global system metrics (same for all nodes in a window) ---
    "global_cpu_pct",       # Total system CPU%
    "global_ram_pct",       # System RAM usage %
    "global_ram_avail_mb",  # Available RAM in MB
    "load_avg_1m",          # 1-minute load average
    "load_avg_5m",          # 5-minute load average
    "cpu_freq_ghz",         # CPU frequency in GHz

    # --- GPU metrics (empty in schema 2, 0 in schema 1, without an NVIDIA GPU or pynvml) ---
    "gpu_util_pct",         # GPU utilization %
    "gpu_mem_used_mb",      # GPU memory used in MB
    "gpu_mem_total_mb",     # GPU memory total in MB
    "gpu_temp_c",           # GPU temperature in Celsius
]

# Schema version 2 (config onesta.enabled=true): the 41 columns of schema 1, in the same order, plus two at the end, 43 in all. A reader of schema 1 with csv.DictReader keeps working: the two columns are appended at the end and the unmeasured values are empty cells (NA), which the analysis loader treats as "series absent in that window".
#
# attribution_source: declared provenance of the two groups of metrics of the row, format "cb=<source>|sys=<source>".
#   Group cb (columns cb_* and pub_count, from the LTTng trace):
#     `lttng_ust`   the trace channel of the node emitted events in the session: its numbers, zero included, are measurements
#     `assente`     no callback or publication event ever seen from this node (rclpy node without tracepoints or dead channel): the cb fields and pub_count are NA. The take columns are governed separately, by whether the node ever took a message, so a row with `cb=assente` can carry takes
#   Group sys (columns cpu_pct_* ... minflt_al_s, from psutil):
#     `psutil_diretto`      the row on which the collector sampled the process during the run, under the only node name its discovery had matched to that PID. It does not say that the process hosts this node alone: the creation session can bind other names to the same PID in the postprocess, and their rows carry copies of the same values marked `psutil_condiviso_ponte`. Whether a node shares its process is read by counting the names per (window, pid)
#     `psutil_condiviso`    the discovery matched several node names to the PID: the row reports the metrics OF THE PROCESS, identical on every name that shares it, and declares it instead of copying them silently
#     suffix `_sottostringa`   the name -> PID link comes from a substring match in the cmdline (the case of the /controller_manager wrapper), used ONLY when there is no exact match
#     suffix `_tracciato`      the row is an "unknown_<pid>" placeholder of a traced process without a name, sampled by PID
#     suffix `_ponte`          the postprocess corrected the PID from the creation session (--ponte) and copied or emptied the process columns
#     `assente`             no psutil sample in this window
#
# generation: counter that starts at 1 and ticks when the nodes are reborn with new PIDs (restart of pal_startup) during the session. The rows before and after the restart can be told apart without splitting the session.
#
# NOTE on the third field pub=. When the session has an osservatore.jsonl (onesta.osservatore) and is merged in the postprocess, attribution_source gets THREE fields: "cb=<source>|pub=<source>|sys=<source>".
#   `pub=lttng_ust`   pub_count comes from the trace (the trace always wins)
#   `pub=osservato`   pub_count filled from the count of the publication observer, only for rows with `cb=assente` and only with a unique attribution from the graph (a single publisher)
#   `pub=assente`     no publication measurement for that row
# Without osservatore.jsonl the format stays at two fields: no column changes, AGG_COLUMNS_V2 is unchanged.
AGG_COLUMNS_V2 = AGG_COLUMNS + [
    "attribution_source",
    "generation",
]

RAW_COLUMNS = [
    "timestamp_ns",      # Wall-clock nanoseconds since Unix epoch
    "timestamp_iso",     # Same as ISO 8601 string
    "event_type",        # Tracepoint name (e.g. ros2:callback_start)
    "node_name",         # Resolved node name
    "pid",               # Process ID
    "tid",               # Thread ID
    "cpu_id",            # CPU core ID
    "details",           # JSON string with event-specific fields
]


# ═══════════════════════════════════════════════════════════════════════════
# Loading and validation
# ═══════════════════════════════════════════════════════════════════════════

def load_config(config_path: Optional[str], cli_overrides: dict) -> dict:
    """Load configuration from YAML file, apply CLI overrides, validate.

    Priority: CLI > YAML > DEFAULT_CONFIG.

    Args:
        config_path: Path to YAML config file (None or missing = use defaults).
        cli_overrides: Dict of CLI arguments to override config values.

    Returns:
        Validated configuration dictionary.

    Raises:
        AssertionError: If any config value is invalid.
    """
    config = copy.deepcopy(DEFAULT_CONFIG)

    # Layer 2: YAML file
    if config_path and Path(config_path).exists():
        with open(config_path, "r") as f:
            user_config = yaml.safe_load(f) or {}
        _deep_merge(config, user_config)
        log.info("Config loaded from %s", config_path)
    elif config_path:
        # Since version 2.2.0 the packaged defaults are the configuration of the recorded data (the values of the
        # shipped config.yaml): a start without the file records in the same format, and the log says where the
        # values came from.
        log.warning("Config file %s not found: using the packaged defaults, which are the "
                    "configuration of the recorded data (window_seconds 10, capture_mode disk, "
                    "output schema 2, the twelve tracepoints; docs/collector/DOCUMENTATION.md, "
                    "section 6).", config_path)

    # Layer 1: CLI overrides
    for key, value in cli_overrides.items():
        if value is not None:
            config[key] = value

    # Normalise the `onesta` section: in the YAML it can be a plain boolean (`onesta: true`), here it always becomes the complete dictionary with the defaults, so the rest of the code reads config["onesta"]["enabled"] without scattered checks.
    o = config.get("onesta")
    if isinstance(o, bool):
        complete = copy.deepcopy(DEFAULT_CONFIG["onesta"])
        complete["enabled"] = o
        config["onesta"] = complete
    elif not isinstance(o, dict):
        config["onesta"] = copy.deepcopy(DEFAULT_CONFIG["onesta"])

    # Normalise the trace section: in the YAML it can be a plain boolean (trace: false); here it always becomes the complete dictionary.
    t = config.get("trace")
    if isinstance(t, bool):
        complete = copy.deepcopy(DEFAULT_CONFIG["trace"])
        complete["enabled"] = t
        config["trace"] = complete
    elif not isinstance(t, dict):
        config["trace"] = copy.deepcopy(DEFAULT_CONFIG["trace"])
    else:
        t.setdefault("enabled", True)
        t.setdefault("motivo", "")
    config["trace"]["enabled"] = bool(config["trace"]["enabled"])

    # Normalise the discovery section (hosted nodes). Absent or null = no section, no default added. Present = the three fields always exist, so discovery.py reads without scattered checks; empty YAML values (`ospiti:` with no body) become explicit empties instead of None.
    d = config.get("discovery")
    if d is not None:
        assert isinstance(d, dict), \
            "discovery must be a mapping (or absent altogether)"
        d["ospiti"] = d.get("ospiti") or {}
        assert isinstance(d["ospiti"], dict), \
            "discovery.ospiti must be a mapping host -> list of patterns"
        for host, patterns in d["ospiti"].items():
            d["ospiti"][host] = patterns or []
            assert isinstance(d["ospiti"][host], list), \
                f"discovery.ospiti['{host}'] must be a list of patterns"
        d["ospitati_ignoti"] = d.get("ospitati_ignoti") or []
        assert isinstance(d["ospitati_ignoti"], list), \
            "discovery.ospitati_ignoti must be a list of patterns"
        # None (key absent or empty) = default 30; an explicit 0 does NOT silently become 30: it falls into the assert below, as promised.
        _every = d.get("riepilogo_ogni_cicli")
        d["riepilogo_ogni_cicli"] = 30 if _every is None else int(_every)
        assert d["riepilogo_ogni_cicli"] > 0, \
            "discovery.riepilogo_ogni_cicli must be > 0"

    # Normalise the keys of psutil sampling on the traced processes: absent from the YAML = default (on, no cgroup); null = like absent; the cgroup path is always a string, so discovery.py reads without scattered checks.
    sm = config.get("system_metrics")
    if isinstance(sm, dict):
        v = sm.get("psutil_tutti_i_tracciati")
        sm["psutil_tutti_i_tracciati"] = True if v is None else bool(v)
        cg = sm.get("psutil_extra_cgroup")
        sm["psutil_extra_cgroup"] = "" if cg is None else str(cg).strip()
        v = sm.get("psutil_extra_cgroup_solo_strumentati")
        sm["psutil_extra_cgroup_solo_strumentati"] = True if v is None else bool(v)

    # Validate
    assert config["save_mode"] in ("raw", "aggregated", "both"), \
        f"Invalid save_mode: {config['save_mode']}"
    assert config["window_seconds"] > 0, "window_seconds must be > 0"
    assert config["rolling_minutes"] >= 0, "rolling_minutes must be >= 0"
    assert config["node_filter"] in ("all", "whitelist"), \
        f"Invalid node_filter: {config['node_filter']}"

    return config


def _deep_merge(base: dict, override: dict):
    """Recursively merge override dict into base dict (mutates base)."""
    for key, value in override.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
