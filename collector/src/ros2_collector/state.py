"""
Thread-safe shared state for ros2_collector.

SharedState is the central hub through which the three threads communicate.
All mutable access is protected by a single threading.Lock().

Data flow diagram:
    ┌──────────────────┐     ┌──────────────────────┐
    │  TraceConsumer    │────►│                      │
    │  (callback events)│     │     SharedState      │
    └──────────────────┘     │                      │
    ┌──────────────────┐     │  .windows            │
    │  SystemMetrics    │────►│  .global_samples     │
    │  (psutil samples) │     │  .node_pid_map       │
    └──────────────────┘     │  .watermark          │
                              │  .raw_buffer         │
    ┌──────────────────┐     │                      │
    │  WindowFlusher    │◄───│  (reads & pops)      │
    │  (writes CSV)     │     └──────────────────────┘
    └──────────────────┘

Windowing explained:
    Time is divided into fixed windows of `window_seconds` duration.
    Window boundaries are aligned to T0 (collector start time):

        Window 0: [T0, T0 + W)
        Window 1: [T0 + W, T0 + 2W)
        Window N: [T0 + N*W, T0 + (N+1)*W)

    where W = window_seconds in nanoseconds.

    Any timestamp T maps to window_id = floor((T - T0) / W).

    This formula is used by ALL three threads to assign data points
    to the correct window. It is deterministic: the same T always gives the same window_id regardless of which thread computes it.
"""

import json
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Optional

import psutil

from .models import NodeWindowData, GlobalMetricsSample

# Every timestamp written in the JSON sidecars (graph.json, node_pid_map.json, tombstones.json, osservatore.jsonl) declares its own clock source, because the clock of a robot and that of the analysis machine can differ by hours. The key `clock_sorgente` is part of schema 2 and stays; its value is a sentence that no reader parses. Up to version 2.1.2 the collector wrote an Italian sentence about the robots of the study (their clock two hours behind the analysis server), which the recorded sessions keep; from 2.2.0 it writes the generic statement below.
CLOCK_SOURCE = ("CLOCK_REALTIME of the machine that runs the collector; "
                "it can differ from the clock of other machines")

# Placeholder name of a process whose PID is known but whose node name is not: "unknown_<pid>". There is ONE only, defined here, for two uses that must match to the letter: the fallback of resolve_node (a trace event from a PID without a name) and the registration of the traced processes without a name done by the discovery (discovery.discover_traced_processes: without it, nodes hosted by a process whose name is not a node name have a trace and no system metrics). With the same name the psutil columns and the trace columns of the same process end up in the SAME row of the CSV.
PLACEHOLDER_PREFIX = "unknown_"


def placeholder_name(pid: int) -> str:
    """The "unknown_<pid>" name of a process without a node name."""
    return f"{PLACEHOLDER_PREFIX}{pid}"


def is_placeholder(name) -> bool:
    """True if the name is an "unknown_<pid>" placeholder."""
    return isinstance(name, str) and name.startswith(PLACEHOLDER_PREFIX)


def placeholder_pid(name) -> Optional[int]:
    """The PID inside an "unknown_<pid>" name, or None if it is not a placeholder."""
    if not is_placeholder(name):
        return None
    try:
        return int(name[len(PLACEHOLDER_PREFIX):])
    except ValueError:
        return None


class SharedState:
    """Thread-safe shared state between the three collector threads.

    All methods that read/write mutable state must be called under self.lock.
    The exception is self.shutdown (threading.Event) which is thread-safe by design.
    """

    def __init__(self, config: dict):
        self.lock = threading.Lock()
        self.config = config

        # ── Clock alignment ──
        # T0 is the wall-clock nanosecond timestamp at collector start.
        # Used as the origin for window_id computation.
        mono_ns = time.monotonic_ns()
        wall_ns = time.time_ns()
        self.clock_offset = wall_ns - mono_ns  # Recalibrated by TraceConsumer
        self.t0 = wall_ns

        # ── Node → PID mapping ──
        # Written by TraceConsumer (from rcl_node_init events) and by
        # discover_ros2_nodes_fallback (from ros2 node list + /proc).
        self.node_pid_map: dict[str, int] = {}       # node_name → pid
        self.pid_node_map: dict[int, str] = {}        # pid → last_node_name

        # ── Callback tracking ──
        # Maps (pid, callback_handle) → start_timestamp_ns.
        # Written by callback_start, read+removed by callback_end.
        self.active_callbacks: dict[tuple[int, int], int] = {}

        # ── Publisher tracking ──
        self.publisher_map: dict[int, tuple[str, str]] = {}  # pub_handle → (node, topic)

        # ── Component node mapping ──
        # For processes that host multiple ROS 2 nodes (e.g. ros2_control
        # with many controllers inside gazebo_ros2_control), we need
        # callback-level resolution. A plain PID -> node mapping would
        # attribute every callback in that process to whichever node
        # registered first, silently hiding all the others.
        #
        # callback_node_map is populated through two independent chains:
        #
        # Subscription chain (for subscription callbacks):
        #   rcl_subscription_init               sub_handle -> node
        #   rclcpp_subscription_callback_added  callback_handle -> node
        #
        # Timer chain (for timer callbacks, used by ros2_control update
        # loops and any periodic work driven by rclcpp::create_wall_timer):
        #   rcl_node_init                 node_handle -> node_name
        #   rcl_timer_init                timer is created (no link yet)
        #   rclcpp_timer_link_node        timer_handle -> node_name
        #   rclcpp_timer_callback_added   callback_handle -> node_name
        #
        # Without the timer chain, timer callbacks fall back to
        # pid_node_map and are mis-attributed when multiple nodes share
        # the same PID.
        self.subscription_node_map: dict[int, str] = {}  # sub_handle → node_name
        self.callback_node_map: dict[int, str] = {}      # callback_handle → node_name
        self.node_handle_map: dict[int, str] = {}        # node_handle → node_name
        self.timer_node_map: dict[int, str] = {}         # timer_handle → node_name

        # Service chain (rcl_service_init -> rclcpp_service_callback_added): without it, the service callbacks of a process hosting several nodes fall on the first node registered in that PID. The two tracepoints are not in the shipped config.yaml list: the chain is inert until a session (for example the creation session) enables them.
        self.service_node_map: dict[int, str] = {}       # service_handle → node_name

        # Message take from the middleware (ros2:rmw_take). The event carries the RMW handle of the subscription, which is a number DIFFERENT from the rcl one used in subscription_node_map: the link between the two is given by rcl_subscription_init, which exposes both. Without that link the take can be attributed only to the process, and that is the normal case on a robot, where the nodes are born at boot and their *_init events have already fired when tracing starts: in a 60 s trace of a simulation started 11 hours earlier the rcl_subscription_init events are ZERO. The creation session (postprocess --ponte) is what records them.
        self.rmw_sub_node_map: dict[int, str] = {}       # rmw_sub_handle → node_name
        self.rmw_sub_topic_map: dict[int, str] = {}      # rmw_sub_handle → topic_name

        # Nodes for which the take channel really measured at least once. Same logic as nodes_cb_measured: without this set "no message in this window" (measured zero) cannot be told apart from "we cannot observe this node" (empty cell).
        self.nodes_take_measured: set[str] = set()

        # Topic-based attribution for multi-node processes where several
        # nodes share a PID (classic case: ros2_control controllers inside
        # gzserver). When a callback or a publish originates from such a
        # process, the PID is ambiguous. If the publisher or subscription
        # handle is known, we look up its topic name and derive the owning
        # controller from the topic prefix.
        self.publisher_topic_map: dict[int, str] = {}       # pub_handle  -> topic_name
        self.subscription_topic_map: dict[int, str] = {}    # sub_handle  -> topic_name
        self.callback_topic_map: dict[int, str] = {}        # cb_handle   -> topic_name

        # Set of PIDs that host more than one ROS 2 node. Resolution through
        # pid_node_map is unreliable for these, so we prefer topic-based
        # attribution when available.
        self.ambiguous_pids: set[int] = set()

        # ── Window data ──
        # window_id → {node_name → NodeWindowData}
        # Populated by TraceConsumer and SystemMetricsCollector.
        # Popped by WindowFlusher when the window is complete.
        self.windows: dict[int, dict[str, NodeWindowData]] = defaultdict(
            lambda: defaultdict(NodeWindowData)
        )

        # ── Windows already written to CSV ──
        # A window is popped from `windows` when flushed. Without this set, a late event re-creates the entry through the defaultdict and the next flusher pass emits a SECOND row for the same (window_id, node_name): on a long live session up to 17 partial rows per key, 37,682 rows instead of 4,237, each holding only the events that had arrived in that pass. cb_count and pub_count could be summed back, but cb_p95_us and cb_p99_us cannot be reconstructed from fragments.
        self.flushed_wids: set[int] = set()

        # ── Global metrics per window ──
        # window_id → list[GlobalMetricsSample]
        self.global_samples: dict[int, list[GlobalMetricsSample]] = defaultdict(list)

        # ── Raw event buffer ──
        # Grows as TraceConsumer appends events. Drained by WindowFlusher.
        self.raw_buffer: list[dict] = []

        # ── Watermark ──
        # Highest wall-clock timestamp seen in trace events.
        # Used by WindowFlusher to decide when a window is complete:
        # if watermark > window_end + grace → all events for that window arrived.
        self.watermark: int = 0

        # ── psutil caches ──
        self.pid_cumulative: dict[int, dict[str, int]] = {}   # Cumulative counters for delta
        self.pid_last_sample_time: dict[int, float] = {}      # Last sample timestamp per PID
        self.pid_processes: dict[int, psutil.Process] = {}     # psutil.Process cache

        # ── Dead PIDs ──
        self.dead_pids: set = set()

        # ── Discovery: nodes without a process of their own (config section `discovery`, see discovery.py) ──
        # Used ONLY when the section is present: with the section absent the discovery behaves as always and these stay empty.
        #
        # Nodes for which the "Could not find PID" warning has already been issued: the first appearance warns, then silence for that node (the detail is in the periodic summary and in session_info.json).
        self.nodes_without_pid_warned: set = set()
        # Nodes of a class declared not attributable (patterns discovery.ospitati_ignoti): marked once, never logged again.
        self.unattributable_hosted_nodes: set = set()
        # Completed discovery cycles: they pace the periodic summary.
        self.discovery_cycles: int = 0

        # ── Honest bookkeeping (schema v2) ──
        # All light bookkeeping: sets and lists updated on rare events (registrations, deaths) or with one add per callback. No heavy work at recording time.
        #
        # Nodes whose trace channel emitted at least one callback (or publish) event in this session. A node OUTSIDE these sets never measured anything: its cb fields come out NA, not 0. Zero only if measured zero (live channel, silent window).
        self.nodes_cb_measured: set = set()
        self.nodes_pub_measured: set = set()

        # How the node name was matched to the PID: "tracepoint" (rcl_node_init), "esatto", "ros_args", "sottostringa" (from the discovery via /proc). The substring match is declared in attribution_source because it is the most fragile match.
        self.node_match_kind: dict[str, str] = {}

        # History of the name -> PID map with time validity:
        # node_name -> [{"pid", "da_quando_ns", "fino_a_quando_ns", "fonte", "match"}].
        # fino_a_quando_ns stays None while the entry is the current one.
        # Saved at the end of the session as node_pid_map.json.
        # For the tracepoint entries (`fonte` "tracepoint_init") `da_quando_ns` is the time of the rcl_node_init event, not the time it was read: this way the postprocess, which consumes the creation session of a whole block, knows which pid was valid in every window of every run (postprocess.pid_valid_at_window). For the discovery via /proc it is the time of the scan.
        self.node_pid_history: dict[str, list] = {}

        # Tombstones: one record for every node whose PID disappeared, with the last window in which the node was seen. Saved in tombstones.json.
        self.tombstones: list = []

        # Last window written for each node (updated at flush).
        self.node_last_window: dict[str, int] = {}

        # Timestamps (ns, local clock) of the ticks of the generation counter: one per wave of rebirths (restart of pal_startup). The generation of a window is 1 + the number of ticks that happened before its end.
        self.generation_bumps: list[int] = []

        # Set by SystemMetricsCollector if the GPU is really sampled: without this flag the gpu_* columns at 0 of a machine without a GPU would look like measurements.
        self.gpu_active: bool = False

        # Output directory of the session (set by cli.py): needed to write tombstones.json as soon as a node dies, not only at the end.
        self.output_dir: Optional[Path] = None

        # LTTng trace deliberately off (option --no-trace or config trace.enabled=false). It serves the measurement of the instrument's cost: paired recordings, with the trace and without, on the same load. With the trace off the consumer does not start, no lttng session is created and the cb/pub/take channels of every node stay unmeasured (empty cells, `cb=assente`). The reason ends up in session_info.json, so a session without ctf/ can be told apart from a session whose trace was lost by mistake.
        self.trace_disabled: bool = False
        self.trace_disabled_reason: str = ""

        # Where cpu_freq_ghz comes from in this session (system_metrics.py, read_cpu_freq_ghz): "sysfs", "cpuinfo", "psutil" or "assente". Declared in session_info.json because on a robot the sources do not say the same thing (on the TIAGo Pro a constant 1.891-1.900 GHz from psutil, 3.80-3.60 GHz with another reading).
        self.cpu_freq_source: str = ""
        # The three readings side by side at startup (sysfs, cpuinfo, psutil), for session_info.json: they say which source was alive on that machine.
        self.cpu_freq_diagnostics: dict = {}

        # ── Control ──
        self.shutdown = threading.Event()

        # Stop reading the trace stream. Distinct from `shutdown`: when the
        # run ends the consumer must NOT stop immediately, because it can be
        # minutes behind the live stream and everything still unread would be
        # thrown away. Shutdown stops tracing, the consumer keeps draining
        # until the stream ends, and only then is this set.
        self.stop_reading = threading.Event()

        # Set by TraceConsumer when it has drained the trace stream. The
        # WindowFlusher waits for it before the final flush, so the last
        # windows are written complete instead of being cut mid-drain.
        self.consumer_done = threading.Event()

        # ── Statistics ──
        self.stats = {
            "total_events": 0,
            "total_windows_flushed": 0,
            "discarded_events": 0,
            # Events whose window had already been written. They are dropped,
            # not appended as a new row. Must stay ~0: if it is not, the
            # windows are closing before the trace has moved past them.
            "late_events_after_flush": 0,
            # Highest number of windows held in memory at once. Measures how
            # far the trace consumer runs behind the live stream.
            "max_windows_pending": 0,
            "warnings": [],
            # By which route every callback and every take was attributed to a node (resolve_node): "handle" (callback/rmw -> node map from the *_init tracepoints), "topic" (topic prefix of a controller), "pid" (the PID hosts a single name), "pid_ambiguo" (the PID hosts several names and the first one was taken), "unknown" (no map).
            # They measure the effect of the creation session: without these counters "how many takes are attributed to the node instead of the process" cannot be answered from the CSV, because attribution_source has no field for the take.
            "cb_via": {},
            "take_via": {},
        }

    # ── Window arithmetic ──

    def window_bucket(self, wid: int, node_name: str):
        """Return the NodeWindowData to accumulate into, or None if too late.

        Call this instead of indexing `windows[wid][node_name]` directly.
        Returning None means the window has already been written to CSV, so
        the event must be dropped: appending it would produce a duplicate
        row for a key that is supposed to be unique.

        Must be called while holding `self.lock`.
        """
        if wid in self.flushed_wids:
            self.stats["late_events_after_flush"] += 1
            return None
        return self.windows[wid][node_name]

    def window_id(self, wall_ts_ns: int) -> int:
        """Compute window ID from a wall-clock nanosecond timestamp.

        Formula: floor((timestamp - T0) / window_ns)

        Example with T0=100, window=5s:
            timestamp=102s → window_id = floor((102-100)/5) = 0
            timestamp=107s → window_id = floor((107-100)/5) = 1
        """
        window_ns = self.config["window_seconds"] * 1_000_000_000
        return int((wall_ts_ns - self.t0) / window_ns)

    def window_start_ns(self, wid: int) -> int:
        """Wall-clock nanoseconds of window start boundary."""
        return self.t0 + wid * self.config["window_seconds"] * 1_000_000_000

    def window_end_ns(self, wid: int) -> int:
        """Wall-clock nanoseconds of window end boundary (exclusive)."""
        return self.window_start_ns(wid + 1)

    # ── Clock conversion ──

    def lttng_to_wall(self, lttng_ts_ns: int) -> int:
        """Convert LTTng timestamp to wall-clock nanoseconds.

        After calibration (done by TraceConsumer on first event),
        clock_offset is typically 0 because babeltrace2 2.0.4 returns
        epoch-relative timestamps. The offset is non-zero only if
        babeltrace returns monotonic timestamps.
        """
        return lttng_ts_ns + self.clock_offset

    # ── Node resolution ──

    def register_node_for_pid(self, pid: int, node_name: str) -> None:
        """Track how many distinct nodes live in a PID.

        Called from _handle_node_init. When the second node appears in
        the same PID, mark the PID as ambiguous so that resolvers prefer
        the topic-based path.

        The "unknown_<pid>" placeholder (registered by the discovery for the traced processes without a name) does NOT count as a node: if the PID has the placeholder as its only name and a real name arrives (rcl_node_init of a reborn node, or the discovery by name at the next cycle), the real name takes the place of the placeholder and the PID does NOT become ambiguous. Without this exception /statsdcc reborn on a PID already seen by 'lttng list -u' would be resolved as "pid_ambiguo" and pid_node_map would stay on the placeholder: its callbacks without a handle would end up on unknown_<pid> instead of /statsdcc.
        """
        existing = self.pid_node_map.get(pid)
        if existing is None or (is_placeholder(existing)
                                and not is_placeholder(node_name)):
            self.pid_node_map[pid] = node_name
        elif existing != node_name and not is_placeholder(node_name):
            self.ambiguous_pids.add(pid)

    def controller_from_topic(self, topic_name: str) -> Optional[str]:
        """Map a topic name to its owning controller node, or None.

        Rule: a topic whose path starts with '/<name>_controller/...'
        or '/<name>_broadcaster/...' is owned by the node '/<name>_controller'
        or '/<name>_broadcaster'. For example:
            /head_controller/controller_state        -> /head_controller
            /gripper_left_controller/joint_trajectory -> /gripper_left_controller
            /joint_state_broadcaster/transition_event -> /joint_state_broadcaster

        Topics that do not match this pattern return None, so the caller
        falls back to the existing PID-based resolution.
        """
        if not topic_name or not topic_name.startswith("/"):
            return None
        segments = topic_name.strip("/").split("/")
        if not segments:
            return None
        head = segments[0]
        if head.endswith("_controller") or head.endswith("_broadcaster"):
            return f"/{head}"
        return None

    def resolve_for_registration(self, pid: int, topic_name: str) -> str:
        """Resolve the owning node at sub/pub registration time.

        Used by _handle_subscription_init and _handle_publisher_init to
        seed subscription_node_map / publisher_map with the correct node
        when several nodes share a PID (gazebo_ros2_control case).

        Priority:
            1. If the topic prefix identifies a controller/broadcaster
               AND that controller has been registered on this PID
               (via rcl_node_init → node_pid_map), prefer it. This
               rescues multi-node-per-PID cases where pid_node_map
               only keeps the first-registered node.
            2. pid_node_map lookup (legacy behaviour for single-node
               processes and for topics that do not match the pattern).
            3. ``unknown_{pid}`` fallback.

        The guard in step 1 (``controller must live on the same PID``)
        prevents mis-attribution when an external node publishes on a
        controller topic, for instance a test driver publishing on
        ``/head_controller/joint_trajectory`` from its own PID must still
        be attributed to the driver, not to ``/head_controller``.
        """
        controller = self.controller_from_topic(topic_name)
        if controller is not None and self.node_pid_map.get(controller) == pid:
            return controller
        return self.pid_node_map.get(pid, placeholder_name(pid))

    def get_node_for_event(
        self,
        pid: int,
        callback_handle: int = 0,
        topic_hint: Optional[str] = None,
    ) -> str:
        """Resolve node name from a trace event's PID and callback handle.

        Resolution priority:
            1. callback_handle → node (for component nodes sharing a PID)
            2. topic-based resolution (for ambiguous PIDs, via
               controller_from_topic on the callback's or caller-supplied topic)
            3. PID → node (for single-node-per-process)
            4. "unknown_{pid}" (fallback)
        """
        return self.resolve_node(pid, callback_handle, topic_hint)[0]

    def resolve_node(
        self,
        pid: int,
        callback_handle: int = 0,
        topic_hint: Optional[str] = None,
    ) -> tuple[str, str]:
        """Like get_node_for_event, but also says BY WHICH ROUTE it resolved.

        Returns (name, route) with route in "handle", "topic", "pid", "pid_ambiguo", "unknown". The route feeds the counters stats["cb_via"] and stats["take_via"], which measure how much of the attribution rests on the maps of the *_init tracepoints (bridge included) and how much on the PID alone. The logic is the same as always, line by line.
        """
        # 1. Direct handle resolution
        if callback_handle and callback_handle in self.callback_node_map:
            return self.callback_node_map[callback_handle], "handle"

        # 2. Topic-based resolution
        topic = topic_hint
        if not topic and callback_handle:
            topic = self.callback_topic_map.get(callback_handle)
        if topic:
            controller = self.controller_from_topic(topic)
            if controller:
                return controller, "topic"

        # 3. PID-based resolution (only when PID is not ambiguous)
        if pid in self.pid_node_map and pid not in self.ambiguous_pids:
            return self.pid_node_map[pid], "pid"

        # 4. PID-based fallback for ambiguous PIDs (legacy behavior,
        # keeps the CSV populated even when the topic does not match
        # the controller pattern, e.g. for /gazebo, /controller_manager,
        # /aux_node, etc. living in the same PID).
        if pid in self.pid_node_map:
            return self.pid_node_map[pid], "pid_ambiguo"

        return placeholder_name(pid), "unknown"

    def count_route(self, counter: str, route: str) -> None:
        """Increment stats[counter][route]. Call under self.lock."""
        d = self.stats[counter]
        d[route] = d.get(route, 0) + 1

    def should_track_node(self, node_name: str) -> bool:
        """Check if this node passes the configured filter."""
        if self.config["node_filter"] == "all":
            return True
        return node_name in self.config["node_whitelist"]

    # ── Honest bookkeeping (schema v2) ──

    @property
    def honesty_enabled(self) -> bool:
        """True if the output schema is version 2 (config onesta)."""
        o = self.config.get("onesta")
        if isinstance(o, bool):
            return o
        return bool(o and o.get("enabled"))

    def register_node_mapping(self, node_name: str, pid: int, source: str,
                              match_kind: Optional[str] = None,
                              ts_ns: Optional[int] = None) -> None:
        """Register or update the name -> PID link, with history and generation.

        Single write point of node_pid_map: both the rcl_node_init tracepoints (source "tracepoint_init") and the discovery via CLI and /proc (source "discovery_cli", with match_kind "esatto", "ros_args" or "sottostringa") go through here. The history with time validity ends up in node_pid_map.json.

        If the node was already mapped to a dead PID and is reborn on a new PID, the generation counter ticks, at most once every generation_gap_seconds: a restart of pal_startup brings back dozens of nodes together and must count as ONE restart.

        Placeholder "unknown_<pid>" (source "processo_tracciato", match "lttng_list" or "cgroup"): it is registered ONLY if no real name is already on that PID, and it is retired (history entry closed with "sostituito_da", removed from node_pid_map) as soon as a real name arrives on the same PID. This way the psutil sampler sees the process in any case, but never twice under two names, and the row of the real name does not come out "psutil_condiviso" because of the placeholder.

        Call under self.lock.
        """
        if ts_ns is None:
            ts_ns = time.time_ns()
        old = self.node_pid_map.get(node_name)
        if old == pid:
            return
        if is_placeholder(node_name) and any(
                p == pid and not is_placeholder(n)
                for n, p in self.node_pid_map.items()):
            return

        history = self.node_pid_history.setdefault(node_name, [])
        if history and history[-1]["fino_a_quando_ns"] is None:
            history[-1]["fino_a_quando_ns"] = ts_ns
        if match_kind is None and source == "tracepoint_init":
            match_kind = "tracepoint"
        history.append({
            "pid": pid,
            "da_quando_ns": ts_ns,
            "fino_a_quando_ns": None,
            "fonte": source,
            "match": match_kind,
        })

        if old is not None and old in self.dead_pids and pid != old:
            o = self.config.get("onesta") or {}
            gap_s = o.get("generation_gap_seconds", 60) if isinstance(o, dict) else 60
            # float() before the product: a fractional gap in the config (e.g. 0.5) must not be truncated to zero.
            gap_ns = int(float(gap_s) * 1_000_000_000)
            if not self.generation_bumps or \
                    ts_ns - self.generation_bumps[-1] > gap_ns:
                self.generation_bumps.append(ts_ns)

        self.node_pid_map[node_name] = pid
        if match_kind:
            self.node_match_kind[node_name] = match_kind
        self.register_node_for_pid(pid, node_name)
        if not is_placeholder(node_name):
            self.retire_placeholder(pid, node_name, ts_ns)

    def retire_placeholder(self, pid: int, replacement: str,
                           ts_ns: Optional[int] = None) -> bool:
        """Remove "unknown_<pid>" from node_pid_map because the PID now has a real name (replacement). The history stays, closed with "sostituito_da": node_pid_map.json says for which windows the psutil metrics of that process came out under the placeholder. Returns True if there was something to retire. Call under self.lock.
        """
        name = placeholder_name(pid)
        if name not in self.node_pid_map:
            return False
        if ts_ns is None:
            ts_ns = time.time_ns()
        history = self.node_pid_history.get(name)
        if history and history[-1]["fino_a_quando_ns"] is None:
            history[-1]["fino_a_quando_ns"] = ts_ns
            history[-1]["sostituito_da"] = replacement
        del self.node_pid_map[name]
        self.node_match_kind.pop(name, None)
        return True

    def mark_pid_death(self, pid: int, ts_ns: Optional[int] = None) -> list:
        """Close the history entries and write the tombstones of the nodes of a PID.

        Returns the list of the nodes affected. Call under self.lock.
        """
        if ts_ns is None:
            ts_ns = time.time_ns()
        affected = [n for n, p in self.node_pid_map.items() if p == pid]
        for n in affected:
            history = self.node_pid_history.get(n)
            if history and history[-1]["fino_a_quando_ns"] is None \
                    and history[-1]["pid"] == pid:
                history[-1]["fino_a_quando_ns"] = ts_ns
            self.tombstones.append({
                "nodo": n,
                "pid": pid,
                "ultima_finestra_vista": self.node_last_window.get(n),
                "quando_ns": ts_ns,
            })
        return affected

    def generation_for_window(self, wid: int) -> int:
        """Generation of a window: 1 + the ticks that happened before its end.

        generation_bumps has a handful of entries per session, so the linear count at every flush costs nothing.
        """
        end = self.window_end_ns(wid)
        return 1 + sum(1 for ts in self.generation_bumps if ts <= end)

    def write_tombstones(self, output_dir) -> None:
        """Write tombstones.json. A small file, rewritten in full."""
        data = {
            "schema_version": 2,
            "clock_sorgente": CLOCK_SOURCE,
            "lapidi": self.tombstones,
        }
        with open(Path(output_dir) / "tombstones.json", "w") as f:
            json.dump(data, f, indent=2)

    def write_node_pid_map(self, output_dir) -> None:
        """Write node_pid_map.json: name -> (pid, from_when, until_when)."""
        data = {
            "schema_version": 2,
            "clock_sorgente": CLOCK_SOURCE,
            "nodi": self.node_pid_history,
        }
        with open(Path(output_dir) / "node_pid_map.json", "w") as f:
            json.dump(data, f, indent=2)
