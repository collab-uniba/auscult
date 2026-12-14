"""
Thread 1: LTTng trace event consumer.

Connects to the LTTng live session via babeltrace2 and processes
ROS 2 tracepoint events in real-time. For each event:

    ros2:rcl_node_init      → registers node_name, PID, node_handle mapping
    ros2:callback_start     → records start timestamp
    ros2:callback_end       → computes duration, accumulates in window
    ros2:rcl_publish        → increments publish counter in window (rclcpp_publish only when rcl_publish is absent)
    ros2:rmw_take           → counts a message taken from the middleware and its take delay
    ros2:rcl_subscription_init / rclcpp_subscription_init / rclcpp_subscription_callback_added
                            → build the callback→node mapping for subscriptions
    ros2:rcl_timer_init / rclcpp_timer_link_node / rclcpp_timer_callback_added
                            → build the callback→node mapping for timers
    ros2:rcl_publisher_init → maps publisher_handle → (node, topic)
    ros2:rcl_service_init / rclcpp_service_callback_added
                            → build the callback→node mapping for services (inert if the tracepoints are not enabled)
    consume_bridge_event()  → applies only the *_init events of the creation session to the maps, without counting anything (postprocess --ponte)

Clock calibration:
    On the first event, compares the LTTng timestamp with Python's
    wall-clock. If they differ by <60s, LTTng is already epoch-relative
    (offset=0). Otherwise, computes offset = wall_now - lttng_now.
    This handles both bt2 2.0.4 (epoch) and other versions (monotonic).

Babeltrace2 API compatibility:
    bt2 2.0.x (Ubuntu 22.04): ComponentSpec requires a class object from
    bt2.find_plugin("ctf").source_component_classes["lttng-live"].
    bt2 2.1+: accepts string arguments ("ctf", "lttng-live").
    Both are tried in sequence.
"""

import json
import logging
import threading
import time

from .state import SharedState
from .stats import ns_to_iso

log = logging.getLogger("ros2_collector")

# Initialisation and linking events: those that fill the handle -> node maps and count nothing (no windows, no callbacks, no takes). They are the events that the creation session records (postprocess --ponte): on a robot the nodes are born at boot, before any trace, so these events are not in a normal run (2 rcl_node_init out of 12 million events on a TIAGo Pro) and the take stays attributed to the process. A separate lttng session, opened before the restart of the stack and kept alive for the whole block, keeps them; the postprocess consumes them BEFORE the trace of the run, with this same list. Whoever creates the creation session enables exactly these tracepoints. The two service ones are optional: if the tracetools build does not emit them, the chain stays empty.
BRIDGE_EVENTS = frozenset([
    "ros2:rcl_node_init",
    "ros2:rcl_subscription_init",
    "ros2:rclcpp_subscription_init",
    "ros2:rclcpp_subscription_callback_added",
    "ros2:rcl_publisher_init",
    "ros2:rcl_timer_init",
    "ros2:rclcpp_timer_link_node",
    "ros2:rclcpp_timer_callback_added",
    "ros2:rcl_service_init",
    "ros2:rclcpp_service_callback_added",
])

# Optional import: TraceConsumer degrades gracefully without bt2
try:
    import bt2
    HAS_BT2 = True
except ImportError:
    bt2 = None
    HAS_BT2 = False


class TraceConsumer(threading.Thread):
    """Consumes LTTng live events and updates SharedState."""

    def __init__(self, state: SharedState, live_url: str):
        super().__init__(name="TraceConsumer", daemon=True)
        self.state = state
        self.live_url = live_url
        # Takes discarded because the latency came out negative, that is because the clock of the sender and that of the receiver do not share the epoch. Counted and reported instead of hidden: if one day this number stops being zero, the latency column must be suspended.
        self._take_lat_negative = 0

    def run(self):
        if not HAS_BT2:
            log.error("babeltrace2 not available. Install: sudo apt install python3-bt2")
            log.error("Only system metrics will be collected.")
            self.state.consumer_done.set()
            return

        log.info("TraceConsumer connecting to %s ...", self.live_url)

        _bt2_error = getattr(bt2, 'Error', getattr(bt2, '_Error', Exception))
        retry_count = 0
        max_retries = 3

        try:
            while not self.state.stop_reading.is_set() and retry_count < max_retries:
                try:
                    self._consume_loop()
                    break
                except _bt2_error as e:
                    retry_count += 1
                    log.warning("bt2 error (attempt %d/%d): %s",
                                retry_count, max_retries, e)
                    if retry_count < max_retries:
                        time.sleep(2 ** retry_count)
                except Exception as e:
                    log.error("TraceConsumer unexpected error: %s", e, exc_info=True)
                    break
        finally:
            # Release the WindowFlusher's final flush, whatever happened.
            self.state.consumer_done.set()

        log.info("TraceConsumer stopped. Total events: %d",
                 self.state.stats["total_events"])

    # ── Main loop ──

    def _consume_loop(self):
        """Connect to LTTng live and process events until shutdown."""
        live_params = {
            "inputs": [self.live_url],
            "session-not-found-action": "end",
        }

        # Create ComponentSpec (API differs between bt2 versions)
        try:
            ctf_plugin = bt2.find_plugin("ctf")
            lttng_live_cls = ctf_plugin.source_component_classes["lttng-live"]
            comp_spec = bt2.ComponentSpec(lttng_live_cls, params=live_params)
            log.info("Using bt2 2.0.x plugin API")
        except (AttributeError, KeyError, TypeError):
            try:
                comp_spec = bt2.ComponentSpec("ctf", "lttng-live",
                                             params=live_params)
                log.info("Using bt2 2.1+ string API")
            except TypeError:
                raise RuntimeError(
                    f"Cannot create bt2 ComponentSpec. "
                    f"bt2 version: {getattr(bt2, '__version__', 'unknown')}"
                )

        msg_iter = bt2.TraceCollectionMessageIterator(comp_spec)
        _evt_type = getattr(bt2, '_EventMessageConst',
                            getattr(bt2, '_EventMessage', None))
        _try_again = getattr(bt2, 'TryAgain', None)

        log.info("TraceConsumer listening for events...")

        # Diagnostic heartbeat: log events per second every 60 s, so that a stop of the event flow is seen instead of passing as silent loss (with a small ring buffer, delivery stalled after about 98 minutes of continuous capture).
        hb_interval = 60.0
        hb_last = time.monotonic()
        hb_events_at_last = self.state.stats["total_events"]
        try_again_count = 0

        # Reads until the stream ends, NOT until the run is over: at shutdown
        # the consumer can be minutes behind the live stream, and stopping
        # here would discard everything still unread. cli.py stops LTTng
        # first, so the source terminates and this loop exits on its own.
        while not self.state.stop_reading.is_set():
            try:
                msg = next(msg_iter)
            except StopIteration:
                log.info("TraceConsumer: source ended (StopIteration)")
                break
            except Exception as e:
                if _try_again and isinstance(e, _try_again):
                    try_again_count += 1
                    time.sleep(0.1)
                    continue
                raise

            if _evt_type and isinstance(msg, _evt_type):
                self._process_event(msg)

            now = time.monotonic()
            if now - hb_last >= hb_interval:
                total = self.state.stats["total_events"]
                rate = (total - hb_events_at_last) / (now - hb_last)
                log.info(
                    "[trace_heartbeat] total_events=%d  rate=%.0f ev/s  "
                    "try_again=%d  active_callbacks=%d  windows_pending=%d",
                    total, rate, try_again_count,
                    len(self.state.active_callbacks),
                    len(self.state.windows),
                )
                if rate < 1.0:
                    log.warning(
                        "[trace_heartbeat] event rate near zero: tracepoint "
                        "delivery may have stalled (LTTng buffer overflow, "
                        "relayd disconnect, or tracepoint registration loss). "
                        "Investigate before continuing the run."
                    )
                hb_last = now
                hb_events_at_last = total
                try_again_count = 0

    # ── Event processing ──

    def _process_event(self, msg):
        """Parse one trace event and dispatch to the appropriate handler."""
        event = msg.event
        event_name = event.name
        ts_mono = msg.default_clock_snapshot.ns_from_origin

        # One-time clock calibration
        if not hasattr(self, '_clock_calibrated'):
            self._calibrate_clock(ts_mono)

        ts_wall = self.state.lttng_to_wall(ts_mono)
        pid, tid = self._extract_pid_tid(event)
        cpu_id = self._extract_cpu_id(event)

        with self.state.lock:
            self.state.stats["total_events"] += 1

            # Dispatch
            if event_name == "ros2:rcl_node_init":
                self._handle_node_init(event, pid, ts_wall)
            elif event_name == "ros2:callback_start":
                self._handle_callback_start(event, pid, ts_wall)
            elif event_name == "ros2:callback_end":
                self._handle_callback_end(event, pid, tid, ts_wall)
            elif event_name == "ros2:rcl_publish":
                # rcl_publish carries publisher_handle, which lets us
                # attribute the publish to the right node via
                # publisher_map. Mark that we have seen it so that the
                # parallel rclcpp_publish events (which only carry the
                # message pointer) are skipped to avoid double counting.
                self._rcl_publish_seen = True
                self._handle_publish(event, pid, ts_wall)
            elif event_name == "ros2:rclcpp_publish":
                # Fallback path: used only when rcl_publish is not
                # emitted by the installed tracetools. Without
                # publisher_handle, attribution falls back to
                # pid_node_map and cannot disambiguate multi-node PIDs.
                if not getattr(self, "_rcl_publish_seen", False):
                    self._handle_publish(event, pid, ts_wall)
            elif event_name == "ros2:rcl_subscription_init":
                self._handle_subscription_init(event, pid)
            elif event_name == "ros2:rclcpp_subscription_init":
                self._handle_rclcpp_subscription_init(event)
            elif event_name == "ros2:rclcpp_subscription_callback_added":
                self._handle_subscription_callback_added(event)
            elif event_name == "ros2:rcl_publisher_init":
                self._handle_publisher_init(event, pid)
            elif event_name == "ros2:rcl_timer_init":
                self._handle_timer_init(event, pid)
            elif event_name == "ros2:rclcpp_timer_link_node":
                self._handle_timer_link_node(event, pid)
            elif event_name == "ros2:rclcpp_timer_callback_added":
                self._handle_timer_callback_added(event, pid)
            elif event_name == "ros2:rmw_take":
                self._handle_rmw_take(event, pid, ts_wall)
            elif event_name == "ros2:rcl_service_init":
                self._handle_service_init(event, pid)
            elif event_name == "ros2:rclcpp_service_callback_added":
                self._handle_service_callback_added(event)

            # Raw event buffer
            if self.state.config["save_mode"] in ("raw", "both"):
                self._save_raw_event(ts_wall, event_name, event, pid, tid, cpu_id)

            # Advance watermark
            if ts_wall > self.state.watermark:
                self.state.watermark = ts_wall

    # ── Creation session: only the maps, no counts ──

    def consume_bridge_event(self, msg) -> bool:
        """Apply an event of the creation session to the attribution maps only.

        Returns True if the event is one of BRIDGE_EVENTS and was applied, False otherwise. Unlike _process_event it does not touch stats["total_events"], the watermark, the raw buffer and above all the windows: the events of the creation session precede the t0 of the run, and a window with a negative id written in the CSV would be a silent error. The initialisation handlers never call window_bucket, so the guarantee holds by construction; the postprocess checks it anyway (state.windows must stay empty after the bridge).
        """
        event = msg.event
        name = event.name
        if name not in BRIDGE_EVENTS:
            return False
        pid, _tid = self._extract_pid_tid(event)
        # The time of the event matters only to rcl_node_init: the name -> pid history must know WHEN a node was born, because the creation session covers the whole block and a node that restarts by itself during the block (the vendor's metrics daemon, 2-5 times per block) appears in it with several pids. Without the time the last pid would win and the earlier runs would lose their psutil values.
        ts_wall = self.state.lttng_to_wall(
            msg.default_clock_snapshot.ns_from_origin)
        with self.state.lock:
            if name == "ros2:rcl_node_init":
                self._handle_node_init(event, pid, ts_wall)
            elif name == "ros2:rcl_subscription_init":
                self._handle_subscription_init(event, pid)
            elif name == "ros2:rclcpp_subscription_init":
                self._handle_rclcpp_subscription_init(event)
            elif name == "ros2:rclcpp_subscription_callback_added":
                self._handle_subscription_callback_added(event)
            elif name == "ros2:rcl_publisher_init":
                self._handle_publisher_init(event, pid)
            elif name == "ros2:rcl_timer_init":
                self._handle_timer_init(event, pid)
            elif name == "ros2:rclcpp_timer_link_node":
                self._handle_timer_link_node(event, pid)
            elif name == "ros2:rclcpp_timer_callback_added":
                self._handle_timer_callback_added(event, pid)
            elif name == "ros2:rcl_service_init":
                self._handle_service_init(event, pid)
            elif name == "ros2:rclcpp_service_callback_added":
                self._handle_service_callback_added(event)
        return True

    # ── Clock calibration ──

    def _calibrate_clock(self, ts_mono: int):
        """Detect if bt2 timestamps are epoch-relative or monotonic.

        Babeltrace2 2.0.4 returns epoch-relative timestamps (offset=0).
        Other versions may return monotonic timestamps that need an offset
        to align with wall-clock (used by psutil and window computation).
        """
        self._clock_calibrated = True
        now_wall = time.time_ns()
        delta_s = abs(ts_mono - now_wall) / 1e9

        if delta_s < 60:
            self.state.clock_offset = 0
            log.info("Clock calibration: epoch-relative (delta=%.3fs). offset=0",
                     delta_s)
        else:
            self.state.clock_offset = now_wall - ts_mono
            log.info("Clock calibration: monotonic (delta=%.1fs). offset=%d",
                     delta_s, self.state.clock_offset)

    # ── PID/TID extraction ──

    def _extract_pid_tid(self, event) -> tuple[int, int]:
        """Extract vpid and vtid from event context.

        The context field location varies between bt2 versions:
        bt2 2.0.x: event.stream_event_context or event.context
        bt2 2.1+ : event.common_context_field
        We try all four possibilities in sequence.
        """
        pid, tid = 0, 0
        candidates = [
            getattr(event, 'common_context_field', None),
            getattr(event, 'common_context', None),
            getattr(event, 'stream_event_context', None),
            getattr(event, 'context', None),
        ]
        for ctx in candidates:
            if ctx is not None:
                try:
                    pid = int(ctx["vpid"])
                    tid = int(ctx["vtid"])
                    break
                except (KeyError, TypeError):
                    continue

        # One-time debug log
        if not hasattr(self, '_pid_debug_done'):
            self._pid_debug_done = True
            if pid > 0:
                log.info("PID extraction working (pid=%d, tid=%d)", pid, tid)
            else:
                attrs = [a for a in dir(event) if not a.startswith('__')]
                log.warning("PID extraction got 0. Event attrs: %s", attrs)

        return pid, tid

    @staticmethod
    def _extract_cpu_id(event) -> int:
        """Extract CPU core ID from packet context."""
        try:
            pkt_ctx = getattr(event.packet, 'context_field', None) or \
                      getattr(event.packet, 'context', None)
            if pkt_ctx is not None:
                return int(pkt_ctx["cpu_id"])
        except (KeyError, TypeError, AttributeError):
            pass
        return -1

    # ── Event handlers ──

    def _handle_node_init(self, event, pid: int, ts_ns: int = None):
        """ros2:rcl_node_init → register node name, PID, and node_handle.

        The node_handle is stored in node_handle_map so that subsequent
        rclcpp_timer_link_node events can associate timers to the
        correct owning node. This is critical for multi-node processes
        like gazebo_ros2_control, where every controller shares a PID
        but runs its update loop via a separate timer.

        ts_ns is the wall time of the event (ns, already converted with lttng_to_wall): it enters the name -> pid history of state as `da_quando_ns`, so the postprocess knows which pid was valid in every window. Without it (None) register_node_mapping uses the current time, which offline is the time of the analysis and not of the recording.
        """
        try:
            node_name = str(event["node_name"])
            namespace = str(event["namespace"])
        except (KeyError, TypeError):
            return

        full_name = f"/{node_name}" if namespace == "/" else f"{namespace}/{node_name}"

        if self.state.should_track_node(full_name):
            # register_node_mapping updates node_pid_map, the history with time validity (node_pid_map.json) and, through register_node_for_pid, pid_node_map and the ambiguous PIDs. When a PID becomes ambiguous, the resolution by topic takes precedence over the one by PID for publishes and callbacks with a recognisable topic.
            self.state.register_node_mapping(full_name, pid, "tracepoint_init",
                                             ts_ns=ts_ns)
            log.info("Node discovered: %s (PID %d)", full_name, pid)

            # Record node_handle for the timer resolution chain.
            # Older tracetools versions may not expose this field; in
            # that case we silently skip and fall back to PID-based
            # attribution for timer callbacks on that node.
            try:
                node_handle = int(event["node_handle"])
                self.state.node_handle_map[node_handle] = full_name
            except (KeyError, TypeError):
                pass

    def _handle_callback_start(self, event, pid: int, ts_wall: int):
        """ros2:callback_start → record start timestamp."""
        try:
            cb_handle = int(event["callback"])
        except (KeyError, TypeError):
            return
        self.state.active_callbacks[(pid, cb_handle)] = ts_wall

    def _handle_callback_end(self, event, pid: int, tid: int, ts_wall: int):
        """ros2:callback_end → compute duration, accumulate in window."""
        try:
            cb_handle = int(event["callback"])
        except (KeyError, TypeError):
            return

        start_ts = self.state.active_callbacks.pop((pid, cb_handle), None)
        if start_ts is None:
            return  # No matching start (collector started mid-callback)

        duration_us = (ts_wall - start_ts) / 1000.0
        topic_hint = self.state.callback_topic_map.get(cb_handle)
        node_name, route = self.state.resolve_node(
            pid, cb_handle, topic_hint=topic_hint
        )
        self.state.count_route("cb_via", route)

        if not self.state.should_track_node(node_name):
            return

        wid = self.state.window_id(ts_wall)
        # The callback channel of this node really measured: from here on its zeros are measured zeros, not an absent channel.
        self.state.nodes_cb_measured.add(node_name)
        nwd = self.state.window_bucket(wid, node_name)
        if nwd is None:
            return
        nwd.cb_durations_us.append(duration_us)
        nwd.cb_count += 1

    def _handle_publish(self, event, pid: int, ts_wall: int):
        """ros2:rclcpp_publish → increment publish counter.

        Attribution is taken from publisher_map (populated at
        rcl_publisher_init via resolve_for_registration), which already
        contains the correct owning node, even for the tricky case of
        an external driver publishing on a controller's topic from its own PID. If publisher_map has no entry (e.g. the publisher was created before tracing started), the resolution falls back to the topic and then to the PID.
        """
        pub_handle = 0
        try:
            pub_handle = int(event["publisher_handle"])
        except (KeyError, TypeError):
            pass

        entry = self.state.publisher_map.get(pub_handle)
        if entry is not None:
            node_name = entry[0]
        else:
            topic = self.state.publisher_topic_map.get(pub_handle)
            node_name = self.state.get_node_for_event(pid, topic_hint=topic)

        if not self.state.should_track_node(node_name):
            return

        wid = self.state.window_id(ts_wall)
        self.state.nodes_pub_measured.add(node_name)
        nwd = self.state.window_bucket(wid, node_name)
        if nwd is None:
            return
        nwd.pub_count += 1

    def _handle_subscription_init(self, event, pid: int):
        """ros2:rcl_subscription_init → map subscription → (node, topic).

        Attribution priority:
          1. node_handle → node_name via node_handle_map (populated by
             _handle_node_init). This is the ground-truth owner and
             works for every subscription, including those on shared
             topics like /clock or /joint_states that the topic-based
             path cannot identify.
          2. Topic-based fallback via resolve_for_registration. Used
             when the tracetools build does not emit node_handle in
             rcl_subscription_init, or when the corresponding
             rcl_node_init was lost (e.g. the node existed before
             tracing started).
        """
        try:
            sub_handle = int(event["subscription_handle"])
            topic_name = str(event["topic_name"])
        except (KeyError, TypeError):
            return

        node_name = None
        try:
            node_handle = int(event["node_handle"])
            node_name = self.state.node_handle_map.get(node_handle)
        except (KeyError, TypeError):
            pass

        if node_name is None:
            node_name = self.state.resolve_for_registration(pid, topic_name)

        self.state.subscription_node_map[sub_handle] = node_name
        self.state.subscription_topic_map[sub_handle] = topic_name

        # Link towards ros2:rmw_take, which indexes by RMW handle and not by rcl handle. This is the only event that exposes both, so if it is missing (nodes born before tracing) the take can be attributed only to the process. The field is optional: some tracetools builds do not emit it, and in that case processing goes on without the link.
        try:
            rmw_handle = int(event["rmw_subscription_handle"])
        except (KeyError, TypeError, ValueError):
            return
        self.state.rmw_sub_node_map[rmw_handle] = node_name
        self.state.rmw_sub_topic_map[rmw_handle] = topic_name

    def _handle_rmw_take(self, event, pid: int, ts_wall: int):
        """ros2:rmw_take → transport latency of the message.

        The field ``source_timestamp`` is the instant at which the SENDER stamped the message; ``ts_wall`` is the instant at which this process takes it from the middleware. The difference is the take delay, transport plus the wait in the reader's queue: the callback columns say how long a callback RUNS, this says how long a message WAITS.

        Three cases that must be kept apart, and none of the three is an error:
          * ``taken = 0`` -> the executor looked and there was nothing. It is not a delivery: it is neither counted nor measured.
          * ``source_timestamp = 0`` -> the middleware did not stamp (it happens with some QoS settings and with intra-process messages). The message is counted as taken, but the latency does not exist and is not invented.
          * negative latency -> the clocks of the sender and of the receiver do not share the epoch. On a single machine it does not happen (0 out of 4,000 consecutive takes in simulation), but if it did, writing it as zero would turn an unmeasured value into a measurement: it is discarded and counted apart.
        """
        try:
            taken = int(event["taken"])
        except (KeyError, TypeError, ValueError):
            return
        if taken != 1:
            return

        try:
            rmw_handle = int(event["rmw_subscription_handle"])
        except (KeyError, TypeError, ValueError):
            rmw_handle = 0

        node_name = self.state.rmw_sub_node_map.get(rmw_handle)
        if node_name is not None:
            route = "handle"
        else:
            # No link: fall back on the process, exactly as the psutil metrics do. It is less precise, it is not wrong, and the route is counted in stats["take_via"] (attribution_source has no field for the take).
            topic_hint = self.state.rmw_sub_topic_map.get(rmw_handle)
            node_name, route = self.state.resolve_node(
                pid, rmw_handle, topic_hint=topic_hint
            )
        self.state.count_route("take_via", route)
        if not self.state.should_track_node(node_name):
            return

        wid = self.state.window_id(ts_wall)
        self.state.nodes_take_measured.add(node_name)
        nwd = self.state.window_bucket(wid, node_name)
        if nwd is None:
            return
        nwd.take_count += 1

        try:
            src = int(event["source_timestamp"])
        except (KeyError, TypeError, ValueError):
            return
        if src <= 0:
            return
        lat_us = (ts_wall - src) / 1000.0
        if lat_us < 0:
            self._take_lat_negative += 1
            return
        nwd.take_lat_us.append(lat_us)

    def _handle_rclcpp_subscription_init(self, event):
        """ros2:rclcpp_subscription_init → bridge rcl handle ↔ rclcpp handle.

        rclcpp wraps each ``rcl_subscription_t`` in a
        ``rclcpp::SubscriptionBase`` whose pointer is used by
        ``rclcpp_subscription_callback_added``. This tracepoint exposes
        both the rcl handle (``subscription_handle``) and the rclcpp
        handle (``subscription``), so we propagate the owning node
        from the rcl-indexed maps to the rclcpp-indexed ones. After
        this, the callback_added handler can look up the rclcpp handle
        directly.
        """
        try:
            sub_rcl = int(event["subscription_handle"])
            sub_rclcpp = int(event["subscription"])
        except (KeyError, TypeError):
            return
        node_name = self.state.subscription_node_map.get(sub_rcl)
        topic = self.state.subscription_topic_map.get(sub_rcl)
        if node_name:
            self.state.subscription_node_map[sub_rclcpp] = node_name
        if topic:
            self.state.subscription_topic_map[sub_rclcpp] = topic

    def _handle_subscription_callback_added(self, event):
        """ros2:rclcpp_subscription_callback_added → map callback → (node, topic).

        The field name for the subscription reference varies between
        tracetools builds: the canonical Humble and Jazzy schema uses ``subscription_handle``, but the build shipping with the PAL alum-25.01 images uses ``subscription``. Both are accepted.
        """
        sub_handle = None
        for key in ("subscription_handle", "subscription"):
            try:
                sub_handle = int(event[key])
                break
            except (KeyError, TypeError):
                continue
        if sub_handle is None:
            return
        try:
            cb_handle = int(event["callback"])
        except (KeyError, TypeError):
            return

        node_name = self.state.subscription_node_map.get(sub_handle)
        topic = self.state.subscription_topic_map.get(sub_handle)
        if node_name:
            self.state.callback_node_map[cb_handle] = node_name
        if topic:
            self.state.callback_topic_map[cb_handle] = topic

    def _handle_publisher_init(self, event, pid: int):
        """ros2:rcl_publisher_init → map publisher → (node, topic).

        Same attribution priority as _handle_subscription_init:
          1. node_handle → node_name via node_handle_map (ground truth).
          2. resolve_for_registration (topic-prefix + same-PID guard)
             as fallback when node_handle is missing.
        """
        try:
            pub_handle = int(event["publisher_handle"])
            topic_name = str(event["topic_name"])
        except (KeyError, TypeError):
            return

        node_name = None
        try:
            node_handle = int(event["node_handle"])
            node_name = self.state.node_handle_map.get(node_handle)
        except (KeyError, TypeError):
            pass

        if node_name is None:
            node_name = self.state.resolve_for_registration(pid, topic_name)

        self.state.publisher_map[pub_handle] = (node_name, topic_name)
        self.state.publisher_topic_map[pub_handle] = topic_name

    # ── Timer callback resolution ──
    #
    # The subscription chain does not cover timer callbacks, so without the handlers below every timer callback in a multi-node process falls back to pid_node_map and goes to whichever node registered first in that PID.
    #
    # The chain needs three events per timer:
    #
    #   rcl_timer_init(timer_handle)
    #        the timer is created; its owning node is not known yet.
    #   rclcpp_timer_link_node(timer_handle, node_handle)
    #        the owning node: node_handle is looked up in node_handle_map (filled by _handle_node_init) and timer_handle -> node_name is recorded.
    #   rclcpp_timer_callback_added(timer_handle, callback)
    #        a callback is attached to the timer: the owning node goes into callback_node_map, keyed by the callback handle, and every callback_start / callback_end carrying that handle resolves to the node.
    #
    # The events are applied in the order they arrive, and rclcpp (Humble) emits rclcpp_timer_callback_added in the constructor of the timer, BEFORE rclcpp_timer_link_node. So for the timers a C++ node creates the callback finds no node yet, and those callbacks are attributed by process: a limit of this collector, not of ROS 2. The timers of Python nodes traced by tools/rclpy_tracing resolve, because that module emits the link first.

    def _handle_timer_init(self, event, pid: int):
        """ros2:rcl_timer_init → a timer handle exists but is not linked.

        There is nothing to do here yet: the chain is driven by the
        subsequent rclcpp_timer_link_node. We keep the handler for
        symmetry with the other event types and to make it easy to
        extend later (for example, to record timer periods).
        """
        return

    def _handle_timer_link_node(self, event, pid: int):
        """ros2:rclcpp_timer_link_node → map timer_handle -> node_name."""
        try:
            timer_handle = int(event["timer_handle"])
            node_handle = int(event["node_handle"])
        except (KeyError, TypeError):
            return
        node_name = self.state.node_handle_map.get(node_handle)
        if node_name:
            self.state.timer_node_map[timer_handle] = node_name

    def _handle_timer_callback_added(self, event, pid: int):
        """ros2:rclcpp_timer_callback_added → map callback_handle -> node_name.

        Completes the timer chain. The callback handle is now resolvable
        to its owning node even when multiple nodes share the PID.
        """
        try:
            timer_handle = int(event["timer_handle"])
            cb_handle = int(event["callback"])
        except (KeyError, TypeError):
            return
        node_name = self.state.timer_node_map.get(timer_handle)
        if node_name:
            self.state.callback_node_map[cb_handle] = node_name

    # ── Service chain ──
    #
    # Same shape as the timer chain:
    #
    #   1. rcl_service_init(service_handle, node_handle, service_name)
    #        the service is born and says which node it belongs to
    #   2. rclcpp_service_callback_added(service_handle, callback)
    #        the service callback is attached: from here on every
    #        callback_start/end with that handle resolves to the right node.
    #
    # Without this chain the service callbacks of a process with several nodes fall on the first node of the PID (route "pid_ambiguo"). The two tracepoints are not in the shipped config.yaml: they come in from the creation session, if whoever creates it enables them, otherwise these handlers are never called.

    def _handle_service_init(self, event, pid: int):
        """ros2:rcl_service_init → map service_handle -> node_name."""
        try:
            service_handle = int(event["service_handle"])
        except (KeyError, TypeError, ValueError):
            return
        node_name = None
        try:
            node_handle = int(event["node_handle"])
            node_name = self.state.node_handle_map.get(node_handle)
        except (KeyError, TypeError, ValueError):
            pass
        if node_name is None:
            # Without a known node_handle fall back on the PID, as for publishers and subscriptions; the service name has no reliable controller prefix, so no resolution by topic.
            node_name = self.state.pid_node_map.get(pid)
        if node_name:
            self.state.service_node_map[service_handle] = node_name

    def _handle_service_callback_added(self, event):
        """ros2:rclcpp_service_callback_added → map callback -> node_name."""
        try:
            service_handle = int(event["service_handle"])
            cb_handle = int(event["callback"])
        except (KeyError, TypeError, ValueError):
            return
        node_name = self.state.service_node_map.get(service_handle)
        if node_name:
            self.state.callback_node_map[cb_handle] = node_name

    # ── Raw event saving ──

    def _save_raw_event(self, ts_wall: int, event_name: str, event,
                        pid: int, tid: int, cpu_id: int):
        """Append event to raw buffer for later CSV writing."""
        details = {}
        try:
            payload = getattr(event, 'payload_field', None)
            fields = payload if payload is not None else event
            for fname in fields:
                val = fields[fname]
                details[fname] = val if isinstance(val, (int, float, str, bool)) else str(val)
        except Exception:
            pass

        self.state.raw_buffer.append({
            "timestamp_ns": ts_wall,
            "timestamp_iso": ns_to_iso(ts_wall),
            "event_type": event_name,
            "node_name": self.state.get_node_for_event(pid),
            "pid": pid,
            "tid": tid,
            "cpu_id": cpu_id,
            "details": json.dumps(details, default=str),
        })
