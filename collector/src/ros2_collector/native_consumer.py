"""Thread 1, native version, experimental: reads the C++ aggregator instead of the trace.

##############################################################
# WHY IT EXISTS                                              #
##############################################################
The Python TraceConsumer crosses the C-Python boundary once per event: it creates an object for the message, one for the event, reads the fields through the bt2 bindings, takes a lock and updates some dictionaries. A simulation container can emit about 227,000 events per second, and the Python path digests a third of them. The lag grows by twenty seconds every thirty, and since the LTTng ring is in --overwrite no lag remains: when the ring fills up the events are thrown away, and the CSV shows counts lower than the truth without anything signalling it.

`ros2_trace_agg` does the same work in C++, at 1,379,720 events per second on a recorded trace where the Python path decodes 40,411. It hands back here, for every closed window, the groups already aggregated: a few hundred rows every ten seconds instead of two million events. It handles callbacks, publications and the creation events, not ros2:rmw_take, so with this path the take columns stay empty.

##############################################################
# THE DIVISION OF LABOUR                                     #
##############################################################
The C++ does ONLY the hot path: it pairs callback_start with callback_end, measures the durations, counts the publications, and puts everything in the bucket of the right window. The groups stay identified by the raw handles, (pid, callback_handle) and (pid, publisher_handle).

The resolution of the node name stays HERE, and uses exactly the same functions as the Python path: the initialisation events arrive forwarded as they are and go through the same handlers of TraceConsumer, so the maps are built in the same way. There is no second copy of that logic: two copies that diverge would give two different numbers without saying so.

The count that makes the division sensible: the initialisation events are a few thousand at startup and then almost zero, and the groups to resolve are a few hundred per window. The work of Python goes from 227,000 resolutions per second to about thirty every ten seconds.

##############################################################
# WHAT ARRIVES ON THE PIPE                                   #
##############################################################
Lines on stdout, a type letter and a JSON object. The only record that carries raw bytes is the window one: after its newline follow exactly "nb" bytes, the durations in nanoseconds as little endian uint32, in the order of the groups of the "cb" array. See native/src/emitter.hpp.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

log = logging.getLogger("ros2_collector")

# Name of the executable. It is looked up first next to the package (normal installation), then in the PATH, then in the build tree: this last case serves only developers, and must not be the path relied upon on the robot.
BINARY = "ros2_trace_agg"


def find_binary(explicit: str | None = None) -> str | None:
    """Path of the aggregator, or None if it is not there."""
    if explicit:
        return explicit if Path(explicit).is_file() else None
    here = Path(__file__).resolve().parent
    candidates = [
        here.parent.parent / "native" / "build" / BINARY,
        here.parent.parent / "build" / BINARY,
    ]
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return str(c)
    found = shutil.which(BINARY)
    return found


def read_records(fh):
    """Generate (type, object, durations) reading the stream of the aggregator.

    `durations` is an ndarray of uint32 in nanoseconds, already split by group, only for the window records; otherwise None.

    The stream is binary on purpose: the durations are hundreds of thousands of numbers per window and in JSON they would be a megabyte of text to parse every ten seconds, that is again a cost per sample, which is exactly what we are removing.
    """
    while True:
        line = fh.readline()
        if not line:
            return
        line = line.strip()
        if not line or len(line) < 2:
            continue
        kind = line[0:1].decode("ascii", "replace")
        try:
            obj = json.loads(line[2:])
        except (ValueError, UnicodeDecodeError):
            # A malformed line must not bring the collector down, but it must not go unnoticed either: it is the symptom of a truncated stream, that is of incomplete data.
            log.warning("unreadable record from the aggregator: %r", line[:120])
            continue

        if kind != "W":
            yield kind, obj, None
            continue

        nb = int(obj.get("nb", 0))
        blob = b""
        while len(blob) < nb:
            chunk = fh.read(nb - len(blob))
            if not chunk:
                log.error("truncated stream: expected %d bytes of durations, "
                          "got %d. Window %s is incomplete.",
                          nb, len(blob), obj.get("wid"))
                return
            blob += chunk
        yield kind, obj, np.frombuffer(blob, dtype="<u4")


class NativeTraceConsumer(threading.Thread):
    """Start the C++ aggregator and pour its results into SharedState."""

    def __init__(self, state, source: str, live: bool, binary: str | None = None,
                 grace_windows: int = 2, stats_seconds: float = 30.0):
        super().__init__(name="NativeTraceConsumer", daemon=True)
        self.state = state
        self.source = source
        self.live = live
        self.binary = binary
        self.grace_windows = grace_windows
        self.stats_seconds = stats_seconds
        self.proc = None
        self._last_heartbeat = 0.0

    # ── Startup ──

    def _argv(self) -> list:
        argv = [
            self.binary,
            "--live" if self.live else "--ctf", self.source,
            "--t0-ns", str(int(self.state.t0)),
            "--window-ns", str(int(self.state.config["window_seconds"] * 1e9)),
            "--grace-windows", str(int(self.grace_windows)),
            "--stats-seconds", str(self.stats_seconds),
        ]
        return argv

    def run(self):
        if not self.binary:
            log.error("native aggregator not found: the callback channel "
                      "will stay at zero. Build it with "
                      "cmake -S native -B native/build && cmake --build native/build")
            self.state.consumer_done.set()
            return

        argv = self._argv()
        log.info("NativeTraceConsumer: %s", " ".join(argv))
        try:
            self.proc = subprocess.Popen(
                argv, stdout=subprocess.PIPE, stderr=None,
                bufsize=1024 * 1024)
        except OSError as e:
            log.error("cannot start the aggregator: %s", e)
            self.state.consumer_done.set()
            return

        try:
            self._consume()
        finally:
            self._close()
            self.state.consumer_done.set()

    def _close(self):
        if not self.proc:
            return
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        rc = self.proc.poll()
        # An aggregator that dies while the collector keeps writing CSVs would produce files with the callback columns at zero and no error anywhere. It happened three times on this project with other silent defects: here the exit code is always declared.
        if rc not in (0, -15, None):
            log.error("the aggregator exited with code %s: the columns "
                      "cb_* and pub_count of this session are incomplete.", rc)
        else:
            log.info("aggregator closed (code %s)", rc)

    # ── Consumption ──

    def _consume(self):
        for kind, obj, durations in read_records(self.proc.stdout):
            if self.state.stop_reading.is_set():
                break
            if kind == "M":
                self._metadata(obj)
            elif kind == "W":
                self._window(obj, durations)
            elif kind == "S":
                self._heartbeat(obj)
            elif kind == "H":
                log.info("aggregator started: t0=%s window=%ss source=%s",
                         obj.get("t0"), int(obj.get("win_ns", 0)) // 10**9,
                         obj.get("src"))
            elif kind == "E":
                log.info("aggregator: end of stream (%s)", obj.get("reason"))

    def _metadata(self, obj):
        """An initialisation event, passed to the usual handlers.

        The handlers of TraceConsumer read the fields with `event["name"]` and catch KeyError: a dictionary works exactly like the bt2 object, so they are reused without touching them. That is the point of the division of labour: the resolution logic stays in a single copy.
        """
        name = obj.get("n", "")
        pid = int(obj.get("pid", 0))
        fields = obj.get("f") or {}
        tc = self._handlers()
        with self.state.lock:
            self.state.stats["total_events"] += 1
            if name == "ros2:rcl_node_init":
                # "ts" is already wall time (ts_raw + offset, main.cpp): it goes into the name -> pid history as the birth date of the node.
                ts = obj.get("ts")
                tc._handle_node_init(fields, pid,
                                     int(ts) if ts is not None else None)
            elif name == "ros2:rcl_subscription_init":
                tc._handle_subscription_init(fields, pid)
            elif name == "ros2:rclcpp_subscription_init":
                tc._handle_rclcpp_subscription_init(fields)
            elif name == "ros2:rclcpp_subscription_callback_added":
                tc._handle_subscription_callback_added(fields)
            elif name == "ros2:rcl_publisher_init":
                tc._handle_publisher_init(fields, pid)
            elif name == "ros2:rcl_timer_init":
                tc._handle_timer_init(fields, pid)
            elif name == "ros2:rclcpp_timer_link_node":
                tc._handle_timer_link_node(fields, pid)
            elif name == "ros2:rclcpp_timer_callback_added":
                tc._handle_timer_callback_added(fields, pid)

    def _handlers(self):
        """A TraceConsumer used only for its handlers, as postprocess does."""
        if not hasattr(self, "_tc"):
            from .trace_consumer import TraceConsumer
            tc = TraceConsumer(self.state, "native")
            tc._clock_calibrated = True   # the calibration is done by the C++
            self._tc = tc
        return self._tc

    def _window(self, obj, durations):
        """A closed window: resolve the groups into node names and pour them in."""
        wid = int(obj["wid"])
        groups = obj.get("cb") or []
        pubs = obj.get("pub") or []

        if obj.get("sat"):
            log.warning("window %d: %d durations above 4.29 s were "
                        "clipped at the uint32 ceiling.", wid, obj["sat"])
        if obj.get("drop"):
            log.warning("window %d: %d samples not kept because of the memory "
                        "cap. Counts and sums stay exact, standard deviation "
                        "and percentiles are on a subset.",
                        wid, obj["drop"])

        # The durations arrive in a single block, in the order of the groups.
        cuts = []
        start = 0
        for g in groups:
            n_samples = int(g[6])
            cuts.append((start, start + n_samples))
            start += n_samples

        with self.state.lock:
            for i, g in enumerate(groups):
                pid, handle, n, sum_ns, min_ns, max_ns, _ = (
                    int(g[0]), int(g[1]), int(g[2]), int(g[3]),
                    int(g[4]), int(g[5]), int(g[6]))
                hint = self.state.callback_topic_map.get(handle)
                node = self.state.get_node_for_event(
                    pid, handle, topic_hint=hint)
                if not self.state.should_track_node(node):
                    continue
                if n:
                    # Callback channel measured: same bookkeeping as the Python path, it serves the NA versus zero of schema v2.
                    self.state.nodes_cb_measured.add(node)
                nwd = self.state.window_bucket(wid, node)
                if nwd is None:
                    self.state.stats["late_events_after_flush"] += n
                    continue
                a, b = cuts[i]
                nwd.cb_count += n
                nwd.cb_sum_ns += sum_ns
                if n:
                    nwd.cb_min_ns = min(nwd.cb_min_ns, min_ns)
                    nwd.cb_max_ns = max(nwd.cb_max_ns, max_ns)
                if b > a and durations is not None:
                    nwd.cb_ns_arrays.append(durations[a:b])

            for p in pubs:
                pid, handle, count = int(p[0]), int(p[1]), int(p[2])
                entry = self.state.publisher_map.get(handle)
                if entry is not None:
                    node = entry[0]
                else:
                    topic = self.state.publisher_topic_map.get(handle)
                    node = self.state.get_node_for_event(pid, topic_hint=topic)
                if not self.state.should_track_node(node):
                    continue
                if count:
                    self.state.nodes_pub_measured.add(node)
                nwd = self.state.window_bucket(wid, node)
                if nwd is None:
                    self.state.stats["late_events_after_flush"] += count
                    continue
                nwd.pub_count += count

            # The watermark rises ONLY now, after the data of the window are in. The flusher decides from this when a window is complete: raising it earlier would let it close a window we are still filling.
            wm = int(obj.get("wm", 0))
            if wm > self.state.watermark:
                self.state.watermark = wm

    def _heartbeat(self, obj):
        """The heartbeat of the aggregator, republished in the collector log.

        It makes the lag visible while it happens. An aggregator that falls behind is not a problem in itself: it becomes one when the LTTng ring wraps and the events disappear, and at that point the data carry no trace of the fact that they are missing.
        """
        now = time.monotonic()
        self._last_heartbeat = now
        self.state.stats["total_events"] = int(obj.get("ev", 0))
        log.info("[agg] events=%s (%s/s) callback=%s pub=%s open_windows=%s "
                 "active_callbacks=%s late=%s blocked=%sms",
                 obj.get("ev"), obj.get("ev_s"), obj.get("cb"), obj.get("pub"),
                 obj.get("open"), obj.get("active"), obj.get("late"),
                 obj.get("blocked_ms"))
        if int(obj.get("blocked_ms", 0)) > 1000:
            log.warning("[agg] the aggregator spent %s ms blocked "
                        "writing: the reader is not keeping up and the LTTng ring "
                        "risks wrapping. Check the load of the machine.",
                        obj.get("blocked_ms"))
        if int(obj.get("open", 0)) > 8:
            log.warning("[agg] %s windows still open in the aggregator: "
                        "it is accumulating lag on the trace.", obj.get("open"))
