"""
Thread 3: Window flusher.

Periodically checks if time windows are complete and writes them to CSV.

Flush criteria:
    A window with ID W, covering [T0 + W*window_seconds, T0 + (W+1)*window_seconds), is flushed when:

    1. WATERMARK READY: the trace watermark (latest event timestamp) has passed window_end + grace_period_seconds. In disk mode nothing decodes the trace during the run, and the watermark is the wall clock.

    2. OR STREAM STALLED: the watermark has not advanced for stream_stall_seconds of wall clock, so a dead relay cannot pin windows in memory forever.

    The flusher checks these conditions every second.

cb_cpu_share computation:
    When flushing, the flusher computes per-node CPU attribution for
    nodes sharing a PID. This is a two-pass algorithm:

    Pass 1: For each node, compute cb_cpu_time_us = sum(all callback durations).
    Group by PID: sum cb_cpu_time_us for all nodes with the same PID.

    Pass 2: For each node, cb_cpu_share = my_cb_time / pid_total_cb_time.
    This gives a 0-1 fraction representing how much of the process's
    callback CPU time is attributable to this node.

    Example: if /arm_left spends 800 µs in callbacks and /head 1200 µs, and both are in PID 5723, then arm_left gets share=0.4 and head share=0.6. The durations are wall-clock time; multiplying the share by the process CPU% gives a per-node estimate.
"""

import logging
import math
import threading
import time
from collections import Counter, defaultdict
from typing import Optional

from .models import GlobalMetricsSample
from .state import SharedState
from .stats import safe_mean, safe_std, safe_min, safe_max, percentile, ns_to_iso
from .writers import RollingCSVWriter


def _sorted_percentile(values, p: float) -> float:
    """Percentile on an ALREADY sorted vector, with the same linear interpolation as stats.percentile.

    The formula is copied instead of calling numpy.percentile on purpose: numpy offers nine different interpolation methods and its default does not match this one. A percentile computed in two different ways by the Python and the native path would make their outputs not comparable.
    """
    n = values.size
    if n == 0:
        return 0.0
    k = (n - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(values[int(k)])
    return float(values[f]) * (c - k) + float(values[c]) * (k - f)


def _trace_statistics(nwd) -> dict:
    """The columns that derive from the callback durations.

    Two possible sources. The Python path fills `cb_durations_us`, a list of floats, and everything is computed from there. The native path fills `cb_ns_arrays`, blocks of uint32 in nanoseconds, plus sum, minimum and maximum already exact.

    A difference worth knowing, because it is real even if tiny: in the native path mean and callback time are derived from the INTEGER sum of the nanoseconds, so they are more precise than the sequential float sum of the Python path. The gap is below a billionth of a microsecond and disappears in the rounding to two decimals of the CSV row.
    """
    if not nwd.cb_ns_arrays:
        d = nwd.cb_durations_us
        return {
            "cb_mean_us": safe_mean(d),
            "cb_std_us": safe_std(d),
            "cb_min_us": safe_min(d),
            "cb_max_us": safe_max(d),
            "cb_p95_us": percentile(d, 95),
            "cb_p99_us": percentile(d, 99),
            "cb_cpu_time_us": sum(d) if d else 0.0,
        }

    import numpy as np
    samples = (np.concatenate(nwd.cb_ns_arrays).astype(np.float64) / 1000.0)
    samples.sort()
    n_exact = nwd.cb_count
    sum_us = nwd.cb_sum_ns / 1000.0
    return {
        "cb_mean_us": (sum_us / n_exact) if n_exact else 0.0,
        "cb_std_us": float(samples.std(ddof=1)) if samples.size > 1 else 0.0,
        "cb_min_us": (nwd.cb_min_ns / 1000.0) if n_exact else 0.0,
        "cb_max_us": nwd.cb_max_ns / 1000.0,
        "cb_p95_us": _sorted_percentile(samples, 95),
        "cb_p99_us": _sorted_percentile(samples, 99),
        "cb_cpu_time_us": sum_us,
    }

log = logging.getLogger("ros2_collector")


class WindowFlusher(threading.Thread):
    """Flushes completed time windows to CSV files."""

    def __init__(self, state: SharedState,
                 agg_writer: Optional[RollingCSVWriter],
                 raw_writer: Optional[RollingCSVWriter]):
        super().__init__(name="WindowFlusher", daemon=True)
        self.state = state
        self.agg_writer = agg_writer
        self.raw_writer = raw_writer
        self.window_seconds = state.config["window_seconds"]
        self.grace_ns = state.config["grace_period_seconds"] * 1_000_000_000
        # Wall-clock seconds without the watermark advancing before we assume
        # the stream is dead and flush whatever is pending. This is the ONLY
        # place wall-clock time may close a window: see _flush_ready_windows.
        self.stall_ns = state.config["stream_stall_seconds"] * 1_000_000_000
        self.disk_mode = state.config.get("capture_mode", "live") == "disk"
        # Schema 2 (config onesta.enabled): NA where nothing was measured, declared provenance, generation counter. With onesta.enabled false the row is schema 1, byte for byte.
        self.honesty = state.honesty_enabled
        self._last_watermark = 0
        self._last_watermark_wall = time.time_ns()

    def run(self):
        log.info("WindowFlusher started (window: %ds, grace: %ds)",
                 self.window_seconds, self.state.config["grace_period_seconds"])

        # Wait for the first window + grace period to complete
        time.sleep(self.window_seconds + self.state.config["grace_period_seconds"])

        while not self.state.shutdown.is_set():
            try:
                self._flush_ready_windows()
            except Exception as e:
                log.error("WindowFlusher error: %s", e, exc_info=True)
            self.state.shutdown.wait(timeout=1.0)

        # Final flush: write all remaining windows on shutdown.
        # Wait for the trace consumer to finish draining first, otherwise the
        # last windows are written while events for them are still arriving
        # and would then be dropped as late.
        drain_s = self.state.config.get("drain_timeout_seconds", 300)
        if not self.state.consumer_done.wait(timeout=drain_s + 30):
            log.warning("Trace consumer still draining after %ds: the last "
                        "windows may be incomplete.", drain_s + 30)
        self._flush_all_remaining()
        log.info("WindowFlusher stopped. Total windows flushed: %d",
                 self.state.stats["total_windows_flushed"])
        late = self.state.stats["late_events_after_flush"]
        if late:
            log.warning(
                "%d events arrived for windows already written and were "
                "dropped (%.3f%% of %d). If this is not negligible, raise "
                "grace_period_seconds.",
                late, 100.0 * late / max(1, self.state.stats["total_events"]),
                self.state.stats["total_events"])

    # ── Flush scheduling ──

    def _flush_ready_windows(self):
        """Identify and flush all windows whose data is complete.

        A window is complete when the TRACE has moved past it, not when the wall clock has. babeltrace delivers live events with a lag that grows with the event rate: at about 26,000 events per second the consumer runs minutes behind real time while still keeping up in throughput, and a deadline on the wall clock closes windows long before their events are delivered: on one long live session 54.65% of the events arrived after their window had been closed that way.

        Wall clock is used for one thing only: noticing that the stream has stopped advancing, so a dead relay cannot pin windows in memory forever.
        """
        now_ns = time.time_ns()

        with self.state.lock:
            if self.disk_mode:
                # In disk mode nothing decodes trace events, so the watermark
                # never advances and the rule above would never fire: the
                # stall fallback would close every window at once and every
                # psutil sample after it would count as late (measured: 29036
                # samples dropped in 10 minutes). Here the only producer is
                # the psutil sampler, which runs in real time, so wall clock
                # IS the right clock.
                watermark = now_ns
            else:
                watermark = self.state.watermark

            if watermark > self._last_watermark:
                self._last_watermark = watermark
                self._last_watermark_wall = now_ns
            stream_stalled = (now_ns - self._last_watermark_wall) >= self.stall_ns

            wids_to_flush = []
            for wid in sorted(self.state.windows.keys()):
                window_end = self.state.window_end_ns(wid)

                if watermark >= (window_end + self.grace_ns) or stream_stalled:
                    wids_to_flush.append(wid)

            if stream_stalled and wids_to_flush:
                log.warning("Watermark has not advanced for %ds: flushing %d "
                            "pending windows and assuming the stream is dead.",
                            self.stall_ns // 1_000_000_000, len(wids_to_flush))

            for wid in wids_to_flush:
                self._flush_window(wid)

            # The number of pending windows measures how far the consumer is
            # behind. It is bounded by the delivery lag, not by the run length,
            # so a steady value is fine and a growing one is not.
            pending = len(self.state.windows)
            if pending > self.state.stats.get("max_windows_pending", 0):
                self.state.stats["max_windows_pending"] = pending
                # Every pending window holds one duration sample per callback,
                # so a lag that keeps growing turns into unbounded memory.
                if pending in (60, 120, 240, 480):
                    log.warning(
                        "%d windows pending (%ds of trace held in memory): the "
                        "consumer is falling behind the live stream. Watch RSS.",
                        pending, pending * self.window_seconds)

    def _flush_all_remaining(self):
        """Flush all windows regardless of watermark (called at shutdown)."""
        with self.state.lock:
            for wid in sorted(self.state.windows.keys()):
                self._flush_window(wid)

            # Drain raw event buffer
            if self.raw_writer and self.state.raw_buffer:
                self.raw_writer.write_rows(self.state.raw_buffer)
                self.state.raw_buffer.clear()

    # ── Window flush ──

    def _flush_window(self, wid: int):
        """Aggregate one window's data and write to CSV.

        Steps:
        1. Pop window data and global samples from SharedState (frees memory)
        2. Compute global metric averages
        3. Compute cb_cpu_time_us and cb_cpu_share (two-pass algorithm)
        4. Compute aggregated statistics for each node
        5. Write one CSV row per node
        6. Drain raw buffer up to this window's end
        """
        window_data = self.state.windows.pop(wid, {})
        global_samples = self.state.global_samples.pop(wid, [])

        # Seal the window before writing: from here on, any event landing in
        # it is dropped and counted, never appended as an extra row.
        self.state.flushed_wids.add(wid)

        if not window_data and not global_samples:
            return

        g = self._aggregate_global(global_samples)
        window_start_iso = ns_to_iso(self.state.window_start_ns(wid))
        window_end_iso = ns_to_iso(self.state.window_end_ns(wid))
        window_end_ns = self.state.window_end_ns(wid)

        # ── Pass 1: compute cb_cpu_time_us per node ──
        # The trace statistics are computed only once here: they serve both the per-PID total of this pass and the row of the next pass, and with the native path they cost a sort, not a field access.
        trace_stats = {n: _trace_statistics(nwd)
                       for n, nwd in window_data.items()}
        node_cb_cpu_time = {n: s["cb_cpu_time_us"] for n, s in trace_stats.items()}

        # ── Group by PID: total cb_cpu_time per process ──
        pid_total_cb_cpu = defaultdict(float)
        for node_name in window_data:
            pid = self.state.node_pid_map.get(node_name, 0)
            pid_total_cb_cpu[pid] += node_cb_cpu_time[node_name]

        # ── Honest bookkeeping, once per window ──
        if self.honesty:
            # How many node names live on each PID: if more than one, the psutil metrics of the row belong to the shared process and the row declares it (`psutil_condiviso`) instead of copying them silently. A Counter over about 200 entries every 10 s: no cost.
            pid_count = Counter(self.state.node_pid_map.values())
            generation = self.state.generation_for_window(wid)
            globals_present = bool(global_samples)

        # ── Pass 2: write one row per node ──
        for node_name, nwd in window_data.items():
            pid = self.state.node_pid_map.get(node_name, 0)
            my_cb_time = node_cb_cpu_time[node_name]
            pid_total = pid_total_cb_cpu.get(pid, 0.0)
            cb_cpu_share = (my_cb_time / pid_total) if pid_total > 0 else 0.0

            row = {
                "window_start": window_start_iso,
                "window_end": window_end_iso,
                "window_id": wid,
                "node_name": node_name,
                "pid": pid,
                # Trace metrics
                "cb_count": nwd.cb_count,
                "cb_mean_us": round(trace_stats[node_name]["cb_mean_us"], 2),
                "cb_std_us": round(trace_stats[node_name]["cb_std_us"], 2),
                "cb_min_us": round(trace_stats[node_name]["cb_min_us"], 2),
                "cb_max_us": round(trace_stats[node_name]["cb_max_us"], 2),
                "cb_p95_us": round(trace_stats[node_name]["cb_p95_us"], 2),
                "cb_p99_us": round(trace_stats[node_name]["cb_p99_us"], 2),
                "pub_count": nwd.pub_count,
                # Message take from the middleware: how long the message WAITED, which is a different thing from how long the callback ran.
                "take_count": nwd.take_count,
                "take_lat_mean_us": round(safe_mean(nwd.take_lat_us), 2),
                "take_lat_p95_us": round(percentile(nwd.take_lat_us, 95), 2),
                "take_lat_max_us": round(safe_max(nwd.take_lat_us), 2),
                # Per-node CPU estimation
                "cb_cpu_time_us": round(my_cb_time, 2),
                "cb_cpu_share": round(cb_cpu_share, 4),
                # Per-process system metrics
                "cpu_pct_mean": round(safe_mean(nwd.cpu_samples), 2),
                "cpu_pct_max": round(safe_max(nwd.cpu_samples), 2),
                "rss_mb_mean": round(safe_mean(nwd.rss_samples), 2),
                "rss_mb_max": round(safe_max(nwd.rss_samples), 2),
                "vms_mb_mean": round(safe_mean(nwd.vms_samples), 2),
                "num_threads_mean": round(safe_mean(nwd.threads_samples), 1),
                "io_read_kbs": round(safe_mean(nwd.io_read_rate_samples), 2),
                "io_write_kbs": round(safe_mean(nwd.io_write_rate_samples), 2),
                "vol_ctx_per_s": round(safe_mean(nwd.vol_ctx_rate_samples), 2),
                "invol_ctx_per_s": round(safe_mean(nwd.invol_ctx_rate_samples), 2),
                "majflt_al_s": round(safe_mean(nwd.majflt_rate_samples), 2),
                "minflt_al_s": round(safe_mean(nwd.minflt_rate_samples), 2),
                # Global system metrics
                "global_cpu_pct": round(g["cpu_pct"], 2),
                "global_ram_pct": round(g["ram_pct"], 2),
                "global_ram_avail_mb": round(g["ram_avail_mb"], 1),
                "load_avg_1m": round(g["load_1m"], 2),
                "load_avg_5m": round(g["load_5m"], 2),
                "cpu_freq_ghz": round(g["cpu_freq_ghz"], 3),
                # GPU metrics
                "gpu_util_pct": round(g["gpu_util_pct"], 1),
                "gpu_mem_used_mb": round(g["gpu_mem_used_mb"], 1),
                "gpu_mem_total_mb": round(g["gpu_mem_total_mb"], 1),
                "gpu_temp_c": round(g["gpu_temp_c"], 1),
            }

            if self.honesty:
                self._honest_row(row, node_name, nwd, pid, pid_count,
                                 globals_present, generation,
                                 g.get("cpu_freq_measured", True))
                self.state.node_last_window[node_name] = max(
                    wid, self.state.node_last_window.get(node_name, wid))

            if self.agg_writer:
                self.agg_writer.write_row(row)

        # ── Drain raw buffer ──
        if self.raw_writer and self.state.raw_buffer:
            to_flush = [ev for ev in self.state.raw_buffer
                        if ev["timestamp_ns"] <= window_end_ns]
            to_keep = [ev for ev in self.state.raw_buffer
                       if ev["timestamp_ns"] > window_end_ns]
            if to_flush:
                self.raw_writer.write_rows(to_flush)
            self.state.raw_buffer = to_keep

        self.state.stats["total_windows_flushed"] += 1
        log.debug("Flushed window %d (%s → %s): %d nodes",
                  wid, window_start_iso, window_end_iso, len(window_data))

    # ── Schema 2: NA versus zero and declared provenance ──

    # The fields of the callback group that are NA without a trace channel.
    _CB_FIELDS = ("cb_count", "cb_mean_us", "cb_std_us", "cb_min_us",
                  "cb_max_us", "cb_p95_us", "cb_p99_us", "cb_cpu_time_us",
                  "cb_cpu_share")
    # The duration statistics: NA even with a live channel when the window has no sample (the mean of zero samples is not 0, it does not exist).
    _CB_STAT_FIELDS = ("cb_mean_us", "cb_std_us", "cb_min_us", "cb_max_us",
                       "cb_p95_us", "cb_p99_us")
    # The fields of the message take from the middleware. Same two-level structure as the callbacks: without a channel they are all NA, with a live channel but an empty window the count stays and the statistics drop.
    _TAKE_FIELDS = ("take_count", "take_lat_mean_us", "take_lat_p95_us",
                    "take_lat_max_us")
    _TAKE_STAT_FIELDS = ("take_lat_mean_us", "take_lat_p95_us",
                         "take_lat_max_us")
    _GLOBAL_FIELDS = ("global_cpu_pct", "global_ram_pct",
                      "global_ram_avail_mb", "load_avg_1m", "load_avg_5m",
                      "cpu_freq_ghz")
    _GPU_FIELDS = ("gpu_util_pct", "gpu_mem_used_mb", "gpu_mem_total_mb",
                   "gpu_temp_c")

    def _honest_row(self, row: dict, node_name: str, nwd, pid: int,
                    pid_count, globals_present: bool, generation: int,
                    cpu_freq_measured: bool = True):
        """Turn a row into schema 2, mutating it in place.

        A single rule: a number is in the row only if someone measured it. Zeros in the callback fields that are not measurements (rclpy nodes without tracepoints, dead channels, psutil values copied onto every name of a process) come out empty here, and the provenance of what remains is declared in attribution_source.
        """
        st = self.state
        meas_cb = node_name in st.nodes_cb_measured
        meas_pub = node_name in st.nodes_pub_measured

        if not meas_cb:
            # No callback event ever seen from this node: the channel does not measure, the zeros would be fake.
            for c in self._CB_FIELDS:
                row[c] = ""
        elif nwd.cb_count == 0:
            # Live channel but silent window: the count 0 is measured, the statistics over zero samples are not.
            for c in self._CB_STAT_FIELDS:
                row[c] = ""

        if not meas_pub and nwd.pub_count == 0:
            row["pub_count"] = ""

        # Message take from the middleware, same three-step rule as the callbacks.
        meas_take = node_name in st.nodes_take_measured
        if not meas_take:
            # The take channel never measured this node: it happens for the nodes that subscribe to nothing, and for the rclpy nodes.
            for c in self._TAKE_FIELDS:
                row[c] = ""
        elif nwd.take_count == 0:
            # Live channel, window without messages: the count 0 is measured, the mean latency of zero messages does not exist.
            for c in self._TAKE_STAT_FIELDS:
                row[c] = ""
        elif not nwd.take_lat_us:
            # Messages taken but none stamped by the sender (source_timestamp = 0): the count holds, the latency does not.
            for c in self._TAKE_STAT_FIELDS:
                row[c] = ""

        # psutil field by field: io and context switches can be missing even when the cpu is there (PID warm-up, AccessDenied).
        per_field = (
            ("cpu_pct_mean", nwd.cpu_samples),
            ("cpu_pct_max", nwd.cpu_samples),
            ("rss_mb_mean", nwd.rss_samples),
            ("rss_mb_max", nwd.rss_samples),
            ("vms_mb_mean", nwd.vms_samples),
            ("num_threads_mean", nwd.threads_samples),
            ("io_read_kbs", nwd.io_read_rate_samples),
            ("io_write_kbs", nwd.io_write_rate_samples),
            ("vol_ctx_per_s", nwd.vol_ctx_rate_samples),
            ("invol_ctx_per_s", nwd.invol_ctx_rate_samples),
            # The page faults must be in this list too: without them, when the samples are missing the flusher writes round(safe_mean([]), 2) = 0.0, a fake zero, exactly the flaw schema 2 exists to remove. The PID warm-up does not seed the minflt/majflt baselines, so the first cycle after the warm-up always has no sample.
            ("majflt_al_s", nwd.majflt_rate_samples),
            ("minflt_al_s", nwd.minflt_rate_samples),
        )
        for field, samples in per_field:
            if not samples:
                row[field] = ""

        if not globals_present:
            for c in self._GLOBAL_FIELDS:
                row[c] = ""
        elif not cpu_freq_measured:
            # Global sample present but no frequency source answered (system_metrics.read_cpu_freq_ghz): empty cell, not the 0.0 default of the dataclass. With today's sources it never happens (psutil answers on every Linux); it happens if the config forces a source that does not exist on that machine.
            row["cpu_freq_ghz"] = ""
        if not st.gpu_active:
            for c in self._GPU_FIELDS:
                row[c] = ""

        # Declared provenance of the two groups of metrics.
        cb_src = "lttng_ust" if (meas_cb or meas_pub) else "assente"
        if not nwd.cpu_samples:
            sys_src = "assente"
        else:
            # pid_count counts the names the discovery has on the PID now. `psutil_diretto` marks the row on which the process is sampled under the only name the discovery found on it, not a process that hosts one node: in the postprocess the creation session can put other names on the same PID, and they receive copies marked `psutil_condiviso_ponte`.
            sys_src = ("psutil_condiviso" if pid_count.get(pid, 0) > 1
                       else "psutil_diretto")
            match = st.node_match_kind.get(node_name)
            if match == "sottostringa":
                sys_src += "_sottostringa"
            elif match in ("lttng_list", "cgroup"):
                # "unknown_<pid>" placeholder of a traced process without a name (discovery.discover_traced_processes): the PID comes from the tracer or from the cgroup of the stack, not from a node name, and the row declares it.
                sys_src += "_tracciato"
        row["attribution_source"] = f"cb={cb_src}|sys={sys_src}"
        row["generation"] = generation

    # ── Global metric aggregation ──

    @staticmethod
    def _aggregate_global(samples: list[GlobalMetricsSample]) -> dict:
        """Compute mean of global metric samples for one window."""
        empty = {
            "cpu_pct": 0, "ram_pct": 0, "ram_avail_mb": 0,
            "load_1m": 0, "load_5m": 0, "cpu_freq_ghz": 0,
            "gpu_util_pct": 0, "gpu_mem_used_mb": 0,
            "gpu_mem_total_mb": 0, "gpu_temp_c": 0,
        }
        if not samples:
            return empty
        # A frequency counts as measured only if positive: 0.0 is the default of the dataclass, that is "no source answered", and must not lower the mean of the real samples.
        measured_freqs = [s.cpu_freq_ghz for s in samples if s.cpu_freq_ghz > 0]
        return {
            "cpu_pct": safe_mean([s.cpu_pct for s in samples]),
            "ram_pct": safe_mean([s.ram_pct for s in samples]),
            "ram_avail_mb": safe_mean([s.ram_avail_mb for s in samples]),
            "load_1m": safe_mean([s.load_1m for s in samples]),
            "load_5m": safe_mean([s.load_5m for s in samples]),
            "cpu_freq_ghz": safe_mean(measured_freqs),
            "cpu_freq_measured": bool(measured_freqs),
            "gpu_util_pct": safe_mean([s.gpu_util_pct for s in samples]),
            "gpu_mem_used_mb": safe_mean([s.gpu_mem_used_mb for s in samples]),
            "gpu_mem_total_mb": safe_mean([s.gpu_mem_total_mb for s in samples]),
            "gpu_temp_c": safe_mean([s.gpu_temp_c for s in samples]),
        }
