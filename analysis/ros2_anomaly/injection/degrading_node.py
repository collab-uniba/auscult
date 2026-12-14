"""
degrading_node.py: a real ROS node that degrades after a clean baseline.

Why it exists (Phase 5 part B):
    The shadow injectors (hri_memory_leak.py, node_cpu_runaway.py) create a
    Python process that renames itself but is NOT a ROS node: it does not emit
    rcl_node_init and does not appear in `ros2 node list`, so the collector
    does not discover it and does not sample its RSS/CPU. Result: in the CSVs
    the culprit does not exist and PA-F1 measures only system contention, not
    the fault.

    This script solves the problem at the root: it is a real rclpy NODE that
      1. starts together with the sim (t=0) and publishes a heartbeat, so it is
         discovered by the collector and accumulates a real BASELINE;
      2. after `--baseline-s` seconds (default 300) starts degrading, in one of
         five modes, each aimed at ONE per-node psutil feature of the vector
         the pooled Mahalanobis works on:
           --mode mem     : progressive memory leak   -> column rss_mb_mean
           --mode cpu     : busy loop on a thread     -> column cpu_pct_mean
           --mode io      : disk writes + fsync       -> column io_write_kbs
           --mode threads : spawn of sleeper threads  -> column num_threads_mean
           --mode ctx     : micro-sleep storm         -> column vol_ctx_per_s
         (All target metrics are enabled in the per_pid section of the
         collector's config.yaml; each mode isolates a distinct observable
         channel.)
    Since discovery happens DURING the baseline, at fault time the PID is
    already tracked: the degradation is per process, attributable and
    localizable. It is the "existing node that degrades" scenario of the pooled
    model.

Covering both cases with a single file:
    --baseline-s 300  -> node with history (ideal scenario for the pooled model).
    --baseline-s 0    -> new node without history (equivalent to the shadow
                         converted to rclpy, useful as a comparison).

Ground truth:
    Writes an anomaly_log.json compatible with ros2_anomaly.evaluation.labeller
    in which start_ns/end_ns delimit ONLY the degradation window. The baseline
    windows therefore stay labelled as clean.

Note on the callback channel (as for slow_processor):
    A busy loop or a leak inside the Python executable does NOT raise the
    node's cb_* metrics (the LTTng callback tracepoints do not fire for rclpy).
    The observable signal is RSS (mode mem) or cpu_percent (mode cpu) via
    psutil. That is fine for the pooled Mahalanobis, which works on those
    features. If the callback channel were needed too, an rclcpp node would be
    needed.

Examples:
    source /opt/ros/humble/setup.bash
    # leak on a node with 300 s of clean baseline, 90 s of degradation
    python3 degrading_node.py --mode mem --node-name hri_dialogue_node \
        --baseline-s 300 --degrade-s 90 --target-mb 2000 --growth-mb-per-s 50 \
        --log-file .../anomaly_log.json

    # busy loop on one core, same time structure
    python3 degrading_node.py --mode cpu --node-name perception_logic \
        --baseline-s 300 --degrade-s 60 --log-file .../anomaly_log.json

    # io flood (writes with fsync on /var/tmp)
    python3 degrading_node.py --mode io --node-name disk_logger \
        --baseline-s 300 --degrade-s 90 --io-mb-per-s 25 --io-total-mb 1500 \
        --log-file .../anomaly_log.json

    # thread leak (the node's num_threads grows)
    python3 degrading_node.py --mode threads --node-name worker_pool \
        --baseline-s 300 --degrade-s 90 --n-threads 200 --threads-per-s 4 \
        --log-file .../anomaly_log.json

    # context-switch storm (high vol_ctx, low CPU)
    python3 degrading_node.py --mode ctx --node-name polling_node \
        --baseline-s 300 --degrade-s 60 --log-file .../anomaly_log.json

Note on use (part B):
    The node is launched as the "anomaly" of run_one.sh with --anomaly-start 0
    (it starts with the sim). Since run_one measures the anomaly over the whole
    process (baseline included), at the end of the run
    ros2_anomaly/injection/relabel_from_anomaly_log.py must ALWAYS be run: it
    rebuilds the ground truth from the degradation start_ns/end_ns alone,
    written here.

Safety:
    mode mem     : hard cap at --target-mb; abort if free RAM < --min-free-mb.
    mode cpu     : a single busy thread (1 core), always at least one core free.
    mode io      : cap at --io-total-mb; abort if /var/tmp has < 2 GB free;
                   temporary file removed at the end of the run (it stays only
                   on SIGKILL).
                   NB: requires a disk-backed /var/tmp (FHS default); if it
                   were remounted as tmpfs, write_bytes would stay 0 and the
                   mode would be silent.
    mode threads : cap at --n-threads; the daemons stop on busy_stop.
    mode ctx     : storm confined to the leader thread (the heartbeat stays alive).
    Cleanup guaranteed on SIGINT/SIGTERM and at the end of the duration.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
import threading
import time
from pathlib import Path

logger = logging.getLogger("degrading_node")


def _set_process_name(name: str) -> None:
    """Rename the process: it helps the collector's /proc fallback match the
    node name in the cmdline."""
    try:
        import setproctitle
        setproctitle.setproctitle(name)
        return
    except ImportError:
        pass
    try:
        import ctypes
        libc = ctypes.cdll.LoadLibrary("libc.so.6")
        libc.prctl(15, name.encode()[:15], 0, 0, 0)
    except Exception as e:
        logger.warning("Could not rename process: %s", e)


def _free_ram_mb() -> float:
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return float("inf")


def run(
    mode: str,
    node_name: str,
    baseline_s: float,
    degrade_s: float,
    heartbeat_hz: float,
    target_mb: int,
    growth_mb_per_s: int,
    min_free_mb: float,
    busy_chunk: int,
    io_mb_per_s: int,
    io_total_mb: int,
    n_threads: int,
    threads_per_s: float,
    log_file: str | Path | None,
) -> int:
    _set_process_name(node_name)

    try:
        import rclpy
        from rclpy.node import Node
        from std_msgs.msg import Int64
    except ImportError as e:
        logger.error("rclpy not available: %s. Did you source ROS?", e)
        return 1

    # State shared with the degradation threads
    state = {
        "phase": "baseline",         # baseline -> degrade -> done
        "degrade_start_ns": 0,
        "degrade_end_ns": 0,
        "leak": [],                  # list[bytes], mode mem
        "allocated_mb": 0,
        "aborted_low_ram": False,
        "io_path": None,             # mode io
        "io_fh": None,
        "io_written_mb": 0,
        "aborted_low_disk": False,
        "threads_spawned": 0,        # mode threads
        "busy_stop": threading.Event(),
    }

    def _busy_worker() -> None:
        """Saturate a core until busy_stop is set (mode cpu)."""
        while not state["busy_stop"].is_set():
            sum(i * i for i in range(busy_chunk))

    def _sleeper_worker() -> None:
        """Almost idle thread (mode threads): raises num_threads, CPU ~0."""
        while not state["busy_stop"].is_set():
            time.sleep(0.5)

    def _close_io() -> None:
        fh = state.get("io_fh")
        if fh is not None:
            try:
                fh.close()
            except OSError:
                pass
            state["io_fh"] = None
        path = state.get("io_path")
        if path is not None:
            try:
                Path(path).unlink(missing_ok=True)
            except OSError:
                pass

    class _DegradingNode(Node):
        def __init__(self) -> None:
            super().__init__(node_name)
            self.pub = self.create_publisher(Int64, f"/{node_name}/heartbeat", 10)
            self.beat = 0
            self.t0 = time.time()
            self.last_alloc = self.t0
            self.busy_thread: threading.Thread | None = None
            # Heartbeat timer: keeps the node "alive" and discoverable during the baseline.
            self.create_timer(1.0 / heartbeat_hz, self._on_tick)
            self.get_logger().info(
                f"[degrading_node] mode={mode} baseline={baseline_s:.0f}s "
                f"degrade={degrade_s:.0f}s pid={os.getpid()}"
            )

        def _on_tick(self) -> None:
            msg = Int64()
            msg.data = self.beat
            self.pub.publish(msg)
            self.beat += 1

            now = time.time()
            elapsed = now - self.t0

            # Transition baseline -> degrade
            if state["phase"] == "baseline" and elapsed >= baseline_s:
                state["phase"] = "degrade"
                state["degrade_start_ns"] = time.time_ns()
                # Reset of the allocation clock: without it, the first
                # progressive step would see dt ~ baseline_s and would dump
                # the whole budget (mem/io/threads) in a single tick.
                self.last_alloc = now
                self.get_logger().warning(
                    f"[degrading_node] t={elapsed:.0f}s -> degradation START ({mode})"
                )
                if mode == "cpu":
                    self.busy_thread = threading.Thread(
                        target=_busy_worker, daemon=True
                    )
                    self.busy_thread.start()
                elif mode == "io":
                    import tempfile
                    fd, path = tempfile.mkstemp(
                        prefix=f"{node_name}_ioflood_", dir="/var/tmp")
                    state["io_path"] = path
                    state["io_fh"] = os.fdopen(fd, "wb")

            # Progressive degradation action
            if state["phase"] == "degrade":
                if now - self.t0 >= baseline_s + degrade_s:
                    self._finish()
                    return
                if mode == "mem":
                    self._leak_step(now)
                elif mode == "io":
                    self._io_step(now)
                elif mode == "threads":
                    self._threads_step(now)
                elif mode == "ctx":
                    self._ctx_step()

        def _leak_step(self, now: float) -> None:
            if _free_ram_mb() < min_free_mb:
                if not state["aborted_low_ram"]:
                    self.get_logger().error(
                        "[degrading_node] ABORT leak: free RAM below threshold"
                    )
                state["aborted_low_ram"] = True
                return
            # Growth rate: allocate at most growth_mb_per_s per second.
            dt = now - self.last_alloc
            want_mb = int(growth_mb_per_s * dt)
            if want_mb <= 0:
                return
            room = target_mb - state["allocated_mb"]
            chunk = max(0, min(want_mb, room))
            if chunk > 0:
                state["leak"].append(b"\0" * (chunk * 1024 * 1024))
                state["allocated_mb"] += chunk
            self.last_alloc = now

        def _io_step(self, now: float) -> None:
            import shutil as _sh
            if _sh.disk_usage("/var/tmp").free < 2 * 1024**3:
                if not state["aborted_low_disk"]:
                    self.get_logger().error(
                        "[degrading_node] ABORT io flood: disk below 2 GB free")
                state["aborted_low_disk"] = True
                return
            dt = now - self.last_alloc
            want_mb = int(io_mb_per_s * dt)
            if want_mb <= 0:
                return
            room = io_total_mb - state["io_written_mb"]
            chunk = max(0, min(want_mb, room))
            if chunk > 0 and state["io_fh"] is not None:
                state["io_fh"].write(b"\0" * (chunk * 1024 * 1024))
                state["io_fh"].flush()
                os.fsync(state["io_fh"].fileno())
                state["io_written_mb"] += chunk
            self.last_alloc = now

        def _ctx_step(self) -> None:
            # Micro-sleep storm INSIDE the callback, that is in the leader
            # thread: psutil (and so the collector) reads the voluntary ctx
            # switches only from the leader's /proc/pid/status, so a storm
            # in a worker thread would be invisible. ~120 ms of burst per
            # tick at 5 Hz -> thousands of switches/s with low CPU; the
            # heartbeat stays alive.
            t_end = time.time() + 0.12
            while t_end > time.time():
                time.sleep(0.0001)

        def _threads_step(self, now: float) -> None:
            dt = now - self.last_alloc
            want = int(threads_per_s * dt)
            if want <= 0:
                return
            room = n_threads - state["threads_spawned"]
            for _ in range(max(0, min(want, room))):
                threading.Thread(target=_sleeper_worker, daemon=True).start()
                state["threads_spawned"] += 1
            self.last_alloc = now

        def _finish(self) -> None:
            if state["phase"] == "done":
                return
            state["phase"] = "done"
            state["degrade_end_ns"] = time.time_ns()
            state["busy_stop"].set()
            _close_io()
            self.get_logger().warning(
                f"[degrading_node] degradation finished "
                f"(mem={state['allocated_mb']} MB, io={state['io_written_mb']} MB, "
                f"threads={state['threads_spawned']})"
            )

    rclpy.init(args=[])
    node = _DegradingNode()

    def _cleanup(sig: int, _frame) -> None:
        logger.info("Signal %d received, closing the node.", sig)
        state["busy_stop"].set()
        state["leak"].clear()
        _close_io()
        node.destroy_node()
        rclpy.shutdown()
        _write_log(state, mode, node_name, baseline_s, degrade_s, log_file)
        sys.exit(0)

    signal.signal(signal.SIGINT, _cleanup)
    signal.signal(signal.SIGTERM, _cleanup)

    total_s = baseline_s + degrade_s
    logger.info(
        "[degrading_node] start: node=%s pid=%d duration~%.0fs", node_name,
        os.getpid(), total_s,
    )

    end = time.time() + total_s + 2.0  # margin for the last tick
    try:
        while time.time() < end and rclpy.ok() and state["phase"] != "done":
            rclpy.spin_once(node, timeout_sec=0.1)
        # ensure a clean shutdown if we left because of the timeout
        if state["phase"] != "done":
            state["degrade_end_ns"] = time.time_ns()
            state["busy_stop"].set()
    finally:
        state["leak"].clear()
        _close_io()
        node.destroy_node()
        rclpy.shutdown()

    _write_log(state, mode, node_name, baseline_s, degrade_s, log_file)
    return 0


def _write_log(state, mode, node_name, baseline_s, degrade_s, log_file) -> None:
    if not log_file:
        return
    start_ns = state.get("degrade_start_ns", 0)
    end_ns = state.get("degrade_end_ns", 0) or time.time_ns()
    record = {
        "anomalies": [{
            "anomaly_type": f"degrading_node_{mode}",
            "process_name": node_name,
            "start_ns": start_ns,
            "end_ns": end_ns,
            "duration_seconds": (end_ns - start_ns) / 1e9 if start_ns else 0.0,
            "baseline_s": baseline_s,
            "degrade_s": degrade_s,
            "mode": mode,
            "peak_mb_allocated": state.get("allocated_mb", 0),
            "peak_io_written_mb": state.get("io_written_mb", 0),
            "peak_threads_spawned": state.get("threads_spawned", 0),
            "aborted_low_ram": state.get("aborted_low_ram", False),
            "aborted_low_disk": state.get("aborted_low_disk", False),
            "pid": os.getpid(),
            # The note is written to the log as it always was (on-disk content).
            "note": "start_ns/end_ns delimitano SOLO la degradazione; "
                    "le finestre pre-start_ns sono baseline pulita.",
        }]
    }
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    Path(log_file).write_text(json.dumps(record, indent=2))
    logger.info("[degrading_node] ground truth written to %s", log_file)


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--mode", choices=["mem", "cpu", "io", "threads", "ctx"],
                   required=True)
    p.add_argument("--node-name", required=True,
                   help="ROS node name (e.g. hri_dialogue_node, perception_logic)")
    p.add_argument("--baseline-s", type=float, default=300.0,
                   help="seconds of clean activity before degrading")
    p.add_argument("--degrade-s", type=float, default=90.0,
                   help="duration of the degradation")
    p.add_argument("--heartbeat-hz", type=float, default=5.0)
    # mode mem
    p.add_argument("--target-mb", type=int, default=2000, help="allocation cap (mem)")
    p.add_argument("--growth-mb-per-s", type=int, default=50, help="leak rate (mem)")
    p.add_argument("--min-free-mb", type=float, default=500.0,
                   help="abort the leak if free RAM drops below this threshold")
    # mode cpu
    p.add_argument("--busy-chunk", type=int, default=10000,
                   help="iterations per round of the busy loop (cpu)")
    # mode io
    p.add_argument("--io-mb-per-s", type=int, default=25,
                   help="MB/s written to disk with fsync (io)")
    p.add_argument("--io-total-mb", type=int, default=1500,
                   help="total write cap (io)")
    # mode threads
    p.add_argument("--n-threads", type=int, default=200,
                   help="cap on spawned threads (threads)")
    p.add_argument("--threads-per-s", type=float, default=4.0,
                   help="spawn rate (threads)")
    p.add_argument("--log-file", default=None, help="anomaly_log.json ground truth")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    return run(
        mode=args.mode,
        node_name=args.node_name,
        baseline_s=args.baseline_s,
        degrade_s=args.degrade_s,
        heartbeat_hz=args.heartbeat_hz,
        target_mb=args.target_mb,
        growth_mb_per_s=args.growth_mb_per_s,
        min_free_mb=args.min_free_mb,
        busy_chunk=args.busy_chunk,
        io_mb_per_s=args.io_mb_per_s,
        io_total_mb=args.io_total_mb,
        n_threads=args.n_threads,
        threads_per_s=args.threads_per_s,
        log_file=args.log_file,
    )


if __name__ == "__main__":
    sys.exit(main())
