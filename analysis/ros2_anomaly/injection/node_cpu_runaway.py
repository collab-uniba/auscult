"""
node_cpu_runaway.py: fault injection, a specific node stuck in a busy loop.

Simulated scenario:
    A perception_logic node has a bug where a while True without sleep
    consumes 100% of a core. The node keeps existing but is inert because
    the main thread is blocked.

Strategy: a shadow Python process that renames itself with the name of the
target node and busy-loops on 1 or more cores.

Differences from `cpu_burst_60s` (synthetic, Phase 3):
- cpu_burst_60s uses stress-ng with 4 workers -> 4 saturated cores (system impact).
- node_cpu_runaway uses N workers (default 1) -> 1 saturated core, attributable to a node.
- The detector must localize the specific node, not just "see high global CPU".

CLI example:
    python3 node_cpu_runaway.py
    python3 node_cpu_runaway.py --duration-s 60 --n-workers 1
    python3 node_cpu_runaway.py --process-name perception_logic --duration-s 90

Safety:
- n_workers limited to min(specified, n_cores - 1): always 1 core free for the system.
- Automatic cleanup at the end (workers join + exit).
- SIGINT / SIGTERM handled for a clean cleanup.
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing
import os
import signal
import sys
import time
from pathlib import Path

logger = logging.getLogger("node_cpu_runaway")


def _set_process_name(name: str) -> None:
    """Rename the process. See `hri_memory_leak.py` for details."""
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


def _busy_loop(end_time: float, worker_id: int = 0, stop=None) -> None:
    """Worker: CPU-bound loop until end_time.

    ``stop`` is a function without arguments that says whether to exit early.
    It serves the parent process, where the signal handler raises a flag instead
    of calling sys.exit(0): exiting from the handler skipped writing the log and
    the effectiveness check, so an interrupted run ended up among the positives
    without start_ns/end_ns. The children do not use it, terminate() stops them.
    """
    # Realistic workload: matrix multiplications on Python arrays
    # (more realistic than "for i in range" because it triggers cache misses)
    while time.time() < end_time:
        if stop is not None and stop():
            return
        # Spends ~10000 ns / iteration -> ~100k iter/s
        sum(i * i for i in range(10000))


def inject(
    duration_s: int = 60,
    n_workers: int = 1,
    process_name: str = "perception_logic",
    log_file: str | Path | None = None,
) -> dict:
    """
    Inject a CPU runaway attributable to the process `process_name`.

    Args:
        duration_s: total duration (seconds).
        n_workers: number of CPU-bound workers. Default 1 (one saturated core).
                   Capped at (n_cores - 1) to leave at least one core free.
        process_name: name the parent process is renamed to.
        log_file: optional, writes a JSON with stats.

    Returns:
        dict with statistics.
    """
    _set_process_name(process_name)

    n_cores = multiprocessing.cpu_count()
    actual_workers = min(n_workers, max(1, n_cores - 1))
    if actual_workers < n_workers:
        logger.warning(
            "Capping workers to %d (system has %d cores; keeping 1 free)",
            actual_workers, n_cores,
        )

    start_ns = time.time_ns()
    end_time = time.time() + duration_s
    workers: list[multiprocessing.Process] = []

    interrupted = {"yes": False}

    def _cleanup_handler(sig: int, _frame) -> None:
        # No sys.exit(0) here: it exited ZERO with the injection truncated and
        # SKIPPED writing the log. A flag is raised, the parent's busy loop
        # reads it, the children are stopped with terminate(), and the rest of
        # the function writes the statistics anyway.
        logger.info("Received signal %d, killing workers...", sig)
        interrupted["yes"] = True
        for w in workers:
            if w.is_alive():
                w.terminate()

    signal.signal(signal.SIGINT, _cleanup_handler)
    signal.signal(signal.SIGTERM, _cleanup_handler)

    logger.info(
        "[node_cpu_runaway] Starting: process=%s, duration=%ds, "
        "workers=%d, pid=%d",
        process_name, duration_s, actual_workers, os.getpid(),
    )

    # Spawn workers
    for i in range(actual_workers):
        # The workers (children) are renamed with the node name too
        def _wrapped_worker(end_time=end_time, worker_id=i, name=process_name):
            # The children INHERIT the parent's signal handler, and since the
            # handler raises a flag instead of exiting, terminate() no longer
            # killed them: they stayed in the busy loop until their natural end,
            # and the parent could not exit because multiprocessing waits for
            # non-daemon children when the interpreter shuts down. Measured:
            # SIGTERM at 5 s on a 40 s run left the process alive. Here the
            # default behaviour is restored, so terminate() terminates again.
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            signal.signal(signal.SIGINT, signal.SIG_DFL)
            _set_process_name(f"{name}_w{worker_id}")
            _busy_loop(end_time, worker_id)
        w = multiprocessing.Process(target=_wrapped_worker)
        w.start()
        workers.append(w)

    # Main process: it takes part in the busy loop too (for realism)
    _busy_loop(end_time, worker_id=-1, stop=lambda: interrupted["yes"])

    # Wait workers
    for w in workers:
        w.join(timeout=5.0)
        if w.is_alive():
            logger.warning("Worker %d didn't exit cleanly, terminating", w.pid)
            w.terminate()

    end_ns = time.time_ns()
    elapsed = (end_ns - start_ns) / 1e9
    logger.info(
        "[node_cpu_runaway] Done: elapsed=%.1fs, n_workers=%d",
        elapsed, actual_workers,
    )

    stats = {
        "anomaly_type": "node_cpu_runaway",
        "process_name": process_name,
        "start_ns": start_ns,
        "end_ns": end_ns,
        "duration_s": elapsed,
        "n_workers": actual_workers,
        "n_cores_total": n_cores,
        "pid": os.getpid(),
        "interrotto_da_segnale": interrupted["yes"],
    }
    if log_file:
        Path(log_file).write_text(json.dumps(stats, indent=2))
        logger.info("[node_cpu_runaway] Stats written to %s", log_file)
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--duration-s", type=int, default=60)
    parser.add_argument("--n-workers", type=int, default=1)
    parser.add_argument("--process-name", default="perception_logic")
    parser.add_argument("--log-file", default=None)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    # EFFECTIVENESS CHECK, added.
    #
    # Without this the dummy node would ALWAYS exit 0. Verified:
    # --duration-s 0 exits 0 without burning a single cycle, and the run
    # enters the positives. Same defect as callback_slowdown and
    # topic_subscriber_storm.
    #
    # The criterion is direct: this dummy node exists to BURN CPU, so the burnt CPU
    # is measured. os.times() sums the user and system time of this process
    # AND of the children already reaped, which is exactly what the workers
    # consume. 70% of the theoretical maximum (duration x workers) is required,
    # leaving margin for process start-up and for contention with the rest of
    # the machine.
    t0 = os.times()
    stats = inject(
        duration_s=args.duration_s,
        n_workers=args.n_workers,
        process_name=args.process_name,
        log_file=args.log_file,
    )
    t1 = os.times()

    # Interrupted by a signal: the ground-truth window is truncated, so the
    # run is NOT a positive, exactly as in hri_memory_leak.
    if stats.get("interrotto_da_segnale"):
        logger.error("[node_cpu_runaway] exit 3: injection INTERRUPTED by a "
                     "signal, it did not run to the end and it is not a positive")
        stats["efficacia"] = "interrotta"
        if args.log_file:
            Path(args.log_file).write_text(json.dumps(stats, indent=2))
        return 3

    cpu_burnt = ((t1.user - t0.user) + (t1.system - t0.system) +
                 (t1.children_user - t0.children_user) +
                 (t1.children_system - t0.children_system))
    n_w = int(stats.get("n_workers", 1) or 1)
    duration = float(stats.get("duration_s", 0.0) or 0.0)
    # Absolute floor: with a zero duration the proportional threshold would be
    # zero and the check would check nothing. Half a second of CPU is the
    # minimum for saying that something happened.
    expected = max(0.5, 0.7 * duration * n_w)
    stats["cpu_bruciata_s"] = round(cpu_burnt, 2)
    stats["cpu_attesa_s"] = round(expected, 2)

    if cpu_burnt < expected:
        logger.error(
            "[node_cpu_runaway] DID NOT BITE: %.1f s of CPU burnt against "
            "at least %.1f expected (%d workers for %.1f s). Typical causes: zero "
            "duration, workers never started, or the machine throttled the "
            "process from outside.",
            cpu_burnt, expected, n_w, duration,
        )
        stats["efficacia"] = "non_morde"
        # The value is written to the log as it always was (on-disk content).
        stats["motivo_non_morso"] = (
            f"{cpu_burnt:.1f} s di CPU contro {expected:.1f} attesi"
        )
        if args.log_file:
            Path(args.log_file).write_text(json.dumps(stats, indent=2))
        return 3

    stats["efficacia"] = "morde"
    if args.log_file:
        Path(args.log_file).write_text(json.dumps(stats, indent=2))
    logger.info("[node_cpu_runaway] bit: %.1f s of CPU burnt "
                "(threshold %.1f)", cpu_burnt, expected)
    return 0


if __name__ == "__main__":
    sys.exit(main())
