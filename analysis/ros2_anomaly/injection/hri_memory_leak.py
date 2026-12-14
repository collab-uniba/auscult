"""
hri_memory_leak.py: fault injection, a memory leak attributable to an HRI node.

Simulated scenario:
    The HRI dialogue manager accumulates memory progressively because of a bug
    in a cleanup function (for example a dictionary of sessions that is never
    cleared). It grows up to 2 GB, then the operating system or the watchdog
    steps in.

Strategy: a shadow Python process that renames itself with the name of the
target node (visible to `htop`, `ros2 node list` and the psutil collector) and
allocates memory progressively.

Differences from `ram_exhaust_90s` (synthetic, Phase 3):
- ram_exhaust hits the whole system with stress-ng (4 workers x 2 GB).
- hri_memory_leak hits ONE specific process (visible as `hri_dialogue_node`).
- The detector must localize that process, not just "see high global RAM".

CLI example:
    python3 hri_memory_leak.py
    python3 hri_memory_leak.py --duration-s 90 --target-gb 2.0 --growth-mb-per-s 50
    python3 hri_memory_leak.py --process-name dialogue_manager_v2 --duration-s 60

Output:
    Logs progress every second. Automatic cleanup (Python GC) on exit.

Safety:
- Hard cap at `target-gb`, default 2 GB.
- Abort if free RAM drops below `min-free-mb` (default 200 MB) to avoid OOM.
- Cleanup guaranteed even when interrupted with SIGINT.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
import time
from pathlib import Path

logger = logging.getLogger("hri_memory_leak")


def _set_process_name(name: str) -> None:
    """Rename the current process so that system monitoring tools (htop, psutil,
    /proc/<pid>/comm) see it as `name`."""
    # setproctitle is NOT used, on purpose: it rewrites /proc/PID/cmdline, and
    # run_block.sh stops the dummy nodes with `pkill -f`, which searches exactly there.
    # With setproctitle installed this dummy node would survive spegni_sonde and
    # conta_sonde would report zero, silently, ending up inside the first
    # injection of the next run. Today it works only because the package is not
    # installed: depending on an absence is not a guarantee.
    # prctl changes only `comm` (the first 16 characters) and leaves cmdline intact.
    # Fallback: prctl(PR_SET_NAME, ...) works only for the first 16 chars of comm.
    try:
        import ctypes
        libc = ctypes.cdll.LoadLibrary("libc.so.6")
        libc.prctl(15, name.encode()[:15], 0, 0, 0)
    except Exception as e:
        logger.warning("Could not rename process: %s", e)


def _get_free_ram_mb() -> float:
    """Read /proc/meminfo to get current MemAvailable in MB."""
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    kb = int(line.split()[1])
                    return kb / 1024.0
    except OSError:
        pass
    return float("inf")


def inject(
    duration_s: int = 90,
    target_gb: float = 2.0,
    growth_mb_per_s: int = 50,
    process_name: str = "hri_dialogue_node",
    min_free_ram_mb: float = 200.0,
    log_file: str | Path | None = None,
) -> dict:
    """
    Inject a memory leak attributable to the process `process_name`.

    Args:
        duration_s: total duration of the injection (seconds).
        target_gb: cap on allocated RAM (GB). Hard cap.
        growth_mb_per_s: growth rate (MB/s).
        process_name: name the process is renamed to (visible to the collector).
        min_free_ram_mb: abort if free RAM drops below this value.
        log_file: optional, writes a JSON with start_ns/end_ns for the labeller.

    Returns:
        dict with the injection statistics.
    """
    _set_process_name(process_name)

    start_ns = time.time_ns()
    leak: list[bytes] = []
    chunk_bytes = growth_mb_per_s * 1024 * 1024
    target_bytes = int(target_gb * 1024 * 1024 * 1024)
    allocated = 0
    aborted_low_ram = False
    interrupted = False

    def _cleanup_handler(sig: int, _frame) -> None:
        # Do NOT exit from here. A sys.exit(0) in the handler exited ZERO with
        # the injection truncated and SKIPPED writing the log, so the run was
        # left without start_ns/end_ns and was counted among the positives: the
        # same hole that the fix had closed only on the happy
        # path. Here a flag is raised, the loop sees it, the finally block
        # writes the log and main() decides the exit code.
        nonlocal interrupted
        logger.info("Received signal %d, cleaning up...", sig)
        interrupted = True

    signal.signal(signal.SIGINT, _cleanup_handler)
    signal.signal(signal.SIGTERM, _cleanup_handler)

    logger.info(
        "[hri_memory_leak] Starting: process=%s, duration=%ds, "
        "target=%.1fGB, growth=%dMB/s, pid=%d",
        process_name, duration_s, target_gb, growth_mb_per_s, os.getpid(),
    )

    start = time.time()
    last_log = start
    try:
        while time.time() - start < duration_s and not interrupted:
            free_ram = _get_free_ram_mb()
            if free_ram < min_free_ram_mb:
                logger.warning(
                    "[hri_memory_leak] ABORT: free RAM = %.0f MB < %.0f MB threshold",
                    free_ram, min_free_ram_mb,
                )
                aborted_low_ram = True
                break
            if allocated < target_bytes:
                leak.append(b"x" * chunk_bytes)
                allocated += chunk_bytes
            now = time.time()
            if now - last_log >= 5.0:
                logger.info(
                    "[hri_memory_leak] t=%4.0fs allocated=%5.2f GB (free RAM=%5.0f MB)",
                    now - start, allocated / 1024 / 1024 / 1024, free_ram,
                )
                last_log = now
            time.sleep(1.0)
    finally:
        end_ns = time.time_ns()
        peak_gb = allocated / 1024 / 1024 / 1024
        logger.info(
            "[hri_memory_leak] Done: peak=%.2f GB, elapsed=%.1fs, aborted_low_ram=%s",
            peak_gb, (end_ns - start_ns) / 1e9, aborted_low_ram,
        )
        # Automatic cleanup through the Python GC when leak goes out of scope.
        leak.clear()

    stats = {
        "anomaly_type": "hri_memory_leak",
        "process_name": process_name,
        "start_ns": start_ns,
        "end_ns": end_ns,
        "duration_s": (end_ns - start_ns) / 1e9,
        "target_gb": target_gb,
        "growth_mb_per_s": growth_mb_per_s,
        "peak_gb_allocated": peak_gb,
        "aborted_low_ram": aborted_low_ram,
        "interrotto_da_segnale": interrupted,
        "pid": os.getpid(),
    }
    if log_file:
        Path(log_file).write_text(json.dumps(stats, indent=2))
        logger.info("[hri_memory_leak] Stats written to %s", log_file)
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--duration-s", type=int, default=90)
    parser.add_argument("--target-gb", type=float, default=2.0)
    parser.add_argument("--growth-mb-per-s", type=int, default=50)
    parser.add_argument("--process-name", default="hri_dialogue_node")
    parser.add_argument("--min-free-ram-mb", type=float, default=200.0)
    parser.add_argument("--log-file", default=None,
                        help="Optional JSON file with anomaly metadata")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    stats = inject(
        duration_s=args.duration_s,
        target_gb=args.target_gb,
        growth_mb_per_s=args.growth_mb_per_s,
        process_name=args.process_name,
        min_free_ram_mb=args.min_free_ram_mb,
        log_file=args.log_file,
    )
    # PROTOCOL CONSTRAINT 2: an injection that did not bite must NOT exit 0.
    # Before this fix an abort for low RAM exited 0 like a success, and
    # build_dataset counted the run among the positives to detect instead of
    # downgrading it to a sham control. An injection that silently does not
    # bite is the easiest way to ruin a campaign.
    if stats.get("aborted_low_ram"):
        logger.error("[hri_memory_leak] exit 3: injection ABORTED, it is not a positive")
        return 3
    if stats.get("interrotto_da_segnale"):
        logger.error("[hri_memory_leak] exit 3: injection INTERRUPTED by a signal, "
                     "it did not run to the end and it is not a positive")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
