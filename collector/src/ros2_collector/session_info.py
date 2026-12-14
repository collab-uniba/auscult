"""
Session metadata and dependency verification.

write_session_info() creates session_info.json at the end of each
collection session. This file contains everything needed to reproduce
and interpret the data: full config, node→PID map, dead nodes, event
counts, warnings, and the user-provided session description.

check_dependencies() verifies at startup that required tools are
available and reports actionable warnings for missing optional ones.
"""

import json
import logging
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from . import __version__
from .discovery import attribution_summary
from .state import SharedState
from .writers import RollingCSVWriter

log = logging.getLogger("ros2_collector")


def write_session_info(
    output_dir: Path,
    config: dict,
    state: SharedState,
    start_time: datetime,
    warnings: list[str],
    agg_writer: Optional[RollingCSVWriter],
    raw_writer: Optional[RollingCSVWriter],
    description: str = "",
):
    """Write session metadata to session_info.json.

    Called once at shutdown. The JSON file contains:
        - version: collector version
        - description: user-provided scenario description
        - session_name: LTTng session name
        - start_time / end_time / duration_seconds
        - config: full configuration dict (for reproducibility)
        - clock_offset_ns: LTTng→wall offset (0 if epoch-relative)
        - nodes_discovered: {node_name: {pid: N}} for all nodes seen
        - dead_nodes: list of PIDs that died during collection
        - total_events_processed: LTTng event count
        - total_windows_flushed: number of time windows written
        - total_files_written: {aggregated: N, raw: N}
        - warnings: all warnings from startup + runtime

    Args:
        output_dir: Session output directory.
        config: Full configuration dict.
        state: SharedState with runtime data.
        start_time: Session start time (UTC).
        warnings: List of startup warnings.
        agg_writer: Aggregated CSV writer (for file count).
        raw_writer: Raw CSV writer (for file count).
        description: User-provided session description.
    """
    end_time = datetime.now(timezone.utc)
    duration = (end_time - start_time).total_seconds()

    # Git commit hash (for traceability)
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        git_commit = result.stdout.strip() if result.returncode == 0 else "not_a_git_repo"
    except Exception:
        git_commit = "unknown"

    # Version of the output schema: 2 when `onesta` is enabled (NA cells, attribution_source, generation, json files alongside), 1 otherwise. The analysis side reads this field to know what to expect; a session without the field counts as 1.
    honesty = config.get("onesta") or {}
    honesty_enabled = honesty if isinstance(honesty, bool) else \
        bool(honesty.get("enabled"))

    info = {
        "version": __version__,
        "schema_version": 2 if honesty_enabled else 1,
        "git_commit": git_commit,
        "description": description,
        "session_name": config["session_name"],
        "start_time": start_time.isoformat(),
        "end_time": end_time.isoformat(),
        "duration_seconds": round(duration, 2),
        "config": config,
        "clock_offset_ns": state.clock_offset,
        # Origin of the window grid: window_id = floor((ts - t0) / window_ns).
        # Must be saved, otherwise offline post-processing computes a DIFFERENT
        # grid and its rows cannot be joined with the psutil rows written here.
        "t0_ns": state.t0,
        "capture_mode": config.get("capture_mode", "live"),
        # LTTng trace on or deliberately off (--no-trace). With false there is no ctf/ and the postprocess has nothing to do: the key tells a session WITHOUT a trace by choice from one in which the trace was lost by mistake.
        "trace_enabled": not state.trace_disabled,
        # Where cpu_freq_ghz comes from (sysfs, cpuinfo, psutil, "assente") and the three readings side by side at startup: on a robot the sources do not agree, and this says which one was alive.
        "cpu_freq_fonte": state.cpu_freq_source,
        "cpu_freq_diagnostica_avvio": state.cpu_freq_diagnostics,
        "nodes_discovered": {
            name: {"pid": pid}
            for name, pid in state.node_pid_map.items()
        },
        "dead_nodes": list(state.dead_pids),
        "total_events_processed": state.stats["total_events"],
        "total_windows_flushed": state.stats["total_windows_flushed"],
        # Events that arrived for a window already written to CSV. They are
        # dropped rather than appended as a duplicate partial row. Should be
        # near zero: if not, grace_period_seconds is too small for this host.
        "late_events_after_flush": state.stats.get("late_events_after_flush", 0),
        # Peak number of windows held in memory: how far the consumer ran
        # behind the live stream. Steady is fine, growing is not.
        "max_windows_pending": state.stats.get("max_windows_pending", 0),
        "total_files_written": {
            "aggregated": agg_writer.files_written if agg_writer else 0,
            "raw": raw_writer.files_written if raw_writer else 0,
        },
        "warnings": warnings + state.stats["warnings"],
    }

    if state.trace_disabled:
        info["trace_disabled_reason"] = state.trace_disabled_reason

    # By which route callbacks and takes were attributed to the nodes (live only: in disk mode the counters stay empty and the postprocess writes them in its own log and in ponte.json).
    if state.stats.get("cb_via") or state.stats.get("take_via"):
        info["attribuzione_via"] = {
            "cb": dict(state.stats.get("cb_via", {})),
            "take": dict(state.stats.get("take_via", {})),
        }

    # Summary of the PID attribution, only if the discovery section is declared in the config: with the section absent the key is not written.
    if isinstance(config.get("discovery"), dict):
        info["attribuzione_pid"] = attribution_summary(state)

    info_path = output_dir / "session_info.json"
    with open(info_path, "w") as f:
        json.dump(info, f, indent=2, default=str)
    log.info("Session info written to %s", info_path)


def check_dependencies(config: dict, trace_enabled: bool = True) -> list[str]:
    """Verify required and optional dependencies at startup.

    With trace_enabled=False (--no-trace) the checks on lttng, tracetools and bt2 are skipped: they are not needed and "ros2 run tracetools status" costs up to 10 s of idle waiting.

    Returns:
        List of warning messages for missing optional dependencies.
        Raises RuntimeError for missing required dependencies.
    """
    warnings = []

    if not trace_enabled:
        log.info("trace off: lttng, tracetools and bt2 checks skipped")
        if config["system_metrics"].get("gpu_metrics"):
            try:
                import pynvml  # noqa: F401
            except ImportError:
                warnings.append(
                    "gpu_metrics enabled but pynvml not installed. "
                    "GPU disabled. Install: pip3 install nvidia-ml-py"
                )
        return warnings

    # Required: lttng CLI
    try:
        result = subprocess.run(
            ["lttng", "--version"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            version = result.stdout.strip()
            log.info("LTTng: %s", version)
    except FileNotFoundError:
        warnings.append("lttng CLI not found. Install: sudo apt install lttng-tools")

    # Required: tracetools status
    try:
        result = subprocess.run(
            ["ros2", "run", "tracetools", "status"],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0:
            status = result.stdout.strip()
            log.info("tracetools: %s", status)
            if "disabled" in status.lower():
                warnings.append(
                    "tracetools has tracing DISABLED. Recompile with "
                    "-DTRACETOOLS_TRACING_ENABLED=ON in deployed_ws."
                )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        warnings.append("Could not check tracetools status (ros2 CLI not available)")

    # Optional: GPU
    if config["system_metrics"].get("gpu_metrics"):
        try:
            import pynvml  # noqa: F401
        except ImportError:
            warnings.append(
                "gpu_metrics enabled but pynvml not installed. "
                "GPU disabled. Install: pip3 install nvidia-ml-py"
            )

    # Optional: babeltrace2
    try:
        import bt2  # noqa: F401
    except ImportError:
        warnings.append(
            "babeltrace2 (python3-bt2) not installed. "
            "Trace events will not be collected (system metrics only). "
            "Install: sudo apt install python3-bt2"
        )

    return warnings
