"""
Command-line interface and main orchestration.

This module is the entry point for the collector. It:
    1. Parses CLI arguments
    2. Loads and validates configuration
    3. Prompts for session description (or reads from --description)
    4. Checks dependencies
    5. Creates output directory
    6. Sets up the LTTng session
    7. Starts the three threads
    8. Waits for Ctrl+C (SIGINT/SIGTERM)
    9. Gracefully shuts down threads
    10. Writes session_info.json
    11. Prints summary

Usage:
    python3 -m ros2_collector                           # interactive
    python3 -m ros2_collector --config my.yaml          # custom config
    python3 -m ros2_collector --description "idle test"  # skip prompt
    python3 -m ros2_collector --dry-run                 # show config only
    python3 -m ros2_collector --list-tracepoints        # show tracepoints
"""

import argparse
import logging
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

from . import __version__
from .config import load_config, AGG_COLUMNS, AGG_COLUMNS_V2, RAW_COLUMNS
from .state import SharedState
from .lttng_session import LTTngSession
from .writers import RollingCSVWriter
from .trace_consumer import TraceConsumer, HAS_BT2
from .system_metrics import SystemMetricsCollector, HAS_PYNVML
from .window_flusher import WindowFlusher
from .discovery import discover_ros2_nodes_fallback, attribution_summary
from .session_info import write_session_info, check_dependencies

log = logging.getLogger("ros2_collector")

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)-7s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)


# ═══════════════════════════════════════════════════════════════════════════
# Argument parsing
# ═══════════════════════════════════════════════════════════════════════════


# The reasons for a session without trace are written to session_info.json as the recorded sessions wrote them
# (`trace_disabled_reason`, docs/collector/DOCUMENTATION.md, section 11); the screen and the log show them in English.
_REASONS_SHOWN = {"opzione --no-trace": "--no-trace",
                  "trace.enabled=false nel config": "trace.enabled=false in the configuration"}


def shown_reason(reason: str) -> str:
    """The reason for a session without trace, as the screen and the log show it."""
    return _REASONS_SHOWN.get(reason, reason)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        prog="ros2-collector",
        description="ROS 2 Runtime Collector: LTTng trace and system metrics",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s                                  # default config
  %(prog)s --config my_config.yaml          # custom config
  %(prog)s --save-mode raw --window 1       # raw events, 1s windows
  %(prog)s --description "idle baseline"    # skip interactive prompt
  %(prog)s --dry-run                        # show config and exit
  %(prog)s --list-tracepoints               # list available tracepoints
  %(prog)s --no-trace                       # system columns only, no LTTng
        """,
    )
    parser.add_argument("--config", type=str, default="config.yaml",
                        help="path to config YAML (default: config.yaml)")
    parser.add_argument("--save-mode", choices=["raw", "aggregated", "both"],
                        dest="save_mode", help="override save mode")
    parser.add_argument("--window", type=float, dest="window_seconds",
                        help="override window_seconds")
    parser.add_argument("--node-filter", choices=["all", "whitelist"],
                        dest="node_filter", help="override node filter")
    parser.add_argument("--rolling", type=int, dest="rolling_minutes",
                        help="override rolling_minutes (0=no rolling)")
    parser.add_argument("--output-dir", type=str, dest="output_dir",
                        help="override output directory")
    parser.add_argument("--session-name", type=str, dest="session_name",
                        help="override LTTng session name")
    parser.add_argument("--description", type=str, dest="description",
                        default=None,
                        help="session description (prompted if not given)")
    parser.add_argument("--no-trace", action="store_true", dest="no_trace",
                        help="no LTTng session: system columns only "
                             "(measurement of the instrument's cost). Same as "
                             "trace.enabled=false in the config; the output "
                             "format does not change")
    parser.add_argument("--list-tracepoints", action="store_true",
                        help="list available ros2 tracepoints and exit")
    parser.add_argument("--dry-run", action="store_true",
                        help="show config and exit without starting")
    parser.add_argument("--version", action="version",
                        version=f"%(prog)s {__version__}")

    return parser.parse_args()


def _list_tracepoints():
    """List available userspace tracepoints and exit."""
    print("Available userspace tracepoints:")
    print("=" * 50)
    try:
        result = subprocess.run(
            ["lttng", "list", "-u"],
            capture_output=True, text=True, timeout=10,
        )
        for line in result.stdout.split("\n"):
            stripped = line.strip()
            if stripped.startswith("ros2:") or stripped.startswith("lttng_ust"):
                print(f"  {stripped}")
        if result.returncode != 0:
            print(f"\nlttng list -u errors:\n{result.stderr}")
    except FileNotFoundError:
        print("ERROR: lttng CLI not found.")
    except subprocess.TimeoutExpired:
        print("ERROR: lttng list timed out.")


def _prompt_description() -> str:
    """Interactively prompt the user for a session description.

    The description is required: it documents what scenario is being recorded and ends up in session_info.json. It cannot be empty.
    """
    print("=" * 60)
    print("  SESSION DESCRIPTION")
    print("  Describe the scenario you are about to record.")
    print("  Examples: 'idle baseline', 'navigation waypoint patrol',")
    print("            'cpu stress injection during nav'")
    print("=" * 60)
    description = ""
    while not description:
        description = input("  > ").strip()
        if not description:
            print("  Description cannot be empty. Type something.")
    print()
    return description


# ═══════════════════════════════════════════════════════════════════════════
# Main orchestration
# ═══════════════════════════════════════════════════════════════════════════

def main():
    """Main entry point for the collector.

    Lifecycle:
        1. Parse args → load config → prompt description
        2. Check dependencies → create output dir
        3. Setup LTTng session
        4. Start 3 threads (metrics, flusher, trace)
        5. Wait for SIGINT/SIGTERM
        6. Shutdown: stop threads → flush remaining → teardown LTTng
        7. Write session_info.json → print summary
    """
    args = parse_args()

    # ── Special modes ──
    if args.list_tracepoints:
        _list_tracepoints()
        return

    # ── Configuration ──
    cli_overrides = {
        k: v for k, v in vars(args).items()
        if k not in ("config", "list_tracepoints", "dry_run", "description",
                     "no_trace")
        and v is not None
    }
    config = load_config(args.config, cli_overrides)

    # --no-trace wins over the config: it is the switch of the paired test (trace on versus off) and must be able to turn the trace off without touching the config.yaml of the campaign. The reason string is data written to session_info.json and stays unchanged.
    if args.no_trace:
        config["trace"]["enabled"] = False
        if not config["trace"].get("motivo"):
            config["trace"]["motivo"] = "opzione --no-trace"
    trace_enabled = bool(config["trace"]["enabled"])

    if args.dry_run:
        print("=" * 60)
        print("ROS 2 Runtime Collector: configuration (dry run)")
        print("=" * 60)
        print(yaml.dump(config, default_flow_style=False, sort_keys=False))
        print("No session started.")
        return

    # ── Session description ──
    session_description = args.description
    if session_description is None:
        session_description = _prompt_description()

    # ── GPU status string ──
    gpu_status = "disabled"
    if config["system_metrics"].get("gpu_metrics", False):
        gpu_status = "enabled (pynvml found)" if HAS_PYNVML else \
                     "config ON but pynvml NOT installed → disabled"

    # ── Banner ──
    print("=" * 60)
    print(f"  ROS 2 Runtime Collector v{__version__}")
    print(f"  Save mode:  {config['save_mode']}")
    print(f"  Window:     {config['window_seconds']}s")
    print(f"  Node filter: {config['node_filter']}")
    print(f"  Rolling:    {config['rolling_minutes']}min")
    print(f"  Output:     {config['output_dir']}")
    print(f"  GPU:        {gpu_status}")
    if not trace_enabled:
        print(f"  Trace:      OFF ({shown_reason(config['trace'].get('motivo') or 'trace.enabled=false')})")
    print(f"  Description: {session_description}")
    print("=" * 60)

    # ── Dependency check ──
    warnings = check_dependencies(config, trace_enabled=trace_enabled)
    for w in warnings:
        log.warning(w)

    # ── Output directory ──
    start_time = datetime.now(timezone.utc)
    session_dir = f"session_{start_time.strftime('%Y%m%d_%H%M%S')}"
    output_dir = Path(config["output_dir"]) / session_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    log.info("Output directory: %s", output_dir)

    # ── Shared state ──
    state = SharedState(config)
    # Needed by the tombstones written on the fly when a node dies.
    state.output_dir = output_dir
    if not trace_enabled:
        state.trace_disabled = True
        state.trace_disabled_reason = str(config["trace"].get("motivo") or
                                          "trace.enabled=false nel config")
        log.warning("TRACE OFF (%s): no LTTng session, no "
                    "ctf/, trace columns unmeasured on every row. "
                    "Only the system columns remain.", shown_reason(state.trace_disabled_reason))

    # ── Snapshot of the ROS graph (graph.json) ──
    # At the start of the recording, before the threads: the *_init tracepoints fire when the nodes are built, before tracing starts, so the graph is in no trace.
    #
    # In a SUBPROCESS, never in-process. Initialising and shutting down the default rclpy context inside the collector process breaks the discovery through ros2cli that comes later: RuntimeError "!rclpy.ok()" or a hard block in the call to the daemon, which leaves a session with graph.json and nothing else, neither LTTng nor CSV. The child is killed after the timeout anyway: the graph is useful but not vital, and the collection always goes on.
    honesty_cfg = config.get("onesta") or {}
    if honesty_cfg.get("graph_snapshot", True):
        graph_wait = float(honesty_cfg.get("graph_wait_seconds", 2.0))
        graph_timeout = float(honesty_cfg.get("graph_timeout_seconds", 30.0))
        try:
            graph_result = subprocess.run(
                [sys.executable, "-m", "ros2_collector.graph_snapshot",
                 str(output_dir / "graph.json"), str(graph_wait)],
                timeout=graph_timeout, capture_output=True, text=True)
            if graph_result.returncode == 0:
                log.info("graph.json written (subprocess)")
            else:
                log.warning("graph snapshot failed (rc=%s): %s",
                            graph_result.returncode,
                            (graph_result.stderr or "").strip()[-300:])
        except subprocess.TimeoutExpired:
            log.warning("graph snapshot beyond %.0fs: subprocess killed, "
                        "the collection goes on without the graph", graph_timeout)
        log.info("graph snapshot done: going on with the observer "
                 "and LTTng")

    # ── Publication observer (config onesta.osservatore) ──
    # rclpy node that subscribes raw and best effort to the topics of the target nodes and counts the messages per window: pub_count from the wire for the Python nodes that emit no tracepoints. It starts after the graph snapshot and stops by itself with the stop of the recording (state.shutdown). With enabled=false (default) zero effects. If rclpy is missing it says so and does not start, like the graph snapshot.
    observer = None
    observer_cfg = honesty_cfg.get("osservatore") if isinstance(honesty_cfg, dict) \
        else None
    if observer_cfg and observer_cfg.get("enabled"):
        from .publication_observer import start_observer
        observer = start_observer(state, output_dir, observer_cfg)

    # ── LTTng session ──
    # In disk mode the raw CTF goes next to the CSVs, so a session directory
    # is self-contained: psutil rows, raw trace, and session_info.json with
    # the t0 needed to line the two up afterwards.
    disk_mode = config.get("capture_mode", "live") == "disk"
    ctf_dir = str(output_dir / "ctf") if disk_mode else None

    # With the trace off lttng is not called at all: no create, no destroy, no relayd. That is the point of the cost measurement: stopping the daemon is not enough, because the lttng command restarts it by itself.
    lttng = None
    if trace_enabled:
        lttng = LTTngSession(config)
        try:
            lttng.setup(ctf_dir)
        except RuntimeError as e:
            log.error("LTTng setup failed: %s", e)
            log.error("Continuing without trace events (system metrics only)")
            warnings.append(f"LTTng setup failed: {e}")

    # ── CSV writers ──
    agg_writer = None
    raw_writer = None

    # Schema 2 (onesta.enabled): two columns at the end, attribution_source and generation. With onesta.enabled false the columns are exactly those of schema 1.
    agg_columns = AGG_COLUMNS_V2 if state.honesty_enabled else AGG_COLUMNS

    if config["save_mode"] in ("aggregated", "both"):
        agg_writer = RollingCSVWriter(
            output_dir, "aggregated", agg_columns, config["rolling_minutes"])

    if config["save_mode"] in ("raw", "both"):
        raw_writer = RollingCSVWriter(
            output_dir, "raw_events", RAW_COLUMNS, config["rolling_minutes"])

    # ── Fallback node discovery ──
    discover_ros2_nodes_fallback(state)

    # ── Start threads ──
    metrics_thread = None
    if config["system_metrics"]["enabled"]:
        metrics_thread = SystemMetricsCollector(state)
        metrics_thread.start()

    flusher_thread = WindowFlusher(state, agg_writer, raw_writer)
    flusher_thread.start()

    trace_thread = None
    if not trace_enabled:
        # No consumer to wait for: as in the disk branch below.
        state.consumer_done.set()
        log.info("trace.enabled=false: no consumer, no postprocess "
                 "to run on this session")
    elif disk_mode:
        # Nothing decodes events during the run: that is the whole point.
        # state.consumer_done unblocks the flusher, which would otherwise
        # wait for a consumer that will never exist.
        state.consumer_done.set()
        log.info("capture_mode=disk: no live analysis. The cb_* and pub_count "
                 "columns stay empty until you run:")
        log.info("    python3 -m ros2_collector.postprocess %s", output_dir)
    elif config.get("trace_backend", "python") == "native":
        # Native path: the C++ aggregator does the per-event work and only the groups already aggregated arrive here. On the same recorded trace it decodes 1,379,720 events per second against 40,411 for the Python path, 34 times as many, with the same numbers in output.
        from .native_consumer import NativeTraceConsumer, find_binary
        binary = find_binary(config.get("trace_agg_path"))
        if binary:
            live_url = lttng.get_live_url()
            trace_thread = NativeTraceConsumer(
                state, live_url, live=True, binary=binary)
            trace_thread.start()
        elif HAS_BT2:
            # Falling back silently would be the worst possible defect: the session would run at the pace of the slow path, the LTTng ring would wrap, and the CSVs would come out with counts lower than the truth while looking perfectly healthy. It falls back, but says so.
            log.error("trace_backend=native but the aggregator cannot be found. "
                      "Build it with: cmake -S native -B native/build && "
                      "cmake --build native/build")
            log.error("FALLING BACK to the Python path: slower, and on this "
                      "machine it might not keep up with the trace.")
            trace_thread = TraceConsumer(state, lttng.get_live_url())
            trace_thread.start()
        else:
            log.error("trace_backend=native, aggregator missing and bt2 missing: "
                      "the cb_* and pub_count columns will stay empty.")
            state.consumer_done.set()
    elif HAS_BT2:
        live_url = lttng.get_live_url()
        trace_thread = TraceConsumer(state, live_url)
        trace_thread.start()
    else:
        log.warning("Trace consumer disabled (no bt2). System metrics only.")
        # Without a consumer nobody would ever set consumer_done, and at the stop the flusher would wait for the drain of a consumer that does not exist (drain_timeout plus 30 s of stall). Same reason as the disk branch above.
        state.consumer_done.set()

    # ── Signal handling ──
    def _shutdown_handler(signum, frame):
        sig_name = signal.Signals(signum).name
        print(f"\n[{sig_name}] Shutting down gracefully...")
        state.shutdown.set()

    signal.signal(signal.SIGINT, _shutdown_handler)
    signal.signal(signal.SIGTERM, _shutdown_handler)

    # ── Wait loop ──
    log.info("Collector running. Press Ctrl+C to stop.")
    # Nodes born after collector start would never be seen when no trace
    # events flow (rcl_node_init missed): re-run the CLI fallback
    # periodically. Idempotent, scans /proc only for still-unmapped nodes.
    REDISCOVERY_INTERVAL_S = 20.0
    last_rediscovery = time.monotonic()
    try:
        while not state.shutdown.is_set():
            state.shutdown.wait(timeout=1.0)

            if time.monotonic() - last_rediscovery >= REDISCOVERY_INTERVAL_S:
                last_rediscovery = time.monotonic()
                discover_ros2_nodes_fallback(state)

            # Periodic status log
            if (state.stats["total_events"] > 0 and
                    state.stats["total_events"] % 10000 < 100):
                log.info("Status: %d events, %d windows, %d nodes tracked",
                         state.stats["total_events"],
                         state.stats["total_windows_flushed"],
                         len(state.node_pid_map))
    except KeyboardInterrupt:
        state.shutdown.set()

    # ── Shutdown threads ──
    # Order matters, and it is the opposite of what it looks like.
    #
    # The trace consumer runs behind the live stream: at about 26,000 events per second it is 9 to 15 minutes behind. Stopping it when the run ends throws away everything it has not read yet, on a long session the last 62 windows, about 10 minutes with zero callbacks.
    #
    # So: stop tracing first, which flushes the LTTng buffers to the relay and ends the live stream; let the consumer drain to StopIteration; only then tell it to stop. The flusher waits on state.consumer_done, so it must outlive the drain, not time out during it.
    drain_s = config.get("drain_timeout_seconds", 300)

    if lttng is not None:
        log.info("Ending the LTTng session, then draining the consumer "
                 "(up to %ds)...", drain_s)
        try:
            lttng.stop_tracing()
        except Exception as e:
            log.warning("Could not end the LTTng session cleanly: %s", e)
    drain_t0 = time.time()

    if trace_thread and trace_thread.is_alive():
        trace_thread.join(timeout=drain_s)
        if trace_thread.is_alive():
            log.warning("Consumer still draining after %ds: the tail of the "
                        "session will be incomplete.", drain_s)
        else:
            log.info("Consumer drained in %.0fs.", time.time() - drain_t0)
    state.stop_reading.set()

    log.info("Waiting for threads to finish...")
    if metrics_thread and metrics_thread.is_alive():
        metrics_thread.join(timeout=5)
    # The observer sees state.shutdown by itself: here we only wait for it to flush the last window (truncated and marked partial) and close.
    if observer and observer.is_alive():
        observer.join(timeout=15)
    if flusher_thread.is_alive():
        flusher_thread.join(timeout=drain_s + 60)

    # ── Close writers ──
    if agg_writer:
        agg_writer.close()
    if raw_writer:
        raw_writer.close()

    # ── Teardown LTTng ──
    if lttng is not None:
        try:
            lttng.teardown()
        except Exception as e:
            log.warning("LTTng teardown error: %s", e)

    # ── Honest bookkeeping files ──
    # node_pid_map.json: the name -> PID map with time validity.
    # tombstones.json: the tombstones (already written on the fly at every death, here the final version). Schema v2 only: with onesta=false the session produces exactly the usual files.
    if state.honesty_enabled:
        try:
            state.write_node_pid_map(output_dir)
            state.write_tombstones(output_dir)
        except OSError as e:
            log.warning("honest bookkeeping files not written: %s", e)

    # ── PID attribution summary (only with the discovery section) ──
    # With the section absent the closing log has no summary. With the section present, the count: who has a PID of its own, who inherits it from a declared host, who is declared not attributable, and who remains without explanation. Only the last class deserves a warning.
    if isinstance(config.get("discovery"), dict):
        rp = attribution_summary(state)
        log.info("PID attribution: %d nodes with their own PID, %d hosted "
                 "and attributed, %d declared unattributable hosted, %d without "
                 "explanation (detail in session_info.json)",
                 rp["nodi_con_pid_proprio"], rp["nodi_ospitati_attribuiti"],
                 rp["nodi_ospitati_ignoti"], rp["nodi_senza_spiegazione"])
        if rp["senza_spiegazione"]:
            log.warning("Nodes without a PID and without a declared rule: %s",
                        ", ".join(rp["senza_spiegazione"]))

    # ── Session info ──
    write_session_info(
        output_dir, config, state, start_time,
        warnings, agg_writer, raw_writer,
        description=session_description,
    )

    # ── Summary ──
    print()
    print("=" * 60)
    print("  Session Summary")
    print("=" * 60)
    print(f"  Description:     {session_description}")
    duration = (datetime.now(timezone.utc) - start_time).total_seconds()
    print(f"  Duration:        {duration:.1f}s")
    print(f"  Events processed: {state.stats['total_events']:,}")
    print(f"  Windows flushed:  {state.stats['total_windows_flushed']:,}")
    print(f"  Nodes discovered: {len(state.node_pid_map)}")
    for name, pid in state.node_pid_map.items():
        status = "DEAD" if pid in state.dead_pids else "OK"
        print(f"    {name} (PID {pid}) [{status}]")
    print(f"  Output directory: {output_dir}")
    if agg_writer:
        print(f"  Aggregated files: {agg_writer.files_written}")
    if raw_writer:
        print(f"  Raw event files:  {raw_writer.files_written}")
    if state.stats["warnings"]:
        print(f"  Warnings:         {len(state.stats['warnings'])}")
        for w in state.stats["warnings"][:5]:
            print(f"    - {w}")
        if len(state.stats["warnings"]) > 5:
            remaining = len(state.stats["warnings"]) - 5
            print(f"    ... and {remaining} more (see session_info.json)")
    print("=" * 60)
