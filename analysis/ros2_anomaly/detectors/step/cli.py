"""Command-line entry point for the L1 detector."""

from __future__ import annotations

import argparse
import logging
import signal
import sys
from pathlib import Path

from .config import load_config
from .runner import L1Runner


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="step-detector",
        description=(
            "Level 1 statistical anomaly detector for the ROS 2 runtime "
            "monitoring framework. Reads the rolling CSV produced by "
            "the collector (ros2_collector), flags outlier samples, and emits "
            "gating labels for L2/L3."
        ),
    )
    parser.add_argument(
        "-c", "--config",
        type=Path,
        default=None,
        help="Path to a YAML configuration file. If omitted, built-in defaults are used.",
    )
    parser.add_argument(
        "-i", "--input-directory",
        type=Path,
        default=None,
        help="Directory containing the collector rolling CSVs (overrides config).",
    )
    parser.add_argument(
        "-b", "--baseline-directory",
        type=Path,
        default=None,
        help=(
            "Optional path to a trusted baseline session (collector output). "
            "If provided, L1 consumes this session first to pre-populate the "
            "reference buffer, then switches to the main input directory with "
            "detection already active. If omitted, L1 runs in cold-start mode "
            "with a warm-up phase on live data."
        ),
    )
    parser.add_argument(
        "-o", "--output-directory",
        type=Path,
        default=None,
        help="Directory for L1 output files (overrides config).",
    )
    parser.add_argument(
        "--batch",
        action="store_true",
        help="Run once to end-of-input and exit (offline analysis mode).",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help=(
            "Force live (tail-follow) mode. Mutually exclusive with --batch. "
            "If neither is given, the value from config.yaml (input.batch_mode) "
            "is used; default is live."
        ),
    )
    parser.add_argument(
        "--auto-latest",
        action="store_true",
        help=(
            "Treat --input-directory as a parent traces folder and "
            "automatically pick the most recently modified session_* "
            "subdirectory inside it. Useful while the collector is still "
            "writing; point at the parent and L1 follows the newest run."
        ),
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help=(
            "Do not write alerts.csv / gating.csv / summary.txt. Only console "
            "output. Useful for ephemeral live sessions and demos."
        ),
    )
    parser.add_argument(
        "--heartbeat-seconds",
        type=float,
        default=30.0,
        help=(
            "In live mode, print a one-line status update every N seconds "
            "(processed rows, alarms, current phase). Default 30s. Set to 0 "
            "to disable."
        ),
    )
    parser.add_argument(
        "--no-color",
        action="store_true",
        help="Disable ANSI colors in console output.",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=None,
        help="Polling interval in seconds for live mode (overrides config).",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable DEBUG logging.",
    )
    return parser


def _resolve_latest_session(parent: Path) -> Path:
    """Pick the most recently modified ``session_*`` subdirectory.

    Falls back to the parent itself if no session_* dirs exist (so the
    user can point directly at a session_<ts> folder if they prefer).
    """
    if not parent.is_dir():
        raise FileNotFoundError(f"Not a directory: {parent}")
    candidates = sorted(
        (p for p in parent.glob("session_*") if p.is_dir()),
        key=lambda p: p.stat().st_mtime,
    )
    return candidates[-1] if candidates else parent


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.batch and args.live:
        print("error: --batch and --live are mutually exclusive", file=sys.stderr)
        return 2

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="[%(asctime)s] %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    config = load_config(args.config)

    # Apply CLI overrides.
    if args.input_directory is not None:
        input_dir = args.input_directory
        if args.auto_latest:
            input_dir = _resolve_latest_session(input_dir)
            logging.info("--auto-latest selected: %s", input_dir)
        config.input.directory = input_dir
    if args.baseline_directory is not None:
        config.baseline.directory = args.baseline_directory
    if args.output_directory is not None:
        config.output.directory = args.output_directory
    if args.batch:
        config.input.batch_mode = True
    if args.live:
        config.input.batch_mode = False
    if args.poll_interval is not None:
        config.input.poll_interval_seconds = args.poll_interval

    # Live-only knobs forwarded to the runner.
    runner = L1Runner(
        config,
        save_outputs=not args.no_save,
        heartbeat_seconds=args.heartbeat_seconds,
        use_colors=not args.no_color,
    )

    def _handle_sigint(signum, frame):  # type: ignore[unused-argument]
        logging.info("Received signal %s, shutting down...", signum)
        runner.stop()

    signal.signal(signal.SIGINT, _handle_sigint)
    signal.signal(signal.SIGTERM, _handle_sigint)

    try:
        runner.run()
        return 0
    except Exception:  # noqa: BLE001
        logging.exception("Fatal error in L1 runner")
        return 1


if __name__ == "__main__":
    sys.exit(main())
