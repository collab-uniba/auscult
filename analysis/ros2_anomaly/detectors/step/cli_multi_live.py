"""CLI entry point for the streaming multi-method runner (`python -m ros2_anomaly.detectors.step.cli_multi_live`)."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

from ros2_anomaly.detectors.step.multi_method_live import MultiMethodLiveRunner, WindowDecision


# Terminal colors for human-readable live output
class _C:
    RED = "\033[91m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    RESET = "\033[0m"


def _format_decision(decision: WindowDecision, use_colors: bool) -> str:
    n_l1 = decision.n_dirty_per_method.get("l1", 0)
    n_zs = decision.n_dirty_per_method.get("zscore", 0)
    n_sp = decision.n_dirty_per_method.get("spot", 0)
    n_ad = decision.n_dirty_per_method.get("adwin", 0)
    v_l1 = decision.votes_per_method.get("l1", 0)
    v_zs = decision.votes_per_method.get("zscore", 0)
    v_sp = decision.votes_per_method.get("spot", 0)
    v_ad = decision.votes_per_method.get("adwin", 0)
    total_votes = sum(decision.votes_per_method.values())

    if decision.is_anomaly:
        if use_colors:
            label = f"{_C.RED}{_C.BOLD}🚨 ANOMALY{_C.RESET}"
        else:
            label = "🚨 ANOMALY"
    else:
        if use_colors:
            label = f"{_C.GREEN}✓ clean{_C.RESET}"
        else:
            label = "✓ clean"

    timestamp = time.strftime("%H:%M:%S")
    return (
        f"[{timestamp}] window={decision.window_id:<5} "
        f"votes={total_votes}/4 (l1={v_l1} z={v_zs} spot={v_sp} adwin={v_ad}) "
        f"  n_dirty(l1={n_l1:>3} z={n_zs:>3} spot={n_sp:>3} adwin={n_ad:>3})  "
        f"→ {label}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Live multi-method ensemble runner. Calibrate on a pre-existing "
            "baseline session, then poll the input directory and emit "
            "per-window anomaly decisions in real time."
        )
    )
    parser.add_argument("--baseline-directory", type=Path, required=True,
                        help="Pre-recorded baseline session "
                             "(traces/session_<ts> with aggregated_*.csv)")
    parser.add_argument("--input-directory", type=Path, required=True,
                        help="Live session directory (currently being written "
                             "by ros2-collector)")
    parser.add_argument("--config", "-c", type=Path, required=True,
                        help="L1 stat gate YAML config")
    parser.add_argument("--voting-rule", default="majority",
                        choices=["any", "majority", "strict", "unanimous"])
    parser.add_argument("--k-threshold", type=int, default=5,
                        help="≥K series dirty per detector → window dirty (per detector)")
    parser.add_argument("--poll-interval-seconds", type=float, default=1.0)
    parser.add_argument("--max-windows", type=int, default=None,
                        help="Stop after emitting this many windows (test mode)")
    parser.add_argument("--no-colors", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    use_colors = not args.no_colors and sys.stdout.isatty()

    if not args.baseline_directory.is_dir():
        print(f"error: baseline not found: {args.baseline_directory}", file=sys.stderr)
        return 1
    if not args.config.is_file():
        print(f"error: config not found: {args.config}", file=sys.stderr)
        return 1

    print(f"{_C.BOLD if use_colors else ''}=== L1 multi-method LIVE runner ==={_C.RESET if use_colors else ''}")
    print(f"  baseline:   {args.baseline_directory}")
    print(f"  input:      {args.input_directory}")
    print(f"  config:     {args.config}")
    print(f"  rule:       {args.voting_rule}")
    print(f"  K:          {args.k_threshold}")
    print()

    runner = MultiMethodLiveRunner(
        baseline_directory=args.baseline_directory,
        input_directory=args.input_directory,
        l1_config_path=args.config,
        voting_rule=args.voting_rule,
        k_threshold=args.k_threshold,
        poll_interval_seconds=args.poll_interval_seconds,
    )

    print(f"{_C.YELLOW if use_colors else ''}[fit] Reading baseline + fitting 4 detectors per series…{_C.RESET if use_colors else ''}")
    t0 = time.time()
    runner.fit_baseline()
    t = time.time() - t0
    print(f"{_C.GREEN if use_colors else ''}[fit] Done in {t:.1f}s. {runner.stats.n_common_series} series calibrated.{_C.RESET if use_colors else ''}")
    print()

    if not args.input_directory.is_dir():
        # Wait for the input dir to appear (collector may not have started yet)
        print(f"{_C.YELLOW if use_colors else ''}[live] Waiting for {args.input_directory} to appear…{_C.RESET if use_colors else ''}")
        while not args.input_directory.is_dir():
            time.sleep(1)
    print(f"{_C.BOLD if use_colors else ''}[live] Polling every {args.poll_interval_seconds}s. Ctrl-C to stop.{_C.RESET if use_colors else ''}")
    print()

    try:
        for decision in runner.run_live(max_windows=args.max_windows):
            print(_format_decision(decision, use_colors), flush=True)
    except KeyboardInterrupt:
        pass

    print()
    print(f"{_C.BOLD if use_colors else ''}=== Summary ==={_C.RESET if use_colors else ''}")
    print(f"  windows emitted:  {runner.stats.n_windows_emitted}")
    print(f"  anomalies:        {runner.stats.n_anomaly_windows}")
    print(f"  clean:            {runner.stats.n_clean_windows}")
    print(f"  samples:          {runner.stats.n_samples_processed}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
