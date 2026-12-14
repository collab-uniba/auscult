"""CLI entry point for the shallow ensemble runner (`python -m ros2_anomaly.detectors.step.cli_multi`)."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from ros2_anomaly.detectors.step.multi_method import MultiMethodRunner


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "L1 shallow ensemble: run L1 stat gate + Z-score + SPOT + ADWIN, "
            "combine with majority voting, produce gating_ensemble.csv."
        )
    )
    parser.add_argument("--baseline-directory", type=Path, required=True,
                        help="traces/session_<ts> with aggregated_*.csv (no anomaly)")
    parser.add_argument("--input-directory", type=Path, required=True,
                        help="traces/session_<ts> with aggregated_*.csv (test phase)")
    parser.add_argument("--output-directory", type=Path, required=True,
                        help="Output directory for gating_ensemble.csv etc.")
    parser.add_argument("--config", "-c", type=Path, required=True,
                        help="L1 stat gate YAML config")
    parser.add_argument("--voting-rule", default="majority",
                        choices=["any", "majority", "strict", "unanimous"],
                        help="Voting rule for combining the 4 detectors")
    parser.add_argument("--k-threshold", type=int, default=5,
                        help="≥K series dirty → window dirty (per detector)")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Verbose logging")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if not args.baseline_directory.is_dir():
        print(f"error: baseline directory not found: {args.baseline_directory}",
              file=sys.stderr)
        return 1
    if not args.input_directory.is_dir():
        print(f"error: input directory not found: {args.input_directory}",
              file=sys.stderr)
        return 1
    if not args.config.is_file():
        print(f"error: config not found: {args.config}", file=sys.stderr)
        return 1

    runner = MultiMethodRunner(
        baseline_directory=args.baseline_directory,
        input_directory=args.input_directory,
        output_directory=args.output_directory,
        l1_config_path=args.config,
        voting_rule=args.voting_rule,
        k_threshold=args.k_threshold,
    )
    stats = runner.run()
    print()
    print("Multi-method ensemble complete:")
    print(f"  rule        : {stats.voting_rule}")
    print(f"  K threshold : {stats.k_threshold}")
    print(f"  windows     : {stats.n_total_windows}")
    print(f"  anomaly     : {stats.n_anomaly_windows_pred}")
    print(f"  clean       : {stats.n_clean_windows_pred}")
    print(f"  per-method  : {stats.per_method_n_dirty}")
    print(f"\n  output → {args.output_directory}/gating_ensemble.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
