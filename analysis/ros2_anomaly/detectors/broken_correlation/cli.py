"""CLI entry point for `broken-correlation-detector`: L2 model evaluation over experiment runs."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from ros2_anomaly.detectors.broken_correlation.eval_harness import evaluate_all
from ros2_anomaly.detectors.broken_correlation.models import available_models


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="broken-correlation-detector",
        description="L2 multivariate detector: evaluate window models offline.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_eval = subparsers.add_parser(
        "eval",
        help="Evaluate a registered model over a directory of experiment runs",
    )
    p_eval.add_argument("--runs-dir", type=Path, required=True,
                        help="Directory of run subdirs, each with a meta.json")
    p_eval.add_argument("--model", required=True,
                        help=f"Registered model name (available: {available_models()})")
    p_eval.add_argument("--model-kwargs", default="{}",
                        help="JSON dict of model constructor kwargs")
    p_eval.add_argument("--threshold", default="pooled_pot",
                        choices=["pooled_pot", "pot", "quantile"],
                        help="Threshold strategy fitted on training scores: "
                             "pooled_pot (default, one POT threshold on the "
                             "per-run standardized training scores of ALL "
                             "runs: the fixed-configuration protocol), or "
                             "per-run pot / quantile")
    p_eval.add_argument("--out", type=Path, default=None,
                        help="Output directory for the results CSV (optional)")
    p_eval.add_argument("--repo-root", type=Path, default=None,
                        help="Root for resolving session paths in meta.json "
                             "(default: this repository)")
    p_eval.add_argument("-v", "--verbose", action="store_true",
                        help="Verbose logging")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if not args.runs_dir.is_dir():
        print(f"error: runs directory not found: {args.runs_dir}", file=sys.stderr)
        return 1
    try:
        model_kwargs = json.loads(args.model_kwargs)
    except json.JSONDecodeError as exc:
        print(f"error: --model-kwargs is not valid JSON: {exc}", file=sys.stderr)
        return 1

    out_csv = None
    if args.out is not None:
        out_csv = args.out / f"l2_eval_{args.model}_{args.threshold}.csv"

    df = evaluate_all(
        runs_dir=args.runs_dir,
        model_name=args.model,
        model_kwargs=model_kwargs,
        threshold=args.threshold,
        repo_root=args.repo_root,
        out_csv=out_csv,
    )

    print()
    print(df.to_string(index=False))
    ok = df[df.get("error", "").astype(str) == ""] if "error" in df else df
    if len(ok) and "pa_f1" in ok:
        means = ok[["pa_f1", "range_f1", "vus_pr", "fpr"]].mean()
        det = int((ok["n_detected_segments"] > 0).sum())
        print(
            f"\n  mean over {len(ok)} runs: "
            f"pa_f1={means['pa_f1']:.3f} range_f1={means['range_f1']:.3f} "
            f"vus_pr={means['vus_pr']:.3f} fpr={means['fpr']:.3f} "
            f"detected={det}/{len(ok)}"
        )
    if out_csv is not None:
        print(f"\n  output → {out_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
