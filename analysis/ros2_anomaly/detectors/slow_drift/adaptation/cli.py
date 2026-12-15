"""
CLI entry point for `slow-drift-adapter`: gate + pool + policy replay over experiment runs.

Per run (phase5-style layout: meta.json with baseline_session /
input_session / anomaly.time_range_seconds):

    TRAIN (baseline session)
        regime features -> RegimeGate.fit (optionally on extra
        --gate-sessions too) -> gate.assign (no rejection) ->
        RegimePool.fit (per-regime scaler + L2 model + threshold)

    TEST (input session)
        window-by-window replay: gate.update (hysteresis + open-set) ->
        pool.score_window (routing) -> AdaptationPolicy.step (decision).
        L1 clean_fraction per window is read from the run's gating.csv when
        present.

Metrics mirror the L2 harness (ros2_anomaly.evaluation: pa_f1, range_f1,
detection_latency, plus FPR) computed on the ANOMALY decisions, plus the
per-type decision counts.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.config import REPO_ROOT
from ros2_anomaly.evaluation.detection_latency import detection_latency  # noqa: E402
from ros2_anomaly.evaluation.labeller import parse_time_intervals  # noqa: E402
from ros2_anomaly.evaluation.pa_f1 import pa_f1  # noqa: E402
from ros2_anomaly.evaluation.range_f1 import range_f1  # noqa: E402

from ros2_anomaly.detectors.broken_correlation.data import (DEFAULT_METRIC_ALLOWLIST, WindowMatrix, build_matrix, impute, load_aggregated, load_gating)
from ros2_anomaly.detectors.broken_correlation.models import available_models  # noqa: E402

from ros2_anomaly.detectors.slow_drift.adaptation.policy import AdaptationPolicy  # noqa: E402
from ros2_anomaly.detectors.slow_drift.adaptation.pool import RegimePool  # noqa: E402
from ros2_anomaly.detectors.slow_drift.adaptation.regime import UNKNOWN, RegimeGate, build_regime_features  # noqa: E402

logger = logging.getLogger(__name__)

SUMMARY_FIELDS = [
    "run_id", "model", "k", "n_pool_members", "n_merged_regimes",
    "n_train_windows", "n_test_windows", "n_series", "n_unseen_series",
    "n_anomaly_windows", "n_alert_windows",
    "pa_f1", "range_f1", "fpr",
    "n_detected_segments", "n_anomaly_segments",
    "latency_mean_s", "latency_median_s",
    "n_nominal", "n_anomaly_decisions", "n_regime_change",
    "n_drift_slow", "n_unknown_regime", "n_suppressed",
]


def _ground_truth(meta: dict, window_ids: np.ndarray, window_size_s: float) -> np.ndarray:
    spec = str((meta.get("anomaly") or {}).get("time_range_seconds", "") or "")
    intervals = parse_time_intervals(spec, window_size_s=window_size_s)
    y_true = np.zeros(len(window_ids), dtype=int)
    for start, end in intervals:
        y_true[(window_ids >= start) & (window_ids <= end)] = 1
    return y_true


def _clean_fractions(run_dir: Path) -> pd.Series | None:
    """Per-window L1 clean fraction from the run's gating.csv, if present."""
    path = run_dir / "gating.csv"
    if not path.is_file():
        return None
    try:
        g = load_gating(path)
    except (ValueError, OSError) as exc:
        logger.warning("%s: unusable gating.csv (%s), ignoring L1 info", run_dir.name, exc)
        return None
    return g.groupby("window_id")["is_clean"].mean()


def evaluate_run(
    run_dir: Path | str,
    model_name: str = "pca_node_two_stage",
    model_kwargs: dict | None = None,
    k: int | None = None,
    k_range: tuple[int, int] = (2, 6),
    bayesian: bool = False,
    min_duration: int = 3,
    nll_slack: float = 0.0,
    gate_sessions: tuple[str, ...] = (),
    threshold_mode: str = "quantile",
    threshold_quantile: float = 0.99,
    pool_min_windows: int = 30,
    unknown_min_windows: int = 30,
    repo_root: Path | str | None = None,
    metric_allowlist: tuple[str, ...] = DEFAULT_METRIC_ALLOWLIST,
) -> dict:
    """
    Evaluate one experiment run through gate + pool + policy (module doc).

    Returns the SUMMARY_FIELDS metrics plus `decisions` (DataFrame),
    `policy_json` (str), `gate_history` (DataFrame), and the raw arrays
    (`scores`, `y_true`, `y_pred`, `window_ids`).
    """
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "meta.json").read_text())
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    window_size_s = float(meta.get("window_size_s", 10.0))

    # --- TRAIN: gate on regime features of the baseline (+ extra sessions) ---
    df_train = load_aggregated(root / meta["baseline_session"], metric_allowlist)
    F_train = build_regime_features(df_train)
    F_gate = F_train
    if gate_sessions:
        extra = [
            build_regime_features(load_aggregated(root / s, metric_allowlist))
            for s in gate_sessions
        ]
        # Row identity is irrelevant for the GMM fit: concat ignoring ids.
        F_gate = pd.concat([F_train, *extra], ignore_index=True)
    gate = RegimeGate(
        k=k, k_range=k_range, bayesian=bayesian,
        min_duration=min_duration, nll_slack=nll_slack,
    ).fit(F_gate)

    # --- TRAIN: pool on the baseline window matrix ---
    m_train = build_matrix(df_train)
    train_medians = m_train.values.median()
    m_train_imp, _ = impute(m_train, train_medians)
    labels_train, _, _, _ = gate.assign(F_train, reject=False)
    regimes_train = (
        pd.Series(labels_train, index=F_train.index)
        .reindex(m_train_imp.values.index)
        .to_numpy()
    )
    pool = RegimePool(
        model_name=model_name,
        model_kwargs=model_kwargs,
        threshold_quantile=threshold_quantile,
        threshold_mode=threshold_mode,
        min_windows=pool_min_windows,
    ).fit(m_train_imp.values, m_train.series_meta, regimes_train)

    # --- TEST: align to the TRAIN feature space (as the L2 harness does) ---
    df_test = load_aggregated(root / meta["input_session"], metric_allowlist)
    F_test = build_regime_features(df_test)
    m_test = build_matrix(df_test)
    train_cols = list(m_train.values.columns)
    unseen_series = sorted(set(m_test.values.columns) - set(train_cols))
    m_aligned = WindowMatrix(
        values=m_test.values.reindex(columns=train_cols),
        presence=m_test.presence.reindex(columns=train_cols, fill_value=False),
        series_meta=m_train.series_meta.copy(),
    )
    m_test_imp, _ = impute(m_aligned, train_medians)
    clean_frac = _clean_fractions(run_dir)

    # --- Replay window by window through gate + pool + policy ---
    gate.reset_stream()
    policy = AdaptationPolicy(pool=pool, unknown_min_windows=unknown_min_windows)
    window_ids = np.asarray(m_test_imp.values.index, dtype=int)
    scores = np.zeros(len(window_ids))
    y_pred = np.zeros(len(window_ids), dtype=int)
    for i, w in enumerate(window_ids):
        g = gate.update(F_test.loc[[w]])
        routed = pool.score_window(m_test_imp.values.loc[[w]], g["regime"])
        pending_known = (
            g["candidate"] is not None
            and g["candidate"] != UNKNOWN
            and g["candidate"] != g["regime"]
        )
        cf = None
        if clean_frac is not None and w in clean_frac.index:
            cf = float(clean_frac.loc[w])
        rec = policy.step(
            window_id=int(w),
            score=routed["score"],
            threshold=routed["threshold"],
            regime=g["regime"],
            member=routed["member"],
            nll=g["nll"],
            clean_fraction=cf,
            pending_known_switch=pending_known,
            x_row=m_test_imp.values.loc[[w]],
        )
        scores[i] = rec["score"]
        y_pred[i] = int(rec["alert"])

    # --- Metrics (ros2_anomaly.evaluation, same as the L2 harness) on ANOMALY alerts ---
    y_true = _ground_truth(meta, window_ids, window_size_s)
    pa = pa_f1(y_true, y_pred)
    rf = range_f1(y_true, y_pred)
    lat = detection_latency(y_true, y_pred, window_size_s=window_size_s)
    n_neg = int((y_true == 0).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    counts = policy.decision_counts()
    decisions = policy.decisions

    return {
        "run_id": run_dir.name,
        "model": model_name,
        "k": gate.k_,
        "n_pool_members": len(pool.members_),
        "n_merged_regimes": len(pool.merged_),
        "n_train_windows": int(len(m_train_imp.values)),
        "n_test_windows": int(len(window_ids)),
        "n_series": len(train_cols),
        "n_unseen_series": len(unseen_series),
        "n_anomaly_windows": int(y_true.sum()),
        "n_alert_windows": int(y_pred.sum()),
        "pa_f1": pa,
        "range_f1": rf,
        "fpr": fp / n_neg if n_neg > 0 else 0.0,
        "n_detected_segments": lat.n_detected,
        "n_anomaly_segments": lat.n_anomalies,
        "latency_mean_s": lat.mean_seconds,
        "latency_median_s": lat.median_seconds,
        "n_nominal": counts["NOMINAL"],
        "n_anomaly_decisions": counts["ANOMALY"],
        "n_regime_change": counts["REGIME_CHANGE"],
        "n_drift_slow": counts["DRIFT_SLOW"],
        "n_unknown_regime": counts["UNKNOWN_REGIME"],
        "n_suppressed": int(decisions["suppressed"].sum()) if len(decisions) else 0,
        "unseen_series": unseen_series,
        "decisions": decisions,
        "policy_json": policy.to_json(),
        "gate_history": gate.history_df,
        "scores": scores,
        "y_true": y_true,
        "y_pred": y_pred,
        "window_ids": window_ids,
    }


def evaluate_all(
    runs_dir: Path | str,
    only: tuple[str, ...] = (),
    out_dir: Path | str | None = None,
    **run_kwargs,
) -> pd.DataFrame:
    """
    Evaluate every run subdirectory of `runs_dir` with a meta.json (filtered
    to the exact names in `only`, if given). Failing runs are reported in the
    `error` column instead of aborting the sweep. With `out_dir`, writes
    <out>/<run_id>/l3_decisions.csv + policy.json per run and the summary CSV.
    """
    runs_dir = Path(runs_dir)
    run_dirs = sorted(d for d in runs_dir.iterdir() if (d / "meta.json").is_file())
    if only:
        wanted = set(only)
        run_dirs = [d for d in run_dirs if d.name in wanted]
    if not run_dirs:
        raise FileNotFoundError(f"no matching run directories with meta.json in {runs_dir}")

    out_dir = Path(out_dir) if out_dir is not None else None
    rows = []
    for run_dir in run_dirs:
        try:
            result = evaluate_run(run_dir, **run_kwargs)
            rows.append({**{f: result[f] for f in SUMMARY_FIELDS}, "error": ""})
            if out_dir is not None:
                run_out = out_dir / run_dir.name
                run_out.mkdir(parents=True, exist_ok=True)
                result["decisions"].to_csv(run_out / "l3_decisions.csv", index=False)
                (run_out / "policy.json").write_text(result["policy_json"])
        except Exception as exc:  # noqa: BLE001 - sweep must survive a bad run
            logger.warning("run %s failed: %s", run_dir.name, exc)
            rows.append({"run_id": run_dir.name, "model": run_kwargs.get("model_name", ""),
                         "error": str(exc)})

    df = pd.DataFrame(rows)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        model = run_kwargs.get("model_name", "pca_node_two_stage")
        out_csv = out_dir / f"l3_eval_{model}.csv"
        df.to_csv(out_csv, index=False)
        logger.info("wrote %s (%d runs)", out_csv, len(df))
    return df


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="slow-drift-adapter",
        description="L3 regime gate + per-regime pool + adaptation policy.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p = subparsers.add_parser(
        "eval", help="Replay experiment runs through gate + pool + policy",
    )
    p.add_argument("--runs-dir", type=Path, required=True,
                   help="Directory of run subdirs, each with a meta.json")
    p.add_argument("--l2-model", default="pca_node_two_stage",
                   help=f"Pool L2 model name (available: {available_models()})")
    p.add_argument("--model-kwargs", default="{}",
                   help="JSON dict of model constructor kwargs")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--k", type=int, default=None,
                       help="Fixed number of regimes for the gate GMM")
    group.add_argument("--bic", action="store_true",
                       help="Select K by BIC over --k-range (default behavior)")
    p.add_argument("--k-range", default="2,6",
                   help="K range for BIC selection, as 'min,max' (default 2,6)")
    p.add_argument("--bayesian", action="store_true",
                   help="Use BayesianGaussianMixture (K upper bound = k-range max)")
    p.add_argument("--min-duration", type=int, default=3,
                   help="Gate hysteresis: windows before accepting a switch")
    p.add_argument("--nll-slack", type=float, default=0.0,
                   help="Extra NLL tolerance (nats) before open-set rejection")
    p.add_argument("--gate-sessions", default="",
                   help="Comma-separated extra session dirs (relative to repo "
                        "root) to also fit the gate on")
    p.add_argument("--threshold", default="quantile", choices=["quantile", "pot"],
                   help="Per-regime threshold strategy on training scores")
    p.add_argument("--threshold-quantile", type=float, default=0.99,
                   help="Quantile for --threshold quantile (default 0.99)")
    p.add_argument("--pool-min-windows", type=int, default=30,
                   help="Regimes below this training size are merged")
    p.add_argument("--unknown-min-windows", type=int, default=30,
                   help="Clean UNKNOWN windows buffered before fitting a challenger")
    p.add_argument("--only", default="",
                   help="Comma-separated run dir names to evaluate (default all)")
    p.add_argument("--out", type=Path, default=None,
                   help="Output dir: per-run l3_decisions.csv + policy.json + summary CSV")
    p.add_argument("--repo-root", type=Path, default=None,
                   help="Root for resolving session paths in meta.json "
                        "(default: this repository)")
    p.add_argument("-v", "--verbose", action="store_true", help="Verbose logging")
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
    try:
        k_lo, k_hi = (int(x) for x in args.k_range.split(","))
    except ValueError:
        print(f"error: --k-range must be 'min,max', got '{args.k_range}'", file=sys.stderr)
        return 1

    only = tuple(s for s in args.only.split(",") if s.strip())
    gate_sessions = tuple(s.strip() for s in args.gate_sessions.split(",") if s.strip())

    df = evaluate_all(
        runs_dir=args.runs_dir,
        only=only,
        out_dir=args.out,
        model_name=args.l2_model,
        model_kwargs=model_kwargs,
        k=args.k,
        k_range=(k_lo, k_hi),
        bayesian=args.bayesian,
        min_duration=args.min_duration,
        nll_slack=args.nll_slack,
        gate_sessions=gate_sessions,
        threshold_mode=args.threshold,
        threshold_quantile=args.threshold_quantile,
        pool_min_windows=args.pool_min_windows,
        unknown_min_windows=args.unknown_min_windows,
        repo_root=args.repo_root,
    )

    print()
    print(df.to_string(index=False))
    if args.out is not None:
        print(f"\n  output → {args.out / f'l3_eval_{args.l2_model}.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
