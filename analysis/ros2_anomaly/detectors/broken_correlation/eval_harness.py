"""
Offline evaluation harness for L2 window models.

Consumes the run-directory convention of experiments/results/phase5_* (one
meta.json per run, pointing at a baseline session and an input session under
the repo root) and evaluates a registered model end-to-end:

    TRAIN (baseline session, clean by construction)
        load_aggregated -> build_matrix -> impute -> RobustNormalizer.fit
        -> model.fit -> model.score -> threshold (pot | quantile | pooled_pot)

    TEST (input session, contains the injected anomaly)
        load_aggregated -> build_matrix -> align to the TRAIN columns, PLUS
        (for models declaring `handles_unseen = True`, see models/base.py)
        a matrix aligned to the UNION of the columns (train + unseen), so
        series born in the test session: the injected node of the phase5
        benchmark: reach the model instead of being dropped
        -> impute with TRAIN medians -> normalizer.transform (unseen columns
        are normalized against the per-METRIC population statistics of the
        training session, computed with the same robust median/IQR + log1p
        rules) -> model.score -> apply_threshold

Ground truth comes from meta.json `anomaly.time_range_seconds`, converted to
window ids exactly like ros2_anomaly.evaluation.labeller does. Metrics are computed with
ros2_anomaly.evaluation (pa_f1, range_f1, detection_latency, vus_pr): never
reimplemented here. vus_pr is computed on the CONTINUOUS scores, not on the
thresholded predictions.

Localization: per-feature |contributions| are summed per node and each
flagged window is attributed to its top node. The overall attribution
(`top_node_overall` + `top_nodes`, the top-3 nodes with their weights) is a
score-weighted vote restricted to the flagged windows that matter: with
ground truth, only the windows of detected segments overlapping the true
anomaly; without ground truth, only the windows of the longest flagged
segment. See `_localize`.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.config import REPO_ROOT
from ros2_anomaly.evaluation.detection_latency import detection_latency
from ros2_anomaly.evaluation.labeller import parse_time_intervals
from ros2_anomaly.evaluation.pa_f1 import pa_f1
from ros2_anomaly.evaluation.range_f1 import range_f1
from ros2_anomaly.evaluation.vus_pr import vus_pr

from ros2_anomaly.detectors.broken_correlation import thresholds as thresholds_mod
from ros2_anomaly.detectors.broken_correlation.data import (DEFAULT_METRIC_ALLOWLIST, WindowMatrix, build_matrix, impute, load_aggregated)
from ros2_anomaly.detectors.broken_correlation.models import get_model
from ros2_anomaly.detectors.broken_correlation.normalize import RobustNormalizer

logger = logging.getLogger(__name__)

# Scalar fields of an evaluate_run result that go into the evaluate_all CSV.
SUMMARY_FIELDS = [
    "run_id", "model", "threshold_mode", "threshold_value",
    "n_train_windows", "n_test_windows", "n_series", "n_unseen_series",
    "unseen_scored",
    "n_anomaly_windows", "n_predicted_anomaly_windows",
    "pa_f1", "range_f1", "vus_pr", "fpr",
    "n_detected_segments", "n_anomaly_segments",
    "latency_mean_s", "latency_median_s",
    "top_node_overall", "top_nodes",
]

# Threshold strategies accepted by evaluate_run (per-run fit).
PER_RUN_THRESHOLDS = ("pot", "quantile")


def _fit_threshold(scores_train: np.ndarray, mode: str) -> float:
    if mode == "pot":
        return thresholds_mod.pot(scores_train)
    if mode == "quantile":
        return thresholds_mod.quantile(scores_train)
    raise ValueError(
        f"unknown per-run threshold mode '{mode}' (use one of {PER_RUN_THRESHOLDS})"
    )


def _ground_truth(meta: dict, window_ids: np.ndarray, window_size_s: float) -> np.ndarray:
    spec = str((meta.get("anomaly") or {}).get("time_range_seconds", "") or "")
    intervals = parse_time_intervals(spec, window_size_s=window_size_s)
    y_true = np.zeros(len(window_ids), dtype=int)
    for start, end in intervals:
        y_true[(window_ids >= start) & (window_ids <= end)] = 1
    return y_true


def _flagged_segments(flagged_ids: np.ndarray) -> list[list[int]]:
    """Group flagged window ids (sorted) into consecutive-id segments."""
    segments: list[list[int]] = []
    for wid in flagged_ids:
        wid = int(wid)
        if segments and wid == segments[-1][-1] + 1:
            segments[-1].append(wid)
        else:
            segments.append([wid])
    return segments


def _localize(
    contrib: np.ndarray,
    y_pred: np.ndarray,
    y_true: np.ndarray,
    scores: np.ndarray,
    window_ids: np.ndarray,
    series_meta: pd.DataFrame,
) -> tuple[list[dict], str | None, list[list]]:
    """
    Localization from per-feature contributions.

    Per flagged window: the node with the highest total |contribution|
    (reported for EVERY flagged window in `localization`, together with the
    window score and whether the window took part in the vote).

    The overall attribution is a WEIGHTED vote RESTRICTED to the flagged
    windows that matter: when ground truth exists, only the windows of the
    flagged segments overlapping the true anomaly (so nominal false
    positives never dilute the culprit); without ground truth, only the
    windows of the longest flagged segment. Each voting window votes for
    its top node with weight = the window's anomaly score (uniform fallback
    when the scores are non-positive/degenerate).

    Returns (localization, top_node_overall, top_nodes) where `top_nodes`
    is the top-3 [node, weight] list of the vote and `top_node_overall` its
    first entry.
    """
    contrib_df = pd.DataFrame(
        np.abs(np.asarray(contrib, dtype=float)),
        index=window_ids,
        columns=series_meta.index,
    )
    node_of = series_meta["node_name"]
    per_node = contrib_df.T.groupby(node_of).sum().T  # windows x nodes
    flagged = window_ids[y_pred == 1]
    if flagged.size == 0:
        return [], None, []
    top_of = {int(w): str(per_node.loc[w].idxmax()) for w in flagged}

    # Vote restriction: GT-overlapping flagged segments, or (no GT) the
    # longest flagged segment.
    segments = _flagged_segments(flagged)
    if y_true is not None and int(np.asarray(y_true).sum()) > 0:
        gt_ids = {int(w) for w in window_ids[np.asarray(y_true) == 1]}
        vote_ids = [w for seg in segments if gt_ids & set(seg) for w in seg]
    else:
        vote_ids = max(segments, key=len)

    # Score-weighted vote (uniform fallback if no usable positive score).
    score_of = {int(w): float(s) for w, s in zip(window_ids, scores)}
    weights: Counter = Counter()
    for wid in vote_ids:
        s = score_of.get(wid, 0.0)
        weights[top_of[wid]] += s if np.isfinite(s) and s > 0.0 else 0.0
    if vote_ids and sum(weights.values()) <= 0.0:
        weights = Counter(top_of[wid] for wid in vote_ids)

    vote_set = set(vote_ids)
    localization = [
        {
            "window_id": int(w),
            "top_node": top_of[int(w)],
            "score": score_of.get(int(w)),
            "in_vote": int(w) in vote_set,
        }
        for w in flagged
    ]
    top_nodes = [[node, float(wt)] for node, wt in weights.most_common(3)]
    top_overall = top_nodes[0][0] if top_nodes else None
    return localization, top_overall, top_nodes


def _fit_metric_normalizer(m_train: WindowMatrix) -> RobustNormalizer:
    """
    Per-METRIC population statistics of the training session: for each
    metric, stack the raw training values of every node exporting it and
    fit the usual robust median/IQR (+ log1p family) rules on the pooled
    sample. Used to bring the columns of nodes UNSEEN at training time into
    the same normalized space as the per-series-normalized training
    columns: a node born anomalous lands far from the population median.
    """
    stacked: dict[str, pd.Series] = {}
    for metric, meta in m_train.series_meta.groupby("metric", sort=True):
        vals = np.concatenate(
            [m_train.values[c].to_numpy(dtype=float) for c in meta.index]
        )
        stacked[str(metric)] = pd.Series(vals[~np.isnan(vals)])
    return RobustNormalizer().fit(pd.DataFrame(stacked))


def _normalize_unseen(
    values: pd.DataFrame,
    series_meta: pd.DataFrame,
    metric_norm: RobustNormalizer,
) -> pd.DataFrame:
    """
    Normalize unseen-series columns with the per-metric population stats of
    `_fit_metric_normalizer`. Columns whose metric has no training
    population stay NaN (downstream models drop them).
    """
    out = {}
    for c in values.columns:
        metric = str(series_meta.loc[c, "metric"])
        v = values[c].to_numpy(dtype=float)
        if metric not in metric_norm.shift_:
            out[c] = np.full(v.shape, np.nan)
            continue
        v = RobustNormalizer._pre(v, metric_norm.log1p_[metric])
        out[c] = (v - metric_norm.shift_[metric]) / metric_norm.scale_[metric]
    return pd.DataFrame(out, index=values.index, columns=values.columns)


def _prepare_run(
    run_dir: Path | str,
    model_name: str,
    model_kwargs: dict | None = None,
    repo_root: Path | str | None = None,
    metric_allowlist: tuple[str, ...] = DEFAULT_METRIC_ALLOWLIST,
) -> dict:
    """
    Threshold-independent part of a run evaluation: fit the model on the
    baseline session, score train and test, compute contributions. Returns
    everything `_finalize_run` needs, including `scores_train` (used by the
    pooled_pot strategy of evaluate_all).
    """
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "meta.json").read_text())
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    window_size_s = float(meta.get("window_size_s", 10.0))

    # --- TRAIN on the baseline session (clean by construction) ---
    df_train = load_aggregated(root / meta["baseline_session"], metric_allowlist)
    m_train = build_matrix(df_train)
    train_medians = m_train.values.median()
    m_train_imp, _ = impute(m_train, train_medians)
    normalizer = RobustNormalizer().fit(m_train_imp.values)
    z_train = normalizer.transform(m_train_imp.values)

    model = get_model(model_name, **(model_kwargs or {}))
    x_train = z_train.to_numpy(dtype=float)
    model.fit(x_train, m_train.series_meta)
    scores_train = np.asarray(model.score(x_train), dtype=float)

    # --- TEST on the input session ---
    df_test = load_aggregated(root / meta["input_session"], metric_allowlist)
    m_test = build_matrix(df_test)
    train_cols = list(m_train.values.columns)
    unseen_series = sorted(set(m_test.values.columns) - set(train_cols))
    handles_unseen = bool(getattr(model, "handles_unseen", False))
    use_union = handles_unseen and bool(unseen_series)

    if unseen_series:
        logger.info(
            "%s: %d series not in training (new-node case), %s: %s",
            run_dir.name, len(unseen_series),
            "routed to the model's pooled scorer" if use_union
            else "dropped from model input (model lacks handles_unseen)",
            unseen_series,
        )

    if use_union:
        # Union alignment: fit-time columns FIRST, in fit order, then the
        # unseen columns (the ordering contract of models/base.py).
        union_cols = train_cols + unseen_series
        union_meta = pd.concat(
            [m_train.series_meta, m_test.series_meta.loc[unseen_series]]
        )
        m_union = WindowMatrix(
            values=m_test.values.reindex(columns=union_cols),
            presence=m_test.presence.reindex(columns=union_cols, fill_value=False),
            series_meta=union_meta.copy(),
        )
        m_test_imp, _ = impute(m_union, train_medians)
        z_seen = normalizer.transform(m_test_imp.values[train_cols])
        metric_norm = _fit_metric_normalizer(m_train)
        z_unseen = _normalize_unseen(
            m_test_imp.values[unseen_series], union_meta, metric_norm
        )
        x_test = pd.concat([z_seen, z_unseen], axis=1).to_numpy(dtype=float)
        scores = np.asarray(model.score(x_test, series_meta=union_meta), dtype=float)
        contrib = model.contributions(x_test, series_meta=union_meta)
        loc_meta = union_meta
    else:
        m_aligned = WindowMatrix(
            values=m_test.values.reindex(columns=train_cols),
            presence=m_test.presence.reindex(columns=train_cols, fill_value=False),
            series_meta=m_train.series_meta.copy(),
        )
        m_test_imp, _ = impute(m_aligned, train_medians)
        z_test = normalizer.transform(m_test_imp.values)
        x_test = z_test.to_numpy(dtype=float)
        scores = np.asarray(model.score(x_test), dtype=float)
        contrib = model.contributions(x_test)
        loc_meta = m_train.series_meta

    window_ids = np.asarray(m_test_imp.values.index, dtype=int)
    y_true = _ground_truth(meta, window_ids, window_size_s)

    return {
        "run_id": run_dir.name,
        "model": model_name,
        "window_size_s": window_size_s,
        "n_train_windows": int(len(m_train.values)),
        "n_series": len(train_cols),
        "unseen_series": unseen_series,
        "unseen_scored": use_union,
        "scores_train": scores_train,
        "scores": scores,
        "contrib": contrib,
        "loc_meta": loc_meta,
        "window_ids": window_ids,
        "y_true": y_true,
    }


def _finalize_run(prep: dict, thr: float, threshold_mode: str) -> dict:
    """Apply a threshold to a prepared run and compute all the metrics."""
    scores = prep["scores"]
    window_ids = prep["window_ids"]
    y_true = prep["y_true"]
    window_size_s = prep["window_size_s"]
    y_pred = thresholds_mod.apply_threshold(scores, thr).astype(int)

    # --- Metrics (ros2_anomaly.evaluation) ---
    pa = pa_f1(y_true, y_pred)
    rf = range_f1(y_true, y_pred)
    lat = detection_latency(y_true, y_pred, window_size_s=window_size_s)
    n_neg = int((y_true == 0).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fpr = fp / n_neg if n_neg > 0 else 0.0
    # vus_pr ranks by the CONTINUOUS scores (non-finite -> most nominal).
    s = np.asarray(scores, dtype=float)
    finite = np.isfinite(s)
    if not finite.all():
        fill = float(s[finite].min()) if finite.any() else 0.0
        s = np.where(finite, s, fill)
    vus = vus_pr(s, y_true)

    # --- Localization from per-feature contributions, if available ---
    localization: list[dict] = []
    top_node_overall: str | None = None
    top_nodes: list[list] = []
    if prep["contrib"] is not None:
        localization, top_node_overall, top_nodes = _localize(
            prep["contrib"], y_pred, y_true, scores, window_ids, prep["loc_meta"]
        )

    return {
        "run_id": prep["run_id"],
        "model": prep["model"],
        "threshold_mode": threshold_mode,
        "threshold_value": float(thr),
        "n_train_windows": prep["n_train_windows"],
        "n_test_windows": int(len(window_ids)),
        "n_series": prep["n_series"],
        "n_unseen_series": len(prep["unseen_series"]),
        "unseen_series": prep["unseen_series"],
        "unseen_scored": bool(prep["unseen_scored"]),
        "n_anomaly_windows": int(y_true.sum()),
        "n_predicted_anomaly_windows": int(y_pred.sum()),
        "pa_f1": pa,
        "range_f1": rf,
        "vus_pr": vus,
        "fpr": fpr,
        "n_detected_segments": lat.n_detected,
        "n_anomaly_segments": lat.n_anomalies,
        "latency_mean_s": lat.mean_seconds,
        "latency_median_s": lat.median_seconds,
        "top_node_overall": top_node_overall,
        # JSON so the CSV cell is machine-parseable: [[node, weight], ...]
        "top_nodes": json.dumps(
            [[node, round(wt, 4)] for node, wt in top_nodes]
        ),
        "localization": localization,
        "scores": scores,
        "y_true": y_true,
        "y_pred": y_pred,
        "window_ids": window_ids,
    }


def evaluate_run(
    run_dir: Path | str,
    model_name: str,
    model_kwargs: dict | None = None,
    threshold: str = "pot",
    repo_root: Path | str | None = None,
    metric_allowlist: tuple[str, ...] = DEFAULT_METRIC_ALLOWLIST,
) -> dict:
    """
    Evaluate one experiment run end-to-end. See module docstring for the flow.

    Args:
        run_dir: directory with meta.json (phase5-style run).
        model_name: registered model name (see ros2_anomaly.detectors.broken_correlation.models).
        model_kwargs: constructor kwargs for the model.
        threshold: 'pot' (adaptive, the default for single runs) or
            'quantile', fitted on TRAINING scores. The cross-run
            'pooled_pot' strategy only exists in evaluate_all.
        repo_root: root used to resolve the relative session paths in
            meta.json (default: this repository).
        metric_allowlist: metrics kept from the aggregated CSVs.

    Returns:
        dict with metrics (SUMMARY_FIELDS), plus `unseen_series`,
        `localization` (top contributor node, score and vote membership per
        predicted-anomalous window, empty if the model has no
        contributions), `top_node_overall` / `top_nodes` (the restricted
        score-weighted vote, see `_localize`), and the raw `scores`,
        `y_true`, `y_pred`, `window_ids` arrays.
    """
    if threshold not in PER_RUN_THRESHOLDS:
        raise ValueError(
            f"evaluate_run threshold must be one of {PER_RUN_THRESHOLDS}, "
            f"got '{threshold}' (pooled_pot is an evaluate_all strategy)"
        )
    prep = _prepare_run(
        run_dir, model_name,
        model_kwargs=model_kwargs,
        repo_root=repo_root,
        metric_allowlist=metric_allowlist,
    )
    thr = _fit_threshold(prep["scores_train"], threshold)
    return _finalize_run(prep, thr, threshold)


def evaluate_all(
    runs_dir: Path | str,
    model_name: str,
    model_kwargs: dict | None = None,
    threshold: str = "pooled_pot",
    repo_root: Path | str | None = None,
    out_csv: Path | str | None = None,
    metric_allowlist: tuple[str, ...] = DEFAULT_METRIC_ALLOWLIST,
) -> pd.DataFrame:
    """
    Evaluate every run subdirectory of `runs_dir` that contains a meta.json.

    Threshold strategies:
      - 'pot' / 'quantile': fitted per run on that run's training scores.
      - 'pooled_pot' (default): the FIXED-CONFIGURATION protocol for real
        anomalies (thresholds.pooled_pot). Two passes: (1) every run's
        model is fitted on its own baseline and its training scores are
        collected; (2) each run's training scores are ROBUSTLY
        STANDARDIZED: (score - median_run) / robust_std_run
        (thresholds.robust_std, 1.4826 * MAD): to make runs comparable
        (centering AND scaling: dividing alone leaves the per-run mean
        offset in place, and a model with a high score baseline, e.g.
        maha_node, would get a common threshold below the nominal level of
        offset-heavy runs), ONE adaptive POT threshold is fitted on the
        pooled standardized scores of ALL runs, and the SAME standardized
        threshold is applied to every run (per run, the effective
        threshold is median_run + thr_std * scale_run, reported in
        `threshold_value` in the run's original score units). With
        n_train ~= 61 per run a per-run POT always degenerates to its
        fallback; pooling 12 x 61 training scores gives the GPD tail
        enough excesses to be fitted once, and no per-run threshold is
        tuned on the run it judges.

    Failing runs are reported in the `error` column instead of aborting the
    sweep. If `out_csv` is given the summary table is also written there.
    """
    runs_dir = Path(runs_dir)
    run_dirs = sorted(d for d in runs_dir.iterdir() if (d / "meta.json").is_file())
    if not run_dirs:
        raise FileNotFoundError(f"no run directories with meta.json in {runs_dir}")

    rows = []
    if threshold == "pooled_pot":
        # Pass 1: fit + score every run, collect training scores.
        preps: list[dict] = []
        for run_dir in run_dirs:
            try:
                preps.append(_prepare_run(
                    run_dir, model_name,
                    model_kwargs=model_kwargs,
                    repo_root=repo_root,
                    metric_allowlist=metric_allowlist,
                ))
            except Exception as exc:  # noqa: BLE001 - sweep must survive a bad run
                logger.warning("run %s failed: %s", run_dir.name, exc)
                rows.append({
                    "run_id": run_dir.name, "model": model_name, "error": str(exc),
                })
        if preps:
            # Pass 2: one POT threshold on the pooled per-run standardized
            # ((score - median) / robust_std) training scores, mapped back
            # to each run's original score units.
            thr_std, thrs = thresholds_mod.pooled_pot(
                [p["scores_train"] for p in preps]
            )
            logger.info(
                "pooled_pot: %d runs, standardized threshold %.4f",
                len(preps), thr_std,
            )
            for prep, thr in zip(preps, thrs):
                result = _finalize_run(prep, thr, "pooled_pot")
                rows.append({**{k: result[k] for k in SUMMARY_FIELDS}, "error": ""})
        rows.sort(key=lambda r: r["run_id"])
    else:
        for run_dir in run_dirs:
            try:
                result = evaluate_run(
                    run_dir,
                    model_name,
                    model_kwargs=model_kwargs,
                    threshold=threshold,
                    repo_root=repo_root,
                    metric_allowlist=metric_allowlist,
                )
                rows.append({**{k: result[k] for k in SUMMARY_FIELDS}, "error": ""})
            except Exception as exc:  # noqa: BLE001 - sweep must survive a bad run
                logger.warning("run %s failed: %s", run_dir.name, exc)
                rows.append({
                    "run_id": run_dir.name, "model": model_name, "error": str(exc),
                })

    df = pd.DataFrame(rows)
    if out_csv is not None:
        out_csv = Path(out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_csv, index=False)
        logger.info("wrote %s (%d runs)", out_csv, len(df))
    return df
