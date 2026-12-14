#!/usr/bin/env python3
"""HONEST REMEASUREMENT OF L2 on the anti-oracle correlation runs.

The selection of runs and folds is driven by the dataset's manifest.json and folds.json, not by hardcoded lists: on new blocks the script runs again WITHOUT ANY CHANGE.

RULES FROZEN A PRIORI, they are the contract:

1. DATA: dataset built with build_dataset --with-blocks-sim; runs selected from the manifest with environment=sim, anti_oracle_protocol=true, type in {callback_correlation, corr_publish_ratio, corr_cpu_per_message, corr_thread_leak, corr_broken_link} (the creep belongs to L3 and is outside this measurement). Folds from folds.json (boot_29775649 = blocks 15+16+17, boot_29777266 = block 18; the preview declares "2 folds, preliminary").
2. FEATURES: allowlist WITHOUT any d30_ column and without the never-seen channel (handles_unseen off everywhere). The r_ columns stay.
3. PER-WINDOW MODELS (all of them, nothing added or removed after seeing the numbers): dense_ae global, dense_ae pooled, pca_node_fusion, maha_node, ecod_control (touchstone), zmax on the r_ columns only, theil_sen_pair_residual (its second chance: the birth transient now falls outside the judgement window thanks to the lead time), null model. Quantile threshold policy as in the grid. Measure: VUS-PR per run, aggregated per fold. Primary protocol P0; P1 and P2 reported as secondary.
4. SEQUENTIAL ARM (the novelty made possible by the long faults): for zmax r_ and for the best dense model (chosen A PRIORI: dense_ae global, for continuity with the history), conformal p-value per window against the clean P0 calibration (pre-injection, disjoint), calibrator e = 0.25 * p^(-0.75), product reset on firing, a-priori thresholds 20 and 40 (Ville). Measures: detections inside the segment, latency from onset, premature alarms, false alarms on the baselines of the honest blocks, plus the capital-reset-at-onset diagnostic. MANDATORY SANITY CHECK: verify and declare the real length of the labelled segments in the new runs (about 30 windows expected, against the 7 of the old ones).
5. STATISTICS: paired comparison per fold against ecod_control, with the TRUE degrees of freedom (2 folds = declare that no significance is possible, only direction and effect size); the final report ALWAYS separates "2-fold preview" from what will be possible at 4.
6. NO KNOBS AFTERWARDS: no threshold, seed, hyperparameter or filter chosen by looking at the results. If something breaks technically, the code is fixed, not the rule.

CONSTANTS OF THE SEQUENTIAL ARM, inherited A PRIORI and verbatim from the accumulation experiment (declared there BEFORE its results, none was chosen again here):
  THRESHOLD_A = 20, THRESHOLD_B = 40 (Ville), K_CAL = 0.25 (e = k * p^(k-1), that is e = 0.25 * p^(-0.75)), numeric cap 1e12, reset on firing, K_GRACE = 2 (cells of nodes in their first 2 windows of observed life are excluded from the score), SPLIT_BASELINE = 52 (in baseline sessions the first 52 windows are calibration, the rest evaluation).
  Per-run calibration ONLY on clean windows disjoint from the evaluation: the pre session for the corr runs, the first 52 windows for the baselines. Latency = (window of the first alarm inside the segment - onset window) * 10 s.

=====================================================================
7. ANCHORED ARM, added and FROZEN BEFORE the data of block 20 existed.
=====================================================================

WHEN. Block 20 (fourth independent fold, last of the simulation campaign) is recording while this rule is written and lands in about two hours. Everything below is therefore fixed BEFORE a single number of block 20 can be seen: none of these choices can have been made by looking at the result it has to judge. This is the last addition allowed to the measurement.

WHY. The two-fold preview showed that the frozen sequential arm detects little (dense 8 runs out of 20, zmax 2 out of 20) for a measured cause: the long clean prefix (70-85 windows before the onset) brings the e-process capital to about 1e-23 at the onset, while the evidence INSIDE the segment is huge (median gain 1e13-1e19, which alone would suffice in 19 runs out of 20). It is not a signal problem, it is a capital accounting problem. On L3 the same problem was tackled with anchoring: each series is compared with its own first windows of life instead of with a historical snapshot, and the calibration is by ranks among peers.

THE RULE, in five points, and it is the contract:

  7.1 The anchored arm RUNS ALONGSIDE the frozen arm, it does not replace it: both run in the same execution and are reported side by side. The CSVs of the frozen arm stay BYTE IDENTICAL (mandatory check with hashes), and the anchored arm runs after they have been written.
  7.2 The mechanism is transplanted from L3 WITHOUT any new calibration: anchor = median of the scores of the first MEM_DELTA windows of life of the series, series below MIN_DELTA not judgeable, rank among peers at the same instant, calibrator e = k * p^(k-1). The constants are IMPORTED from ros2_anomaly/pipeline/evaluate_slow_drift.py, not copied: MEM_DELTA = 12, MIN_DELTA = 4, k = 0.25 (default of accumulate_p, which is also the accumulation function used here) and the minimum of 5 peers to form a rank (evaluate_slow_drift, "if n < 5: continue").
  7.3 The thresholds stay the a-priori Ville ones already in use: THRESHOLD_A = 20 and THRESHOLD_B = 40 TIMES the number of monitored streams, that is Ville plus Bonferroni on the number of series, which is exactly --threshold-per-series of evaluate_l3.py (there 20 x 72-74 nodes). No new threshold. The frozen arm monitors a single stream and its thresholds 20 and 40 are the same number with n = 1.
  7.4 SCALE FLOOR: none is introduced, and none is tuned on the L2 data. models.py has the floor parameter with the recommended measured values (1e-6 for pure_zeta, 1e-2 for dev_publications), but it concerns the scale of the L3 scores. Here the scale is that of robust_zeta(), already frozen in this file (1.4826*MAD, falling back to the spread and then to 1.0), and the per-cell scores are the SAME ones the frozen arm reduces: touching their scale would violate point 7.1. Declared and not applied.
  7.5 It is forbidden to look at the results and go back to change 7.1-7.4. If the anchored arm does worse than the frozen one it is reported as it is: that is a result too, it would say that the drain was not the dominant cause.

THE NEW CHOICES, that is the points on which L3 gives no value to import. There are four, and they are written here BEFORE measuring:

  (a) WHAT A STREAM IS. In L3 the series is the node because there the model scores one node at a time. Here the two scores are aggregations of CELLS (zmax r_ = maximum of |z| over the r_ cells; dense_ae global = mean of the per-cell reconstruction errors), and the word "series" already has a precise meaning in this code: series_key = node::metric, which is the object whose life presence records. The stream is therefore the series (the cell), and the evaluate_slow_drift comment literally says "Bonferroni on the number of series". The run capital is the maximum over the streams, and the run fires when ANY stream exceeds the threshold: for zmax r_ this is exactly the sequential version of the maximum the frozen arm takes per window. Arithmetic consequence, declared before measuring it: the size of the bag fixes the maximum evidence per window, e_max = k*(n+1)^(1-k), that is about 4.3 for the ~43 r_ cells and about 11.8 for the ~170 dense cells, against about 6.2 for the frozen arm with its ~72 calibration windows.
  (b) NOT JUDGEABLE = NEUTRAL EVIDENCE. A window in which the series is absent, or in its birth grace, or whose anchor is not formed yet (t < MIN_DELTA) carries no evidence: e = 1. It is the convention accumulate_extended() already uses in this file for the frozen arm, and it is what the evaluate_slow_drift comment says ("Until the anchor is formed the node does not take part"). The evaluate_slow_drift code puts -inf in that case, that is it makes the window take part in last place of the rank: the difference is worth at most MIN_DELTA windows of drain per series, that is 4*log10(0.25) = -2.4 decades, and it must be declared because it favours the new arm.
  (c) HOW MANY STREAMS ARE COUNTED. n_streams = the JUDGEABLE series of the run (life >= MIN_DELTA), that is those that can really fire an alarm. Counting also those never judgeable would inflate the threshold for no reason. evaluate_slow_drift counts the distinct nodes of the eval, which there are all judgeable.
  (d) ONE-SIDED, NOT TWO-SIDED. "tied_still" is used and not "tied_still_two_sided" because both scores here are already one-sided (|z| and a squared error: higher = more anomalous), and on one-sided scores the two-sided module is measured WORSE on L3 (evaluate_slow_drift: "On already one-sided scores like pure_zeta the low tail is noise, not signal... measured 3/5 premature runs at 40n"). There the two-sided version served the NLL of the LSTM, which changes sign with the seed. No L2 score has that problem.

WHAT STAYS IDENTICAL between the two arms, so that the comparison really isolates the accounting alone: same sessions, same imputer, same robust normalizer, same alignment to the train columns (no never-seen channel), same birth grace K_GRACE, same SPLIT_BASELINE cut on the baselines, same dense_ae with the same seed, same per-cell scores. Only how the evidence becomes capital changes: conformal p against the historical calibration and a single stream (frozen), against rank p among peers on the deviation from the anchor and one stream per series (anchored).

HISTORICAL REFERENCES for the comparison (measured on the OLD data, 25 runs of blocks 5-9, before this script; they are not targets, they are the term of comparison): honest per-window signal 0.24-0.45; zmax r_ 0.3648; dense_ae global 0.4163; null model 0.1126; long faults 7 windows.

Usage (preview of blocks 15-18):
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m \\
        ros2_anomaly.pipeline.remeasure_broken_correlation --dataset <dataset> \\
        --out <out>

The same command as before still works: --without-arm-anchored is the only new option, and its default (anchored arm on) does not touch any number of the frozen arm. --dataset and --out are required: their old defaults pointed inside the old repository checkout.

Output in <out>/: results_per_run.csv, per_fold.csv, comparison_ecod.csv, historical_comparison.csv, segment_sanity.csv, sequential_per_run.csv, stream_sequential.csv, summary_sequential.csv, SUMMARY.md; with the anchored arm also still_per_run.csv, still_streams.csv, still_summary.csv, arm_comparison.csv.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd

import torch  # noqa: E402
torch.set_num_threads(1)

from ros2_anomaly.config import LEGACY_DATASET_DIR, OLD_CHECKOUT_DIR  # noqa: E402
from ros2_anomaly.evaluation.labeller import parse_time_intervals  # noqa: E402
from ros2_anomaly.evaluation.vus_pr import vus_pr  # noqa: E402
from ros2_anomaly.detectors.broken_correlation.data import (DEFAULT_METRIC_ALLOWLIST, WindowMatrix, build_matrix, impute, load_aggregated)
from ros2_anomaly.detectors.broken_correlation.normalize import RobustNormalizer  # noqa: E402
from ros2_anomaly.detectors.broken_correlation import eval_harness as harness  # noqa: E402

# The constants of the anchored arm are IMPORTED from L3 (rule 7.2): if L3
# changes them one day, this script changes with it instead of lying.
from ros2_anomaly.pipeline.evaluate_slow_drift import MEM_DELTA, MIN_DELTA, accumulate_p  # noqa: E402

# The frozen rules 1-6 as they are written into SUMMARY.md: the same rules as
# the module docstring.
FROZEN_RULES_TEXT = """1. DATA: dataset built with build_dataset --with-blocks-sim; runs
   selected from the manifest with environment=sim, anti_oracle_protocol=true,
   type in {callback_correlation, corr_publish_ratio, corr_cpu_per_message,
   corr_thread_leak, corr_broken_link} (the creep belongs to L3 and is outside
   this measurement). Folds from folds.json (boot_29775649 = blocks 15+16+17,
   boot_29777266 = block 18; the preview declares "2 folds, preliminary").
2. FEATURES: allowlist WITHOUT any d30_ column and without the channel of the
   never-seen series (handles_unseen off everywhere). The r_ columns stay.
3. PER-WINDOW MODELS (all of them, nothing added or removed after seeing the
   numbers): dense_autoencoder global, dense_autoencoder pooled, pca_node_two_stage,
   mahalanobis_node_ledoit_wolf, ecod_simplified (touchstone), zmax on the r_ columns
   only, theil_sen_pair_residual (its second chance: the birth transient now
   falls outside the judgement window thanks to the lead time), null model.
   Quantile threshold policy as in the grid. Measure: VUS-PR per run,
   aggregated per fold. Primary protocol P0; P1 and P2 reported as
   secondary.
4. SEQUENTIAL ARM (the novelty made possible by the long faults): for
   zmax r_ and for the best dense model (chosen A PRIORI: dense_autoencoder
   global, for continuity with the history), conformal p-value per window
   against the clean P0 calibration (pre-injection, disjoint), calibrator
   e = 0.25 * p^(-0.75), product reset on firing, a-priori thresholds 20 and
   40 (Ville). Measures: detections inside the segment, latency from the
   onset, premature alarms, false alarms on the baselines of the honest
   blocks, plus the capital-reset-at-onset diagnostic. MANDATORY SANITY CHECK:
   verify and declare the real length of the labelled segments in the new
   runs (about 30 windows expected, against the 7 of the old ones).
5. STATISTICS: paired comparison per fold against ecod_simplified, with the
   TRUE degrees of freedom (2 folds = declare that no significance is
   possible, only direction and effect size); the final report ALWAYS
   separates "2-fold preview" from what will be possible at 4.
6. NO KNOBS AFTERWARDS: no threshold, seed, hyperparameter or filter chosen
   by looking at the results. If something breaks technically, the code is
   fixed, not the rule.

"""

# ---- rule 1: selection ----
CORR_TYPES = ("callback_correlation", "corr_publish_ratio",
              "corr_cpu_per_message", "corr_thread_leak", "corr_broken_link")

# ---- rule 2: honest allowlist (no d30_, the r_ columns stay) ----
R_COLS = ("r_pub_cb", "r_cpu_cb", "r_p95_mean", "r_std_mean", "r_max_p95",
          "r_ictx_vctx")
ALLOW = tuple(DEFAULT_METRIC_ALLOWLIST) + R_COLS

# ---- rule 3: the closed list of per-window models ----
# (cell_name, registry_name, kwargs); zmax_r is the custom path below.
HARNESS_MODELS = [
    ("zero", "zero", None),
    ("ecod_simplified", "ecod_simplified", None),
    ("mahalanobis_node_ledoit_wolf", "mahalanobis_node_ledoit_wolf", None),
    ("pca_node_two_stage", "pca_node_two_stage", None),
    ("dense_ae_global", "dense_autoencoder", None),
    ("dense_ae_pooled", "dense_autoencoder", {"mode": "pooled"}),
    ("theil_sen_pair_residual", "theil_sen_pair_residual", None),
]
GRID_THRESHOLD = "quantile"
PROTOCOLS = ("P0", "P1", "P2")   # P0 primary, P1 and P2 secondary

# ---- rule 4: a-priori constants of the sequential arm (from esp_a) ----
THRESHOLD_A = 20.0
THRESHOLD_B = 40.0
K_CAL = 0.25
K_GRACE = 2
SPLIT_BASELINE = 52
WINDOW_S = 10.0

# ---- rule 7: constants of the anchored arm ----
# MEM_DELTA (12), MIN_DELTA (4) and accumulate_p come from evaluate_slow_drift (import
# above). MIN_PEERS is the only one without a name there: it is the literal of
# the line "if n < 5: continue" of evaluate_slow_drift.evaluate(), given its name here
# instead of being copied by hand into the loop.
MIN_PEERS = 5
# k of the calibrator: the frozen arm calls it K_CAL (0.25, from esp_a) and L3
# keeps it as the default of accumulate_p. They must be the same number: if one
# of the two changes, this script stops instead of measuring two different
# things under the same name.
_K_L3 = inspect.signature(accumulate_p).parameters["k"].default
if float(_K_L3) != float(K_CAL):
    raise RuntimeError(
        f"inconsistent calibrator k: evaluate_l3.accumulate_p uses {_K_L3}, "
        f"remeasure_l2 uses K_CAL={K_CAL}. Rule 7.2: no new calibration.")

# ---- historical references (old data, for the comparison) ----
HISTORICAL = {"zmax_r": 0.3648, "dense_ae_global": 0.4163, "zero": 0.1126,
              "honest_range": "0,24-0,45", "window_segment_duration": 7}


# =====================================================================
# handles_unseen off EVERYWHERE (rule 2): same wrapping as
# train_all.py --without-unseen, applied both to the harness and to the
# instances built directly here.
# =====================================================================
_real_get_model = harness.get_model


def honest_get_model(name, **kw):
    m = _real_get_model(name, **kw)
    try:
        m.handles_unseen = False
    except AttributeError:
        m.__class__ = type(m.__class__.__name__ + "SenzaUnseen",
                           (m.__class__,), {"handles_unseen": False})
    return m


harness.get_model = honest_get_model


# =====================================================================
# Selection from the manifest and folds from folds.json (rule 1)
# =====================================================================
def select_runs(dataset: Path):
    manifest = json.loads((dataset / "manifest.json").read_text())
    folds = json.loads((dataset / "folds.json").read_text())
    fold_of = {rid: boot for boot, rids in folds.items() for rid in rids}
    sel = []
    for rid, info in manifest["runs"].items():
        if (info.get("machine_class") == "simulation"
                and info.get("anti_oracle_protocol") is True
                and info.get("anomaly_type") in CORR_TYPES):
            if rid not in fold_of:
                raise RuntimeError(f"selected run without a fold: {rid}")
            sel.append({"run_id": rid, "fold": fold_of[rid],
                        "block": rid.split("__")[0],
                        "type": info["anomaly_type"]})
    if not sel:
        raise RuntimeError("no anti-oracle corr run in the manifest")
    return sorted(sel, key=lambda r: r["run_id"])


# =====================================================================
# Functions of the sequential arm: copied FAITHFULLY from the accumulation
# experiment, which in turn follows accumula() of
# ros2_anomaly/pipeline/evaluate_slow_drift.py. No change of semantics.
# =====================================================================
def robust_zeta(z_train: pd.DataFrame):
    X = z_train.to_numpy(dtype=float)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    mad = np.nanmedian(np.abs(X - med), axis=0)
    scale = 1.4826 * np.where(np.isfinite(mad), mad, 0.0)
    spread = np.nanmax(np.abs(X - med), axis=0)
    spread = np.where(np.isfinite(spread), spread, 0.0)
    scale = np.where(scale > 1e-9, scale, np.where(spread > 1e-9, spread, 1.0))
    return med, scale


def z_matrix(z: pd.DataFrame, med, scale):
    Z = (z.to_numpy(dtype=float) - med) / scale
    return np.where(np.isnan(Z), 0.0, Z)


def node_ages(presence: pd.DataFrame, series_meta: pd.DataFrame) -> pd.DataFrame:
    node_of = series_meta["node_name"]
    node_presence = presence.T.groupby(node_of).any().T
    age = node_presence.cumsum(axis=0).where(node_presence, other=np.nan) - 1
    age = age.ffill().fillna(-1)
    return age


def grace_mask(age: pd.DataFrame, presence: pd.DataFrame,
               series_meta: pd.DataFrame) -> np.ndarray:
    node_of = series_meta["node_name"]
    node_presence = presence.T.groupby(node_of).any().T
    young = (age < K_GRACE) & node_presence
    node_cols = young[node_of.to_numpy()]
    node_cols.columns = series_meta.index
    return node_cols.to_numpy(dtype=bool)


def accumulate_extended(scores, judgeable, ecdf_cal, threshold, k: float = K_CAL):
    """Conformal p against the calibration, e = k * p^(k-1), product capped at
    1e12 and reset on firing; windows that are not judgeable: e = 1."""
    scores = np.asarray(scores, dtype=float)
    n = len(ecdf_cal)
    p = 1.0 - np.searchsorted(ecdf_cal, scores, side="left") / (n + 1.0)
    p = np.clip(p, 1.0 / (n + 1.0), 1.0)
    e = k * p ** (k - 1.0)
    e = np.where(judgeable, e, 1.0)
    p_out = np.where(judgeable, p, np.nan)
    capital = np.zeros(len(scores), dtype=float)
    alarm = np.zeros(len(scores), dtype=int)
    cap = 1.0
    for i, ev in enumerate(e):
        cap = min(cap * float(ev), 1e12)
        capital[i] = cap
        if cap >= threshold:
            alarm[i] = 1
            cap = 1.0
    return p_out, e, capital, alarm


def load_session(path, allow=ALLOW):
    return build_matrix(load_aggregated(path, allow))


def prepare_train_test(m_train: WindowMatrix, m_test: WindowMatrix):
    """The handles_unseen=False path of the harness: impute with the train
    medians, robust normalizer, test realigned to the train columns.

    DECLARED DIVERGENCE: here the normalizer is fitted on the
    matrix BEFORE imputation, the harness (eval_harness.py:257) still after.
    Estimating median and IQR on cells filled with the median shrinks the IQR
    in proportion to the missing cells and inflates the z scores."""
    train_medians = m_train.values.median()
    m_train_imp, _ = impute(m_train, train_medians)
    norm = RobustNormalizer().fit(m_train.values)
    z_train = norm.transform(m_train_imp.values)
    train_cols = list(m_train.values.columns)
    m_aligned = WindowMatrix(
        values=m_test.values.reindex(columns=train_cols),
        presence=m_test.presence.reindex(columns=train_cols, fill_value=False),
        series_meta=m_train.series_meta.copy(),
    )
    m_test_imp, _ = impute(m_aligned, train_medians)
    z_test = norm.transform(m_test_imp.values)
    return z_train, z_test, m_aligned


def zmax_scores(z_train, z_test, m_train, m_test_al):
    """max |z| over the r_* columns only, calibration median/MAD, with the
    K_GRACE birth grace on the cells of newly born nodes."""
    meta = m_train.series_meta
    keep = np.asarray([m in R_COLS for m in meta["metric"].astype(str)])
    med, scale = robust_zeta(z_train)
    Ztr = np.abs(z_matrix(z_train, med, scale))[:, keep]
    Zte = np.abs(z_matrix(z_test, med, scale))[:, keep]
    mask_tr = grace_mask(node_ages(m_train.presence, meta),
                         m_train.presence, meta)[:, keep]
    mask_te = grace_mask(node_ages(m_test_al.presence, meta),
                         m_test_al.presence, meta)[:, keep]
    Ztr = np.where(mask_tr, 0.0, Ztr)
    Zte = np.where(mask_te, 0.0, Zte)
    judg_tr = ~mask_tr.all(axis=1) if Ztr.shape[1] else np.zeros(len(Ztr), bool)
    judg_te = ~mask_te.all(axis=1) if Zte.shape[1] else np.zeros(len(Zte), bool)
    return Ztr.max(axis=1), judg_tr, Zte.max(axis=1), judg_te


def dense_scores(z_train, z_test, m_train, m_test_al):
    """dense_ae global (default seed, like the grid): mean of the per-cell
    squared reconstruction errors, cells in grace excluded."""
    meta = m_train.series_meta
    mod = honest_get_model("dense_autoencoder")
    Xtr = z_train.to_numpy(dtype=float)
    Xte = z_test.to_numpy(dtype=float)
    mod.fit(Xtr, meta)
    _, cells_tr, _ = mod._forward_errors(Xtr)
    _, cells_te, _ = mod._forward_errors(Xte)
    mask_tr = grace_mask(node_ages(m_train.presence, meta),
                         m_train.presence, meta)
    mask_te = grace_mask(node_ages(m_test_al.presence, meta),
                         m_test_al.presence, meta)

    def masked_mean(cells, mask):
        w = (~mask).astype(float)
        num = (cells * w).sum(axis=1)
        den = w.sum(axis=1)
        judg = den > 0
        return np.where(judg, num / np.maximum(den, 1.0), 0.0), judg

    s_tr, g_tr = masked_mean(cells_tr, mask_tr)
    s_te, g_te = masked_mean(cells_te, mask_te)
    return s_tr, g_tr, s_te, g_te


def md_table(df: pd.DataFrame, index: bool = False) -> str:
    """Markdown table without depending on tabulate."""
    d = df.reset_index() if index else df
    d = d.astype(object).where(pd.notna(d), "")
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |",
             "| " + " | ".join("---" for _ in cols) + " |"]
    for _, r in d.iterrows():
        lines.append("| " + " | ".join(str(v) for v in r) + " |")
    return "\n".join(lines)


def labels(meta: dict, wid: np.ndarray) -> np.ndarray:
    y = np.zeros(len(wid), dtype=int)
    rng = meta.get("anomaly", {}).get("time_range_seconds")
    if rng:
        for a, b in parse_time_intervals(str(rng), window_size_s=WINDOW_S):
            y[(wid >= a) & (wid <= b)] = 1
    return y


def judge(run_id, fold, kind, variant, wid, y_true, s_te, judg, ecdf,
          stream_rows, run_rows, n_cal):
    """Accumulates for the two a-priori thresholds and fills the CSV rows
    (same semantics as the judge of the accumulation experiment)."""
    onset = int(wid[y_true == 1][0]) if y_true.sum() else -1
    end = int(wid[y_true == 1][-1]) if y_true.sum() else -1
    vus = vus_pr(np.asarray(s_te, dtype=float), y_true) if y_true.sum() else np.nan
    out = {}
    for threshold, tag in ((THRESHOLD_A, "s20"), (THRESHOLD_B, "s40")):
        p, e, cap, alarms = accumulate_extended(s_te, judg, ecdf, threshold)
        out[tag] = (p, e, cap, alarms)
        w_all = wid[alarms == 1]
        premature = [int(w) for w in w_all if onset >= 0 and w < onset]
        in_seg = [int(w) for w in w_all if onset >= 0 and onset <= w <= end]
        after = [int(w) for w in w_all if onset >= 0 and w > end]
        false_alarms = [int(w) for w in w_all] if onset < 0 else []
        detected = int(len(in_seg) > 0)
        latency = (in_seg[0] - onset) * WINDOW_S if in_seg else np.nan
        pre_onset = cap[:np.searchsorted(wid, onset)] if onset >= 0 else cap
        if onset >= 0:
            e_seg = e[(wid >= onset) & (wid <= end)]
            gain = float(np.prod(e_seg))
            gain_max = float(np.max(np.cumprod(e_seg)))
            cap_onset = float(pre_onset[-1]) if len(pre_onset) else 1.0
        else:
            gain, gain_max, cap_onset = np.nan, np.nan, np.nan
        run_rows.append(dict(
            run_id=run_id, fold=fold, type=kind, variant=variant,
            threshold=int(threshold), n_cal=n_cal, n_test_windows=len(wid),
            n_segment_windows=int(y_true.sum()),
            window_onset=onset, window_end=end,
            vus_pr_window=round(float(vus), 4) if np.isfinite(vus) else "",
            detected=detected if onset >= 0 else "",
            latency_s=latency if np.isfinite(latency) else "",
            total_alarms=int(alarms.sum()),
            premature_alarms=len(premature),
            alarms_in_segment=len(in_seg),
            alarms_after_segment=len(after),
            baseline_false_alarms=len(false_alarms) if onset < 0 else "",
            capital_max_pre_onset=float(pre_onset.max()) if len(pre_onset) else np.nan,
            capital_onset=cap_onset,
            segment_gain=gain,
            gain_max_segment=gain_max,
            capital_max=float(cap.max()),
            alarm_windows=json.dumps([int(w) for w in w_all]),
        ))
    p20, e20, cap20, all20 = out["s20"]
    _, _, cap40, all40 = out["s40"]
    for i in range(len(wid)):
        stream_rows.append(dict(
            run_id=run_id, type=kind, variant=variant,
            window=int(wid[i]), y_true=int(y_true[i]),
            score=float(s_te[i]), judgeable=int(judg[i]),
            p_value=round(float(p20[i]), 6) if np.isfinite(p20[i]) else "",
            e_value=round(float(e20[i]), 6),
            capital_s20=float(cap20[i]), alarm_s20=int(all20[i]),
            capital_s40=float(cap40[i]), alarm_s40=int(all40[i]),
        ))


# =====================================================================
# ANCHORED ARM (rule 7). Everything below is additive: it does not touch
# any function of the frozen arm, and in main it runs AFTER the CSVs of the
# frozen arm have been written.
# =====================================================================
def zmax_cells(z_train, z_test, m_train, m_test_al):
    """The same |z| cells on the r_ columns that zmax_scores reduces with a max.

    Same calibration median/MAD (robust_zeta), same birth grace: the only
    difference is that here there is NO reduction, because every cell is a
    stream. Returns (S, alive, names): S = scores per window and cell,
    alive = the cell is observed and out of its grace.
    """
    meta = m_train.series_meta
    keep = np.asarray([m in R_COLS for m in meta["metric"].astype(str)])
    med, scale = robust_zeta(z_train)
    S = np.abs(z_matrix(z_test, med, scale))[:, keep]
    mask_te = grace_mask(node_ages(m_test_al.presence, meta),
                         m_test_al.presence, meta)[:, keep]
    pres = m_test_al.presence.to_numpy(dtype=bool)[:, keep]
    names = [str(c) for c in np.asarray(meta.index)[keep]]
    return S, pres & ~mask_te, names


def dense_cells(z_train, z_test, m_train, m_test_al):
    """The same error cells that dense_scores reduces with a mean.

    Same model, same seed (dense_ae seed 0, torch.manual_seed inside fit),
    same grace: the only change is that the mean over the cells is not
    taken, because every cell is a stream.
    """
    meta = m_train.series_meta
    mod = honest_get_model("dense_autoencoder")
    mod.fit(z_train.to_numpy(dtype=float), meta)
    _, S, _ = mod._forward_errors(z_test.to_numpy(dtype=float))
    mask_te = grace_mask(node_ages(m_test_al.presence, meta),
                         m_test_al.presence, meta)
    pres = m_test_al.presence.to_numpy(dtype=bool)
    return np.asarray(S, dtype=float), pres & ~mask_te, [str(c) for c in meta.index]


def p_anchor_among_peers(S, alive):
    """Faithful transplant of evaluate_slow_drift "tied_still" (lines ~268-322).

    For each stream: anchor = median of the scores of the first MEM_DELTA
    windows of LIFE, deviation = score - anchor, and while the anchor is not
    formed (t < MIN_DELTA) or the life is too short (< MIN_DELTA) the stream
    does not take part. Then, instant by instant, MEAN descending rank among
    the peers present and p = rank/(n+1); below MIN_PEERS peers no rank is
    formed.

    Returns (p, judg, anchors): p is nan where not judgeable.
    """
    n_win, n_streams = S.shape
    delta = np.zeros(S.shape, dtype=float)
    judg = np.zeros(S.shape, dtype=bool)
    anchors = np.full(n_streams, np.nan)
    for j in range(n_streams):
        idx = np.flatnonzero(alive[:, j])
        if len(idx) < MIN_DELTA:
            continue                      # series not judgeable (rule 7.2)
        anchors[j] = float(np.median(S[idx[:MEM_DELTA], j]))
        alive_late = idx[MIN_DELTA:]
        delta[alive_late, j] = S[alive_late, j] - anchors[j]
        judg[alive_late, j] = True
    p = np.full(S.shape, np.nan)
    for i in range(n_win):
        col = np.flatnonzero(judg[i])
        n = len(col)
        if n < MIN_PEERS:
            judg[i, :] = False
            continue
        v = delta[i, col]
        # MEAN rank over ties, as in evaluate_slow_drift: without it, a constant score
        # would get different ranks only because of the column order
        o = (-v).argsort()
        gr = np.empty(n, dtype=float)
        i0 = 0
        while i0 < n:
            i1 = i0
            while i1 + 1 < n and v[o[i1 + 1]] == v[o[i0]]:
                i1 += 1
            gr[o[i0:i1 + 1]] = (i0 + i1) / 2.0 + 1.0
            i0 = i1 + 1
        p[i, col] = gr / (n + 1.0)
    return p, judg, anchors


def accumulate_anchored(p, judg, threshold):
    """Per-stream accumulation with accumulate_p() of evaluate_slow_drift, unchanged.

    Windows that are not judgeable count as e = 1 (rule 7.2, choice (b)):
    accumulate_p sees only the judgeable subsequence and the capital is carried
    over the other windows as it was, reset after a firing.
    """
    cap = np.zeros(p.shape, dtype=float)
    alarms = np.zeros(p.shape, dtype=int)
    for j in range(p.shape[1]):
        idx = np.flatnonzero(judg[:, j])
        if not len(idx):
            continue
        sub = accumulate_p(p[idx, j], threshold=threshold)
        current = 1.0
        t = 0
        for i in range(p.shape[0]):
            if judg[i, j]:
                cap[i, j] = sub[t]
                if sub[t] >= threshold:
                    alarms[i, j] = 1
                    current = 1.0
                else:
                    current = sub[t]
                t += 1
            else:
                cap[i, j] = current
    return cap, alarms


def judge_anchored(run_id, fold, kind, variant, wid, y_true, S, alive,
                   names, stream_rows, run_rows):
    """Same columns as judge(), same two a-priori thresholds, but multiplied
    by the number of monitored streams (rule 7.3) and with the run capital
    defined as the maximum over the streams."""
    p, judg, _ = p_anchor_among_peers(S, alive)
    e = np.where(judg, K_CAL * np.clip(np.nan_to_num(p, nan=1.0), 1e-12, 1.0)
                 ** (K_CAL - 1.0), 1.0)
    judgeable = judg.any(axis=0)
    n_streams = int(judgeable.sum())
    onset = int(wid[y_true == 1][0]) if y_true.sum() else -1
    end = int(wid[y_true == 1][-1]) if y_true.sum() else -1
    i_onset = int(np.searchsorted(wid, onset)) if onset >= 0 else len(wid)
    inside = ((wid >= onset) & (wid <= end)) if onset >= 0 else np.zeros(len(wid), bool)
    out = {}
    for base_threshold, tag in ((THRESHOLD_A, "s20"), (THRESHOLD_B, "s40")):
        sg = float(base_threshold) * max(n_streams, 1)
        cap, alarms = accumulate_anchored(p, judg, sg)
        out[tag] = (cap, alarms)
        cap_run = cap.max(axis=1) if n_streams else np.zeros(len(wid))
        fires = alarms.any(axis=1)
        w_all = wid[fires]
        premature = [int(w) for w in w_all if onset >= 0 and w < onset]
        in_seg = [int(w) for w in w_all if onset >= 0 and onset <= w <= end]
        after = [int(w) for w in w_all if onset >= 0 and w > end]
        false_alarms = [int(w) for w in w_all] if onset < 0 else []
        latency = (in_seg[0] - onset) * WINDOW_S if in_seg else np.nan
        pre_onset = cap_run[:i_onset] if onset >= 0 else cap_run
        if onset >= 0 and inside.any():
            e_seg = e[inside, :]
            stream_gain = np.prod(e_seg, axis=0)
            gain = float(np.max(stream_gain)) if n_streams else np.nan
            gain_max = float(np.max(np.cumprod(e_seg, axis=0))) if n_streams else np.nan
            cap_onset = float(pre_onset[-1]) if len(pre_onset) else 1.0
        else:
            gain, gain_max, cap_onset = np.nan, np.nan, np.nan
        # the run capital is a maximum over n_streams, so it is an order
        # statistic and not the counterpart of the single-stream capital of
        # the frozen arm: the median over the streams is reported too, which
        # is the drain of the typical stream
        cap_med_onset = (float(np.median(cap[i_onset - 1, judgeable]))
                         if onset >= 0 and i_onset > 0 and n_streams else np.nan)
        j_top = int(np.argmax(cap.max(axis=0))) if n_streams else -1
        run_rows.append(dict(
            run_id=run_id, fold=fold, type=kind, variant=variant,
            threshold=int(base_threshold), n_streams=n_streams,
            effective_threshold=sg, n_test_windows=len(wid),
            n_segment_windows=int(y_true.sum()),
            window_onset=onset, window_end=end,
            vus_pr_capital=(round(float(vus_pr(cap_run, y_true)), 4)
                             if y_true.sum() else ""),
            detected=int(len(in_seg) > 0) if onset >= 0 else "",
            latency_s=latency if np.isfinite(latency) else "",
            total_alarms=int(fires.sum()),
            premature_alarms=len(premature),
            alarms_in_segment=len(in_seg),
            alarms_after_segment=len(after),
            baseline_false_alarms=len(false_alarms) if onset < 0 else "",
            streams_with_alarm=int((alarms.sum(axis=0) > 0).sum()),
            capital_max_pre_onset=float(pre_onset.max()) if len(pre_onset) else np.nan,
            capital_onset=cap_onset,
            stream_median_onset_capital=cap_med_onset,
            capital_onset_over_threshold=cap_onset / sg if np.isfinite(cap_onset) else np.nan,
            segment_gain=gain,
            gain_max_segment=gain_max,
            capital_max=float(cap_run.max()) if len(cap_run) else np.nan,
            stream_capital_max=names[j_top] if j_top >= 0 else "",
            alarm_windows=json.dumps([int(w) for w in w_all]),
        ))
    cap20, all20 = out["s20"]
    cap40, all40 = out["s40"]
    n_peers = judg.sum(axis=1)
    for i in range(len(wid)):
        stream_rows.append(dict(
            run_id=run_id, type=kind, variant=variant,
            window=int(wid[i]), y_true=int(y_true[i]),
            n_judgeable_streams=int(n_peers[i]),
            p_min=(round(float(np.nanmin(p[i])), 6) if n_peers[i] else ""),
            e_max=round(float(e[i].max()), 6),
            capital_max_s20=float(cap20[i].max()) if n_streams else 0.0,
            alarm_s20=int(all20[i].any()),
            capital_max_s40=float(cap40[i].max()) if n_streams else 0.0,
            alarm_s40=int(all40[i].any()),
        ))
    return n_streams


def summarize_anchored(anc: pd.DataFrame) -> pd.DataFrame:
    """Same columns as summary_sequential.csv, plus n_streams and threshold."""
    rows = []
    for (variant, threshold), g in anc.groupby(["variant", "threshold"]):
        c = g[g.type == "corr"]
        b = g[g.type == "baseline"]
        lat = pd.to_numeric(c["latency_s"], errors="coerce")
        eff_thresholds = pd.to_numeric(c["effective_threshold"])
        rows.append(dict(
            variant=variant, threshold=threshold,
            n_median_streams=int(pd.to_numeric(c["n_streams"]).median()),
            median_effective_threshold=float(eff_thresholds.median()),
            detected=int(pd.to_numeric(c["detected"]).sum()), out_of=len(c),
            mean_latency_s=round(float(lat.mean()), 1) if lat.notna().any() else "",
            median_latency_s=round(float(lat.median()), 1) if lat.notna().any() else "",
            run_with_premature=int((c["premature_alarms"] > 0).sum()),
            total_premature=int(c["premature_alarms"].sum()),
            baseline_with_false_alarms=int((pd.to_numeric(b["baseline_false_alarms"]) > 0).sum()) if len(b) else 0,
            baseline_total_false_alarms=int(pd.to_numeric(b["baseline_false_alarms"]).sum()) if len(b) else 0,
            n_baseline=len(b),
            vus_pr_mean_capital=round(
                float(pd.to_numeric(c["vus_pr_capital"]).mean()), 4),
            median_onset_capital=float(
                pd.to_numeric(c["capital_onset"]).median()),
            typical_stream_onset_capital=float(
                pd.to_numeric(c["stream_median_onset_capital"]).median()),
            capital_onset_over_median_threshold=float(
                pd.to_numeric(c["capital_onset_over_threshold"]).median()),
            gain_max_median_segment=round(
                float(pd.to_numeric(c["gain_max_segment"]).median()), 3),
            run_with_gain_seg_ge_threshold=int(
                (pd.to_numeric(c["gain_max_segment"]) >= eff_thresholds).sum()),
        ))
    return pd.DataFrame(rows)


def compare_arms(seq: pd.DataFrame, anc: pd.DataFrame) -> pd.DataFrame:
    """The side-by-side table: same rows (variant, threshold), the columns of
    the frozen arm and those of the anchored arm next to each other.

    capital_onset_on_threshold is the only column computed here and not in the
    two summaries: it is needed because the two thresholds are different
    numbers (20 against 20 x n_streams) and the two capitals would not be
    comparable in absolute terms.
    """
    rows = []
    for (variant, threshold), gs in seq.groupby(["variant", "threshold"]):
        ga = anc[(anc.variant == variant) & (anc.threshold == threshold)]
        cs, bs = gs[gs.type == "corr"], gs[gs.type == "baseline"]
        ca, ba = ga[ga.type == "corr"], ga[ga.type == "baseline"]
        lat_s = pd.to_numeric(cs["latency_s"], errors="coerce")
        lat_a = pd.to_numeric(ca["latency_s"], errors="coerce")
        cap_s = pd.to_numeric(cs["capital_onset"]) / float(threshold)
        cap_a = pd.to_numeric(ca["capital_onset_over_threshold"])
        rows.append(dict(
            variant=variant, base_threshold=threshold,
            frozen_streams=1,
            anchored_streams=int(pd.to_numeric(ca["n_streams"]).median()) if len(ca) else 0,
            frozen_detected=f"{int(pd.to_numeric(cs['detected']).sum())}/{len(cs)}",
            anchored_detected=f"{int(pd.to_numeric(ca['detected']).sum())}/{len(ca)}",
            median_latency_s_frozen=round(float(lat_s.median()), 1) if lat_s.notna().any() else "",
            median_latency_s_anchored=round(float(lat_a.median()), 1) if lat_a.notna().any() else "",
            run_with_frozen_premature=int((cs["premature_alarms"] > 0).sum()),
            run_with_premature_anchored=int((ca["premature_alarms"] > 0).sum()),
            baseline_with_frozen_false_alarms=int((pd.to_numeric(bs["baseline_false_alarms"]) > 0).sum()) if len(bs) else 0,
            baseline_with_false_alarms_anchored=int((pd.to_numeric(ba["baseline_false_alarms"]) > 0).sum()) if len(ba) else 0,
            frozen_total_false_alarms=int(pd.to_numeric(bs["baseline_false_alarms"]).sum()) if len(bs) else 0,
            anchored_total_false_alarms=int(pd.to_numeric(ba["baseline_false_alarms"]).sum()) if len(ba) else 0,
            frozen_median_onset_capital=float(pd.to_numeric(cs["capital_onset"]).median()),
            anchored_median_onset_capital=float(pd.to_numeric(ca["capital_onset"]).median()),
            anchored_typical_stream_onset_capital=float(
                pd.to_numeric(ca["stream_median_onset_capital"]).median()),
            cap_onset_over_frozen_threshold=float(cap_s.median()),
            cap_onset_over_threshold_anchored=float(cap_a.median()),
        ))
    return pd.DataFrame(rows)


# =====================================================================
# main
# =====================================================================
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, default=LEGACY_DATASET_DIR,
                    help="dataset built by build_dataset")
    ap.add_argument("--out", type=Path,
                    default=OLD_CHECKOUT_DIR / "doc/no_commit/prove_20260812/remeasure_preview",
                    help="output folder")
    ap.add_argument("--without-arm-anchored", action="store_true",
                    help="turns off the anchored arm of rule 7. The default "
                         "(on) is additive: the CSVs of the frozen arm are "
                         "the same bytes with and without it.")
    args = ap.parse_args(argv)
    dataset = args.dataset.expanduser().resolve()
    out = args.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    sel = select_runs(dataset)
    fold_list = sorted({r["fold"] for r in sel})
    n_fold = len(fold_list)
    status = ("anteprima 2 fold, preliminare" if n_fold == 2
              else f"{n_fold} fold")
    print(f"== L2 remeasurement: {len(sel)} anti-oracle corr runs, "
          f"{n_fold} folds ({status})")
    for f in fold_list:
        bl = sorted({r['block'] for r in sel if r['fold'] == f})
        print(f"   {f}: {', '.join(bl)}")

    # ---------- MANDATORY SANITY CHECK (rule 4): segment lengths ----
    sanity_rows = []
    for r in sel:
        meta = json.loads((dataset / "P0" / r["run_id"] / "meta.json").read_text())
        dfw = pd.read_csv(dataset / meta["input_session"] / "aggregated_000.csv",
                          usecols=["window_id"])
        wid = np.asarray(sorted(dfw["window_id"].unique()), dtype=int)
        y = labels(meta, wid)
        sanity_rows.append(dict(run_id=r["run_id"], fold=r["fold"],
                                type=r["type"], n_test_windows=len(wid),
                                n_segment_windows=int(y.sum())))
    san = pd.DataFrame(sanity_rows)
    san.to_csv(out / "segment_sanity.csv", index=False)
    print(f"== segment sanity check: min {san.n_segment_windows.min()}, "
          f"median {san.n_segment_windows.median():.0f}, "
          f"max {san.n_segment_windows.max()} windows "
          f"(old data history: {HISTORICAL['window_segment_duration']}) "
          f"[{time.time()-t0:.0f}s]")

    # ---------- per-window bench (rule 3) ----------
    rows = []
    for proto in PROTOCOLS:
        for r in sel:
            run_dir = dataset / proto / r["run_id"]
            if not (run_dir / "meta.json").is_file():
                rows.append(dict(protocol=proto, model="", fold=r["fold"],
                                 run_id=r["run_id"], error="meta.json missing"))
                continue
            # registry models, through the harness (quantile as in the grid)
            for cell, name, kw in HARNESS_MODELS:
                try:
                    res = harness.evaluate_run(
                        run_dir, name, model_kwargs=kw,
                        threshold=GRID_THRESHOLD, repo_root=dataset,
                        metric_allowlist=ALLOW)
                    rows.append(dict(
                        protocol=proto, model=cell, fold=r["fold"],
                        run_id=r["run_id"], type=r["type"],
                        vus_pr=round(float(res["vus_pr"]), 4),
                        pa_f1=round(float(res.get("pa_f1", np.nan)), 4),
                        fpr=round(float(res.get("fpr", np.nan)), 4),
                        n_test_windows=len(res["window_ids"]),
                        n_segment_windows=int(res["y_true"].sum()),
                        error=""))
                except Exception as exc:  # noqa: BLE001
                    rows.append(dict(protocol=proto, model=cell,
                                     fold=r["fold"], run_id=r["run_id"],
                                     type=r["type"], error=f"{type(exc).__name__}: {exc}"))
            # zmax on the r_ columns only (custom path, esp_a convention)
            try:
                meta = json.loads((run_dir / "meta.json").read_text())
                m_tr = load_session(dataset / meta["baseline_session"])
                m_te = load_session(dataset / meta["input_session"])
                z_tr, z_te, m_al = prepare_train_test(m_tr, m_te)
                _, _, s_te, _ = zmax_scores(z_tr, z_te, m_tr, m_al)
                wid = np.asarray(z_te.index, dtype=int)
                y = labels(meta, wid)
                v = vus_pr(np.asarray(s_te, dtype=float), y) if y.sum() else np.nan
                rows.append(dict(
                    protocol=proto, model="zmax_r", fold=r["fold"],
                    run_id=r["run_id"], type=r["type"],
                    vus_pr=round(float(v), 4), pa_f1=np.nan, fpr=np.nan,
                    n_test_windows=len(wid),
                    n_segment_windows=int(y.sum()), error=""))
            except Exception as exc:  # noqa: BLE001
                rows.append(dict(protocol=proto, model="zmax_r",
                                 fold=r["fold"], run_id=r["run_id"],
                                 type=r["type"], error=f"{type(exc).__name__}: {exc}"))
        print(f"== {proto} done [{time.time()-t0:.0f}s]", flush=True)

    perrun = pd.DataFrame(rows)
    perrun.to_csv(out / "results_per_run.csv", index=False)
    ok = perrun[perrun["error"] == ""].copy()

    per_fold = (ok.groupby(["protocol", "model", "fold"])["vus_pr"]
                  .agg(["mean", "count"]).round(4).reset_index()
                  .rename(columns={"mean": "vus_pr", "count": "n_run"}))
    per_fold.to_csv(out / "per_fold.csv", index=False)

    # ---------- statistics (rule 5): paired per fold vs ecod_control --
    conf_rows = []
    p0 = per_fold[per_fold.protocol == "P0"]
    piv = p0.pivot_table(index="fold", columns="model", values="vus_pr")
    for m in piv.columns:
        if m == "ecod_simplified" or "ecod_simplified" not in piv.columns:
            continue
        d = (piv[m] - piv["ecod_simplified"]).dropna()
        conf_rows.append(dict(
            model=m, n_fold=len(d),
            vus_mean_fold=round(float(piv[m].mean()), 4),
            vus_ecod_mean_fold=round(float(piv["ecod_simplified"].mean()), 4),
            mean_difference=round(float(d.mean()), 4),
            differences_per_fold=json.dumps({k: round(float(v), 4)
                                            for k, v in d.items()}),
            same_direction_on_all_folds=bool((d > 0).all() or (d < 0).all()),
            note=("2 folds: no significance possible, only "
                  "direction and effect size" if len(d) == 2
                  else f"{len(d)} fold"),
        ))
    conf = pd.DataFrame(conf_rows)
    conf.to_csv(out / "comparison_ecod.csv", index=False)

    # ---------- historical comparison, old against new ----------
    fold_means = (p0.groupby("model")["vus_pr"].mean().round(4))
    hist_rows = []
    for m in fold_means.index:
        hist_rows.append(dict(
            model=m, vus_pr_new_mean_fold=float(fold_means[m]),
            vus_pr_historical=HISTORICAL.get(m, np.nan),
            honest_historical_range=HISTORICAL["honest_range"],
            median_new_segment=int(san.n_segment_windows.median()),
            historical_segment=HISTORICAL["window_segment_duration"]))
    pd.DataFrame(hist_rows).to_csv(out / "historical_comparison.csv", index=False)

    # ---------- sequential arm (rule 4), P0 ----------
    stream_rows, seq_rows = [], []
    print("== sequential arm: zmax_r and dense_ae_global, P0")
    for r in sel:
        meta = json.loads((dataset / "P0" / r["run_id"] / "meta.json").read_text())
        m_tr = load_session(dataset / meta["baseline_session"])
        m_te = load_session(dataset / meta["input_session"])
        z_tr, z_te, m_al = prepare_train_test(m_tr, m_te)
        wid = np.asarray(z_te.index, dtype=int)
        y = labels(meta, wid)
        for variant, fn in (("zmax_r", zmax_scores),
                            ("dense_ae_global", dense_scores)):
            s_tr, g_tr, s_te, g_te = fn(z_tr, z_te, m_tr, m_al)
            ecdf = np.sort(np.asarray(s_tr, dtype=float)[g_tr])
            judge(r["run_id"], r["fold"], "corr", variant, wid, y,
                  s_te, g_te, ecdf, stream_rows, seq_rows,
                  n_cal=int(g_tr.sum()))
        print(f"  {r['run_id']} [{time.time()-t0:.0f}s]", flush=True)

    # false alarms on the baselines of the honest blocks (those of the selected runs)
    blocks = sorted({r["block"] for r in sel})
    for b in blocks:
        ses = dataset / "sessions" / f"{b}__baseline"
        if not ses.is_dir():
            print(f"  WARNING: baseline missing for {b}, skipping")
            continue
        fold_b = next(r["fold"] for r in sel if r["block"] == b)
        df = load_aggregated(ses, ALLOW)
        m_full = build_matrix(df)
        wids = np.asarray(sorted(m_full.values.index), dtype=int)
        w_split = wids[SPLIT_BASELINE]
        m_tr = build_matrix(df[df["window_id"] < w_split])
        m_te = build_matrix(df[df["window_id"] >= w_split])
        z_tr, z_te, m_al = prepare_train_test(m_tr, m_te)
        pres_full_al = m_full.presence.reindex(
            columns=list(m_tr.values.columns), fill_value=False)
        m_al = WindowMatrix(values=m_al.values,
                            presence=pres_full_al.loc[m_al.values.index],
                            series_meta=m_al.series_meta)
        wid = np.asarray(z_te.index, dtype=int)
        y = np.zeros(len(wid), dtype=int)
        for variant, fn in (("zmax_r", zmax_scores),
                            ("dense_ae_global", dense_scores)):
            s_tr, g_tr, s_te, g_te = fn(z_tr, z_te, m_tr, m_al)
            ecdf = np.sort(np.asarray(s_tr, dtype=float)[g_tr])
            judge(f"{b}__baseline", fold_b, "baseline", variant, wid, y,
                  s_te, g_te, ecdf, stream_rows, seq_rows,
                  n_cal=int(g_tr.sum()))
        print(f"  {b}__baseline [{time.time()-t0:.0f}s]", flush=True)

    streams = pd.DataFrame(stream_rows)
    streams.to_csv(out / "stream_sequential.csv", index=False)
    seq = pd.DataFrame(seq_rows)
    seq.to_csv(out / "sequential_per_run.csv", index=False)

    summary_rows = []
    for (variant, threshold), g in seq.groupby(["variant", "threshold"]):
        c = g[g.type == "corr"]
        b = g[g.type == "baseline"]
        lat = pd.to_numeric(c["latency_s"], errors="coerce")
        summary_rows.append(dict(
            variant=variant, threshold=threshold,
            detected=int(pd.to_numeric(c["detected"]).sum()), out_of=len(c),
            mean_latency_s=round(float(lat.mean()), 1) if lat.notna().any() else "",
            median_latency_s=round(float(lat.median()), 1) if lat.notna().any() else "",
            run_with_premature=int((c["premature_alarms"] > 0).sum()),
            total_premature=int(c["premature_alarms"].sum()),
            baseline_with_false_alarms=int((pd.to_numeric(b["baseline_false_alarms"]) > 0).sum()) if len(b) else 0,
            baseline_total_false_alarms=int(pd.to_numeric(b["baseline_false_alarms"]).sum()) if len(b) else 0,
            n_baseline=len(b),
            vus_pr_mean_window=round(
                float(pd.to_numeric(c["vus_pr_window"]).mean()), 4),
            median_onset_capital=float(
                pd.to_numeric(c["capital_onset"]).median()),
            gain_max_median_segment=round(
                float(pd.to_numeric(c["gain_max_segment"]).median()), 3),
            # capital-reset-at-onset diagnostic (same column as esp_a): runs
            # whose maximum gain INSIDE the segment would exceed the
            # threshold if the capital started from 1 at the onset
            run_with_gain_seg_ge_threshold=int(
                (pd.to_numeric(c["gain_max_segment"]) >= threshold).sum()),
        ))
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out / "summary_sequential.csv", index=False)

    # ---------- anchored arm (rule 7), P0 ----------
    # It runs AFTER the CSVs of the frozen arm are on disk (rule 7.1) and
    # reloads the sessions from scratch: no row of the frozen arm is
    # touched, not even to pass it a reference.
    anc = anc_summary = arms_comparison = None
    if not args.without_arm_anchored:
        anc_stream_rows, anc_rows = [], []
        print("== anchored arm: zmax_r and dense_ae_global, P0 "
              f"(MEM_DELTA={MEM_DELTA}, MIN_DELTA={MIN_DELTA}, k={K_CAL}, "
              f"thresholds {int(THRESHOLD_A)}n and {int(THRESHOLD_B)}n)")
        for r in sel:
            meta = json.loads((dataset / "P0" / r["run_id"] / "meta.json").read_text())
            m_tr = load_session(dataset / meta["baseline_session"])
            m_te = load_session(dataset / meta["input_session"])
            z_tr, z_te, m_al = prepare_train_test(m_tr, m_te)
            wid = np.asarray(z_te.index, dtype=int)
            y = labels(meta, wid)
            for variant, fn in (("zmax_r", zmax_cells),
                                ("dense_ae_global", dense_cells)):
                S, alive, names = fn(z_tr, z_te, m_tr, m_al)
                judge_anchored(r["run_id"], r["fold"], "corr", variant,
                               wid, y, S, alive, names,
                               anc_stream_rows, anc_rows)
            print(f"  {r['run_id']} [{time.time()-t0:.0f}s]", flush=True)

        for b in blocks:
            ses = dataset / "sessions" / f"{b}__baseline"
            if not ses.is_dir():
                print(f"  WARNING: baseline missing for {b}, skipping")
                continue
            fold_b = next(r["fold"] for r in sel if r["block"] == b)
            df = load_aggregated(ses, ALLOW)
            m_full = build_matrix(df)
            wids = np.asarray(sorted(m_full.values.index), dtype=int)
            w_split = wids[SPLIT_BASELINE]
            m_tr = build_matrix(df[df["window_id"] < w_split])
            m_te = build_matrix(df[df["window_id"] >= w_split])
            z_tr, z_te, m_al = prepare_train_test(m_tr, m_te)
            pres_full_al = m_full.presence.reindex(
                columns=list(m_tr.values.columns), fill_value=False)
            m_al = WindowMatrix(values=m_al.values,
                                presence=pres_full_al.loc[m_al.values.index],
                                series_meta=m_al.series_meta)
            wid = np.asarray(z_te.index, dtype=int)
            y = np.zeros(len(wid), dtype=int)
            for variant, fn in (("zmax_r", zmax_cells),
                                ("dense_ae_global", dense_cells)):
                S, alive, names = fn(z_tr, z_te, m_tr, m_al)
                judge_anchored(f"{b}__baseline", fold_b, "baseline",
                               variant, wid, y, S, alive, names,
                               anc_stream_rows, anc_rows)
            print(f"  {b}__baseline [{time.time()-t0:.0f}s]", flush=True)

        pd.DataFrame(anc_stream_rows).to_csv(out / "anchor_streams.csv",
                                             index=False)
        anc = pd.DataFrame(anc_rows)
        anc.to_csv(out / "anchor_per_run.csv", index=False)
        anc_summary = summarize_anchored(anc)
        anc_summary.to_csv(out / "anchor_summary.csv", index=False)
        arms_comparison = compare_arms(seq, anc)
        arms_comparison.to_csv(out / "arm_comparison.csv", index=False)

    # ---------- SUMMARY.md ----------
    md = []
    md.append(f"# Honest remeasure of L2: {status}\n")
    md.append(f"Generated: {pd.Timestamp.now():%Y-%m-%d %H:%M}. "
              f"Dataset: `{dataset}`. Frozen script: "
              f"`ros2_anomaly/pipeline/remeasure_broken_correlation.py` (rules in the "
              f"docstring).\n")
    md.append(f"Selected runs: {len(sel)} (anti-oracle corr). Folds: "
              + ", ".join(f"{f} ({', '.join(sorted({r['block'] for r in sel if r['fold']==f}))})"
                          for f in fold_list) + ".\n")
    md.append("## Frozen rules (repeated)\n")
    md.append("```\n" + FROZEN_RULES_TEXT.rstrip() + "\n```\n")
    md.append("## Sanity of the segments (mandatory)\n")
    md.append(f"Length of the labelled segments in the {len(san)} new runs: "
              f"min {san.n_segment_windows.min()}, median "
              f"{san.n_segment_windows.median():.0f}, max "
              f"{san.n_segment_windows.max()} windows. History on the old "
              f"data: {HISTORICAL['window_segment_duration']} windows.\n")
    md.append("## Bench per window: mean VUS-PR per fold (quantile threshold)\n")
    for proto in PROTOCOLS:
        sub = per_fold[per_fold.protocol == proto]
        if sub.empty:
            continue
        pv = sub.pivot_table(index="model", columns="fold", values="vus_pr")
        pv["fold_mean"] = pv.mean(axis=1).round(4)
        pv = pv.sort_values("fold_mean", ascending=False)
        tag = " (primary)" if proto == "P0" else " (secondary)"
        md.append(f"### {proto}{tag}\n")
        md.append(md_table(pv.round(4), index=True) + "\n")
    md.append("## Paired comparison per fold against ecod_simplified (P0)\n")
    md.append(md_table(conf.drop(columns=["differences_per_fold"])) + "\n")
    md.append(f"With {n_fold} folds no significance is possible: "
              "only direction and effect size are reported. With 4 folds a "
              "paired t with 3 degrees of freedom will be possible.\n")
    md.append("## Old against new (per window, P0)\n")
    md.append(f"History on the old data (25 runs, blocks 5-9, faults of "
              f"{HISTORICAL['window_segment_duration']} windows): honest "
              f"signal {HISTORICAL['honest_range']}; zmax_r {HISTORICAL['zmax_r']}; "
              f"dense_ae_global {HISTORICAL['dense_ae_global']}; null model "
              f"{HISTORICAL['zero']}. The old 0.737 was an artefact of the "
              f"unseen channel and must not be quoted as a comparison.\n")
    md.append(md_table(pd.DataFrame(hist_rows)) + "\n")
    md.append("## Sequential arm (P0, pre-injection calibration)\n")
    md.append(md_table(summary) + "\n")
    if anc_summary is not None:
        md.append("## Anchored arm (rule 7, P0, calibration by ranks among peers)\n")
        md.append("Rule fixed BEFORE the data of block 20 "
                  "existed; mechanism imported from evaluate_l3.py "
                  f"(MEM_DELTA={MEM_DELTA}, MIN_DELTA={MIN_DELTA}, "
                  f"k={K_CAL}, minimum {MIN_PEERS} peers), thresholds "
                  f"{int(THRESHOLD_A)}n and {int(THRESHOLD_B)}n with n = number of "
                  "watched streams.\n")
        md.append(md_table(anc_summary) + "\n")
        md.append("## Old against anchored, side by side (P0)\n")
        md.append(md_table(arms_comparison) + "\n")
        md.append("The two thresholds are not the same number (20 against 20 x "
                  "n_streams): the comparable row is "
                  "`cap_onset_on_threshold`, that is how many times the capital "
                  "at the onset is far from its own threshold.\n")
    (out / "SUMMARY.md").write_text("\n".join(md))

    n_err = int((perrun["error"] != "").sum())
    print(f"== DONE in {(time.time()-t0)/60:.1f} min: "
          f"{len(perrun)-n_err} cells ok, {n_err} failed. Output: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
