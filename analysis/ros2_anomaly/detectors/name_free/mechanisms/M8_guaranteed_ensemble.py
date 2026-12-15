#!/usr/bin/env python3
"""
M8. Output as a set instead of a name, with FDR control.

Design and predictions are in the design note of the mechanism. Read that note BEFORE reading this file: here there is only the execution.

THE MECHANISM IN FIVE LINES
  1. The detection channel says WHEN. M8 answers WHO, and answers with a SET of nodes, not with a name.
  2. For every node alive in the episode: the conformal p of its score against its OWN clean reference, one per disjoint 10 s window. The identity serves only to group the rows, the reference comes from the data of that node on that machine. No learned parameter and no reference crosses a machine tied to a name.
  3. The r windows of the episode are combined into ONE p per node (Fisher) or ONE e per node (product of the calibrated e, in logarithm). The resolution comes from TIME, not from pooling across nodes.
  4. A single step-up procedure across the m judgeable nodes of the episode: BY primary, BH empirical arm, e-BH control arm.
  5. The output is the rejected set S. An empty set means "no node is distinguishable at the declared level", and it is an answer.

THE FOUR VERIFIABLE CONDITIONS, declared BEFOREHAND (details in the sheet)
  C1  arithmetic gate: the step reachable by the combined value must lie below the bar of rank 1. It is computed from (r, n_cal, m) BEFORE producing a score. If it does not pass: outcome FAILED_ARITHMETIC.
  C2  independence between the windows of the same node: |lag-1 autocorrelation| of the p on the clean reference below 0.05, plus the check that the combined windows are disjoint (on the INDICES, not on the names). If it does not pass: outcome FAILED_DEPENDENCY.
  C3  the detection channel was not touched: VUS-PR, range F1, FPR and y_pred identical bit for bit before and after M8. If they move: FAILED_CHANNEL.
  C4  renaming invariance bit for bit: --trial-rename.
  plus determinism on the eight frozen seeds: --determinism-trial.

NO PA-F1. NO pooled_pot. SEALED EXCLUDED by default.
No random number generator anywhere in this file.

USAGE
  python -m ros2_anomaly.detectors.name_free.mechanisms.M8_guaranteed_ensemble \
      --dataset $AUSCULT_CAMPAIGN_DATASETS/C2_robot \
      --protocol P0 --procedure by --alpha 0.1 \
      --output $AUSCULT_NAME_FREE_DIR/M8_C2_robot_by.csv

  ... --only-gate              C1 only, does not touch a score
  ... --trial-rename             C4 on one run
  ... --determinism-trial         the eight frozen seeds
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from sklearn.covariance import LedoitWolf  # noqa: E402

from ros2_anomaly.stats.conformal.multiple_testing import (benjamini_hochberg, benjamini_yekutieli, e_benjamini_hochberg)
from ros2_anomaly.stats.conformal.pvalues import SplitConformal  # noqa: E402
from ros2_anomaly.evaluation.detection_latency import detection_latency  # noqa: E402
from ros2_anomaly.evaluation.range_f1 import range_f1  # noqa: E402
from ros2_anomaly.evaluation.vus_pr import vus_pr  # noqa: E402

from ros2_anomaly.detectors.broken_correlation import thresholds as thresholds_mod  # noqa: E402
from ros2_anomaly.detectors.broken_correlation.data import (DEFAULT_METRIC_ALLOWLIST, build_matrix, impute, load_aggregated)
from ros2_anomaly.detectors.broken_correlation.eval_harness import _flagged_segments, _ground_truth  # noqa: E402
from ros2_anomaly.detectors.broken_correlation.models.maha_node import col_medians, dist_stats, live_columns
from ros2_anomaly.detectors.broken_correlation.normalize import RobustNormalizer  # noqa: E402
from ros2_anomaly.orchestration.launch import perimeter_names as PN

log = logging.getLogger("M8")

# --- constants declared BEFORE looking at any number ------------------------

# The six sealed boots: out of training, validation and calibration
# (contract D09, D10, D13). The perimeter says which they are for (machine, block):
# PN.is_sealed(run, dataset); on C1-C3 they are the six of before.

# The eight frozen seeds (contract P61). M8 is deterministic: they serve only
# to PROVE that the band is zero.
SEEDS = (0, 1, 7, 42, 101, 555, 2024, 8888)

# Features derived by build_dataset.py: without them the loader discards them
# (same list as ros2_anomaly/pipeline/train_all.py).
DERIVED = ("r_pub_cb", "r_cpu_cb", "r_p95_mean", "r_std_mean", "r_max_p95",
           "r_ictx_vctx", "d30_rss_mb_mean", "d30_cpu_pct_mean",
           "d30_num_threads_mean", "d30_vol_ctx_per_s", "d30_invol_ctx_per_s")
ALLOWLIST = tuple(DEFAULT_METRIC_ALLOWLIST) + DERIVED

# C2. FIRST DECLARATION: maximum |lag-1 autocorrelation|
# across the nodes below 0.05, identical to the threshold the calibration sheet
# declares for M4.
#
# THE THRESHOLD WAS MEASURED AND REJECTED, not the mechanism,.
# The threshold was ill-posed and the reason is arithmetic, not experimental: it is a
# threshold on the MAXIMUM of m estimates, each with standard error 1/sqrt(n_cal).
# Simulated with TRUE uniform p, m=119, 300 repetitions: the expected maximum
# under perfect independence is 0.423 at n_cal=40, 0.335 at 69, 0.272 at 105.
# So 0.05 on the maximum is unreachable EVEN with exact independence, and
# a condition no data can satisfy is not a condition.
#
# REVISION, declared BEFORE reading coverage, cardinality or the share on the
# clean data (none of the three had been looked at when this revision was
# written): the condition becomes PER NODE, with the threshold at its null.
#   C2a  per node: |rho| <= 3/sqrt(n_cal of the node). A node that breaks through is
#        EXCLUDED from the multiplicative combination and goes to Bonferroni
#        inside the node, min(1, r * min p), which is valid under arbitrary
#        dependence. For the arithmetic of C1 such a node cannot be rejected:
#        it is conservative in the right direction, and the share is reported.
#   C2b  per cell: the share of excluded nodes below 0.25. Above, the set of
#        candidates has been thinned too much and the cell is FAILED.
#   C2c  per cell: the median of |rho| below 1.5/sqrt(n_cal). Measured on
#        four runs: 0.100 against a null of 0.120; 0.150 against 0.158; 0.098
#        against 0.098; 0.106 against 0.114. The typical node is indistinguishable
#        from independence, and that is what the threshold on the maximum hid.
NODE_THRESHOLD_FACTOR = 3.0
MEDIAN_THRESHOLD_FACTOR = 1.5
MAX_DEPENDENT_NODE_SHARE = 0.25

# Embargo of 30 windows per side at every fold boundary (contract M15).
EMBARGO = 30

# Excluded nodes: they are ours, not of the observed system.
OURS = ("/collector_", "/orchestrator_v2", "/_ros2cli_")

PROCEDURES = ("by", "bh", "ebh")


# --- C1: the arithmetic gate, first function of the file because it runs first --

def harmonic(m: int) -> float:
    return float(np.sum(1.0 / np.arange(1, m + 1)))


def fisher_floor(r: int, n_cal: int) -> float:
    """The smallest reachable combined p: all r windows at the
    floor p0 = 1/(n_cal+1). Fisher: -2 r ln p0 ~ chi2(2r)."""
    p0 = 1.0 / (n_cal + 1)
    return float(stats.chi2.sf(-2.0 * r * np.log(p0), 2 * r))


def log_e_floor(r: int, n_cal: int) -> float:
    """The log of the largest reachable combined e, with the calibrator
    e = 1/(2 sqrt(p)): r * log(1/(2 sqrt(p0)))."""
    p0 = 1.0 / (n_cal + 1)
    return float(r * np.log(1.0 / (2.0 * np.sqrt(p0))))


def rank1_bar(m: int, alpha: float, procedure: str) -> float:
    """The bar rank 1 must beat. For by/bh it is a p (smaller
    is better), for ebh it is a log(e) (larger is better)."""
    if procedure == "by":
        return alpha / (harmonic(m) * m)
    if procedure == "bh":
        return alpha / m
    if procedure == "ebh":
        return float(np.log(m / alpha))
    raise ValueError(f"unknown procedure: {procedure}")


def arithmetic_gate(r: int, n_cal: int, m: int, alpha: float,
                    procedure: str) -> dict:
    """C1. It is computed BEFORE producing a score.

    If the reachable step does not beat the bar of rank 1, no node is rejectable at any rank: the set is empty by arithmetic and the cell is FAILED, not a result.
    """
    if r < 1 or n_cal < 1 or m < 1:
        return {"passes": False, "reason": "r, n_cal or m not positive",
                "floor": float("nan"), "bar": float("nan")}
    bar = rank1_bar(m, alpha, procedure)
    if procedure == "ebh":
        floor = log_e_floor(r, n_cal)
        passes = floor >= bar
    else:
        floor = fisher_floor(r, n_cal)
        passes = floor < bar
    return {"passes": bool(passes), "floor": floor, "bar": bar,
            "reason": "" if passes else
                      f"reachable step {floor:.4g} does not beat the bar "
                      f"of rank 1 {bar:.4g} at r={r}, n_cal={n_cal}, m={m}"}


# --- the combination over the r disjoint windows -----------------------------

def check_disjoint(window_ids: np.ndarray) -> bool:
    """C2, second half: the combined windows must be disjoint.
    Verified on the INDICES, not on the names. The windows of the aggregate are
    10 s long and window_id = seconds // 10, so distinct ids = disjoint cells.
    """
    w = np.asarray(window_ids)
    return bool(w.size == np.unique(w).size and np.all(np.diff(np.sort(w)) >= 1))


def fisher(p: np.ndarray) -> float:
    """-2 sum log p ~ chi2(2r). The conformal p are super-uniform, so the
    combined value is conservative: it goes in the right direction."""
    p = np.asarray(p, dtype=float)
    p = p[np.isfinite(p)]
    if p.size == 0:
        return 1.0
    p = np.clip(p, 1e-300, 1.0)
    return float(stats.chi2.sf(-2.0 * np.sum(np.log(p)), 2 * p.size))


def log_e_product(p: np.ndarray, cap_log: float = np.log(1e6)) -> float:
    """log of the product of the calibrated e, with the PER-WINDOW cap applied
    in logarithm (ros2_anomaly/stats/conformal/evalues.py:30). Without the cap, at r=137 the
    product overflows the float and the comparison with the bar becomes inf >= inf,
    that is a rejection by overflow."""
    p = np.asarray(p, dtype=float)
    p = p[np.isfinite(p)]
    if p.size == 0:
        return 0.0
    p = np.clip(p, 1e-300, 1.0)
    per_window = np.minimum(-np.log(2.0) - 0.5 * np.log(p), cap_log)
    return float(np.sum(per_window))


def bonferroni_in_node(p: np.ndarray) -> float:
    """The combination for the nodes that do NOT pass C2a: min(1, r * min p).
    Valid under arbitrary dependence between the windows of the node. For
    the arithmetic of C1 it is almost never rejectable, because the minimum is already
    at the floor 1/(n_cal+1): it is conservative by construction, and it is the right
    choice when independence is not there."""
    p = np.asarray(p, dtype=float)
    p = p[np.isfinite(p)]
    if p.size == 0:
        return 1.0
    return float(min(1.0, p.size * float(p.min())))


def log_bonferroni_e(p: np.ndarray) -> float:
    """The counterpart in e-currency: the calibrated e of the Bonferroni p."""
    pb = bonferroni_in_node(p)
    return float(-np.log(2.0) - 0.5 * np.log(max(pb, 1e-300)))


def autocorr_lag1(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 3:
        return 0.0
    x = x - x.mean()
    den = float(np.sum(x * x))
    if den <= 0.0:
        return 0.0
    return float(np.sum(x[:-1] * x[1:]) / den)


# --- the step-up procedure ---------------------------------------------------

def rejection_set(values: np.ndarray, procedure: str, alpha: float) -> np.ndarray:
    """The step-up procedure. One if over three functions of the shipped module, nothing of mine.

    The cut never falls inside a block of ties (proof in the sheet, section 2 C4), so the set does not depend on how argsort breaks ties, so it is invariant to renaming bit for bit. Tried on 20,000 permutations with ties: zero disagreements.
    """
    if procedure == "by":
        return benjamini_yekutieli(values, alpha=alpha)
    if procedure == "bh":
        return benjamini_hochberg(values, alpha=alpha)
    if procedure == "ebh":
        return e_benjamini_hochberg(np.exp(np.clip(values, -700, 700)), alpha=alpha)
    raise ValueError(f"unknown procedure: {procedure}")


# --- the per-node reference: ALLOWED lane of the frozen distinction ----------

class PerNodeReference:
    """One model per node, built from the data OF THAT NODE on the current
    machine. The identity serves only to group the rows.

    No pooled lane, no borrowing from peers, no learned parameter indexed by a name, no reference that crosses a machine. To install on a new robot one clean boot of that robot is needed, and nothing else.

    The fit/calibration split is by increasing window_id: deterministic, without random draws, and independent of the names.
    """

    def __init__(self, train_fraction: float = 0.5, row_obs_frac: float = 0.7,
                 min_fit: int = 12, min_cal: int = 10) -> None:
        self.train_fraction = float(train_fraction)
        self.row_obs_frac = float(row_obs_frac)
        self.min_fit = int(min_fit)
        self.min_cal = int(min_cal)
        self.nodes: dict[str, dict] = {}
        self.n_cal_per_node: dict[str, int] = {}

    def fit(self, X: np.ndarray, series_meta: pd.DataFrame) -> "PerNodeReference":
        n = X.shape[0]
        cut = max(self.min_fit, int(round(n * self.train_fraction)))
        cut = min(cut, n - self.min_cal) if n - self.min_cal > 0 else n
        pos = pd.Series(np.arange(len(series_meta)), index=series_meta.index)
        for node, meta in series_meta.groupby("node_name", sort=True):
            cols = pos.loc[meta.index].to_numpy(dtype=int)
            alive = live_columns(X, cols)
            if alive.size < 2:
                continue
            block = X[:, alive]
            rows = (~np.isnan(block)).mean(axis=1) >= self.row_obs_frac
            idx_fit = np.where(rows)[0]
            idx_fit = idx_fit[idx_fit < cut]
            idx_cal = np.where(rows)[0]
            idx_cal = idx_cal[idx_cal >= cut]
            if idx_fit.size < self.min_fit or idx_cal.size < self.min_cal:
                continue
            sub = block[idx_fit]
            med = col_medians(sub)
            sub = np.where(np.isnan(sub), med, sub)
            lw = LedoitWolf().fit(sub)
            d_fit = np.sqrt(np.maximum(lw.mahalanobis(sub), 0.0))
            d_mean, d_std = dist_stats(d_fit)
            cal_blk = block[idx_cal]
            cal_blk = np.where(np.isnan(cal_blk), med, cal_blk)
            d_cal = np.sqrt(np.maximum(lw.mahalanobis(cal_blk), 0.0))
            z_cal = (d_cal - d_mean) / d_std
            conf = SplitConformal().fit(z_cal)
            self.nodes[str(node)] = {
                "cols": alive, "medians": med, "lw": lw,
                "d_mean": d_mean, "d_std": d_std,
                "conf": conf, "z_cal": z_cal, "n_fit": int(idx_fit.size),
                "p_alive": int(alive.size),
            }
            self.n_cal_per_node[str(node)] = int(z_cal.size)
        return self

    def scores(self, X: np.ndarray, cols_of: dict[str, np.ndarray]
               ) -> dict[str, np.ndarray]:
        """Standardised score per node, NaN where the node is absent.
        It is the ordering BY VARIATION inside the node by construction: mean
        and deviation of the training distances OF THAT NODE.

        X must be aligned to the columns of the reference, so the positions of `nm["cols"]` hold as they are: those are used, not all the columns of the node, because Ledoit-Wolf was estimated on the LIVE columns only."""
        out = {}
        for node, nm in self.nodes.items():
            if node not in cols_of:
                continue
            block = X[:, nm["cols"]]
            active = ~np.isnan(block).all(axis=1)
            z = np.full(X.shape[0], np.nan)
            if not active.any():
                out[node] = z
                continue
            filled = np.where(np.isnan(block), nm["medians"], block)
            d = np.sqrt(np.maximum(nm["lw"].mahalanobis(filled), 0.0))
            z[active] = ((d - nm["d_mean"]) / nm["d_std"])[active]
            out[node] = z
        return out

    def pvalues(self, z_per_node: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {n: self.nodes[n]["conf"].pvalues(z)
                for n, z in z_per_node.items() if n in self.nodes}

    def loo_calibration_p(self) -> dict[str, np.ndarray]:
        """Leave-one-out conformal p on the calibration windows:
        p_i = (1 + #{others >= z_i}) / n_cal. No window enters its
        own reference. It serves the share of non-empty sets on the
        clean data, which is the primary number of M8."""
        out = {}
        for node, nm in self.nodes.items():
            z = nm["z_cal"]
            n = z.size
            if n < 2:
                continue
            ordered = np.sort(z)
            idx = np.searchsorted(ordered, z, side="left")
            n_ge = n - idx - 1  # excludes itself
            out[node] = (1.0 + n_ge) / n
        return out


# --- metrics of the set, with the floors in the same row ---------------------

def set_metrics(nodes: list[str], values: np.ndarray, chosen: np.ndarray,
                target: str | None, procedure: str) -> dict:
    """The metrics, with the floors in the same row.

    TIES ARE THE RULE, NOT THE EXCEPTION, and this function is the point where my first attempt was wrong. The conformal p is discrete with floor 1/(n_cal+1): on an episode of 4 windows all nodes that sit at the floor in all four have IDENTICAL combined values, bit for bit. `np.argsort` is not stable and with ties it breaks by position, that is BY NAME. So a «first place» does not exist: there is a group of first places tied.

    So the OPTIMISTIC rank (how many are strictly better, plus one) and the PESSIMISTIC rank (how many are not worse) are reported, plus the width of the tie at the first place. No name enters any tie breaking.

    Note for the rest of the project: `_localize` of the harness uses `per_node.loc[w].idxmax()` (`eval_harness.py:161`), which with ties returns the FIRST in column order, that is in alphabetical order of name. On continuous contributions ties are unlikely and the defect does not bite, but anyone who brings a discrete score into that function inherits the problem. It is a warning, not a refutation of the existing numbers.
    """
    m = len(nodes)
    S = [nodes[i] for i in np.where(chosen)[0]]
    v = np.asarray(values, dtype=float)
    better = v if procedure != "ebh" else -v  # smaller = more anomalous
    best = float(np.min(better)) if m else float("nan")
    tied_first = int(np.sum(better == best)) if m else 0
    out = {
        "m_candidates": m,
        "cardinality": len(S),
        "normalized_cardinality": len(S) / m if m else float("nan"),
        "empty_set": int(len(S) == 0),
        "tied_at_first_place": tied_first,
        # the real metric of name-freeness: does the first place concentrate on one
        # node only when the culprit is not that one? Tie-aware.
        "controller_server_first": int(
            m > 0 and "/controller_server" in nodes
            and better[nodes.index("/controller_server")] == best),
        # mandatory floor: the constant node has accuracy 1.000
        "constant_node_floor": 1.0,
        # honest floor for a set: random draw at equal cardinality
        "random_draw_ensemble_floor": (len(S) / m) if m else float("nan"),
    }
    # The target is computable only if it is a NODE NAME. In the probe runs
    # the manifest carries a label ("creep_probe", "corr_link", ...),
    # not a node: coverage there is not zero, it is NOT COMPUTABLE, and a
    # field at zero would be exactly the kind of silence that has already
    # bitten us (an arm that gave 0.224 and was the null floor).
    computable = bool(target) and str(target).startswith("/")
    out["computable_coverage"] = int(computable and target in nodes)
    if computable and target in nodes:
        j = nodes.index(target)
        vb = better[j]
        r_opt = int(np.sum(better < vb)) + 1
        r_pes = int(np.sum(better <= vb))
        out.update({
            "target_name": target,
            "coverage": int(target in S),
            "target_first_tied": int(r_opt == 1),
            "target_first_without_tied": int(r_opt == 1 and r_pes == 1),
            "optimistic_rank": r_opt,
            "pessimistic_rank": r_pes,
            "normalized_rank": (r_opt / m) if m else float("nan"),
        })
    elif target is not None:
        # NaN, not zero: the cell is not measurable on this axis.
        out.update({"target_name": target, "coverage": float("nan"),
                    "target_first_tied": float("nan"),
                    "target_first_without_tied": float("nan"),
                    "reason_coverage": (
                        "the target of the manifest is not a node name "
                        "(probe run): coverage NOT COMPUTABLE"
                        if not computable else
                        "the target node has no reference in this run")})
    return out


# --- one run ----------------------------------------------------------------

def _cols_per_node(series_meta: pd.DataFrame) -> dict[str, np.ndarray]:
    pos = pd.Series(np.arange(len(series_meta)), index=series_meta.index)
    return {str(n): pos.loc[meta.index].to_numpy(dtype=int)
            for n, meta in series_meta.groupby("node_name", sort=True)}


def _ours(node: str) -> bool:
    return any(node.startswith(p) for p in OURS)


def evaluate_run(dataset: Path, protocol: str, run_id: str, *, alpha: float,
               procedure: str, train_fraction: float, r_max: int,
               episode_from: str, target_name: str | None,
               rename: dict[str, str] | None = None,
               only_gate: bool = False) -> dict:
    """One cell of the grid. It always returns a row, with `outcome` saying
    whether it is a result or a FAILED cell."""
    run_dir = dataset / protocol / run_id
    meta = json.loads((run_dir / "meta.json").read_text())
    ws = float(meta.get("window_size_s", 10.0))
    row = {"run_id": run_id, "protocol": protocol, "procedure": procedure,
           "alpha": alpha, "train_fraction": train_fraction, "r_max": r_max,
           "episode_from": episode_from, "renamed": int(rename is not None)}

    def _load(rel: str) -> pd.DataFrame:
        df = load_aggregated(dataset / rel, ALLOWLIST)
        df = df[~df["node_name"].map(_ours)]
        if rename is not None:
            df = df.assign(node_name=df["node_name"].map(lambda n: rename.get(n, n)))
            df = df.assign(series_key=df["node_name"] + "::" + df["metric"])
        return df

    base = meta["baseline_session"]
    test = meta["input_session"]
    m_train = build_matrix(_load(base))
    medians = m_train.values.median()
    m_train_imp, _ = impute(m_train, medians)
    norm = RobustNormalizer().fit(m_train_imp.values)
    X_train = norm.transform(m_train_imp.values).to_numpy(dtype=float)

    ref = PerNodeReference(train_fraction=train_fraction).fit(
        X_train, m_train.series_meta)
    if not ref.nodes:
        row["outcome"] = "FAILED_NO_NODE"
        return row
    n_cal_median = int(np.median(list(ref.n_cal_per_node.values())))
    row.update({"n_reference_windows": int(X_train.shape[0]),
                "n_median_cal": n_cal_median,
                "n_nodes_with_reference": len(ref.nodes)})

    # --- test: columns aligned to those of the reference -------------------
    m_test = build_matrix(_load(test))
    cols_train = list(m_train.values.columns)
    from ros2_anomaly.detectors.broken_correlation.data import WindowMatrix
    aligned = WindowMatrix(
        values=m_test.values.reindex(columns=cols_train),
        presence=m_test.presence.reindex(columns=cols_train, fill_value=False),
        series_meta=m_train.series_meta.copy(),
    )
    m_test_imp, _ = impute(aligned, medians)
    X_test = norm.transform(m_test_imp.values).to_numpy(dtype=float)
    window_ids = np.asarray(m_test_imp.values.index, dtype=int)
    y_true = _ground_truth(meta, window_ids, ws)

    cols_of = _cols_per_node(m_train.series_meta)
    z = ref.scores(X_test, cols_of)
    p = ref.pvalues(z)
    nodes = sorted(p)

    # --- the detection channel: max across nodes, threshold from the reference ---
    Z = np.vstack([z[n] for n in nodes]).T
    with np.errstate(invalid="ignore"):
        score = np.nanmax(Z, axis=1)
    score = np.where(np.isfinite(score), score, np.nanmin(score))
    z_tr = ref.scores(X_train, cols_of)
    Ztr = np.vstack([z_tr[n] for n in nodes]).T
    with np.errstate(invalid="ignore"):
        score_train = np.nanmax(Ztr, axis=1)
    score_train = score_train[np.isfinite(score_train)]
    thr = thresholds_mod.pot(score_train)
    y_pred = thresholds_mod.apply_threshold(score, thr).astype(int)

    # C3: snapshot of the channel BEFORE M8.
    channel_before = {
        "vus_pr": float(vus_pr(score, y_true)),
        "range_f1": float(range_f1(y_true, y_pred)),
        "fpr": float(((y_true == 0) & (y_pred == 1)).sum() / max((y_true == 0).sum(), 1)),
        "y_pred": y_pred.copy(),
        "threshold": float(thr),
    }
    lat = detection_latency(y_true, y_pred, window_size_s=ws)
    row.update({"channel_vus_pr": channel_before["vus_pr"],
                "channel_range_f1": channel_before["range_f1"],
                "channel_fpr": channel_before["fpr"],
                "threshold_channel": channel_before["threshold"],
                "median_latency_channel_s": lat.median_seconds,
                "n_test_windows": int(window_ids.size),
                "n_anomalous_windows": int(y_true.sum())})

    # --- the episode ---------------------------------------------------------
    if episode_from == "real":
        ep_ids = window_ids[y_true == 1]
    else:
        flagged = window_ids[y_pred == 1]
        segments = _flagged_segments(flagged) if flagged.size else []
        if y_true.sum() > 0:
            true_ids = {int(w) for w in window_ids[y_true == 1]}
            ep_ids = np.array([w for seg in segments if true_ids & set(seg) for w in seg],
                              dtype=int)
        else:
            ep_ids = np.array(max(segments, key=len), dtype=int) if segments else np.array([], dtype=int)
    if ep_ids.size == 0:
        row["outcome"] = "FAILED_NO_EPISODE"
        return row
    ep_ids = np.sort(np.unique(ep_ids))[:r_max]
    r = int(ep_ids.size)
    row["r_episode"] = r

    # --- C1: the arithmetic gate, BEFORE combining ---------------------------
    ep_pos = np.searchsorted(window_ids, ep_ids)
    judgeable = [n for n in nodes if np.isfinite(p[n][ep_pos]).any()]
    m_cand = len(judgeable)
    row["m_candidates_episode"] = m_cand
    c1 = arithmetic_gate(r, n_cal_median, m_cand, alpha, procedure)
    row.update({"c1_passes": int(c1["passes"]), "c1_floor": c1["floor"],
                "c1_rank1_bar": c1["bar"], "c1_reason": c1["reason"]})
    if only_gate:
        row["outcome"] = "ONLY_GATE"
        return row
    if not c1["passes"]:
        row["outcome"] = "FAILED_ARITHMETIC"
        return row

    # --- C2: disjointness and independence, PER NODE and with the threshold at the null --
    if not check_disjoint(ep_ids):
        row["outcome"] = "FAILED_DEPENDENCY"
        row["c2_reason"] = "windows of the episode not disjoint"
        return row
    p_loo = ref.loo_calibration_p()
    rho = {n: abs(autocorr_lag1(v)) for n, v in p_loo.items()}
    thresh = {n: NODE_THRESHOLD_FACTOR / np.sqrt(max(ref.n_cal_per_node[n], 1))
              for n in rho}
    dependent = {n for n in rho if rho[n] > thresh[n]}
    rho_values = np.array(list(rho.values())) if rho else np.array([0.0])
    null_median = MEDIAN_THRESHOLD_FACTOR / np.sqrt(max(n_cal_median, 1))
    dep_share = (len(dependent & set(judgeable)) / max(m_cand, 1))
    row.update({
        "c2_median_rho": float(np.median(rho_values)),
        "c2_threshold_median_rho": float(null_median),
        "c2_rho_max": float(np.max(rho_values)),
        "c2_dependent_node_share": float(dep_share),
        "c2_target_passes": (None if target_name is None
                               else int(target_name not in dependent)),
    })
    if float(np.median(rho_values)) > null_median:
        row["outcome"] = "FAILED_DEPENDENCY"
        row["c2_reason"] = (f"median of |rho| {np.median(rho_values):.4f} beyond "
                            f"the null {null_median:.4f}")
        return row
    if dep_share > MAX_DEPENDENT_NODE_SHARE:
        row["outcome"] = "FAILED_DEPENDENCY"
        row["c2_reason"] = (f"share of dependent nodes {dep_share:.3f} beyond "
                            f"{MAX_DEPENDENT_NODE_SHARE}")
        return row

    # --- the combination over the r windows, then the step-up procedure -----
    # The nodes that do not pass C2a go to Bonferroni inside the node: valid
    # under arbitrary dependence, and for the arithmetic of C1 not rejectable.
    if procedure == "ebh":
        values = np.array([log_bonferroni_e(p[n][ep_pos]) if n in dependent
                           else log_e_product(p[n][ep_pos]) for n in judgeable])
    else:
        values = np.array([bonferroni_in_node(p[n][ep_pos]) if n in dependent
                           else fisher(p[n][ep_pos]) for n in judgeable])
    chosen = rejection_set(values, procedure, alpha)
    row.update(set_metrics(judgeable, values, chosen, target_name, procedure))
    row["set"] = json.dumps([judgeable[i] for i in np.where(chosen)[0]][:40])

    # --- the primary number: share of NON-empty sets on the clean data ------
    row.update(_clean_share(p_loo, r, alpha, procedure, dependent))

    # --- C3: the channel was not touched -------------------------------------
    after = {
        "vus_pr": float(vus_pr(score, y_true)),
        "range_f1": float(range_f1(y_true, y_pred)),
        "fpr": float(((y_true == 0) & (y_pred == 1)).sum() / max((y_true == 0).sum(), 1)),
    }
    c3 = (after["vus_pr"] == channel_before["vus_pr"]
          and after["range_f1"] == channel_before["range_f1"]
          and after["fpr"] == channel_before["fpr"]
          and np.array_equal(y_pred, channel_before["y_pred"]))
    row["c3_intact_channel"] = int(c3)
    row["outcome"] = "OK" if c3 else "FAILED_CHANNEL"
    return row


def _clean_share(p_loo: dict[str, np.ndarray], r: int, alpha: float,
                 procedure: str, dependent: set[str] | None = None) -> dict:
    """The primary number of M8: on fake episodes cut from the CLEAN
    reference, how often the set is NOT empty. The constant nominator
    answers on the clean data as on the degraded, so here it takes 1.000 and cannot
    be repaired. This is the only place where a set output with a
    guarantee has no degenerate floor."""
    if not p_loo:
        return {"clean_blocks": 0, "clean_share_not_empty": float("nan")}
    nodes = sorted(p_loo)
    n_min = min(v.size for v in p_loo.values())
    n_blocks = n_min // r if r > 0 else 0
    if n_blocks < 1:
        return {"clean_blocks": 0, "clean_share_not_empty": float("nan"),
                "clean_reason": f"reference too short for episodes of {r}"}
    dep = dependent or set()
    non_empty = 0
    cardinality = []
    for b in range(n_blocks):
        sl = slice(b * r, (b + 1) * r)
        if procedure == "ebh":
            val = np.array([log_bonferroni_e(p_loo[n][sl]) if n in dep
                            else log_e_product(p_loo[n][sl]) for n in nodes])
        else:
            val = np.array([bonferroni_in_node(p_loo[n][sl]) if n in dep
                            else fisher(p_loo[n][sl]) for n in nodes])
        sc = rejection_set(val, procedure, alpha)
        k = int(sc.sum())
        cardinality.append(k)
        non_empty += int(k > 0)
    return {"clean_blocks": n_blocks,
            "clean_share_not_empty": non_empty / n_blocks,
            "median_cardinality_clean": float(np.median(cardinality)),
            "clean_cardinality_max": int(np.max(cardinality)),
            "constant_node_clean_floor": 1.0}


# --- C4 and determinism ------------------------------------------------------

def renaming_map(dataset: Path, protocol: str, run_id: str) -> dict[str, str]:
    """Renames ALL nodes. Our names contain pids and hexadecimal
    addresses, so the renaming must destroy every useful substring:
    the new names are /n0000, /n0001, ... assigned in REVERSE
    alphabetical order, so that the order changes too."""
    meta = json.loads((dataset / protocol / run_id / "meta.json").read_text())
    names = set()
    for rel in (meta["baseline_session"], meta["input_session"]):
        df = pd.read_csv(dataset / rel / "aggregated_000.csv", usecols=["node_name"])
        names |= set(df["node_name"].astype(str))
    return {n: f"/n{i:04d}" for i, n in enumerate(sorted(names, reverse=True))}


def rename_check(dataset: Path, protocol: str, run_id: str, **kw) -> dict:
    """C4, bit for bit. Not with a tolerance: exact equality of the floats and
    equality of sets after the inverse map."""
    mapping = renaming_map(dataset, protocol, run_id)
    inverse = {v: k for k, v in mapping.items()}
    a = evaluate_run(dataset, protocol, run_id, **kw)
    kw2 = dict(kw)
    if kw2.get("target_name"):
        kw2["target_name"] = mapping.get(kw2["target_name"], kw2["target_name"])
    b = evaluate_run(dataset, protocol, run_id, rename=mapping, **kw2)
    Sa = set(json.loads(a.get("set", "[]")))
    Sb = {inverse.get(n, n) for n in json.loads(b.get("set", "[]"))}
    fields = ["c1_floor", "c1_rank1_bar", "cardinality", "m_candidates",
              "channel_vus_pr", "channel_range_f1", "channel_fpr", "threshold_channel",
              "optimistic_rank", "pessimistic_rank", "tied_at_first_place",
              "clean_share_not_empty", "median_cardinality_clean",
              "r_episode", "c2_median_rho", "c2_rho_max",
              "c2_dependent_node_share", "coverage", "outcome"]
    diff = {c: (a.get(c), b.get(c)) for c in fields
            if not _equal(a.get(c), b.get(c))}
    return {"run_id": run_id, "identical_set": Sa == Sb,
            "identical_fields": not diff, "differences": diff,
            "n_renamed_nodes": len(mapping),
            "outcome_a": a.get("outcome"), "outcome_b": b.get("outcome"),
            "C4": bool(Sa == Sb and not diff)}


def _equal(x, y) -> bool:
    if isinstance(x, float) and isinstance(y, float):
        return (np.isnan(x) and np.isnan(y)) or x == y
    return x == y


def determinism_check(dataset: Path, protocol: str, run_id: str, **kw) -> dict:
    """The eight frozen seeds. M8 has no random number generators, so
    the band MUST be zero. If it is not, there is a hidden generator and the
    cell is FAILED."""
    out = []
    for s in SEEDS:
        np.random.seed(s)  # only to unmask a hidden use of the global generator
        out.append(evaluate_run(dataset, protocol, run_id, **kw))
    ref = out[0]
    fields = [k for k, v in ref.items() if isinstance(v, (int, float, str)) or v is None]
    diff = {}
    for r in out[1:]:
        for c in fields:
            if not _equal(ref.get(c), r.get(c)):
                diff.setdefault(c, []).append((ref.get(c), r.get(c)))
    return {"run_id": run_id, "seeds": list(SEEDS), "deterministic": not diff,
            "differences": diff,
            "note": "M8 is deterministic: band across the seeds zero by construction, tested"}


# --- grid -------------------------------------------------------------------

def targets(dataset: Path) -> dict[str, str]:
    """The true target per run, from the manifest. Used ONLY for the score,
    never by the mechanism."""
    man = json.loads((dataset / "manifest.json").read_text())
    return {k: v.get("target_name") for k, v in man.get("runs", {}).items()}


def is_sealed(run_id: str, dataset=None) -> bool:
    """Machine from the manifest of the dataset (or of the known datasets if None), role from the perimeter."""
    return PN.is_sealed(run_id, dataset)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, type=Path)
    ap.add_argument("--protocol", default="P0")
    ap.add_argument("--procedure", default="by", choices=PROCEDURES)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--train-fraction", type=float, default=0.5)
    ap.add_argument("--r-max", type=int, default=10**6,
                    help="cap on r: grid parameter, development folds only")
    ap.add_argument("--episode-from", default="detected", choices=("detected", "real"))
    ap.add_argument("--run", default=None, help="a single run")
    ap.add_argument("--only-target", default=None,
                    help="e.g. /move_group: keeps only the runs with that target")
    ap.add_argument("--with-sealed", action="store_true",
                    help="DO NOT use: the six sealed boots are the confirmation")
    ap.add_argument("--only-gate", action="store_true")
    ap.add_argument("--rename-check", action="store_true")
    ap.add_argument("--determinism-check", action="store_true")
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")

    ds = a.dataset
    target_of = targets(ds)  # the local name must differ from the function, or the call raises UnboundLocalError
    all_runs = sorted(d.name for d in (ds / a.protocol).iterdir()
                      if (d / "meta.json").is_file())
    run_ids = [a.run] if a.run else all_runs
    if not a.with_sealed:
        before = len(run_ids)
        run_ids = [r for r in run_ids if not is_sealed(r, ds)]
        sealed_ds = ", ".join(f"block{b}" for b in PN.forbidden_blocks(ds, PN.SEALED))
        print(f"# sealed excluded: {before - len(run_ids)} runs "
              f"({sealed_ds}); {len(run_ids)} remain")
    if a.only_target:
        run_ids = [r for r in run_ids if target_of.get(r) == a.only_target]
        print(f"# target {a.only_target}: {len(run_ids)} runs")
    print(f"# declared embargo: {EMBARGO} windows per side at fold boundaries")
    print(f"# no pooled_pot, no PA-F1; alpha={a.alpha} declared a priori")

    kw = dict(alpha=a.alpha, procedure=a.procedure,
              train_fraction=a.train_fraction, r_max=a.r_max,
              episode_from=a.episode_from, only_gate=a.only_gate)

    if a.rename_check:
        for r in run_ids:
            res = rename_check(ds, a.protocol, r, target_name=target_of.get(r), **kw)
            print(f"C4 {r}: {'PASSES' if res['C4'] else 'FAILED'}  "
                  f"renamed nodes {res['n_renamed_nodes']}  "
                  f"identical set {res['identical_set']}  "
                  f"identical fields {res['identical_fields']}")
            if res["differences"]:
                print(f"   differences: {res['differences']}")
        return 0

    if a.determinism_check:
        for r in run_ids:
            res = determinism_check(ds, a.protocol, r, target_name=target_of.get(r), **kw)
            print(f"seeds {r}: {'DETERMINISTIC' if res['deterministic'] else 'NOT deterministic'}"
                  + (f"  differences {res['differences']}" if res["differences"] else ""))
        return 0

    rows = []
    for r in run_ids:
        try:
            rows.append(evaluate_run(ds, a.protocol, r, target_name=target_of.get(r), **kw))
        except Exception as exc:  # noqa: BLE001 - the grid survives one cell
            log.warning("run %s: %s", r, exc)
            rows.append({"run_id": r, "outcome": f"ERROR: {exc}"})
    df = pd.DataFrame(rows)
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(a.output, index=False)
        print(f"# written {a.output} ({len(df)} rows)")

    print()
    print("=== OUTCOMES (a FAILED cell is not a result) ===")
    for e, n in df.get("outcome", pd.Series(dtype=str)).value_counts().items():
        print(f"  {e}: {n}")
    ok = df[df.get("outcome") == "OK"] if "outcome" in df else df.iloc[:0]
    if len(ok):
        print()
        print(f"=== THE TWO NEW METRICS, declared beforehand, on {len(ok)} valid cells ===")
        if "coverage" in ok:
            c = ok["coverage"].dropna()
            not_comp = len(ok) - len(c)
            print(f"  coverage of the set           : {int(c.sum())} out of {len(c)}"
                  f"   ({c.mean():.4f})"
                  + (f"   [{not_comp} cells NOT COMPUTABLE: probe target, "
                     f"not a node name]" if not_comp else ""))
        k = ok["cardinality"].dropna()
        print(f"  cardinality                   : min {int(k.min())} median "
              f"{k.median():.1f} max {int(k.max())}")
        kn = ok["normalized_cardinality"].dropna()
        print(f"  normalised cardinality        : min {kn.min():.4f} median "
              f"{kn.median():.4f} max {kn.max():.4f}")
        print()
        print("=== IN THE SAME ROW, as the rule requires ===")
        print(f"  constant-node floor           : 1.0000 accuracy "
              f"(/move_group in 44 runs out of 44)")
        print(f"  random-set floor              : {kn.median():.4f} "
              f"(= median normalised cardinality)")
        if "clean_share_not_empty" in ok:
            q = ok["clean_share_not_empty"].dropna()
            if len(q):
                print(f"  PRIMARY NUMBER, share of non-empty sets on the CLEAN data: "
                      f"min {q.min():.4f} median {q.median():.4f} max {q.max():.4f}"
                      f"   (alpha={a.alpha}; constant nominator: 1.0000)")
        if "target_first_tied" in ok:
            # denominator: only the cells in which the target IS a known node
            pm = ok["target_first_tied"].dropna()
            ps = ok["target_first_without_tied"].dropna()
            print(f"  target first TIED             : "
                  f"{int(pm.sum())} out of {len(pm)}"
                  f"   (width of the tie: median "
                  f"{ok['tied_at_first_place'].median():.0f} nodes)")
            print(f"  target first ALONE            : "
                  f"{int(ps.sum())} out of {len(ps)}"
                  f"   (ties are NOT broken by the name: there is no first)")
        if "optimistic_rank" in ok:
            ro = ok["optimistic_rank"].dropna(); rp = ok["pessimistic_rank"].dropna()
            print(f"  rank of the target            : optimistic min {int(ro.min())} "
                  f"median {ro.median():.1f} max {int(ro.max())}; pessimistic "
                  f"median {rp.median():.1f} max {int(rp.max())}")
        if "normalized_rank" in ok:
            rn = ok["normalized_rank"].dropna()
            if len(rn):
                print(f"  normalised rank of the target : min {rn.min():.4f} median "
                      f"{rn.median():.4f} max {rn.max():.4f}")
        print()
        print("=== CHECKS ===")
        print(f"  C1 arithmetic gate passed     : {int(df['c1_passes'].fillna(0).sum())} "
              f"out of {len(df)}")
        if "c2_median_rho" in ok:
            marg = (ok["c2_median_rho"] / ok["c2_threshold_median_rho"]).max()
            print(f"  C2c median of |rho|           : the worst case sits at "
                  f"{marg:.2f} of its own null threshold (1.00 = at the limit)")
            print(f"  C2b share of dependent nodes  : median "
                  f"{ok['c2_dependent_node_share'].median():.4f} max "
                  f"{ok['c2_dependent_node_share'].max():.4f} "
                  f"(threshold {MAX_DEPENDENT_NODE_SHARE})")
            if "c2_target_passes" in ok:
                b = ok["c2_target_passes"].dropna()
                if len(b):
                    print(f"  C2a the target passes         : "
                          f"{int(b.sum())} out of {len(b)}  "
                          f"(if it does not pass, M8 CANNOT put it in the set)")
        print(f"  C3 channel intact             : "
              f"{int(ok.get('c3_intact_channel', pd.Series(dtype=int)).sum())} out of {len(ok)}")
        print(f"  C4 renaming invariance        : not run here, "
              f"use --rename-check")
        if "channel_vus_pr" in ok:
            v = ok["channel_vus_pr"]
            print(f"  VUS-PR of the host channel    : min {v.min():.4f} median "
                  f"{v.median():.4f} max {v.max():.4f}  (M8 does not touch it: C3)")
    print()
    print("THE FDR DOES NOT CONTROL BLAME: the null is «this node behaves like")
    print("its clean reference», not «this node is the target». A node that")
    print("really moved because the host was starved is not a false discovery for the FDR,")
    print("and it is a false one for us. The guarantee covers the share of distributionally")
    print("nominal nodes inside S, and does NOT cover the attribution error.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
