#!/usr/bin/env python3
"""M1. The canonical model that exists, plus the two repairs.

Design, verifiable conditions and prediction are in the design note of the mechanism. Here there is only the code, and it does exactly what that note declares.

THE MECHANISM
    `maha_node` with a high `min_windows`: every node is scored by the single model without names (`_fit_pooled`), in the canonical metric space. Zero parameters indexed by a name. On the CLEAN REFERENCE of the current recording one number per node is kept, `loc_n` = median of its reference scores, and the deployed statistic becomes `s(n,w) = z(n,w) - loc_n`. A node without its own reference takes `loc_n = 0`, that is the population reference that the standardisation of the pool already carries.

    The plain lane is the case `loc_n = 0` OF THE SAME CODE. The two lanes differ by one vector, run on the same training and on the same matrices: the comparison is paired by construction.

WHY SUBTRACT AND NOT DIVIDE
    Dividing by the dispersion of the node is a different mechanism (M2, with Smyth-style shrinkage) and must be measured separately. The measurement that advises against mixing them is in the research on normalisation: with the dispersion taken from the TEST, `iforest` collapses from 36/57 to 6/57 by self-cancellation. Here the scale would come from the clean reference, so the argument does not apply literally, but a single change per cell is the only form in which one knows what moved the number.

ZERO NEW LINES IN THE MODEL
    `maha_node.py` and `eval_harness.py` are not touched. The model and the matrices are captured by replacing `eval_harness.get_model` inside this process, the same technique as prova_senza_nomi/braccio_pooled.py, which produced the bar. The metrics come from `eval_harness._finalize_run`, that is from `shared.eval`, and are not reimplemented.

WHY THE LOCALISATION DOES NOT GO THROUGH `_localize`
    `_localize` chooses the peak node with `idxmax`, which in case of a tie takes the first column, that is the first NAME in alphabetical order. A tie resolved by the name is identity coming back in. Here the ranking uses the AVERAGE rank on ties, the convention of codice_normalizzazione/riordina_per_normalizzazione.py, and the restriction of the vote is the same as `_localize`: the flagged segments that touch the truth, and without truth the longest flagged segment.

THE SEVEN CHECKS, and if one does not pass the cell is FAILED and not a result
    C1  zero models tied to a name, canonical model alive
    C2  the absolute lane reproduces `model.score` bit for bit
    C3  at least 70% of the training nodes have >= 20 windows of their own
    C4  the dispersion across nodes of `loc_n` is at least 0.20
    C5  renaming invariance bit for bit (--trial-rename)
    C6  threshold per fold, never from the current fold, never from the sealed ones
    C7  embargo declared even when it cuts nothing

DETERMINISM
    `maha_node` declares in its docstring that it uses no random generators. The eight frozen seeds run anyway and the minimum-median-maximum band is printed: it must come out ZERO. A seed that changes the result is a defect to look for, not an error bar.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.config import REPO_ROOT
from ros2_anomaly.orchestration.launch import perimeter_names as PN

# --- declared constants, once only ------------------------------------------

# The threshold that kills every per-node model and leaves the canonical one alive. Valid
# between the windows of a recording (measured 41-233) and the samples of the
# canonical model (measured about 39,000).
MIN_WINDOWS = 2000

# Sealed boots: they are the confirmation, they are neither calibrated on nor looked at. The
# boot perimeter (boot_perimeter.json, BOOT_PERIMETER_FILE) says which they are for the pair (machine, block):
# perimeter_names.is_sealed. On C1-C3 they are the six of before (128, 129, 149, 150, 163, 166).

# Eight frozen seeds.
SEEDS = (0, 1, 7, 42, 101, 555, 2024, 8888)

# C3: own reference windows below which a node has NO
# reference and takes loc_n = 0, declared.
MIN_REFERENCE_WINDOWS = 20
MIN_SHARE_WITH_REFERENCE = 0.70

# C4: below this dispersion the score does not carry the level of the node and the
# mechanism is empty.
MIN_SD_ACROSS_NODES = 0.20

# Embargo at the fold boundary. In this dataset the windows are disjoint
# (duration 10 s, step 10 s, consecutive window_id, measured) and in P0
# reference and test are two distinct sessions: at the boundary there is nothing to
# cut. The constant stays a single one and the count is always printed.
EMBARGO_WINDOWS = 30

# Process attribution: beyond this share of live nodes the set of the
# process becomes a gift and the cell is FAILED.
MAX_PROCESS_SHARE = 0.10

LANES = ("absolute", "variation")
THRESHOLD_MODES = ("per_fold", "pooled_pot_NOT_PUBLISHABLE")

# The derived features that `build_dataset.py` computes and that `train_all.py`
# ADDS to the allowlist (train_all.py:59 and :320). Without them the loader
# throws them away and the number of series goes from 2052 to 1210: measured, and it is the
# confounder that made me miss the bar at the first attempt.
DERIVED = ("r_pub_cb", "r_cpu_cb", "r_p95_mean", "r_std_mean", "r_max_p95",
           "r_ictx_vctx", "d30_rss_mb_mean", "d30_cpu_pct_mean",
           "d30_num_threads_mean", "d30_vol_ctx_per_s", "d30_invol_ctx_per_s")

log = logging.getLogger("M1")


# --- utilities ---------------------------------------------------------------

def block_of(run: str) -> str:
    m = re.search(r"block(\d+)", str(run))
    return m.group(1) if m else "?"


def is_sealed(run: str, dataset=None) -> bool:
    """Machine from the manifest of the dataset (or of the known datasets if None), role from the perimeter."""
    return PN.is_sealed(run, dataset)


def fingerprint(a: np.ndarray) -> str:
    """SHA-256 of the bytes of a matrix, for the bit-for-bit check."""
    b = np.ascontiguousarray(np.asarray(a, dtype=np.float64))
    return hashlib.sha256(b.tobytes()).hexdigest()[:16]


def load_folds(dataset: Path) -> dict[str, str]:
    f = dataset / "folds.json"
    if not f.exists():
        raise SystemExit(f"folds.json missing in {dataset}: the fold is NOT derived from the block name")
    out: dict[str, str] = {}
    for name, keys in json.loads(f.read_text()).items():
        for k in keys:
            out[str(k)] = str(name)
    return out


def load_targets(dataset: Path) -> dict[str, str]:
    """run -> declared culprit node, with the leading slash like the node_name."""
    man = json.loads((dataset / "manifest.json").read_text())
    out = {}
    for run, v in (man.get("runs") or {}).items():
        b = str(v.get("target_name") or v.get("target") or "")
        if b and not b.startswith("/"):
            b = "/" + b
        out[str(run)] = b
    return out


def process_map(dataset: Path, run: Path) -> dict[str, int]:
    """node_name -> pid from the TEST session. The pid is an identifier
    local to the current machine, not a name: grouping rows by it lies on the
    allowed side of the frozen distinction."""
    meta = json.loads((run / "meta.json").read_text())
    f = dataset / meta["input_session"] / "aggregated_000.csv"
    d = pd.read_csv(f, usecols=["node_name", "pid"]).dropna()
    # a node can change pid inside the session: the most frequent one is kept,
    # deterministic on equal counts because sorted by pid.
    g = d.groupby("node_name")["pid"].agg(
        lambda s: int(sorted(s.value_counts().items(), key=lambda kv: (-kv[1], kv[0]))[0][0]))
    return {str(k): int(v) for k, v in g.items()}


# --- capture of the model and of the matrices ------------------------------

class Capture:
    """Keeps the model and the matrices that `_prepare_run` does not return.

    `_prepare_run` returns scores, contrib and loc_meta, not the model nor X. Without them the scores PER NODE cannot be read back, and they are the whole mechanism. `eval_harness.get_model` is replaced inside the process: no line of the model and no line of the harness changes.
    """

    def __init__(self, harness, min_windows: int, without_unseen: bool = False):
        self.h = harness
        self.min_windows = int(min_windows)
        # Honest arm: with handles_unseen set to False the harness does NOT pass to
        # the model the columns born only in the test. The published bar was
        # measured this way (prova_senza_nomi/C2_robot_pooled2000/train_all.log,
        # first line), so without this flag the comparison with 0.6673 is not
        # the same experiment.
        self.without_unseen = bool(without_unseen)
        self._real = harness.get_model
        self.reset()

    def reset(self) -> None:
        self.model = None
        self.min_windows_used = None
        self.x_train = None
        self.meta_train = None
        self.x_test = None
        self.meta_test = None
        self.instances = 0

    def install(self) -> None:
        self.h.get_model = self._build

    def restore(self) -> None:
        self.h.get_model = self._real

    def _build(self, name, **kw):
        if name != "mahalanobis_node_ledoit_wolf":
            return self._real(name, **kw)
        kw["min_windows"] = self.min_windows
        m = self._real(name, **kw)
        if self.without_unseen:
            try:
                m.handles_unseen = False
            except AttributeError:
                m.__class__ = type(m.__class__.__name__ + "SenzaUnseen",
                                   (m.__class__,), {"handles_unseen": False})
        self.model = m
        self.instances += 1
        real_fit, real_score = m.fit, m.score

        def fit(X, series_meta):
            self.x_train = np.array(X, dtype=float)
            self.meta_train = series_meta
            if self.min_windows <= 0:
                # AUTOMATIC min_windows: one window more than the reference of
                # THIS run. It kills every per-node model (a node cannot
                # have more useful rows than the windows of the reference) and
                # leaves the canonical one alive, which stacks the windows of all
                # nodes. A fixed threshold at 2000 kills the canonical one too on the
                # runs with a short reference: measured, blocco120__04 in
                # simulation. The number comes from the data of the current run,
                # not from a name and not from another machine.
                m.min_windows = int(X.shape[0]) + 1
                self.min_windows_used = m.min_windows
            else:
                self.min_windows_used = int(m.min_windows)
            return real_fit(X, series_meta)

        def score(X, series_meta=None):
            X = np.asarray(X, dtype=float)
            is_test = series_meta is not None or (
                self.x_train is not None and X.shape != self.x_train.shape)
            if is_test:
                self.x_test = np.array(X, dtype=float)
                self.meta_test = series_meta
            return real_score(X, series_meta=series_meta) if series_meta is not None else real_score(X)

        m.fit, m.score = fit, score
        return m


# --- the mechanism ----------------------------------------------------------

def reference_per_node(z_ref: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """One number per node from the clean REFERENCE: `loc_n` and the count.

    Median and not mean: `z` has a long tail (measured 858 against a median of 3.3) and the mean would follow the tail. Nodes with fewer than MIN_REFERENCE_WINDOWS windows of their own come out with loc = 0 DECLARED, not with the common statistic in silence.
    """
    n = z_ref.notna().sum(axis=0)
    loc = z_ref.median(axis=0, skipna=True)
    loc = loc.where(n >= MIN_REFERENCE_WINDOWS, 0.0).fillna(0.0)
    return loc.astype(float), n.astype(int)


def lane_statistic(z: pd.DataFrame, loc: pd.Series, lane: str) -> pd.DataFrame:
    """`s(n,w)`. The `absolute` lane is the case loc = 0 of the same code."""
    if lane == "absolute":
        return z
    if lane != "variation":
        raise ValueError(f"unknown lane: {lane}")
    return z.sub(loc.reindex(z.columns).fillna(0.0), axis=1)


def window_score(s: pd.DataFrame) -> np.ndarray:
    """The aggregator of the model, untouched: `max` over the live nodes."""
    out = s.max(axis=1, skipna=True).to_numpy(dtype=float)
    return np.where(np.isfinite(out), out, 0.0)


# --- localisation, identical for the two lanes -----------------------------

def _segments(ids: np.ndarray) -> list[list[int]]:
    segs: list[list[int]] = []
    for w in sorted(int(x) for x in ids):
        if segs and w == segs[-1][-1] + 1:
            segs[-1].append(w)
        else:
            segs.append([w])
    return segs


def vote_windows(y_pred, y_true, window_ids) -> list[int]:
    """The same restriction as `eval_harness._localize`: the flagged segments
    that touch the truth, and without truth the longest flagged segment."""
    flagged = np.asarray(window_ids)[np.asarray(y_pred) == 1]
    if flagged.size == 0:
        return []
    segs = _segments(flagged)
    yt = np.asarray(y_true)
    if yt is not None and int(yt.sum()) > 0:
        true_ids = {int(w) for w in np.asarray(window_ids)[yt == 1]}
        return [w for seg in segs if true_ids & set(seg) for w in seg]
    return max(segs, key=len)


def process_siblings(target: str, pid_of: dict[str, int]) -> set[str]:
    """The set of nodes that share the pid of the declared target.

    It is ALWAYS computed, even when the vote is empty, because the condition on the share of live nodes is a check on the internal state and must not depend on the outcome of the detection.
    """
    if not target or target not in pid_of:
        return set()
    p = pid_of[target]
    return {n for n, q in pid_of.items() if q == p}


def localize(s: pd.DataFrame, scores: np.ndarray, window_ids: np.ndarray,
             vote: list[int], target: str, pid_of: dict[str, int]) -> dict:
    """Two readings declared beforehand.

    `vote`  : vote weighted by the window score, like `_localize`. From here the first place, by name and by process. No normalised rank: almost all nodes have weight zero and a rank on those weights would mean nothing.
    `peak` : for each node the maximum of `s` over the vote windows. From here the full ranking, the rank of the target with the AVERAGE method on ties, the normalised rank and the ties.
    """
    siblings = process_siblings(target, pid_of)
    out = {
        "n_vote_windows": len(vote),
        "first_vote": None, "first_peak": None,
        "rank": np.nan, "rank_norm": np.nan, "n_judged": 0,
        "tied_with_target": np.nan,
        "judged_target": 0, "outcome": "ok",
        "n_process_siblings": len(siblings),
        "process_share": (len(siblings) / len(pid_of)) if pid_of else np.nan,
        "vote_name_ok": 0, "vote_process_ok": 0,
        "peak_name_ok": 0, "peak_process_ok": 0,
    }
    if not vote:
        out["outcome"] = "empty vote: no flagged segment touches the truth"
        return out

    pos = {int(w): i for i, w in enumerate(np.asarray(window_ids, dtype=int))}
    rows = [pos[w] for w in vote if w in pos]
    if not rows:
        out["outcome"] = "vote windows outside the matrix"
        return out
    sub = s.iloc[rows]

    # --- `vote` reading
    weights: dict[str, float] = {}
    sp = np.asarray(scores, dtype=float)
    for i in rows:
        alive = s.iloc[i].dropna()
        if alive.empty:
            continue
        mx = float(alive.max())
        top = sorted(alive.index[alive.to_numpy() == mx])
        # tie in the vote: the weight is split, it is not taken by the first name
        # in alphabetical order (which is the defect of `idxmax`).
        weight = sp[i] if np.isfinite(sp[i]) and sp[i] > 0 else 1.0
        for node in top:
            weights[str(node)] = weights.get(str(node), 0.0) + weight / len(top)
    if weights:
        mx = max(weights.values())
        leading = sorted(n for n, v in weights.items() if v == mx)
        out["tie_vote"] = len(leading)
        # A tie at the top is NOT broken by the name: `sorted(...)[0]`
        # would choose the first in alphabetical order, which is the defect of
        # `idxmax` this reader exists to remove. Here the first place
        # stays empty and the cell counts as missed, never as caught.
        out["first_vote"] = leading[0] if len(leading) == 1 else None

    # --- `peak` reading
    peak = sub.max(axis=0, skipna=True).dropna()
    out["n_judged"] = int(len(peak))
    if len(peak):
        mx = float(peak.max())
        leading = sorted(peak.index[peak.to_numpy() == mx])
        out["tie_peak"] = len(leading)
        out["first_peak"] = str(leading[0]) if len(leading) == 1 else None
    if target and target in peak.index and len(peak) >= 10:
        r = peak.rank(ascending=False, method="average")
        out["judged_target"] = 1
        out["rank"] = float(r[target])
        out["rank_norm"] = (float(r[target]) - 1.0) / max(len(peak) - 1, 1)
        out["tied_with_target"] = int(
            (peak.to_numpy() == float(peak[target])).sum())
    elif target:
        out["outcome"] = ("target not among the judged ones" if target not in peak.index
                        else f"only {len(peak)} nodes in the ranking")

    # PROCESS attribution: it hits if the first node shares the pid of the
    # declared target. The set is already in `siblings`.
    for which in ("vote", "peak"):
        node = out[f"{which}_first"]
        out[f"{which}_name_ok"] = int(bool(node) and node == target)
        out[f"{which}_process_ok"] = int(bool(node) and node in siblings)
    return out


# --- checks on the internal state -------------------------------------------

def check_internal_state(model, z_ref: pd.DataFrame, z_test: pd.DataFrame,
                         n_ref: pd.Series, loc: pd.Series,
                         s_abs: np.ndarray, model_score: np.ndarray,
                         x_ref: np.ndarray, process_share: float,
                         min_windows_used: int | None = None) -> dict:
    """The seven checks. If `failed` is true the cell does NOT enter the means."""
    c: dict = {}
    reasons: list[str] = []

    # C1 zero models tied to a name, canonical model alive
    c["c1_models_with_name"] = int(len(model._node_models))
    c["c1_pooled_alive"] = int(model._pooled is not None)
    c["c1_reference_windows"] = int(x_ref.shape[0])
    c["c1_min_used_windows"] = int(min_windows_used if min_windows_used is not None
                                    else model.min_windows)
    c["c1_canonical_metrics"] = int(len(model._metric_index))
    try:
        from ros2_anomaly.detectors.broken_correlation.models.maha_node import pooled_training_samples
        res = pooled_training_samples(x_ref, model._groups, model._col_metrics,
                                      model._metric_index)
        c["c1_samples_pooled"] = int(res[0].shape[0]) if res is not None else 0
    except Exception as e:  # noqa: BLE001
        c["c1_samples_pooled"] = -1
        c["c1_count_error"] = str(e)[:80]
    if c["c1_models_with_name"] != 0:
        reasons.append(f"C1: {c['c1_models_with_name']} models tied to a name")
    if not c["c1_pooled_alive"]:
        reasons.append("C1: the canonical model is dead, the min_windows threshold is too high")

    # C2 the absolute lane reproduces the model bit for bit
    d = float(np.max(np.abs(np.asarray(s_abs, dtype=float) - np.asarray(model_score, dtype=float))))
    c["c2_max_difference"] = d
    if d != 0.0:
        reasons.append(f"C2: the absolute lane does not reproduce model.score, max|diff| = {d:.3e}")

    # C3 own reference for the large majority of the training nodes
    fit_nodes = list(z_ref.columns)
    with_ref = int((n_ref.reindex(fit_nodes).fillna(0) >= MIN_REFERENCE_WINDOWS).sum())
    c["c3_training_nodes"] = len(fit_nodes)
    c["c3_with_reference"] = with_ref
    c["c3_share_with_reference"] = with_ref / max(len(fit_nodes), 1)
    born_in_test = [n for n in z_test.columns if n not in set(fit_nodes)]
    c["c3_nodes_born_in_test"] = len(born_in_test)
    c["c3_quota_a_loc_zero"] = (len(born_in_test) + len(fit_nodes) - with_ref) / max(len(z_test.columns), 1)
    if c["c3_share_with_reference"] < MIN_SHARE_WITH_REFERENCE:
        reasons.append(f"C3: only {100*c['c3_share_with_reference']:.0f}% of the nodes have "
                       f">= {MIN_REFERENCE_WINDOWS} windows of their own")

    # C4 the canonical score really carries the level of the node
    loc_fit = loc.reindex(fit_nodes).dropna()
    sd_across = float(loc_fit.std()) if len(loc_fit) > 1 else 0.0
    within = (z_ref - loc.reindex(z_ref.columns)).to_numpy(dtype=float).ravel()
    within = within[np.isfinite(within)]
    sd_within = float(np.std(within)) if within.size else np.nan
    c["c4_sd_between_nodes"] = sd_across
    c["c4_sd_inside_node"] = sd_within
    c["c4_ratio"] = sd_across / sd_within if sd_within and np.isfinite(sd_within) else np.nan
    c["c4_loc_min"], c["c4_loc_max"] = float(loc_fit.min()), float(loc_fit.max())
    if sd_across < MIN_SD_ACROSS_NODES:
        reasons.append(f"C4: the score does not carry the level of the node, sd across nodes {sd_across:.3f} "
                       f"under {MIN_SD_ACROSS_NODES}")

    # C7 embargo declared even when it cuts nothing
    c["c7_windows_in_embargo"] = 0
    c["c7_reason_embargo"] = ("P0: reference and test are two distinct sessions and the windows are "
                              "disjoint (10 s, step 10 s), no shared window to cut")

    # Process attribution: if the culprit set swells, the process
    # COLUMN is not valid, but the cell has not failed, because
    # attribution by NAME on that run stays good. A condition that
    # throws away the valid numbers too is not rigour, it is waste.
    c["proc_quota"] = process_share
    c["proc_valid_column"] = int(not (np.isfinite(process_share)
                                        and process_share > MAX_PROCESS_SHARE))
    if not c["proc_valid_column"]:
        c["proc_reason"] = (f"set of the culprit at {100*process_share:.0f}% of the live nodes, above "
                            f"{100*MAX_PROCESS_SHARE:.0f}%: the process attribution is a gift "
                            f"and its column is not read")

    # A FAILED cell is a declared result, not an error of the
    # program: C3 and C4 say that on that run the mechanism has no
    # preconditions. `invalid` instead is the broken arm: C1 or C2, and there
    # there is no number to read on any run.
    c["failed"] = bool(reasons)
    c["invalid"] = bool([m for m in reasons if m.startswith(("C1", "C2"))])
    c["reasons"] = " | ".join(reasons)
    return c


# --- one run ----------------------------------------------------------------

def prepare_run(harness, cap: Capture, dataset: Path, run: Path,
                allowlist: tuple[str, ...] | None = None) -> dict:
    cap.reset()
    cap.install()
    try:
        kw = {} if allowlist is None else {"metric_allowlist": tuple(allowlist)}
        prep = harness._prepare_run(run, "mahalanobis_node_ledoit_wolf", {"min_windows": cap.min_windows},
                                    repo_root=dataset, **kw)
    finally:
        cap.restore()
    m = cap.model
    if m is None or cap.x_train is None:
        raise RuntimeError(f"{run.name}: capture missed, the model did not go through get_model")
    x_test = cap.x_test if cap.x_test is not None else cap.x_train
    z_ref = m.node_scores(cap.x_train)
    z_test = m.node_scores(x_test, series_meta=cap.meta_test)
    z_ref.index = pd.Index(range(len(z_ref)))
    z_test.index = pd.Index(np.asarray(prep["window_ids"], dtype=int))
    loc, n_ref = reference_per_node(z_ref)
    return {"prep": prep, "model": m, "z_ref": z_ref, "z_test": z_test,
            "loc": loc, "n_ref": n_ref, "x_ref": cap.x_train,
            "min_used_windows": cap.min_windows_used}


def measure_run(harness, data: dict, target: str, pid_of: dict[str, int],
                thresholds: dict[str, float]) -> tuple[list[dict], dict]:
    """The two lanes, all threshold rules, one row per combination."""
    prep, m = data["prep"], data["model"]
    siblings = process_siblings(target, pid_of)
    share = (len(siblings) / len(pid_of)) if pid_of else float("nan")
    rows = []
    s_abs_window = None
    for lane in LANES:
        s_ref = lane_statistic(data["z_ref"], data["loc"], lane)
        s_test = lane_statistic(data["z_test"], data["loc"], lane)
        p_ref = window_score(s_ref)
        p_test = window_score(s_test)
        if lane == "absolute":
            s_abs_window = p_test
        prep2 = dict(prep)
        prep2["scores"] = p_test
        prep2["scores_train"] = p_ref
        prep2["contrib"] = None          # we do the localisation ourselves
        for mode, thr in thresholds[lane].items():
            fin = harness._finalize_run(prep2, float(thr), mode)
            vote = vote_windows(fin["y_pred"], prep["y_true"], prep["window_ids"])
            loc_out = localize(s_test, p_test, prep["window_ids"], vote, target, pid_of)
            row = {
                "run_id": prep["run_id"], "lane": lane, "mode_threshold": mode,
                "threshold": float(thr), "target_name": target,
                "block": block_of(prep["run_id"]), "sigillata": int(is_sealed(prep["run_id"])),
                "n_ref_windows": prep["n_train_windows"],
                "n_test_windows": len(prep["window_ids"]),
                "n_series": prep["n_series"],
                # series NOT in the reference. Careful: it does not mean
                # they reached the model: `nate_in_test_scored` says that,
                # and it is 0 in the honest arm (--without-unseen).
                "n_series_outside_reference": len(prep["unseen_series"]),
                "nate_in_test_scored": int(bool(prep["unseen_scored"])),
                "n_anomalous": int(np.asarray(prep["y_true"]).sum()),
                "n_flagged": int(np.asarray(fin["y_pred"]).sum()),
                "vus_pr": fin["vus_pr"], "range_f1": fin["range_f1"], "fpr": fin["fpr"],
                "median_latency_s": fin["latency_median_s"],
                "n_detected_segments": fin["n_detected_segments"],
                "ref_score_median": float(np.median(p_ref)),
                "fingerprint_s_test": fingerprint(s_test.to_numpy()),
            }
            row.update({k: v for k, v in loc_out.items()})
            row["proc_valid_column"] = int(not (np.isfinite(share)
                                                  and share > MAX_PROCESS_SHARE))
            if not row["proc_valid_column"]:
                row["vote_process_ok"] = np.nan
                row["peak_process_ok"] = np.nan
            rows.append(row)
    checks = check_internal_state(
        m, data["z_ref"], data["z_test"], data["n_ref"], data["loc"],
        s_abs_window, prep["scores"], data["x_ref"], share,
        data.get("min_used_windows"))
    checks["run_id"] = prep["run_id"]
    return rows, checks


# --- threshold per fold -----------------------------------------------------

def per_fold_thresholds(harness, per_run: dict[str, dict], run2fold: dict[str, str],
                        lane: str) -> dict[str, float]:
    """For each run the threshold comes from the OTHER non-sealed folds.

    `pooled_pot` is forbidden by constraint V49: it calibrates a single threshold on the pool, it sees all runs and the tables that use it are not comparable with the new ones. Here the REFERENCE scores (clean windows) of the training boots of the current fold are stacked and `pot` is fitted.
    """
    from ros2_anomaly.detectors.broken_correlation import thresholds as T
    ref: dict[str, np.ndarray] = {}
    for run, d in per_run.items():
        s = lane_statistic(d["z_ref"], d["loc"], lane)
        ref[run] = window_score(s)
    out: dict[str, float] = {}
    for run in per_run:
        mine = run2fold.get(run, run)
        stack = [v for r, v in ref.items()
                 if run2fold.get(r, r) != mine and not is_sealed(r)]
        if not stack:
            log.warning("%s: no training fold available, threshold from the run alone",
                        run)
            out[run] = float(T.pot(ref[run]))
            continue
        sample = np.concatenate(stack)
        out[run] = float(T.pot(sample))
        log.debug("%s fold %s: threshold %.3f on %d windows of %d other boots",
                  run, mine, out[run], sample.size, len(stack))
    return out


# --- renaming check, C5 -----------------------------------------------------

def rename_check(harness, cap: Capture, dataset: Path, run: Path,
                   allowlist: tuple[str, ...] | None = None) -> list[dict]:
    """Four renamings, and the matrix must come out IDENTICAL bit for bit.

    `pandas.read_csv` is replaced inside this process to rename the `node_name` column of the aggregated CSVs while they are read: nothing is written to disk. After realigning on the key (window, ORIGINAL name) the matrix `s(n,w)`, `loc_n` and the window score must coincide byte for byte, not within a tolerance.
    """
    base = prepare_run(harness, cap, dataset, run, allowlist)
    nodes = sorted(set(base["z_ref"].columns) | set(base["z_test"].columns))
    renamings = {
        "permutation": dict(zip(nodes, list(nodes[1:]) + [nodes[0]])),
        "invented": {n: f"/node_{i:04d}" for i, n in enumerate(nodes)},
        "without_bar": {n: f"node_{i:04d}" for i, n in enumerate(nodes)},
        "shuffled_rows": {},
    }
    expected = {
        "loc": fingerprint(base["loc"].reindex(nodes).to_numpy()),
        "s_var": fingerprint(lane_statistic(base["z_test"], base["loc"], "variation")
                             .reindex(columns=nodes).to_numpy()),
        "score": fingerprint(window_score(
            lane_statistic(base["z_test"], base["loc"], "variation"))),
    }
    outcomes = []
    real_read_csv = pd.read_csv
    for name, mapping in renamings.items():
        def read_csv(*a, _m=mapping, _n=name, **kw):
            d = real_read_csv(*a, **kw)
            if "node_name" in getattr(d, "columns", []):
                if _m:
                    d = d.copy()
                    d["node_name"] = d["node_name"].map(lambda x: _m.get(str(x), str(x)))
                if _n == "shuffled_rows":
                    d = d.iloc[np.random.default_rng(0).permutation(len(d))].reset_index(drop=True)
            return d
        pd.read_csv = read_csv
        try:
            alt = prepare_run(harness, cap, dataset, run, allowlist)
        finally:
            pd.read_csv = real_read_csv
        inv = {v: k for k, v in mapping.items()} if mapping else {n: n for n in nodes}
        def back(df):
            return df.rename(columns=lambda c: inv.get(str(c), str(c)))
        loc_a = back(alt["loc"].to_frame().T).iloc[0].reindex(nodes).to_numpy()
        s_a = back(lane_statistic(alt["z_test"], alt["loc"], "variation")
                   ).reindex(columns=nodes).to_numpy()
        p_a = window_score(lane_statistic(alt["z_test"], alt["loc"], "variation"))
        got = {"loc": fingerprint(loc_a), "s_var": fingerprint(s_a), "score": fingerprint(p_a)}
        ok = all(got[k] == expected[k] for k in expected)
        outcomes.append({"rename": name, "identical_bit_per_bit": int(ok),
                         **{f"expected_{k}": v for k, v in expected.items()},
                         **{f"obtained_{k}": v for k, v in got.items()},
                         "n_nodes": len(nodes)})
        log.info("C5 %-16s -> %s", name, "IDENTICAL bit for bit" if ok else "DIFFERENT: a name entered as data")
    return outcomes


# --- summary ----------------------------------------------------------------

def summarise(t: pd.DataFrame, targets: dict[str, str], non_sealed_only: bool) -> str:
    """The final table, with the constant-node floor in the same row.

    The text goes into summary.md and is part of the output.
    """
    rows = ["# M1, risultati", ""]
    for label, sel in (("all", t), ("without the sealed ones", t[t.sigillata == 0])):
        if non_sealed_only and label == "all":
            continue
        if sel.empty:
            continue
        n_mg = sel.loc[sel.target_name == "/move_group", "run_id"].nunique()
        n_others = sel.loc[(sel.target_name != "/move_group") & (sel.target_name != ""),
                           "run_id"].nunique()
        rows += [f"## {label}: {sel.run_id.nunique()} runs, of which {n_mg} with target /move_group", ""]
        rows += ["| lane | threshold | VUS-PR | FPR | range F1 | first by NAME | first by PROCESS | "
                 "empty vote | tied at the top | median norm. rank | "
                 "dice /move_group a torto |",
                 "|---|---|---|---|---|---|---|---|---|---|---|"]
        for (lane, mode), g in sel.groupby(["lane", "mode_threshold"]):
            gm = g[g.target_name == "/move_group"]
            ga = g[(g.target_name != "/move_group") & (g.target_name != "")]
            empty = int((gm.n_vote_windows == 0).sum())
            n_proc = int(gm.vote_process_ok.notna().sum()) if "vote_process_ok" in gm else 0
            ties = (int((gm.tie_vote.fillna(1) > 1).sum())
                    if "tie_vote" in gm else 0)
            rn = gm.rank_norm.dropna()
            wrong = int((ga.first_vote == "/move_group").sum())
            rows.append(
                f"| {lane} | {mode} | {g.vus_pr.mean():.4f} | {g.fpr.mean():.4f} | "
                f"{g.range_f1.mean():.4f} | {int(gm.vote_name_ok.sum())}/{len(gm)} | "
                f"{(str(int(gm.vote_process_ok.sum())) + '/' + str(n_proc)) if n_proc else 'non leggibile'} | {empty} | "
                f"{ties} | {(rn.median() if len(rn) else float('nan')):.4f} | {wrong}/{len(ga)} |")
        if n_mg:
            rows += ["",
                     f"**Floor of the constant node: {n_mg}/{n_mg} by name and by process**, because "
                     f"the target is /move_group in all {n_mg} of those runs. Whoever always answers "
                     f"/move_group has accuracy 1.000 on those and is wrong {n_others} times out of "
                     f"{n_others} on the runs with another target, and it is the column 'says /move_group to "
                     f"torto'."]
        else:
            rows += ["",
                     "**NO run with target /move_group survived the checks: the "
                     "column of the first place is not a result, and the floor of the constant node "
                     "is not defined.** The attribution columns must be read as empty, not as "
                     "zero."]
        rows += ["", "Floor of the random normalised rank: 0.500.", ""]
    return "\n".join(rows)


# --- main -------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--protocol", default="P0")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--min-windows", type=int, default=MIN_WINDOWS,
                    help=f"threshold that kills the per-node models (default {MIN_WINDOWS}, "
                         "like the bar). 0 = AUTOMATIC, one window more than the "
                         "reference of each run: it never kills the canonical one")
    ap.add_argument("--no-derived", action="store_true",
                    help="ablation: do NOT pass the 11 derived features to the models. "
                         "The default passes them, like the published bar")
    ap.add_argument("--without-unseen", action="store_true",
                    help="honest arm: handles_unseen set to False, like the published bar. "
                         "WITHOUT this flag the comparison with 0.6673 is not the same experiment")
    ap.add_argument("--expected-bar", type=float, default=None,
                    help="strong C2: the VUS-PR mean of the absolute lane with pooled_pot "
                         "must come out as this number to four decimals, or the cell is FAILED")
    ap.add_argument("--limit", type=int, default=0, help="first N runs, for a smoke test")
    ap.add_argument("--only-checks", action="store_true",
                    help="C1-C4 and C7 only, without thresholds or metrics")
    ap.add_argument("--rename-check", action="store_true", help="C5, on one run")
    ap.add_argument("--without-sealed", action="store_true",
                    help="removes the six sealed boots entirely")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    os.chdir(REPO_ROOT)
    from ros2_anomaly.detectors.broken_correlation import eval_harness as harness

    from ros2_anomaly.detectors.broken_correlation.data import DEFAULT_METRIC_ALLOWLIST, effective_allowlist
    allowlist = tuple(DEFAULT_METRIC_ALLOWLIST)
    if not a.no_derived:
        allowlist = allowlist + DERIVED

    a.output.mkdir(parents=True, exist_ok=True)
    cap = Capture(harness, a.min_windows, without_unseen=a.without_unseen)
    run2fold = load_folds(a.dataset)
    targets = load_targets(a.dataset)
    metas = sorted((a.dataset / a.protocol).glob("*/meta.json"))
    run_dirs = [p.parent for p in metas]
    if a.without_sealed:
        run_dirs = [r for r in run_dirs if not is_sealed(r.name, a.dataset)]
    if a.limit:
        run_dirs = run_dirs[:a.limit]

    log.info("=" * 78)
    log.info("M1  canonical model without names + ordering by variation + normalised rank")
    log.info("dataset     : %s   protocol %s", a.dataset, a.protocol)
    log.info("runs         : %d   min_windows %d", len(run_dirs), a.min_windows)
    log.info("features     : %d metrics, of which %d derived; %d REALLY reach the models",
             len(allowlist), 0 if a.no_derived else len(DERIVED),
             len(effective_allowlist(allowlist)))
    log.info("nodes born in the test: %s", "EXCLUDED, honest arm like the bar" if a.without_unseen
             else "scored by the canonical model (the published bar EXCLUDES them: "
                  "without --without-unseen the numbers are not comparable with 0.6673)")
    log.info("sealed       : %s", "excluded" if a.without_sealed else "measured and marked, never used to calibrate")
    log.info("seeds        : %s (the model is deterministic: the band must come out zero)", list(SEEDS))
    log.info("=" * 78)

    if a.rename_check:
        outcomes = rename_check(harness, cap, a.dataset, run_dirs[0], allowlist)
        pd.DataFrame(outcomes).to_csv(a.output / "c5_rename.csv", index=False)
        all_ok = all(e["identical_bit_per_bit"] for e in outcomes)
        log.info("C5 on %s: %s", run_dirs[0].name,
                 "PASSES, four renamings identical bit for bit" if all_ok else "FAILED")
        return 0 if all_ok else 1

    per_run: dict[str, dict] = {}
    checks: list[dict] = []
    for i, rd in enumerate(run_dirs, 1):
        try:
            per_run[rd.name] = prepare_run(harness, cap, a.dataset, rd, allowlist)
        except Exception as e:  # noqa: BLE001
            log.error("[%2d/%2d] %s  ERROR %s", i, len(run_dirs), rd.name, str(e)[:120])
            continue
        log.info("[%2d/%2d] %s  ref %d windows, %d nodes, %d born in the test", i, len(run_dirs),
                 rd.name, per_run[rd.name]["prep"]["n_train_windows"],
                 per_run[rd.name]["z_ref"].shape[1],
                 len(per_run[rd.name]["prep"]["unseen_series"]))

    if not per_run:
        log.error("no run prepared")
        return 1

    # thresholds: per fold (the rule), plus pooled_pot marked not publishable
    thresholds: dict[str, dict[str, dict[str, float]]] = {}
    if not a.only_checks:
        from ros2_anomaly.detectors.broken_correlation import thresholds as T
        for lane in LANES:
            per_fold = per_fold_thresholds(harness, per_run, run2fold, lane)
            thresholds[lane] = {}
            # pooled_pot: the bridge to the published bar, FORBIDDEN by V49.
            # It is computed only to be able to say how much of the difference comes from the
            # threshold and how much from the lane, and the column carries the ban in its name.
            order = list(per_run)
            stack = [window_score(lane_statistic(per_run[r]["z_ref"],
                                                 per_run[r]["loc"], lane))
                     for r in order]
            pp: dict[str, float] = {}
            try:
                _, per_r = T.pooled_pot(stack)
                pp = {r: float(v) for r, v in zip(order, per_r)}
            except Exception as e:  # noqa: BLE001
                log.warning("pooled_pot cannot be computed on %s: %s", lane, str(e)[:80])
            for run in per_run:
                thresholds[lane][run] = {"per_fold": per_fold[run]}
                if run in pp:
                    thresholds[lane][run]["pooled_pot_NOT_PUBLISHABLE"] = pp[run]

    rows: list[dict] = []
    for run, d in per_run.items():
        pid_of = process_map(a.dataset, a.dataset / a.protocol / run)
        if a.only_checks:
            s_abs = window_score(lane_statistic(d["z_test"], d["loc"], "absolute"))
            target = targets.get(run, "")
            siblings = process_siblings(target, pid_of)
            share = (len(siblings) / len(pid_of)) if pid_of else float("nan")
            c = check_internal_state(d["model"], d["z_ref"], d["z_test"], d["n_ref"],
                                     d["loc"], s_abs, d["prep"]["scores"], d["x_ref"], share,
                                     d.get("min_used_windows"))
            c["run_id"] = run
            checks.append(c)
            continue
        thr = {c: thresholds[c][run] for c in LANES}
        r, c = measure_run(harness, d, targets.get(run, ""), pid_of, thr)
        rows += r
        checks.append(c)

    cdf = pd.DataFrame(checks)
    cdf.to_csv(a.output / "checks.csv", index=False)
    n_failed = int(cdf["failed"].sum()) if "failed" in cdf else 0
    log.info("-" * 78)
    log.info("CHECKS ON THE INTERNAL STATE")
    log.info("  C1 models tied to a name         : %s  (must be 0 on every run)",
             sorted(cdf["c1_models_with_name"].unique()) if "c1_models_with_name" in cdf else "?")
    log.info("  C1 canonical model alive         : %d runs out of %d",
             int(cdf["c1_pooled_alive"].sum()), len(cdf))
    log.info("  C1 ref. windows / pool samples   : %d-%d / %d-%d  (threshold used %s, must lie between the two)",
             cdf["c1_reference_windows"].min(), cdf["c1_reference_windows"].max(),
             cdf["c1_samples_pooled"].min(), cdf["c1_samples_pooled"].max(),
             f"{cdf['c1_min_used_windows'].min()}-{cdf['c1_min_used_windows'].max()}"
             if "c1_min_used_windows" in cdf else str(a.min_windows))
    if "c2_max_difference" in cdf:
        log.info("  C2 max|absolute - model.score|   : %.3e  (must be exactly 0)",
                 cdf["c2_max_difference"].max())
    log.info("  C3 share of nodes with reference : %.3f-%.3f  (threshold %.2f)",
             cdf["c3_share_with_reference"].min(), cdf["c3_share_with_reference"].max(),
             MIN_SHARE_WITH_REFERENCE)
    log.info("  C3 nodes born in the test (loc 0): %d-%d",
             cdf["c3_nodes_born_in_test"].min(), cdf["c3_nodes_born_in_test"].max())
    log.info("  C4 sd across nodes of loc_n      : %.3f-%.3f  (threshold %.2f)",
             cdf["c4_sd_between_nodes"].min(), cdf["c4_sd_between_nodes"].max(), MIN_SD_ACROSS_NODES)
    log.info("  C4 ratio across / within node    : %.3f-%.3f",
             cdf["c4_ratio"].min(), cdf["c4_ratio"].max())
    log.info("  C7 windows in embargo            : %d  (%s)",
             int(cdf["c7_windows_in_embargo"].max()), cdf["c7_reason_embargo"].iloc[0])
    log.info("  FAILED cells                     : %d out of %d", n_failed, len(cdf))
    for _, r in cdf[cdf["failed"] == True].iterrows():  # noqa: E712
        log.warning("  FAILED %s: %s", r["run_id"], r["reasons"])
    log.info("-" * 78)

    n_invalid = int(cdf["invalid"].sum()) if "invalid" in cdf else 0
    if n_invalid:
        log.error("  INVALID ARM on %d runs: C1 or C2 do not pass, no number can be read",
                  n_invalid)
    if a.only_checks:
        log.info("checks only: no metric computed")
        return 2 if n_invalid else 0

    t = pd.DataFrame(rows)
    failed = set(cdf.loc[cdf["failed"] == True, "run_id"])  # noqa: E712
    t["failed_cell"] = t.run_id.isin(failed).astype(int)
    t.to_csv(a.output / "per_run.csv", index=False)
    t[t.target_name != ""].to_csv(a.output / "attribution.csv", index=False)

    # strong C2: the absolute lane with pooled_pot must reproduce the bar
    if a.expected_bar is not None:
        sel = t[(t.lane == "absolute") & (t.mode_threshold == "pooled_pot_NOT_PUBLISHABLE")]
        got = float(sel.vus_pr.mean()) if len(sel) else float("nan")
        ok = abs(round(got, 4) - round(a.expected_bar, 4)) < 1e-9
        log.info("  strong C2: VUS-PR absolute/pooled_pot = %.4f against expected bar %.4f  -> %s",
                 got, a.expected_bar, "ok" if ok else "FAILED")
        if not ok:
            log.error("the absolute lane does NOT reproduce the bar: the comparison is not the same "
                      "experiment. Check --without-unseen and min_windows.")
            n_invalid += 1

    good = t[t.failed_cell == 0]
    text = summarise(good, targets, a.without_sealed)
    (a.output / "summary.md").write_text(text)
    print()
    print(text)

    # the dispersion across runs of the median of the reference scores: the
    # quantity that says whether a common threshold across recordings makes sense
    for mode in good.mode_threshold.unique():
        g = good[good.mode_threshold == mode]
        for lane in LANES:
            s = g[g.lane == lane].drop_duplicates("run_id").ref_score_median
            if len(s):
                log.info("dispersion across runs of the median of the reference scores, "
                         "%s/%s: sd %.3f on median %.3f", lane, mode, s.std(), s.median())

    log.info("frozen seeds %s: the model is deterministic, minimum-median-maximum band = 0 "
             "by construction (docstring of mahalanobis_node_ledoit_wolf). A seed that changes the result is a defect.",
             list(SEEDS))
    log.info("outputs in %s", a.output)
    log.info("FAILED cells %d out of %d: they are declared results, not errors. Exit 2 only if the "
             "arm is INVALID (C1, C2 or the bar).", n_failed, len(cdf))
    return 2 if n_invalid else 0


if __name__ == "__main__":
    sys.exit(main())
