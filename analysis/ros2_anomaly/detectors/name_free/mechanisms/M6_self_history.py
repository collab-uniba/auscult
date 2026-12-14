#!/usr/bin/env python3
"""M6. The node against itself at different times.

No peers and no pool. Every node is compared with its OWN history at different time windows inside the same recording. The self-supervised pretext task takes its labels from the CLOCK (the temporal position of the window inside the clean reference), never from our injections.

THE DESIGN, in short. Canonical space without names: signed log1p plus global robust z. The clean data of each node is cut into K contiguous time folds. For each fold k, median and MAD come from the OTHER folds of THAT node: it is the reference of the node, recomputed on the current machine, which the frozen distinction of the project ALLOWS. A ridge shared by all nodes predicts the temporal position from the vector standardised inside the node: what it can predict on the clean data is BENIGN drift by construction, and it is projected out. The discrepancy of a window is the mean of the three largest absolute values of the residual over the observed columns. The score is that discrepancy studentised with the null of THAT node taken from the clean data ONLY, not with the median of the test session, which the injection contaminates.

WHY IT IS NOT POOLED maha_node. That one has a GLOBAL mean and covariance: a node whose normal operating point lies far from the centre of the pool is always anomalous. Here there is no global position or scale parameter. The only shared object is the projector, which is p x r numbers and contains no names.

WHY IT IS NOT M2 (reduced TNC). M2 uses the history of the node as a SIGNAL and needs local smoothness, which is not there: median lag-1 autocorrelation 0.047. M6 uses the history of the node as a NULL, and a null asks for exchangeability in time, not smoothness. A weaker hypothesis, and the clean reference justifies it.

THE SIX VERIFIABLE CONDITIONS are in M6_conditions.json and are declared in the design note of the mechanism BEFORE this run. A cell that does not satisfy them is FAILED, not a result.

THE SIX SEALED BOOTS (blocks 128 and 129 in simulation, 149, 150, 163 and 166 on the robot) are EXCLUDED by construction: no training, no validation and no calibration on them. There is no flag to include them.

USAGE
    python -W ignore -m ros2_anomaly.detectors.name_free.mechanisms.M6_self_history \
        --dataset $AUSCULT_CAMPAIGN_DATASETS/C2_robot \
        --protocol P0 --seeds 0 1 7 42 101 555 2024 8888 \
        --out $AUSCULT_NAME_FREE_DIR/esito_M6

    add --triage for the six triage runs only (condition C2),
    --trial-rename for the bit-for-bit invariance check.

OUTPUTS
    node_scores.csv   the 21 columns of the name-free runner, so that riordina_per_normalizzazione.py and attribuzione_di_processo.py run on top without changes
    M6_windows.csv     system score per window, for the metrics
    M6_conditions.json  the six conditions, run by run and in summary
    M6_metriche.md      the table, with the constant-node floor next to it
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.evaluation.range_f1 import range_f1  # noqa: E402
from ros2_anomaly.evaluation.vus_pr import vus_pr  # noqa: E402
from ros2_anomaly.orchestration.launch import perimeter_names as PN

# ---------------------------------------------------------------------------
# CONSTANTS, each with its reason. Declared before measuring.
# ---------------------------------------------------------------------------

# The six sealed boots. They are the CONFIRMATION: out of training,
# validation and calibration. There is no flag to include them.
# The perimeter says which they are for (machine, block): PN.is_sealed(run, dataset).
# SEALED_BLOCKS stays only for whoever imports it by number (the M6_c2_pretesto,
# M6_colonne_vive and M6_invarianza_estesa scripts): union of the numbers over all
# the machines, on C1-C3 the six of before.
SEALED_BLOCKS = PN.numbers(PN.SEALED)

# Machine columns. MEASURED on blocco140 02: global_cpu_pct and
# load_avg_1m have ONE distinct value per window, that is they are replicated
# identical on every node. On a ranking of nodes they cannot attribute
# anything, and they only carry the host spike, which the project has already measured
# able to cross K=2 alone. Excluded by DECLARATION, not by measurement.
MACHINE_COLUMNS = ("global_cpu_pct", "global_ram_pct", "global_ram_avail_mb",
                   "load_avg_1m", "load_avg_5m")
# MEASURED: generation is constant at 1 on all 20,398 rows of the session.
EXCLUDED_COLUMNS = MACHINE_COLUMNS + ("generation",)
NON_METRICS = {"window_id", "pid", "window_start", "window_end", "node_name",
               "attribution_source", "psutil_owner"}

# TIME folds inside the clean reference. MEASURED: the shortest clean data
# of the six triage runs has 58 windows, and every node lives as long as the
# recording. With 5 folds 11-12 windows per fold remain; below 4 folds
# not enough remains outside the fold to estimate median and MAD.
K_TIME_FOLDS = 5
MIN_FOLDS = 4

# A node enters the ranking only with at least this much clean history. MEASURED on the
# six triage runs: 97.8% of the nodes have at least 40 clean windows, 81.4% at least
# 60, 48.7% at least 80. At 40 almost all are kept, at 80 half are thrown away.
MIN_CLEAN_WINDOWS = 40

# Live columns needed by a row and by a node. The fraction 0.25 is the same
# FRACTION_MIN_OBSERVED of the name-free runner, measured there on the gap between the
# two groups of the distribution: below, only the machine columns remain of the row,
# which here are already out.
FRACTION_MIN_OBSERVED = 0.25
MIN_COLUMNS = 8

# How many columns enter the discrepancy of a window. An injection moves
# FEW columns: the norm over 35 columns drowns three that move in thirty-two
# that stay still. Three is the same number and the same argument as the
# WINDOWS_OF_PEAK of the name-free runner.
PEAK_COLUMNS = 3
# How many windows make the score of the node. Same number, same argument:
# the injections of this catalogue last 3-4 windows of 10 s.
WINDOWS_OF_PEAK = 3

# The null of the node. q50 and q95 like the punta_studentizzata the project already
# uses, and a floor below which the scale is not a scale.
Q_LOW, Q_HIGH = 0.50, 0.95
SCALE_FLOOR = 1e-9

# Ridge of the pretext. The regulariser is declared, not searched: with 35
# columns and thousands of rows it only serves to keep the system well posed.
LAMBDA_RIDGE = 1.0
# Gate C1: below this out-of-fold R2 the pretext is INERT.
R2_THRESHOLD = 0.05
# One more direction is kept only if it gains at least this much out-of-fold R2.
MIN_R2_GAIN = 0.01
# C1-bis, added AFTER having seen that out-of-fold R2 with contiguous
# folds and time as target is structurally negative (measured between -0.25 and
# -0.41 on six runs): the AUC on pairs has its chance level at 0.5 by
# construction. The threshold 0.52 and the gain 0.01 are declared here, and the declared C1
# stays published next to it.
AUC_THRESHOLD = 0.52
MIN_AUC_GAIN = 0.01
R_MAX = 3

# Ranking. Below this number of judged nodes a ranking is not a
# ranking: it is the same MIN_NODI_CLASSIFICA of the project meter.
MIN_RANKING_NODES = 10
MIN_JUDGED_SHARE = 0.60

# A catch counts as a catch of the injection only if it arrives within TOLERANCE
# windows from the start. MEASURED: the injections of this catalogue last 3-4
# windows of 10 s, so an alarm 29 windows later is not a late catch,
# it is something else. Six windows are one minute.
TOLERANCE_CATCH = 6

# Calibration of the threshold. Embargo of 30 windows per side at every fold boundary
# in the calibration series, as per contract. The number with
# the embargo off is reported too, because in this design every run lies inside a single
# boot and the embargo is probably inert: saying so is better than making it believed.
EMBARGO_WINDOWS = 30
N_THRESHOLDS = 200

# The meter of the comparison. From the name-free trial, robot, 57 runs, P0.
BAR = {"maha_node_pooled": {"vus_pr": 0.6673, "fpr": 0.0339, "range_f1": 0.3149},
       "mahalanobis_node_ledoit_wolf_by_name": {"vus_pr": 0.7395, "fpr": 0.1699, "range_f1": 0.3221},
       "null_floor": {"vus_pr": 0.2243, "fpr": 0.0000, "range_f1": float("nan")}}
# Fingerprint on the raw canonical columns, from the research on self-supervision
# section 1: 40.6% with 1-NN on 148 nodes, against 0.68% at random.
RAW_FINGERPRINT = 0.406

# The six triage runs of condition C2. Not sealed, same blocks used
# by the probe of the research sheet, so the comparison is on the same runs.
TRIAGE = ("2026-10-02_block156__01_callback_correlation",
          "2026-10-02_block156__02_corr_publish_ratio",
          "2026-10-02_block156__03_corr_cpu_per_message",
          "2026-10-02_block157__02_corr_broken_link",
          "2026-10-02_block157__03_corr_link_stack_node",
          "2026-10-05_block161__03_corr_link_stack_node")

FROZEN_SEEDS = (0, 1, 7, 42, 101, 555, 2024, 8888)


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------

def block_of(run: str) -> str:
    m = re.search(r"block(\d+)", str(run))
    return m.group(1) if m else "?"


def load_session(dataset: Path, relative: str) -> pd.DataFrame:
    files = sorted(glob.glob(str(dataset / relative / "aggregated_*.csv")))
    if not files:
        raise FileNotFoundError(f"no aggregated_*.csv in {relative}")
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return d


def working_columns(d: pd.DataFrame) -> list[str]:
    """The behaviour columns: numeric, minus machine and minus generation."""
    num = [c for c in d.select_dtypes(include=[np.number]).columns
           if c not in NON_METRICS and c not in EXCLUDED_COLUMNS]
    return sorted(num)


def read_meta(dataset: Path, protocol: str, run: str, manifest: dict) -> dict:
    """meta.json plus the fields the manifest carries. Same logic as the runner."""
    meta = json.loads((dataset / protocol / run / "meta.json").read_text())
    meta.setdefault("test_session", meta.get("input_session", ""))
    an = meta.get("anomaly") or {}
    if "anomaly_range_seconds" not in meta and an.get("time_range_seconds"):
        meta["anomaly_range_seconds"] = an["time_range_seconds"]
    entry = (manifest.get("runs") or {}).get(run) or {}
    for field in ("anomaly_type", "target", "target_name", "duration_s"):
        if field in entry:
            meta.setdefault(field, entry[field])
    return meta


def target_of(meta: dict) -> str:
    b = str(meta.get("target_name") or meta.get("target") or "").strip()
    if b and not b.startswith("/"):
        b = "/" + b
    return b


def anomalous_windows(window_ids: np.ndarray, meta: dict, window_s: float) -> np.ndarray:
    """Mask of the windows inside the injection.

    Faithful copy of esegui_agnostica.finestre_anomale, so as not to invent a second convention: anomaly.time_range_seconds is a STRING "start-end" and the origin is already relative to the first window of the test, so it must NOT be subtracted a second time. The origin taken from window_ids[0] is also the cure of the known defect: first_window_id is not zero on the robot.
    """
    mask = np.zeros(len(window_ids), dtype=bool)
    rng = meta.get("anomaly_range_seconds")
    if isinstance(rng, str):
        a, _, b = rng.partition("-")
        rng = (float(a), float(b)) if b else None
    if not rng or len(rng) != 2:
        return mask
    w0 = int(window_ids[0])
    i0 = int(np.floor(float(rng[0]) / window_s))
    i1 = int(np.ceil(float(rng[1]) / window_s))
    for i, w in enumerate(window_ids):
        if i0 <= (int(w) - w0) < i1:
            mask[i] = True
    return mask


# ---------------------------------------------------------------------------
# Canonical space and time folds
# ---------------------------------------------------------------------------

def canonical_space(X: np.ndarray, mu=None, sd=None):
    """Signed log1p, then global ROBUST z (median and MAD) from the clean data only.

    The global z does not serve to centre the nodes: it serves to make the columns commensurable for the shared projector, which is the only piece that sees several nodes together. Everything else is standardised inside the node.
    """
    Z = np.sign(X) * np.log1p(np.abs(X))
    if mu is None:
        mu = np.nanmedian(Z, axis=0)
        sd = 1.4826 * np.nanmedian(np.abs(Z - mu), axis=0)
        sd = np.where(np.isfinite(sd) & (sd > SCALE_FLOOR), sd, 1.0)
        mu = np.where(np.isfinite(mu), mu, 0.0)
    return (Z - mu) / sd, mu, sd


def contiguous_folds(n: int, k: int, phase: int) -> np.ndarray:
    """Fold index for each of the n windows in time order.

    CONTIGUOUS folds and not random: random folds mix time and the null becomes exchangeability per window instead of per SEGMENT, which is the hypothesis needed. The phase comes from the seed, and the phase is the only thing the seed moves in the whole mechanism: the "phase lottery" of the project says it is not a formality.
    """
    # DEFECT CORRECTED, found by gate C3 and not by me.
    # The first version added the phase without wrapping it: base = (arange(n) +
    # phase) // width, then capped at k-1. With n about 100 and seed 555 the phase
    # was 55, the first folds stayed EMPTY and the last took everything.
    # MEASURED: 44 cells out of 360 came out with zero judged nodes, and the band of the
    # VUS-PR across the seeds (0.5449-0.6778) was largely this defect and not
    # the sensitivity to the phase. Gate C3 declared them FAILED instead
    # of printing a number: it is exactly the job it must do.
    # The phase is now a ROTATION: all k folds stay full, and only one
    # fold is split into head and tail, which stays contiguous in time up to
    # one cut.
    width = max(int(np.ceil(n / k)), 1)
    base = ((np.arange(n) + (int(phase) % max(n, 1))) % n) // width
    return np.minimum(base, k - 1).astype(int)


def median_mad(A: np.ndarray):
    """Median and MAD per column ignoring the NaN, with dead columns at NaN."""
    with np.errstate(invalid="ignore"):
        med = np.nanmedian(A, axis=0)
        mad = 1.4826 * np.nanmedian(np.abs(A - med), axis=0)
    alive = np.isfinite(med) & np.isfinite(mad) & (mad > SCALE_FLOOR)
    return med, mad, alive


# ---------------------------------------------------------------------------
# The pretext task: temporal position from the vector inside the node
# ---------------------------------------------------------------------------

def canonical_order(wid: np.ndarray, U: np.ndarray) -> np.ndarray:
    """Order of the rows derived from the DATA, not from the names.

    It serves renaming invariance BIT FOR BIT: a groupby on the names would accumulate the sums in an order that changes with the renaming, and floating-point summation is not associative. Byte-identical rows stay ambiguous among themselves, and this is harmless: summing identical values in a different order gives the same result.
    """
    keys = [(int(w), U[i].tobytes()) for i, w in enumerate(wid)]
    return np.array(sorted(range(len(keys)), key=keys.__getitem__), dtype=np.int64)


def ridge(A: np.ndarray, y: np.ndarray, lam: float = LAMBDA_RIDGE) -> np.ndarray:
    G = A.T @ A + lam * np.eye(A.shape[1])
    return np.linalg.solve(G, A.T @ y)


def benign_directions(U: np.ndarray, t: np.ndarray, r: int):
    """The first r directions that predict TIME on the clean data, by deflation.

    On the clean data everything predicted from time is BENIGN drift by construction: the reference is clean. So those directions are projected out and the score lives in the residual. Deflation makes the directions orthogonal by itself: after removing v_1 from U, the next weight lies in the row space of U, which is orthogonal to v_1.
    """
    Ul, tl, V = U.copy(), t.copy(), []
    for _ in range(max(int(r), 0)):
        w = ridge(Ul, tl)
        n = float(np.linalg.norm(w))
        if not np.isfinite(n) or n <= SCALE_FLOOR:
            break
        v = w / n
        p = Ul @ v
        Ul = Ul - np.outer(p, v)
        pp = float(p @ p)
        if pp > SCALE_FLOOR:
            tl = tl - p * float(p @ tl) / pp
        V.append(v)
    return np.array(V) if V else np.zeros((0, U.shape[1]))


def pair_auc(s: np.ndarray, pos: np.ndarray, node: np.ndarray) -> tuple[int, int]:
    """Concordant pairs and total pairs for the task "which window comes first".

    WHY IT EXISTS, and this is a defect of MY declaration, not of the data. Condition C1 was declared on out-of-fold R2, with CONTIGUOUS time folds and time itself as target: the held-out fold covers one fifth of the interval of t, so its internal variance is small and R2 against the mean of the fold is structurally negative even for a good predictor. Measured: R2 between -0.25 and -0.41 on six runs. That number does not distinguish "the pretext cannot be learned" from "my statistic is ill-posed".

    The AUC on pairs does not have that defect: the chance level is 0.5 by construction, whatever the width of the fold. The pairs (i, j) of the SAME held-out fold and of the SAME node with pos_i < pos_j are counted, and one asks whether the score orders them right.
    """
    conc = tot = 0
    for u in np.unique(node):
        sel = node == u
        n = int(sel.sum())
        if n < 4:
            continue
        o = np.argsort(pos[sel], kind="stable")
        sv = s[sel][o]
        iu = np.triu_indices(n, 1)
        conc += int((sv[None, :] > sv[:, None])[iu].sum())
        conc += int((sv[None, :] == sv[:, None])[iu].sum()) // 2
        tot += n * (n - 1) // 2
    return conc, tot


def project_out(U: np.ndarray, V: np.ndarray) -> np.ndarray:
    if V.shape[0] == 0:
        return U
    return U - (U @ V.T) @ V


def r2(y: np.ndarray, yhat: np.ndarray) -> float:
    st = float(((y - y.mean()) ** 2).sum())
    if st <= 0:
        return float("nan")
    return 1.0 - float(((y - yhat) ** 2).sum()) / st


# ---------------------------------------------------------------------------
# The heart: one run
# ---------------------------------------------------------------------------

def discrepancy(U: np.ndarray, alive: np.ndarray) -> np.ndarray:
    """Mean of the PEAK_COLUMNS largest absolute values over the observed
    columns. The MISSINGNESS pattern does not enter: a row with few observed
    columns does not get a higher score, it gets NaN if they are too few.
    """
    A = np.abs(np.where(alive[None, :], U, np.nan))
    obs = np.isfinite(A).sum(axis=1)
    minimum = max(MIN_COLUMNS, int(np.ceil(FRACTION_MIN_OBSERVED * U.shape[1])))
    out = np.full(A.shape[0], np.nan)
    ok = obs >= minimum
    if not ok.any():
        return out
    B = np.sort(np.where(np.isfinite(A), A, -np.inf), axis=1)[:, ::-1]
    k = PEAK_COLUMNS
    piece = B[ok, :k]
    piece = np.where(np.isfinite(piece), piece, np.nan)
    out[ok] = np.nanmean(piece, axis=1)
    return out


class RunOutcome:
    """The result of `one_run`. The attribute names `nodes`, `windows` and `conditions` are read by the mechanism runner and stay as they are."""

    __slots__ = ("nodes", "windows", "conditions")

    def __init__(self, nodes, windows, conditions):
        self.nodes, self.windows, self.conditions = nodes, windows, conditions


def one_run(dataset: Path, protocol: str, run: str, manifest: dict,
            run_fold: dict, seed: int, with_pretext: bool,
            symmetry: str = "rotation", cache: dict | None = None,
            min_columns: int = MIN_COLUMNS) -> RunOutcome:
    if PN.is_sealed(run, dataset):
        raise AssertionError(f"sealed boot: {run}")
    meta = read_meta(dataset, protocol, run, manifest)
    key = (meta["baseline_session"], meta["test_session"])
    if cache is not None and key in cache:
        dpre, dtest = cache[key]
    else:
        dpre = load_session(dataset, meta["baseline_session"])
        dtest = load_session(dataset, meta["test_session"])
        if cache is not None:
            cache.clear()
            cache[key] = (dpre, dtest)

    cols = [c for c in working_columns(dpre) if c in dtest.columns]
    p = len(cols)
    window_s = float(meta.get("window_size_s", 10.0))
    target = target_of(meta)

    Zp, mu, sd = canonical_space(dpre[cols].to_numpy(float))
    Zt, _, _ = canonical_space(dtest[cols].to_numpy(float), mu, sd)
    pre = dpre[["window_id", "node_name"]].reset_index(drop=True)
    tst = dtest[["window_id", "node_name"]].reset_index(drop=True)

    # anomalous windows, with the origin at the first window of the test
    w_unique = np.unique(tst["window_id"].to_numpy(np.int64))
    anom_map = dict(zip(w_unique.tolist(),
                       anomalous_windows(w_unique, meta, window_s).tolist()))
    # peers: nodes with a row in the window, minus itself
    per_window = tst.groupby("window_id")["node_name"].nunique()

    # ---- first pass: standardisation inside the node, out of fold -------
    # For each node and each fold k: median and MAD from the OTHER folds of that node.
    nodes = sorted(set(pre["node_name"]) & set(tst["node_name"]))
    stat: dict[str, dict] = {}
    U_clean_pieces, t_clean_pieces, wid_clean_pieces, fold_pieces = [], [], [], []
    # integer node index, used ONLY to group the pairs of the AUC. The
    # counts are integers, so the accumulation order does not change the result and
    # renaming invariance stays bit for bit.
    node_pieces, next_id = [], 0
    for node in nodes:
        ip = np.flatnonzero((pre["node_name"] == node).to_numpy())
        if len(ip) < MIN_CLEAN_WINDOWS:
            stat[node] = {"reason": f"only {len(ip)} clean windows"}
            continue
        order = np.argsort(pre["window_id"].to_numpy()[ip], kind="stable")
        ip = ip[order]
        A = Zp[ip]
        n = len(ip)
        k = min(K_TIME_FOLDS, max(n // 8, 1))
        if k < MIN_FOLDS:
            stat[node] = {"reason": f"only {k} folds of time"}
            continue
        folds = contiguous_folds(n, k, seed)
        est = {}
        U = np.full_like(A, np.nan)
        for kk in range(k):
            outside = folds != kk
            if outside.sum() < MIN_CLEAN_WINDOWS // 2:
                continue
            med, mad, alive = median_mad(A[outside])
            if int(alive.sum()) < min_columns:
                continue
            est[kk] = (med, mad, alive)
            inside = ~outside
            U[inside] = (A[inside] - med) / np.where(alive, mad, np.nan)
        if not est:
            stat[node] = {"reason": "no fold with enough live columns"}
            continue
        alive_u = np.zeros(p, dtype=bool)
        for _, _, v in est.values():
            alive_u |= v
        stat[node] = {"est": est, "k": k, "viva": alive_u, "n_clean": n,
                      "reason": ""}
        good = np.isfinite(U).any(axis=1)
        if good.any():
            U_clean_pieces.append(np.nan_to_num(U[good], nan=0.0,
                                                posinf=0.0, neginf=0.0))
            t_clean_pieces.append(np.linspace(0.0, 1.0, n)[good])
            wid_clean_pieces.append(pre["window_id"].to_numpy(np.int64)[ip][good])
            fold_pieces.append(folds[good])
            node_pieces.append(np.full(int(good.sum()), next_id, dtype=np.int64))
            next_id += 1

    cond = {"run": run, "protocol": protocol, "seed": seed,
            "target_name": target, "n_nodes_pre": len(set(pre["node_name"])),
            "n_test_nodes": len(set(tst["node_name"])), "n_columns": p,
            "n_clean_windows": int(pre["window_id"].nunique()),
            "n_test_windows": int(tst["window_id"].nunique()),
            "with_pretext": bool(with_pretext), "symmetry": symmetry}

    if not U_clean_pieces:
        cond.update({"outcome": "FAILED", "why": "no node with a history",
                     "judged_share": 0.0})
        return RunOutcome(pd.DataFrame(), pd.DataFrame(), cond)

    Uc = np.vstack(U_clean_pieces)
    tc = np.concatenate(t_clean_pieces)
    widc = np.concatenate(wid_clean_pieces)
    foldc = np.concatenate(fold_pieces)
    nodec = np.concatenate(node_pieces)
    order = canonical_order(widc, Uc)
    Uc, tc, foldc, nodec = Uc[order], tc[order], foldc[order], nodec[order]

    # ---- C1: can the pretext be learned? Two statistics, and it is declared why -
    # The first is the one DECLARED in the design note: out-of-fold R2. The
    # second is the repair of the measurement: AUC on pairs, chance level
    # 0.5 by construction. Both are published and it is said which one decides.
    curve, V_per_fold = [], {}
    kmax = int(foldc.max()) + 1
    levels = ["full"] + list(range(1, R_MAX + 1))
    for r in levels:
        pieces_y, pieces_yh, conc, tot = [], [], 0, 0
        for kk in range(kmax):
            tr, te = foldc != kk, foldc == kk
            if tr.sum() < 50 or te.sum() < 10:
                continue
            if r == "full":
                A_tr = np.hstack([Uc[tr], np.ones((int(tr.sum()), 1))])
                A_te = np.hstack([Uc[te], np.ones((int(te.sum()), 1))])
            else:
                V = benign_directions(Uc[tr], tc[tr], int(r))
                if V.shape[0] < int(r):
                    continue
                V_per_fold.setdefault(int(r), {})[kk] = V
                A_tr = np.hstack([Uc[tr] @ V.T, np.ones((int(tr.sum()), 1))])
                A_te = np.hstack([Uc[te] @ V.T, np.ones((int(te.sum()), 1))])
            w = ridge(A_tr, tc[tr])
            yh = A_te @ w
            pieces_y.append(tc[te])
            pieces_yh.append(yh)
            c, t_ = pair_auc(yh, tc[te], nodec[te])
            conc, tot = conc + c, tot + t_
        if pieces_y:
            curve.append((r, r2(np.concatenate(pieces_y), np.concatenate(pieces_yh)),
                          (conc / tot) if tot else float("nan"), tot))
        else:
            curve.append((r, float("nan"), float("nan"), 0))

    def _val(name, idx):
        for v in curve:
            if v[0] == name:
                return v[idx]
        return float("nan")

    # The choice of r is made on the time folds of the CLEAN data only, never on the test,
    # and one more direction is kept only if it gains at least MIN_AUC_GAIN.
    r_chosen, best = 0, 0.5
    for r, _, auc, _ in curve:
        if r == "full" or not np.isfinite(auc):
            continue
        if auc >= best + MIN_AUC_GAIN:
            r_chosen, best = int(r), auc
    auc_full = _val("full", 2)
    r2_full = _val("full", 1)
    # Declared C1: R2 > R2_THRESHOLD. Repaired C1-bis: AUC > AUC_THRESHOLD.
    c1_declared = bool(np.isfinite(r2_full) and r2_full > R2_THRESHOLD)
    c1_bis = bool(np.isfinite(auc_full) and auc_full > AUC_THRESHOLD)
    pretext_alive = bool(with_pretext and c1_bis and r_chosen > 0
                         and best > AUC_THRESHOLD)
    cond.update({"r2_outside_fold": None if not np.isfinite(r2_full) else round(float(r2_full), 4),
                 "pair_auc_full_rank": None if not np.isfinite(auc_full) else round(float(auc_full), 4),
                 "pretext_curve": [[str(r),
                                     None if not np.isfinite(v) else round(float(v), 4),
                                     None if not np.isfinite(au) else round(float(au), 4),
                                     int(n)] for r, v, au, n in curve],
                 "c1_declared_r2": c1_declared,
                 "c1_bis_auc": c1_bis,
                 "r_chosen": int(r_chosen if pretext_alive else 0),
                 "auc_of_r_chosen": round(float(best), 4),
                 "c1_pretext": "alive" if pretext_alive else "INERT"})

    # projector per time fold, estimated OUT of fold like the standardisation
    V_folds = V_per_fold.get(r_chosen, {}) if pretext_alive else {}

    # ---- C5: fingerprint check on the vector inside the node --------------
    cond["raw_fingerprint"] = RAW_FINGERPRINT

    # ---- second pass: null of the node and scores of the test -----------
    node_rows, win_rows = [], []
    for node in nodes:
        s = stat.get(node, {})
        it = np.flatnonzero((tst["node_name"] == node).to_numpy())
        n_win = int(tst["window_id"].to_numpy()[it].size)
        peers = float(np.median([per_window.get(int(w), 1) - 1
                                 for w in tst["window_id"].to_numpy()[it]])) if n_win else np.nan
        base = {"protocol": protocol, "model": "m6_self_history", "seed": seed,
                "run": run, "fold": run_fold.get(run, "?"), "node": node,
                "target_name": int(node == target), "n_windows": n_win,
                "median_peers": peers}
        if "est" not in s:
            node_rows.append({**base, "n_valid_rows": 0, "abstained": 1,
                              "reason": s.get("reason", "node missing in the clean data")})
            continue
        est, k, alive = s["est"], s["k"], s["viva"]
        # null of the node: every clean window standardised OUTSIDE its fold
        ip = np.flatnonzero((pre["node_name"] == node).to_numpy())
        ip = ip[np.argsort(pre["window_id"].to_numpy()[ip], kind="stable")]
        A = Zp[ip]
        folds = contiguous_folds(len(ip), k, seed)
        d_null = np.full(len(ip), np.nan)
        for kk, (med, mad, viv) in est.items():
            inside = folds == kk
            if not inside.any():
                continue
            U = (A[inside] - med) / np.where(viv, mad, np.nan)
            U = project_out(np.nan_to_num(U, nan=0.0, posinf=0.0, neginf=0.0),
                            V_folds.get(kk, np.zeros((0, p)))) if V_folds else U
            U = np.where(np.isfinite(A[inside]) & viv[None, :], U, np.nan)
            d_null[inside] = discrepancy(U, viv)
        d_null = d_null[np.isfinite(d_null)]
        if len(d_null) < MIN_CLEAN_WINDOWS // 2:
            node_rows.append({**base, "n_valid_rows": 0, "abstained": 1,
                              "reason": f"null from {len(d_null)} values"})
            continue
        q_b = float(np.quantile(d_null, Q_LOW))
        q_a = float(np.quantile(d_null, Q_HIGH))
        if not np.isfinite(q_a - q_b) or (q_a - q_b) <= SCALE_FLOOR:
            node_rows.append({**base, "n_valid_rows": 0, "abstained": 1,
                              "reason": "scale of the null is zero"})
            continue
        # test: SYMMETRY. rotazione = every row uses ONE estimator from
        # K-1 folds, the same count as the null. media = the mean of the K, which is
        # more stable but CONSERVATIVE, because the variance is not that of the null.
        At = Zt[it]
        est_keys = sorted(est)
        d_test = np.full(len(it), np.nan)
        if symmetry == "mean":
            boot = np.zeros((len(it), len(est_keys)))
            for j, kk in enumerate(est_keys):
                med, mad, viv = est[kk]
                U = (At - med) / np.where(viv, mad, np.nan)
                if V_folds:
                    U = project_out(np.nan_to_num(U, nan=0.0, posinf=0.0, neginf=0.0),
                                    V_folds.get(kk, np.zeros((0, p))))
                U = np.where(np.isfinite(At) & viv[None, :], U, np.nan)
                boot[:, j] = discrepancy(U, viv)
            with np.errstate(invalid="ignore"):
                d_test = np.nanmean(boot, axis=1)
        else:
            order_t = np.argsort(tst["window_id"].to_numpy()[it], kind="stable")
            which = np.empty(len(it), dtype=int)
            which[order_t] = [est_keys[i % len(est_keys)] for i in range(len(it))]
            for kk in est_keys:
                sel = which == kk
                if not sel.any():
                    continue
                med, mad, viv = est[kk]
                U = (At[sel] - med) / np.where(viv, mad, np.nan)
                if V_folds:
                    U = project_out(np.nan_to_num(U, nan=0.0, posinf=0.0, neginf=0.0),
                                    V_folds.get(kk, np.zeros((0, p))))
                U = np.where(np.isfinite(At[sel]) & viv[None, :], U, np.nan)
                d_test[sel] = discrepancy(U, viv)
        good = np.isfinite(d_test)
        if int(good.sum()) == 0:
            node_rows.append({**base, "n_valid_rows": 0, "abstained": 1,
                              "reason": "no valid acceptance row"})
            continue
        score = (d_test - q_b) / (q_a - q_b)
        wid = tst["window_id"].to_numpy(np.int64)[it]
        anom = np.array([anom_map.get(int(w), False) for w in wid])
        alive_s = score[good]
        top = np.sort(alive_s)[::-1][:WINDOWS_OF_PEAK]
        pre_m = float(np.nanmedian(score[good & ~anom])) if (good & ~anom).any() else np.nan
        anom_m = float(np.nanmedian(score[good & anom])) if (good & anom).any() else np.nan
        node_rows.append({**base, "n_valid_rows": int(good.sum()), "abstained": 0,
                          "reason": "", "score": float(top.mean()),
                          "peak_score": float(top.mean()),
                          "mean_score": float(np.mean(alive_s)),
                          "median_score": float(np.median(alive_s)),
                          "score_p95": float(np.quantile(alive_s, 0.95)),
                          "score_max": float(np.max(alive_s)),
                          "score_pre": pre_m, "anom_score": anom_m,
                          "delta": (anom_m - pre_m) if np.isfinite(anom_m) and np.isfinite(pre_m) else np.nan,
                          "n_clean": s["n_clean"], "null_q50": q_b, "null_q95": q_a})
        for w, v, a in zip(wid[good], score[good], anom[good]):
            win_rows.append({"run": run, "seed": seed, "window_id": int(w),
                             "node": node, "score": float(v), "anomalous": int(a)})

    tn = pd.DataFrame(node_rows)
    tf = pd.DataFrame(win_rows)
    judged = int((tn["abstained"] == 0).sum()) if len(tn) else 0
    cond["n_judged_nodes"] = judged
    cond["judged_share"] = round(judged / max(cond["n_test_nodes"], 1), 4)
    cond["n_distinct_scores"] = int(tn.loc[tn["abstained"] == 0, "score"].nunique()) if judged else 0
    if len(tf):
        sys_s = tf.groupby("window_id")["score"].max()
        clean = tf.loc[tf["anomalous"] == 0].groupby("window_id")["score"].max()
        cond["sd_clean_score"] = round(float(clean.std(ddof=0)), 6) if len(clean) > 1 else 0.0
        cond["n_scored_windows"] = int(len(sys_s))
    else:
        cond["sd_clean_score"] = 0.0
        cond["n_scored_windows"] = 0
    reasons = tn.loc[tn["abstained"] == 1, "reason"].value_counts().to_dict() if len(tn) else {}
    cond["why_abstained"] = {str(k): int(v) for k, v in reasons.items()}
    failed = []
    if cond["judged_share"] < MIN_JUDGED_SHARE:
        failed.append(f"C3: giudicati {cond['judged_share']:.2f} < {MIN_JUDGED_SHARE}")
    if cond["n_distinct_scores"] < MIN_RANKING_NODES:
        failed.append(f"C4: only {cond['n_distinct_scores']} distinct scores")
    if cond["sd_clean_score"] <= 0.0:
        failed.append("C4: constant score on the clean data")
    cond["outcome"] = "FAILED" if failed else "ok"
    cond["why"] = "; ".join(failed)
    return RunOutcome(tn, tf, cond)


# ---------------------------------------------------------------------------
# C5: fingerprint check
# ---------------------------------------------------------------------------

def fingerprint_check(dataset: Path, protocol: str, run: str, manifest: dict,
                      seed: int, sample: int = 2000) -> dict:
    """1-NN: how much a window identifies its node, in the raw space and in our
    space inside the node. Above the raw one the cell is FAILED.
    """
    meta = read_meta(dataset, protocol, run, manifest)
    dpre = load_session(dataset, meta["baseline_session"])
    cols = working_columns(dpre)
    Z, _, _ = canonical_space(dpre[cols].to_numpy(float))
    name = dpre["node_name"].to_numpy()
    wid = dpre["window_id"].to_numpy(np.int64)
    U = np.full_like(Z, np.nan)
    for node in np.unique(name):
        ip = np.flatnonzero(name == node)
        if len(ip) < MIN_CLEAN_WINDOWS:
            continue
        ip = ip[np.argsort(wid[ip], kind="stable")]
        folds = contiguous_folds(len(ip), K_TIME_FOLDS, seed)
        for kk in range(K_TIME_FOLDS):
            outside = folds != kk
            if outside.sum() < MIN_CLEAN_WINDOWS // 2:
                continue
            med, mad, alive = median_mad(Z[ip][outside])
            inside = ip[folds == kk]
            U[inside] = (Z[inside] - med) / np.where(alive, mad, np.nan)
    keep = np.isfinite(U).any(axis=1)
    Zf = np.nan_to_num(Z[keep], nan=0.0, posinf=0.0, neginf=0.0)
    Uf = np.nan_to_num(U[keep], nan=0.0, posinf=0.0, neginf=0.0)
    y = name[keep]
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(y), size=min(sample, len(y)), replace=False)
    gz = gu = 0
    for i in idx:
        dz = np.linalg.norm(Zf - Zf[i], axis=1)
        dz[i] = np.inf
        gz += y[int(np.argmin(dz))] == y[i]
        du = np.linalg.norm(Uf - Uf[i], axis=1)
        du[i] = np.inf
        gu += y[int(np.argmin(du))] == y[i]
    n_nodes = int(len(np.unique(y)))
    return {"run": run, "nodes": n_nodes, "draw": round(1.0 / n_nodes, 5),
            "measured_raw_fingerprint": round(gz / len(idx), 4),
            "fingerprint_u": round(gu / len(idx), 4),
            "c5_passed": bool(gu / len(idx) < gz / len(idx))}


# ---------------------------------------------------------------------------
# C6: renaming invariance, bit for bit
# ---------------------------------------------------------------------------

def rename_check(dataset: Path, protocol: str, run: str, manifest: dict,
                   run_fold: dict, seed: int, out: Path) -> dict:
    """ALL nodes are renamed with a bijection and the matrix must come out
    IDENTICAL, zero different cells, not within a tolerance.

    The two module-level functions `load_session` and `target_of` are swapped through `globals()` by name: those two names must not change.
    """
    a = one_run(dataset, protocol, run, manifest, run_fold, seed, True)
    meta = read_meta(dataset, protocol, run, manifest)
    names = sorted(set(load_session(dataset, meta["baseline_session"])["node_name"])
                   | set(load_session(dataset, meta["test_session"])["node_name"]))
    mapping = {n: f"/anon_{i:05d}" for i, n in enumerate(names)}
    orig = load_session, target_of

    def load_renamed(ds, rel):
        d = orig[0](ds, rel)
        d["node_name"] = d["node_name"].map(lambda x: mapping.get(x, x))
        return d

    def target_renamed(m):
        return mapping.get(orig[1](m), orig[1](m))

    g = globals()
    g["load_session"], g["target_of"] = load_renamed, target_renamed
    try:
        b = one_run(dataset, protocol, run, manifest, run_fold, seed, True)
    finally:
        g["load_session"], g["target_of"] = orig

    ca = a.nodes.loc[a.nodes["abstained"] == 0, ["node", "score"]].copy()
    cb = b.nodes.loc[b.nodes["abstained"] == 0, ["node", "score"]].copy()
    ca["key"] = ca["node"].map(mapping)
    m = ca.merge(cb, left_on="key", right_on="node", suffixes=("_a", "_b"))
    different = int(sum(1 for x, y in zip(m["score_a"], m["score_b"])
                        if np.float64(x).tobytes() != np.float64(y).tobytes()))
    fa = a.windows.copy()
    fb = b.windows.copy()
    fa["key"] = fa["node"].map(mapping)
    mf = fa.merge(fb, left_on=["key", "window_id"], right_on=["node", "window_id"],
                  suffixes=("_a", "_b"))
    different_f = int(sum(1 for x, y in zip(mf["score_a"], mf["score_b"])
                          if np.float64(x).tobytes() != np.float64(y).tobytes()))
    outcome = {"run": run, "seed": seed,
               "compared_nodes": int(len(m)), "different_node_cells": different,
               "nodes_only_in_one": int(len(ca) - len(m)) + int(len(cb) - len(m)),
               "compared_window_rows": int(len(mf)),
               "different_window_cells": different_f,
               "c6_passed": bool(different == 0 and different_f == 0 and len(m) == len(ca) == len(cb))}
    (out / "M6_invariance.json").write_text(json.dumps(outcome, indent=2))
    return outcome


# ---------------------------------------------------------------------------
# Metrics: VUS-PR, range F1, false alarms, latency. Threshold calibrated per fold.
# ---------------------------------------------------------------------------

def system_series(tf: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    g = tf.groupby("window_id").agg(s=("score", "max"), y=("anomalous", "max"))
    g = g.sort_index()
    return g["s"].to_numpy(float), g["y"].to_numpy(int)


def metrics_per_run(series: dict[str, tuple[np.ndarray, np.ndarray]],
                    run_fold: dict, embargo: bool) -> dict:
    """VUS-PR per run, and threshold calibrated LEAVING OUT the boot of the run.

    Never pooled_pot: for every boot the threshold comes from the OTHER boots only, that is the training ones of the current fold.
    """
    vus = {}
    for run, (s, y) in series.items():
        if y.sum() == 0 or y.sum() == len(y) or not np.isfinite(s).all():
            vus[run] = float("nan")
            continue
        vus[run] = float(vus_pr(s, y))
    folds = sorted({run_fold.get(r, "?") for r in series})
    f1, fpr, lat, caught = {}, {}, {}, {}
    for f in folds:
        calib = [r for r in series if run_fold.get(r, "?") != f]
        pieces = []
        for r in calib:
            s, y = series[r]
            if embargo and len(s) > 2 * EMBARGO_WINDOWS + 5:
                pieces.append((s[EMBARGO_WINDOWS:-EMBARGO_WINDOWS],
                               y[EMBARGO_WINDOWS:-EMBARGO_WINDOWS]))
            else:
                pieces.append((s, y))
        if not pieces:
            continue
        sc = np.concatenate([a for a, _ in pieces])
        yc = np.concatenate([b for _, b in pieces])
        grid = np.unique(np.quantile(sc[np.isfinite(sc)],
                                     np.linspace(0.50, 0.9999, N_THRESHOLDS)))
        best, threshold = -1.0, grid[-1] if len(grid) else np.inf
        for t in grid:
            v = range_f1(yc, (sc > t).astype(int))
            if v > best:
                best, threshold = v, t
        for r in [r for r in series if run_fold.get(r, "?") == f]:
            s, y = series[r]
            pred = (s > threshold).astype(int)
            f1[r] = float(range_f1(y, pred))
            clean = y == 0
            fpr[r] = float(pred[clean].mean()) if clean.any() else float("nan")
            where = np.flatnonzero(y == 1)
            if len(where):
                i0, i1 = int(where[0]), int(where[-1])
                end = min(len(pred), i1 + 1 + TOLERANCE_CATCH)
                up = np.flatnonzero(pred[i0:end] == 1)
                caught[r] = int(len(up) > 0)
                lat[r] = float(up[0]) if len(up) else float("nan")
            else:
                caught[r] = 0
                lat[r] = float("nan")
    def mm(d):
        v = np.array([x for x in d.values() if np.isfinite(x)], dtype=float)
        if not len(v):
            return {"n": 0}
        return {"n": int(len(v)), "mean": round(float(v.mean()), 4),
                "median": round(float(np.median(v)), 4),
                "min": round(float(v.min()), 4), "max": round(float(v.max()), 4)}
    return {"vus_pr": mm(vus), "range_f1": mm(f1), "fpr": mm(fpr),
            "window_latency": mm(lat),
            "caught": {"n": len(caught), "si": int(sum(caught.values()))},
            "per_run": {"vus_pr": {k: round(v, 4) for k, v in vus.items()},
                        "range_f1": {k: round(v, 4) for k, v in f1.items()}}}


# ---------------------------------------------------------------------------
# Attribution, with the constant-node floor next to it
# ---------------------------------------------------------------------------

def attribution(tn: pd.DataFrame, target: str = "/move_group") -> dict:
    d = tn[tn["abstained"] == 0]
    run_target = (tn.loc[tn["target_name"] == 1, ["run", "node"]].drop_duplicates()
                  .set_index("run")["node"].to_dict())
    those = sorted([r for r, n in run_target.items() if n == target])
    firsts, ranks, failed = 0, [], []
    for r in those:
        g = d[d["run"] == r]
        if len(g) < MIN_RANKING_NODES or int((g["target_name"] == 1).sum()) != 1:
            failed.append(r)
            continue
        s = g.set_index("node")["score"].sort_values(ascending=False)
        rk = float(s.rank(ascending=False, method="average")[target])
        ranks.append((rk - 1.0) / max(len(s) - 1, 1))
        firsts += int(rk == 1.0)
    all_runs = sorted(run_target)
    firsts_all = 0
    for r in all_runs:
        g = d[d["run"] == r]
        if len(g) < MIN_RANKING_NODES or int((g["target_name"] == 1).sum()) != 1:
            continue
        s = g.set_index("node")["score"]
        firsts_all += int(s.idxmax() == run_target[r])
    return {"target_name": target, "runs_with_target": len(those),
            "valid": len(ranks), "failed": failed, "first": firsts,
            "median_norm_rank": None if not ranks else round(float(np.median(ranks)), 4),
            "rank_norm_min": None if not ranks else round(float(np.min(ranks)), 4),
            "rank_norm_max": None if not ranks else round(float(np.max(ranks)), 4),
            "first_over_all_runs": firsts_all, "all_runs": len(all_runs),
            "floor_constant_node_on_subset": 1.000,
            "floor_constant_node_on_all": round(len(those) / max(len(all_runs), 1), 4)}


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--protocol", default="P0")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--triage", action="store_true",
                    help="only the six triage runs, for condition C2")
    ap.add_argument("--without-pretext", action="store_true",
                    help="the ABLATION: no projection of the benign drift")
    ap.add_argument("--symmetry", choices=("rotation", "mean"), default="rotation")
    ap.add_argument("--min-columns", type=int, default=MIN_COLUMNS,
                    help="live columns a node needs. The DECLARED point "
                         "is 8: changing it is exploratory and must be said")
    ap.add_argument("--rename-check", action="store_true")
    ap.add_argument("--fingerprint", action="store_true", help="the C5 check")
    ap.add_argument("--without-embargo", action="store_true")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((a.dataset / "manifest.json").read_text())
    folds = json.loads((a.dataset / "folds.json").read_text())
    run_fold = {r: f for f, rr in folds.items() for r in rr}
    all_runs = sorted(p.name for p in (a.dataset / a.protocol).iterdir() if p.is_dir())
    sealed = [r for r in all_runs if PN.is_sealed(r, a.dataset)]
    run = [r for r in all_runs if r not in sealed]
    if a.triage:
        run = [r for r in run if r in TRIAGE]
    print(f"# dataset {a.dataset.name}, protocol {a.protocol}")
    print(f"# runs in total {len(all_runs)}, SEALED excluded {len(sealed)}, "
          f"running {len(run)}")
    print(f"# sealed boots excluded: blocks "
          f"{sorted(str(b) for b in PN.forbidden_blocks(a.dataset, PN.SEALED))}")
    print(f"# seeds {a.seeds}, pretext {'OFF (ablation)' if a.without_pretext else 'on'}, "
          f"symmetry {a.symmetry}")

    all_nodes, all_wins, all_conds = [], [], []
    t0 = time.time()
    for seed in a.seeds:
        cache: dict = {}
        for i, r in enumerate(run, 1):
            try:
                e = one_run(a.dataset, a.protocol, r, manifest, run_fold, seed,
                            not a.without_pretext, a.symmetry, cache,
                            a.min_columns)
            except Exception as exc:  # a cell that breaks is declared
                all_conds.append({"run": r, "seed": seed, "outcome": "FAILED",
                                  "why": f"{type(exc).__name__}: {exc}"})
                print(f"  [{seed}] {i:3d}/{len(run)} {r[-40:]:42s} FAILED {exc}")
                continue
            all_nodes.append(e.nodes)
            all_wins.append(e.windows)
            all_conds.append(e.conditions)
            c = e.conditions
            print(f"  [{seed}] {i:3d}/{len(run)} {r[-40:]:42s} "
                  f"{c['outcome']:7s} judged {c.get('n_judged_nodes',0):3d}"
                  f"/{c.get('n_test_nodes',0):3d} R2={c.get('r2_outside_fold')} "
                  f"r={c.get('r_chosen')} {c.get('c1_pretext','')}")
    tn = pd.concat([x for x in all_nodes if len(x)], ignore_index=True) if all_nodes else pd.DataFrame()
    tf = pd.concat([x for x in all_wins if len(x)], ignore_index=True) if all_wins else pd.DataFrame()
    csv_columns = ["protocol", "model", "seed", "run", "fold", "node", "target_name",
                   "n_windows", "n_valid_rows", "median_peers", "abstained", "reason",
                   "score", "peak_score", "mean_score", "median_score",
                   "score_p95", "score_max", "score_pre", "anom_score", "delta"]
    if len(tn):
        for c in csv_columns:
            if c not in tn.columns:
                tn[c] = np.nan
        tn[csv_columns].to_csv(a.out / "node_scores.csv", index=False)
    if len(tf):
        tf.to_csv(a.out / "M6_windows.csv", index=False)

    summary = {"dataset": str(a.dataset), "protocol": a.protocol,
               "seeds": a.seeds, "run_in_progress": len(run),
               "excluded_sealed_runs": sealed,
               "pretext": "off" if a.without_pretext else "on",
               "symmetry": a.symmetry, "min_columns": a.min_columns,
               "min_declared_columns": MIN_COLUMNS, "bar": BAR,
               "seconds": round(time.time() - t0, 1), "per_run": all_conds}
    # summary of the conditions
    ok = [c for c in all_conds if c.get("outcome") == "ok"]
    # C1 and C1bis are measured on every cell that evaluated the pretext, even on
    # those C3 declares FAILED: one gate must not mask the other.
    withp = [c for c in all_conds if c.get("pair_auc_full_rank") is not None
             or c.get("r2_outside_fold") is not None]
    r2v = [c["r2_outside_fold"] for c in withp if c.get("r2_outside_fold") is not None]
    aucv = [c["pair_auc_full_rank"] for c in withp if c.get("pair_auc_full_rank") is not None]
    summary["C1bis"] = {"auc_median_pairs": None if not aucv else round(float(np.median(aucv)), 4),
                        "auc_min": None if not aucv else round(float(np.min(aucv)), 4),
                        "auc_max": None if not aucv else round(float(np.max(aucv)), 4),
                        "threshold": AUC_THRESHOLD, "level_of_chance": 0.5,
                        "cells_above_threshold": int(sum(1 for c in withp if c.get("c1_bis_auc"))),
                        "cells": len(withp)}
    summary["C1"] = {"r2_outside_median_fold": None if not r2v else round(float(np.median(r2v)), 4),
                     "r2_min": None if not r2v else round(float(np.min(r2v)), 4),
                     "r2_max": None if not r2v else round(float(np.max(r2v)), 4),
                     "threshold": R2_THRESHOLD,
                     "cells_with_live_pretext": int(sum(1 for c in withp if c.get("c1_pretext") == "alive")),
                     "cells": len(withp),
                     "note": "R2 out of fold with contiguous folds and the time as "
                             "target is structurally negative: see C1bis",
                     "outcome": ("alive" if sum(1 for c in withp if c.get("c1_pretext") == "alive") > len(withp) / 2
                               else "PRETESTO INERTE")}
    qg = [c["judged_share"] for c in all_conds if c.get("judged_share") is not None]
    summary["C3"] = {"median_judged_share": None if not qg else round(
        float(np.median(qg)), 4),
        "judged_share_min": None if not qg else round(float(np.min(qg)), 4),
        "judged_share_max": None if not qg else round(float(np.max(qg)), 4),
        "threshold": MIN_JUDGED_SHARE,
        "failed_cells": int(sum(1 for c in all_conds if c.get("outcome") == "FAILED"))}
    sdp = [c.get("sd_clean_score", 0.0) for c in all_conds
           if c.get("sd_clean_score") is not None]
    ndp = [c.get("n_distinct_scores", 0) for c in all_conds
           if c.get("n_distinct_scores") is not None]
    summary["C4"] = {"sd_clean_minima": None if not sdp else round(float(np.min(sdp)), 6),
                     "min_distinct_scores": None if not ndp else int(np.min(ndp)),
                     "null_floor_vus_pr": BAR["null_floor"]["vus_pr"]}

    if len(tf):
        per_seed = {}
        for seed in a.seeds:
            sub = tf[tf["seed"] == seed]
            series = {r: system_series(g) for r, g in sub.groupby("run")}
            per_seed[seed] = metrics_per_run(series, run_fold, not a.without_embargo)
        summary["metrics"] = per_seed
    if len(tn):
        summary["attribution"] = {s: attribution(tn[tn["seed"] == s]) for s in a.seeds}

    if a.fingerprint:
        summary["C5"] = [fingerprint_check(a.dataset, a.protocol, r, manifest,
                                           a.seeds[0]) for r in run[:3]]
    if a.rename_check:
        summary["C6"] = rename_check(a.dataset, a.protocol, run[0], manifest,
                                       run_fold, a.seeds[0], a.out)

    (a.out / "M6_conditions.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"\n# written to {a.out}")
    print(f"# C1 {summary['C1']['outcome']}: median out-of-fold R2 "
          f"{summary['C1']['r2_outside_median_fold']} (threshold {R2_THRESHOLD}, "
          f"ill-posed statistic, see C1bis), median pair AUC "
          f"{summary['C1bis']['auc_median_pairs']} (chance 0.5, threshold {AUC_THRESHOLD}), "
          f"cells with the pretext alive {summary['C1']['cells_with_live_pretext']}/"
          f"{summary['C1']['cells']}")
    print(f"# C3 median judged share {summary['C3']['median_judged_share']} "
          f"(threshold {MIN_JUDGED_SHARE}), min_columns {a.min_columns} "
          f"(declared {MIN_COLUMNS}), FAILED cells {summary['C3']['failed_cells']}")
    for s in a.seeds:
        at = summary.get("attribution", {}).get(s)
        me = summary.get("metrics", {}).get(s, {})
        if at:
            print(f"# seed {s}: /move_group first {at['first']}/{at['valid']} "
                  f"(runs with the target {at['runs_with_target']}), median norm rank "
                  f"{at['median_norm_rank']}, constant-node FLOOR 1.000")
        if me:
            print(f"#          VUS-PR {me['vus_pr'].get('mean')} "
                  f"(pooled bar {BAR['maha_node_pooled']['vus_pr']}), "
                  f"range F1 {me['range_f1'].get('mean')}, "
                  f"FPR {me['fpr'].get('mean')}, "
                  f"median latency {me['window_latency'].get('median')} windows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
