#!/usr/bin/env python3
"""M3: conformal calibration pooled across nodes.

The model stays per node, estimated on the clean reference of the current recording. Only the CALIBRATION changes: the calibration windows of all nodes end up in a single sorted vector of floats (no name, no key) and each node is scored with ITS score against the shared quantile.

The floor of p goes from 1/(n_cal+1) to 1/(m*n_cal+1), with m the number of live nodes of the current machine: on the robot m lies between 146 and 167, in simulation between 31 and 33. The gain is a property of the machine, not a learned parameter.

Four alignments, all monotone in the score INSIDE the node (so none moves the temporal order of the node: they only change the comparison ACROSS nodes):
  A0  raw d2                          control that must lose
  A1  (d - mean_fit) / sd_fit         already shipped in maha_node._fit_node
  A2  -log10 tail F(p, n-p)           analytic pivot, requires the Gaussian
  A3  -log10 in-sample rank           non-parametric, uses the FIT not the calibration

Five gates declared BEFOREHAND (see section 5 of the design note of the mechanism):
  C1  the pool exists and nobody escapes the pool
  C2  the floor is reachable, checked BEFORE running
  C3  the alignment holds: calibration CovGap <= 2x the binomial expectation
  C4  the true coverage on the held-out clean data lies in the 99% interval
  C5  renaming invariance, bit for bit

Usage:
  python -m ros2_anomaly.detectors.name_free.mechanisms.M3_shared_conformal <dataset_dir> [options]

Options:
  --alpha 0.1              main level
  --tf 0.5                 FIT fraction of the reference
  --embargoes 10            list, e.g. 0,10,30
  --variants A0,A1,A2,A3   alignments to measure
  --without-d30              removes the 5 d30_* columns, embargo 0 becomes defensible
  --only N                 only the first N runs (dry run)
  --skip-test             no test session, coverage only
  --skip-c5               no renaming check
  --nodes-min 50            minimum number of nodes to MEASURE a cell. C1 stays declared at 50
                           whatever it is: lowering it serves to measure a machine with few
                           nodes (the simulation has 32) and the cells stay FAILED_C1
  --out DIR                where to write the CSVs (default: $AUSCULT_NAME_FREE_DIR)

What it prints, in order: outcome of the cells per gate, the floors and the k_min (C2), the calibration CovGap against the binomial expectation (C3), the coverage on the held-out clean data at three alpha levels (C4), the band across the eight seeds, the attribution by NAME and by PROCESS with the constant-node floor next to it, and the bit-for-bit renaming check (C5).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom, f as fdist
from sklearn.covariance import LedoitWolf

from ros2_anomaly.config import NAME_FREE_DIR
from ros2_anomaly.stats.conformal import SplitConformal, benjamini_yekutieli  # noqa: E402
from ros2_anomaly.evaluation import vus_pr  # noqa: E402
from ros2_anomaly.orchestration.launch import perimeter_names as PN

# --- frozen protocol ---------------------------------------------------------

#: The 35 per-node columns. Not the 43: the 5 machine ones (global_cpu_pct,
#: global_ram_pct, global_ram_avail_mb, load_avg_1m, load_avg_5m) are identical
#: on every node of the same window, so in a comparison ACROSS nodes they carry
#: zero information and a host spike would become an anomaly of everyone.
METRICS = [
    "cb_count", "cb_mean_us", "cb_std_us", "cb_min_us", "cb_max_us", "cb_p95_us",
    "cb_p99_us", "pub_count", "take_count", "take_lat_mean_us", "take_lat_p95_us",
    "take_lat_max_us", "cb_cpu_time_us", "cpu_pct_mean", "cpu_pct_max", "rss_mb_mean",
    "rss_mb_max", "vms_mb_mean", "num_threads_mean", "io_write_kbs", "vol_ctx_per_s",
    "invol_ctx_per_s", "majflt_per_s", "minflt_per_s",
    "r_pub_cb", "r_cpu_cb", "r_p95_mean", "r_std_mean", "r_max_p95", "r_ictx_vctx",
    "d30_rss_mb_mean", "d30_cpu_pct_mean", "d30_num_threads_mean",
    "d30_vol_ctx_per_s", "d30_invol_ctx_per_s",
]
D30_COLUMNS = [m for m in METRICS if m.startswith("d30_")]

#: The sealed boots: they are the confirmation and enter no step.
#: The perimeter says which they are for (machine, block): PN.is_sealed(run, dataset).

#: Eight frozen seeds. The mechanism is deterministic (Ledoit-Wolf does not
#: draw, the split is chronological, the pool is sorted), so the seeds do
#: NOT repeat the same number eight times: they choose which half of the clean
#: windows calibrates and which stays out, which is the only arbitrary choice of the measurement.
SEEDS = (0, 1, 7, 42, 101, 555, 2024, 8888)

TARGET = "/move_group"
ROW_OBS_FRAC = 0.7      # like maha_node._fit_node
MIN_FIT = 20            # like maha_node.min_windows
MIN_CAL = 10
MIN_HOLD = 10
MIN_NODES_POOL = 50      # gate C1
MIN_POOL = 1000         # gate C1
C3_RATIO = 2.0          # gate C3: CovGap <= 2x the binomial expectation
COVGAP_C4_INFO = 0.20   # declared refutation threshold for A1 (prediction P5)
EPS = 1e-9
STD_FLOOR = 1e-6
ALPHA_HOUR = 1.0 / 360.0  # one false alarm per hour with 10 s windows
VARIANTS = ("A0", "A1", "A2", "A3")


# --- reading -----------------------------------------------------------------

def read(sess_dir: Path, columns: list[str]) -> pd.DataFrame:
    """Collector session -> (window_id, node_name, columns).

    window_id renormalised by subtracting the observed minimum, like data.load_aggregated(renormalize_window_ids=True): on the robot the first window_id is not zero and without this the labels slip by 1-3 windows.
    """
    pieces = []
    for c in sorted(sess_dir.glob("aggregated_*.csv")):
        pieces.append(pd.read_csv(
            c, usecols=["window_id", "node_name"] + columns, low_memory=False))
    if not pieces:
        return pd.DataFrame()
    df = pd.concat(pieces, ignore_index=True)
    observed = df[columns].notna().any(axis=1)
    if observed.any():
        first = int(df.loc[observed, "window_id"].min())
        if first != 0:
            df["window_id"] = df["window_id"] - first
    return df


def process_siblings(sess_dir: Path, node: str) -> set[str]:
    """The node_name values that share the pid of `node` in the session.

    It is needed because /move_group runs in the same process as /move_group_private_<hex> and /transform_listener_impl_<hex>: the psutil columns (cpu, rss, threads, contexts) are per PROCESS, so inside a process only the callbacks distinguish. Asking that the string /move_group beats its siblings and counting zero when it loses measures the meter, not the detector. The grouping comes from the `pid` column, not from the name: no substring, no piece of name read.
    """
    pieces = []
    for c in sorted(sess_dir.glob("aggregated_*.csv")):
        pieces.append(pd.read_csv(c, usecols=["node_name", "pid"], low_memory=False))
    if not pieces:
        return {node}
    t = pd.concat(pieces, ignore_index=True).dropna()
    its = t.loc[t["node_name"] == node, "pid"]
    if its.empty:
        return {node}
    pid = its.mode().iloc[0]
    return set(t.loc[t["pid"] == pid, "node_name"].astype(str).unique()) | {node}


def blocks_per_node(df: pd.DataFrame, columns: list[str]) -> dict:
    """node_name -> (windows x columns matrix, window_id), in window order."""
    out = {}
    for node, sub in df.groupby("node_name", sort=True):
        sub = sub.sort_values("window_id", kind="stable")
        out[str(node)] = (sub[columns].to_numpy(dtype=float),
                          sub["window_id"].to_numpy(dtype=int))
    return out


# --- per-node reference (unchanged: it is the one of maha_node) --------------

def live_columns(A: np.ndarray) -> np.ndarray:
    """Columns that carry information: not all NaN, not constant zero."""
    alive = []
    for j in range(A.shape[1]):
        v = A[:, j]
        v = v[~np.isnan(v)]
        if v.size == 0 or float(np.max(np.abs(v))) <= EPS:
            continue
        alive.append(j)
    return np.asarray(alive, dtype=int)


def medians(A: np.ndarray) -> np.ndarray:
    out = np.zeros(A.shape[1], dtype=float)
    for j in range(A.shape[1]):
        v = A[:, j]
        v = v[~np.isnan(v)]
        if v.size:
            out[j] = float(np.median(v))
    return out


def fit_node(A: np.ndarray, wids: np.ndarray, tf: float, embargo: int) -> dict | None:
    """Reference of the node on the FIT part, plus the distances of ALL usable rows.

    The live columns and the medians are decided ONLY on the FIT: so the test session cannot change the space of the node.
    """
    all_alive = live_columns(A)
    if all_alive.size == 0:
        return None
    blk = A[:, all_alive]
    usable = (~np.isnan(blk)).mean(axis=1) >= ROW_OBS_FRAC
    if int(usable.sum()) < MIN_FIT + MIN_CAL + MIN_HOLD + 2 * embargo:
        return None
    blk, wids = blk[usable], wids[usable]
    n = blk.shape[0]
    n_fit = int(round(tf * n))
    n_fit = min(max(n_fit, MIN_FIT), n - (MIN_CAL + MIN_HOLD + 2 * embargo))
    if n_fit < MIN_FIT:
        return None

    fit = blk[:n_fit]
    alive_fit = live_columns(fit)
    if alive_fit.size == 0:
        return None
    fit = fit[:, alive_fit]
    med = medians(fit)
    fit = np.where(np.isnan(fit), med, fit)
    if np.max(np.abs(fit.max(axis=0) - fit.min(axis=0))) <= EPS:
        return None  # degenerate FIT: no variation in any column
    lw = LedoitWolf().fit(fit)
    d_fit = np.sqrt(np.maximum(lw.mahalanobis(fit), 0.0))

    cols = all_alive[alive_fit]
    all_rows = np.where(np.isnan(A[:, cols][usable]), med, A[:, cols][usable])
    d2_all = np.maximum(lw.mahalanobis(all_rows), 0.0)
    return {
        "cols": cols, "med": med, "lw": lw,
        "n_fit": n_fit, "p_live": int(cols.size),
        "d_fit": np.sort(d_fit),
        "d_mean": float(np.mean(d_fit)), "d_std": float(max(np.std(d_fit), STD_FLOOR)),
        "wids": wids, "d2": d2_all, "n": n,
    }


# --- alignment inside the node ----------------------------------------------

def align(d2: np.ndarray, st: dict, variant: str) -> np.ndarray:
    """Aligned score, higher = more anomalous. Monotone in d2 inside the node."""
    d2 = np.asarray(d2, dtype=float)
    if variant == "A0":
        return d2
    if variant == "A1":
        return (np.sqrt(d2) - st["d_mean"]) / st["d_std"]
    n, p = st["n_fit"], st["p_live"]
    if variant == "A2":
        # Hotelling T2: d2 * n(n-p) / ((n+1) p (n-1)) ~ F(p, n-p).
        dof = n - p
        if dof < 1:
            return (np.sqrt(d2) - st["d_mean"]) / st["d_std"]  # declared fallback
        stat = d2 * (n * dof) / ((n + 1.0) * p * (n - 1.0))
        return -np.log10(np.maximum(fdist.sf(stat, p, dof), 1e-300))
    if variant == "A3":
        # Empirical tail on the FIT (not on the calibration: aligning on the CDF of the
        # calibration puts the floor back at 1/n, the CDF pooling trap).
        d = np.sqrt(d2)
        n_ge = st["d_fit"].size - np.searchsorted(st["d_fit"], d, side="left")
        return -np.log10((1.0 + n_ge) / (st["d_fit"].size + 1.0))
    raise ValueError(f"unknown variant: {variant}")


# --- FIT / calibration / held-out clean split -------------------------------

def split(st: dict, embargo: int, i_seed: int) -> tuple[np.ndarray, np.ndarray] | None:
    """(calibration indices, held-out clean indices) in the block of the node.

    FIT = the first n_fit windows. Then an embargo. Then the segment is cut in two and the seed decides where and which half calibrates: eight cut points between 0.35 and 0.65 and the role that alternates, that is eight true replicates of the question "how much does coverage depend on which clean windows happened to calibrate".
    """
    n, n_fit = st["n"], st["n_fit"]
    rest = np.arange(n_fit + embargo, n)
    R = rest.size
    if R < MIN_CAL + MIN_HOLD + embargo:
        return None
    frac = 0.35 + 0.30 * (i_seed / (len(SEEDS) - 1))
    k = int(round(frac * R))
    k = min(max(k, MIN_CAL), R - MIN_HOLD - embargo)
    p1, p2 = rest[:k], rest[k + embargo:]
    if i_seed % 2 == 0:
        cal, hold = p1, p2
    else:
        cal, hold = p2, p1
    if cal.size < MIN_CAL or hold.size < MIN_HOLD:
        return None
    return cal, hold


# --- gates -------------------------------------------------------------------

def order_invariant_mean(values) -> float:
    """Mean independent of the accumulation order: sorted and summed with fsum.

    It is not pedantry. Gate C5 asks for renaming invariance BIT FOR BIT, and renaming changes the iteration order over the nodes (`sorted(nodes)`), so it changes the order in which np.mean accumulates the floats and with it the last bit of the result. The first run rejected C5 exactly this way: six different aggregate statistics, with the p matrix, the mask and the attribution identical. Means of booleans (the coverages) do not have the problem, because they sum integers; means of floats do.
    """
    v = np.sort(np.asarray(values, dtype=np.float64))
    v = v[np.isfinite(v)]
    return float(math.fsum(v) / v.size) if v.size else float("nan")


def expected_covgap(counts: list[int], alpha: float) -> float:
    """Exact E|B(n,alpha)/n - alpha| on the binomial, averaged over the nodes.

    Under the perfect null the CovGap is NOT zero: it is this. Gate C3 is a ratio against this number, not a hand-picked threshold.
    """
    expected = []
    for n in counts:
        k = np.arange(n + 1)
        expected.append(float(np.sum(binom.pmf(k, n, alpha) * np.abs(k / n - alpha))))
    return order_invariant_mean(expected) if expected else float("nan")


def interval_99(N: int, alpha: float) -> tuple[float, float]:
    lo, hi = binom.interval(0.99, N, alpha)
    return float(lo) / N, float(hi) / N


def gate_C2(n_pool: int, n_cal_node: int, m: int, alpha: float,
            alphas: list[float]) -> dict:
    """Arithmetic BEFORE running: is the floor of the pool reachable?

    Two conditions, and the second was CORRECTED before looking at a single performance number (see the sheet, section 5, note on C2). The first draft asked `floor <= alpha/(H_m*m)`, that is rank 1, and it was wrong arithmetic: BY also rejects at rank k>1, when k nodes are simultaneously below. The right condition is that a rank EXISTS.

      minimum rank under BY : k_min = ceil(floor * H_m * m / alpha)
      minimum rank under BH : k_min = ceil(floor * m / alpha)

    k_min = 1 means "one node alone is enough"; k_min > m means "never rejectable at any rank", which is the case of the shipped per-node lane.
    """
    floor = 1.0 / (n_pool + 1.0)
    floor_node = 1.0 / (n_cal_node + 1.0)
    H = float(np.sum(1.0 / np.arange(1, m + 1)))
    kmin = lambda p, f: int(math.ceil(p * f * m / alpha))  # noqa: E731
    k_by, k_bh = kmin(floor, H), kmin(floor, 1.0)
    k_by_node, k_bh_node = kmin(floor_node, H), kmin(floor_node, 1.0)
    return {"pool_floor": floor, "H_m": H,
            "by_rank1": alpha / (H * m), "bh_rank1": alpha / m,
            "k_min_by": k_by, "k_min_bh": k_bh,
            "k_min_by_node": k_by_node, "k_min_bh_node": k_bh_node,
            "node_never_rejectable_by": bool(k_by_node > m),
            "C2": bool(all(floor <= a for a in alphas) and k_by <= m)}


# --- one run ------------------------------------------------------------------

def labels(meta: dict, wids: np.ndarray) -> np.ndarray:
    spec = str((meta.get("anomaly") or {}).get("time_range_seconds", "") or "")
    ws = float(meta.get("window_size_s", 10.0))
    y = np.zeros(wids.size, dtype=int)
    for part in spec.split(","):
        part = part.strip()
        if not part or "-" not in part:
            continue
        a, b = part.split("-", 1)
        i0 = int(math.floor(float(a) / ws))
        i1 = int(math.floor(float(b) / ws))
        y[(wids >= i0) & (wids <= i1)] = 1
    return y


def measure_run(ds: Path, name: str, meta: dict, columns: list[str], args,
                name_map: dict | None = None) -> dict | None:
    """All the cells (variant x embargo x seed) of a run. None if the run drops."""
    pre = read(ds / meta["baseline_session"], columns)
    if pre.empty:
        return None
    if name_map is not None:
        pre["node_name"] = pre["node_name"].map(lambda s: name_map.get(s, s))
    m_alive = int(pre["node_name"].nunique())
    blocks = blocks_per_node(pre, columns)

    real_node = "stack_node" in name
    test = None
    if real_node and not args.skip_test:
        test = read(ds / meta["input_session"], columns)
        if name_map is not None and not test.empty:
            test["node_name"] = test["node_name"].map(lambda s: name_map.get(s, s))
    target = TARGET if name_map is None else name_map.get(TARGET, TARGET)
    siblings = {target}
    if test is not None and not test.empty:
        sib = process_siblings(ds / meta["input_session"], TARGET)
        siblings = {name_map.get(x, x) for x in sib} if name_map else sib

    cells, attributions = [], []
    for embargo in args.embargoes:
        states, excluded = {}, 0
        for node, (A, wids) in blocks.items():
            st = fit_node(A, wids, args.tf, embargo)
            if st is None:
                excluded += 1
            else:
                states[node] = st
        if len(states) < args.nodes_min:
            cells.append({"run": name, "embargo": embargo, "variant": "-", "seed": -1,
                          "outcome": "FAILED_C1", "pool_nodes": len(states),
                          "why": f"only {len(states)} nodes above the declared minimum "
                                    f"({args.nodes_min})", "m_alive": m_alive})
            continue

        # test distances, once per node (the seed does not touch them)
        d2_test, wids_test, y_test = {}, {}, None
        if test is not None and not test.empty:
            bt = blocks_per_node(test, columns)
            for node, st in states.items():
                if node not in bt:
                    continue
                At, wt = bt[node]
                X = np.where(np.isnan(At[:, st["cols"]]), st["med"], At[:, st["cols"]])
                d2_test[node] = np.maximum(st["lw"].mahalanobis(X), 0.0)
                wids_test[node] = wt
            all_w = np.unique(np.concatenate([w for w in wids_test.values()])) \
                if wids_test else np.array([], dtype=int)
            y_test = labels(meta, all_w)
            w_anom = all_w[y_test == 1]
            w_nom = all_w[y_test == 0]
        else:
            w_anom = w_nom = np.array([], dtype=int)

        for variant in args.variants:
            a_ref = {n: align(st["d2"], st, variant) for n, st in states.items()}
            a_tst = {n: align(d2_test[n], states[n], variant) for n in d2_test}
            for i_seed, seed in enumerate(SEEDS):
                div = {}
                for node, st in states.items():
                    d = split(st, embargo, i_seed)
                    if d is not None:
                        div[node] = d
                if len(div) < args.nodes_min:
                    cells.append({"run": name, "embargo": embargo, "variant": variant,
                                  "seed": seed, "outcome": "FAILED_C1",
                                  "why": f"only {len(div)} nodes after the split",
                                  "m_alive": m_alive})
                    continue
                cell = one_cell(name, meta, m_alive, embargo, variant, seed,
                                states, a_ref, div, excluded, args)
                cells.append(cell)
                if a_tst and cell.get("pool") is not None:
                    attributions.append(attribute(
                        name, variant, seed, embargo, cell["pool"], a_tst,
                        wids_test, w_anom, w_nom, target, siblings, args.alpha))
                cell.pop("pool", None)
    return {"cells": cells, "attributions": attributions}


def one_cell(name, meta, m_alive, embargo, variant, seed, states, a_ref, div,
             excluded, args) -> dict:
    """Pool, p, gates C1-C4, coverage on the held-out clean data."""
    nodes = [n for n in sorted(div)
             if np.isfinite(a_ref[n][div[n][0]]).sum() >= MIN_CAL
             and np.isfinite(a_ref[n][div[n][1]]).any()]
    if len(nodes) < min(20, args.nodes_min):
        return {"run": name, "embargo": embargo, "variant": variant, "seed": seed,
                "m_alive": m_alive, "pool_nodes": len(nodes), "C1": False, "pool": None,
                "outcome": "FAILED_C1",
                "why": f"only {len(nodes)} nodes with usable calibration and clean data"}
    pool = np.concatenate([a_ref[n][div[n][0]] for n in nodes])
    pool = pool[np.isfinite(pool)]
    n_pool = int(pool.size)
    n_cal_median = int(np.median([int(np.isfinite(a_ref[n][div[n][0]]).sum())
                                  for n in nodes]))

    alphas = [args.alpha, 0.01, ALPHA_HOUR]
    c2 = gate_C2(n_pool, n_cal_median, max(m_alive, len(nodes)), args.alpha, alphas)
    base = {
        "run": name, "embargo": embargo, "variant": variant, "seed": seed,
        "m_alive": m_alive, "pool_nodes": len(nodes), "dropped_nodes": excluded,
        "n_median_fit": int(np.median([states[n]["n_fit"] for n in nodes])),
        "p_median_live": int(np.median([states[n]["p_live"] for n in nodes])),
        "p_live_max": int(np.max([states[n]["p_live"] for n in nodes])),
        "n_pool": n_pool, "n_median_cal": n_cal_median,
        "node_floor": 1.0 / (n_cal_median + 1.0),
        "pool_floor": c2["pool_floor"],
        "floor_ratio": (1.0 / (n_cal_median + 1.0)) / c2["pool_floor"],
        "H_m": c2["H_m"], "by_rank1": c2["by_rank1"],
        "k_min_by": c2["k_min_by"], "k_min_bh": c2["k_min_bh"],
        "k_min_by_node": c2["k_min_by_node"], "k_min_bh_node": c2["k_min_bh_node"],
        "node_never_rejectable_by": c2["node_never_rejectable_by"], "C2": c2["C2"],
        "C1": bool(n_pool >= MIN_POOL and len(nodes) >= MIN_NODES_POOL),
        "nodes_min_used": args.nodes_min,
    }
    if n_pool < 2 * MIN_CAL or len(nodes) < min(20, args.nodes_min):
        # pool materially unusable: there is nothing to measure here
        base["outcome"] = "FAILED_C1"
        base["why"] = f"pool unusable: n_pool={n_pool}, nodes={len(nodes)}"
        base["pool"] = None
        return base
    if not base["C1"]:
        # C1 is a DECLARED gate (n_pool >= 1000, nodes >= 50), not a
        # feasibility condition: the measurement is done anyway, but the cell stays
        # FAILED_C1 and none of its numbers is published as valid. In simulation
        # there are 32 nodes and this gate fires by construction: it is a result
        # on the mechanism (resolution grows with m), not an accident.
        base["why"] = f"under the declared gate: n_pool={n_pool}, nodes={len(nodes)}"
    if not base["C2"]:
        base["outcome"] = "FAILED_C2"
        base["why"] = (f"floor {c2['pool_floor']:.3e} above the threshold of "
                          f"rank 1 {c2['by_rank1']:.3e} or above 1/360")
        base["pool"] = None
        return base

    sc = SplitConformal().fit(pool)
    sc_node = {}
    for n in nodes:
        a = a_ref[n][div[n][0]]
        sc_node[n] = SplitConformal().fit(a[np.isfinite(a)])

    # C3: per-node consistency of the shared quantile ON THE CALIBRATION
    cal_shares, cal_counts = [], []
    for n in nodes:
        a = a_ref[n][div[n][0]]
        a = a[np.isfinite(a)]
        if a.size == 0:
            continue
        cal_shares.append(float(np.mean(sc.pvalues(a) <= args.alpha)))
        cal_counts.append(int(a.size))
    covgap_cal = order_invariant_mean(np.abs(np.asarray(cal_shares) - args.alpha))
    expected_cal = expected_covgap(cal_counts, args.alpha)
    base.update({"covgap_cal": covgap_cal, "covgap_cal_expected": expected_cal,
                 "covgap_cal_ratio": covgap_cal / max(expected_cal, 1e-12)})
    base["C3"] = bool(base["covgap_cal_ratio"] <= C3_RATIO)

    # coverage on the held-out clean data, two lanes and three levels
    p_pool_hold, p_node_hold, per_node = [], [], []
    floor_share = []
    for n in nodes:
        a = a_ref[n][div[n][1]]
        a = a[np.isfinite(a)]
        if a.size == 0:
            continue
        pp = sc.pvalues(a)
        pn = sc_node[n].pvalues(a)
        p_pool_hold.append(pp)
        p_node_hold.append(pn)
        per_node.append((n, pp, pn, a.size))
        # saturation: held-out rows that lie above the WHOLE pool, that is
        # at the floor. They are the ties that can only worsen the ordering.
        floor_share.append(float(np.mean(pp <= 1.0 / (n_pool + 1.0) + 1e-18)))
    pp_all = np.concatenate(p_pool_hold) if p_pool_hold else np.array([])
    pn_all = np.concatenate(p_node_hold) if p_node_hold else np.array([])
    N = int(pp_all.size)
    base["n_hold"] = N
    base["share_to_floor"] = order_invariant_mean(floor_share) \
        if floor_share else float("nan")

    outcome_C4 = True
    for a in alphas:
        lab = "hour" if abs(a - ALPHA_HOUR) < 1e-12 else f"{a:g}"
        cov_pool = float(np.mean(pp_all <= a)) if N else float("nan")
        cov_node = float(np.mean(pn_all <= a)) if N else float("nan")
        lo, hi = interval_99(N, a) if N else (float("nan"), float("nan"))
        inside = bool(N and lo <= cov_pool <= hi)
        base[f"cop_pool_{lab}"] = cov_pool
        base[f"node_cop_{lab}"] = cov_node
        base[f"cop_lo_{lab}"], base[f"cop_hi_{lab}"] = lo, hi
        base[f"C4_{lab}"] = inside
        shares = np.asarray([float(np.mean(pp <= a)) for _, pp, _, _ in per_node])
        shares_n = np.asarray([float(np.mean(pn <= a)) for _, _, pn, _ in per_node])
        base[f"covgap_pool_{lab}"] = order_invariant_mean(np.abs(shares - a))
        base[f"covgap_node_{lab}"] = order_invariant_mean(np.abs(shares_n - a))
        base[f"pool_worst_{lab}"] = float(np.max(shares)) if shares.size else float("nan")
        base[f"nodes_above_2alpha_{lab}"] = float(np.mean(shares > 2 * a)) if shares.size else float("nan")
        if abs(a - args.alpha) < 1e-12:
            outcome_C4 = inside
    base["C4"] = outcome_C4
    failed = [c for c in ("C1", "C2", "C3", "C4") if not base[c]]
    base["outcome"] = "VALID" if not failed else "FAILED_" + ",".join(failed)
    base["pool"] = sc
    return base


def _top(row: pd.Series, ascending: bool) -> tuple[str | None, int]:
    """(winner, how many at the top). No winner if there are ties.

    Ties do NOT assign the first place: it is the conservative choice, and it makes the attribution invariant to renaming without any breaking key. The trap it avoids is the one of _localize, which breaks ties with idxmax on the alphabetical order of the columns (eval_harness.py:157).
    """
    best = row.min() if ascending else row.max()
    how_many = int((row == best).sum())
    if how_many != 1:
        return None, how_many
    return str(row.idxmin() if ascending else row.idxmax()), 1


def _norm_rank(row: pd.Series, target: str, ascending: bool) -> float | None:
    if target not in row.index:
        return None
    v = row[target]
    better = int((row < v).sum() if ascending else (row > v).sum())
    equal = int((row == v).sum())
    mid = better + (equal - 1) / 2.0
    return mid / max(row.size - 1, 1)


def attribute(name, variant, seed, embargo, sc, a_tst, wids_test, w_anom, w_nom,
              target, siblings, alpha) -> dict:
    """Attribution and decision on the test windows.

    TWO rankings, and the difference between the two is a result, not a detail:
      by ALIGNED SCORE: it is the true ranking, at full float resolution;
      by POOL p: it is the same ranking squashed onto the grid of the pool, so with ties at the floor. The p is COARSER than the score by construction, so using it to ORDER throws information away: it serves to DECIDE. The share of ties at the top measures how much confusing them costs.
    """
    A = pd.DataFrame({n: pd.Series(a, index=wids_test[n]) for n, a in a_tst.items()})
    P = pd.DataFrame({n: pd.Series(sc.pvalues(a), index=wids_test[n])
                      for n, a in a_tst.items()})
    won_a = won_p = ties_a = ties_p = won_proc = 0
    ranks, winners = [], {}
    rejected_anom = 0
    for w in w_anom:
        if w not in A.index:
            continue
        ra, rp = A.loc[w].dropna(), P.loc[w].dropna()
        if ra.size < 2:
            continue
        va, qa = _top(ra, ascending=False)
        vp, qp = _top(rp, ascending=True)
        if va is None:
            ties_a += 1
        else:
            winners[va] = winners.get(va, 0) + 1
            won_a += int(va == target)
            won_proc += int(va in siblings)
        if vp is None:
            ties_p += 1
        else:
            won_p += int(vp == target)
        r = _norm_rank(ra, target, ascending=False)
        if r is not None:
            ranks.append(r)
        if rp.size:
            rejected_anom += int(benjamini_yekutieli(rp.to_numpy(), alpha=alpha).any())
    n_anom = int(sum(1 for w in w_anom if w in A.index))

    # decision on the nominal windows of the test session: false alarms per cell
    # and per window, the latter with BY across nodes like the shipped stack.
    idx_nom = P.index.intersection(w_nom)
    nom = P.loc[idx_nom] if idx_nom.size else P.iloc[0:0]
    vals = nom.to_numpy(dtype=float).ravel()
    vals = vals[np.isfinite(vals)]
    false_windows = 0
    for w in idx_nom:
        r = P.loc[w].dropna()
        if r.size:
            false_windows += int(benjamini_yekutieli(r.to_numpy(), alpha=alpha).any())

    # P2 proven, not conjectured: the pool p is ONE monotone
    # decreasing function of the aligned score, so min(p) in the window is that
    # function applied to max(score). With the `max` aggregator the VUS-PR of the
    # two lanes must coincide, except for the ties saturation creates.
    w_all = np.sort(np.concatenate([np.asarray(w_anom, dtype=int),
                                    np.asarray(w_nom, dtype=int)]))
    w_all = np.asarray([w for w in w_all if w in A.index], dtype=int)
    vus_a = vus_p = float("nan")
    if w_all.size >= 4:
        y = np.isin(w_all, np.asarray(w_anom, dtype=int)).astype(int)
        sa = A.loc[w_all].max(axis=1, skipna=True).to_numpy(dtype=float)
        sp = -P.loc[w_all].min(axis=1, skipna=True).to_numpy(dtype=float)
        if y.sum() and (y == 0).sum():
            vus_a = float(vus_pr(np.nan_to_num(sa, nan=np.nanmin(sa)), y))
            vus_p = float(vus_pr(np.nan_to_num(sp, nan=np.nanmin(sp)), y))

    run_first = max(winners, key=lambda k: winners[k]) if winners else None
    contested = bool(run_first and len(winners) > 1 and
                     sorted(winners.values(), reverse=True)[0] ==
                     sorted(winners.values(), reverse=True)[1])

    # Run verdict. With 3-4 anomaly windows per run the plurality of the
    # per-window winners is noisy, so the declared PRIMARY rule is
    # aggregation by MEDIAN of the aligned score over the anomaly
    # windows; plurality and maximum are reported next to it.
    agg = {}
    under = A.loc[A.index.intersection(w_anom)]
    for rule, series in (("median", under.median(axis=0, skipna=True)),
                         ("max", under.max(axis=0, skipna=True))):
        s = series.dropna()
        if s.size < 2:
            agg[f"first_{rule}"] = None
            agg[f"first_target_{rule}"] = False
            agg[f"first_process_{rule}"] = False
            agg[f"rank_norm_{rule}"] = float("nan")
            continue
        v, q = _top(s, ascending=False)
        agg[f"first_{rule}"] = v
        agg[f"first_target_{rule}"] = bool(v == target)
        agg[f"first_process_{rule}"] = bool(v in siblings)
        r = _norm_rank(s, target, ascending=False)
        agg[f"rank_norm_{rule}"] = float("nan") if r is None else r
    return {**agg,
        "run": name, "variant": variant, "seed": seed, "embargo": embargo,
        "anomaly_windows": n_anom,
        "vus_pr_score": vus_a, "vus_pr_pvalue": vus_p,
        "vus_pr_gap": (vus_p - vus_a) if np.isfinite(vus_a) and np.isfinite(vus_p)
        else float("nan"),
        "window_first_target": won_a, "tied_to_top": ties_a,
        "target_first_windows_perp": won_p, "tied_to_top_perp": ties_p,
        "first_share": won_a / n_anom if n_anom else float("nan"),
        "process_first_share": won_proc / n_anom if n_anom else float("nan"),
        "siblings_of_process": len(siblings),
        "share_first_perp": won_p / n_anom if n_anom else float("nan"),
        "median_norm_rank": float(np.median(ranks)) if ranks else float("nan"),
        "rank_norm_min": float(np.min(ranks)) if ranks else float("nan"),
        "first_in_run": run_first,
        "target_first_in_run": bool(run_first == target and not contested),
        "distinct_nodes_to_first": len(winners),
        "rejected_anomaly_window_share": rejected_anom / n_anom if n_anom else float("nan"),
        "fpr_window_test": false_windows / idx_nom.size if idx_nom.size else float("nan"),
        "fpr_cell_test_alpha": float(np.mean(vals <= alpha)) if vals.size else float("nan"),
        "test_cell_fpr_hour": float(np.mean(vals <= ALPHA_HOUR)) if vals.size else float("nan"),
        "nominal_cells": int(vals.size), "nominal_windows": int(idx_nom.size),
    }


# --- C5: renaming invariance, bit for bit ------------------------------------

def gate_C5(ds: Path, name: str, meta: dict, columns: list[str], args) -> dict:
    """Same run twice, the second with opaque labels that INVERT
    the alphabetical order. The p matrix and the verdict must come out identical
    bit for bit (np.array_equal on the floats, not a tolerance)."""
    pre = read(ds / meta["baseline_session"], columns)
    names = sorted(pre["node_name"].astype(str).unique())
    # labels assigned in REVERSE alphabetical order: the order of iteration
    # and stacking changes, and the pool must stay the same multiset.
    mapping = {n: f"z{len(names) - i:05d}" for i, n in enumerate(names)}
    a = measure_run(ds, name, meta, columns, args, name_map=None)
    b = measure_run(ds, name, meta, columns, args, name_map=mapping)
    if a is None or b is None:
        return {"C5": False, "why": "one of the two passes failed"}
    ca = pd.DataFrame(a["cells"]).drop(columns=["pool"], errors="ignore")
    cb = pd.DataFrame(b["cells"]).drop(columns=["pool"], errors="ignore")
    num = [c for c in ca.columns if ca[c].dtype.kind in "fi" and c in cb.columns]
    identical = {c: bool(np.array_equal(ca[c].to_numpy(), cb[c].to_numpy(),
                                        equal_nan=True)) for c in num}
    different = [c for c, ok in identical.items() if not ok]
    out = {"C5_cells": not different, "different_columns": different,
           "n_compared_columns": len(num)}
    if a["attributions"]:
        aa = pd.DataFrame(a["attributions"])
        ab = pd.DataFrame(b["attributions"])
        cols = ["window_first_target", "tied_to_top", "median_norm_rank",
                "distinct_nodes_to_first", "fpr_cell_test_alpha", "first_share",
                "target_first_windows_perp", "fpr_window_test"]
        out["C5_attribution"] = all(
            bool(np.array_equal(aa[c].to_numpy(), ab[c].to_numpy(), equal_nan=True))
            for c in cols)
        out["C5_target"] = bool(np.array_equal(
            aa["target_first_in_run"].to_numpy(),
            ab["target_first_in_run"].to_numpy()))
    out["C5"] = bool(out["C5_cells"] and out.get("C5_attribution", True)
                     and out.get("C5_target", True))
    return out


# --- execution ---------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--tf", type=float, default=0.5)
    ap.add_argument("--embargoes", default="10")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--without-d30", action="store_true")
    ap.add_argument("--only", type=int, default=0)
    ap.add_argument("--skip-test", action="store_true")
    ap.add_argument("--skip-c5", action="store_true")
    ap.add_argument("--nodes-min", type=int, default=MIN_NODES_POOL,
                    help="minimum number of nodes to measure a cell. Gate C1 stays "
                         "declared at 50 whatever this value is: lowering it serves to "
                         "MEASURE a machine with few nodes (the simulation has 32), "
                         "and the cells stay FAILED_C1.")
    ap.add_argument("--out", default=str(NAME_FREE_DIR))
    args = ap.parse_args()
    args.embargoes = [int(x) for x in args.embargoes.split(",")]
    args.variants = [v.strip() for v in args.variants.split(",")]

    ds = Path(args.dataset)
    columns = [m for m in METRICS if not (args.without_d30 and m in D30_COLUMNS)]
    out = Path(args.out)
    tag = Path(args.dataset).name + ("_without_d30" if args.without_d30 else "")

    metas = sorted((ds / "P0").glob("*/meta.json"))
    chosen, skipped = [], []
    for mf in metas:
        name = mf.parent.name
        if PN.is_sealed(name, ds):
            skipped.append(name)
            continue
        chosen.append((name, json.loads(mf.read_text())))
    if args.only:
        chosen = chosen[:args.only]

    print(f"=== M3 pooled conformal calibration, dataset {ds.name}")
    print(f"  columns per node         : {len(columns)}"
          f"{' (without the d30_*)' if args.without_d30 else ''}")
    print(f"  runs of the dataset      : {len(metas)}")
    print(f"  runs in the six sealed boots, EXCLUDED: {len(skipped)}")
    for s in skipped:
        print(f"      {s}")
    print(f"  measured runs            : {len(chosen)}")
    print(f"  alpha                    : {args.alpha}   (plus 0.01 and 1/360 = {ALPHA_HOUR:.6f})")
    print(f"  train_fraction           : {args.tf}")
    print(f"  embargoes                : {args.embargoes}")
    print(f"  alignments               : {args.variants}")
    print(f"  seeds                    : {list(SEEDS)} (cut points of the calibration)")
    print(f"  minimum nodes to measure : {args.nodes_min}"
          f"{'   (C1 stays declared at %d: the cells below stay FAILED_C1)' % MIN_NODES_POOL if args.nodes_min != MIN_NODES_POOL else ''}")
    print()

    cells, attrib = [], []
    t0 = time.time()
    for i, (name, meta) in enumerate(chosen, 1):
        r = measure_run(ds, name, meta, columns, args)
        if r is None:
            print(f"  [{i}/{len(chosen)}] {name}: DROPPED (reference unreadable)")
            continue
        cells.extend(r["cells"])
        attrib.extend(r["attributions"])
        print(f"  [{i}/{len(chosen)}] {name}: {len(r['cells'])} cells, "
              f"{len(r['attributions'])} attributions, {time.time()-t0:.0f}s")

    dc = pd.DataFrame(cells)
    dc.to_csv(out / f"_M3_cells_{tag}.csv", index=False)
    da = pd.DataFrame(attrib)
    if not da.empty:
        da.to_csv(out / f"_M3_attribution_{tag}.csv", index=False)
    print(f"\n  written {out}/_M3_cells_{tag}.csv"
          f"{' and _M3_attribuzione_' + tag + '.csv' if not da.empty else ''}")

    summary(dc, da, args)

    if not args.skip_c5 and chosen:
        name, meta = next(((n, m) for n, m in chosen if "stack_node" in n), chosen[0])
        print(f"\n=== C5 renaming invariance, bit for bit, on {name}")
        a5 = argparse.Namespace(**vars(args))
        a5.embargoes = args.embargoes[:1]
        a5.variants = args.variants
        res = gate_C5(ds, name, meta, columns, a5)
        for k, v in res.items():
            print(f"  {k}: {v}")
    return 0


def summary(dc: pd.DataFrame, da: pd.DataFrame, args) -> None:
    if dc.empty:
        print("no cell")
        return
    print("\n=== OUTCOME OF THE CELLS")
    if "variant" not in dc.columns:
        print(dc["outcome"].value_counts().to_string())
        print("\nno cell passed the minimum number of nodes: nothing to summarise")
        return
    print(dc.groupby(["variant", "embargo"], dropna=False)["outcome"]
          .value_counts().to_string())

    ok = dc[dc["outcome"].astype(str).str.startswith(("VALID", "FAILED_C3", "FAILED_C4"))]
    if ok.empty:
        print("\nno cell beyond the arithmetic gates C1/C2")
        return

    print("\n=== C2 FLOORS (median over the cells, per embargo)")
    g = ok.groupby("embargo")
    print(pd.DataFrame({
        "n_pool": g["n_pool"].median(),
        "n_cal_per_node": g["n_median_cal"].median(),
        "pav_node": g["node_floor"].median(),
        "pav_pool": g["pool_floor"].median(),
        "ratio": g["floor_ratio"].median(),
        "k_min_by_pool": g["k_min_by"].median(),
        "k_min_by_node": g["k_min_by_node"].median(),
        "node_never_reject": g["node_never_rejectable_by"].mean(),
        "pool_nodes": g["pool_nodes"].median(),
        "dropped_nodes": g["dropped_nodes"].median(),
    }).to_string(float_format=lambda x: f"{x:.4g}"))

    print("\n=== C3 ALIGNMENT (calibration CovGap against the binomial expectation)")
    g = ok.groupby(["variant", "embargo"])
    print(pd.DataFrame({
        "covgap_cal": g["covgap_cal"].median(),
        "expected": g["covgap_cal_expected"].median(),
        "ratio": g["covgap_cal_ratio"].median(),
        "ratio_max": g["covgap_cal_ratio"].max(),
        "passes": g["C3"].mean(),
    }).to_string(float_format=lambda x: f"{x:.4g}"))

    print("\n=== C4 COVERAGE ON THE HELD-OUT CLEAN DATA")
    for lab, a in (("0.1", args.alpha), ("0.01", 0.01), ("hour", ALPHA_HOUR)):
        if f"cop_pool_{lab}" not in ok.columns:
            continue
        g = ok.groupby(["variant", "embargo"])
        t = pd.DataFrame({
            "pool_min": g[f"cop_pool_{lab}"].min(),
            "median_pool": g[f"cop_pool_{lab}"].median(),
            "pool_max": g[f"cop_pool_{lab}"].max(),
            "median_node": g[f"node_cop_{lab}"].median(),
            "covgap_pool": g[f"covgap_pool_{lab}"].median(),
            "covgap_node": g[f"covgap_node_{lab}"].median(),
            "worst": g[f"pool_worst_{lab}"].median(),
            "C4_passes": g[f"C4_{lab}"].mean(),
        })
        print(f"\n  alpha = {a:.6g}  (expected = alpha)")
        print(t.to_string(float_format=lambda x: f"{x:.4g}"))

    print("\n=== BAND ACROSS THE EIGHT SEEDS (pooled coverage at alpha, per variant)")
    if "cop_pool_0.1" in ok.columns:
        g = ok.groupby(["variant", "seed"])["cop_pool_0.1"].median().unstack()
        print(g.to_string(float_format=lambda x: f"{x:.4g}"))

    if not da.empty:
        print("\n=== ATTRIBUTION on /move_group, real-node arm")
        print(f"  CONSTANT-NODE FLOOR: 1.000 (the target is /move_group in "
              f"44 runs out of 44). No number below can be read without this line.")
        run_tot = da["run"].nunique()
        g = da.groupby(["variant", "seed"])
        tab = pd.DataFrame({
            "median_first_runs": g["median_first_target"].sum(),
            "max_first_runs": g["max_first_target"].sum(),
            "first_runs_plurality": g["target_first_in_run"].sum(),
            "on_run": g["run"].nunique(),
            "median_process_run": g["median_first_process"].sum(),
            "norm_rank_median": g["norm_rank_median"].median(),
            "window_share": g["first_share"].median(),
            "share_windows_perp": g["share_first_perp"].median(),
            "median_norm_rank": g["median_norm_rank"].median(),
            "tied_to_top": g["tied_to_top"].median(),
            "tied_perp": g["tied_to_top_perp"].median(),
            "first_distinct_nodes": g["distinct_nodes_to_first"].median(),
            "fpr_cell_test": g["fpr_cell_test_alpha"].median(),
            "fpr_window_test": g["fpr_window_test"].median(),
            "vus_score": g["vus_pr_score"].median(),
            "vus_pvalue": g["vus_pr_pvalue"].median(),
            "vus_gap_max": g["vus_pr_gap"].apply(lambda x: x.abs().max()),
            "rejected_anom": g["rejected_anomaly_window_share"].median(),
        })
        print(tab.to_string(float_format=lambda x: f"{x:.4g}"))
        print(f"\n  measured runs of the real-node arm: {run_tot}")
        print("\n  PRIMARY RULE (median of the aligned score over the anomaly "
              "windows): on how many runs the target is first, min/median/max over the eight seeds")
        for (v, e), sub in da.groupby(["variant", "embargo"]):
            n_run = sub["run"].nunique()
            ps = sub.groupby("seed")["median_first_target"].sum()
            pr = sub.groupby("seed")["median_first_process"].sum()
            pm = sub.groupby("seed")["max_first_target"].sum()
            rn = sub.groupby("seed")["norm_rank_median"].median()
            print(f"    {v} emb{e}: median  min {ps.min()}, median {ps.median():.1f}, "
                  f"max {ps.max()}  over {n_run} runs   |  PROCESS  min {pr.min()}, "
                  f"median {pr.median():.1f}, max {pr.max()}  |  by maximum "
                  f"{pm.min()}-{pm.max()}  |  norm. rank {rn.median():.4f}")
        print("\n  who takes the first place with the primary rule, per variant:")
        for v, sub in da.groupby("variant"):
            vc = sub["first_median"].value_counts()
            print(f"    {v}: " + ", ".join(f"{k} {int(n)}" for k, n in vc.head(5).items()))
        print("\n  CONSTANT-NODE FLOOR: 1.000 on the real-node arm (the culprit "
              "does not vary). Whoever always answers «the process of /move_group» takes 22 out of 22 "
              "on that arm and 0 out of 35 on the others, that is 0.386 over 57 "
              "(code_normalizzazione/attribution_of_process.py). No number above "
              "can be read without these two lines.")


if __name__ == "__main__":
    raise SystemExit(main())
