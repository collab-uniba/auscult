#!/usr/bin/env python3
"""POSITIONAL ORACLE: an independent check of a suspicion.

The a-priori rules were written before measuring and never changed afterwards.

The suspicion: on the 30 honest correlation runs a score THAT DOES NOT LOOK AT THE DATA (the plain window index) gets ~0.70 of VUS-PR as a fold mean, because the fault segment always lies in the last third of the recording. If it is true, part of the score of the real models can be explained just by knowing WHAT TIME IT IS.

This module imports the recipes of remeasure_broken_correlation.py, evaluate_step.py and evaluate_broken_correlation_regimes.py without changing them.

Phases (--phases to choose a subset; the phase names are values of the command line):
  position   where the segment falls in every run of the three terrains
  ciechi     the five scores that do not look at the data, on all the terrains
  veri       the 12 L2 cells + l1_bands on the 30 honest runs (the slow phase)
  depura     the two cleaned-up evaluations (b1 restricted, b2 stratified)

The model names, the terrain names, the CSV columns, the npz keys and the output file names are part of the outputs.

Usage:
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ros2_anomaly.evaluation.positional_oracle \\
        --ds-r1 <dataset of regime R1> --ds-r2 experiments/dataset \\
        --out <output folder>
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.config import LEGACY_DATASET_DIR
# remeasure_broken_correlation (FROZEN, import only) brings the handles_unseen=False wrapping, ALLOW,
# CORR_TYPES, labels, select_runs, zmax_scores, load_session, prepare_train_test, WINDOW_S.
from ros2_anomaly.pipeline import remeasure_broken_correlation as rl
from ros2_anomaly.pipeline import evaluate_step as L1
from ros2_anomaly.pipeline import evaluate_broken_correlation_regimes as vlr
from ros2_anomaly.detectors.broken_correlation import eval_harness as harness
from ros2_anomaly.evaluation.vus_pr import vus_pr

BENCH_SEEDS = (0, 1, 7, 42, 101, 555, 2024, 8888)
OLD_REGIME_NOTE = ("*regime rejected by the anti-oracle check, number only "
                   "for comparison")
N_BANDS = 4          # rule 8: quartiles of the ordinal index
BLIND = ("increasing_index", "decreasing_index", "constant",
         "relative_position", "random", "perfect")


# =====================================================================
# The scores that do NOT look at the data (rule 3)
# =====================================================================
def blind_scores(n: int, y: np.ndarray) -> dict:
    """Only from the length of the recording and (for the ceiling) from the label.

    No metric matrix is opened in here.
    """
    i = np.arange(n, dtype=float)
    out = {
        "increasing_index": i.copy(),
        "decreasing_index": -i,
        "constant": np.ones(n, dtype=float),
        "relative_position": (i - i.min()) / (i.max() - i.min()) if n > 1
        else np.zeros(n),
        "perfect": np.asarray(y, dtype=float),
    }
    for s in BENCH_SEEDS:
        out[f"random#{s}"] = np.random.default_rng(s).permutation(n).astype(float)
    return out


# =====================================================================
# The two cleaned-up evaluations (rules 7 and 8)
# =====================================================================
def restricted_indices(y: np.ndarray) -> tuple[np.ndarray, dict]:
    """(b1) interval [onset - k, end + k] with k = windows after the end."""
    n = len(y)
    pos = np.where(y == 1)[0]
    if not len(pos):
        return np.arange(n), {"k_after": 0, "escl": 1, "asymmetric": 0}
    a, b = int(pos[0]), int(pos[-1])
    k = n - 1 - b
    lo = a - k
    asym = 1 if lo < 0 else 0
    lo = max(0, lo)
    idx = np.arange(lo, b + k + 1)
    return idx, {"k_after": int(k), "escl": int(k == 0), "asymmetric": asym,
                 "n_restricted": int(len(idx)),
                 "restricted_prevalence": round(float(y[idx].mean()), 4)}


def quartile_bands(n: int, n_bands: int = N_BANDS) -> np.ndarray:
    """Band index (0..n_bands-1) for every ordinal position."""
    cuts = np.linspace(0, n, n_bands + 1).round().astype(int)
    f = np.zeros(n, dtype=int)
    for j in range(n_bands):
        f[cuts[j]:cuts[j + 1]] = j
    return f


def _mean_rank(v: np.ndarray) -> np.ndarray:
    """Mean rank over ties, 1..n, high = high score.

    Same convention as the rank among nodes of evaluate_slow_drift: without the mean rank a constant score would receive different ranks only because of the order in which it happens to be in the list.
    """
    n = len(v)
    o = (-v).argsort(kind="stable")
    gr = np.empty(n, dtype=float)
    i0 = 0
    while i0 < n:
        i1 = i0
        while i1 + 1 < n and v[o[i1 + 1]] == v[o[i0]]:
            i1 += 1
        gr[o[i0:i1 + 1]] = (i0 + i1) / 2.0 + 1.0
        i0 = i1 + 1
    return gr


def stratify(s: np.ndarray, bands: np.ndarray) -> np.ndarray:
    """(b2) mean rank inside the band, divided by (size + 1)."""
    out = np.zeros(len(s), dtype=float)
    for j in np.unique(bands):
        m = bands == j
        v = np.asarray(s, dtype=float)[m]
        v = np.where(np.isfinite(v), v, -np.inf)
        out[m] = _mean_rank(v) / (m.sum() + 1.0)
    return out


def safe_vus(s, y) -> float:
    s = np.asarray(s, dtype=float)
    s = np.where(np.isfinite(s), s, np.nanmin(s[np.isfinite(s)]) - 1.0
                 if np.isfinite(s).any() else 0.0)
    if int(np.sum(y)) == 0 or int(np.sum(y)) == len(y):
        return float("nan")
    return float(vus_pr(s, np.asarray(y, dtype=int)))


def three_evaluations(s: np.ndarray, y: np.ndarray, idx_r: np.ndarray,
                      bands: np.ndarray) -> tuple[float, float, float]:
    full = safe_vus(s, y)
    restr = safe_vus(np.asarray(s)[idx_r], np.asarray(y)[idx_r])
    strat = safe_vus(stratify(np.asarray(s, dtype=float), bands), y)
    return full, restr, strat


# ===================================================================== PHASE position (rule 5)
# =====================================================================
def collect_position(dataset: Path, sel, terrain: str, note: str,
                     man: dict) -> list[dict]:
    rows = []
    for r in sel:
        rid = r["run_id"]
        meta = json.loads((dataset / "P0" / rid / "meta.json").read_text())
        df = pd.read_csv(dataset / meta["input_session"] / "aggregated_000.csv",
                         usecols=["window_id"])
        wid = np.asarray(sorted(df["window_id"].unique()), dtype=int)
        y = rl.labels(meta, wid)
        n = len(wid)
        pos = np.where(y == 1)[0]
        a = int(pos[0]) if len(pos) else -1
        b = int(pos[-1]) if len(pos) else -1
        info = man.get(rid, {})
        proto = info.get("protocol") or {}
        rows.append(dict(
            ground=terrain, run_id=rid, fold=r.get("fold", ""),
            block=r.get("block", ""), type=r.get("type", ""),
            n_windows=n, first_wid=int(wid[0]), last_wid=int(wid[-1]),
            recording_duration_s=round(float((n - 1) * rl.WINDOW_S), 1),
            onset_index=a, end_index=b,
            window_segment_duration=int(y.sum()),
            segment_duration_s=round(float(int(y.sum()) * rl.WINDOW_S), 1),
            start_fraction=round(a / (n - 1), 4) if a >= 0 and n > 1 else "",
            end_fraction=round(b / (n - 1), 4) if b >= 0 and n > 1 else "",
            duration_fraction=round(float(y.sum()) / n, 4),
            windows_after_end=int(n - 1 - b) if b >= 0 else "",
            prevalence=round(float(y.mean()), 4),
            node_baseline_s=proto.get("node_baseline_s", ""),
            baseline_jitter_max_s=proto.get("baseline_jitter_max_s", ""),
            baseline_jitter_s=proto.get("baseline_jitter_s", ""),
            baseline_total_s=proto.get("baseline_total_s", ""),
            start_seconds=info.get("start_seconds", ""),
            end_seconds=info.get("end_seconds", ""),
            note=note,
        ))
    return rows


# =====================================================================
# PHASE ciechi (rule 3)
# =====================================================================
def measure_blind(dataset: Path, sel, terrain: str, note: str) -> list[dict]:
    rows = []
    for r in sel:
        rid = r["run_id"]
        meta = json.loads((dataset / "P0" / rid / "meta.json").read_text())
        df = pd.read_csv(dataset / meta["input_session"] / "aggregated_000.csv",
                         usecols=["window_id"])
        wid = np.asarray(sorted(df["window_id"].unique()), dtype=int)
        y = rl.labels(meta, wid)
        if not y.sum():
            continue
        n = len(wid)
        idx_r, info_r = restricted_indices(y)
        bands = quartile_bands(n)
        for name, s in blind_scores(n, y).items():
            full, restr, strat = three_evaluations(s, y, idx_r, bands)
            rows.append(dict(
                ground=terrain, run_id=rid, fold=r.get("fold", ""),
                type=r.get("type", ""), model=name,
                vus_pr=round(full, 4),
                vus_pr_restricted=round(restr, 4) if np.isfinite(restr) else "",
                vus_pr_stratified=round(strat, 4),
                n_windows=n, k_after=info_r["k_after"],
                n_restricted=info_r.get("n_restricted", ""),
                restricted_prevalence=info_r.get("restricted_prevalence", ""),
                note=note))
    return rows


# =====================================================================
# PHASE veri: per-window scores of the 12 L2 cells + l1_bands
# =====================================================================
def real_run_scores(dataset: Path, rid: str) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return (wid, y, {cell: scores}) with the frozen recipe."""
    run_dir = dataset / "P0" / rid
    meta = json.loads((run_dir / "meta.json").read_text())
    scores: dict = {}
    wid = y = None
    for cell, name, kw in vlr.ALL_HARNESS_CELLS:
        res = harness.evaluate_run(run_dir, name, model_kwargs=kw,
                                   threshold=rl.GRID_THRESHOLD,
                                   repo_root=dataset,
                                   metric_allowlist=rl.ALLOW)
        s = np.asarray(res["scores"], dtype=float)
        w = np.asarray(res["window_ids"], dtype=int)
        if wid is None:
            wid, y = w, np.asarray(res["y_true"], dtype=int)
        elif not np.array_equal(wid, w):
            raise RuntimeError(f"inconsistent windows across cells on {rid}")
        scores[cell] = s
    # zmax_r: custom path of the remeasurement
    m_tr = rl.load_session(dataset / meta["baseline_session"])
    m_te = rl.load_session(dataset / meta["input_session"])
    z_tr, z_te, m_al = rl.prepare_train_test(m_tr, m_te)
    _, _, s_te, _ = rl.zmax_scores(z_tr, z_te, m_tr, m_al)
    w2 = np.asarray(z_te.index, dtype=int)
    if not np.array_equal(wid, w2):
        raise RuntimeError(f"inconsistent zmax_r windows on {rid}")
    scores["zmax_r"] = np.asarray(s_te, dtype=float)
    # l1_bands: continuous score of the band detector
    m_ref = L1.build_matrix(L1.load_aggregated(dataset / meta["baseline_session"],
                                               L1.ALLOW))
    m_tst = L1.build_matrix(L1.load_aggregated(dataset / meta["input_session"],
                                               L1.ALLOW))
    res1 = L1.evaluate_session(m_ref, m_tst)
    if not np.array_equal(wid, np.asarray(res1["wid"], dtype=int)):
        raise RuntimeError(f"inconsistent l1 windows on {rid}")
    scores["l1_bands"] = np.asarray(res1["score"], dtype=float)
    return wid, y, scores


# =====================================================================
def per_fold(df: pd.DataFrame, col: str) -> pd.DataFrame:
    d = df[pd.to_numeric(df[col], errors="coerce").notna()].copy()
    d[col] = d[col].astype(float)
    return (d.groupby(["ground", "model", "fold"])[col]
             .agg(["mean", "count"]).reset_index()
             .rename(columns={"mean": col, "count": "n_run"}))


def fold_mean(pf: pd.DataFrame, col: str) -> pd.DataFrame:
    return (pf.groupby(["ground", "model"])[col].mean().round(4)
              .reset_index().rename(columns={col: f"{col}_fold_mean"}))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ds-r1", type=Path, required=True, help="dataset of regime R1")
    ap.add_argument("--ds-r2", type=Path, default=LEGACY_DATASET_DIR, help="dataset of regime R2")
    ap.add_argument("--out", type=Path, required=True, help="output folder")
    ap.add_argument("--phases", nargs="*",
                    default=["position", "blind", "real", "clean"], help="phases to run")
    args = ap.parse_args(argv)
    ds1 = args.ds_r1.expanduser().resolve()
    ds2 = args.ds_r2.expanduser().resolve()
    out = args.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    man1 = json.loads((ds1 / "manifest.json").read_text())["runs"]
    man2 = json.loads((ds2 / "manifest.json").read_text())["runs"]
    sel_r1 = rl.select_runs(ds1)                       # 30 honest corr
    _, creep1 = L1.select(ds1, True)                   # 6 honest creep
    sel_r2 = vlr.select_runs_r2(ds2)                   # 25 old corr*
    corr2, creep2 = L1.select(ds2, False)
    creep2 = [c for c in creep2 if c["type"] == "cpu_creep"]
    print(f"== terrains: R1 corr {len(sel_r1)} runs / "
          f"{len({r['fold'] for r in sel_r1})} folds, "
          f"R1 creep {len(creep1)}, R2* corr {len(sel_r2)} runs / "
          f"{len({r['fold'] for r in sel_r2})} folds, R2* creep {len(creep2)}",
          flush=True)

    terrains = [("r1_corr", ds1, sel_r1, "", man1),
                ("r1_creep", ds1, creep1, "", man1),
                ("r2_corr", ds2, sel_r2, OLD_REGIME_NOTE, man2),
                ("r2_creep", ds2, creep2, OLD_REGIME_NOTE, man2)]

    # ---------------- PHASE position ----------------
    if "position" in args.phases:
        rows = []
        for name, ds, sel, note, man in terrains:
            rows += collect_position(ds, sel, name, note, man)
        pos = pd.DataFrame(rows)
        pos.to_csv(out / "segment_position.csv", index=False)
        print(f"== position: {len(pos)} runs [{time.time()-t0:.0f}s]", flush=True)
        for t in pos.ground.unique():
            d = pos[pos.ground == t]
            fi = pd.to_numeric(d.start_fraction, errors="coerce")
            print(f"   {t}: start fraction mean {fi.mean():.4f} "
                  f"sd {fi.std(ddof=0):.4f} [{fi.min():.4f}-{fi.max():.4f}], "
                  f"n_windows {d.n_windows.min()}-{d.n_windows.max()}")

    # ---------------- PHASE ciechi ----------------
    if "blind" in args.phases:
        rows = []
        for name, ds, sel, note, man in terrains:
            rows += measure_blind(ds, sel, name, note)
        bl = pd.DataFrame(rows)
        bl.to_csv(out / "blind_per_run.csv", index=False)
        pf = per_fold(bl, "vus_pr")
        pf.to_csv(out / "blind_per_fold.csv", index=False)
        print(f"== blind: {len(bl)} rows [{time.time()-t0:.0f}s]", flush=True)
        print(fold_mean(pf, "vus_pr").to_string(index=False))

    # ---------------- PHASE veri ----------------
    cache = out / "scores_r1.npz"
    if "real" in args.phases:
        blob, order = {}, []
        for j, r in enumerate(sel_r1, 1):
            rid = r["run_id"]
            wid, y, scores = real_run_scores(ds1, rid)
            blob[f"{rid}|wid"] = wid
            blob[f"{rid}|y"] = y
            for cell, s in scores.items():
                blob[f"{rid}|{cell}"] = s
            order.append(rid)
            print(f"   [{j}/{len(sel_r1)}] {rid} "
                  f"({len(scores)} cells) [{time.time()-t0:.0f}s]", flush=True)
        blob["__order__"] = np.array(order)
        blob["__cells__"] = np.array(sorted(
            {c for c, _, _ in vlr.ALL_HARNESS_CELLS} | {"zmax_r", "l1_bands"}))
        np.savez_compressed(cache, **blob)
        print(f"== real: written {cache} [{time.time()-t0:.0f}s]", flush=True)

    # ---------------- PHASE depura ----------------
    if "clean" in args.phases:
        z = np.load(cache, allow_pickle=False)
        order = [str(x) for x in z["__order__"]]
        cells = [str(x) for x in z["__cells__"]]
        fold_of = {r["run_id"]: r["fold"] for r in sel_r1}
        type_of = {r["run_id"]: r["type"] for r in sel_r1}
        rows, band_rows = [], []
        for rid in order:
            y = z[f"{rid}|y"].astype(int)
            n = len(y)
            idx_r, info_r = restricted_indices(y)
            bands = quartile_bands(n)
            for j in range(N_BANDS):
                m = bands == j
                band_rows.append(dict(
                    run_id=rid, band=j, n_windows=int(m.sum()),
                    anomalous_fraction=round(float(y[m].mean()), 4)))
            everything = {c: z[f"{rid}|{c}"] for c in cells}
            everything.update(blind_scores(n, y))
            for name, s in everything.items():
                full, restr, strat = three_evaluations(np.asarray(s, float), y,
                                                       idx_r, bands)
                rows.append(dict(
                    ground="r1_corr", run_id=rid, fold=fold_of[rid],
                    type=type_of[rid], model=name,
                    vus_pr=round(full, 4),
                    vus_pr_restricted=round(restr, 4) if np.isfinite(restr) else "",
                    vus_pr_stratified=round(strat, 4),
                    n_windows=n, k_after=info_r["k_after"],
                    n_restricted=info_r.get("n_restricted", ""),
                    restricted_prevalence=info_r.get("restricted_prevalence", "")))
        pr = pd.DataFrame(rows)
        pr.to_csv(out / "r1_per_run_all.csv", index=False)
        pd.DataFrame(band_rows).to_csv(out / "r1_bands.csv", index=False)
        tab = None
        for col in ("vus_pr", "vus_pr_restricted", "vus_pr_stratified"):
            pf = per_fold(pr, col)
            pf.to_csv(out / f"r1_per_fold_{col}.csv", index=False)
            mf = fold_mean(pf, col)
            tab = mf if tab is None else tab.merge(mf, on=["ground", "model"])
        # per-run median next to the fold mean
        med = (pr.groupby("model")["vus_pr"].median().round(4).reset_index()
                 .rename(columns={"vus_pr": "vus_pr_median_run"}))
        tab = tab.merge(med, on="model")
        tab = tab.sort_values("vus_pr_mean_fold", ascending=False)
        tab.to_csv(out / "r1_table.csv", index=False)
        print(f"== cleanup [{time.time()-t0:.0f}s]", flush=True)
        print(tab.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
