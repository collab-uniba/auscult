#!/usr/bin/env python3
"""step_multi_method.py: the REAL L1, ensemble of four, K rule, vote.

NEW file. It modifies no frozen script, nor the `l1_detector` package (now ros2_anomaly.detectors.step) nor `shared/eval/baselines` (now ros2_anomaly.detectors.step.baselines): it imports them and uses them as they are.

A PRIORI RULES declared BEFORE measuring:

In short:
- five per-series detectors: l1 (frozen band, the same as in the rejection), l1_mobile (same band but with the package buffer active), zscore (3 sigma), spot (q=1e-3, u=0.98), adwin (delta=0.002);
- K rule over {1,2,5,8,20} (the historical grid of phase3_v3), vote over any/majority/strict/unanimous (ros2_anomaly/detectors/step/baselines/ensemble.py);
- three PRIMARY configurations: band_only_K1 (the rejection), four_majority_K5 (the code defaults), four_unanimous_K2 (the best overall already published in phase3_v3);
- three terrains: 23 overt faults (with asterisk), 30 honest corr runs, false alarm rate on the 4 non-cohabited baselines b15-b18 (plus b0-b3);
- three floors: null, stopwatch, leave-one-fold-out positional oracle.

Usage:
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python \\
      -m ros2_anomaly.pipeline.step_multi_method \\
      --ds-overt <dataset> \\
      --ds-r1 <ds_flag_20> \\
      --out <output folder>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from ros2_anomaly.config import LEGACY_DATASET_DIR  # noqa: E402
from ros2_anomaly.evaluation.vus_pr import vus_pr  # noqa: E402
from ros2_anomaly.detectors.step.baselines import make_detector  # noqa: E402
from ros2_anomaly.detectors.step.baselines.ensemble import VOTING_RULES  # noqa: E402
from ros2_anomaly.detectors.step.series_detector import L1StatGateDetector  # noqa: E402

from ros2_anomaly.pipeline import evaluate_step as L1          # noqa: E402  (frozen, import only)
from ros2_anomaly.pipeline import step_real_node_faults as FR         # noqa: E402  (for select_overt_faults)

ALLOW = L1.ALLOW
SPLIT_BASELINE = L1.SPLIT_BASELINE
WINDOW_S = L1.WINDOW_S
K_GATING = L1.K_GATING
N_MIN = L1.N_MIN

# ---- a priori rules of this lane ----
K_GRID = (1, 2, 5, 8, 20)                     # historical grid of phase3_v3
RULES = ("any", "majority", "strict", "unanimous")
DETECTORS = ("l1", "l1_mobile", "zscore", "spot", "adwin")
FOUR = ("l1", "zscore", "spot", "adwin")
FOUR_MOB = ("l1_mobile", "zscore", "spot", "adwin")
PRIMARY = ("band_only_K1", "four_majority_K5", "four_unanimous_K2")
LIFT = 2.0
ABSOLUTE = 0.50
# Written into the CSV rows.
NOTE = ("*regime rejected by the anti-oracle check, number only for "
        "comparison")
CLEAN_BASELINES = ("2026-08-12_block15__baseline",
                   "2026-08-13_block16__baseline",
                   "2026-08-13_block17__baseline",
                   "2026-08-13_block18__baseline")


# =====================================================================
# the engine: raw counts per detector, once per run
# =====================================================================
def count_dirty(m_ref, m_te) -> dict:
    """For each detector, the number of judgeable cells flagged in each window of the test session. No K threshold is applied here."""
    med, mad, scale, judgeable = L1.l1_bands(m_ref)
    cols = list(m_ref.values.columns)
    Vr = m_ref.values.to_numpy(dtype=float)
    Pr = m_ref.presence.to_numpy(dtype=bool)
    Vt = m_te.values.reindex(columns=cols).to_numpy(dtype=float)
    Pt = m_te.presence.reindex(columns=cols, fill_value=False).to_numpy(dtype=bool)
    wid = np.asarray(m_te.values.index, dtype=int)
    observed = Pt & np.isfinite(np.where(Pt, Vt, np.nan)) & judgeable[None, :]
    nT = len(wid)

    # frozen l1: identical to evaluate_step.evaluate_session (vectorised)
    dev = np.abs(np.where(observed, Vt, np.nan) - med[None, :])
    viol_l1 = observed & (dev > K_GATING * mad[None, :])

    n_dirty = {d: np.zeros(nT, dtype=int) for d in DETECTORS}
    n_dirty["l1"] = viol_l1.sum(axis=1).astype(int)

    # SPOT has TWO fallbacks, not one (ros2_anomaly/detectors/step/baselines/spot.py:84 and :96).
    # The first fires below 50 reference windows. The second fires when there
    # are enough windows but the exceedances above the 0.98 quantile are fewer
    # than 5, and with u = sv[int(0.98*n)] this happens for every n below 251:
    # it is the branch that really fired and that no counter watched.
    n_spot_few = 0          # branch 1: fewer than 50 reference windows
    n_spot_tail = 0         # branch 2: sparse tail, fewer than 5 exceedances above u
    n_spot_fit = 0          # cells on which SPOT was really trained
    judgeable_idx = np.flatnonzero(judgeable)
    for j in judgeable_idx:
        ref_ok = Pr[:, j] & np.isfinite(Vr[:, j])
        ref = Vr[ref_ok, j]
        if ref.size == 0:
            continue
        rows = np.flatnonzero(observed[:, j])
        if rows.size == 0:
            continue
        vals = Vt[rows, j]
        n_spot_fit += 1
        for name in ("zscore", "spot", "adwin", "l1_mobile"):
            if name == "l1_mobile":
                det = L1StatGateDetector(
                    estimator="median_mad", k_gating=K_GATING,
                    transform="identity", absolute_floor_gating=None,
                    n_min_samples=N_MIN, exclude_flagged_from_buffer=True,
                    freeze_buffer=False)
            else:
                det = make_detector(name)
            det.fit(ref.tolist())
            if name == "spot":
                # read the detector state instead of redoing its computation:
                # u stays None only in branch 1, and _n_excesses < 5 is branch 2.
                if getattr(det, "u", None) is None:
                    n_spot_few += 1
                elif int(getattr(det, "_n_excesses", 0)) < 5:
                    n_spot_tail += 1
            boot = n_dirty[name]
            for i, v in zip(rows, vals):
                if det.predict(float(v)):
                    boot[i] += 1

    return dict(wid=wid, n_dirty=n_dirty, n_obs=observed.sum(axis=1).astype(int),
                n_judg=int(judgeable.sum()), n_ref_cells=len(cols),
                n_ref_windows=int(Vr.shape[0]),
                # WARNING: this key counted branch 1
                # only. Now it is the sum of the two branches, and the two
                # terms are in the keys next to it.
                n_fallback_spot_cells=n_spot_few + n_spot_tail,
                n_few_fallback_spot_cells=n_spot_few,
                n_tail_fallback_spot_cells=n_spot_tail,
                n_cells_spot_fit=n_spot_fit)


def configurations(res: dict) -> dict:
    """From the raw counts to the (score, decision) of every configuration.

    score = n_dirty for the single detectors, n_votes for the ensembles.
    """
    nd = res["n_dirty"]
    out = {}
    for K in K_GRID:
        votes = {d: (nd[d] >= K).astype(int) for d in DETECTORS}
        out[f"band_only_K{K}"] = (nd["l1"].astype(float), votes["l1"])
        for d in ("l1_mobile", "zscore", "spot", "adwin"):
            out[f"{d}_only_K{K}"] = (nd[d].astype(float), votes[d])
        for fam, members in (("four", FOUR), ("four_moving", FOUR_MOB)):
            nv = np.sum([votes[d] for d in members], axis=0)
            for rule in RULES:
                dec = np.array([VOTING_RULES[rule]([votes[d][i] for d in members])
                                for i in range(len(nv))], dtype=int)
                out[f"{fam}_{rule}_K{K}"] = (nv.astype(float), dec)
    return out


# =====================================================================
# the three floors (rule 8)
# =====================================================================
def floor_scores(n: int) -> dict:
    i = np.arange(n, dtype=float)
    return {"constant_null": np.ones(n, dtype=float), "clock": i.copy()}


def fraction_template(y_others: list[np.ndarray], n: int) -> np.ndarray:
    """Mean of the other runs' labels mapped onto the fraction axis.
    Faithful copy of positional_oracle_loo.fraction_template."""
    s = np.zeros(n, dtype=float)
    x = np.linspace(0.0, 1.0, n)
    for y in y_others:
        m = len(y)
        idx = np.clip(np.round(x * (m - 1)).astype(int), 0, m - 1)
        s += y[idx]
    return s / max(len(y_others), 1)


def safe_vus(s, y) -> float:
    s = np.asarray(s, dtype=float)
    y = np.asarray(y, dtype=int)
    if y.sum() == 0 or y.sum() == len(y):
        return float("nan")
    return float(vus_pr(s, y))


# =====================================================================
def measure_run(dataset: Path, r: dict) -> tuple[dict, np.ndarray, dict]:
    meta = json.loads((dataset / "P0" / r["run_id"] / "meta.json").read_text())
    m_ref = L1.build_matrix(L1.load_aggregated(dataset / meta["baseline_session"], ALLOW))
    m_te = L1.build_matrix(L1.load_aggregated(dataset / meta["input_session"], ALLOW))
    res = count_dirty(m_ref, m_te)
    y = L1.labels(meta, res["wid"])
    return res, y, meta


def rows_of_one_run(r: dict, res: dict, y: np.ndarray, terrain: str,
                    note: str) -> list[dict]:
    wid = res["wid"]
    n = len(wid)
    prev = float(y.mean())
    pos = np.flatnonzero(y == 1)
    onset = int(pos[0]) if pos.size else -1
    end = int(pos[-1]) if pos.size else -1
    pre = np.arange(n) < onset if onset >= 0 else np.ones(n, bool)
    rows = []
    for name, (score, dec) in configurations(res).items():
        v = safe_vus(score, y)
        inside = np.zeros(n, bool)
        if onset >= 0:
            inside[onset:end + 1] = True
        idx_det = np.flatnonzero((dec == 1) & inside)
        w_det = int(idx_det[0]) if idx_det.size else -1
        n_alarms = int(dec.sum())
        n_alarms_inside = int((dec[inside] == 1).sum())
        prec = (n_alarms_inside / n_alarms) if n_alarms else float("nan")
        rows.append(dict(
            ground=terrain, run_id=r["run_id"], fold=r.get("fold", ""),
            block=r.get("block", ""), type=r.get("type", ""),
            configuration=name,
            n_windows=n, n_segment_windows=int(y.sum()),
            prevalence=round(prev, 4),
            vus_pr=round(v, 4) if np.isfinite(v) else "",
            detected=int(w_det >= 0),
            latency_s=(w_det - onset) * WINDOW_S if w_det >= 0 else "",
            n_alarms=n_alarms, n_alarms_inside=n_alarms_inside,
            alarm_precision=round(prec, 4) if np.isfinite(prec) else "",
            windows_preonset=int(pre.sum()),
            preonset_flagged=int((dec == 1)[pre].sum()),
            fraction_preonset=round(float((dec == 1)[pre].mean()), 4)
            if pre.sum() else "",
            caught_lift2=int(np.isfinite(v) and v >= LIFT * prev),
            absolute_caught=int(np.isfinite(v) and v >= ABSOLUTE),
            operating_caught=int(w_det >= 0 and np.isfinite(prec)
                                and prec >= LIFT * prev),
            n_judgeable_cells=res["n_judg"],
            n_reference_windows=res["n_ref_windows"],
            n_cells_spot_fit=res["n_cells_spot_fit"],
            n_fallback_spot_cells=res["n_fallback_spot_cells"],
            n_few_fallback_spot_cells=res["n_few_fallback_spot_cells"],
            n_tail_fallback_spot_cells=res["n_tail_fallback_spot_cells"],
            note=note))
    return rows


def cell_rows(r: dict, res: dict, terrain: str, note: str) -> list[dict]:
    """False alarms per cell: mean fraction of judgeable cells flagged."""
    n_observed = np.maximum(res["n_obs"], 1)
    out = []
    for d in DETECTORS:
        out.append(dict(ground=terrain, session=r["run_id"], detector=d,
                        cell_mean_fraction=round(
                            float(np.mean(res["n_dirty"][d] / n_observed)), 4),
                        n_median_dirty=float(np.median(res["n_dirty"][d])),
                        n_median_observed_cells=float(np.median(res["n_obs"])),
                        n_judgeable_cells=res["n_judg"],
                        n_reference_windows=res["n_ref_windows"],
                        n_cells_spot_fit=res["n_cells_spot_fit"],
                        n_fallback_spot_cells=res["n_fallback_spot_cells"],
                        n_few_fallback_spot_cells=res["n_few_fallback_spot_cells"],
                        n_tail_fallback_spot_cells=res["n_tail_fallback_spot_cells"],
                        note=note))
    return out


# =====================================================================
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ds-overt", type=Path, default=LEGACY_DATASET_DIR)
    ap.add_argument("--ds-r1", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--phases", default="overt,corr,false_alarms,floors")
    args = ap.parse_args(argv)
    dsf = args.ds_overt.expanduser().resolve()
    dsr = args.ds_r1.expanduser().resolve()
    out = args.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    phases = set(args.phases.split(","))
    t0 = time.time()

    rows, cells, false_rows, floors = [], [], [], []

    # ---------------- (a) 23 overt faults ----------------
    if "overt" in phases:
        overt, creep = FR.select_overt_faults(dsf)
        print(f"== overt faults: {len(overt)} runs, {len(creep)} creep")
        overt_labels = {}
        for r in overt:
            res, y, meta = measure_run(dsf, r)
            rows += rows_of_one_run(r, res, y, "overt", NOTE)
            cells += cell_rows(r, res, "overt", NOTE)
            if y.sum():
                overt_labels[r["run_id"]] = (y.astype(int), r.get("fold", ""))
            print(f"   {r['run_id']} [{time.time()-t0:.0f}s]", flush=True)
        # determinism: one run measured twice
        r0 = overt[0]
        res_a, y_a, _ = measure_run(dsf, r0)
        res_b, _, _ = measure_run(dsf, r0)
        equal = all(np.array_equal(res_a["n_dirty"][d], res_b["n_dirty"][d])
                    for d in DETECTORS)
        pd.DataFrame([dict(run_id=r0["run_id"], identical_executions_two=int(equal),
                           note="no seed: the five detectors are deterministic")
                      ]).to_csv(out / "mm_determinism.csv", index=False)
        print(f"   determinism: {equal}")
        # floors on the overt-fault terrain
        if "floors" in phases:
            floors += terrain_floors(overt_labels, "overt", NOTE)

    # ---------------- (b) 30 honest corr runs ----------------
    if "corr" in phases:
        corr, creep1 = L1.select(dsr, True)
        print(f"== honest corr: {len(corr)} runs")
        corr_labels = {}
        for r in corr:
            res, y, meta = measure_run(dsr, r)
            rows += rows_of_one_run(r, res, y, "r1_corr", "")
            cells += cell_rows(r, res, "r1_corr", "")
            if y.sum():
                corr_labels[r["run_id"]] = (y.astype(int), r.get("fold", ""))
            print(f"   {r['run_id']} [{time.time()-t0:.0f}s]", flush=True)
        if "floors" in phases:
            floors += terrain_floors(corr_labels, "r1_corr", "")

    # ---------------- (c) false alarm rate on the baselines ----------------
    if "false_alarms" in phases:
        groups = [(dsr, list(CLEAN_BASELINES), "b15_b18_not_cohabited", ""),
                  (dsf, [f"{b}__baseline" for b in
                         ("2026-07-30_block0", "2026-07-30_block1",
                          "2026-07-30_block2", "2026-07-30_block3")],
                   "b0_b3_overt_ground", NOTE)]
        for ds, names, group, note in groups:
            for name in names:
                ses = ds / "sessions" / name
                if not ses.is_dir():
                    print(f"   WARNING: no baseline {name}, skipped")
                    continue
                df = L1.load_aggregated(ses, ALLOW)
                wids = np.asarray(sorted(df["window_id"].unique()), dtype=int)
                w_split = wids[SPLIT_BASELINE]
                m_ref = L1.build_matrix(df[df["window_id"] < w_split])
                m_te = L1.build_matrix(df[df["window_id"] >= w_split])
                res = count_dirty(m_ref, m_te)
                n = len(res["wid"])
                for cfg, (score, dec) in configurations(res).items():
                    false_rows.append(dict(
                        group=group, session=name, configuration=cfg,
                        n_evaluated_windows=n,
                        flagged_windows=int(dec.sum()),
                        window_fraction=round(float(dec.mean()), 4),
                        n_judgeable_cells=res["n_judg"],
                        n_reference_windows=res["n_ref_windows"],
                        n_cells_spot_fit=res["n_cells_spot_fit"],
                        n_fallback_spot_cells=res["n_fallback_spot_cells"],
                        n_few_fallback_spot_cells=res["n_few_fallback_spot_cells"],
                        n_tail_fallback_spot_cells=res["n_tail_fallback_spot_cells"],
                        note=note))
                cells += cell_rows(dict(run_id=name), res,
                                   f"baseline_{group}", note)
                print(f"   {name} [{time.time()-t0:.0f}s]", flush=True)

    # ---------------- writing ----------------
    if rows:
        pd.DataFrame(rows).to_csv(out / "mm_per_run.csv", index=False)
    if cells:
        pd.DataFrame(cells).to_csv(out / "mm_false_alarms_per_cell.csv", index=False)
    if false_rows:
        pd.DataFrame(false_rows).to_csv(out / "mm_false_alarms_baseline.csv", index=False)
    if floors:
        pd.DataFrame(floors).to_csv(out / "mm_floors.csv", index=False)
    print(f"== DONE in {(time.time()-t0)/60:.1f} min -> {out}")
    return 0


def terrain_floors(labels_by_run: dict, terrain: str, note: str) -> list[dict]:
    """The three floors on the runs of the terrain, run by run."""
    rows = []
    for rid, (y, fold) in labels_by_run.items():
        n = len(y)
        other_folds = [yy for k, (yy, f) in labels_by_run.items() if f != fold]
        p = floor_scores(n)
        p["oracle_fraction_loo_fold"] = fraction_template(other_folds, n)
        for name, s in p.items():
            rows.append(dict(ground=terrain, run_id=rid, fold=fold,
                             floor=name,
                             vus_pr=round(safe_vus(s, y), 4),
                             n_windows=n, n_other_fold=len(other_folds),
                             note=note))
    return rows


if __name__ == "__main__":
    sys.exit(main())
