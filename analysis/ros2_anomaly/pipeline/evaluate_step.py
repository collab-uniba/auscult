#!/usr/bin/env python3
"""evaluate_step.py: the L1 row of the general campaign (L1 lane).

This is the row of L1 in the table, measured with the same conventions as the L2 remeasure so that the comparison with ecod_control and pca_node_fusion is fair.

A PRIORI RULES (declared BEFORE measuring, and repeated in SUMMARY.md):

- L1 specification = the DEFAULTS of ros2_anomaly/detectors/step/series_detector.py, read below without choosing new ones: median_mad, k = 1.5 applied directly to the MAD (without 1.4826), transform identity, no floor, minimum support n_min_samples = 20.
- Band frozen on the P0 reference of the run (freeze_buffer semantics).
- Persistence = 1 window (max_violations_per_series = 0 in the package: one violation flags the window).
- Score per window (a row comparable with the L2 table: it is the fixed-band version of zmax) = max |x - reference_median| / scale over the judgeable cells; scale = MAD, falling back to the spread and then to 1.0 ONLY for the continuous score. The binary flag uses the exact band (raw MAD).
- Columns: the remeasure allowlist (no d30_, no unseen channel).
- Baseline: cut SPLIT_BASELINE = 52 as in the remeasure.

Usage:
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python \\
      -m ros2_anomaly.pipeline.evaluate_step --dataset <ds> --out <dir> \\
      [--only-oracle-anti] [--perfold-remeasure <csv>] \\
      [--perrun-ecod <csv>] [--perrun-pnf <csv>] [--note-regime "..."]

Output in <out>/: l1_per_run.csv, l1_per_fold.csv, l1_creep.csv, l1_false_alarms.csv, SUMMARY.md.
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

from ros2_anomaly.evaluation.labeller import parse_time_intervals  # noqa: E402
from ros2_anomaly.evaluation.vus_pr import vus_pr  # noqa: E402
from ros2_anomaly.detectors.broken_correlation.data import DEFAULT_METRIC_ALLOWLIST, build_matrix, load_aggregated
from ros2_anomaly.detectors.step.series_detector import L1StatGateDetector  # noqa: E402

# ---- A PRIORI specification: the series_detector defaults, READ from the file ----
_SIG = inspect.signature(L1StatGateDetector.__init__).parameters
K_GATING = float(_SIG["k_gating"].default)            # 1.5
N_MIN = int(_SIG["n_min_samples"].default)            # 20
ESTIMATOR = str(_SIG["estimator"].default)            # median_mad
TRANSFORM = str(_SIG["transform"].default)            # identity
FLOOR = _SIG["absolute_floor_gating"].default         # None
assert ESTIMATOR == "median_mad" and TRANSFORM == "identity" and FLOOR is None

# Persistence of the package: max_violations_per_series = 0 (config.py,
# DetectorParams) -> one violation flags the window. Declared, not chosen.
PERSISTENCE = 1

# ---- conventions inherited from the frozen remeasure (remeasure_broken_correlation.py) ----
CORR_TYPES = ("callback_correlation", "corr_publish_ratio",
              "corr_cpu_per_message", "corr_thread_leak", "corr_broken_link")
R_COLS = ("r_pub_cb", "r_cpu_cb", "r_p95_mean", "r_std_mean", "r_max_p95",
          "r_ictx_vctx")
ALLOW = tuple(DEFAULT_METRIC_ALLOWLIST) + R_COLS
SPLIT_BASELINE = 52
WINDOW_S = 10.0


def labels(meta: dict, wid: np.ndarray) -> np.ndarray:
    y = np.zeros(len(wid), dtype=int)
    rng = meta.get("anomaly", {}).get("time_range_seconds")
    if rng:
        for a, b in parse_time_intervals(str(rng), window_size_s=WINDOW_S):
            y[(wid >= a) & (wid <= b)] = 1
    return y


def l1_bands(m_ref):
    """L1 bands frozen on the reference: for every node::metric cell present in the reference with support >= N_MIN, the median and the raw MAD (k applied directly, without the Gaussian rescaling: series_detector).

    Returns (medians, mad, score_scale, judgeable) as arrays aligned with the columns of m_ref. score_scale falls back MAD -> spread -> 1.0 (only for the continuous score)."""
    V = m_ref.values.to_numpy(dtype=float)
    P = m_ref.presence.to_numpy(dtype=bool)
    X = np.where(P, V, np.nan)
    support = P.sum(axis=0)
    with np.errstate(all="ignore"):
        med = np.nanmedian(X, axis=0)
        mad = np.nanmedian(np.abs(X - med), axis=0)
        spread = np.nanmax(np.abs(X - med), axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    mad = np.where(np.isfinite(mad), mad, 0.0)
    spread = np.where(np.isfinite(spread), spread, 0.0)
    scale = np.where(mad > 1e-9, mad, np.where(spread > 1e-9, spread, 1.0))
    judgeable = support >= N_MIN
    return med, mad, scale, judgeable


def evaluate_session(m_ref, m_test):
    """Apply the frozen bands of the reference to the test session.

    Returns a dict with: wid, score (max |z| with fixed bands), viol_any (any cell out of band, persistence 1), frac_viol (fraction of judgeable cells out of band), viol_per_node (DataFrame windows x nodes: the node has a metric out of band), n_judg (number of judgeable cells), n_ref_cells (number of reference cells)."""
    med, mad, scale, judgeable = l1_bands(m_ref)
    ref_cols = list(m_ref.values.columns)
    # test realigned to the reference columns: cells that are new in the test
    # have no band and are not judgeable (unseen channel off by
    # construction, minimum support rule)
    Vt = m_test.values.reindex(columns=ref_cols).to_numpy(dtype=float)
    Pt = m_test.presence.reindex(columns=ref_cols,
                                 fill_value=False).to_numpy(dtype=bool)
    wid = np.asarray(m_test.values.index, dtype=int)
    observed = Pt & np.isfinite(np.where(Pt, Vt, np.nan)) & judgeable[None, :]
    dev = np.abs(np.where(observed, Vt, np.nan) - med[None, :])
    # binary flag: the exact band of series_detector (raw MAD, k applied directly)
    viol = observed & (dev > K_GATING * mad[None, :])
    # continuous score: |z| with the fallback scale
    with np.errstate(all="ignore"):
        Z = dev / scale[None, :]
    Z = np.where(observed, Z, np.nan)
    score = np.where(np.any(observed, axis=1),
                     np.nanmax(np.where(observed, Z, -np.inf), axis=1), 0.0)
    n_observed = observed.sum(axis=1)
    frac = np.divide(viol.sum(axis=1), np.maximum(n_observed, 1),
                     dtype=float)
    node_of = m_ref.series_meta["node_name"].to_numpy()
    viol_df = pd.DataFrame(viol, index=wid, columns=ref_cols)
    viol_per_node = viol_df.T.groupby(node_of).any().T
    return dict(wid=wid, score=score, viol_any=viol.any(axis=1),
                frac_viol=frac, viol_per_node=viol_per_node,
                n_judg=int(judgeable.sum()), n_ref_cells=len(ref_cols))


def select(dataset: Path, anti_oracle_only: bool):
    man = json.loads((dataset / "manifest.json").read_text())
    folds = json.loads((dataset / "folds.json").read_text())
    fold_of = {rid: boot for boot, rids in folds.items() for rid in rids}
    corr, creep = [], []
    for rid, info in sorted(man["runs"].items()):
        if anti_oracle_only and not (info.get("machine_class") == "simulation"
                                     and info.get("anti_oracle_protocol")):
            continue
        base = dict(run_id=rid, fold=fold_of.get(rid, ""),
                    block=rid.split("__")[0],
                    type=info["anomaly_type"],
                    target=info.get("target") or "")
        if info["anomaly_type"] in CORR_TYPES:
            corr.append(base)
        elif info["anomaly_type"] == "cpu_creep":
            creep.append(base)
    return corr, creep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only-anti-oracle", action="store_true",
                    help="keep only environment=sim and anti_oracle_protocol "
                         "(regime R1, as in the remeasure)")
    ap.add_argument("--perfold-remeasure", type=Path, default=None,
                    help="per_fold.csv of the remeasure: ecod/pnf comparison "
                         "as a mean over folds (P0)")
    ap.add_argument("--perrun-ecod", type=Path, default=None,
                    help="old risultati.csv of ecod_simplified P0 "
                         "(quantile threshold, filtered on the corr runs)")
    ap.add_argument("--perrun-pnf", type=Path, default=None,
                    help="old pnfab_rev_pnf_nounseen.csv (25 runs)")
    ap.add_argument("--note-regime", default="",
                    help="wording to print next to every number")
    args = ap.parse_args(argv)
    dataset = args.dataset.expanduser().resolve()
    out = args.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    corr, creep = select(dataset, args.only_anti_oracle)
    blocks = sorted({r["block"] for r in corr + creep})
    print(f"== evaluate_step: {len(corr)} corr, {len(creep)} creep, "
          f"blocks {blocks}")
    print(f"   specification: {ESTIMATOR}, k={K_GATING} (directly on MAD), "
          f"transform={TRANSFORM}, floor={FLOOR}, n_min={N_MIN}, "
          f"persistence={PERSISTENCE} window")

    run_rows, creep_rows, false_rows = [], [], []

    # ---------- (a) corr and creep runs: score + binary rules ----------
    for r in corr + creep:
        meta = json.loads((dataset / "P0" / r["run_id"] / "meta.json").read_text())
        m_ref = build_matrix(load_aggregated(dataset / meta["baseline_session"], ALLOW))
        m_te = build_matrix(load_aggregated(dataset / meta["input_session"], ALLOW))
        res = evaluate_session(m_ref, m_te)
        wid = res["wid"]
        y = labels(meta, wid)
        onset = int(wid[y == 1][0]) if y.sum() else -1
        end = int(wid[y == 1][-1]) if y.sum() else -1
        v = vus_pr(np.asarray(res["score"], dtype=float), y) if y.sum() else np.nan
        is_corr = r["type"] in CORR_TYPES
        run_rows.append(dict(
            run_id=r["run_id"], fold=r["fold"], type=r["type"],
            family="corr" if is_corr else "creep",
            protocol="P0", model="l1_bands",
            vus_pr=round(float(v), 4) if np.isfinite(v) else "",
            n_test_windows=len(wid), n_segment_windows=int(y.sum()),
            n_judgeable_cells=res["n_judg"],
            n_reference_cells=res["n_ref_cells"],
        ))
        # pre-onset false alarms with the same binary rule (any one cell)
        pre = wid < onset if onset >= 0 else np.ones(len(wid), bool)
        false_rows.append(dict(
            session=r["run_id"], type="corr" if is_corr else "creep",
            fold=r["fold"], n_evaluated_windows=int(pre.sum()),
            flagged_windows=int((res["viol_any"] & pre).sum()),
            flagged_window_fraction=round(
                float((res["viol_any"] & pre).sum() / pre.sum())
                if pre.sum() else np.nan, 4),
            fraction_mean_cells_outside_band=round(
                float(res["frac_viol"][pre].mean()) if pre.sum() else np.nan, 4),
            note="pre-onset windows",
        ))
        # (b) L1-style detection on the culprit (creep, and corr for completeness)
        target = r["target"]
        if target and onset >= 0:
            vn = res["viol_per_node"]
            culprit_cols = [c for c in vn.columns if target in str(c)]
            if culprit_cols:
                v_culprit = vn[culprit_cols].any(axis=1).to_numpy()
            else:
                v_culprit = np.zeros(len(wid), bool)
            inside = (wid >= onset) & (wid <= end)
            idx_det = np.flatnonzero(v_culprit & inside)
            w_det = int(wid[idx_det[0]]) if len(idx_det) else -1
            premature = int((v_culprit & (wid < onset)).sum())
            creep_rows.append(dict(
                run_id=r["run_id"], fold=r["fold"], type=r["type"],
                family="corr" if is_corr else "creep",
                culprit=target,
                judgeable_culprit_cells=len(culprit_cols),
                window_onset=onset, window_end=end,
                detected=int(w_det >= 0),
                detection_window=w_det if w_det >= 0 else "",
                latency_s=(w_det - onset) * WINDOW_S if w_det >= 0 else "",
                culprit_premature=premature,
                windows_culprit_outside_band_in_segment=int(
                    (v_culprit & inside).sum()),
                n_segment_windows=int(y.sum()),
                vus_pr_window=round(float(v), 4) if np.isfinite(v) else "",
            ))
        print(f"  {r['run_id']} [{time.time()-t0:.0f}s]", flush=True)

    # ---------- baseline: false alarms with the same rule ----------
    for b in blocks:
        ses = dataset / "sessions" / f"{b}__baseline"
        if not ses.is_dir():
            print(f"  WARNING: no baseline for {b}, skipped (declared)")
            continue
        df = load_aggregated(ses, ALLOW)
        wids = np.asarray(sorted(df["window_id"].unique()), dtype=int)
        w_split = wids[SPLIT_BASELINE]
        m_ref = build_matrix(df[df["window_id"] < w_split])
        m_te = build_matrix(df[df["window_id"] >= w_split])
        res = evaluate_session(m_ref, m_te)
        false_rows.append(dict(
            session=f"{b}__baseline", type="baseline", fold="",
            n_evaluated_windows=len(res["wid"]),
            flagged_windows=int(res["viol_any"].sum()),
            flagged_window_fraction=round(float(res["viol_any"].mean()), 4),
            fraction_mean_cells_outside_band=round(float(res["frac_viol"].mean()), 4),
            note=f"evaluation from the windows >= {SPLIT_BASELINE}",
        ))
        print(f"  {b}__baseline [{time.time()-t0:.0f}s]", flush=True)

    perrun = pd.DataFrame(run_rows)
    perrun.to_csv(out / "l1_per_run.csv", index=False)
    creep_df = pd.DataFrame(creep_rows)
    creep_df.to_csv(out / "l1_creep.csv", index=False)
    false_df = pd.DataFrame(false_rows)
    false_df.to_csv(out / "l1_false_alarms.csv", index=False)

    corr_only = perrun[perrun.family == "corr"].copy()
    corr_only["vus_pr"] = pd.to_numeric(corr_only["vus_pr"])
    per_fold = (corr_only.groupby("fold")["vus_pr"]
                .agg(["mean", "count"]).round(4).reset_index()
                .rename(columns={"mean": "vus_pr", "count": "n_run"}))
    per_fold.to_csv(out / "l1_per_fold.csv", index=False)
    fold_mean = float(per_fold["vus_pr"].mean())
    run_mean = float(corr_only["vus_pr"].mean())

    # ---------- comparison with ecod and pnf, READ from the CSVs ----------
    comparison = []
    if args.perfold_remeasure and args.perfold_remeasure.is_file():
        pf = pd.read_csv(args.perfold_remeasure)
        pf = pf[pf.protocol == "P0"]
        for m in ("ecod_simplified", "pca_node_two_stage"):
            sub = pf[pf.model == m]
            if len(sub):
                comparison.append(dict(model=m,
                                       vus_pr=round(float(sub.groupby("fold")["vus_pr"]
                                                          .mean().mean()), 4),
                                       aggregation="mean of folds (P0)",
                                       source=str(args.perfold_remeasure)))
    if args.perrun_ecod and args.perrun_ecod.is_file():
        d = pd.read_csv(args.perrun_ecod)
        d = d[(d.protocol == "P0") & (d.threshold == "quantile")]
        d = d[d.run_id.str.contains("|".join(CORR_TYPES))]
        comparison.append(dict(model="ecod_simplified",
                               vus_pr=round(float(d.vus_pr.mean()), 4),
                               aggregation=f"mean over {len(d)} runs (P0, quantile)",
                               source=str(args.perrun_ecod)))
    if args.perrun_pnf and args.perrun_pnf.is_file():
        d = pd.read_csv(args.perrun_pnf)
        comparison.append(dict(model="pca_node_two_stage (without unseen)",
                               vus_pr=round(float(d.vus_pr.mean()), 4),
                               aggregation=f"mean over {len(d)} runs (P0, quantile)",
                               source=str(args.perrun_pnf)))
    comparison_df = pd.DataFrame(comparison)
    if len(comparison_df):
        comparison_df.to_csv(out / "l1_comparison.csv", index=False)

    # ---------- SUMMARY (written to SUMMARY.md) ----------
    note = f" — {args.note_regime}" if args.note_regime else ""
    cb = false_df[false_df.type == "baseline"]
    cc = creep_df[creep_df.family == "creep"] if len(creep_df) else creep_df
    md = [f"# L1 lane: {dataset.name}{note}\n",
          f"Generated: {pd.Timestamp.now():%Y-%m-%d %H:%M}. Dataset: `{dataset}`. "
          f"Script: `ros2_anomaly/pipeline/evaluate_step.py`. A priori rules: "
          f"written before measuring "
          f"(see the module docstring).\n",
          "## Specification used (defaults of series_detector.py, no new choice)\n",
          f"- estimator {ESTIMATOR}, k = {K_GATING} directly on the MAD (without 1.4826), "
          f"transform {TRANSFORM}, floor {FLOOR}, minimum support {N_MIN}, "
          f"band frozen on the P0 reference of the run, persistence "
          f"{PERSISTENCE} window (max_violations_per_series = 0 of the package).\n",
          "## (a) VUS-PR per window on the corr runs (comparable row: "
          "fixed-band version of zmax)\n",
          per_fold.to_string(index=False), "",
          f"mean of folds: **{fold_mean:.4f}**; mean per run: {run_mean:.4f} "
          f"(n = {len(corr_only)}){note}\n"]
    if len(comparison_df):
        md.append("## Comparison with the remeasure (numbers READ from the CSVs)\n")
        md.append(comparison_df.to_string(index=False) + "\n")
    if len(cc):
        lat = pd.to_numeric(cc["latency_s"], errors="coerce")
        md.append("## (b) L1-style detection on the creeps (culprit, "
                  "persistence 1)\n")
        md.append(cc.to_string(index=False))
        md.append(f"\ndetected {int(cc.detected.sum())}/{len(cc)}; median "
                  f"latency {lat.median():.0f} s; premature on the culprit: "
                  f"{int(cc.culprit_premature.sum())} windows in "
                  f"{int((cc.culprit_premature > 0).sum())} runs\n")
    md.append("## False alarms with the same rule (one cell out of band, "
              "persistence 1)\n")
    md.append(false_df.to_string(index=False))
    if len(cb):
        md.append(f"\nbaseline: on average "
                  f"{100 * cb.flagged_window_fraction.mean():.1f}% of the "
                  f"evaluation windows have at least one cell out of band "
                  f"(mean fraction of cells out of band "
                  f"{100 * cb.fraction_mean_cells_outside_band.mean():.2f}%).\n")
    (out / "SUMMARY.md").write_text("\n".join(md))
    print(f"== DONE in {(time.time() - t0) / 60:.1f} min, output: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
