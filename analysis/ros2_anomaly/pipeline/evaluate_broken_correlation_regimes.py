#!/usr/bin/env python3
"""L2 LANE ON THREE REGIMES: a bench of the general campaign.

Rules declared BEFORE measuring (included verbatim in SUMMARY.md). In short:

- 12 model cells (closed census from the registry + train_all.py): zero, ecod_control, maha_node, pca_node_fusion, dense_ae_global, dense_ae_pooled, theil_sen_pair_residual, zmax_r (the 8 FROZEN on R1: their R1 numbers are QUOTED from the final remeasurement, they are not remeasured here), plus pca_whole_window (n_components=8), loda, kitnet_node, usad (the 4 missing ones).
- Frozen recipe IMPORTED from remeasure_broken_correlation (without changing it): allowlist without d30_ and without the unseen channel (importing it wraps harness.get_model with handles_unseen=False), P0 reference, quantile threshold, VUS-PR per run aggregated per fold, default seeds (0).
- P0 ONLY (declared cut: P1/P2 are not measured here).
- R1 completion: the 4 missing families on ds_flag_20 (30 anti-oracle corr runs, 4 folds). No asterisk.
- R2 (*): ALL 12 cells on the 25 old corr runs (blocks 5-9, robot, pre-protocol) of the frozen dataset experiments/dataset, 5 folds. ASTERISK: regime rejected by the anti-oracle checker, number for comparison only.
- R3 MIXED: one training per family on the clean sim+robot pool (baselines of blocks 15-20 + old sim baselines 12 and 14; robot_D + baselines of blocks 1-9, block 0 excluded because its boot is contaminated; sim session_D EXCLUDED: postprocess estimated at ~30 min > 20 min with the cap of 8 processes), separate evaluation on R1 and on R2, test columns realigned to the train ones.

Usage:
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m \\
        ros2_anomaly.pipeline.evaluate_broken_correlation_regimes \\
        --ds-r1 <ds_flag_20> --ds-r2 <old frozen dataset> \\
        --remeasure <final remeasure folder> --out <out>

--ds-r2, --remeasure and --out are required.

Output in <out>/: r1_completion_per_run.csv, r1_per_fold_complete.csv, r2_per_run.csv, r2_per_fold.csv, r3_session_pool.csv, r3_per_run.csv, r3_per_fold.csv, comparison_ecod_null.csv, regimes_comparison.csv, SUMMARY.md.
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

# Importing remeasure_broken_correlation (import only) brings along:
# - the honest wrapping harness.get_model -> handles_unseen=False,
# - ALLOW (allowlist without d30_, with the r_ columns), CORR_TYPES, R_COLS,
# - the loading functions and the custom zmax_r path.
from ros2_anomaly.config import LEGACY_DATASET_DIR, OLD_CHECKOUT_DIR  # noqa: E402
from ros2_anomaly.pipeline import remeasure_broken_correlation as rl  # noqa: E402
from ros2_anomaly.detectors.broken_correlation import eval_harness as harness  # noqa: E402
from ros2_anomaly.detectors.broken_correlation.data import WindowMatrix, build_matrix, impute, load_aggregated
from ros2_anomaly.detectors.broken_correlation.normalize import RobustNormalizer  # noqa: E402
from ros2_anomaly.evaluation.vus_pr import vus_pr  # noqa: E402

# ---- closed census (rule 1 of the RULES file) ----
FROZEN_R1_CELLS = ("zero", "ecod_simplified", "mahalanobis_node_ledoit_wolf", "pca_node_two_stage",
                   "dense_ae_global", "dense_ae_pooled", "theil_sen_pair_residual",
                   "zmax_r")
NEW_CELLS = [
    ("pca_whole_window", "pca_whole_window", {"n_components": 8}),  # as in train_all.py
    ("loda", "loda", None),
    ("kitnet_node", "kitnet_node", None),
    ("usad", "usad", None),
]
# all the harness cells for R2 and R3 (zmax_r has its own custom path)
ALL_HARNESS_CELLS = list(rl.HARNESS_MODELS) + NEW_CELLS

# ---- clean pool of R3 (rule 5 of the RULES file, declared a priori) ----
POOL_SIM = [
    "sessions/2026-08-12_block15__baseline",
    "sessions/2026-08-13_block16__baseline",
    "sessions/2026-08-13_block17__baseline",
    "sessions/2026-08-13_block18__baseline",
    "sessions/2026-08-14_block19__baseline",
    "sessions/2026-08-14_block20__baseline",
    "sessions/2026-08-03_block12__baseline",
    "sessions/2026-08-03_block14__baseline",
]
POOL_ROBOT = [
    "sessions/robot_D",
    "sessions/2026-07-30_block1__baseline",
    "sessions/2026-07-30_block2__baseline",
    "sessions/2026-07-30_block3__baseline",
    "sessions/2026-08-05_block5__baseline",
    "sessions/2026-08-05_block6__baseline",
    "sessions/2026-08-05_block7__baseline",
    "sessions/2026-08-06_block8__baseline",
    "sessions/2026-08-06_block9__baseline",
]

# Written into SUMMARY.md and into the rows.
R2_ASTERISK = ("regime rejected by the checker: number only for "
               "comparison")


def select_runs_r2(dataset: Path):
    """The 25 old corr runs of the frozen dataset, folds from folds.json.

    The old manifest lacks the environment/anti_oracle_protocol fields (which
    is exactly why the checker rejects it): the selection is by anomaly_type
    in the CORR_TYPES of the remeasurement.
    """
    manifest = json.loads((dataset / "manifest.json").read_text())
    folds = json.loads((dataset / "folds.json").read_text())
    fold_of = {rid: boot for boot, rids in folds.items() for rid in rids}
    sel = []
    for rid, info in manifest["runs"].items():
        if info.get("anomaly_type") in rl.CORR_TYPES:
            if rid not in fold_of:
                raise RuntimeError(f"old corr run without a fold: {rid}")
            sel.append({"run_id": rid, "fold": fold_of[rid],
                        "block": rid.split("__")[0],
                        "type": info["anomaly_type"]})
    if not sel:
        raise RuntimeError("no corr run in the old manifest")
    return sorted(sel, key=lambda r: r["run_id"])


def harness_bench(dataset: Path, sel, cells, regime, rows, t0):
    """VUS-PR per run with the frozen recipe (P0, quantile, ALLOW)."""
    for r in sel:
        run_dir = dataset / "P0" / r["run_id"]
        for cell, name, kw in cells:
            try:
                res = harness.evaluate_run(
                    run_dir, name, model_kwargs=kw, threshold="quantile",
                    repo_root=dataset, metric_allowlist=rl.ALLOW)
                rows.append(dict(
                    regime=regime, model=cell, fold=r["fold"],
                    run_id=r["run_id"], type=r["type"],
                    vus_pr=round(float(res["vus_pr"]), 4),
                    n_test_windows=len(res["window_ids"]),
                    n_segment_windows=int(res["y_true"].sum()), error=""))
            except Exception as exc:  # noqa: BLE001
                rows.append(dict(regime=regime, model=cell,
                                 fold=r["fold"], run_id=r["run_id"],
                                 type=r["type"],
                                 error=f"{type(exc).__name__}: {exc}"))
        print(f"  [{regime}] {r['run_id']} [{time.time()-t0:.0f}s]",
              flush=True)


def zmax_r_per_run(dataset: Path, sel, regime, rows, t0):
    """Custom zmax_r path, identical to the remeasurement (imported functions)."""
    for r in sel:
        try:
            meta = json.loads(
                (dataset / "P0" / r["run_id"] / "meta.json").read_text())
            m_tr = rl.load_session(dataset / meta["baseline_session"])
            m_te = rl.load_session(dataset / meta["input_session"])
            z_tr, z_te, m_al = rl.prepare_train_test(m_tr, m_te)
            _, _, s_te, _ = rl.zmax_scores(z_tr, z_te, m_tr, m_al)
            wid = np.asarray(z_te.index, dtype=int)
            y = rl.labels(meta, wid)
            v = vus_pr(np.asarray(s_te, dtype=float), y) if y.sum() else np.nan
            rows.append(dict(
                regime=regime, model="zmax_r", fold=r["fold"],
                run_id=r["run_id"], type=r["type"],
                vus_pr=round(float(v), 4), n_test_windows=len(wid),
                n_segment_windows=int(y.sum()), error=""))
        except Exception as exc:  # noqa: BLE001
            rows.append(dict(regime=regime, model="zmax_r",
                             fold=r["fold"], run_id=r["run_id"],
                             type=r["type"],
                             error=f"{type(exc).__name__}: {exc}"))
    print(f"  [{regime}] zmax_r done [{time.time()-t0:.0f}s]", flush=True)


def build_pool(specs):
    """Concatenates the clean sessions of the two worlds into one WindowMatrix.

    window_ids are made disjoint with an offset per chunk: the offset touches
    no value, only the index (declared in the RULES).
    """
    dfs, details = [], []
    offset = 0
    for world, root, rel in specs:
        df = load_aggregated(Path(root) / rel, rl.ALLOW)
        wmin = int(df["window_id"].min())
        wmax = int(df["window_id"].max())
        df = df.copy()
        df["window_id"] = df["window_id"] - wmin + offset
        details.append(dict(world=world, session=rel,
                            windows=int(df["window_id"].nunique()),
                            nodes=int(df["node_name"].nunique())))
        offset += (wmax - wmin + 1) + 100
        dfs.append(df)
    m = build_matrix(pd.concat(dfs, ignore_index=True))
    return m, pd.DataFrame(details)


def prepare_pool(m_pool: WindowMatrix):
    """Same honest path as prepare_train_test, but with the normalizer fitted
    ONCE on the pool.

    The fit is done on the matrix BEFORE imputation:
    estimating median and IQR on cells filled with the median shrinks the IQR
    in proportion to the missing cells and inflates the z scores."""
    med = m_pool.values.median()
    m_imp, _ = impute(m_pool, med)
    norm = RobustNormalizer().fit(m_pool.values)
    z_pool = norm.transform(m_imp.values)
    return med, norm, z_pool


def prepare_test_on_pool(m_pool, med, norm, m_te):
    cols = list(m_pool.values.columns)
    m_al = WindowMatrix(
        values=m_te.values.reindex(columns=cols),
        presence=m_te.presence.reindex(columns=cols, fill_value=False),
        series_meta=m_pool.series_meta.copy())
    m_imp, _ = impute(m_al, med)
    z_te = norm.transform(m_imp.values)
    return z_te, m_al


def finite_vus(scores, y):
    s = np.asarray(scores, dtype=float)
    fin = np.isfinite(s)
    if not fin.all():
        s = np.where(fin, s, float(s[fin].min()) if fin.any() else 0.0)
    return vus_pr(s, y)


def bench_r3(ds_r1: Path, ds_r2: Path, sel_r1, sel_r2, out: Path, t0):
    """One training per family on the mixed pool, evaluation on R1 and R2."""
    specs = ([("simulation", ds_r1, s) for s in POOL_SIM]
             + [("robot", ds_r2, s) for s in POOL_ROBOT])
    m_pool, details = build_pool(specs)
    details.to_csv(out / "r3_session_pool.csv", index=False)
    print(f"== R3 pool: {len(m_pool.values)} windows, "
          f"{m_pool.values.shape[1]} series "
          f"({details[details.world=='simulation'].windows.sum()} sim + "
          f"{details[details.world=='robot'].windows.sum()} robot) "
          f"[{time.time()-t0:.0f}s]", flush=True)
    med, norm, z_pool = prepare_pool(m_pool)
    X_pool = z_pool.to_numpy(dtype=float)

    # tests prepared once (same preparation for every model)
    trials = []
    for eval_regime, ds, sel in (("R1", ds_r1, sel_r1), ("R2", ds_r2, sel_r2)):
        for r in sel:
            meta = json.loads(
                (ds / "P0" / r["run_id"] / "meta.json").read_text())
            m_te = rl.load_session(ds / meta["input_session"])
            z_te, m_al = prepare_test_on_pool(m_pool, med, norm, m_te)
            wid = np.asarray(z_te.index, dtype=int)
            y = rl.labels(meta, wid)
            trials.append((eval_regime, r, z_te, m_al, wid, y))
    print(f"== R3: {len(trials)} evaluation runs prepared "
          f"[{time.time()-t0:.0f}s]", flush=True)

    rows = []
    for cell, name, kw in ALL_HARNESS_CELLS:
        try:
            mod = harness.get_model(name, **(kw or {}))  # wrapped: honest
            mod.fit(X_pool, m_pool.series_meta)
        except Exception as exc:  # noqa: BLE001
            for eval_regime, r, *_ in trials:
                rows.append(dict(regime=f"R3->{eval_regime}", model=cell,
                                 fold=r["fold"], run_id=r["run_id"],
                                 type=r["type"],
                                 error=f"fit: {type(exc).__name__}: {exc}"))
            continue
        for eval_regime, r, z_te, m_al, wid, y in trials:
            try:
                s = np.asarray(mod.score(z_te.to_numpy(dtype=float)),
                               dtype=float)
                v = finite_vus(s, y) if y.sum() else np.nan
                rows.append(dict(
                    regime=f"R3->{eval_regime}", model=cell,
                    fold=r["fold"], run_id=r["run_id"], type=r["type"],
                    vus_pr=round(float(v), 4), n_test_windows=len(wid),
                    n_segment_windows=int(y.sum()), error=""))
            except Exception as exc:  # noqa: BLE001
                rows.append(dict(regime=f"R3->{eval_regime}", model=cell,
                                 fold=r["fold"], run_id=r["run_id"],
                                 type=r["type"],
                                 error=f"{type(exc).__name__}: {exc}"))
        print(f"  [R3] {cell} evaluated on {len(trials)} runs "
              f"[{time.time()-t0:.0f}s]", flush=True)

    # zmax_r on the pool: same functions imported from the remeasurement
    for eval_regime, r, z_te, m_al, wid, y in trials:
        try:
            _, _, s_te, _ = rl.zmax_scores(z_pool, z_te, m_pool, m_al)
            v = finite_vus(s_te, y) if y.sum() else np.nan
            rows.append(dict(
                regime=f"R3->{eval_regime}", model="zmax_r",
                fold=r["fold"], run_id=r["run_id"], type=r["type"],
                vus_pr=round(float(v), 4), n_test_windows=len(wid),
                n_segment_windows=int(y.sum()), error=""))
        except Exception as exc:  # noqa: BLE001
            rows.append(dict(regime=f"R3->{eval_regime}", model="zmax_r",
                             fold=r["fold"], run_id=r["run_id"],
                             type=r["type"],
                             error=f"{type(exc).__name__}: {exc}"))
    print(f"  [R3] zmax_r done [{time.time()-t0:.0f}s]", flush=True)
    return pd.DataFrame(rows)


def per_fold_tab(df: pd.DataFrame) -> pd.DataFrame:
    ok = df[df["error"] == ""]
    return (ok.groupby(["regime", "model", "fold"])["vus_pr"]
              .agg(["mean", "count"]).round(4).reset_index()
              .rename(columns={"mean": "vus_pr", "count": "n_run"}))


def compare_vs(pf: pd.DataFrame, regime: str) -> pd.DataFrame:
    """Paired per fold against ecod_control and zero of the same regime."""
    sub = pf[pf.regime == regime]
    piv = sub.pivot_table(index="fold", columns="model", values="vus_pr")
    rows = []
    for m in piv.columns:
        row = dict(regime=regime, model=m, n_fold=int(piv[m].notna().sum()),
                   vus_mean_fold=round(float(piv[m].mean()), 4))
        for ref in ("ecod_simplified", "zero"):
            if ref in piv.columns and m != ref:
                d = (piv[m] - piv[ref]).dropna()
                row[f"diff_vs_{ref}"] = round(float(d.mean()), 4)
                row[f"same_direction_vs_{ref}"] = bool(
                    (d > 0).all() or (d < 0).all())
            else:
                row[f"diff_vs_{ref}"] = ""
                row[f"same_direction_vs_{ref}"] = ""
        rows.append(row)
    return pd.DataFrame(rows).sort_values("vus_mean_fold",
                                          ascending=False)


def regime_table_md(pf: pd.DataFrame, regime: str, asterisk: bool,
                    source: dict | None = None) -> str:
    sub = pf[pf.regime == regime]
    piv = sub.pivot_table(index="model", columns="fold", values="vus_pr")
    piv["fold_mean"] = piv.mean(axis=1).round(4)
    piv = piv.sort_values("fold_mean", ascending=False).round(4)
    if asterisk:
        # pandas 2.x: DataFrame.applymap was removed in favour of .map
        piv = piv.map(lambda v: f"{v}*" if pd.notna(v) else v)
    d = piv.reset_index()
    if source:
        d.insert(1, "source", d["model"].map(source).fillna("measured here"))
    return rl.md_table(d)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ds-r1", type=Path, required=True,
                    help="honest dataset of blocks 15-20 (ds_flag_20)")
    ap.add_argument("--ds-r2", type=Path,
                    default=LEGACY_DATASET_DIR,
                    help="old frozen dataset (R2)")
    ap.add_argument("--remeasure", type=Path,
                    default=OLD_CHECKOUT_DIR / "doc/no_commit/prove_20260812/"
                                               "remeasure_FINALE_20260814",
                    help="frozen results to QUOTE for the 8 R1 families")
    ap.add_argument("--out", type=Path,
                    default=OLD_CHECKOUT_DIR / "doc/no_commit/prove_20260812/"
                                               "general_campaign/l2_regimes",
                    help="output folder; it must already contain "
                         "DECLARED_RULES_20260814.md")
    args = ap.parse_args(argv)
    ds_r1 = args.ds_r1.expanduser().resolve()
    ds_r2 = args.ds_r2.expanduser().resolve()
    out = args.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    rules_path = out / "DECLARED_RULES_20260814.md"
    if not rules_path.is_file():
        raise RuntimeError("the declared rules must exist BEFORE the "
                           f"measurement: missing {rules_path}")
    rules = rules_path.read_text()

    sel_r1 = rl.select_runs(ds_r1)
    sel_r2 = select_runs_r2(ds_r2)
    print(f"== R1: {len(sel_r1)} anti-oracle corr runs, "
          f"{len({r['fold'] for r in sel_r1})} folds; "
          f"R2: {len(sel_r2)} old corr runs, "
          f"{len({r['fold'] for r in sel_r2})} folds", flush=True)

    # ---------- R1 completion: only the 4 missing families ----------
    rows_r1 = []
    harness_bench(ds_r1, sel_r1, NEW_CELLS, "R1", rows_r1, t0)
    r1 = pd.DataFrame(rows_r1)
    r1.to_csv(out / "r1_completion_per_run.csv", index=False)

    # quoting the 8 frozen ones (per_fold.csv of the remeasurement, P0)
    frozen = pd.read_csv(args.remeasure / "per_fold.csv")
    frozen = frozen[frozen.protocol == "P0"].copy()
    frozen["regime"] = "R1"
    frozen = frozen[["regime", "model", "fold", "vus_pr", "n_run"]]

    pf_r1_new = per_fold_tab(r1)
    pf_r1 = pd.concat([frozen, pf_r1_new[frozen.columns]], ignore_index=True)
    source_r1 = {m: "frozen (final remeasure, quoted)"
                 for m in FROZEN_R1_CELLS}
    pf_r1_out = pf_r1.copy()
    pf_r1_out["source"] = pf_r1_out["model"].map(source_r1).fillna(
        "measured here (extension)")
    pf_r1_out.to_csv(out / "r1_per_fold_complete.csv", index=False)

    # ---------- R2 (*): all 12 cells ----------
    rows_r2 = []
    harness_bench(ds_r2, sel_r2, ALL_HARNESS_CELLS, "R2", rows_r2, t0)
    zmax_r_per_run(ds_r2, sel_r2, "R2", rows_r2, t0)
    r2 = pd.DataFrame(rows_r2)
    r2.to_csv(out / "r2_per_run.csv", index=False)
    pf_r2 = per_fold_tab(r2)
    pf_r2.to_csv(out / "r2_per_fold.csv", index=False)

    # ---------- R3 mixed ----------
    r3 = bench_r3(ds_r1, ds_r2, sel_r1, sel_r2, out, t0)
    r3.to_csv(out / "r3_per_run.csv", index=False)
    pf_r3 = per_fold_tab(r3)
    pf_r3.to_csv(out / "r3_per_fold.csv", index=False)

    # ---------- comparisons against ecod and null, per regime ----------
    pf_all = pd.concat([pf_r1, pf_r2, pf_r3], ignore_index=True)
    comparisons = pd.concat(
        [compare_vs(pf_all, reg) for reg in
         ("R1", "R2", "R3->R1", "R3->R2")], ignore_index=True)
    comparisons.to_csv(out / "comparison_ecod_null.csv", index=False)

    # ---------- final table across regimes ----------
    means = (pf_all.groupby(["regime", "model"])["vus_pr"].mean()
             .round(4).unstack("regime"))
    means = means.rename(columns={
        "R1": "R1_honest", "R2": "R2_old*",
        "R3->R1": "R3_mixed_on_R1", "R3->R2": "R3_mixed_on_R2*"})
    order = [c for c in ("R1_honest", "R2_old*", "R3_mixed_on_R1",
                         "R3_mixed_on_R2*") if c in means.columns]
    means = means[order].sort_values("R1_honest", ascending=False)
    means.insert(0, "source_R1", [source_r1.get(m, "measured here (extension)")
                                 for m in means.index])
    means.to_csv(out / "regimes_comparison.csv")

    # ---------- SUMMARY (written to SUMMARY.md) ----------
    err = pd.concat([r1, r2, r3], ignore_index=True)
    n_err = int((err["error"] != "").sum())
    md = []
    md.append("# L2 lane on three regimes: general campaign\n")
    md.append(f"Generated: {pd.Timestamp.now():%Y-%m-%d %H:%M}. Bench: "
              "`ros2_anomaly/pipeline/evaluate_broken_correlation_regimes.py` (it imports from "
              "`remeasure_l2.py` without changing it).\n")
    md.append(f"Dataset R1: `{ds_r1}`. Dataset R2: `{ds_r2}`. Failed cells: "
              f"{n_err}.\n")
    md.append("## Rules declared before measuring\n")
    md.append(rules + "\n")
    md.append("## R1 HONEST: mean VUS-PR per fold (P0, quantile)\n")
    md.append("The 8 frozen families are QUOTED from the final remeasure "
              "(identical bytes in per_fold.csv); the 4 new ones are "
              "the extension measured here, same recipe.\n")
    md.append(regime_table_md(pf_all, "R1", asterisk=False,
                              source=source_r1) + "\n")
    md.append("## R2 OLD (*): mean VUS-PR per fold (P0, quantile)\n")
    md.append(f"(*) {R2_ASTERISK} (the life of the probe is synchronised "
              "with the label = presence oracle). Same column list "
              "as the remeasure: no d30_, no unseen channel.\n")
    md.append(regime_table_md(pf_all, "R2", asterisk=True) + "\n")
    md.append("## R3 MIXED: sim+robot training, separate evaluation\n")
    md.append("A single training per family on the clean pool "
              "(composition in `r3_session_pool.csv`), then scoring on "
              "every test run of the two regimes.\n")
    md.append("### R3 evaluated on R1 (honest)\n")
    md.append(regime_table_md(pf_all, "R3->R1", asterisk=False) + "\n")
    md.append("### R3 evaluated on R2 (*)\n")
    md.append(f"(*) {R2_ASTERISK}.\n")
    md.append(regime_table_md(pf_all, "R3->R2", asterisk=True) + "\n")
    md.append("## Paired comparison per fold against ecod_simplified and zero\n")
    md.append("In regime R3 the comparison is against ecod_simplified and zero "
              "trained on the SAME mixed pool. With these folds no "
              "significance is possible: direction and effect size.\n")
    md.append(rl.md_table(comparisons) + "\n")
    md.append("## Final table: every model in the four launches\n")
    md.append("Columns with * = " + R2_ASTERISK + ".\n")
    md.append(rl.md_table(means.reset_index()) + "\n")
    (out / "SUMMARY.md").write_text("\n".join(md))

    print(f"== DONE in {(time.time()-t0)/60:.1f} min: output: {out} "
          f"({n_err} failed cells)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
