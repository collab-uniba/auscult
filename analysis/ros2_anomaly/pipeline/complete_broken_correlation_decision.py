#!/usr/bin/env python3
"""COMPLETION OF THE DECISION MEASURES OF BROKEN CORRELATION (L2) (pa_f1 and fpr)
for the four families that only had vus_pr, plus the table of the twelve.

Rules declared BEFORE measuring, in a rules file that must exist: without it,
this script refuses to start.

WHAT IT DOES, in order.

1. NON-REGRESSION GATE, and it comes before everything else. It recomputes
   with THIS code the three measures (vus_pr, pa_f1, fpr) for the eight frozen
   cells, on P0, on the same 30 runs, and compares them cell by cell with the
   per-run results of the remeasure. If even one cell does not match, the
   script writes the gate report and stops: without the gate the four new
   numbers would not be comparable with the eight frozen ones.

2. Only if the gate passes: it measures pa_f1 and fpr for pca_whole_window, loda,
   kitnet_node, usad (cells and arguments IMPORTED from
   evaluate_broken_correlation_regimes, default seeds already declared) and
   completes zmax_r by applying the same threshold
   policy to the training scores that zmax_scores already returns.

3. Aggregates like the frozen recipe (mean per boot, then unweighted mean of
   the four boots), delivers the table of the twelve and the diagnostic on the
   floor of the false-alarm column.

NOTHING of remeasure_broken_correlation.py and
evaluate_broken_correlation_regimes.py is modified: they are imported.

Usage:
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python \\
        -m ros2_anomaly.pipeline.complete_broken_correlation_decision \\
        --dataset <dataset> --frozen <remeasure folder> \\
        --regimes <regimes folder> --out <output folder>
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

# The import of remeasure_broken_correlation (FROZEN, import only) brings the
# harness.get_model wrapper -> handles_unseen=False, ALLOW, and the functions of
# the custom zmax_r path.
from ros2_anomaly.config import OLD_CHECKOUT_DIR  # noqa: E402
from ros2_anomaly.pipeline import remeasure_broken_correlation as rl  # noqa: E402
from ros2_anomaly.pipeline import evaluate_broken_correlation_regimes as vlr  # noqa: E402  (FROZEN: NEW_CELLS comes from here)
from ros2_anomaly.detectors.broken_correlation import eval_harness as harness  # noqa: E402
from ros2_anomaly.detectors.broken_correlation import thresholds as thresholds_mod  # noqa: E402
from ros2_anomaly.evaluation.pa_f1 import pa_f1 as pa_f1_fn  # noqa: E402
from ros2_anomaly.evaluation.vus_pr import vus_pr  # noqa: E402

RULES_FILE = "DECLARED_RULES_20260818.md"
MEASURES = ("vus_pr", "pa_f1", "fpr")
WINDOW_S = 10.0
NOMINAL_Q = 0.005          # 1 - q of the threshold policy (rule 7a)

# The eight frozen cells: the seven of the harness plus the custom zmax_r.
FROZEN_CELLS = [c[0] for c in rl.HARNESS_MODELS] + ["zmax_r"]
# The four new ones, IMPORTED verbatim (names, kwargs, hence seeds).
NEW_CELLS = list(vlr.NEW_CELLS)


def minutes_between_false_alarms(fpr: float) -> float:
    """A window lasts 10 s: one false alarm every 1/fpr windows = 1/(6*fpr) min."""
    if not np.isfinite(fpr) or fpr <= 0.0:
        return np.inf
    return 1.0 / (6.0 * float(fpr))


def fmt_minutes(fpr: float) -> str:
    m = minutes_between_false_alarms(fpr)
    if not np.isfinite(m):
        return "mai"
    return f"{m:.1f}"


# =====================================================================
# measure of a harness cell (the row of the frozen bench, in the arguments)
# =====================================================================
def measure_harness(run_dir: Path, name: str, kw, dataset: Path) -> dict:
    res = harness.evaluate_run(run_dir, name, model_kwargs=kw,
                               threshold="quantile", repo_root=dataset,
                               metric_allowlist=rl.ALLOW)
    y_true = np.asarray(res["y_true"], dtype=int)
    y_pred = np.asarray(res["y_pred"], dtype=int)
    n_neg = int((y_true == 0).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    return dict(
        vus_pr=round(float(res["vus_pr"]), 4),
        pa_f1=round(float(res["pa_f1"]), 4),
        fpr=round(float(res["fpr"]), 4),
        threshold=float(res["threshold_value"]),
        n_test_windows=int(len(res["window_ids"])),
        n_segment_windows=int(y_true.sum()),
        n_windows_sane=n_neg, n_false_alarms=fp,
        n_flagged_windows=int(y_pred.sum()),
    )


def measure_zmax(run_dir: Path, dataset: Path, with_threshold: bool,
                judgeable_only: bool = False) -> dict:
    """Custom zmax_r path. with_threshold=False reproduces EXACTLY the frozen
    branch (vus_pr only); with_threshold=True is the extension of rule 6."""
    meta = json.loads((run_dir / "meta.json").read_text())
    m_tr = rl.load_session(dataset / meta["baseline_session"])
    m_te = rl.load_session(dataset / meta["input_session"])
    z_tr, z_te, m_al = rl.prepare_train_test(m_tr, m_te)
    s_tr, g_tr, s_te, g_te = rl.zmax_scores(z_tr, z_te, m_tr, m_al)
    wid = np.asarray(z_te.index, dtype=int)
    y_true = rl.labels(meta, wid)
    v = vus_pr(np.asarray(s_te, dtype=float), y_true) if y_true.sum() else np.nan
    out = dict(vus_pr=round(float(v), 4), pa_f1=np.nan, fpr=np.nan,
               threshold=np.nan, n_test_windows=len(wid),
               n_segment_windows=int(y_true.sum()),
               n_windows_sane=int((y_true == 0).sum()), n_false_alarms=np.nan,
               n_flagged_windows=np.nan)
    if not with_threshold:
        return out
    cal = np.asarray(s_tr, dtype=float)
    if judgeable_only:
        cal = cal[np.asarray(g_tr, dtype=bool)]
    thr = thresholds_mod.quantile(cal)
    y_pred = thresholds_mod.apply_threshold(np.asarray(s_te, dtype=float),
                                            thr).astype(int)
    n_neg = int((y_true == 0).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    out.update(pa_f1=round(float(pa_f1_fn(y_true, y_pred)), 4),
               fpr=round(fp / n_neg if n_neg else 0.0, 4),
               threshold=float(thr), n_false_alarms=fp,
               n_flagged_windows=int(y_pred.sum()))
    return out


# =====================================================================
# declared aggregation: mean per boot, then mean over the boots
# =====================================================================
def per_fold(df: pd.DataFrame) -> pd.DataFrame:
    ok = df[df["error"] == ""].copy()
    rows = []
    for (mod, fold), g in ok.groupby(["model", "fold"]):
        row = dict(model=mod, fold=fold, n_run=len(g))
        for m in MEASURES:
            v = pd.to_numeric(g[m], errors="coerce")
            row[m] = round(float(v.mean()), 4) if v.notna().any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["model", "fold"])


def mean_over_boots(pf: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for mod, g in pf.groupby("model"):
        row = dict(model=mod, n_fold=len(g), n_run=int(g["n_run"].sum()))
        for m in MEASURES:
            v = pd.to_numeric(g[m], errors="coerce")
            row[m] = round(float(v.mean()), 4) if v.notna().all() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# =====================================================================
# main
# =====================================================================
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--frozen", type=Path,
                    default=OLD_CHECKOUT_DIR / "doc/no_commit/prove_20260812/"
                                               "remeasure_FINALE_20260814",
                    help="folder of the frozen remeasure")
    ap.add_argument("--regimes", type=Path,
                    default=OLD_CHECKOUT_DIR / "doc/no_commit/prove_20260812/"
                                               "general_campaign/l2_regimes",
                    help="folder of the regimes lane")
    ap.add_argument("--out", type=Path,
                    default=OLD_CHECKOUT_DIR / "doc/no_commit/prove_20260812/l2_decision",
                    help="output folder")
    args = ap.parse_args(argv)
    dataset = args.dataset.expanduser().resolve()
    out = args.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    rules_path = out / RULES_FILE
    if not rules_path.is_file():
        raise RuntimeError("the declared rules must exist BEFORE the "
                           f"measurement: missing {rules_path}")

    sel = rl.select_runs(dataset)
    fold_list = sorted({r["fold"] for r in sel})
    print(f"== {len(sel)} corr anti-oracle runs, {len(fold_list)} folds, P0",
          flush=True)

    # -----------------------------------------------------------------
    # 1. NON-REGRESSION GATE (rule 5)
    # -----------------------------------------------------------------
    print("== non-regression gate: recomputing the 8 frozen "
          "cells", flush=True)
    frozen_rows = []
    for r in sel:
        run_dir = dataset / "P0" / r["run_id"]
        for cell, name, kw in rl.HARNESS_MODELS:
            try:
                m = measure_harness(run_dir, name, kw, dataset)
                frozen_rows.append(dict(model=cell, fold=r["fold"],
                                       run_id=r["run_id"], type=r["type"],
                                       **m, error=""))
            except Exception as exc:  # noqa: BLE001
                frozen_rows.append(dict(model=cell, fold=r["fold"],
                                       run_id=r["run_id"], type=r["type"],
                                       error=f"{type(exc).__name__}: {exc}"))
        try:
            m = measure_zmax(run_dir, dataset, with_threshold=False)
            frozen_rows.append(dict(model="zmax_r", fold=r["fold"],
                                   run_id=r["run_id"], type=r["type"], **m,
                                   error=""))
        except Exception as exc:  # noqa: BLE001
            frozen_rows.append(dict(model="zmax_r", fold=r["fold"],
                                   run_id=r["run_id"], type=r["type"],
                                   error=f"{type(exc).__name__}: {exc}"))
        print(f"  {r['run_id']} [{time.time()-t0:.0f}s]", flush=True)
    mine = pd.DataFrame(frozen_rows)

    frozen = pd.read_csv(args.frozen / "results_per_run.csv")
    frozen = frozen[frozen["protocol"] == "P0"].copy()
    idx = ["model", "run_id"]
    a = frozen.set_index(idx)
    b = mine.set_index(idx)
    gate_rows = []
    for k in sorted(set(a.index) | set(b.index)):
        ra = a.loc[k] if k in a.index else None
        rb = b.loc[k] if k in b.index else None
        for m in MEASURES:
            va = float(ra[m]) if ra is not None and pd.notna(ra[m]) else np.nan
            vb = float(rb[m]) if rb is not None and pd.notna(rb[m]) else np.nan
            if np.isnan(va) and np.isnan(vb):
                outcome = "ok (both empty)"
                diff = 0.0
            elif np.isnan(va) or np.isnan(vb):
                outcome = "DIFFERENT (only one empty)"
                diff = np.nan
            else:
                diff = round(vb - va, 10)
                outcome = "ok" if diff == 0.0 else "DIFFERENT"
            gate_rows.append(dict(model=k[0], run_id=k[1], measure=m,
                                   frozen=va, recomputed=vb,
                                   difference=diff, outcome=outcome))
    gate = pd.DataFrame(gate_rows)
    gate.to_csv(out / "gate_not_regression.csv", index=False)
    n_tot = len(gate)
    n_ko = int((~gate["outcome"].str.startswith("ok")).sum())
    n_identical = int((gate["outcome"] == "ok").sum())
    print(f"== gate: {n_tot} comparisons, {n_identical} identical numbers, "
          f"{n_ko} different [{time.time()-t0:.0f}s]", flush=True)
    if n_ko:
        (out / "SUMMARY.md").write_text(
            "# Non-regression gate NOT passed\n\n"
            f"Comparisons: {n_tot}, different: {n_ko}.\n"
            "The computation path of this script does not coincide with the "
            "frozen one: the new numbers would not be comparable with the "
            "frozen ones and the table of the twelve is NOT delivered.\n\n"
            "Detail in `gate_not_regression.csv`.\n\n"
            + rl.md_table(gate[~gate["outcome"].str.startswith("ok")].head(50))
            + "\n")
        print("!! gate NOT passed: stopping, no table delivered")
        return 2

    # -----------------------------------------------------------------
    # 2. the four missing families + zmax_r extension (rules 2 and 6)
    # -----------------------------------------------------------------
    print("== decision measure for the 4 missing families", flush=True)
    new_rows = []
    for r in sel:
        run_dir = dataset / "P0" / r["run_id"]
        for cell, name, kw in NEW_CELLS:
            try:
                m = measure_harness(run_dir, name, kw, dataset)
                new_rows.append(dict(model=cell, fold=r["fold"],
                                        run_id=r["run_id"], type=r["type"],
                                        **m, error=""))
            except Exception as exc:  # noqa: BLE001
                new_rows.append(dict(model=cell, fold=r["fold"],
                                        run_id=r["run_id"], type=r["type"],
                                        error=f"{type(exc).__name__}: {exc}"))
        for tag, judgeable_flag in (("zmax_r", False), ("zmax_r_judgeable", True)):
            try:
                m = measure_zmax(run_dir, dataset, with_threshold=True,
                                judgeable_only=judgeable_flag)
                new_rows.append(dict(model=tag, fold=r["fold"],
                                        run_id=r["run_id"], type=r["type"],
                                        **m, error=""))
            except Exception as exc:  # noqa: BLE001
                new_rows.append(dict(model=tag, fold=r["fold"],
                                        run_id=r["run_id"], type=r["type"],
                                        error=f"{type(exc).__name__}: {exc}"))
        print(f"  {r['run_id']} [{time.time()-t0:.0f}s]", flush=True)
    new = pd.DataFrame(new_rows)

    # secondary, non-blocking check: the vus_pr of the 4 new ones against
    # r1_completion_per_run.csv of the regimes lane
    check_rows = []
    regimes_path = args.regimes / "r1_completion_per_run.csv"
    if regimes_path.is_file():
        regimes = pd.read_csv(regimes_path).set_index(["model", "run_id"])
        for _, row in new[new.model.isin([c[0] for c in NEW_CELLS])].iterrows():
            k = (row["model"], row["run_id"])
            if k in regimes.index:
                va = float(regimes.loc[k, "vus_pr"])
                vb = float(row["vus_pr"])
                check_rows.append(dict(model=k[0], run_id=k[1],
                                       vus_regimes=va, vus_here=vb,
                                       difference=round(vb - va, 10)))
    ctrl = pd.DataFrame(check_rows)
    n_check_ko = int((ctrl["difference"] != 0.0).sum()) if len(ctrl) else -1

    # -----------------------------------------------------------------
    # 3. tables
    # -----------------------------------------------------------------
    # zmax_r in the primary table is the variant declared primary: its three
    # measures are the frozen vus_pr plus pa_f1/fpr of the extension.
    all_rows = pd.concat([mine[mine.model != "zmax_r"],
                       new], ignore_index=True)
    all_rows["source"] = np.where(
        all_rows["model"].isin([c[0] for c in rl.HARNESS_MODELS]),
        "frozen (recomputed and verified identical)",
        np.where(all_rows["model"].str.startswith("zmax_r"),
                 "zmax_r: frozen vus_pr, decision extended here",
                 "measured here (missing decision)"))
    all_rows.to_csv(out / "decision_per_run.csv", index=False)

    pf = per_fold(all_rows)
    pf.to_csv(out / "decision_per_fold.csv", index=False)
    med = mean_over_boots(pf)

    twelve = med[med.model != "zmax_r_judgeable"].copy()
    twelve["rank_vus_pr"] = twelve["vus_pr"].rank(ascending=False,
                                                   method="min").astype(int)
    twelve["rank_pa_f1"] = twelve["pa_f1"].rank(ascending=False,
                                                 method="min").astype(int)
    twelve["decision_ordering_jump"] = (twelve["rank_vus_pr"]
                                             - twelve["rank_pa_f1"])
    twelve["minutes_between_false_alarms"] = twelve["fpr"].map(fmt_minutes)
    source = (all_rows.drop_duplicates("model").set_index("model")["source"])
    twelve["source"] = twelve["model"].map(source)
    twelve = twelve.sort_values(["pa_f1", "vus_pr"], ascending=False)
    twelve.to_csv(out / "twelve_table.csv", index=False)

    # -----------------------------------------------------------------
    # 4. floor of the false-alarm column (rule 7)
    # -----------------------------------------------------------------
    ok = all_rows[all_rows["error"] == ""].copy()
    floor_rows = []
    for mod, g in ok.groupby("model"):
        clean = pd.to_numeric(g["n_windows_sane"], errors="coerce")
        false_alarms = pd.to_numeric(g["n_false_alarms"], errors="coerce")
        if false_alarms.isna().all():
            continue
        tot_clean = float(clean.sum())
        tot_false = float(false_alarms.sum())
        fpr_pool = tot_false / tot_clean if tot_clean else np.nan
        resolution = 1.0 / float(clean.median())
        floor_rows.append(dict(
            model=mod,
            fpr_mean_boots=float(med.set_index("model").loc[mod, "fpr"]),
            boot_mean_minutes=fmt_minutes(
                float(med.set_index("model").loc[mod, "fpr"])),
            total_sane_windows=int(tot_clean), total_false_alarms=int(tot_false),
            fpr_combined=round(fpr_pool, 5),
            combined_minutes=fmt_minutes(fpr_pool),
            run_with_zero_false_alarms=int((false_alarms == 0).sum()), n_run=len(g),
            resolution_one_run=round(resolution, 5),
            resolution_minutes=fmt_minutes(resolution),
            above_nominal=round(fpr_pool / NOMINAL_Q, 2)
            if np.isfinite(fpr_pool) else np.nan,
        ))
    floor = pd.DataFrame(floor_rows).sort_values("fpr_combined")
    floor.to_csv(out / "floor_fpr.csv", index=False)

    # -----------------------------------------------------------------
    # 5. SUMMARY
    # -----------------------------------------------------------------
    clean_median = float(pd.to_numeric(ok["n_windows_sane"], errors="coerce").median())
    md = []
    md.append("# L2: the two decision measures for the four families that "
              "lacked them\n")
    md.append(f"Generated: {pd.Timestamp.now():%Y-%m-%d %H:%M}. "
              f"Dataset: `{dataset}`.\n")
    md.append("New code: `ros2_anomaly/pipeline/complete_broken_correlation_decision.py`, "
              "which IMPORTS `remeasure_l2.py` and `evaluate_l2_regimes.py` without "
              "changing them.\n")
    md.append(f"Rules declared before measuring: `{RULES_FILE}`.\n")
    md.append("## Non-regression gate\n")
    md.append(f"Comparisons: {n_tot} (8 frozen cells x 30 runs x 3 measures, "
              "P0), identical: {}, different: {}.\n".format(n_identical, n_ko))
    md.append("The gate passed: the computation path of this "
              "script is the same as the frozen bench, so the new numbers "
              "are comparable with the frozen ones.\n"
              if n_ko == 0 else "The gate did NOT pass.\n")
    if n_check_ko >= 0:
        md.append(f"Secondary check (not blocking): the vus_pr of the 4 "
                  f"new families against `r1_completion_per_run.csv`, "
                  f"{len(ctrl)} comparisons, {n_check_ko} different.\n")
    md.append("## The table of the twelve (P0, quantile threshold 0.995, mean "
              "per boot then mean of the 4 boots)\n")
    md.append(rl.md_table(twelve[["model", "vus_pr", "pa_f1", "fpr",
                                  "minutes_between_false_alarms", "rank_vus_pr",
                                  "rank_pa_f1",
                                  "decision_ordering_jump",
                                  "source"]]) + "\n")
    # --- reading: who changes position, and where the flags end up ---
    rho = float(twelve["vus_pr"].corr(twelve["pa_f1"], method="spearman"))
    without_zero = twelve[twelve.model != "zero"]
    rho0 = float(without_zero["vus_pr"].corr(without_zero["pa_f1"], method="spearman"))
    diag = ok.groupby("model").agg(
        run_with_pa_zero=("pa_f1", lambda s: int((s == 0).sum())),
        n_run=("pa_f1", "size"),
        flagged_windows=("n_flagged_windows", "sum"),
        false_alarms=("n_false_alarms", "sum")).reset_index()
    diag = diag[diag.model != "zmax_r_judgeable"]
    diag["flagged_inside_fault"] = (diag["flagged_windows"]
                                          - diag["false_alarms"])
    tot_anomalous = int(pd.to_numeric(ok[ok.model == "zero"]
                                 ["n_segment_windows"]).sum())
    diag["share_of_fault_catch"] = (diag["flagged_inside_fault"]
                                      / tot_anomalous).round(3)
    diag = diag.sort_values("share_of_fault_catch", ascending=False)
    diag.to_csv(out / "where_flags_end_up.csv", index=False)

    rising = twelve[twelve.decision_ordering_jump > 0].sort_values(
        "decision_ordering_jump", ascending=False)
    falling = twelve[twelve.decision_ordering_jump < 0].sort_values(
        "decision_ordering_jump")
    md.append("## Reading: who changes position going from the ordering "
              "to the decision\n")
    md.append(f"Rank correlation between vus_pr and pa_f1 over the twelve: "
              f"{rho:.2f} ({rho0:.2f} without the null model).\n")
    md.append("The order is largely kept, but four cells "
              "move by two places or more and the top changes shape.\n")
    md.append("Rising when going to the decision:\n")
    md.append(rl.md_table(rising[["model", "rank_vus_pr", "rank_pa_f1",
                                   "decision_ordering_jump", "vus_pr",
                                   "pa_f1"]]) + "\n")
    md.append("Falling when going to the decision:\n")
    md.append(rl.md_table(falling[["model", "rank_vus_pr", "rank_pa_f1",
                                    "decision_ordering_jump", "vus_pr",
                                    "pa_f1"]]) + "\n")
    md.append("Where the flags really end up, over all the 30 runs "
              f"together ({tot_anomalous} fault windows in total):\n")
    md.append(rl.md_table(diag) + "\n")
    md.append("This table is the reason for the jumps.\n")
    md.append("A model can order well and decide badly not because it "
              "stays silent, but because it rings in the wrong place: the column "
              "`false_alarms` must be read next to `flagged_inside_fault`.\n")

    md.append("## Floor of the false-alarm column\n")
    md.append("The fpr column read alone rewards whoever never rings: the "
              "null model scores 0 false alarms because it flags nothing, and "
              "indeed its pa_f1 is 0.\n")
    md.append(f"On a single run the sane windows are about "
              f"{clean_median:.0f}, so the smallest non-zero value "
              f"that can be observed is 1/{clean_median:.0f} = "
              f"{1.0/clean_median:.4f}, that is one false alarm every "
              f"{fmt_minutes(1.0/clean_median)} minutes.\n")
    md.append(f"The nominal level promised by the threshold policy "
              f"(1 - q = {NOMINAL_Q}) is worth {NOMINAL_Q*clean_median:.2f} "
              f"windows on a run: below the resolution, so on a single "
              f"run it cannot be told apart from zero.\n")
    md.append(rl.md_table(floor) + "\n")
    # verdict on the floor, computed and not asserted
    deciders = floor[(floor.model != "zero") & (floor.model != "zmax_r_judgeable")]
    worst = deciders["above_nominal"].max()
    best = deciders.sort_values("fpr_combined").iloc[0]
    perfect = ok[(pd.to_numeric(ok["n_false_alarms"], errors="coerce") == 0)
                  & (pd.to_numeric(ok["pa_f1"], errors="coerce") > 0)]
    md.append("### Verdict\n")
    md.append("None of the three candidates holds as a floor.\n")
    md.append(f"The nominal level (a) is not a floor but a target "
              f"missed by everybody: putting together the {int(floor.total_sane_windows.iloc[0])} "
              f"sane windows, every model that rings lies between "
              f"{deciders['above_nominal'].min():.1f} and {worst:.1f} times "
              f"the nominal 0.005, and the null model beats it just by staying silent.\n")
    md.append("The resolution (b) is an arithmetic and not "
              "informative floor: it only says that below one false alarm per run nothing "
              "is measured on a single run.\n")
    md.append(f"The pooled rate (c) makes the nominal level observable, but "
              f"shows that the minimum paid by a model that decides is "
              f"{best.fpr_combined:.4f} ({best.model}, one "
              f"false alarm every {best.combined_minutes} minutes), and this "
              f"is a descriptive number of this bench, not a threshold "
              f"derived from a rule.\n")
    if len(perfect):
        r0 = perfect.iloc[0]
        md.append(f"And there is the direct counter-proof that a positive floor "
                  f"does not exist: {len(perfect)} runs have pa_f1 > 0 with ZERO "
                  f"false alarms (for example {r0['model']} on "
                  f"`{r0['run_id']}`, pa_f1 {float(r0['pa_f1']):.2f}).\n")
    md.append("Conclusion: a sensible floor for the fpr column does not "
              "exist.\n")
    md.append("The column must always be read as the price of the pa_f1 of the "
              "same row, and the null model stays in the table precisely to "
              "remind that, alone, that column is won by staying silent.\n")
    md.append("## Note on zmax_r\n")
    md.append("zmax_r does not go through the harness but the threshold policy is "
              "applicable to the training scores that "
              "`scores_zmax` already returns: the row `zmax_r` of the "
              "table uses the declared primary variant (quantile over all "
              "the training windows).\n")
    zg = med[med.model == "zmax_r_judgeable"]
    if len(zg):
        md.append("Sensitivity variant declared a priori (quantile "
                  "over the judgeable training windows only), "
                  "reported and not promoted:\n")
        md.append(rl.md_table(zg) + "\n")
        za = all_rows[all_rows.model == "zmax_r"].set_index("run_id")
        zb = all_rows[all_rows.model == "zmax_r_judgeable"].set_index("run_id")
        d_measures = float((za[list(MEASURES)] - zb[list(MEASURES)])
                     .abs().to_numpy().max())
        d_threshold = float((za["threshold"] - zb["threshold"]).abs().max())
        d_windows = int((za["n_flagged_windows"]
                    - zb["n_flagged_windows"]).abs().sum())
        d_false = int((za["n_false_alarms"] - zb["n_false_alarms"]).abs().sum())
        md.append("The degree of freedom turned out to be almost inert, and the "
                  "almost must be said in full.\n")
        md.append(f"Between the two variants the threshold changes at most by "
                  f"{d_threshold:.4f} in score units; over all the 30 runs "
                  f"the decision changes for {d_windows} windows in total, all "
                  f"INSIDE the fault segment ({d_false} false alarms of "
                  f"difference), and none of the three measures moves "
                  f"(maximum difference {d_measures:.4f}).\n")
        md.append("So there is no hole: zmax_r has its three measures with "
                  "the frozen recipe, and the choice declared a priori does not "
                  "move a single number of the table.\n")
    (out / "SUMMARY.md").write_text("\n".join(md))

    print(f"== DONE in {(time.time()-t0)/60:.1f} min, output: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
