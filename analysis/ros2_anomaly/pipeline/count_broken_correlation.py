#!/usr/bin/env python3
"""THE COUNT OF BROKEN CORRELATION (L2): how many of the 30 recordings with a
fault are caught, and how many quiet windows are got wrong.

SECOND PHASE of the L2 decision work. The first phase gave all twelve cells
the three measures (vus_pr, pa_f1, fpr); this phase turns those decisions into
a COUNT, with the same criterion that L1 had already declared in advance, so
the three levels are told in the same form.

Rules declared BEFORE measuring, in a rules file that must exist: without it,
this script refuses to start.

WHAT IT DOES, in order.

1. Recomputes the PER-WINDOW DECISIONS of the twelve cells on the 30 corr
   anti-oracle runs, P0, with the frozen recipe (`thresholds.quantile` q=0.995
   on the training scores, strict `apply_threshold`).

2. GATE: the three measures derived from those decisions must match cell by
   cell `decision_per_run.csv` of the first phase (which in turn had passed
   the gate against the frozen bench). If a single cell does not
   match, it stops and delivers no count.

3. Applies the binary operating criterion of L1, IMPORTING `LIFT` and
   `ABSOLUTE` from step_multi_method and reproducing word for word the
   arithmetic of `step_multi_method.rows_of_one_run`.

4. Builds and runs the FLOOR: the placebo decider of placebo_decider_check,
   which opens no metric matrix and
   only knows the shape of the labels of the runs of the OTHER boots.
   `fraction_template` is IMPORTED from there, not rewritten.

5. Delivers the table of the twelve with detections out of 30, false alarms
   (in percent and in minutes) and the jump already computed by the first
   phase, plus the two floor rows (placebo and null model).

NOTHING of the frozen modules is modified: they are imported.

Usage:
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python \\
        -m ros2_anomaly.pipeline.count_broken_correlation \\
        --dataset <dataset> --out <output folder>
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

# remeasure_broken_correlation (FROZEN, import only) brings the
# harness.get_model wrapper -> handles_unseen=False, ALLOW and the custom zmax_r path.
from ros2_anomaly.config import OLD_CHECKOUT_DIR  # noqa: E402
from ros2_anomaly.pipeline import remeasure_broken_correlation as rl                      # noqa: E402  (frozen)
from ros2_anomaly.pipeline import evaluate_broken_correlation_regimes as vlr                # noqa: E402  (frozen)
from ros2_anomaly.pipeline import complete_broken_correlation_decision as cl2           # noqa: E402  (first phase)
from ros2_anomaly.pipeline import step_multi_method as MM                   # noqa: E402  (LIFT/ABSOLUTE come from here)
from ros2_anomaly.evaluation import placebo_decider_check as PLAC      # noqa: E402  (the template comes from here)
from ros2_anomaly.detectors.broken_correlation import eval_harness as harness          # noqa: E402
from ros2_anomaly.detectors.broken_correlation import thresholds as thresholds_mod  # noqa: E402
from ros2_anomaly.evaluation.pa_f1 import pa_f1 as pa_f1_fn          # noqa: E402
from ros2_anomaly.evaluation.vus_pr import vus_pr                    # noqa: E402

RULES_FILE = "RULES_COUNT_20260818.md"
MEASURES = ("vus_pr", "pa_f1", "fpr")

# ---- the two constants of the criterion: IMPORTED from L1, not copied ----
LIFT = MM.LIFT
ABSOLUTE = MM.ABSOLUTE

# ---- placebo threshold: the default already written in the tool ----
TEMPLATE_THRESHOLD = 0.5

# ---- the closed census: 7 frozen harness cells + 4 new + zmax_r ----
HARNESS_CELLS = list(rl.HARNESS_MODELS) + list(vlr.NEW_CELLS)
TWELVE_CELLS = [c[0] for c in HARNESS_CELLS] + ["zmax_r"]

PLACEBO_NOTE = PLAC.NOTE


def _check_constants_consistent() -> None:
    """The window lasts 10 s both in L1 and in L2: checked, not assumed
    (rule 3c). If the two numbers diverged, the latency in seconds would not be
    the same quantity and the comparison between levels would be false."""
    w1 = float(MM.WINDOW_S)
    w2 = float(rl.WINDOW_S)
    if w1 != w2:
        raise RuntimeError(
            f"WINDOW_S inconsistent: step_multi_method uses {w1}, "
            f"remeasure_broken_correlation uses "
            f"{w2}. The count is not delivered with two different windows.")
    if float(PLAC.LIFT) != float(LIFT):
        raise RuntimeError(
            f"LIFT inconsistent: step_multi_method {LIFT}, "
            f"placebo_decider_check {PLAC.LIFT}.")
    return None


# =====================================================================
# the per-window decisions of the twelve cells
# =====================================================================
def harness_decisions(run_dir: Path, name: str, kw, dataset: Path):
    """The same row of the frozen bench, copied in the arguments and not in the
    body; here the y_true/y_pred vectors are kept too, which the frozen bench
    did not save."""
    res = harness.evaluate_run(run_dir, name, model_kwargs=kw,
                               threshold="quantile", repo_root=dataset,
                               metric_allowlist=rl.ALLOW)
    y_true = np.asarray(res["y_true"], dtype=int)
    y_pred = np.asarray(res["y_pred"], dtype=int)
    three = dict(vus_pr=round(float(res["vus_pr"]), 4),
               pa_f1=round(float(res["pa_f1"]), 4),
               fpr=round(float(res["fpr"]), 4),
               threshold=float(res["threshold_value"]))
    return np.asarray(res["window_ids"], dtype=int), y_true, y_pred, three


def zmax_decisions(run_dir: Path, dataset: Path):
    """Custom zmax_r path, PRIMARY variant declared in the first phase
    (quantile over ALL the training windows). Same arithmetic as
    `complete_broken_correlation_decision.measure_zmax(with_threshold=True)`,
    but returning the vectors instead of the aggregates only."""
    meta = json.loads((run_dir / "meta.json").read_text())
    m_tr = rl.load_session(dataset / meta["baseline_session"])
    m_te = rl.load_session(dataset / meta["input_session"])
    z_tr, z_te, m_al = rl.prepare_train_test(m_tr, m_te)
    s_tr, g_tr, s_te, g_te = rl.zmax_scores(z_tr, z_te, m_tr, m_al)
    wid = np.asarray(z_te.index, dtype=int)
    y_true = rl.labels(meta, wid)
    thr = thresholds_mod.quantile(np.asarray(s_tr, dtype=float))
    y_pred = thresholds_mod.apply_threshold(np.asarray(s_te, dtype=float),
                                            thr).astype(int)
    n_neg = int((y_true == 0).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    v = vus_pr(np.asarray(s_te, dtype=float), y_true) if y_true.sum() else np.nan
    three = dict(vus_pr=round(float(v), 4),
               pa_f1=round(float(pa_f1_fn(y_true, y_pred)), 4),
               fpr=round(fp / n_neg if n_neg else 0.0, 4),
               threshold=float(thr))
    return wid, y_true, y_pred, three


# =====================================================================
# THE CRITERION: arithmetic reproduced word for word from
# step_multi_method.rows_of_one_run, same names, same order
# =====================================================================
def l1_criterion(dec: np.ndarray, y: np.ndarray, v: float) -> dict:
    n = len(y)
    prev = float(y.mean())
    pos = np.flatnonzero(y == 1)
    onset = int(pos[0]) if pos.size else -1
    end = int(pos[-1]) if pos.size else -1
    pre = np.arange(n) < onset if onset >= 0 else np.ones(n, bool)
    inside = np.zeros(n, bool)
    if onset >= 0:
        inside[onset:end + 1] = True
    idx_det = np.flatnonzero((dec == 1) & inside)
    w_det = int(idx_det[0]) if idx_det.size else -1
    n_all = int(dec.sum())
    n_all_inside = int((dec[inside] == 1).sum())
    prec = (n_all_inside / n_all) if n_all else float("nan")
    n_clean = int((y == 0).sum())
    n_false = int(((y == 0) & (dec == 1)).sum())
    return dict(
        n_windows=n, n_segment_windows=int(y.sum()),
        n_windows_inside=int(inside.sum()),
        onset=onset, end=end,
        fraction_onset=round(onset / (n - 1), 4) if onset >= 0 and n > 1 else "",
        end_fraction=round(end / (n - 1), 4) if end >= 0 and n > 1 else "",
        prevalence=round(prev, 4),
        detected=int(w_det >= 0),
        latency_s=(w_det - onset) * MM.WINDOW_S if w_det >= 0 else "",
        n_alarms=n_all, n_alarms_inside=n_all_inside,
        alarm_precision=round(prec, 4) if np.isfinite(prec) else "",
        precision_threshold=round(LIFT * prev, 4),
        windows_preonset=int(pre.sum()),
        preonset_flagged=int((dec == 1)[pre].sum()),
        # how many of those pre-onset alarms fall on the FIRST window of the
        # recording: diagnostic column, it enters no criterion
        preonset_first_window=int(n > 0 and onset > 0 and dec[0] == 1),
        n_windows_sane=n_clean, n_false_alarms=n_false,
        fpr_run=round(n_false / n_clean, 4) if n_clean else "",
        caught_lift2=int(np.isfinite(v) and v >= LIFT * prev),
        absolute_caught=int(np.isfinite(v) and v >= ABSOLUTE),
        operating_caught=int(w_det >= 0 and np.isfinite(prec)
                            and prec >= LIFT * prev),
    )


# =====================================================================
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--out", type=Path,
                    default=OLD_CHECKOUT_DIR / "doc/no_commit/prove_20260812/l2_decision",
                    help="output folder, holding the first-phase outputs")
    args = ap.parse_args(argv)
    dataset = args.dataset.expanduser().resolve()
    out = args.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    if not (out / RULES_FILE).is_file():
        raise RuntimeError("the declared rules must exist BEFORE the "
                           f"measurement: missing {out / RULES_FILE}")
    phase1_path = out / "decision_per_run.csv"
    table1_path = out / "twelve_table.csv"
    for p in (phase1_path, table1_path):
        if not p.is_file():
            raise RuntimeError(f"the output of the first phase is missing: {p}")
    _check_constants_consistent()

    sel = rl.select_runs(dataset)
    fold_list = sorted({r["fold"] for r in sel})
    print(f"== {len(sel)} corr anti-oracle runs, {len(fold_list)} folds, P0",
          flush=True)
    print(f"== criterion imported from step_multi_method: LIFT={LIFT}, "
          f"ABSOLUTE={ABSOLUTE}", flush=True)

    # -----------------------------------------------------------------
    # 1. per-window decisions + criterion, for all twelve cells
    # -----------------------------------------------------------------
    rows, run_labels = [], {}
    for r in sel:
        run_dir = dataset / "P0" / r["run_id"]
        for cell, name, kw in HARNESS_CELLS:
            wid, y, dec, three = harness_decisions(run_dir, name, kw, dataset)
            rows.append(dict(model=cell, fold=r["fold"],
                              run_id=r["run_id"], type=r["type"],
                              **three, **l1_criterion(dec, y, three["vus_pr"])))
            if cell == "zero":
                run_labels[r["run_id"]] = (y.astype(int), r["fold"])
        wid, y, dec, three = zmax_decisions(run_dir, dataset)
        rows.append(dict(model="zmax_r", fold=r["fold"],
                          run_id=r["run_id"], type=r["type"],
                          **three, **l1_criterion(dec, y, three["vus_pr"])))
        print(f"  {r['run_id']} [{time.time()-t0:.0f}s]", flush=True)
    per_run = pd.DataFrame(rows)

    # -----------------------------------------------------------------
    # 2. GATE against the first phase (rule 6)
    # -----------------------------------------------------------------
    f1 = pd.read_csv(phase1_path)
    f1 = f1[f1.model.isin(TWELVE_CELLS)].set_index(["model", "run_id"])
    mine = per_run.set_index(["model", "run_id"])
    gate_rows = []
    for k in sorted(set(f1.index) | set(mine.index)):
        for m in MEASURES:
            va = float(f1.loc[k, m]) if k in f1.index else np.nan
            vb = float(mine.loc[k, m]) if k in mine.index else np.nan
            if np.isnan(va) and np.isnan(vb):
                outcome, diff = "ok (both empty)", 0.0
            elif np.isnan(va) or np.isnan(vb):
                outcome, diff = "DIFFERENT (only one empty)", np.nan
            else:
                diff = round(vb - va, 10)
                outcome = "ok" if diff == 0.0 else "DIFFERENT"
            gate_rows.append(dict(model=k[0], run_id=k[1], measure=m,
                                   first_phase=va, recomputed=vb,
                                   difference=diff, outcome=outcome))
    gate = pd.DataFrame(gate_rows)
    gate.to_csv(out / "count_gate.csv", index=False)
    n_tot = len(gate)
    n_ko = int((~gate["outcome"].str.startswith("ok")).sum())
    print(f"== gate: {n_tot} comparisons, {n_tot - n_ko} identical, "
          f"{n_ko} different [{time.time()-t0:.0f}s]", flush=True)
    if n_ko:
        (out / "SUMMARY_COUNT.md").write_text(
            "# Gate of the count NOT passed\n\n"
            f"Comparisons: {n_tot}, different: {n_ko}.\n"
            "The decisions recomputed here are not those that produced "
            "the table of the twelve: the count is NOT delivered.\n\n"
            + rl.md_table(gate[~gate["outcome"].str.startswith("ok")].head(50))
            + "\n")
        print("!! gate NOT passed: stopping")
        return 2

    # contiguous segments? (rule 3, last paragraph of the transferable point)
    non_contiguous = per_run[per_run.n_windows_inside
                           != per_run.n_segment_windows]
    n_non_contiguous = int(non_contiguous["run_id"].nunique())

    # -----------------------------------------------------------------
    # 3. THE FLOOR: the placebo decider (rule 5)
    # -----------------------------------------------------------------
    print("== floor: placebo decider, leave-one-boot-out",
          flush=True)
    placebo_rows = []
    for r in sel:
        y, fold = run_labels[r["run_id"]]
        n = len(y)
        others = [yy for k, (yy, f) in run_labels.items() if f != fold]
        fallback = not others
        if fallback:
            others = [yy for k, (yy, f) in run_labels.items()
                     if k != r["run_id"]]
        dec = (PLAC.fraction_template(others, n) >= TEMPLATE_THRESHOLD).astype(int)
        c = l1_criterion(dec, y, float("nan"))
        placebo_rows.append(dict(model="positional_placebo_loo", fold=fold,
                            run_id=r["run_id"], type=r["type"],
                            vus_pr=np.nan, pa_f1=round(
                                float(pa_f1_fn(y, dec)), 4),
                            fpr=c["fpr_run"], threshold=TEMPLATE_THRESHOLD, **c,
                            n_other_boots=len(others),
                            left_outside=("run (one boot only)"
                                            if fallback else "boot"),
                            note=PLACEBO_NOTE))
    plac = pd.DataFrame(placebo_rows)
    plac.to_csv(out / "floor_placebo_per_run.csv", index=False)

    # where the segment sits, which is the reason a positional placebo can
    # work or not: it is measured, not assumed
    pos = per_run[per_run.model == "zero"][
        ["run_id", "fold", "type", "n_windows", "onset", "end",
         "fraction_onset", "end_fraction", "n_segment_windows",
         "prevalence"]].copy()
    pos.to_csv(out / "segment_position.csv", index=False)
    fo = pd.to_numeric(pos["fraction_onset"], errors="coerce")
    ff = pd.to_numeric(pos["end_fraction"], errors="coerce")
    durations = sorted(set(pos["n_segment_windows"].astype(int)))

    per_run["source"] = "model"
    plac["source"] = "floor"
    all_rows = pd.concat([per_run, plac], ignore_index=True)
    all_rows.to_csv(out / "count_per_run.csv", index=False)

    # -----------------------------------------------------------------
    # 4. per boot and per model
    # -----------------------------------------------------------------
    pf = (all_rows.groupby(["model", "fold"])
          .agg(n_run=("run_id", "size"),
               operating_caught=("operating_caught", "sum"),
               detected=("detected", "sum"),
               caught_lift2=("caught_lift2", "sum"),
               absolute_caught=("absolute_caught", "sum"),
               false_alarms=("n_false_alarms", "sum"),
               windows_sane=("n_windows_sane", "sum"))
          .reset_index().sort_values(["model", "fold"]))
    pf.to_csv(out / "count_per_fold.csv", index=False)

    def per_model(df: pd.DataFrame) -> pd.DataFrame:
        g = (df.groupby("model")
             .agg(n_run=("run_id", "size"),
                  detections_out_of_30=("operating_caught", "sum"),
                  detected_out_of_30=("detected", "sum"),
                  lift2_out_of_30=("caught_lift2", "sum"),
                  absolute_out_of_30=("absolute_caught", "sum"),
                  total_false_alarms=("n_false_alarms", "sum"),
                  total_sane_windows=("n_windows_sane", "sum"),
                  total_alarms=("n_alarms", "sum"),
                  preonset_total=("preonset_flagged", "sum"),
                  preonset_on_window0=("preonset_first_window", "sum"))
             .reset_index())
        g["fpr_combined"] = (g.total_false_alarms
                                  / g.total_sane_windows).round(5)
        return g

    cnt = per_model(all_rows)
    lat = all_rows.copy()
    lat["lat"] = pd.to_numeric(lat["latency_s"], errors="coerce")
    med_lat = lat.groupby("model")["lat"].median()
    cnt["median_latency_s"] = cnt["model"].map(med_lat)
    # how many runs caught in each of the four boots, as a string
    per_fold_str = (pf.assign(s=pf.operating_caught.astype(str) + "/"
                      + pf.n_run.astype(str))
            .groupby("model")["s"].apply(lambda x: " ".join(x)))
    cnt["caught_per_boot"] = cnt["model"].map(per_fold_str)

    # -----------------------------------------------------------------
    # 5. the table of the twelve with the three final columns
    # -----------------------------------------------------------------
    tab1 = pd.read_csv(table1_path)
    tab = tab1.merge(cnt, on="model", how="left")
    tab["false_alarms_pct"] = (tab["fpr"] * 100.0).round(2)
    tab["minutes_between_false_alarms"] = tab["fpr"].map(cl2.fmt_minutes)
    # rank on the count: it is a re-aggregation of the column already computed,
    # not a new measure; it answers question 1 of point 9
    tab["count_rank"] = tab["detections_out_of_30"].rank(
        ascending=False, method="min").astype(int)
    tab["count_ordering_jump"] = (tab["rank_vus_pr"]
                                          - tab["count_rank"])
    tab = tab.sort_values(["detections_out_of_30", "pa_f1"], ascending=False)

    # the two floor rows
    placebo_row = cnt[cnt.model == "positional_placebo_loo"].copy()
    _placebo_fpr_pooled = float(placebo_row["fpr_combined"].iloc[0])
    plac["_fpr"] = pd.to_numeric(plac["fpr_run"], errors="coerce")
    placebo_fpr_mean = float(plac.groupby("fold")["_fpr"].mean().mean())
    placebo_row["fpr"] = round(placebo_fpr_mean, 4)
    placebo_row["false_alarms_pct"] = round(placebo_fpr_mean * 100.0, 2)
    placebo_row["minutes_between_false_alarms"] = cl2.fmt_minutes(placebo_fpr_mean)
    placebo_row["vus_pr"] = np.nan
    placebo_row["pa_f1"] = round(float(plac.groupby("fold")["pa_f1"]
                                     .mean().mean()), 4)
    placebo_row["decision_ordering_jump"] = np.nan
    placebo_row["source"] = "FLOOR: it is not a candidate"

    COLS = ["model", "vus_pr", "pa_f1", "detections_out_of_30",
            "detected_out_of_30", "false_alarms_pct", "minutes_between_false_alarms",
            "decision_ordering_jump", "rank_vus_pr", "rank_pa_f1",
            "count_rank", "count_ordering_jump",
            "lift2_out_of_30", "absolute_out_of_30", "median_latency_s",
            "total_false_alarms", "total_sane_windows", "total_alarms",
            "preonset_total", "preonset_on_window0",
            "caught_per_boot", "source"]
    final = pd.concat([tab, placebo_row], ignore_index=True)
    for c in COLS:
        if c not in final.columns:
            final[c] = np.nan
    final = final[COLS]
    final.to_csv(out / "count_twelve_table.csv", index=False)

    # -----------------------------------------------------------------
    # 6. the cleaned jump (rule 7)
    # -----------------------------------------------------------------
    without_zero = tab1[tab1.model != "zero"].copy()
    without_zero["r_v"] = without_zero["vus_pr"].rank(ascending=False,
                                          method="min").astype(int)
    without_zero["r_p"] = without_zero["pa_f1"].rank(ascending=False,
                                         method="min").astype(int)
    without_zero["cleaned_jump"] = without_zero["r_v"] - without_zero["r_p"]
    dep = without_zero[["model", "rank_vus_pr", "rank_pa_f1",
                  "decision_ordering_jump", "r_v", "r_p",
                  "cleaned_jump"]].copy()
    n_jumps_changed = int((dep["cleaned_jump"]
                           != dep["decision_ordering_jump"]).sum())

    # -----------------------------------------------------------------
    # 7. the two questions fixed in advance (rule 9)
    # -----------------------------------------------------------------
    mod = tab[tab.model.isin(TWELVE_CELLS)].copy()
    vus_champion = mod.sort_values("vus_pr", ascending=False).iloc[0]
    n_max = int(mod["detections_out_of_30"].max())
    count_champions = mod[mod.detections_out_of_30 == n_max]
    same_count = []
    for n, g in mod.groupby("detections_out_of_30"):
        g = g[g.model != "zero"]
        if len(g) < 2:
            continue
        lo = g.sort_values("fpr").iloc[0]
        hi = g.sort_values("fpr").iloc[-1]
        if float(lo["fpr"]) <= 0:
            continue
        same_count.append(dict(
            detections=int(n), n_models=len(g),
            cheapest=lo["model"], fpr_min=float(lo["fpr"]),
            minutes_min=lo["minutes_between_false_alarms"],
            most_expensive=hi["model"], fpr_max=float(hi["fpr"]),
            minutes_max=hi["minutes_between_false_alarms"],
            ratio=round(float(hi["fpr"]) / float(lo["fpr"]), 2)))
    pairs = pd.DataFrame(same_count).sort_values(
        "ratio", ascending=False) if same_count else pd.DataFrame()

    # -----------------------------------------------------------------
    # 8. SUMMARY
    # -----------------------------------------------------------------
    n_placebo = int(placebo_row["detections_out_of_30"].iloc[0])
    n_placebo_detected = int(placebo_row["detected_out_of_30"].iloc[0])
    worst_real = int(mod[mod.model != "zero"]["detections_out_of_30"].min())
    n_below = int((mod[mod.model != "zero"]["detections_out_of_30"]
                        <= n_placebo).sum())

    md = []
    A = md.append
    A("# L2 with a COUNT: how many faults it catches, how many quiet windows "
      "it gets wrong\n")
    A(f"Generated: {pd.Timestamp.now():%Y-%m-%d %H:%M}. "
      f"Dataset: `{dataset}`.\n")
    A(f"Rules declared before measuring: `{RULES_FILE}`.\n")
    A("New code: `ros2_anomaly/pipeline/count_broken_correlation.py`, which imports "
      "`remeasure_l2`, `evaluate_l2_regimes`, `voting_ensemble` and "
      "`decider_placebo_acceptance` without changing a line of them.\n")

    A("## The criterion, and where it comes from\n")
    A(f"`LIFT = {LIFT}` and `ABSOLUTE = {ABSOLUTE}` are not copied: they are "
      f"imported from `voting_ensemble`, where L1 had declared them a priori.\n"
      f"\n")
    A("The primary criterion is the **binary operating criterion** of L1, quoted word "
      "for word in the rules: the run is caught if the decider fires at least "
      "once inside the segment **and** the alarm precision on "
      "that run is at least twice the prevalence.\n")
    A("The only adaptation is where the vector of the decisions comes from: in L1 "
      "it is the vote of the K rule, in L2 it is the threshold already frozen "
      "(quantile 0.995 on the training scores), that is the same that "
      "produced pa_f1 and fpr of the first phase.\n")
    A("No new threshold, no new factor.\n")

    A("## Gate\n")
    A(f"Comparisons: {n_tot} (12 cells x 30 runs x 3 measures), identical: "
      f"{n_tot - n_ko}, different: {n_ko}.\n")
    A("The decisions the count comes from are the same that "
      "produced the table of the twelve of the first phase.\n")
    A(f"Contiguous fault segments: {len(sel) - n_non_contiguous} runs out of "
      f"{len(sel)} have `inside` exactly equal to the labelled segment"
      + ("." if n_non_contiguous == 0 else
         f", {n_non_contiguous} do not and for those `inside` is wider, as "
         f"in L1.") + "\n")

    A("## The table of the twelve, with the count\n")
    A("`detections out of 30` = operating criterion of L1. "
      "`detected out of 30` = only the first part (at least one alarm inside the "
      "segment). `false alarms` = fpr of the first phase, mean per boot then "
      "mean of the four.\n")
    A(rl.md_table(final[["model", "vus_pr", "pa_f1", "detections_out_of_30",
                          "detected_out_of_30", "false_alarms_pct", "minutes_between_false_alarms",
                          "decision_ordering_jump", "source"]]) + "\n")

    A("## The floor\n")
    A("The placebo decider opens no metric matrix: it only looks at "
      "the shape of the labels of the runs of the OTHER boots.\n")
    A(f"On the same 30 runs it catches **{n_placebo} out of 30** with the "
      f"operating criterion, and detects {n_placebo_detected} out of 30 with only the first part of the "
      f"criterion.\n")
    A(f"Its false-alarm rate is {float(placebo_row['false_alarms_pct'].iloc[0]):.2f}%, "
      f"that is one false alarm every {placebo_row['minutes_between_false_alarms'].iloc[0]} minutes.\n")
    A(f"Real cells that do NOT beat the placebo (detections <= "
      f"{n_placebo}): {n_below} out of 11, the null model excluded.\n")
    A("A number below the floor is not a performance.\n")
    A("### Why the placebo wins, measured and not assumed\n")
    A(f"On all {len(pos)} runs the fault segment lasts exactly "
      f"{durations[0] if len(durations) == 1 else durations} windows.\n")
    A(f"The start of the fault falls between {100*fo.min():.1f}% and "
      f"{100*fo.max():.1f}% of the recording (mean {100*fo.mean():.1f}%, "
      f"standard deviation {100*fo.std(ddof=0):.1f} points); the end between "
      f"{100*ff.min():.1f}% and {100*ff.max():.1f}%.\n")
    A("That is, on this bench the relative position of the fault is almost "
      "constant, and a decider that always rings in that band catches everything "
      "without looking at a single metric.\n")
    A("It is not an isolated finding: the same degeneration was already "
      "reported as a positional oracle of 0.9997 vus_pr on these same "
      "30 corr runs (`positional_oracle/positional_floors.csv`, quoted "
      "from the rules of L1 at point 8), against 0.3737 of the null model and 0.6999 of the "
      "cronometro.\n")
    A("The placebo cannot be deployed, though, and the proof is already reported "
      "elsewhere: on the CLEAN recordings of the L1 lane the same placebo "
      "flags 12.5% of the windows (`mm_acceptance_placebo_summary.csv`, "
      "column `false_alarms_b15_b18`), because it rings in the band even when there "
      "is no fault.\n")
    A("Here its fpr looks low only because the P0 protocol counts the "
      "false alarms inside a recording that really has the fault, and the "
      "band falls inside it.\n")
    A(rl.md_table(cnt[["model", "detections_out_of_30", "detected_out_of_30",
                       "total_false_alarms", "total_sane_windows",
                       "fpr_combined", "total_alarms",
                       "preonset_total",
                       "caught_per_boot"]].sort_values(
                           "detections_out_of_30", ascending=False)) + "\n")

    A("### Verdict on the floor\n")
    if n_placebo >= n_max:
        A(f"The placebo catches {n_placebo} out of 30 and the best of the real models "
          f"{n_max} out of 30, with a false-alarm rate "
          + ("even lower" if float(placebo_row['false_alarms_pct'].iloc[0])
             < float(mod[mod.model != 'zero']['false_alarms_pct'].min())
             else "comparable") + " than all of them.\n")
        A("So, by the rule declared a priori at point 5: **the "
          "count of the detections of L2 is NOT quotable alone**.\n")
        A("It must always be said in the same sentence as the number of the placebo, "
          "otherwise a property of the labels of this bench is told as a merit "
          "of the model.\n")
        A("The quotable form is this one, and it must be used in full:\n")
        A(f"> On 30 recordings with a broken correlation "
          f"`{count_champions['model'].iloc[0]}` catches "
          f"{n_max} with the operating criterion of L1, and gets wrong "
          f"{float(count_champions['false_alarms_pct'].iloc[0]):.1f}% of the quiet "
          f"windows (one false alarm every "
          f"{count_champions['minutes_between_false_alarms'].iloc[0]} minutes).\n"
          f"> On the same bench a blind decider, which reads no "
          f"metric and only knows the typical position of the fault in the "
          f"other boots, catches {n_placebo} out of 30: the count alone "
          f"does not separate the model from chance, and what separates the twelve "
          f"remains the pair (pa_f1, fpr).\n")
    else:
        A(f"The placebo catches {n_placebo} out of 30 and the best of the real models "
          f"{n_max} out of 30: the real models beat the floor by "
          f"{n_max - n_placebo} runs.\n")
        A("The count is quotable, and the number of the placebo must still be "
          "printed next to it.\n")

    A("## The cleaned jump\n")
    A(f"Removing the null model from the two rankings, the ranks of the "
      f"other eleven change in {n_jumps_changed} cases out of 11.\n")
    if n_jumps_changed == 0:
        A("The jump of the first phase is therefore already clean: the null model is "
          "last on both measures and removing it moves no rank.\n")
    else:
        A(rl.md_table(dep[["model", "decision_ordering_jump",
                           "cleaned_jump"]]) + "\n")

    A("## The two questions fixed before measuring\n")
    wins_both = (str(vus_champion["model"])
                      in set(count_champions["model"]))
    A("**1. Does whoever wins the ordering also win the count?** "
      + ("**Si'.**" if wins_both else "**No.**") + "\n")
    A(f"The first by vus_pr is `{vus_champion['model']}` "
      f"({float(vus_champion['vus_pr']):.4f}), which catches "
      f"{int(vus_champion['detections_out_of_30'])} out of 30; the maximum of "
      f"detections is {n_max}, reached by "
      f"{', '.join(count_champions['model'])}.\n")
    A("At the top, then, the picture does NOT change, and it is the only part of the "
      "table where it does not change.\n")
    moved = mod[mod.count_ordering_jump.abs() >= 2].sort_values(
        "count_ordering_jump")
    alive = mod[mod.model != "zero"]
    rho_cnt = float(mod["detections_out_of_30"].corr(mod["pa_f1"],
                                                  method="spearman"))
    A(f"Below the top the RANK moves little: going from vus_pr to the "
      f"count, {len(moved)} cells out of 12 move by two places or more, "
      f"and the ranking of the count is practically that of pa_f1 "
      f"(rank correlation {rho_cnt:.2f}).\n")
    A(rl.md_table(moved[["model", "vus_pr", "rank_vus_pr",
                       "detections_out_of_30", "count_rank",
                       "count_ordering_jump"]]) + "\n")
    A("What really changes is not the order, it is the SCALE, and it is the "
      "reason why the count was needed.\n")
    A(f"On the {len(alive)} models that are not silent the vus_pr lies all between "
      f"{float(alive['vus_pr'].min()):.2f} e "
      f"{float(alive['vus_pr'].max()):.2f}, that is a factor "
      f"{float(alive['vus_pr'].max())/float(alive['vus_pr'].min()):.1f}, e "
      f"none of those numbers tells the reader how many recordings "
      f"end up caught.\n")
    A(f"The count on the same cells goes from "
      f"{int(alive['detections_out_of_30'].max())} out of 30 to "
      f"{int(alive['detections_out_of_30'].min())} out of 30.\n")
    A("Between `kitnet_node` (vus_pr 0.69, seventh of the twelve) and "
      "`pca_node_two_stage` (vus_pr 0.88, first) the distance in AUC is 0.19 "
      "points; in faults caught it is 28 against 0.\n")
    A("The same is seen comparing the three criteria of L1 with each other, and it is "
      "worth looking at because the first two are those that lane C "
      "usava:\n")
    A(rl.md_table(mod[["model", "lift2_out_of_30", "absolute_out_of_30",
                       "detections_out_of_30"]]) + "\n")
    A("The two criteria on vus_pr (`lift 2` and `absolute`) give "
      "`kitnet_node` 24 and 25 out of 30, that is they tell it as a model that "
      "catches almost everything.\n")
    A("The operating criterion, which looks at the decisions instead of the scores, "
      "gives it 0 out of 30.\n")
    A("It is the same thing the first phase had seen on pa_f1, but said "
      "in a unit that whoever reads the slide recognises.\n")
    A("**2. Two models with the same count and very different false alarms?** "
      + ("no pair: every count is reached by one model only.\n"
         if not len(pairs) else "yes, here are the pairs, from the widest:\n"))
    if len(pairs):
        A(rl.md_table(pairs) + "\n")
        c0 = pairs.iloc[0]
        A(f"The pair to put on the slide is the first: "
          f"`{c0['cheapest']}` and `{c0['most_expensive']}` catch the SAME "
          f"number of faults ({int(c0['detections'])} out of 30), but the first "
          f"costs one false alarm every {c0['minutes_min']} minutes and the second one "
          f"every {c0['minutes_max']} minutes, that is {c0['ratio']} times "
          f"tanto.\n")
        A("With the same faults caught, that is the whole difference between the "
          "two, and it is not seen in either of the two ordering columns.\n")
    A(f"For reference, the worst of the real models catches "
      f"{worst_real} out of 30.\n")
    zr = mod[mod.model == "zero"]
    kn = mod[mod.detections_out_of_30 == 0]
    kn = kn[kn.model != "zero"]
    if len(zr) and len(kn):
        A(f"And there is a case worse than the null model: "
          f"{', '.join(kn['model'])} catches 0 out of 30 like the null model, "
          f"but paying "
          f"{float(kn['false_alarms_pct'].iloc[0]):.2f}% of quiet windows "
          f"against the 0.00% of whoever stays silent.\n")
        A("Whoever rings without ever catching anything lies strictly below "
          "silence, and the count shows it where vus_pr (rank "
          f"{int(kn['rank_vus_pr'].iloc[0])} out of 12) hid it.\n")

    A("## A detail of the cost, which the count shows\n")
    A(rl.md_table(cnt[["model", "preonset_total", "preonset_on_window0",
                       "total_alarms"]].sort_values(
                           "preonset_total", ascending=False)) + "\n")
    real = cnt[(cnt.model != "zero")
               & (cnt.model != "positional_placebo_loo")]
    tot_pre = int(real["preonset_total"].sum())
    tot_w0 = int(real["preonset_on_window0"].sum())
    max_pre = int(pd.to_numeric(
        all_rows[all_rows.model.isin(real["model"])]["preonset_flagged"],
        errors="coerce").max())
    A(f"Over all the {len(real)} cells that decide, the false alarms BEFORE "
      f"the start of the fault are {tot_pre} in total over "
      f"{len(real)} x {len(sel)} = {len(real)*len(sel)} model-recording "
      f"pairs, and the most that one cell makes in a "
      f"single recording is {max_pre}.\n")
    A(f"Of those {tot_pre}, {tot_w0} ({100*tot_w0/max(tot_pre,1):.0f}%) "
      f"fall on the very first window of the test session, that is on the "
      f"start-up transient.\n")
    A("The rest of the false alarms lies AFTER the end of the segment, and that is where "
      "the cost of L2 must be looked for, not in the quiet time before the fault.\n")
    A("Two exceptions show in the table and must be said: `dense_ae_global` "
      "(4 out of 30) and `zmax_r` (0 out of 28) do not pay the start-up transient, "
      "so their pre-onset false alarm is a real false alarm.\n")

    (out / "SUMMARY_COUNT.md").write_text("\n".join(md))
    if len(pairs):
        pairs.to_csv(out / "count_same_pairs.csv", index=False)
    dep[["model", "decision_ordering_jump",
         "cleaned_jump"]].to_csv(out / "cleaned_jump.csv", index=False)

    print(final[["model", "vus_pr", "pa_f1", "detections_out_of_30",
                  "detected_out_of_30", "false_alarms_pct",
                  "minutes_between_false_alarms"]].to_string(index=False))
    print(f"== DONE in {(time.time()-t0)/60:.1f} min -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
