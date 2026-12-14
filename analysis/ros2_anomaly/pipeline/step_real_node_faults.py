#!/usr/bin/env python3
"""step_real_node_faults.py: LANE C, L1 at its own job, the overt faults.

NEW file. It modifies no frozen script: it imports `ros2_anomaly/pipeline/evaluate_step.py` (L1 specification, bands, labels) and `ros2_anomaly/pipeline/remeasure_broken_correlation.py` (harness with handles_unseen off, allowlist, quantile threshold) and uses them as they are.

A PRIORI RULES declared BEFORE measuring:

In short:
- overt fault = an anomaly_type of the manifest that is neither a correlation break nor cpu_creep; the count is made from the labels;
- L1 = the series_detector defaults through evaluate_step, continuous score max|z| with fixed bands frozen on the paired P0 reference;
- multivariate = ecod_control, pca_node_fusion, dense_ae_global, protocol P0, quantile threshold, allowlist without d30_ and without the unseen channel;
- dense_ae_global is the only stochastic one: the 8 seeds of the bench, median [min-max];
- "caught" with two a priori criteria: lift 2 (VUS-PR >= 2 x prevalence) and absolute (VUS-PR >= 0.50); on cpu_creep the first is unreachable by construction (prevalence 0.53) and only the second is read;
- every number carries the asterisk: regime rejected by the anti-oracle checker, number for comparison only.

Usage:
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python \\
      -m ros2_anomaly.pipeline.step_real_node_faults \\
      --dataset <dataset> \\
      [--dataset-twin <twin dataset>] \\
      --out <output folder>

Output in <out>/: overt_per_run.csv, overt_per_type.csv, matrix_overt.csv, complementarity_overt.csv, overt_l1_binary.csv, baseline_false_alarms_overt.csv, overt_seeds_dense.csv, type_count_overt.csv.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd

import torch  # noqa: E402
torch.set_num_threads(1)

from ros2_anomaly.config import LEGACY_DATASET_DIR, OLD_CHECKOUT_DIR  # noqa: E402
from ros2_anomaly.evaluation.vus_pr import vus_pr  # noqa: E402

# --- the frozen scripts, imported and not touched ---
from ros2_anomaly.pipeline import evaluate_step as L1          # noqa: E402
from ros2_anomaly.pipeline import remeasure_broken_correlation as R2        # noqa: E402

# ---- inherited constants (no new choice) ----
CORR_TYPES = L1.CORR_TYPES
ALLOW = L1.ALLOW
assert tuple(ALLOW) == tuple(R2.ALLOW), "allowlists differ between L1 and L2"
SPLIT_BASELINE = L1.SPLIT_BASELINE
WINDOW_S = L1.WINDOW_S

# ---- a priori rules of this lane ----
BENCH_SEEDS = (0, 1, 7, 42, 101, 555, 2024, 8888)
MULTIVARIATE = (("ecod_simplified", "ecod_simplified", None),
                ("pca_node_two_stage", "pca_node_two_stage", None),
                ("dense_ae_global", "dense_autoencoder", None))
MULTI_DET = ("ecod_simplified", "pca_node_two_stage")   # deterministic
LIFT = 2.0            # primary criterion: VUS-PR >= LIFT * prevalence
ABSOLUTE = 0.50       # secondary criterion
# Written into every CSV row.
NOTE = ("*regime rejected by the anti-oracle check, number only for "
        "comparison")


# =====================================================================
def session_hash(path: Path) -> str:
    h = hashlib.md5()
    for f in sorted(path.rglob("*")):
        if f.is_file():
            h.update(f.name.encode())
            h.update(f.read_bytes())
    return h.hexdigest()


def select_overt_faults(dataset: Path):
    """Count from the LABELS of the manifest, not from the catalogue."""
    man = json.loads((dataset / "manifest.json").read_text())
    folds = json.loads((dataset / "folds.json").read_text())
    fold_of = {rid: boot for boot, rids in folds.items() for rid in rids}
    overt, creep = [], []
    for rid, info in sorted(man["runs"].items()):
        fault_type = info["anomaly_type"]
        base = dict(run_id=rid, fold=fold_of.get(rid, ""),
                    block=rid.split("__")[0], type=fault_type,
                    target=info.get("target") or "")
        if fault_type in CORR_TYPES:
            continue
        if fault_type == "cpu_creep":
            creep.append(base)
        else:
            overt.append(base)
    return overt, creep


def load(dataset: Path, run_id: str):
    meta = json.loads((dataset / "P0" / run_id / "meta.json").read_text())
    m_ref = L1.build_matrix(L1.load_aggregated(dataset / meta["baseline_session"], ALLOW))
    m_te = L1.build_matrix(L1.load_aggregated(dataset / meta["input_session"], ALLOW))
    return meta, m_ref, m_te


# =====================================================================
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, default=LEGACY_DATASET_DIR)
    ap.add_argument("--dataset-twin", type=Path,
                    default=OLD_CHECKOUT_DIR / "experiments/dataset_20260813",
                    help="twin dataset: if it exists, the sessions of both are "
                         "compared by md5")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    dataset = args.dataset.expanduser().resolve()
    twin = args.dataset_twin.expanduser().resolve() if args.dataset_twin else None
    out = args.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    overt, creep = select_overt_faults(dataset)
    types = sorted({r["type"] for r in overt})
    print(f"== lane C: {len(overt)} overt runs, {len(types)} types, "
          f"{len(creep)} cpu_creep runs (slow degradation, separate row)")
    print(f"   overt types: {', '.join(types)}")

    counts = (pd.DataFrame(overt + creep)
              .assign(family=lambda d: np.where(d.type == "cpu_creep",
                                                  "slow_degradation", "franco"))
              .groupby(["family", "type"])
              .agg(n_run=("run_id", "size"),
                   n_fold=("fold", "nunique"),
                   blocks=("block", lambda s: ";".join(sorted(set(s)))),
                   target=("target", lambda s: ";".join(sorted(set(s)))))
              .reset_index())
    counts.to_csv(out / "type_count_overt.csv", index=False)
    print(counts.to_string(index=False))

    # ---------- twin check (declared) ----------
    hash_rows = []
    if twin and twin.is_dir():
        for r in (overt + creep)[:]:
            meta = json.loads((dataset / "P0" / r["run_id"] / "meta.json").read_text())
            for key in ("baseline_session", "input_session"):
                a, b = dataset / meta[key], twin / meta[key]
                ha = session_hash(a)
                hb = session_hash(b) if b.is_dir() else "ABSENT"
                hash_rows.append(dict(run_id=r["run_id"], session=meta[key],
                                      md5_dataset=ha, twin_md5=hb,
                                      identical=int(ha == hb)))
        hs = pd.DataFrame(hash_rows)
        hs.to_csv(out / "twin_hash_overt.csv", index=False)
        print(f"== twin: {int(hs.identical.sum())}/{len(hs)} sessions "
              f"identical between {dataset.name} and {twin.name} "
              f"[{time.time()-t0:.0f}s]")

    # ---------- measurement ----------
    rows, bin_rows, seed_rows = [], [], []
    for r in overt + creep:
        rid = r["run_id"]
        meta, m_ref, m_te = load(dataset, rid)
        res = L1.evaluate_session(m_ref, m_te)
        wid = res["wid"]
        y = L1.labels(meta, wid)
        prev = float(y.mean())
        onset = int(wid[y == 1][0]) if y.sum() else -1
        end = int(wid[y == 1][-1]) if y.sum() else -1
        common = dict(run_id=rid, fold=r["fold"], block=r["block"],
                      type=r["type"],
                      family="slow_degradation" if r["type"] == "cpu_creep" else "franco",
                      n_test_windows=len(wid), n_segment_windows=int(y.sum()),
                      prevalence=round(prev, 4))

        # --- L1 (deterministic) ---
        v_l1 = float(vus_pr(np.asarray(res["score"], dtype=float), y))
        rows.append(dict(**common, model="l1_bands", stochastic=0,
                         vus_pr=round(v_l1, 4), vus_pr_min=round(v_l1, 4),
                         vus_pr_max=round(v_l1, 4), n_semi=1,
                         n_judgeable_cells=res["n_judg"], note=NOTE))

        # --- native binary flag of L1 (side measure) ---
        inside = (wid >= onset) & (wid <= end) if onset >= 0 else np.zeros(len(wid), bool)
        pre = wid < onset if onset >= 0 else np.ones(len(wid), bool)
        va = np.asarray(res["viol_any"], dtype=bool)
        idx = np.flatnonzero(va & inside)
        w_det = int(wid[idx[0]]) if len(idx) else -1
        bin_rows.append(dict(**common, rule="one cell out of band, persistence 1",
                             fires_in_segment=int(w_det >= 0),
                             first_alarm_window=w_det if w_det >= 0 else "",
                             latency_s=(w_det - onset) * WINDOW_S if w_det >= 0 else "",
                             windows_pre_onset=int(pre.sum()),
                             windows_pre_flagged_onset=int((va & pre).sum()),
                             fraction_pre_flagged_onset=round(
                                 float((va & pre).sum() / pre.sum())
                                 if pre.sum() else np.nan, 4),
                             fraction_mean_cells_outside_band=round(
                                 float(res["frac_viol"][pre].mean()) if pre.sum() else np.nan, 4),
                             note=NOTE))

        # --- multivariate ---
        run_dir = dataset / "P0" / rid
        for cell, name, kw in MULTIVARIATE:
            if cell in MULTI_DET:
                res_m = R2.harness.evaluate_run(
                    run_dir, name, model_kwargs=kw, threshold=R2.GRID_THRESHOLD,
                    repo_root=dataset, metric_allowlist=ALLOW)
                v = float(res_m["vus_pr"])
                rows.append(dict(**common, model=cell, stochastic=0,
                                 vus_pr=round(v, 4), vus_pr_min=round(v, 4),
                                 vus_pr_max=round(v, 4), n_semi=1,
                                 n_judgeable_cells="", note=NOTE))
            else:
                vs = []
                for s in BENCH_SEEDS:
                    kws = dict(kw or {})
                    kws["seed"] = int(s)
                    res_m = R2.harness.evaluate_run(
                        run_dir, name, model_kwargs=kws,
                        threshold=R2.GRID_THRESHOLD, repo_root=dataset,
                        metric_allowlist=ALLOW)
                    v = float(res_m["vus_pr"])
                    vs.append(v)
                    seed_rows.append(dict(run_id=rid, type=r["type"],
                                          model=cell, seed=int(s),
                                          vus_pr=round(v, 4), note=NOTE))
                vs = np.asarray(vs, dtype=float)
                rows.append(dict(**common, model=cell, stochastic=1,
                                 vus_pr=round(float(np.median(vs)), 4),
                                 vus_pr_min=round(float(vs.min()), 4),
                                 vus_pr_max=round(float(vs.max()), 4),
                                 n_semi=len(vs), n_judgeable_cells="",
                                 note=NOTE))
        print(f"  {rid} [{time.time()-t0:.0f}s]", flush=True)

    per_run = pd.DataFrame(rows)
    # a priori criteria
    per_run["threshold_lift2"] = (LIFT * per_run["prevalence"]).round(4)
    per_run["caught_lift2"] = np.where(
        per_run["threshold_lift2"] > 1.0, "",
        (per_run["vus_pr"] >= per_run["threshold_lift2"]).astype(int).astype(str))
    per_run["absolute_caught"] = (per_run["vus_pr"] >= ABSOLUTE).astype(int)
    per_run.to_csv(out / "overt_per_run.csv", index=False)
    pd.DataFrame(bin_rows).to_csv(out / "overt_l1_binary.csv", index=False)
    pd.DataFrame(seed_rows).to_csv(out / "overt_seeds_dense.csv", index=False)

    # ---------- determinism check (declared) ----------
    rid0 = overt[0]["run_id"]
    det = []
    for cell, name, kw in MULTIVARIATE:
        if cell not in MULTI_DET:
            continue
        vv = [float(R2.harness.evaluate_run(
            dataset / "P0" / rid0, name, model_kwargs=kw,
            threshold=R2.GRID_THRESHOLD, repo_root=dataset,
            metric_allowlist=ALLOW)["vus_pr"]) for _ in range(2)]
        det.append(dict(model=cell, run_id=rid0, before=round(vv[0], 6),
                        second=round(vv[1], 6), identical=int(vv[0] == vv[1])))
    # L1 twice
    meta, m_ref, m_te = load(dataset, rid0)
    v2 = [float(vus_pr(np.asarray(L1.evaluate_session(m_ref, m_te)["score"],
                                  dtype=float),
                       L1.labels(meta, L1.evaluate_session(m_ref, m_te)["wid"])))
          for _ in range(2)]
    det.append(dict(model="l1_bands", run_id=rid0, before=round(v2[0], 6),
                    second=round(v2[1], 6), identical=int(v2[0] == v2[1])))
    pd.DataFrame(det).to_csv(out / "determinism_overt.csv", index=False)

    # ---------- per type ----------
    def agg(g):
        return pd.Series(dict(
            n_run=len(g),
            vus_pr_median=round(float(g.vus_pr.median()), 4),
            vus_pr_min=round(float(g.vus_pr.min()), 4),
            vus_pr_max=round(float(g.vus_pr.max()), 4),
            prevalence=round(float(g.prevalence.median()), 4),
            threshold_lift2=round(float((LIFT * g.prevalence).median()), 4),
            caught_lift2=("" if (LIFT * g.prevalence.median()) > 1.0
                         else f"{int(pd.to_numeric(g.caught_lift2, errors='coerce').sum())}/{len(g)}"),
            absolute_caught=f"{int(g.absolute_caught.sum())}/{len(g)}",
        ))

    per_type = (per_run.groupby(["family", "type", "model"], group_keys=False)
                .apply(agg, include_groups=False).reset_index())
    per_type["note"] = NOTE
    per_type.to_csv(out / "overt_per_type.csv", index=False)

    # ---------- matrix per type: one row per type, one column per model ----
    piv = per_type.pivot_table(index=["family", "type"], columns="model",
                               values="vus_pr_median", aggfunc="first")
    piv_lo = per_type.pivot_table(index=["family", "type"], columns="model",
                                  values="vus_pr_min", aggfunc="first")
    piv_hi = per_type.pivot_table(index=["family", "type"], columns="model",
                                  values="vus_pr_max", aggfunc="first")
    mat = piv.copy()
    for c in mat.columns:
        mat[c] = [f"{v:.4f} [{lo:.4f}-{hi:.4f}]"
                  for v, lo, hi in zip(piv[c], piv_lo[c], piv_hi[c])]
    mat = mat.reset_index()
    n_run_type = per_run.groupby(["family", "type"])["run_id"].nunique().rename("n_run")
    prev_type = per_run.groupby(["family", "type"])["prevalence"].median().round(4)
    mat = mat.merge(n_run_type.reset_index(), on=["family", "type"])
    mat = mat.merge(prev_type.reset_index(), on=["family", "type"])
    mat["note"] = NOTE
    mat.to_csv(out / "matrix_overt.csv", index=False)

    # ---------- complementarity ----------
    comp_rows = []
    for crit, col in (("lift2", "caught_lift2"), ("absolute", "absolute_caught")):
        p = per_run.copy()
        p[col] = pd.to_numeric(p[col], errors="coerce")
        w = p.pivot_table(index=["family", "type", "run_id"], columns="model",
                          values=col, aggfunc="first")
        if w.isna().any().any() and crit == "lift2":
            w = w.dropna()          # cpu_creep: unreachable criterion, excluded
        for (fam, fault_type, rid), row in w.iterrows():
            l1 = bool(row.get("l1_bands", 0))
            pnf = bool(row.get("pca_node_two_stage", 0))
            union = bool(row.get("ecod_simplified", 0) or row.get("pca_node_two_stage", 0)
                         or row.get("dense_ae_global", 0))
            comp_rows.append(dict(
                criterion=crit, family=fam, type=fault_type, run_id=rid,
                l1=int(l1), ecod_control=int(bool(row.get("ecod_simplified", 0))),
                pca_node_fusion=int(pnf),
                dense_ae_global=int(bool(row.get("dense_ae_global", 0))),
                union_multivariate=int(union),
                outcome_vs_pnf=("both" if l1 and pnf else
                              "only_L1" if l1 else
                              "only_multivariate" if pnf else "none"),
                outcome_vs_union=("both" if l1 and union else
                                 "only_L1" if l1 else
                                 "only_multivariate" if union else "none"),
                note=NOTE))
    comp = pd.DataFrame(comp_rows)
    comp.to_csv(out / "complementarity_overt.csv", index=False)

    # summary of the four boxes
    quad_rows = []
    for crit in ("lift2", "absolute"):
        for fam in sorted(comp.family.unique()):
            g = comp[(comp.criterion == crit) & (comp.family == fam)]
            if not len(g):
                continue
            for compared, column in (("pca_node_two_stage", "outcome_vs_pnf"),
                                     ("union_of_three", "outcome_vs_union")):
                vc = g[column].value_counts()
                quad_rows.append(dict(
                    criterion=crit, family=fam, multivariate=compared,
                    n_run=len(g),
                    both=int(vc.get("both", 0)),
                    only_L1=int(vc.get("only_L1", 0)),
                    only_multivariate=int(vc.get("only_multivariate", 0)),
                    none=int(vc.get("none", 0)),
                    verdict=("complementarita' vera"
                              if int(vc.get("only_L1", 0)) > 0 else "inclusion"),
                    note=NOTE))
    quad = pd.DataFrame(quad_rows)
    quad.to_csv(out / "cell_four_overt.csv", index=False)
    print(quad.to_string(index=False))

    # ---------- false alarms on the baselines of the overt-fault blocks ----------
    false_rows = []
    for b in sorted({r["block"] for r in overt}):
        ses = dataset / "sessions" / f"{b}__baseline"
        if not ses.is_dir():
            false_rows.append(dict(block=b, outcome="baseline missing, declared cut"))
            continue
        df = L1.load_aggregated(ses, ALLOW)
        wids = np.asarray(sorted(df["window_id"].unique()), dtype=int)
        if len(wids) <= SPLIT_BASELINE:
            false_rows.append(dict(block=b, outcome=f"fewer than {SPLIT_BASELINE} windows, declared cut"))
            continue
        w_split = wids[SPLIT_BASELINE]
        m_ref = L1.build_matrix(df[df["window_id"] < w_split])
        m_te = L1.build_matrix(df[df["window_id"] >= w_split])
        res = L1.evaluate_session(m_ref, m_te)
        false_rows.append(dict(
            block=b, outcome="ok", n_evaluated_windows=len(res["wid"]),
            flagged_windows=int(res["viol_any"].sum()),
            flagged_window_fraction=round(float(res["viol_any"].mean()), 4),
            fraction_mean_cells_outside_band=round(float(res["frac_viol"].mean()), 4),
            note=NOTE))
    pd.DataFrame(false_rows).to_csv(out / "baseline_false_alarms_overt.csv", index=False)

    print(f"== DONE in {(time.time() - t0) / 60:.1f} min, output: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
