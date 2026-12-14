"""E12: single meter for the list of candidates of the final launch.

Copy of s_E8_cross_meter.py with three additions: the k of the CU rule estimated on the other boots only, the sham catch on the clean stretches of the judged boot, the median delay per class. Only C1_sim and C2_robot.
Usage: OMP_NUM_THREADS=1 python -m ros2_anomaly.bench.s_E12_single_meter output.csv [file.npz ...]
       without files: the E12 list (places 1-5 of the second stage with all the seeds, bench, null models).
"""
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.bench import measurement_bench as B
from ros2_anomaly.config import BENCH_DIR, RUNS_DIR
from ros2_anomaly.evaluation import event_metrics as meter

# class names: parts of the CSV column names
CLASSES = ("Step", "Broken Correlation", "Slow Drift")
WAVES = RUNS_DIR / "waves"
DATASET = ("C1_sim", "C2_robot")
BENCH_MODELS = (["mahalanobis_node_plain", "zscore_largest_column", "theil_sen_strong_pairs"]
                + ["windowed_mean_test_all_scales", "windowed_mean_test_long_scales", "score_ensemble_mean_of_five_max", "score_ensemble_mean_of_five_top5", "xie_siegmund_mixture_p0_0001", "xie_siegmund_mixture_p0_001",
                   "ridge_cost_on_work_max", "ridge_cost_on_work_top5", "ks_test_last_18", "ks_test_last_60", "peer_median_difference_narrow", "peer_median_shrunk_regression_narrow",
                   "peer_rank_w30", "peer_rank_w90", "robust_zscore_machine_margin", "time_to_exhaustion", "quantile_exceedance_share_of_nodes", "A6_max", "A6_top5",
                   "R_A_cusum_without_io_ins", "RB_max_ins8", "RB_top5_ins8", "RB_without_io_ins8"]
                + [f"{m}_ins{k}" for m in ("gradient_boosted_trees", "gradient_boosted_trees_without_io", "C1_masked_max", "C1_masked_top5",
                                           "C2_relational_max", "C2_relational_top5", "C3_conditioned_max",
                                           "C3_conditioned_top5", "C4_svdd_max", "C5_tcn_max", "R_A_cusum_max",
                                           "R_A_cusum_top5") for k in range(8)]
                + [f"RB_{v}_rep{k}" for v in ("max", "top5", "without_io") for k in (1, 2, 3)])


# the null models of the first stage, and the key of a cell of the plan: arm, model, hyperparameters without the
# meter flag, representation, protocol, dataset, executor and metric set (v1 and v2 of the same cell stay apart)
NULLS = {"random", "null", "zero"}


def key(c):
    hyper = {k: v for k, v in (c.get("hyperparameters") or {}).items() if k != "__meter"}
    return json.dumps([c["arm"], c["model"], hyper, c.get("representation"), c.get("protocol"),
                       c["dataset"], c.get("executor"), c.get("metric_set")], sort_keys=True)


def file_list():
    """[(file, group)]: the group gathers the replicas (seeds or ensembles) of one configuration."""
    out = []
    plan, not_ok = {}, set()
    for wave in (WAVES / "meter_20261023", WAVES / "meter2_20261023"):
        for r in (wave / "plan.jsonl").read_text().splitlines():
            if r.strip():
                c = json.loads(r)
                if c["cell_type"] == "model":
                    plan[c["signature"]] = c
        for f in (wave / "outcomes").glob("*.jsonl"):
            for r in f.read_text().splitlines():
                try:
                    e = json.loads(r)
                except ValueError:
                    continue
                if (e.get("state") or e.get("outcome")) not in (None, "ok"):
                    not_ok.add(e["signature"])
    tab = pd.concat([pd.read_csv(WAVES / o / "tables" / "meter_per_cell.csv", low_memory=False)
                     for o in ("meter_20261023", "meter2_20261023")], ignore_index=True)
    tab = tab[tab.signature.isin(plan) & ~tab.signature.isin(not_ok) & tab.dataset.isin(DATASET)].copy()
    tab["key"] = tab.signature.map(lambda f: key(plan[f]))
    tab["subcell"] = tab.subcell.fillna("-")
    sel = pd.read_csv(WAVES / "meter2_20261023" / "tables" / "second_stage_selection.csv")
    sel = sel[(sel.arm != "slow_drift") & sel.dataset.isin(DATASET)]
    chosen = set(zip(sel.key, sel.subcell.fillna("-")))
    for (ch, sc), g in tab.groupby(["key", "subcell"]):
        if (ch, sc) in chosen:
            for f in g.drop_duplicates("signature").file:
                out.append((f, "wave:" + ch + "|" + sc))
    nul = tab[tab.model.isin(NULLS)].drop_duplicates("signature")
    for _, r in nul.iterrows():
        out.append((r.file, "null:" + r.model + "|" + str(r.dataset)))
    for m in BENCH_MODELS:
        for ds in DATASET:
            for folder in ("new_models_npz", "pretrained_npz"):
                for f in (BENCH_DIR / folder / f"{m}__{ds}.npz", BENCH_DIR / folder / f"{m}_{ds}.npz"):
                    if f.exists():
                        group = m.rsplit("_ins", 1)[0] if "_ins" in m and m[-1].isdigit() and "RB_" not in m else m
                        group = group.rsplit("_rep", 1)[0] + "_ins8" if "_rep" in group else group
                        out.append((str(f), "bench:" + group + "|" + ds))
    return list(dict.fromkeys(out))


# boot of every run per dataset, filled by init_worker in each worker (also read by tracking/mlflow_metrics.py)
BOOT = {}


def evaluate_one(arg):
    f, group = arg
    d, info = meter.read(Path(f))
    ds = Path(info["dataset"]).name
    man = meter.manifest(info["dataset"])
    segs = [r for r in meter.segments(d, info, man) if not r["base"]]
    for r in segs:
        r["boot"] = BOOT[ds][r["run"]]
    clean_segs = [r for r in segs if r["clean"].any()]
    duration = float(np.median([r["b"] - r["a"] for r in segs]))
    boots = sorted({r["boot"] for r in segs})
    out = []
    for rule in meter.RULES:
        for point_value in meter.OPERATING_POINTS:
            # the keys catches_*, run_*, chance_* become CSV columns
            tot = dict(catches=0, chance=0.0, ep=0.0, ore=0.0, shams=0, stretches=0,
                       **{f"catches_{c}": 0 for c in CLASSES}, **{f"run_{c}": 0 for c in CLASSES},
                       **{f"chance_{c}": 0.0 for c in CLASSES})
            delays = {c: [] for c in CLASSES}
            for a in boots:
                inside = [r for r in clean_segs if r["boot"] != a]
                v = np.concatenate([r["s"][r["clean"]] for r in inside])
                v = v[np.isfinite(v)]
                k = float(np.quantile(np.log1p(np.maximum(v, 0)), meter.QUANTILE_K_CU)) if v.size else 0.0
                th = meter.calibrate(inside, rule, k, point_value)
                lam = meter.false_alarms_per_hour(inside, rule, th, k) if np.isfinite(th) else 0.0
                lam = lam if np.isfinite(lam) else 0.0
                outside = [r for r in clean_segs if r["boot"] == a]
                if outside and np.isfinite(th):
                    tot["shams"] += round(meter.sham_catch(outside, rule, th, k, duration) * len(outside))
                tot["stretches"] += len(outside)
                for r in [r for r in segs if r["boot"] == a]:
                    if r["clean"].any():
                        if np.isfinite(th):
                            st = meter.onsets(meter.alarms(r, rule, th, k), rule)
                            tot["ep"] += r["clean"][st].sum()
                        tot["ore"] += r["clean"].sum() * r["row_duration_s"] / 3600.0
                    p, x = meter.judge(r, rule, th, k)
                    c = 1 - np.exp(-lam * (r["b"] - r["a"] + meter.CATCH_TOLERANCE) / 3600.0)
                    tot["catches"] += p
                    tot["chance"] += c
                    tot[f"catches_{r['fault_class']}"] += p
                    tot[f"run_{r['fault_class']}"] += 1
                    tot[f"chance_{r['fault_class']}"] += c
                    if p:
                        delays[r["fault_class"]].append(x)
            fi = tot["ep"] / tot["ore"] if tot["ore"] else np.nan
            pf = tot["shams"] / tot["stretches"] if tot["stretches"] else np.nan
            out.append(dict(group=group, file=f, model=info.get("model"), seed=info.get("seed"),
                            dataset=ds, rule=rule, point_value=point_value, catches=tot["catches"], chance=tot["chance"],
                            beyond=tot["catches"] - tot["chance"], crossed_false_alarms=fi, ore=tot["ore"],
                            sham_catch=pf, admitted=bool(fi <= 2 * point_value and pf <= 0.2),
                            **{kk: vv for kk, vv in tot.items() if kk.startswith(("catches_", "run_", "chance_"))},
                            **{f"delay_{c}": float(np.median(delays[c])) if delays[c] else np.nan for c in CLASSES}))
    return out


def init_worker():
    for ds in DATASET:
        BOOT[ds] = {n: r.boot for n, r in B.load(ds).items()}


def main():
    files = [(f, "riga:" + Path(f).stem) for f in sys.argv[2:]] or file_list()
    print(len(files), "files", flush=True)
    with Pool(int(os.environ.get("E12_PROCESSES", "16")), initializer=init_worker) as p:
        rows = [x for r in p.imap_unordered(evaluate_one, files, chunksize=4) for x in r]
    pd.DataFrame(rows).to_csv(sys.argv[1], index=False)
    print("written", sys.argv[1], len(rows), "rows", flush=True)


if __name__ == "__main__":
    main()
