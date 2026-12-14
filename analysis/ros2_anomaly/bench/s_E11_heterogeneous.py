"""E11: maximum of the scores mapped onto the tail of their own pool.
Usage: OMP_NUM_THREADS=4 python -m ros2_anomaly.bench.s_E11_heterogeneous
In the launch: python -m ros2_anomaly.bench.s_E11_heterogeneous --dataset <ds> --fold <set> --repetition <n> --c1 <folder> --ra <folder> --e9 <folder>
"""
import sys
from pathlib import Path

import numpy as np

from ros2_anomaly.bench import measurement_bench as B


def read_scores(model, ds, data):
    z = np.load(B.OUTPUT_DIR / f"{model}__{ds}.npz")
    out = {}
    for r, d in data.items():
        m = z["run"] == r
        w, s = z["window_id"][m], z["score"][m].astype(float)
        o = np.argsort(w)
        if not np.array_equal(w[o], d.idx):
            raise SystemExit(f"{model} {r}: different windows")
        out[r] = s[o]
    return out


def pool_tail(p, data):
    clean = np.sort(np.concatenate([p[r][B.labels(d)[d.idx] == 0] for r, d in data.items() if d.role == "calibration_pool"]))
    n = len(clean)
    return {r: -np.log10((1 + n - np.searchsorted(clean, np.nan_to_num(s, nan=-np.inf), side="left")) / (1 + n))
            for r, s in p.items()}


def pool_tail_launch(p, data):
    """pool_tail() in the launch. The clean reference is the one of the pool runs (training folds); for a pool run its own fold is removed (inner fold), so the pool is out of sample too, as the launch meter needs for the calibration; the judged runs use the whole pool."""
    clean = {}
    for r, d in data.items():
        if d.role == "calibration_pool":
            clean.setdefault(d.fold, []).append(p[r][B.labels(d)[d.idx] == 0])
    whole = np.sort(np.concatenate([x for v in clean.values() for x in v]))
    without = {f: np.sort(np.concatenate([x for g, v in clean.items() if g != f for x in v])) for f in clean}
    out = {}
    for r, s in p.items():
        ref = without[data[r].fold] if data[r].role == "calibration_pool" else whole
        n = len(ref)
        out[r] = -np.log10((1 + n - np.searchsorted(ref, np.nan_to_num(s, nan=-np.inf), side="left")) / (1 + n))
    return out


def launch_main(argv):
    """E11 in the launch, for one set of folds (--fold, one) and one repeat (--repetition).

    Components: masked_net_hidden_family_max (family C) and causal_cnn_learned_cusum_max (Network A) of the same set of folds and the same repeat, ridge_cost_on_work_top5 fitted on the run; the folders come from the plan (--c1, --ra, --e9). Every component is mapped onto the tail of the clean data of the pool (pool_tail_launch) and the maximum is taken: score_ensemble_masked_net_learned_cusum and score_ensemble_masked_net_learned_cusum_cost. E11b in the launch coincides with E11_c1_ra_e9 (the Network A of the launch is already the ensemble of the seeds of the repeat) and is not written. Folds, repeat and assignment of the components are checked."""
    import hashlib
    import json
    arg = dict(zip(argv[0::2], argv[1::2]))
    if set(arg) != {"--c1", "--ra", "--e9"} or len(argv) != 6:
        raise SystemExit(f"STOP: E11 in the launch wants --c1 --ra --e9 (folders of the components), not {argv}")
    if len(B.DATASET) != 1:
        raise SystemExit("STOP: E11 in the launch: one dataset per process")
    ds = B.DATASET[0]
    fold_set = B.single_fold()
    fold_tag = B.fold_label()
    rep = B.REPEAT if B.REPEAT is not None else 0
    names = ["E11_c1_ra_ins", "E11_c1_ra_e9_ins"]
    with B.cell(names, ds, keep_going=False):
        data = B.load(ds)
        _, _, idx, _ = B.assignment()
        proto_tag = "" if B.PB.protocol() == "P0" else f"__{B.PB.protocol()}"   # As measurement_bench
        f_c1 = Path(arg["--c1"]) / f"C1_masked_max_ins__{ds}__{fold_tag}{proto_tag}__{B.METRIC_SET}.npz"
        f_ra = Path(arg["--ra"]) / f"R_A_cusum_max_ins__{ds}__{fold_tag}{proto_tag}__{B.METRIC_SET}.npz"
        f_e9 = Path(arg["--e9"]) / f"ridge_cost_on_work_top5__{ds}{proto_tag}__{B.METRIC_SET}.npz"
        comp, seeds = {}, set()
        for name, f, trained in (("C1_masked_max_ins", f_c1, True), ("R_A_cusum_max_ins", f_ra, True),
                                 ("ridge_cost_on_work_top5", f_e9, False)):
            if not f.is_file():
                raise SystemExit(f"STOP: component of E11 missing: {f}")
            info = json.loads(str(np.load(f)["info"]))
            if info.get("model") != name or info.get("sha256_assignment") != idx.sha:
                raise SystemExit(f"STOP: {f}: different model {info.get('model')} or assignment")
            if trained and (info.get("training_folds") != list(fold_set) or int(info.get("repetition", -1)) != rep):
                raise SystemExit(f"STOP: {f}: folds {info.get('training_folds')} repeat "
                                 f"{info.get('repetition')}, wanted {list(fold_set)} and {rep}")
            if not trained and not info.get("adapted_on_run"):
                raise SystemExit(f"STOP: {f}: E9 must be fitted on the run")
            if trained:
                seeds.add(str(info.get("seed")))
            comp[name] = (pool_tail_launch(read_scores_file(f, data), data), str(f), hashlib.sha256(f.read_bytes()).hexdigest())
        if len(seeds) != 1:
            raise SystemExit(f"STOP: the components have different seeds: {sorted(seeds)}")
        c1, ra, e9 = (comp[k][0] for k in ("C1_masked_max_ins", "R_A_cusum_max_ins", "ridge_cost_on_work_top5"))
        for name, parts in (("E11_c1_ra_ins", (c1, ra)), ("E11_c1_ra_e9_ins", (c1, ra, e9))):
            B.write(name, ds, {r: np.max([q[r] for q in parts], axis=0) for r in data},
                    scalar=f"{name}: maximum of the tails of the pool", calibration_pool_in_sample=False,
                    seed=next(iter(seeds)), repeat=rep,
                    components={k: v[1] for k, v in comp.items()},
                    components_sha256={k: v[2] for k, v in comp.items()},
                    tail="clean data of the pool; for the pool without its own fold (inner fold)")


def read_scores_file(f, data):
    """read_scores() from a path (in the launch the files live in the folders of the cells)."""
    z = np.load(f)
    out = {}
    for r, d in data.items():
        m = z["run"] == r
        w, s = z["window_id"][m], z["score"][m].astype(float)
        o = np.argsort(w)
        if not np.array_equal(w[o], B.windows(d)):     # On P1 the window_id of the __test
            raise SystemExit(f"{f.name} {r}: different windows")
        out[r] = s[o]
    return out


def main():
    sys.argv = B.options(sys.argv)          # --dataset, --fold, --repetition
    if B.is_launch(B.DATASET):
        launch_main(sys.argv[1:])
        sys.exit(0)
    names = []
    for ds in ("C1_sim", "C2_robot"):
        data = B.load(ds)
        ra, e9 = pool_tail(read_scores("R_A_cusum_max_ins", ds, data), data), pool_tail(read_scores("ridge_cost_on_work_top5", ds, data), data)
        for k in range(8):
            c1 = pool_tail(read_scores(f"C1_masked_max_ins{k}", ds, data), data)
            for name, parts in ((f"E11_c1_ra_ins{k}", (c1, ra)), (f"E11_c1_ra_e9_ins{k}", (c1, ra, e9))):
                B.write(name, ds, {r: np.max([q[r] for q in parts], axis=0) for r in data},
                        scalar=f"{name}: maximum of the tails of the pool", calibration_pool_in_sample=False)
                if name not in names:
                    names.append(name)
        print("written", ds, flush=True)


if __name__ == "__main__":
    main()
