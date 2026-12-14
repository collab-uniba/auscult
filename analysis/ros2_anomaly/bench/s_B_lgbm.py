"""B1: gradient-boosted trees per (node, window) on name-free features.

LightGBM is not in the venv and nothing gets installed: sklearn's HistGradientBoostingClassifier is used, which is the same histogram algorithm and treats NaN like LightGBM (the families absent in the node go to the learned branch).

Modest fixed hyperparameters, written before looking at the validation: 300 trees, step 0.05, 15 leaves per tree, at least 100 rows per leaf, L2 = 1, no early stopping, balanced class weights, seed 0. Row score: the logit; window score: the maximum over the nodes, written as odds = exp(logit).

Circularity check (a test): gradient_boosted_trees_without_io drops the 4 features of the io_write_kbs family, which in the data lights up mostly on the probes of the injector. Only under v1 (main): under v1_launch io_write_kbs is not there and gradient_boosted_trees_without_io would be identical to gradient_boosted_trees, so in the launch it is not computed.

Usage: OMP_NUM_THREADS=6 python -m ros2_anomaly.bench.s_B_lgbm [C1_sim C2_robot]
Attribution: the file also has the logit of every (node, window) as node score. With BENCH_OUTPUT it writes elsewhere (measurement_bench). The node score needs a retraining (CPU).
"""
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
# must precede the import of numpy and sklearn to take effect (as in the old script)
os.environ.setdefault("OMP_NUM_THREADS", "6")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

from ros2_anomaly.bench import measurement_bench as B  # noqa: E402
from ros2_anomaly.bench import s_B_common as S  # noqa: E402

HYPER = dict(learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=1.0,
             early_stopping=False, class_weight="balanced", random_state=0)


def train(X, y):
    return HistGradientBoostingClassifier(**HYPER).fit(X, y)


def score(m, X):
    return m.decision_function(X)


def without_io():
    return np.array([i for i, n in enumerate(S.FEATURE_NAMES) if not n.endswith("io_write_kbs")])


def main(dsets):
    times = []
    for ds in dsets:
        F = S.prepare(ds)
        for name, choose in (("gradient_boosted_trees", None), ("gradient_boosted_trees_without_io", without_io())):
            t0 = time.time()
            print(f"{name} {ds}", flush=True)
            s, m = S.cross_fit(F, train, score, choose=choose)
            B.write(name, ds, {k: S.odds(v) for k, v in s.items()}, scalar="odds del massimo logit sui nodi",
                    calibration_pool_in_sample=False, folds=S.FOLDS_PHRASE, hyperparameters=str(HYPER),
                    scheduler="sklearn HistGradientBoostingClassifier (lightgbm not in the venv)",
                    **S.attribution(list(s)))
            names = S.FEATURE_NAMES if choose is None else [S.FEATURE_NAMES[i] for i in choose]
            S.save_top_node(name, ds, list(s))
            imp = S.hgb_importance(m, names)
            imp.to_csv(B.TABLES_DIR / f"importance_{name}_{ds}.csv", header=["gain"])
            print(imp.head(10).round(3).to_string(), flush=True)
            times.append((name, ds, time.time() - t0))
    for t in times:
        print(f"TIME {t[0]} {t[1]} {t[2]:.0f} s")


def launch_main(dsets, seeds=()):
    """Launch datasets. One file per set of training folds (--fold; for the supervised models `--fold nested`, the 25 sets of the supervised trainings of the launch meter), seed of the trees from --seed (by default HYPER["random_state"] = 0), repeat from --repetition; every cell goes into bench_outcomes.jsonl, even when it fails.

    The seeds on the command line (s_B_lgbm tiago 0 1 ...) are the ensemble of the repeat: one tree model per seed on the same folds, then the mean of the row logits over the seeds, the maximum over the nodes and the odds; the file is one ("gradient_boosted_trees", seed "ins:0,1"), as "ins" of the networks."""
    seeds = list(seeds) or [B.SEED if B.SEED is not None else HYPER["random_state"]]
    seed = seeds[0] if len(seeds) == 1 else "ins:" + ",".join(map(str, seeds))
    hyper = dict(HYPER, random_state=seeds[0])

    def train_with(s):
        def train_seed(X, y):
            return HistGradientBoostingClassifier(**dict(HYPER, random_state=s)).fit(X, y)
        return train_seed

    fold_sets = B.fold_sets()
    if fold_sets == [None]:
        raise SystemExit("STOP: B1 is supervised: in the launch it needs --fold (for example --fold annidati)")
    name = "gradient_boosted_trees"                          # gradient_boosted_trees_without_io only under v1 (main)
    for ds in dsets:
        for T in fold_sets:
            B.set_folds(T)
            # Prepare inside the cell, so that an error of the features or of the labels writes the
            # failed row into bench_outcomes.jsonl and closes the MLflow run as FAILED
            with B.cell(name, ds, seed=seed, supervised=True):
                t0 = time.time()
                print(f"{name} {ds} {B.fold_label()}", flush=True)
                F = S.prepare(ds)
                rows, imp = [], []
                for sm in seeds:
                    s, m = S.cross_fit_launch(F, train_with(sm), score)
                    rows.append({k: S.ROW_NODES[k] for k in s})
                    imp.append(S.hgb_importance(m, S.FEATURE_NAMES))
                if len(seeds) > 1:          # ensemble of the seeds: mean of the row logits, then the maximum over the nodes
                    for k in s:
                        M = np.mean([x[k][0] for x in rows], axis=0)
                        nodes = rows[0][k][1]
                        S.ROW_NODES[k] = (M, nodes)
                        S.TOP_NODE[k] = np.array(nodes)[M.argmax(axis=1)]
                        s[k] = M.max(axis=1)
                B.write(name, ds, {k: S.odds(v) for k, v in s.items()}, scalar="odds del massimo logit sui nodi"
                        + ("" if len(seeds) == 1 else f" (media dei logit di riga sui semi {seeds})"),
                        seed=seed, supervised=True, calibration_pool_in_sample=False,
                        folds=S.LAUNCH_PHRASE, hyperparameters=str(hyper if len(seeds) == 1 else dict(HYPER, random_state=seeds)),
                        scheduler="sklearn HistGradientBoostingClassifier (lightgbm not in the venv)",
                        labels_without_node=S.no_node_summary(ds), **S.attribution(list(s)))
                (imp[0] if len(imp) == 1 else pd.concat(imp, axis=1).mean(axis=1)).to_csv(
                    B.TABLES_DIR / f"importance_{name}_{ds}_{B.fold_label()}.csv", header=["gain"])
                print(f"TIME {name} {ds} {B.fold_label()} {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    sys.argv = B.options(sys.argv)          # --dataset, --fold, --seed, --repetition
    B.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    seeds = [int(x) for x in sys.argv[1:] if x.isdigit()]       # The seeds of the ensemble
    dsets = [x for x in sys.argv[1:] if not x.isdigit()] or list(B.DATASET)
    if B.is_launch(dsets):
        launch_main(dsets, seeds)
    else:
        main(dsets)
