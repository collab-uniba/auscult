"""Step O: pooled training with per-run normalization.

Location and scale on the prefix of the run (P0), shape of normality (per-node covariances, theil_sen_pair_residual pairs) per run or pooled over the prefixes of the training boots. Evaluation on the 18 validation runs without the last window.

Usage: python -m ros2_anomaly.bench.o_pool [--dataset <ds,...>] [--fold <folds>]   (launch datasets: --fold is required)
"""
import json
import re
import sys

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from ros2_anomaly.bench import i_input_variants as I
from ros2_anomaly.bench import j_relations as J
from ros2_anomaly.config import BENCH_DIR
from ros2_anomaly.detectors.broken_correlation.models.rel_residual import RelResidualModel
from ros2_anomaly.detectors.broken_correlation.normalize import RobustNormalizer

TRAINING = {"C1_sim": {122, 124, 125, 127, 152, 153, 154, 159},
            "C2_robot": {143, 144, 145, 146, 156, 157, 161, 170}}
VALIDATION = {"C1_sim": {120, 126, 160}, "C2_robot": {147, 151, 167}}
CLIP = 50.0


def block_of(r):
    return int(re.search(r"block(\d+)", r).group(1))


def zeta(ds, run, allow):
    P, T, a, b = I.matrices(ds, run, allow)
    norm = RobustNormalizer().fit(P)
    zp = pd.DataFrame(np.asarray(norm.transform(P), dtype=float), columns=P.columns)
    zt = pd.DataFrame(np.asarray(norm.transform(T), dtype=float), columns=P.columns)
    return zp.clip(-CLIP, CLIP), zt.clip(-CLIP, CLIP), a, b, len(P)


class Maha:
    def fit(self, Z):
        self.nodes = {}
        for n, cols in pd.Series(Z.columns, index=Z.columns).groupby(lambda c: c.split("::")[0]):
            cols = list(cols)
            X = Z[cols].fillna(0.0).to_numpy()
            if X.shape[0] < 10 or len(cols) < 1:
                continue
            lw = LedoitWolf().fit(X)
            self.nodes[n] = (cols, lw.location_, lw.precision_)
        return self

    def score(self, Z, per_node=False):
        """Maximum over the nodes (and zero) of the Mahalanobis distance per column. per_node: also returns the matrix (rows, nodes) of the d of every node and the names (attribution); the window does not change."""
        out = np.zeros(len(Z))
        D = []
        for n, (cols, mu, prec) in self.nodes.items():
            X = Z.reindex(columns=cols).fillna(0.0).to_numpy() - mu
            d = np.einsum("ij,jk,ik->i", X, prec, X) / len(cols)
            out = np.maximum(out, d)
            D.append(d)
        if per_node:
            M = np.stack(D, axis=1) if D else np.zeros((len(Z), 0))
            return out, M, list(self.nodes)
        return out


def rel(Z):
    meta = pd.DataFrame({"node_name": [c.split("::")[0] for c in Z.columns],
                         "metric": [I.metric_of(c) for c in Z.columns]}, index=Z.columns)
    m = RelResidualModel(min_windows=12)
    X = Z.fillna(0.0).to_numpy()
    m.fit(X, meta)
    J.strong_only(m, X)
    return m


def main():
    rows = []
    for ds in ("C1_sim", "C2_robot"):
        folds = json.loads((I.DATASETS_DIR / ds / "folds.json").read_text())
        all_runs = [r for rs in folds.values() for r in rs]
        for r in all_runs:
            if block_of(r) in I.FORBIDDEN and block_of(r) in TRAINING[ds] | VALIDATION[ds]:
                raise SystemExit(f"STOP: {r}")
        train = [r for r in all_runs if block_of(r) in TRAINING[ds]]
        judge = [r for r in I.RUN[ds] if block_of(r) in VALIDATION[ds]]
        for mset, allow in I.METRIC_SETS.items():
            pool = pd.concat([zeta(ds, r, allow)[0] for r in train], ignore_index=True)
            # columns seen in at least half of the training prefixes
            pool = pool.loc[:, pool.notna().mean() >= 0.5]
            print(f"{ds} {mset}: pool {pool.shape[0]} windows x {pool.shape[1]} series from {len(train)} runs",
                  flush=True)
            maha_pool = Maha().fit(pool)
            rel_pool = rel(pool)
            for run in judge:
                zp, zt, a, b, n_pre = zeta(ds, run, allow)
                t = np.arange(len(zt)) * 10.0
                keep = np.ones(len(zt), bool)
                keep[-1] = False
                fault = (t >= a) & (t < b) & keep
                clean = (t >= b) & (t >= n_pre * 10.0) & keep
                m_run, r_run = Maha().fit(zp), rel(zp)
                zt_pool = zt.reindex(columns=pool.columns)
                scores = {
                    ("maha", "per_run"): m_run.score(zt),
                    ("maha", "pool"): maha_pool.score(zt_pool),
                    ("rel_strong", "per_run"): J.score(r_run, zt.fillna(0.0).to_numpy())[0],
                    ("rel_strong", "pool"): J.score(rel_pool, zt_pool.fillna(0.0).to_numpy())[0],
                }
                for (mod, mode), s in scores.items():
                    ceiling = s[clean].max()
                    rows.append({"dataset": ds, "run": run, "set": mset, "model": mod, "mode": mode,
                                 "noise_q99": float(np.percentile(s[clean], 99)),
                                 "catch": float((s[fault] > ceiling).mean())})
    out = pd.DataFrame(rows)
    out.to_csv(BENCH_DIR / "pool_per_run.csv", index=False)
    g = out.groupby(["dataset", "model", "set", "mode"]).agg(
        noise_q99=("noise_q99", "median"), mean_catch=("catch", "mean"),
        catches=("catch", lambda x: int((x > 0).sum()))).round(3)
    print(g.to_string())
    per = out.pivot_table(index=["dataset", "model", "set", "run"], columns="mode", values="catch")
    print(per.round(2).to_string())


def main_launch():
    """Maha and rel_strong with the pooled shape of normality, on the launch datasets. Trained, not supervised (--fold, also rings), deterministic. Location and scale per run: the z of the bench (RobustNormalizer on the held-out P0 reference, windows 1..n_ref-1, clipped at 50; the historical step normalized on the whole __pre). Shape: per-node covariances (Maha) and strong theil_sen_pair_residual pairs (rel) on the reference windows of the pool runs, columns seen in at least half of the pool windows, as in main(). Pool out of sample by inner fold: a pool run is scored with the shape estimated without its fold. Score on the rows r.idx; node matrix as for the simple models (r_pretrained.simple_models)."""
    from ros2_anomaly.bench import measurement_bench as B
    if not B.REQUESTED_FOLDS:
        raise SystemExit("STOP: the pooled variants are trained on the calibration pool: --fold (also anelli)")
    names = ["mahalanobis_node_pooled_shape", "theil_sen_strong_pairs_pooled"]
    for ds in B.DATASET:
        shapes = {}

        def shape_of(folds, data, training_pool_runs):
            k = frozenset(folds)
            if k not in shapes:
                runs = [n for n in training_pool_runs if data[n].fold in k]
                pool = pd.concat([pd.DataFrame(data[n].z[1:data[n].n_ref].astype(float), columns=data[n].columns)
                                  for n in runs], ignore_index=True)
                pool = pool.loc[:, pool.notna().mean() >= 0.5]
                shapes[k] = (list(pool.columns), Maha().fit(pool), rel(pool), len(runs), pool.shape)
            return shapes[k]
        for tf in B.fold_sets():
            B.set_folds(tf)
            with B.cell(names, ds, keep_going=False):
                data = B.load(ds)
                # the runs with the calibration_pool role are the clean runs of the training folds: the models learn from them here, and out of sample the meter calibrates its threshold on the same runs
                training_pool_runs = [n for n, r in data.items() if r.role == "calibration_pool"]
                s = {m: {} for m in names}
                nd = {m: {} for m in names}
                for n, r in data.items():
                    fo = set(tf) - {r.fold} if r.role == "calibration_pool" else set(tf)
                    cols, mm, rr, _, _ = shape_of(fo, data, training_pool_runs)
                    zt = pd.DataFrame(r.z[r.idx].astype(float), columns=r.columns).reindex(columns=cols)
                    v, Mm, nm = mm.score(zt, per_node=True)
                    s["mahalanobis_node_pooled_shape"][n], nd["mahalanobis_node_pooled_shape"][n] = v, (Mm, nm)
                    v, Mr = J.score(rr, zt.fillna(0.0).to_numpy())
                    s["theil_sen_strong_pairs_pooled"][n] = v
                    nd["theil_sen_strong_pairs_pooled"][n] = (Mr, list(rr._nodes)) if Mr is not None else (np.zeros((len(v), 0)), [])
                cols, _, _, nr, pool_shape = shape_of(set(tf), data, training_pool_runs)
                print(f"{ds} fold {tf}: pool {pool_shape} from {nr} runs, {len(cols)} columns", flush=True)
                # the `how` texts and the info values below are written into the npz info
                how = {"mahalanobis_node_pooled_shape": ("Mahalanobis Ledoit-Wolf of the node (pooled shape) divided by the number of its "
                                       "columns", B.check_max(f=lambda x: np.maximum(x, 0.0), empty=0.0)),
                       "theil_sen_strong_pairs_pooled": ("maximum normalised residual of the strong pairs of the node (pooled "
                                            "pairs); NaN for the nodes without strong pairs", B.check_max(empty=0.0))}
                for m in names:
                    B.write(m, ds, s[m], scalar=m, family="pooled shape of normality (o_pool.py)",
                            shape="pooled on the reference windows of the pool; location and scale per run",
                            calibration_pool_out_of_sample="per inner fold: shape without the fold of the run",
                            nodes=nd[m], attribution="node", how=how[m][0], check=how[m][1])


if __name__ == "__main__":
    from ros2_anomaly.bench import measurement_bench as _B
    sys.argv = _B.options(sys.argv)          # --dataset, --fold
    if _B.is_launch(_B.DATASET):
        main_launch()
        sys.exit(0)
    main()
