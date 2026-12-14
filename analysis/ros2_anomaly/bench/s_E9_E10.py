"""E9 (cost given the load) and E10 (averaged Kolmogorov-Smirnov), written before the numbers.
Usage: OMP_NUM_THREADS=4 python -m ros2_anomaly.bench.s_E9_E10 [--dataset <ds,...>]
Attribution: E9 the Mahalanobis distance of the cost-given-work residual of every kept node (nodes without work or cost columns are not judged, NaN); E10 the exact contribution of the node to the mean, that is the sum of the KS distances of its series divided by the number of series. With BENCH_OUTPUT it writes elsewhere.
"""
import sys

import numpy as np
from sklearn.covariance import LedoitWolf

from ros2_anomaly.bench import measurement_bench as B

WORK = ("cb_count", "pub_count")
COST = ("cb_mean_us", "cb_p95_us", "cb_p99_us", "cb_std_us", "cb_max_us", "cpu_pct_mean", "cpu_pct_max",
        "vol_ctx_per_s", "invol_ctx_per_s")


def e9(r):
    z = r.z.astype(float)
    nodes = sorted(set(r.node))
    S, kept = [], []
    for n in nodes:
        iw = [i for i, (a, m) in enumerate(zip(r.node, r.metric)) if a == n and m in WORK]
        ic = [i for i, (a, m) in enumerate(zip(r.node, r.metric)) if a == n and m in COST]
        if not iw or not ic:
            continue
        kept.append(n)
        X = np.c_[np.ones(len(z)), z[:, iw]]
        Y = z[:, ic]
        Xr, Yr = X[1:r.n_ref], Y[1:r.n_ref]
        P = np.eye(X.shape[1])
        P[0, 0] = 0.0
        beta = np.linalg.solve(Xr.T @ Xr + 1.0 * P, Xr.T @ Yr)
        E = Y - X @ beta
        lw = LedoitWolf().fit(E[1:r.n_ref])
        Pr = np.linalg.pinv(lw.covariance_ + 1e-3 * np.eye(E.shape[1]))
        dE = E - lw.location_
        S.append(np.sqrt(np.maximum(np.einsum("ti,ij,tj->t", dE, Pr, dE), 0)))
    S = np.stack(S, axis=1)[r.idx]
    top = np.sort(S, axis=1)[:, ::-1]
    return top[:, 0], top[:, :5].mean(axis=1), (S, kept)


def e10(r, w):
    z = r.z.astype(float)
    R = np.sort(z[1:r.n_ref], axis=0)
    n = len(R)
    J = z.shape[1]
    out = np.zeros(len(r.idx))
    D = np.zeros((len(r.idx), J))                             # KS distance per series (attribution)
    for k, t in enumerate(r.idx):
        W = np.sort(z[max(1, t - w + 1):t + 1], axis=0)
        m = len(W)
        A = np.concatenate([R, W], axis=0)                    # evaluation points
        Fr = np.stack([np.searchsorted(R[:, j], A[:, j], side="right") for j in range(J)], axis=1) / n
        Fw = np.stack([np.searchsorted(W[:, j], A[:, j], side="right") for j in range(J)], axis=1) / m
        D[k] = np.abs(Fr - Fw).max(axis=0)
        out[k] = D[k].mean()
    return out, B.sum_per_node(r.node, D / J)


def main():
    sys.argv = B.options(sys.argv)
    names = ("ridge_cost_on_work_max", "ridge_cost_on_work_top5", "ks_test_last_18", "ks_test_last_60")
    for ds in B.DATASET:          # BENCH_DATASET or --dataset, by default C1_sim and C2_robot
        with B.cell(names, ds):   # launch: a row in bench_outcomes.jsonl even if it fails; historical datasets: nothing
            data = B.load(ds)
            p = {m: {} for m in names}
            nd = {m: {} for m in names}
            for name, r in data.items():
                p["ridge_cost_on_work_max"][name], p["ridge_cost_on_work_top5"][name], nd["ridge_cost_on_work_max"][name] = e9(r)
                nd["ridge_cost_on_work_top5"][name] = nd["ridge_cost_on_work_max"][name]
                p["ks_test_last_18"][name], nd["ks_test_last_18"][name] = e10(r, 18)
                p["ks_test_last_60"][name], nd["ks_test_last_60"][name] = e10(r, 60)
            # the `how` texts are written into the npz info: they stay as they are
            e9c = ("Mahalanobis Ledoit-Wolf of the cost-given-work residual of the node; NaN for the nodes without work "
                   "or cost columns")
            e10c = ("contribution of the node to the mean: sum of the KS distances of its series divided by the number of series "
                    "of the run (a node with many series weighs more)")
            how = {"ridge_cost_on_work_max": e9c, "ridge_cost_on_work_top5": e9c, "ks_test_last_18": e10c, "ks_test_last_60": e10c}
            ctl = {"ridge_cost_on_work_max": B.check_max(), "ridge_cost_on_work_top5": B.check_top5(),
                   "ks_test_last_18": B.check_sum(), "ks_test_last_60": B.check_sum()}
            for m, v in p.items():
                B.write(m, ds, v, scalar=f"{m}, family E9 and E10", calibration_pool_in_sample=False,
                        nodes=nd[m], attribution="node", how=how[m], check=ctl[m])
            print("written", ds, flush=True)
    B.measure(list(names))


if __name__ == "__main__":
    main()
