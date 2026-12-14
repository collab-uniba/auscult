"""E2 and E3, written before the numbers.

E2: means at several scales against the frozen reference (windowed_mean_test_all_scales w in 1, 6, 30, 60; windowed_mean_test_long_scales w in 30, 60).
E3: normalized mean of five simple per-node detectors (max |z|, Ledoit-Wolf Mahalanobis, HBOS, AR(1) residual, share out of range), normalized per node with median and MAD on the reference; score_ensemble_mean_of_five_max and score_ensemble_mean_of_five_top5. All deterministic.
Usage: OMP_NUM_THREADS=8 python -m ros2_anomaly.bench.s_E23_new_simple_models [--dataset <ds,...>]
Attribution: every file also has the node score; E2 the maximum over the series and over the scales of the series of the node, E3 the normalized mean of the node. With BENCH_OUTPUT it writes elsewhere (measurement_bench).
"""
import sys

import numpy as np
from sklearn.covariance import LedoitWolf

from ros2_anomaly.bench import measurement_bench as B


def e2(r, scales):
    z = r.z.astype(float)
    ref = z[1:r.n_ref]
    sd = np.maximum(ref.std(axis=0), 0.25)
    a, b = ref[1:] - ref[1:].mean(0), ref[:-1] - ref[:-1].mean(0)
    den = np.sqrt((a * a).sum(0) * (b * b).sum(0))
    rho = np.clip(np.where(den > 0, (a * b).sum(0) / np.where(den > 0, den, 1), 0.0), 0.0, 0.8)
    f = np.sqrt((1 + rho) / (1 - rho)) * sd
    zz = z.copy()
    zz[0] = 0.0
    C = np.cumsum(zz, axis=0)
    out = np.zeros(len(r.idx))
    U = np.zeros((len(r.idx), z.shape[1]))          # per series, maximum over the scales (attribution)
    for w in scales:
        lo = np.maximum(1, r.idx - w + 1)
        n = (r.idx - lo + 1).astype(float)
        m = (C[r.idx] - C[lo - 1]) / n[:, None]
        u = np.abs(m) * np.sqrt(n)[:, None] / f[None]
        out = np.maximum(out, u.max(axis=1))
        U = np.maximum(U, u)
    return out, B.nodes_from_series(r.node, U)


def ref_normalize(v, nr):
    """v (T,) values of the detector; normalizes with median and MAD on the windows 2..nr-1."""
    ref = v[2:nr]
    med = np.median(ref)
    mad = np.median(np.abs(ref - med))
    return (v - med) / (1.4826 * mad + 0.1)


def e3_node(z, nr):
    """z (T, k) columns of one node. Returns the mean of the five normalized v, (T,)."""
    T, k = z.shape
    ref = z[1:nr]
    d1 = np.abs(z).max(axis=1)
    lw = LedoitWolf().fit(ref)
    P = np.linalg.pinv(lw.covariance_ + 1e-3 * np.eye(k))
    dz = z - lw.location_
    d2 = np.sqrt(np.maximum(np.einsum("ti,ij,tj->t", dz, P, dz), 0))
    lo, hi = ref.min(0), ref.max(0)
    span = np.where(hi - lo > 0, hi - lo, 0.5)
    a0, a1 = lo - 0.1 * span, hi + 0.1 * span
    d3 = np.zeros(T)
    for j in range(k):
        cnt, ed = np.histogram(ref[:, j], bins=10, range=(a0[j], a1[j]))
        h = cnt / max(cnt.max(), 1)
        pos = np.clip(np.searchsorted(ed, z[:, j], side="right") - 1, 0, 9)
        inside = (z[:, j] >= a0[j]) & (z[:, j] <= a1[j])
        d3 += -np.log(np.where(inside, np.maximum(h[pos], 1e-3), 1e-3))
    x0, x1 = ref[:-1], ref[1:]
    vx = ((x0 - x0.mean(0)) ** 2).sum(0)
    phi = np.where(vx > 0, ((x0 - x0.mean(0)) * (x1 - x1.mean(0))).sum(0) / np.where(vx > 0, vx, 1), 0.0)
    c = x1.mean(0) - phi * x0.mean(0)
    res_ref = x1 - (c + phi * x0)
    sres = np.maximum(res_ref.std(0), 0.25)
    prev = np.vstack([z[:1], z[:-1]])
    d4 = (np.abs(z - (c + phi * prev)) / sres).max(axis=1)
    d5 = ((z < lo) | (z > hi)).mean(axis=1)
    return np.mean([ref_normalize(d, nr) for d in (d1, d2, d3, d4, d5)], axis=0)


def e3(r):
    z = r.z.astype(float)
    nodes = sorted(set(r.node))
    node = np.array(r.node)
    S = np.stack([e3_node(z[:, node == n], r.n_ref) for n in nodes], axis=1)[r.idx]
    top = np.sort(S, axis=1)[:, ::-1]
    return top[:, 0], top[:, :5].mean(axis=1), (S, nodes)


def main():
    sys.argv = B.options(sys.argv)
    for ds in B.DATASET:          # BENCH_DATASET or --dataset, by default C1_sim and C2_robot
        with B.cell(["windowed_mean_test_all_scales", "windowed_mean_test_long_scales", "score_ensemble_mean_of_five_max", "score_ensemble_mean_of_five_top5"], ds):
            data = B.load(ds)
            p = {k: {} for k in ("windowed_mean_test_all_scales", "windowed_mean_test_long_scales", "score_ensemble_mean_of_five_max", "score_ensemble_mean_of_five_top5")}
            nd = {k: {} for k in p}
            for name, r in data.items():
                p["windowed_mean_test_all_scales"][name], nd["windowed_mean_test_all_scales"][name] = e2(r, (1, 6, 30, 60))
                p["windowed_mean_test_long_scales"][name], nd["windowed_mean_test_long_scales"][name] = e2(r, (30, 60))
                p["score_ensemble_mean_of_five_max"][name], p["score_ensemble_mean_of_five_top5"][name], nd["score_ensemble_mean_of_five_max"][name] = e3(r)
                nd["score_ensemble_mean_of_five_top5"][name] = nd["score_ensemble_mean_of_five_max"][name]
            # the `how` texts are written into the npz info: they stay as they are
            how = {"windowed_mean_test_all_scales": "maximum over the series of the node and over the scales of the standardised mean |m| sqrt(n) / f",
                   "score_ensemble_mean_of_five_max": "normalised mean of the five detectors of the node (e3_node)"}
            how["windowed_mean_test_long_scales"], how["score_ensemble_mean_of_five_top5"] = how["windowed_mean_test_all_scales"], how["score_ensemble_mean_of_five_max"]
            ctl = {"windowed_mean_test_all_scales": B.check_max(empty=0.0), "windowed_mean_test_long_scales": B.check_max(empty=0.0),
                   "score_ensemble_mean_of_five_max": B.check_max(), "score_ensemble_mean_of_five_top5": B.check_top5()}
            for m, v in p.items():
                B.write(m, ds, v, scalar=f"{m}, family E2 and E3", calibration_pool_in_sample=False,
                        nodes=nd[m], attribution="node", how=how[m], check=ctl[m])
            print("written", ds, flush=True)
    B.measure(["windowed_mean_test_all_scales", "windowed_mean_test_long_scales", "score_ensemble_mean_of_five_max", "score_ensemble_mean_of_five_top5"])


if __name__ == "__main__":
    main()
