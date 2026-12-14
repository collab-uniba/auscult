"""E5: mixture procedure of Xie and Siegmund (2013) over the columns, written before the numbers.
Usage: OMP_NUM_THREADS=8 python -m ros2_anomaly.bench.s_E5_mixture [--dataset <ds,...>]
Attribution: at the start k of the maximum the window is the sum over the series of log(1 - p0 + p0 exp(U2/2)); the contribution of a series is its term minus log(1 - p0) (zero at rest, never negative), the node score is the sum of the contributions of its series. With BENCH_OUTPUT it writes elsewhere.
"""
import sys

import numpy as np

from ros2_anomaly.bench import measurement_bench as B

KMAX = 90


def standardize(r):
    z = r.z.astype(float)
    ref = z[1:r.n_ref]
    sd = np.maximum(ref.std(axis=0), 0.25)
    a, b = ref[1:] - ref[1:].mean(0), ref[:-1] - ref[:-1].mean(0)
    den = np.sqrt((a * a).sum(0) * (b * b).sum(0))
    rho = np.clip(np.where(den > 0, (a * b).sum(0) / np.where(den > 0, den, 1), 0.0), 0.0, 0.8)
    x = z / (sd * np.sqrt((1 + rho) / (1 - rho)))[None]
    x[0] = 0.0
    return x


def mixture(r, p0):
    x = standardize(r)
    S = np.cumsum(x, axis=0)
    out = np.zeros(len(r.idx))
    C = np.zeros((len(r.idx), x.shape[1]))           # contributions per series at the k of the maximum (attribution)
    l1p, lp = np.log1p(-p0), np.log(p0)
    for i, t in enumerate(r.idx):
        k = np.arange(max(1, t - KMAX), t)
        U2 = np.minimum((S[t][None] - S[k]) ** 2 / (t - k)[:, None], 400.0)
        # log(1 - p0 + p0 exp(U2/2)) = logaddexp(log(1-p0), log p0 + U2/2)
        terms = np.logaddexp(l1p, lp + U2 / 2)
        tot = terms.sum(axis=1)
        out[i] = tot.max()
        C[i] = terms[np.argmax(tot)] - l1p
    M, names = B.sum_per_node(r.node, C)
    return out, (M, names), B.check_sum(x.shape[1] * l1p)


def main():
    sys.argv = B.options(sys.argv)
    models = {"xie_siegmund_mixture_p0_0001": 0.001, "xie_siegmund_mixture_p0_001": 0.01}
    for ds in B.DATASET:          # BENCH_DATASET or --dataset, by default C1_sim and C2_robot
        with B.cell(list(models), ds):
            data = B.load(ds)
            for m, p0 in models.items():
                res = {n: mixture(r, p0) for n, r in data.items()}
                # the scalar and `how` texts are written into the npz info: they stay as they are
                B.write(m, ds, {n: v[0] for n, v in res.items()},
                        scalar=f"{m}: mixture of Xie and Siegmund, p0={p0}, start up to {KMAX} windows before",
                        calibration_pool_in_sample=False, nodes={n: v[1] for n, v in res.items()}, attribution="node",
                        how="sum over the series of the node of the contributions log(1 - p0 + p0 exp(U2/2)) - log(1 - p0) "
                            "at the start k of the maximum",
                        check={n: v[2] for n, v in res.items()})
            print("written", ds, flush=True)
    B.measure(list(models))


if __name__ == "__main__":
    main()
