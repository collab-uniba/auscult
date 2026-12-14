"""D1: CUSUM on the excess slope with respect to the natural drift per family (M4), and the EWMA variant.

Residual e(t) = z(t) - b_f (t - t_c) (s_D_common). From the end of the reference:
- CUSUM: C(t) = max(0, C(t-1) + e(t) - k), k = 0.25; for the memory also the low side C-(t) = max(0, C-(t-1) - e(t) - k) and the statistic is the larger of the two;
- EWMA: E(t) = (1 - lambda) E(t-1) + lambda e(t), lambda = 0.05; cpu the positive part, memory |E|.
Window score: the maximum over the series. Two writes for every statistic:
- without reset, the scalar for the rules S, K23, K36, CU of the meter;
- with the reset, "_G": for every threshold h of the grid the statistic of every series goes back to zero when it exceeds h, and the window is in alarm if at least one series fires; the meter uses rule G.
b_f comes from the pool (leaving out the boot of the pool run; on a launch dataset its fold), the rest from the reference of the run.

Usage: python -m ros2_anomaly.bench.s_D_cusum [--dataset <ds,...>] [--fold <folds>]   (launch datasets: --fold is required)
"""
import os
import sys
import time

# must precede the import of numpy to take effect (as in the old script)
os.environ.setdefault("OMP_NUM_THREADS", "6")
import numpy as np  # noqa: E402

from ros2_anomaly.bench import measurement_bench as B  # noqa: E402
from ros2_anomaly.bench import s_D_common as D  # noqa: E402

K = 0.25
LAMBDA = 0.05
THRESHOLDS = {"cusum": np.geomspace(0.1, 1e5, 61), "ewma": np.geomspace(0.01, 100.0, 61)}


def statistic(e, side, method, thresholds=None, per_series=False):
    """e: (rows to score, series). Returns the scalar without reset and, if thresholds, the alarms (with per_series, rows x G x series: which series fire; only for the diagnosis)."""
    T, S = e.shape
    two = side == 0
    up = np.zeros(S)
    down = np.zeros(S)
    scal = np.zeros(T)
    if thresholds is not None:
        G = len(thresholds)
        up_g = np.zeros((G, S))
        down_g = np.zeros((G, S))
        al = np.zeros((T, G), bool)
        if per_series:
            al = np.zeros((T, G, S), bool)
    for t in range(T):
        x = e[t]
        if method == "cusum":
            up = np.maximum(0.0, up + x - K)
            down = np.where(two, np.maximum(0.0, down - x - K), 0.0)
            v = np.maximum(up, down)
        else:
            up = (1 - LAMBDA) * up + LAMBDA * x
            v = np.where(two, np.abs(up), np.maximum(up, 0.0))
        scal[t] = v.max() if S else 0.0
        if thresholds is None:
            continue
        if method == "cusum":
            up_g = np.maximum(0.0, up_g + x[None, :] - K)
            down_g = np.where(two[None, :], np.maximum(0.0, down_g - x[None, :] - K), 0.0)
            v_g = np.maximum(up_g, down_g)
        else:
            up_g = (1 - LAMBDA) * up_g + LAMBDA * x[None, :]
            v_g = np.where(two[None, :], np.abs(up_g), np.maximum(up_g, 0.0))
        sc = v_g > thresholds[:, None]
        al[t] = sc if per_series else sc.any(axis=1)
        up_g[sc] = 0.0
        down_g[sc] = 0.0
    return scal, (al if thresholds is not None else None)


def main(launch=False):
    models = []
    for ds in D.DATASET:
        data = B.load(ds)
        slopes = D.calibration_pool_slopes(data)
        b_all = D.natural_drift(slopes)
        print(f"{ds} b_f (all boots): " + ", ".join(f"{f} {v:+.4f}" for f, v in sorted(b_all.items())))
        for f in sorted(b_all):
            v = np.concatenate([np.array(x) for (a, ff), x in slopes.items() if ff == f])
            q = np.quantile(v, [0.1, 0.25, 0.75, 0.9])
            print(f"   {f}: {len(v)} slopes, q10 {q[0]:+.4f} q25 {q[1]:+.4f} q75 {q[2]:+.4f} q90 {q[3]:+.4f}")
        for method in ("cusum", "ewma"):
            for variant in ("cpu", "cpumem"):
                t0 = time.time()
                name = f"D1_{method}_{variant}"
                sc, sg, al = {}, {}, {}
                for n, r in data.items():
                    b = b_all if r.role != "calibration_pool" else D.natural_drift(slopes, D.excluded_key(r))
                    idx, side = D.choose_series(r, variant)
                    e = D.residual(r, idx, b)[r.idx]
                    sc[n], al[n] = statistic(e, side, method, THRESHOLDS[method])
                    sg[n] = sc[n]
                # info keys of the npz
                par = dict(variant=variant, k=K if method == "cusum" else None,
                           lam=LAMBDA if method == "ewma" else None, b_f=("pool, leaves out the fold (inner fold)" if launch
                                                                 else "pool, leaves out the boot"))
                B.write(name, ds, sc, scalar=f"max_series_{method}_drift_residual", **par)
                D.write_grid(name + "_G", ds, sg, al, THRESHOLDS[method],
                             scalar=f"max_series_{method}_zeroed_drift_residual", **par)
                if ds == D.DATASET[0]:
                    models += [name, name + "_G"]
                print(f"{name} {ds}: {time.time() - t0:.0f} s", flush=True)
    if launch:                   # In the launch the launch meter measures
        return
    v = D.summary(models, B.TABLES_DIR / "s_D_cusum_summary.csv")
    print(v.round(3).to_string(index=False))


def main_launch():
    """Launch datasets. Trained, not supervised: the natural drift b_f comes from the pool (training folds, --fold, also `rings`), the pool is out of sample by inner fold (the fold, D.excluded_key); deterministic, one file per model and set of folds, written by write_grid."""
    if not B.REQUESTED_FOLDS:
        raise SystemExit("STOP: family D uses the pool for the natural drift: --fold (also anelli)")
    previous = D.DATASET
    try:
        for ds in B.DATASET:
            for t in B.fold_sets():
                B.set_folds(t)
                D.DATASET = (ds,)
                with B.cell([f"D1_{m}_{v}{g}" for m in ("cusum", "ewma") for v in ("cpu", "cpumem") for g in ("", "_G")], ds, keep_going=False):
                    main(launch=True)
    finally:
        D.DATASET = previous


if __name__ == "__main__":
    sys.argv = B.options(sys.argv)          # --dataset, --fold
    if B.is_launch(B.DATASET):
        main_launch()
    else:
        main()
