"""D2: ramp GLR on the same residual as D1.

On the residual e(t) = z(t) - b_f (t - t_c), for every series
    D(t) = max over n in [4, 150] of N(n)^2 / (2 sum_{m=1..n} m^2),  N(n) = sum_{s=t-n+1..t} e(s) (s - t + n),
the GLR of a ramp starting at tau = t - n with known level (zero, the reference). tau goes from 1 up (the first window of __test is out of the reference too), so the ramp can start inside the reference. Cpu one-sided (N > 0, otherwise D = 0), memory two-sided. Window score: the maximum over the series. Two writes:
- without reset, the scalar for the rules S, K23, K36, CU;
- "_G": for every threshold of the grid, when the series fires its origin moves to the window of the firing (tau >= origin), so the next ramp is searched only in the new data; rule G in the meter.

Usage: python -m ros2_anomaly.bench.s_D_glr [--dataset <ds,...>] [--fold <folds>]   (launch datasets: --fold is required)
"""
import os
import sys
import time

# must precede the import of numpy to take effect (as in the old script)
os.environ.setdefault("OMP_NUM_THREADS", "6")
import numpy as np  # noqa: E402

from ros2_anomaly.bench import measurement_bench as B  # noqa: E402
from ros2_anomaly.bench import s_D_common as D  # noqa: E402

N_MIN, N_MAX = 4, 150
THRESHOLDS = np.geomspace(0.1, 1e7, 71)


def glr(r, e_all, side, thresholds=None, per_series=False):
    """e_all: residual on all the rows of __test (the history is needed); score on the rows r.idx.
    With per_series the alarms are rows x G x series (only for the diagnosis)."""
    T, S = e_all.shape
    t_ = np.arange(T, dtype=float)
    E = np.vstack([np.zeros(S), np.cumsum(e_all, axis=0)])           # E[i] = sum of the rows < i
    A = np.vstack([np.zeros(S), np.cumsum(e_all * t_[:, None], axis=0)])
    n = np.arange(N_MIN, N_MAX + 1)
    den = 2.0 * n * (n + 1) * (2 * n + 1) / 6.0
    two = side == 0
    rows = r.idx
    scal = np.zeros(len(rows))
    if thresholds is not None:
        G = len(thresholds)
        origin = np.ones((G, S), int)
        al = np.zeros((len(rows), G, S) if per_series else (len(rows), G), bool)
    for q, t in enumerate(rows):
        tau = t - n                                                     # start of the ramp
        ok = tau >= 1
        nn, tt, dd = n[ok], tau[ok], den[ok]
        if len(nn) == 0:
            continue
        # sum over s in (tau, t] of e(s) (s - tau) = (A[t+1] - A[tau+1]) - tau (E[t+1] - E[tau+1])
        num = (A[t + 1][None, :] - A[tt + 1]) - tt[:, None] * (E[t + 1][None, :] - E[tt + 1])
        num = np.where(two[None, :], num, np.maximum(num, 0.0))
        val = num ** 2 / dd[:, None]                                    # (valid n, series)
        scal[q] = val.max()
        if thresholds is None:
            continue
        # running maximum over n: with origin o only the n <= t - o count
        pm = np.maximum.accumulate(val, axis=0)
        lim = np.minimum(t - origin, nn[-1]) - N_MIN                    # index into pm, < 0 if none
        lim_c = np.clip(lim, 0, len(nn) - 1)
        Dg = np.where(lim >= 0, pm[lim_c, np.arange(S)[None, :]], 0.0)
        sc = Dg > thresholds[:, None]
        al[q] = sc if per_series else sc.any(axis=1)
        origin[sc] = t
    return scal, (al if thresholds is not None else None)


def main(launch=False):
    models = []
    for ds in D.DATASET:
        data = B.load(ds)
        slopes = D.calibration_pool_slopes(data)
        b_all = D.natural_drift(slopes)
        for variant in ("cpu", "cpumem"):
            t0 = time.time()
            name = f"D2_glr_{variant}"
            sc, al = {}, {}
            for nr, r in data.items():
                b = b_all if r.role != "calibration_pool" else D.natural_drift(slopes, D.excluded_key(r))
                idx, side = D.choose_series(r, variant)
                e = D.residual(r, idx, b)
                sc[nr], al[nr] = glr(r, e, side, THRESHOLDS)
            # info keys of the npz
            par = dict(variant=variant, n_min=N_MIN, n_max=N_MAX, b_f=("pool, leaves out the fold (inner fold)" if launch
                                                                 else "pool, leaves out the boot"))
            B.write(name, ds, sc, scalar="max_series_glr_ramp_residual_drift", **par)
            D.write_grid(name + "_G", ds, sc, al, THRESHOLDS, scalar="max_series_glr_ramp_zeroed", **par)
            if ds == D.DATASET[0]:
                models += [name, name + "_G"]
            print(f"{name} {ds}: {time.time() - t0:.0f} s", flush=True)
    if launch:                   # In the launch the launch meter measures
        return
    v = D.summary(models, B.TABLES_DIR / "s_D_glr_summary.csv")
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
                with B.cell([f"D2_glr_{v}{g}" for v in ("cpu", "cpumem") for g in ("", "_G")], ds, keep_going=False):
                    main(launch=True)
    finally:
        D.DATASET = previous


if __name__ == "__main__":
    sys.argv = B.options(sys.argv)          # --dataset, --fold
    if B.is_launch(B.DATASET):
        main_launch()
    else:
        main()
