"""D3: Theil-Sen slope over 30 windows divided by the dispersion of the slopes of the reference.

For every cpu series (and in the cpumem variant also memory) the rolling and causal slope over 30 windows of the z, divided by the MAD of the 30-window slopes in the reference of the same series (with the family floor, see s_D_common). Cpu: only the positive part; memory: absolute value. Window score: the maximum over the series. No parameter calibrated on the pool: everything comes from the reference of the run. The scalar goes to the meter with the rules S, K23, K36, CU.

Usage: python -m ros2_anomaly.bench.s_D_theil_sen [--dataset <ds,...>]   (launch datasets: fitted on the run, no --fold)
"""
import os
import sys
import time

# must precede the import of numpy to take effect (as in the old script)
os.environ.setdefault("OMP_NUM_THREADS", "6")
import numpy as np  # noqa: E402

from ros2_anomaly.bench import measurement_bench as B  # noqa: E402
from ros2_anomaly.bench import s_D_common as D  # noqa: E402


def score(r, variant):
    idx, side = D.choose_series(r, variant)
    scale, l_ref = D.slope_scale(r, idx)
    S = D.rolling_theil_sen(r.z[:, idx].astype(float), length=D.L, start=1)[r.idx]
    S = np.where(side[None, :] == 1, np.maximum(S, 0.0), np.abs(S)) / scale[None, :]
    return np.nan_to_num(S, nan=0.0).max(axis=1), len(idx), l_ref


def main():
    models = []
    for variant in ("cpu", "cpumem"):
        name = f"D3_theilsen_{variant}"
        models.append(name)
        for ds in D.DATASET:
            t0 = time.time()
            data = B.load(ds)
            out, info = {}, {}
            for n, r in data.items():
                out[n], ns, l_ref = score(r, variant)
                info[n] = (ns, l_ref)
            B.write(name, ds, out, scalar="max_series_theil_sen_slope_30_over_ref_mad",
                    variant=variant, window=D.L)
            print(f"{name} {ds}: {len(out)} runs, series {min(v[0] for v in info.values())}-"
                  f"{max(v[0] for v in info.values())}, L_ref min {min(v[1] for v in info.values())}, "
                  f"{time.time() - t0:.0f} s", flush=True)
    v = D.summary(models, B.TABLES_DIR / "s_D_theil_sen_summary.csv")
    print(v.round(3).to_string(index=False))


def main_launch():
    """Launch datasets. D3 does not use the pool (scale from the reference of the run): fitted on the run, one file per variant and dataset, without --fold. Same score as main()."""
    if B.REQUESTED_FOLDS:
        raise SystemExit("STOP: D3 is fitted on the run: no --fold")
    for ds in B.DATASET:
        names = [f"D3_theilsen_{v}" for v in ("cpu", "cpumem")]
        with B.cell(names, ds, keep_going=False):
            data = B.load(ds)
            for variant, name in zip(("cpu", "cpumem"), names):
                t0 = time.time()
                out = {n: score(r, variant)[0] for n, r in data.items()}
                B.write(name, ds, out, scalar="max_series_theil_sen_slope_30_over_ref_mad",
                        variant=variant, window=D.L)
                print(f"{name} {ds}: {len(out)} runs, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    sys.argv = B.options(sys.argv)          # --dataset
    if B.is_launch(B.DATASET):
        main_launch()
    else:
        main()
