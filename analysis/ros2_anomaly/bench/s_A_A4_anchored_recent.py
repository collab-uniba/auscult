"""A4: Chronos 2 anchored plus recent rows (family A).

Context of the scored row i = the whole reference (rows 1 .. n_ref - 1) followed by the last 3 rows before i (from n_ref on: right after the reference the context stays contiguous). Inside the reference the context is z[1:i], to have the residuals of the conformal normalization. Univariate, one step ahead. Scores: A4_max/top5 as R1 and R2 (|z - median| / max(q90 - q10, 1)); A4_A3 with the per-series conformal scale from the residuals of the reference (floor 1).
Usage: CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=6 HF_HUB_OFFLINE=1 python -m ros2_anomaly.bench.s_A_A4_anchored_recent
"""
import sys
import time

import numpy as np

from ros2_anomaly.bench import s_A_common as A

B = A.B
RECENT = 3


def contexts_a4(r, rows):
    Lc = r.n_ref - 1 + RECENT
    C = np.full((len(rows), r.z.shape[1], Lc), np.nan, np.float32)
    for k, i in enumerate(rows):
        if i < r.n_ref:
            v = r.z[1:i]
        else:
            v = np.concatenate([r.z[1:r.n_ref], r.z[max(r.n_ref, i - RECENT):i]])
        C[k, :, Lc - len(v):] = v.T
    return C


def main(dss):
    pipe = A.load_chronos()
    names = set()
    for ds in dss:
        data = B.load(ds)
        cache, sec = A.forecasts("chronos_a4", ds, A.chronos_uni, pipe, data, contexts_of=contexts_a4)
        A.write_log(f"A4 {ds}: forecasts {sec:.0f} s")
        t0 = time.time()
        var = {}
        for run, r in data.items():
            c = cache[run]
            for name, S in (("", A.p_interval(r, c)), ("A3_", A.p_conformal(r, c, 1.0))):
                for k, v in A.reduce_series(S).items():
                    var.setdefault(f"{name}{k}", {})[run] = v
        names |= set(A.write_variants("A4", ds, var, "Chronos 2 anchored to the reference plus 3 recent rows",
                                      forecast_seconds=sec))
        A.write_log(f"A4 {ds}: scores {time.time() - t0:.0f} s")
    A.measure_models(sorted(names), "A4")


if __name__ == "__main__":
    main(sys.argv[1:] or list(A.DATASET))
