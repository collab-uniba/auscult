"""R6 of r_pretrained.py redone on the shared bench, only for the comparison of family C.

Same code (train_r6 and transformer_r6 imported unchanged), seed 0, trained pooled on the references of the pool; written with the name R6banco to keep it apart from the files of R6.
Usage: CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=6 python -m ros2_anomaly.bench.s_C_r6 [seeds...]
"""
import sys
import time

import torch

from ros2_anomaly.bench import r_pretrained as R
from ros2_anomaly.bench import s_C_common as C


def main():
    C.setup_gpu()
    # The seeds from the command line (without them: seed 0 only); in the launch with two seeds also the file
    # "R6banco_<var>_ins", the mean of the window scores of the seeds (C.write_metric_set)
    seeds = [int(s) for s in sys.argv[1:] if s.isdigit()] or [0]
    names, per_ds_seed = [], {}
    for seed in seeds:
        for ds in C.DATASET:
            data = C.B.load(ds)
            sn = C.no_node(ds, data)          # The target rule of B1
            # the same keys as the cache dicts of r_pretrained.z_run
            d = {k: {"z": r.z, "n_ref": r.n_ref, "idx": r.idx} for k, r in data.items()}
            t0 = time.time()
            m = R.train_r6([d[k] for k, r in data.items() if r.role == "calibration_pool"], seed=seed)
            t1 = time.time()
            p = {k: R.transformer_r6(m, v) for k, v in d.items()}
            C.write_log(f"TIMES R6banco {ds} seed {seed}: training {t1 - t0:.0f} s, scoring {time.time() - t1:.0f} s")
            names += C.write_all("R6banco", ds, p, seed, C.no_node_info(sn))
            per_ds_seed[(ds, seed)] = p
            del m
            torch.cuda.empty_cache()
    names += C.write_metric_set("R6banco", per_ds_seed, seeds)
    C.B.measure(names)


if __name__ == "__main__":
    main()
