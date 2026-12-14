"""E8: cross meter per boot. Every boot is judged with the threshold calibrated on the clean data of the other ten: catches, chance, false alarms. Usage:
OMP_NUM_THREADS=2 python -m ros2_anomaly.bench.s_E8_cross_meter output.csv file.npz [file.npz ...]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.bench import measurement_bench as B
from ros2_anomaly.evaluation import event_metrics as meter

# class names: parts of the CSV column names
CLASSES = ("Step", "Broken Correlation", "Slow Drift")


def evaluate_one(f, cache, boot_of):
    d, info = meter.read(f)
    ds = info["dataset"]
    if ds not in cache:
        cache[ds] = meter.manifest(ds)
    segs = [r for r in meter.segments(d, info, cache[ds]) if not r["base"]]
    ds_name = Path(ds).name
    for r in segs:
        r["boot"] = boot_of[ds_name][r["run"]]
    clean_segs = [r for r in segs if r["clean"].any()]
    v = np.concatenate([r["s"][r["clean"]] for r in clean_segs])
    k = float(np.quantile(np.log1p(np.maximum(v[np.isfinite(v)], 0)), meter.QUANTILE_K_CU))
    boots = sorted({r["boot"] for r in segs})
    out, run_rows = [], []
    for rule in meter.RULES:
        for point_value in meter.OPERATING_POINTS:
            # the keys catches_*, run_*, chance_* become CSV columns
            tot = dict(catches=0, chance=0.0, ep=0.0, ore=0.0, **{f"catches_{c}": 0 for c in CLASSES},
                       **{f"run_{c}": 0 for c in CLASSES}, **{f"chance_{c}": 0.0 for c in CLASSES})
            delays = []
            for a in boots:
                inside = [r for r in clean_segs if r["boot"] != a]
                th = meter.calibrate(inside, rule, k, point_value)
                lam = meter.false_alarms_per_hour(inside, rule, th, k) if np.isfinite(th) else 0.0
                lam = lam if np.isfinite(lam) else 0.0
                for r in [r for r in segs if r["boot"] == a]:
                    if r["clean"].any():
                        if np.isfinite(th):
                            st = meter.onsets(meter.alarms(r, rule, th, k), rule)
                            tot["ep"] += r["clean"][st].sum()
                        tot["ore"] += r["clean"].sum() * r["row_duration_s"] / 3600.0
                    p, x = meter.judge(r, rule, th, k)
                    c = 1 - np.exp(-lam * (r["b"] - r["a"] + meter.CATCH_TOLERANCE) / 3600.0)
                    tot["catches"] += p
                    tot["chance"] += c
                    tot[f"catches_{r['fault_class']}"] += p
                    tot[f"run_{r['fault_class']}"] += 1
                    tot[f"chance_{r['fault_class']}"] += c
                    if p:
                        delays.append(x)
                    run_rows.append(dict(model=info.get("model"), dataset=ds_name, rule=rule,
                                         point_value=point_value, run=r["run"], boot=a, role=r["role"],
                                         fault_class=r["fault_class"], type=r["type"], catch=p, delay_s=x))
            out.append(dict(model=info.get("model"), dataset=ds_name, rule=rule, point_value=point_value,
                            n_run=sum(tot[f"run_{c}"] for c in CLASSES), catches=tot["catches"],
                            chance=tot["chance"], beyond=tot["catches"] - tot["chance"],
                            crossed_false_alarms=tot["ep"] / tot["ore"] if tot["ore"] else np.nan, ore=tot["ore"],
                            median_delay_s=float(np.median(delays)) if delays else np.nan,
                            **{kk: vv for kk, vv in tot.items() if kk.startswith(("catches_", "run_", "chance_"))}))
    return out, run_rows


def main():
    boot_of = {ds: {n: r.boot for n, r in B.load(ds).items()} for ds in ("C1_sim", "C2_robot")}
    cache, cells, runs = {}, [], []
    for f in sys.argv[2:]:
        c, rr = evaluate_one(Path(f), cache, boot_of)
        cells += c
        runs += rr
    pd.DataFrame(cells).to_csv(sys.argv[1], index=False)
    pd.DataFrame(runs).to_csv(sys.argv[1].replace(".csv", "_run.csv"), index=False)


if __name__ == "__main__":
    main()
