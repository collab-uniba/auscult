"""Family B, per-run detail: which judged runs every model catches at the best admitted rule at one false episode per hour, and whether the node that gives the maximum at the first catch is the target (circularity check).

Admitted: false_alarms_val <= 2, catch_sham_val <= 0.2, pool out of sample. Among the admitted rules the one with the most catches wins, ties broken by fewer false_alarms_val and then the fastest. The threshold and the k of CU are recomputed as in metro.evaluate_cell (the same functions of the meter, not copied).

Usage: python -m ros2_anomaly.bench.s_B_detail gradient_boosted_trees B2_sintetici ...
"""
import sys

import numpy as np
import pandas as pd

from ros2_anomaly.bench import measurement_bench as B
from ros2_anomaly.evaluation import event_metrics as meter


def best_rule(d):
    a = d[(d.point_value == 1.0) & (d.false_alarms_val <= 2) & (d.catch_sham_val <= 0.2) & (~d.calibration_pool_in_sample)]
    if a.empty:
        return None
    return a.sort_values(["catches", "false_alarms_val", "median_delay_s"], ascending=[False, True, True]).iloc[0]


def detail(model):
    rows, cells = [], []
    for f in sorted(B.OUTPUT_DIR.glob(f"{model}__*.npz")):
        c, _ = meter.evaluate_cell(f, {})
        d = pd.DataFrame(c)
        best = best_rule(d)
        ds = f.stem.split("__")[1]
        if best is None:
            cells.append(dict(model=model, dataset=ds, rule=None))
            continue
        cells.append(dict(best))
        dd, info = meter.read(f)
        segs = meter.segments(dd, info, meter.manifest(info["dataset"]))
        pool = [r for r in segs if r["role"] == "calibration_pool"]
        v = np.concatenate([r["s"][r["clean"]] for r in pool])
        k = float(np.quantile(np.log1p(np.maximum(v[np.isfinite(v)], 0)), meter.QUANTILE_K_CU))
        theta = meter.calibrate(pool, best.rule, k, 1.0)
        top_f = B.TABLES_DIR / f"node_top_{model}_{ds}.csv"
        top = pd.read_csv(top_f) if top_f.exists() else None
        data = B.load(ds)
        for r in segs:
            if r["role"] != "judged":
                continue
            st = meter.onsets(meter.alarms(r, best.rule, theta, k), best.rule)
            inside = [i for i in st if r["t1"][i] > r["a"] and r["t0"][i] <= r["b"] + meter.CATCH_TOLERANCE]
            node = ""
            if inside and top is not None:
                w = int(round(r["t0"][inside[0]] / meter.WINDOW_S))
                q = top[(top.run == r["run"]) & (top.window_id == w)]
                node = q.node_top.iloc[0] if len(q) else ""
            target = "/" + data[r["run"]].target_name.lstrip("/")
            rows.append(dict(model=model, dataset=ds, rule=best.rule, run=r["run"].split("block")[1],
                             fault_class=r["fault_class"], catch=bool(inside),
                             delay_s=(r["t1"][inside[0]] - r["a"]) if inside else np.nan,
                             node_top=node, target_name=target, top_and_target=(node == target) if inside else None))
    return pd.DataFrame(cells), pd.DataFrame(rows)


def main():
    C, R = [], []
    for m in sys.argv[1:]:
        c, r = detail(m)
        C.append(c)
        R.append(r)
    C, R = pd.concat(C), pd.concat(R)
    pd.set_option("display.width", 250)
    cols = ["dataset", "model", "rule", "catches", "Step_catches", "catches_Broken Correlation", "catches_Slow Drift",
            "median_delay_s", "false_alarms_val", "catch_sham_val"]
    print(C[[c for c in cols if c in C]].round(2).to_string(index=False))
    print(R.to_string(index=False))
    name = "_".join(sys.argv[1:])[:100]
    C.to_csv(B.TABLES_DIR / f"admitted_best_{name}.csv", index=False)
    R.to_csv(B.TABLES_DIR / f"detail_per_run_{name}.csv", index=False)


if __name__ == "__main__":
    main()
