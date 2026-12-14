"""Step P: honest meter and persistence (written before the numbers).

Models on P0 per run (maximum |z|, per-node maha, theil_sen_pair_residual strong pairs; v1), first and last window dropped, judgement only after the prefix. Thresholds calibrated on the training boots at 1 and 6 false episodes per hour; rules S, K23, CU; outcome on the validation runs.

Usage: python -m ros2_anomaly.bench.p_persistence
"""
import json

import numpy as np
import pandas as pd

from ros2_anomaly.bench import i_input_variants as I
from ros2_anomaly.bench import j_relations as J
from ros2_anomaly.bench import o_pool as O
from ros2_anomaly.config import BENCH_DIR
from ros2_anomaly.detectors.broken_correlation.normalize import RobustNormalizer

OPERATING_POINTS = (1.0, 6.0)
MARGIN_AFTER = 60.0
CATCH_TOLERANCE = 30.0


def run_scores(ds, run):
    P, T, a, b = I.matrices(ds, run, I.METRIC_SETS["v1"])
    Pf = P.iloc[1:]                              # first window out of the reference
    norm = RobustNormalizer().fit(Pf)
    zp = pd.DataFrame(np.asarray(norm.transform(Pf), dtype=float), columns=P.columns).clip(-O.CLIP, O.CLIP)
    zt = pd.DataFrame(np.asarray(norm.transform(T), dtype=float), columns=P.columns).clip(-O.CLIP, O.CLIP)
    n = len(T)
    t = np.arange(n) * 10.0
    judged = (t >= len(P) * 10.0)
    judged[0] = judged[-1] = False
    idx = np.where(judged)[0]
    s = {"max_z": np.nanmax(np.abs(zt.to_numpy()), axis=1),
         "maha": O.Maha().fit(zp).score(zt),
         "rel_strong": J.score(O.rel(zp), zt.fillna(0.0).to_numpy())[0]}
    tt = t[idx]
    clean = (tt < a) | (tt >= b + MARGIN_AFTER)
    return {k: v[idx] for k, v in s.items()}, tt, clean, a, b


def alarms(x, rule, theta, k=None):
    if rule == "S":
        return x > theta
    if rule == "K23":
        above = (x > theta).astype(int)
        c = np.convolve(above, np.ones(3, int))[:len(x)]
        return c >= 2
    s, out = 0.0, np.zeros(len(x), bool)
    for i, v in enumerate(np.log1p(np.maximum(x, 0))):
        s = max(0.0, s + v - k)
        out[i] = s > theta
    return out


def episodes(al):
    return np.where(al & ~np.r_[False, al[:-1]])[0]


def false_alarms_per_hour(runs, mod, rule, theta, k):
    ep = hours = 0.0
    for r in runs:
        x, tt, cl, a, b = r["s"][mod], r["t"], r["clean"], r["a"], r["b"]  # noqa: F841
        st = episodes(alarms(x, rule, theta, k))
        ep += cl[st].sum()
        hours += cl.sum() * 10.0 / 3600.0
    return ep / hours


def calibrate(runs, mod, rule, k, point_value):
    if rule == "CU":
        cand = np.unique(np.r_[0.0, np.geomspace(0.01, 1e4, 400)])
    else:
        cand = np.unique(np.concatenate([r["s"][mod] for r in runs]))
    lo, hi = 0, len(cand) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if false_alarms_per_hour(runs, mod, rule, cand[mid], k) <= point_value:
            hi = mid
        else:
            lo = mid + 1
    return cand[lo]


def main():
    rows = []
    for ds in ("C1_sim", "C2_robot"):
        folds = json.loads((I.DATASETS_DIR / ds / "folds.json").read_text())
        all_runs = [r for rs in folds.values() for r in rs]
        data = {}
        for r in all_runs:
            bl = O.block_of(r)
            if bl in O.TRAINING[ds] | O.VALIDATION[ds]:
                if bl in I.FORBIDDEN:
                    raise SystemExit(f"STOP: {r}")
                s, tt, cl, a, b = run_scores(ds, r)
                data[r] = {"s": s, "t": tt, "clean": cl, "a": a, "b": b,
                           "role": "add" if bl in O.TRAINING[ds] else "val"}
        train = [v for v in data.values() if v["role"] == "add"]
        val = {r: v for r, v in data.items() if v["role"] == "val"}
        print(f"{ds}: {len(train)} training runs, {len(val)} validation runs", flush=True)
        for mod in ("max_z", "maha", "rel_strong"):
            k = float(np.quantile(np.log1p(np.maximum(np.concatenate(
                [r["s"][mod][r["clean"]] for r in train]), 0)), 0.9))
            for rule in ("S", "K23", "CU"):
                for point_value in OPERATING_POINTS:
                    theta = calibrate(train, mod, rule, k, point_value)
                    f_train = false_alarms_per_hour(train, mod, rule, theta, k)
                    f_val = false_alarms_per_hour(list(val.values()), mod, rule, theta, k)
                    for r, v in val.items():
                        al = alarms(v["s"][mod], rule, theta, k)
                        st = episodes(al)
                        inside = [i for i in st if v["a"] <= v["t"][i] <= v["b"] + CATCH_TOLERANCE]
                        rows.append({"dataset": ds, "model": mod, "rule": rule, "point_value": point_value,
                                     "run": r, "catch": bool(inside),
                                     "delay_s": (v["t"][inside[0]] - v["a"]) if inside else np.nan,
                                     "false_alarms_add": f_train, "false_alarms_val": f_val})
    out = pd.DataFrame(rows)
    out.to_csv(BENCH_DIR / "persistence_per_run.csv", index=False)
    g = out.groupby(["dataset", "model", "point_value", "rule"]).agg(
        catches=("catch", "sum"), median_delay_s=("delay_s", "median"),
        false_alarms_add=("false_alarms_add", "first"), false_alarms_val=("false_alarms_val", "first")).round(2)
    pd.set_option("display.width", 200)
    print(g.to_string())
    print(out.pivot_table(index=["dataset", "run"], columns=["model", "rule", "point_value"], values="catch",
                          aggfunc="first").astype(int).to_string())


if __name__ == "__main__":
    main()
