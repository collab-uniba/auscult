"""Step Q: variance CUSUM on the residual of the strong and stable pairs (written before the numbers). Same meter as step P.

Usage: python -m ros2_anomaly.bench.q_rel_cusum [--dataset <ds,...>]   (launch datasets: fitted on the run, no --fold)
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ros2_anomaly.bench import i_input_variants as I
from ros2_anomaly.bench import o_pool as O
from ros2_anomaly.bench import p_persistence as Pp
from ros2_anomaly.config import BENCH_DIR
from ros2_anomaly.detectors.broken_correlation.models.rel_residual import RelResidualModel
from ros2_anomaly.detectors.broken_correlation.normalize import RobustNormalizer

K = 1.0


def rho(y, x):
    ok = np.isfinite(y) & np.isfinite(x)
    if ok.sum() < 6 or np.ptp(y[ok]) == 0 or np.ptp(x[ok]) == 0:
        return 0.0
    r = spearmanr(y[ok], x[ok]).correlation
    return float(r) if np.isfinite(r) else 0.0


def score(ds, run):
    P, T, a, b = I.matrices(ds, run, I.METRIC_SETS["v1"])
    Pf = P.iloc[1:]
    norm = RobustNormalizer().fit(Pf)
    zp = np.clip(np.asarray(norm.transform(Pf), dtype=float), -O.CLIP, O.CLIP)
    zt = np.clip(np.asarray(norm.transform(T), dtype=float), -O.CLIP, O.CLIP)
    meta = pd.DataFrame({"node_name": [c.split("::")[0] for c in P.columns],
                         "metric": [I.metric_of(c) for c in P.columns]}, index=P.columns)
    m = RelResidualModel(min_windows=12)
    m.fit(np.nan_to_num(zp), meta)
    h = len(zp) // 2
    keep = []
    for j in range(m._cy.size):
        y, x = zp[:, m._cy[j]], zp[:, m._cx[j]]
        r1, r2 = rho(y[:h], x[:h]), rho(y[h:], x[h:])
        if abs(r1) >= 0.8 and abs(r2) >= 0.8:
            keep.append((min(abs(r1), abs(r2)), j))
    per_node = {}
    for f, j in sorted(keep, reverse=True):
        n = m._id_node[j]
        if len(per_node.setdefault(n, [])) < 5:
            per_node[n].append(j)
    sel = np.array(sorted(j for js in per_node.values() for j in js), dtype=int)
    n = len(T)
    t = np.arange(n) * 10.0
    judged = t >= len(P) * 10.0
    judged[0] = judged[-1] = False
    idx = np.where(judged)[0]
    if sel.size == 0:
        s = np.zeros(idx.size)
    else:
        for att in ("_id_node", "_cy", "_cx", "_a", "_b", "_scale"):
            setattr(m, att, getattr(m, att)[sel])
        r = np.nan_to_num(m._residuals_norm(np.nan_to_num(zt))[idx])
        st = np.zeros(r.shape[1])
        s = np.zeros(idx.size)
        for i in range(idx.size):
            st = np.maximum(0.0, st + r[i] ** 2 - 1.0 - K)
            s[i] = st.max()
    tt = t[idx]
    return s, tt, (tt < a) | (tt >= b + Pp.MARGIN_AFTER), a, b, int(sel.size)


def main():
    rows = []
    for ds in ("C1_sim", "C2_robot"):
        folds = json.loads((I.DATASETS_DIR / ds / "folds.json").read_text())
        data = {}
        for r in [r for rs in folds.values() for r in rs]:
            bl = O.block_of(r)
            if bl in O.TRAINING[ds] | O.VALIDATION[ds]:
                if bl in I.FORBIDDEN:
                    raise SystemExit(f"STOP: {r}")
                s, tt, cl, a, b, nc = score(ds, r)
                data[r] = {"s": {"cusum_strong_pair_residual": s}, "t": tt, "clean": cl, "a": a, "b": b, "pairs": nc,
                           "role": "add" if bl in O.TRAINING[ds] else "val"}
        train = [v for v in data.values() if v["role"] == "add"]
        val = {r: v for r, v in data.items() if v["role"] == "val"}
        print(ds, "pairs per run, median", np.median([v["pairs"] for v in data.values()]), flush=True)
        for point_value in Pp.OPERATING_POINTS:
            theta = Pp.calibrate(train, "cusum_strong_pair_residual", "S", None, point_value)
            f_val = Pp.false_alarms_per_hour(list(val.values()), "cusum_strong_pair_residual", "S", theta, None)
            for r, v in val.items():
                st = Pp.episodes(Pp.alarms(v["s"]["cusum_strong_pair_residual"], "S", theta))
                inside = [i for i in st if v["a"] <= v["t"][i] <= v["b"] + Pp.CATCH_TOLERANCE]
                rows.append({"dataset": ds, "point_value": point_value, "run": r, "catch": bool(inside),
                             "delay_s": (v["t"][inside[0]] - v["a"]) if inside else np.nan, "false_alarms_val": f_val})
    out = pd.DataFrame(rows)
    out["fault_class"] = out.run.map(lambda r: "BC" if "corr" in r.split("__")[-1] else
                                ("SD" if "creep" in r.split("__")[-1] else "Step"))
    out.to_csv(BENCH_DIR / "rel_cusum_per_run.csv", index=False)
    print(out.groupby(["dataset", "point_value", "fault_class"]).agg(catches=("catch", "sum"), n=("run", "count"),
          delay=("delay_s", "median"), false_alarms_val=("false_alarms_val", "first")).round(2).to_string())


def launch_score(r):
    """score() on the z of the bench of a launch dataset. Declared differences from the historical step: held-out P0 reference (windows 1..n_ref-1 of the z of the bench) instead of the whole __pre without the first window; rows r.idx (from the reference to the last one, excluded). Pairs, choice of the strong and stable ones (|Spearman| >= 0.8 in both halves, at most 5 per node) and CUSUM with k = 1 as above."""
    zp = np.asarray(r.z[1:r.n_ref], dtype=float)
    zt = np.asarray(r.z, dtype=float)
    meta = pd.DataFrame({"node_name": [c.split("::")[0] for c in r.columns],
                         "metric": [I.metric_of(c) for c in r.columns]}, index=list(r.columns))
    m = RelResidualModel(min_windows=12)
    m.fit(np.nan_to_num(zp), meta)
    h = len(zp) // 2
    keep = []
    for j in range(m._cy.size):
        y, x = zp[:, m._cy[j]], zp[:, m._cx[j]]
        r1, r2 = rho(y[:h], x[:h]), rho(y[h:], x[h:])
        if abs(r1) >= 0.8 and abs(r2) >= 0.8:
            keep.append((min(abs(r1), abs(r2)), j))
    per_node = {}
    for f, j in sorted(keep, reverse=True):
        n = m._id_node[j]
        if len(per_node.setdefault(n, [])) < 5:
            per_node[n].append(j)
    sel = np.array(sorted(j for js in per_node.values() for j in js), dtype=int)
    s = np.zeros(len(r.idx))
    if sel.size:
        for att in ("_id_node", "_cy", "_cx", "_a", "_b", "_scale"):
            setattr(m, att, getattr(m, att)[sel])
        res = np.nan_to_num(m._residuals_norm(np.nan_to_num(zt))[r.idx])
        st = np.zeros(res.shape[1])
        for i in range(len(r.idx)):
            st = np.maximum(0.0, st + res[i] ** 2 - 1.0 - K)
            s[i] = st.max()
    return s, int(sel.size)


def main_launch():
    """Launch datasets, fitted on the run (no --fold), deterministic."""
    from ros2_anomaly.bench import measurement_bench as B
    if B.REQUESTED_FOLDS:
        raise SystemExit("STOP: cusum_strong_pair_residual is fitted on the run: no --fold")
    for ds in B.DATASET:
        with B.cell(["cusum_strong_pair_residual"], ds, keep_going=False):
            data = B.load(ds)
            out, nc = {}, []
            for n, r in data.items():
                out[n], c = launch_score(r)
                nc.append(c)
            print(ds, "pairs per run, median", np.median(nc), flush=True)
            # the scalar text and the info values are written into the npz info
            B.write("cusum_strong_pair_residual", ds, out, scalar="cusum_strong_pair_residual: maximum over the strong and stable pairs of the CUSUM of the "
                    "variance of the residual, k = 1", reference="P0 held out (z of the bench)", k=K)


if __name__ == "__main__":
    from ros2_anomaly.bench import measurement_bench as _B
    sys.argv = _B.options(sys.argv)          # --dataset
    if _B.is_launch(_B.DATASET):
        main_launch()
        sys.exit(0)
    main()
