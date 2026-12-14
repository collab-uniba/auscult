"""Step J: the Broken Correlation variants measured on the relations, not on the single series.

Step I measured the maximum |z| of the window, which is blind to Broken Correlation by construction. Here the score is the one of theil_sen_pair_residual (robust residual of the fixed pairs inside the node, the real model of the package), on the same harness pipeline as step I (metric sets v1 and v2, __pre reference of P0, 18 validation runs, no test, sealed or reserved run).

Variants, written before the numbers:
  R0  theil_sen_pair_residual as it is (min_windows 12), aggregator "max" and "second_max" (second largest);
  R1  strong pairs only: |Spearman rho| >= 0.5 between y and x in the reference (Ide 2007, invariants);
  R2  score of every node divided by its 99th percentile in the reference (floor 1) before aggregating (GDN, Deng and Hooi 2021);
  R3  log1p also on the counts (cb_count, pub_count, take_count) and on the families of step I, before the normalizer: a ratio relation becomes a difference.

For every run: noise (median and q99 of the score in the clean out-of-sample windows) and catch (share of the fault windows above the maximum of the clean windows of the same run). The correlation runs are 5 (160/01, 160/02, 167/01, 167/02, 167/03); the other 13 give the noise.
Writes relations_per_run.csv. Usage:
  python -m ros2_anomaly.bench.j_relations
"""
import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ros2_anomaly.bench import i_input_variants as I
from ros2_anomaly.config import BENCH_DIR
from ros2_anomaly.detectors.broken_correlation.models.rel_residual import RelResidualModel
from ros2_anomaly.detectors.broken_correlation.normalize import RobustNormalizer

LOG_R3 = I.EXTENDED_LOG + I.COUNTS


def score(model, Z, per_node_q99=None, aggregator="max"):
    r = model._residuals_norm(Z)
    n = r.shape[0]
    if r.shape[1] == 0:
        return np.zeros(n), None
    nodes = np.full((n, len(model._nodes)), np.nan)
    for k in range(len(model._nodes)):
        sel = model._id_node == k
        if sel.any():
            b = r[:, sel]
            v = np.nanmax(np.where(np.isnan(b), -np.inf, b), axis=1)
            v[np.isnan(b).all(axis=1)] = np.nan
            nodes[:, k] = v
    if per_node_q99 is not None:
        nodes = nodes / per_node_q99
    out = np.zeros(n)
    for i in range(n):
        row = nodes[i][~np.isnan(nodes[i])]
        if row.size:
            out[i] = row.max() if aggregator == "max" or row.size == 1 else np.sort(row)[-2]
    return out, nodes


def strong_only(model, ZP, threshold=0.5):
    keep = []
    for j in range(model._cy.size):
        y, x = ZP[:, model._cy[j]], ZP[:, model._cx[j]]
        ok = np.isfinite(y) & np.isfinite(x)
        rho = spearmanr(y[ok], x[ok]).correlation if ok.sum() > 2 else 0.0
        keep.append(bool(np.isfinite(rho) and abs(rho) >= threshold))
    keep = np.asarray(keep, dtype=bool)
    for att in ("_id_node", "_cy", "_cx", "_a", "_b", "_scale"):
        setattr(model, att, getattr(model, att)[keep])
    return int(keep.sum())


def main():
    rows = []
    for ds, runs in I.RUN.items():
        for run in runs:
            if int(re.search(r"block(\d+)", run).group(1)) in I.FORBIDDEN:
                raise SystemExit(f"STOP: forbidden run {run}")
            for mset, allow in I.METRIC_SETS.items():
                P, T, a, b = I.matrices(ds, run, allow)
                t = np.arange(len(T)) * 10.0
                fault = (t >= a) & (t < b)
                clean = (t >= b) & (t >= len(P) * 10.0)
                meta = pd.DataFrame({"node_name": [c.split("::")[0] for c in P.columns],
                                     "metric": [I.metric_of(c) for c in P.columns]},
                                    index=P.columns)
                for logv in ("R0", "R3"):
                    pat = LOG_R3 if logv == "R3" else I.DEFAULT_LOG1P_PATTERNS
                    norm = RobustNormalizer(log1p_patterns=pat).fit(P)
                    ZP = np.asarray(norm.transform(P), dtype=float)
                    ZT = np.asarray(norm.transform(T), dtype=float)
                    for strong in (False, True):
                        m = RelResidualModel(min_windows=12)
                        m.fit(ZP, meta)
                        pairs = strong_only(m, ZP) if strong else int(m._cy.size)
                        _, nodes_p = score(m, ZP)
                        q99 = (np.maximum(np.nanpercentile(nodes_p, 99, axis=0), 1.0)
                               if nodes_p is not None else None)
                        for node_norm in (False, True):
                            for agg in ("max", "second_max"):
                                s, _ = score(m, ZT, q99 if node_norm else None, agg)
                                ceiling = s[clean].max() if clean.any() else np.nan
                                var = logv + ("+R1" if strong else "") + ("+R2" if node_norm else "")
                                rows.append({
                                    "dataset": ds, "run": run, "type": run.split("__")[-1],
                                    "e_corr": "corr" in run.split("__")[-1], "set": mset,
                                    "variant": var, "aggregator": agg, "pairs": pairs,
                                    "median_noise": float(np.median(s[clean])),
                                    "noise_q99": float(np.percentile(s[clean], 99)),
                                    "median_fault": float(np.median(s[fault])),
                                    "catch": float((s[fault] > ceiling).mean())})
    out = pd.DataFrame(rows)
    out.to_csv(BENCH_DIR / "relations_per_run.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 200):
        g = out[out["e_corr"]].pivot_table(index=["set", "aggregator", "variant"], columns="run",
                                      values="catch").round(2)
        g.columns = [c.split("block")[1][:20] for c in g.columns]
        print("== catch on the 5 correlation runs")
        print(g.to_string())
        r = out.groupby(["dataset", "set", "aggregator", "variant"]).agg(
            noise_q99=("noise_q99", "median"), pairs=("pairs", "median")).round(1)
        print("== noise (q99 of the clean data, median over the 9 runs) and pairs")
        print(r.unstack("dataset").to_string())


if __name__ == "__main__":
    main()
