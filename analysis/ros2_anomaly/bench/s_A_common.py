"""Shared parts of family A (pre-trained models).

The forecasts of the models are computed once per run on all the rows from the second on (reference included) and kept in CACHE_A: A1, A2, A3 and A4 are then downstream steps on the same forecasts.
The bench (measurement_bench) is not touched: here only reads, writing with B.write and measuring with the meter.
The cache folder comes from bench_paths.a_folder: for the historical C1_sim and C2_robot under v1 it stays <historical A cache>/<name>/<ds> (config.BENCH_FORECAST_CACHE_DIR), otherwise the key carries root, manifest, P0 meta, metric set and its column list; outside v1 every file carries its columns, which go through check_columns and must be those of the run.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.bench import measurement_bench as B
from ros2_anomaly.config import BENCH_DIR

CACHE_A = B.PB.HISTORICAL_A_CACHE          # the historical root; the real folders come from a_folder
DATASET = ("C1_sim", "C2_robot")
L_MAX = 64
# the 21 levels Chronos 2 is trained on: no interpolation
QL = [0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85,
      0.9, 0.95, 0.99]
I_MED, I_10, I_90 = QL.index(0.5), QL.index(0.1), QL.index(0.9)
LOG = BENCH_DIR / "s_A.log"


def write_log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a") as h:
        h.write(line + "\n")


def gpu(limit_gb=20.0):
    """GPU 1 only (CUDA_VISIBLE_DEVICES=1 from outside), at most 20 GB."""
    import os
    import torch
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise SystemExit("STOP: CUDA_VISIBLE_DEVICES=1 is required")
    tot = torch.cuda.get_device_properties(0).total_memory / 2**30
    torch.cuda.set_per_process_memory_fraction(min(1.0, limit_gb / tot), 0)
    return torch


def forecast_rows(r):
    """The rows for which the one-step forecast is asked: from row 2 (context z[1:2]) to the last scored one."""
    return np.arange(2, int(r.idx.max()) + 1)


def sliding_context(r, i):
    """One-step context of row i: as R1 on the scored rows (the last L rows), inside the reference the rows from 1 to i-1 (the first window stays out, as from the reference)."""
    L = min(L_MAX, r.n_ref - 1)
    return max(1, i - L), i


def reduce_series(S):
    S = np.nan_to_num(np.asarray(S, float), nan=0.0, posinf=1e6)
    k = min(5, S.shape[1])
    top = -np.sort(-S, axis=1)[:, :k]
    return {"max": S.max(axis=1), "top5": top.mean(axis=1)}


def series_to_nodes(r, S):
    """Attribution: node score = maximum of the series of the node, on the same S as reduce_series (NaN to 0, +inf to 1e6). With reduce_series "max" the window is the maximum over the nodes; with "top5" the window is the mean of the 5 highest SERIES, which may sit in fewer than 5 nodes: no numerical check."""
    return B.nodes_from_series(r.node, np.nan_to_num(np.asarray(S, float), nan=0.0, posinf=1e6))


# keyword arguments of B.write per variant; the `how` texts are written into the npz info and stay as they are
SERIES_ATTR = {"max": dict(attribution="node", how="maximum of the score of the series of the node",
                           check=B.check_max()),
               "top5": dict(attribution="node", how="maximum of the score of the series of the node; the window is "
                                                    "the mean of the 5 highest series, not of the 5 nodes",
                            check=None)}


def per_node(r):
    """{node: column indices}, in order of appearance."""
    out = {}
    for j, n in enumerate(r.node):
        out.setdefault(n, []).append(j)
    return {n: np.array(v) for n, v in out.items()}


def a_folder(name, ds):
    return B.PB.a_folder(name, B.DATASETS_DIR, ds, B.METRIC_SET, B.I.ALL_METRIC_SETS[B.METRIC_SET])


def is_historical(ds):
    return B.key(ds) == ds


def save_cache(name, ds, run, columns=None, **arr):
    """Outside the historical cache the file carries the columns of the run (mandatory), checked."""
    d = a_folder(name, ds)
    d.mkdir(parents=True, exist_ok=True)
    if not is_historical(ds):
        if columns is None:
            raise SystemExit(f"STOP: cache {name} {ds} {run} without columns outside v1")
        # "columns" is the key of the array in the npz cache file
        arr["columns"] = np.array(B.I.check_columns(B.METRIC_SET, list(columns), f"cache {name} {run}"), dtype=str)
    np.savez(d / f"{run}.npz", **arr)


def read_cache(name, ds, run, columns=None):
    """None if missing. Outside the historical cache: columns of the file checked and equal to those of the run."""
    f = a_folder(name, ds) / f"{run}.npz"
    if not f.exists():
        return None
    with np.load(f) as h:
        out = {k: h[k] for k in h.files}
    if not is_historical(ds):
        if "columns" not in out:
            raise SystemExit(f"STOP: {f} without columns: it is not known which metric set it was made with")
        c = [str(x) for x in out.pop("columns")]
        B.I.check_columns(B.METRIC_SET, c, str(f))
        if columns is not None and c != list(columns):
            raise SystemExit(f"STOP: {f}: columns different from those of the run")
    return out


# ---------------------------------------------------------------- measure and summary
def measure_files(files, output):
    """meter.evaluate_cell on loose files (also those of pretrained_npz), table in `output`."""
    from ros2_anomaly.evaluation import event_metrics as meter
    cells, rows, cache = [], [], {}
    for f in files:
        c, rr = meter.evaluate_cell(Path(f), cache)
        cells += c
        rows += rr
    d = pd.DataFrame(cells)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(output, index=False)
    pd.DataFrame(rows).to_csv(str(output).replace(".csv", "_per_run.csv"), index=False)
    return d


def best_admissible(d, point_value=1.0):
    """Per (dataset, model) the admitted rule (false_alarms_val <= 2, sham catch <= 0.2, pool out of sample) with the most catches; ties broken by fewer false alarms on the validation, then smaller delay."""
    v = d[(d.point_value == point_value)].copy()
    v["admitted"] = (v.false_alarms_val <= 2) & (v.catch_sham_val.fillna(1) <= 0.2) & (~v.calibration_pool_in_sample)
    out = []
    for (ds, m), g in v.groupby(["dataset", "model"]):
        a = g[g.admitted].sort_values(["catches", "false_alarms_val", "median_delay_s"], ascending=[False, True, True])
        row = (a.iloc[0] if len(a) else g.sort_values("catches", ascending=False).iloc[0]).to_dict()
        row["admitted"] = bool(len(a))
        out.append(row)
    cols = ["dataset", "model", "admitted", "rule", "catches", "Step_catches", "run_Step",
            "catches_Broken Correlation", "run_Broken Correlation", "catches_Slow Drift", "run_Slow Drift",
            "median_delay_s", "false_alarms_val", "catch_sham_val", "calibration_pool_false_alarms"]
    return pd.DataFrame(out)[cols]


def measure_models(models, label):
    files = [f for f in sorted(B.OUTPUT_DIR.glob("*.npz")) if f.name.split("__")[0] in models]
    d = measure_files(files, BENCH_DIR / "meter_new_models" / f"meter_{label}.csv")
    m = best_admissible(d)
    pd.set_option("display.width", 250)
    write_log(f"measure {label}\n" + m.round(2).to_string(index=False))
    m.to_csv(BENCH_DIR / "meter_new_models" / f"best_{label}.csv", index=False)
    return d, m


# ---------------------------------------------------------------- Chronos 2, one-step forecasts
def load_chronos():
    import os
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    torch = gpu()
    # TF32: twice as fast on the shared GPU, mean deviation 2e-4 on the quantiles in z units
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    from chronos import Chronos2Pipeline
    return Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cuda")


def sliding_contexts(r, rows):
    """(rows, series, L) with NaN on the left where the context is shorter (inside the reference)."""
    L = min(L_MAX, r.n_ref - 1)
    C = np.full((len(rows), r.z.shape[1], L), np.nan, np.float32)
    for k, i in enumerate(rows):
        s, e = sliding_context(r, i)
        C[k, :, L - (e - s):] = r.z[s:e].T
    return C


def chunks_per_group(groups, batch):
    """Intervals [a, b) of at most `batch` rows that do not split a group (contiguous groups)."""
    changes = np.r_[0, np.flatnonzero(np.diff(groups)) + 1, len(groups)]
    out, a = [], 0
    for c in changes[1:]:
        if c - a > batch and a < c:
            # closes the chunk before the group that would overflow it
            prev = changes[changes < c]
            b = int(prev[prev > a].max()) if (prev > a).any() else c
            out.append((a, b))
            a = b
    if a < len(groups):
        out.append((a, len(groups)))
    return out


def chronos_direct(pipe, ctx, groups, batch=1024):
    """The model without the loader of the pipeline (which on a busy CPU costs more than the GPU): ctx (N, Lc) with NaN where missing, groups (N,) contiguous. Output (N, 21), the first forecast step."""
    import torch
    out = np.zeros((len(ctx), len(QL)), np.float32)
    for a, b in chunks_per_group(np.asarray(groups), batch):
        c = torch.from_numpy(np.ascontiguousarray(ctx[a:b])).to("cuda", torch.float32)
        g = torch.from_numpy(np.asarray(groups[a:b], np.int64)).to("cuda")
        with torch.no_grad():
            q = pipe.model(context=c, group_ids=g, num_output_patches=1).quantile_preds
        out[a:b] = q[:, :, 0].float().cpu().numpy()
    return out


def chronos_uni(pipe, r, contexts, batch=1024):
    """Univariate: every series is an item. contexts (rows, series, Lc). Output (rows, series, 21)."""
    nr, ns, Lc = contexts.shape
    q = chronos_direct(pipe, contexts.reshape(nr * ns, Lc), np.arange(nr * ns), batch)
    return q.reshape(nr, ns, len(QL))


def chronos_multi(pipe, r, contexts, batch=1024):
    """Multivariate per node: the metrics of a node are the variates of one item (group attention, cross_learning off: the group is the node at the given row). Output (rows, series, 21)."""
    nr, ns, Lc = contexts.shape
    nodes = per_node(r)
    order = np.concatenate(list(nodes.values()))
    gid = np.concatenate([np.full(len(v), k) for k, v in enumerate(nodes.values())])
    ctx = contexts[:, order].reshape(nr * ns, Lc)
    groups = (np.arange(nr)[:, None] * len(nodes) + gid[None, :]).reshape(-1)
    q = chronos_direct(pipe, ctx, groups, batch).reshape(nr, ns, len(QL))
    out = np.empty_like(q)
    out[:, order] = q
    return out


def forecasts(name, ds, function, pipe, data, contexts_of=sliding_contexts, **kw):
    """Computes (or rereads) for every run the one-step forecasts on forecast_rows; {run: (rows, q)}."""
    out, t0, new = {}, time.time(), 0
    for run, r in data.items():
        c = read_cache(name, ds, run, r.columns)
        if c is None:
            rows = forecast_rows(r)
            q = function(pipe, r, contexts_of(r, rows), **kw)
            save_cache(name, ds, run, r.columns, rows=rows, q=q.astype(np.float32))
            c = {"rows": rows, "q": q}
            new += 1
        out[run] = c
    write_log(f"forecasts {name} {ds}: {new} new runs out of {len(data)}, {time.time() - t0:.0f} s")
    return out, time.time() - t0


# ---------------------------------------------------------------- scores from the forecasts
FLOOR = 1.0        # floor in z units (one IQR of the reference), the same as R1
MIN_REF_ROW = 9    # residuals of the reference only with at least 8 rows of context


def rows_of(c, rows):
    """Positions in the cache of the requested rows."""
    pos = np.searchsorted(c["rows"], rows)
    assert np.array_equal(c["rows"][pos], rows)
    return pos


def p_interval(r, c, floor=FLOOR):
    """As R1: |z - median| / max(q90 - q10, floor), per series, on the scored rows."""
    q = c["q"][rows_of(c, r.idx)]
    return np.abs(r.z[r.idx] - q[:, :, I_MED]) / np.maximum(q[:, :, I_90] - q[:, :, I_10], floor)


def conformal_scale(r, c, quantile=0.9):
    """0.9 quantile of the one-step |residuals| of the same series on the rows of the reference (from MIN_REF_ROW to n_ref - 1): the per-series conformal normalization."""
    ref = np.arange(MIN_REF_ROW, r.n_ref)
    q = c["q"][rows_of(c, ref)]
    res = np.abs(r.z[ref] - q[:, :, I_MED])
    return np.quantile(res, quantile, axis=0)


def p_conformal(r, c, floor=FLOOR, quantile=0.9):
    q = c["q"][rows_of(c, r.idx)]
    return np.abs(r.z[r.idx] - q[:, :, I_MED]) / np.maximum(conformal_scale(r, c, quantile), floor)[None, :]


# ---------------------------------------------------------------- A2: p-values from the quantiles
TAU = np.array(QL)
LN = np.log


def log_p_two_sided(x, q, beta_min):
    """log of the two-sided p-value of x under the CDF interpolated from the 21 quantiles q (..., 21).
    Linear body between the quantiles, exponential tails beyond 0.01 and 0.99 with the scale taken from the distance between 0.95 and 0.99 (and between 0.01 and 0.05), never below beta_min (the collapsed forecasts of the degenerate series)."""
    q = np.sort(q, axis=-1).astype(np.float64)
    x = x.astype(np.float64)
    b_hi = np.maximum((q[..., -1] - q[..., -2]) / LN(0.05 / 0.01), beta_min)
    b_lo = np.maximum((q[..., 1] - q[..., 0]) / LN(0.05 / 0.01), beta_min)
    k = (q <= x[..., None]).sum(-1)
    kk = np.clip(k, 1, len(TAU) - 1)
    qa = np.take_along_axis(q, (kk - 1)[..., None], -1)[..., 0]
    qb = np.take_along_axis(q, kk[..., None], -1)[..., 0]
    w = np.where(qb > qa, (x - qa) / np.where(qb > qa, qb - qa, 1.0), 0.5)
    F = TAU[kk - 1] + (TAU[kk] - TAU[kk - 1]) * np.clip(w, 0, 1)
    logp_body = LN(np.clip(2 * np.minimum(F, 1 - F), 1e-300, 1.0))
    logp_up = LN(2 * 0.01) - (x - q[..., -1]) / b_hi
    logp_down = LN(2 * 0.01) - (q[..., 0] - x) / b_lo
    lp = np.where(k == len(TAU), logp_up, np.where(k == 0, logp_down, logp_body))
    # ties: x equal to one or more quantiles (the collapsed forecasts of the constant series). The CDF jumps
    # at x: P(X <= x) >= tau of the highest tied quantile, P(X >= x) >= 1 - tau of the lowest
    k_lo = (q < x[..., None]).sum(-1)
    tied = k > k_lo
    p_tied = np.minimum(1.0, 2 * np.minimum(TAU[np.clip(k - 1, 0, None)], 1 - TAU[np.clip(k_lo, None, len(TAU) - 1)]))
    lp = np.where(tied, LN(np.maximum(p_tied, 1e-300)), lp)
    return np.clip(np.minimum(lp, 0.0), -690.0, 0.0)


def log_cauchy(lp, axis=-1, weights=None):
    """Cauchy combination (Liu and Xie 2020) of p-values given as logs, robust to dependence.
    T = mean of tan((0.5 - p) pi); p = 0.5 - arctan(T)/pi; for small p tan ~ 1/(p pi)."""
    p = np.exp(lp)
    t = np.where(p < 1e-8, 1.0 / (np.pi * np.maximum(p, 1e-300)), np.tan((0.5 - p) * np.pi))
    T = t.mean(axis=axis)
    lp_c = np.where(T > 1e8, -LN(np.pi * np.maximum(T, 1e8)),
                    LN(np.clip(0.5 - np.arctan(T) / np.pi, 1e-300, 1.0)))
    return np.clip(lp_c, -690.0, 0.0)


def a2_scores(r, c, beta_min, with_nodes=False):
    """Per node the Cauchy combination of its metrics; then Bonferroni over the nodes (minimum times the number of nodes) and, as an alternative, Cauchy over the nodes too. Score -log10 p.
    with_nodes (attribution): also returns (-log p of the Cauchy of the node (rows, nodes), names, check of bonf), without changing the dictionary of the scores."""
    q = c["q"][rows_of(c, r.idx)]
    lp = log_p_two_sided(r.z[r.idx], q, beta_min)
    nodes = per_node(r)
    lpn = np.stack([log_cauchy(lp[:, cols], axis=1) for cols in nodes.values()], axis=1)
    bonf = np.minimum(lpn.min(axis=1) + LN(len(nodes)), 0.0)
    out = {"bonf": -bonf / LN(10), "cauchy": -log_cauchy(lpn, axis=1) / LN(10)}
    if not with_nodes:
        return out
    N = len(nodes)
    # -(-lpn).max() is lpn.min() to the bit: the bonf window is a monotone function of the maximum of -lpn
    ctl = B.check_max(f=lambda v: -np.minimum(-v + LN(N), 0.0) / LN(10))
    return out, (-lpn, list(nodes)), ctl


def write_variants(prefix, ds, scores, scalar, nodes=None, **info):
    """scores: {variant: {run: array}} -> one file per variant, model prefix_variant.
    nodes (attribution, optional): {variant: dict(nodes={run: (M, names)}, attribution, how, check)}, keyword arguments of B.write."""
    names = []
    for v, d in scores.items():
        name = f"{prefix}_{v}"
        B.write(name, ds, d, scalar=f"{scalar} ({v})", **((nodes or {}).get(v, {})), **info)
        names.append(name)
    return names
