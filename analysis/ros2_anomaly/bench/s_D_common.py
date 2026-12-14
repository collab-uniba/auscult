"""Shared pieces of the hand-made methods for Slow Drift, family D (D1-D3).

Choices fixed before looking at the numbers of the meter:
- series: the metric families with "cpu" in the name (cpu_pct_max, cpu_pct_mean); in the "cpumem" variant also the memory (families starting with rss or vms; in metric set v1 there is only rss_mb_mean). The cpu is one-sided (only the rise counts), the memory two-sided;
- the score is computed on the z of the bench (median and IQR of the reference of the run); the first window of __test stays out as in the reference;
- rolling and causal Theil-Sen slope over 30 windows: at window t the windows from max(1, t-29) to t, with at least 10 points;
- dispersion of the slopes in the reference: the rolling slopes computed inside the windows 1..n_ref-1 with length L_ref = min(30, n_ref - 10), so that there are at least 10 slopes; MAD (1.4826 times the median of the deviations from the median), brought back to 30 windows with the white-noise factor (L_ref/30)^1.5 when L_ref < 30; floor for the nearly constant series: half the median of the positive MADs of the same family in the same run (1 if none is positive);
- natural drift b_f: per metric family, the median of the Theil-Sen slopes (z per window) on the clean data after the reference of the pool runs only (rows from n_ref to the last one that ends before the start of the fault). For a pool run b_f leaves out its boot (on a launch dataset its fold, see excluded_key), so that the pool stays out of sample too; for the judged runs all the 8 training boots are used;
- residual e(t) = z(t) - b_f (t - t_c), with t_c the center of the reference (n_ref / 2).
"""
import json

import numpy as np

from ros2_anomaly.bench import measurement_bench as B

DATASET = ("C1_sim", "C2_robot")
L = 30
MIN_POINTS = 10


def is_cpu(m):
    return "cpu" in m


def is_mem(m):
    return m.startswith("rss") or m.startswith("vms")


def choose_series(r, variant):
    """Column indices and side: +1 rise only (cpu), 0 two-sided (memory)."""
    idx, side = [], []
    for j, m in enumerate(r.metric):
        if is_cpu(m):
            idx.append(j)
            side.append(1)
        elif variant == "cpumem" and is_mem(m):
            idx.append(j)
            side.append(0)
    return np.array(idx, int), np.array(side, int)


def _pairs(n):
    i, j = np.triu_indices(n, 1)
    return i, j, (j - i).astype(float)


def theil_sen(Z):
    """Theil-Sen slope of every column of Z (consecutive rows)."""
    i, j, dt = _pairs(len(Z))
    return np.median((Z[j] - Z[i]) / dt[:, None], axis=0)


def rolling_theil_sen(Z, length=L, start=1, end=None):
    """S[t] = slope over the rows max(start, t-length+1)..t; NaN below MIN_POINTS points."""
    T = len(Z) if end is None else end
    S = np.full((len(Z), Z.shape[1]), np.nan)
    cache = {}
    for t in range(start + MIN_POINTS - 1, T):
        a = max(start, t - length + 1)
        n = t - a + 1
        if n not in cache:
            cache[n] = _pairs(n)
        i, j, dt = cache[n]
        W = Z[a:t + 1]
        S[t] = np.median((W[j] - W[i]) / dt[:, None], axis=0)
    return S


def slope_scale(r, idx):
    """MAD of the 30-window slopes in the reference, per series, with the family floor."""
    Z = r.z[:, idx].astype(float)
    l_ref = min(L, r.n_ref - 10)
    S = rolling_theil_sen(Z[:r.n_ref], length=l_ref, start=1)
    S = S[l_ref:r.n_ref]  # only the full-length slopes inside the reference
    S = S[np.all(np.isfinite(S), axis=1)]
    med = np.median(S, axis=0)
    mad = 1.4826 * np.median(np.abs(S - med), axis=0)
    if l_ref < L:
        mad = mad * (l_ref / L) ** 1.5
    fam = np.array([r.metric[j] for j in idx])
    out = mad.copy()
    for f in np.unique(fam):
        m = fam == f
        pos = mad[m][mad[m] > 0]
        floor = 0.5 * float(np.median(pos)) if pos.size else 1.0
        out[m] = np.maximum(mad[m], floor)
    return out, l_ref


def clean_rows_after_ref(r):
    """Rows of the clean data after the reference: from n_ref to the last one that ends before the fault."""
    t1 = (np.arange(len(r.z)) + 1) * 10.0
    ok = np.where(t1 <= r.a)[0]
    return np.arange(r.n_ref, (ok.max() + 1) if ok.size else r.n_ref)


def excluded_key(r):
    """What the natural drift leaves out for a pool run. Historical datasets: its boot (v1 files identical). Launch datasets: its fold, that is the inner fold (B.inner_folds), so that the pool is out of sample as the launch meter requires for the calibration."""
    return f"fold{r.fold}" if getattr(r, "fold", -1) >= 0 else r.boot


def calibration_pool_slopes(data):
    """{(excluded_key, family): list of the Theil-Sen slopes of the clean data}, pool runs only."""
    out = {}
    for r in data.values():
        if r.role != "calibration_pool":
            continue
        rr = clean_rows_after_ref(r)
        if len(rr) < MIN_POINTS:
            continue
        idx, _ = choose_series(r, "cpumem")
        s = theil_sen(r.z[rr][:, idx].astype(float))
        for j, v in zip(idx, s):
            out.setdefault((excluded_key(r), r.metric[j]), []).append(float(v))
    return out


def natural_drift(slopes, excluded_boot=None):
    """b_f: median per family, leaving out one boot (on a launch dataset one fold, see excluded_key; None: none)."""
    per_f = {}
    for (boot, f), v in slopes.items():
        if boot != excluded_boot:
            per_f.setdefault(f, []).extend(v)
    return {f: float(np.median(v)) for f, v in per_f.items()}


def residual(r, idx, b):
    """e(t) = z(t) - b_f (t - t_c) for the columns idx; families without b_f: b = 0."""
    t = np.arange(len(r.z), dtype=float)
    tc = r.n_ref / 2.0
    bf = np.array([b.get(r.metric[j], 0.0) for j in idx])
    return r.z[:, idx].astype(float) - bf[None, :] * (t - tc)[:, None]


def write_grid(model, ds, scores, alarms, thresholds, scalar, **extra_info):
    """As measurement_bench.write, plus grid_alarms (rows x G) and grid_thresholds (G, increasing)."""
    if B.launch(ds):                     # In the launch, the path of measurement_bench.write_launch
        return write_grid_launch(model, ds, scores, alarms, thresholds, scalar, **extra_info)
    data = B.load(ds)
    B.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    R, U, W, S, A = [], [], [], [], []
    for r, s in scores.items():
        d = data[r]
        s = np.asarray(s, float)
        a = np.asarray(alarms[r], bool)
        if s.shape != d.idx.shape or a.shape != (len(d.idx), len(thresholds)):
            raise SystemExit(f"{model} {r}: shapes {s.shape} {a.shape} for {d.idx.shape} rows")
        R += [r] * len(s)
        U += [d.role] * len(s)
        W += list(d.idx)
        S += list(s)
        A.append(a)
    missing = sorted(set(data) - set(scores))
    if missing:
        raise SystemExit(f"{model} {ds}: {len(missing)} runs missing, for example {missing[0]}")
    info = dict(signature=f"{model}_{ds}", arm="new_models", model=model, protocol="P0",
                holdout=True, seed=0, dataset=str(B.DATASETS_DIR / ds), scalar=scalar, **extra_info)
    with open(B.OUTPUT_DIR / f"{model}__{ds}.npz", "wb") as h:
        np.savez(h, run=np.array(R), role=np.array(U), window_id=np.array(W), score=np.array(S, float),
                 grid_alarms=np.concatenate(A, axis=0), grid_thresholds=np.asarray(thresholds, float),
                 info=json.dumps(info))
    B.log_to_mlflow(model, ds, B.OUTPUT_DIR / f"{model}__{ds}.npz", info)   # off without MLFLOW_LAUNCH=1


def write_grid_launch(model, ds, scores, alarms, thresholds, scalar, **extra_info):
    """write_grid on a launch dataset. Same fields and same rules as measurement_bench.write_launch (name with the fold, never overwritten, all the runs, launch info, a row in bench_outcomes.jsonl, MLflow), plus grid_alarms and grid_thresholds for rule G of the launch meter."""
    stem, fields = B._launch_info(model, ds, None, None, False)
    f = B.output_file(B.OUTPUT_DIR, f"{stem}.npz")
    data = B.load(ds)
    B.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # the runs with the calibration_pool role are the clean runs of the training folds: the models learn from them here, and out of sample the meter calibrates its threshold on the same runs
    training_pool = {r for r, d in data.items() if d.role == "calibration_pool"}
    if set(scores) != set(data):
        raise SystemExit(f"STOP {model} {ds}: runs different from those of the fold assignment")
    R, U, W, S, A = [], [], [], [], []
    for r, s in scores.items():
        d = data[r]
        s = np.asarray(s, float)
        a = np.asarray(alarms[r], bool)
        if s.shape != d.idx.shape or a.shape != (len(d.idx), len(thresholds)):
            raise SystemExit(f"{model} {r}: shapes {s.shape} {a.shape} for {d.idx.shape} rows")
        R += [r] * len(s)
        U += [d.role] * len(s)
        W += list(B.windows(d))          # window_id of __test, also on P1
        S += list(s)
        A.append(a)
    info = dict(signature=fields.pop("signature"), arm="new_models", model=model, **B.protocol_info(),
                seed=fields.pop("seed"), repetition=fields.pop("repetition"), dataset=str(B.DATASETS_DIR / ds),
                scalar=scalar, **extra_info)
    info.update(fields)
    info.update(judged_runs=sorted(r for r in scores if r not in training_pool),
                calibration_pool_runs=sorted(r for r in scores if r in training_pool),
                fold_of_boot={d.boot: f"{d.machine}:{d.fold}" for d in data.values()})
    info.update(B.metric_set_info(ds, data.values()))
    with open(f, "xb") as h:
        np.savez_compressed(h, run=np.array(R), role=np.array(U), window_id=np.array(W),
                            score=np.array(S, float), grid_alarms=np.concatenate(A, axis=0),
                            grid_thresholds=np.asarray(thresholds, float), info=json.dumps(info))
    cell = B._CELLS[-1] if B._CELLS and B._CELLS[-1]["ds"] == ds else None
    if cell is not None:
        cell["written"].add(model)
    B.outcome_row(model, ds, f, info, "ok", cell)
    B.log_to_mlflow(model, ds, f, info, blocks=B._launch_blocks(data, scores))
    return f


def summary(models, output):
    """The meter on all the files of the models; table at 1 and 6 episodes per hour saved to csv."""
    d = B.measure(models, point_value=1.0)
    cols = ["dataset", "model", "rule", "point_value", "threshold", "catches", "Step_catches", "catches_Broken Correlation",
            "catches_Slow Drift", "run_Slow Drift", "median_delay_s", "calibration_pool_false_alarms", "false_alarms_val",
            "false_alarms_tail_val", "catch_sham_val", "calibration_pool_in_sample"]
    v = d[[c for c in cols if c in d]].copy()
    # admitted: false alarms on the validation at most twice the point (2 per hour at point 1, 12 at point 6),
    # sham catch at most 0.2, pool out of sample
    v["admitted"] = (v.false_alarms_val <= 2 * v.point_value) & (v.catch_sham_val <= 0.2) & (~v.calibration_pool_in_sample)
    v.to_csv(output, index=False)
    return v
