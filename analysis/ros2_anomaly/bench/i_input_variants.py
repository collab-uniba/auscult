"""Step I: the variants of the input data measured on the data, without models.

Same pipeline as the Broken Correlation harness (eval_harness._prepare_run): load_aggregated with the metric set of the cell (v1 or v2), build_matrix, impute with the medians of the reference, then the normalizer. Reference = the clean __pre prefix of the run (P0), test = the whole run; the test columns are those of the reference (never-seen columns are dropped, as for the models that do not handle them). The 18 P0 runs of the validation boots; no test, sealed or reserved run.

For every run, metric set and variant, on the score "maximum |z| of the window" (the name_free_robust_zscore baseline, no model):
  - noise: median and 99th percentile of the maximum in the clean out-of-sample windows (after the fault and after the prefix), and in the truly clean data (second half of the prefix, with the variant fitted on the first half: no fault residue, but a reference half as long);
  - catch: share of the fault windows above the maximum of the clean out-of-sample windows.

Variants, written before the numbers:
  V0   the normalizer of the harness;
  V1   log1p extended to the heavy-tailed families by type: take_lat_*_us, majflt_per_s, minflt_per_s;
  V2   scale floor per family: the scale of every series is at least the 10th percentile of the scales (IQR > 0) of the series of the same metric in the reference, also for constant or zero-IQR series, which otherwise get 1 or the largest deviation; for the counts (cb_count, pub_count, take_count) at least 1, one quantization step;
  V12  V1 and V2 together;
  V3   without the memory levels (rss_mb_mean, vms_mb_mean);
  V4   without the series that are constant in the reference.

Writes variants_input_per_run.csv. Usage:
  python -m ros2_anomaly.bench.i_input_variants
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.bench import bench_paths as PB
from ros2_anomaly.config import BENCH_DIR, CAMPAIGN_DIR, LAUNCH_REGISTRY_FILE
from ros2_anomaly.detectors.broken_correlation.data import (DEFAULT_METRIC_ALLOWLIST, METRIC_ALLOWLIST_V2,
                                                             build_matrix, impute, load_aggregated)
from ros2_anomaly.detectors.broken_correlation.normalize import DEFAULT_LOG1P_PATTERNS, RobustNormalizer
from ros2_anomaly.orchestration.launch import perimeter_names as PN

# root of the datasets of the bench; BENCH_DATASETS changes it, the caches put it into their key
DATASETS_DIR = Path(os.environ.get("BENCH_DATASETS", PB.HISTORICAL_DATASET_ROOT))
# blocks that are never read (sealed with pilot and never, reserved, test of the split): the
# perimeter says them per (machine, block), PN.is_forbidden(name, PN.FORBIDDEN, dataset); on C1-C3 they are the
# 13 of before (128 129 149 150 163 166, 173 174 175, 123 164 140 168).
# FORBIDDEN stays for whoever imports it by number (measurement_bench, j, l, m, n, o, p, q, r): union over all the
# machines of the non-development numbers, as integers; on C1-C3 the 13 of before.
FORBIDDEN = frozenset(int(b) for b in PN.numbers(PN.FORBIDDEN))
# From bench_paths, read at the first use and not at import
RUN = PB.LazyRuns()
# the historical metric sets: NOT touched and not extended (the steps f-q iterate over METRIC_SETS.items())
METRIC_SETS = {"v1": tuple(DEFAULT_METRIC_ALLOWLIST), "v2": tuple(METRIC_ALLOWLIST_V2)}

# Metric set of the launch: v1 without io_write_kbs and without any d30_* column (the leak of
# the culprit: they light up on the probes of the injector); io_read_kbs stays.
LAUNCH_FORBIDDEN_METRICS = ("io_write_kbs",)
LAUNCH_FORBIDDEN_PREFIXES = ("d30_",)


def forbidden_at_launch(metric):
    m = metric.split("::", 1)[-1]
    return m in LAUNCH_FORBIDDEN_METRICS or m.startswith(LAUNCH_FORBIDDEN_PREFIXES)


LAUNCH_METRIC_SETS = {"v1_launch": tuple(m for m in DEFAULT_METRIC_ALLOWLIST if not forbidden_at_launch(m))}
# The wider column sets of the comparison of the metric set, by name, next to v1_launch
# (detectors/broken_correlation/column_sets.py); v1_launch stays the row above, and a set is always chosen with BENCH_SET.
from ros2_anomaly.detectors.broken_correlation import column_sets as CS  # noqa: E402
if CS.V1_LAUNCH != LAUNCH_METRIC_SETS["v1_launch"]:
    raise ImportError("column_sets.V1_LAUNCH is not v1_launch: the column switch is not aligned with the bench")
NEW_METRIC_SETS = CS.column_sets()
LAUNCH_METRIC_SETS.update(NEW_METRIC_SETS)
ALL_METRIC_SETS = {**METRIC_SETS, **LAUNCH_METRIC_SETS}


def active_metric_set():
    """The metric set of the bench: BENCH_SET (v1_launch for the launch), v1 by default."""
    ins = os.environ.get("BENCH_SET", "v1")
    if ins not in ALL_METRIC_SETS:
        raise SystemExit(f"STOP: BENCH_SET={ins!r} unknown ({sorted(ALL_METRIC_SETS)})")
    return ins


LAUNCH_DATASETS_ROOT = CAMPAIGN_DIR / "datasets_launch_20261102"


def launch_registry():
    """The launch registry (LAUNCH_REGISTRY or config.LAUNCH_REGISTRY_FILE, schema of perimeter.py), None if it is missing."""
    f = Path(os.environ.get("LAUNCH_REGISTRY") or LAUNCH_REGISTRY_FILE)
    return json.loads(f.read_text()) if f.is_file() else None


def is_launch_dataset(ds, root=None):
    """A dataset belongs to the launch if the launch registry names it (by name or by folder), if it lies under the
    root of the launch datasets or, failing that, if its name starts with L_."""
    folder = Path(root or DATASETS_DIR) / ds
    try:
        folder = folder.resolve()
    except OSError:
        pass
    for name, v in ((launch_registry() or {}).get("dataset") or {}).items():
        if name == ds or (v.get("folder") and _location(v["folder"]).resolve() == folder):
            return True
    try:
        if folder.is_relative_to(LAUNCH_DATASETS_ROOT.resolve()):
            return True
    except (OSError, ValueError):
        pass
    return str(ds) in ("simulation", "tiago", "tiago_pro", "two_robots", "all_three")   # the launch datasets


def _location(s):
    from ros2_anomaly.orchestration.launch.perimeter import location   # noqa: PLC0415
    return location(s)


def check_metric_set(ds, metric_set):
    """The launch datasets are read only with a launch metric set."""
    if metric_set not in LAUNCH_METRIC_SETS and is_launch_dataset(ds):
        raise SystemExit(f"STOP: launch dataset {ds} with the metric set {metric_set}; use BENCH_SET=v1_launch")


def check_columns(metric_set, columns, where=""):
    """Under a launch metric set no forbidden column reaches a model: if one does, stop."""
    if metric_set in LAUNCH_METRIC_SETS:
        bad = [c for c in columns if forbidden_at_launch(c)]
        if bad:
            raise SystemExit(f"STOP {where}: {len(bad)} columns forbidden at the launch, for example {bad[0]}")
    return columns


def families(names, metric_set=None):
    """The metric families hard-wired in a model, restricted to the active metric set. Under v1 the list comes back
    identical, in the same order; under v1_launch without io_write_kbs (the networks are trained without it)."""
    admitted = set(ALL_METRIC_SETS[metric_set or active_metric_set()])
    out = [f for f in names if f in admitted]
    if (metric_set or active_metric_set()) in LAUNCH_METRIC_SETS:
        out = [f for f in out if not forbidden_at_launch(f)]
    return out


def extra_active(process=False, metric_set=None):
    """The columns of the active set outside V1, to be put at the end of the hard-wired lists that copy V1 (b, c,
    network a, network b, i), in the order of column_sets.UNIVERSE. An empty list under v1, v2 and v1_launch: the
    hard-wired list and the call to families() stay as they are."""
    name = metric_set or active_metric_set()
    if name not in NEW_METRIC_SETS:
        return []
    source = CS.EXTRA_TO_V1_PROCESS if process else CS.EXTRA_TO_V1
    return [m for m in source if m in set(NEW_METRIC_SETS[name])]


EXTENDED_LOG =DEFAULT_LOG1P_PATTERNS + ("take_lat_*_us", "majflt_per_s", "minflt_per_s")
COUNTS = ("cb_count", "pub_count", "take_count")
MEMORY = ("rss_mb_mean", "vms_mb_mean")


def metric_of(k):
    return k.split("::", 1)[1]


class FloorNormalizer(RobustNormalizer):
    """V2: after the fit of the normalizer, the scale of every series does not go below the floor of its family."""

    def fit(self, X):
        super().fit(X)
        iqr = {}
        for col in X.columns:
            v = self._pre(X[col].to_numpy(dtype=float), self.log1p_[col])
            v = v[~np.isnan(v)]
            q75, q25 = np.percentile(v, [75, 25]) if v.size else (0.0, 0.0)
            iqr[col] = float(q75 - q25)
        family = {}
        for col, s in iqr.items():
            if s > self.scale_floor:
                family.setdefault(metric_of(col), []).append(s)
        for col in X.columns:
            m = metric_of(col)
            floor = float(np.percentile(family[m], 10)) if m in family else 0.0
            if m in COUNTS and not self.log1p_[col]:
                floor = max(floor, 1.0)
            if iqr[col] > self.scale_floor:
                self.scale_[col] = max(iqr[col], floor)
            elif floor > 0:
                self.scale_[col] = floor
        return self


def normalizer(var):
    pat = EXTENDED_LOG if var in ("V1", "V12") else DEFAULT_LOG1P_PATTERNS
    return (FloorNormalizer if var in ("V2", "V12") else RobustNormalizer)(log1p_patterns=pat)


def n_reference(n_p):
    """The reference rows at the head of the matrix T of matrices(): on P0 the held-out part (the
    first 60% of __pre), on P1 the whole baseline (the first window is dropped in fit, as on P0)."""
    import math
    from ros2_anomaly.bench import bench_paths as PB
    return int(math.ceil(0.6 * n_p)) if PB.protocol() == "P0" else int(n_p)


CELL_REFERENCE = {}          # {(ds, run): baseline} of the active cell, set by measurement_bench


def matrices(ds, run, allow):
    """(P, T, a, b): P the reference of the protocol, T the rows to score with P at the head, a and b the fault in
    seconds from the start of T. On P0 (by default) P is the __pre, which is already the head of the __test: as
    before. On P1 P is the baseline of the P1 meta and T is P followed by the
    __test, with a and b shifted by len(P) windows: whoever reads the reference from the first rows of T, as the
    whole bench does, reads the baseline; window_id of the __test = row of T - len(P) (measurement_bench: Run.w0)."""
    from ros2_anomaly.bench import bench_paths as PB
    proto = PB.protocol()
    meta = json.loads((DATASETS_DIR / ds / proto / run / "meta.json").read_text())
    if proto == "P1" and (ds, run) in CELL_REFERENCE:     # The P1 reference of the cell
        meta = dict(meta, baseline_session=f"sessions/{CELL_REFERENCE[(ds, run)]}")
    mp = build_matrix(load_aggregated(DATASETS_DIR / ds / meta["baseline_session"], allow))
    mt = build_matrix(load_aggregated(DATASETS_DIR / ds / meta["input_session"], allow))
    med = mp.values.median()
    P, _ = impute(mp, med)
    cols = list(P.values.columns)
    mt.values = mt.values.reindex(columns=cols)
    mt.presence = mt.presence.reindex(columns=cols, fill_value=False)
    mt.series_meta = mp.series_meta
    T, _ = impute(mt, med)
    rng = meta["anomaly"]["time_range_seconds"]           # null: long clean run, no fault
    a, b = (float("inf"), float("inf")) if rng is None else [float(x) for x in rng.split("-")]
    if proto != "P0":
        w0 = len(P.values)
        return P.values, pd.concat([P.values, T.values], ignore_index=True), a + 10.0 * w0, b + 10.0 * w0
    return P.values, T.values, a, b


def columns(var, P):
    cols = list(P.columns)
    if var == "V3":
        cols = [c for c in cols if metric_of(c) not in MEMORY]
    if var == "V4":
        cols = [c for c in cols if P[c].nunique(dropna=True) > 1]
    return cols


def window_max(norm, X):
    Z = np.abs(np.asarray(norm.transform(X), dtype=float))
    return np.nanmax(Z, axis=1)


def main():
    rows = []
    for ds, runs in RUN.items():
        for run in runs:
            if PN.is_forbidden(run, PN.FORBIDDEN, DATASETS_DIR / ds):
                raise SystemExit(f"STOP: forbidden run {run}")
            for mset, allow in METRIC_SETS.items():
                P, T, a, b = matrices(ds, run, allow)
                t = (np.arange(len(T)) * 10.0)
                fault = (t >= a) & (t < b)
                clean = (t >= b) & (t >= len(P) * 10.0)
                half_p = len(P) // 2
                for var in ("V0", "V1", "V2", "V12", "V3", "V4"):
                    cols = columns(var, P)
                    norm = normalizer(var).fit(P[cols])
                    mx = window_max(norm, T[cols])
                    n2 = normalizer(var).fit(P[cols].iloc[:half_p])
                    mx_true = window_max(n2, P[cols].iloc[half_p:])
                    ceiling = np.nanmax(mx[clean]) if clean.any() else np.nan
                    rows.append({
                        "dataset": ds, "run": run, "type": run.split("__")[-1], "set": mset,
                        "variant": var, "series": len(cols), "clean_windows": int(clean.sum()),
                        "fault_windows": int(fault.sum()),
                        "median_noise": float(np.nanmedian(mx[clean])) if clean.any() else None,
                        "noise_q99": float(np.nanpercentile(mx[clean], 99)) if clean.any() else None,
                        "median_real_noise": float(np.nanmedian(mx_true)),
                        "real_noise_q99": float(np.nanpercentile(mx_true, 99)),
                        "median_fault": float(np.nanmedian(mx[fault])),
                        "catch": float((mx[fault] > ceiling).mean()) if clean.any() else None})
    out = pd.DataFrame(rows)
    out.to_csv(BENCH_DIR / "variants_input_per_run.csv", index=False)
    g = out.groupby(["dataset", "set", "variant"]).agg(
        series=("series", "mean"), median_noise=("median_noise", "median"),
        noise_q99=("noise_q99", "median"), real_noise_q99=("real_noise_q99", "median"),
        median_fault=("median_fault", "median"), mean_catch=("catch", "mean"),
        caught_runs=("catch", lambda x: int((x > 0.5).sum())))
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(g.round(2).to_string())


if __name__ == "__main__":
    main()
