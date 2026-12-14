"""Feature construction for the L2 geometric level.

For every (node, window) row of a collector session this module builds
the vector consumed by the per-window scorers:

1. The node's process metrics, robust-scaled: ``log1p`` on the
   multiplicative families, then ``(x - median) / MAD`` with statistics
   estimated on clean windows and FROZEN (fit once, never rolling).
2. Derived features over the trailing ``k`` windows: Sen slope (median
   of pairwise slopes) and delta vs ``k`` windows ago, only for the
   monotone-degradation metrics. They make the ramp visible inside L2.
3. Global workload covariates appended to every node vector: total host
   CPU, number of active nodes, total publish rate, computed from the
   batch of windows and robust-scaled with frozen statistics.

MAD=0 policy: a series whose MAD is zero on the
calibration data uses the configured absolute per-metric floor; if the
floor is also zero the series LEAVES the geometric vector (its cell is
set to the neutral value 0.0) and is covered by a dedicated any-change
boolean flag (any value different from the frozen constant).

Structural missing: a node absent from a window is an absent row, never
imputed; the presence mask records what was actually observed.

Input data: a WIDE pandas DataFrame with columns (window_id, node_name,
metric...) in the ``aggregated_*.csv`` schema of the collector. The
minimal loader below is independent from the old L2 package on purpose.
"""

from __future__ import annotations

import fnmatch
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

ID_COLUMNS = ("window_id", "node_name")

# Metric families with multiplicative behaviour: log1p before scaling.
DEFAULT_MULTIPLICATIVE_PATTERNS = ("cb_*_us", "io_*_kbs", "*ctx*", "rss*", "vms*")

# Metrics with monotone-degradation semantics: get slope/delta features.
DEFAULT_MONOTONE_METRICS = (
    "cpu_pct_mean", "rss_mb_mean", "io_read_kbs", "io_write_kbs",
    "num_threads_mean", "vol_ctx_per_s",
)

# Same 16-metric space as L1 (configs/step_detector.yaml).
DEFAULT_METRIC_ALLOWLIST = (
    "cb_count", "cb_cpu_share", "cb_max_us", "cb_mean_us", "cb_p95_us",
    "cb_p99_us", "cb_std_us", "cpu_pct_max", "cpu_pct_mean",
    "invol_ctx_per_s", "io_read_kbs", "io_write_kbs", "num_threads_mean",
    "pub_count", "rss_mb_mean", "vol_ctx_per_s",
)

WORKLOAD_HOST_CPU = "wl_host_cpu_total"
WORKLOAD_ACTIVE_NODES = "wl_active_nodes"
WORKLOAD_PUB_RATE = "wl_pub_rate_total"
WORKLOAD_COVARIATES = (WORKLOAD_HOST_CPU, WORKLOAD_ACTIVE_NODES, WORKLOAD_PUB_RATE)

# Workload covariates can legitimately be constant (e.g. fixed node
# count): they stay in the vector with this default scale floor.
_WORKLOAD_MAD_FLOOR = 1.0

_CONST_ATOL = 1e-9


def series_key(node_name: str, metric: str) -> str:
    """Canonical series identifier, same convention as the L1 gating CSV."""
    return f"{node_name}::{metric}"


def load_aggregated_windows(
    session_dir: Path | str,
    metric_allowlist: Sequence[str] = DEFAULT_METRIC_ALLOWLIST,
) -> pd.DataFrame:
    """Load all ``aggregated_*.csv`` of a collector session (WIDE format).

    Returns one row per (window_id, node_name) with the allowlisted
    metric columns that are present in the header. Minimal on purpose:
    no imputation, no renormalization beyond sorting.
    """
    session_dir = Path(session_dir)
    files = sorted(session_dir.glob("aggregated_*.csv"))
    if not files:
        raise FileNotFoundError(f"no aggregated_*.csv in {session_dir}")
    wide = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    for col in ID_COLUMNS:
        if col not in wide.columns:
            raise ValueError(f"{session_dir}: aggregated CSV missing column '{col}'")
    metrics = [c for c in wide.columns if c in set(metric_allowlist)]
    if not metrics:
        raise ValueError(f"{session_dir}: no allowlisted metric in header")
    out = wide[list(ID_COLUMNS) + metrics]
    return out.sort_values(list(ID_COLUMNS), kind="stable").reset_index(drop=True)


def sen_slope(values: np.ndarray) -> float:
    """Sen slope: median of pairwise slopes (x_j - x_i) / (j - i), i < j.

    O(k^2) on purpose (k <= ~30 in this system). Returns 0.0 with fewer
    than 2 points.
    """
    x = np.asarray(values, dtype=np.float64)
    if x.size < 2:
        return 0.0
    i, j = np.triu_indices(x.size, k=1)
    return float(np.median((x[j] - x[i]) / (j - i)))


class RobustScalerFrozen:
    """Per-column robust scaler with frozen statistics and MAD=0 policy.

    ``fit`` estimates, for every column of the calibration frame:
    the log1p flag (from the multiplicative metric patterns), the median
    and the MAD (both on the possibly-logged values). The statistics are
    FROZEN: they only change through an explicit re-fit, which in the
    system is authorised by the reference-lifecycle gate.

    MAD=0 policy: scale = MAD if MAD > 0, else the per-metric floor from
    ``mad_floors``; if that is also 0 the column becomes an any-change
    series: it is excluded from ``transform`` output and covered by
    ``any_change_flags`` (value != frozen constant -> True).
    """

    def __init__(
        self,
        multiplicative_patterns: Sequence[str] = DEFAULT_MULTIPLICATIVE_PATTERNS,
        mad_floors: Mapping[str, float] | None = None,
    ) -> None:
        self.multiplicative_patterns = tuple(multiplicative_patterns)
        self.mad_floors = dict(mad_floors or {})
        # column -> (log_flag, median, scale)
        self._stats: dict[str, tuple[bool, float, float]] = {}
        # any-change column -> (log_flag ignored; frozen constant on the RAW scale)
        self._constants: dict[str, float] = {}
        self._fitted = False

    def is_multiplicative(self, metric: str) -> bool:
        return any(fnmatch.fnmatch(metric, p) for p in self.multiplicative_patterns)

    @property
    def kept_series(self) -> list[str]:
        return sorted(self._stats)

    @property
    def any_change_series(self) -> list[str]:
        return sorted(self._constants)

    def constant_of(self, column: str) -> float:
        return self._constants[column]

    def is_kept(self, column: str) -> bool:
        return column in self._stats

    def is_any_change(self, column: str) -> bool:
        return column in self._constants

    def fit(
        self,
        values: pd.DataFrame,
        metric_of: Mapping[str, str] | None = None,
    ) -> "RobustScalerFrozen":
        """Fit frozen statistics on clean calibration values.

        Args:
            values: one column per series; NaN cells are absent samples.
            metric_of: column -> metric name, used for the multiplicative
                patterns and the MAD floors. Defaults to the column name.
        """
        metric_of = dict(metric_of or {})
        self._stats.clear()
        self._constants.clear()
        for col in values.columns:
            metric = metric_of.get(col, col)
            x = values[col].to_numpy(dtype=np.float64)
            x = x[np.isfinite(x)]
            if x.size == 0:
                logger.warning("scaler: column %s has no finite calibration value, skipped", col)
                continue
            logf = self.is_multiplicative(metric)
            y = np.log1p(np.maximum(x, 0.0)) if logf else x
            med = float(np.median(y))
            mad = float(np.median(np.abs(y - med)))
            scale = mad if mad > 0.0 else float(self.mad_floors.get(metric, 0.0))
            if scale > 0.0:
                self._stats[col] = (logf, med, scale)
            else:
                self._constants[col] = float(np.median(x))
        self._fitted = True
        return self

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("RobustScalerFrozen is not fitted")

    def transform_column(self, column: str, raw: np.ndarray) -> np.ndarray:
        """Scale one raw column with the frozen statistics. NaN -> 0.0."""
        self._check_fitted()
        logf, med, scale = self._stats[column]
        x = np.asarray(raw, dtype=np.float64)
        y = np.log1p(np.maximum(x, 0.0)) if logf else x
        z = (y - med) / scale
        return np.where(np.isfinite(z), z, 0.0)

    def transform(self, values: pd.DataFrame) -> pd.DataFrame:
        """Scale the kept columns present in ``values`` (frozen stats)."""
        self._check_fitted()
        cols = [c for c in values.columns if c in self._stats]
        out = {c: self.transform_column(c, values[c].to_numpy(dtype=np.float64)) for c in cols}
        return pd.DataFrame(out, index=values.index)

    def any_change_flags(self, values: pd.DataFrame) -> pd.DataFrame:
        """Boolean flags for the any-change columns present in ``values``.

        True where the observed RAW value differs from the frozen
        constant (absent samples are never a change).
        """
        self._check_fitted()
        cols = [c for c in values.columns if c in self._constants]
        out = {}
        for c in cols:
            x = values[c].to_numpy(dtype=np.float64)
            const = self._constants[c]
            tol = _CONST_ATOL * max(1.0, abs(const))
            out[c] = np.isfinite(x) & (np.abs(x - const) > tol)
        return pd.DataFrame(out, index=values.index)


@dataclass(slots=True)
class FeatureBatch:
    """Output of :meth:`FeatureBuilder.transform`.

    Attributes:
        features: DataFrame indexed by MultiIndex (window_id, node_name),
            one row per OBSERVED (window, node) pair: absent pairs are
            absent rows, never imputed. Columns: scaled metrics, derived
            slope_*/delta_* features, workload covariates.
        any_change: boolean DataFrame, same row index, one column per
            any-change series ("node::metric") whose node appears in the
            batch. True = the constant series changed value.
        presence: boolean DataFrame indexed by window_id, one column per
            node_name, True where the (window, node) row was observed.
    """

    features: pd.DataFrame
    any_change: pd.DataFrame
    presence: pd.DataFrame

    @property
    def window_ids(self) -> list:
        return sorted(self.features.index.get_level_values("window_id").unique())

    @property
    def node_names(self) -> list[str]:
        return sorted(self.features.index.get_level_values("node_name").unique())


class FeatureBuilder:
    """Builds the per-(node, window) geometric feature vector.

    Scaling statistics are per-series (node::metric) with a per-metric
    pooled fallback for nodes never seen at fit time (the pooled scorer
    judges those nodes, so their scaling must exist too). A metric whose
    POOLED MAD is zero (and has no floor) leaves the geometric space for
    every node; a metric constant only for some node leaves the vector
    for that node only (cell = 0.0, the neutral scaled value) and is
    covered by the node's any-change flag.
    """

    def __init__(
        self,
        metric_allowlist: Sequence[str] = DEFAULT_METRIC_ALLOWLIST,
        multiplicative_patterns: Sequence[str] = DEFAULT_MULTIPLICATIVE_PATTERNS,
        mad_floors: Mapping[str, float] | None = None,
        monotone_metrics: Sequence[str] = DEFAULT_MONOTONE_METRICS,
        k_derived: int = 30,
        min_derived_history: int = 3,
        workload_mad_floors: Mapping[str, float] | None = None,
    ) -> None:
        if k_derived < 2:
            raise ValueError(f"k_derived must be >= 2, got {k_derived}")
        self.metric_allowlist = tuple(metric_allowlist)
        self.monotone_metrics = tuple(monotone_metrics)
        self.k_derived = int(k_derived)
        self.min_derived_history = int(min_derived_history)
        self._series_scaler = RobustScalerFrozen(multiplicative_patterns, mad_floors)
        self._metric_scaler = RobustScalerFrozen(multiplicative_patterns, mad_floors)
        self._workload_floors = dict(workload_mad_floors or {})
        self._workload_stats: dict[str, tuple[float, float]] = {}
        self._geometric_metrics: list[str] = []
        self._derived_metrics: list[str] = []
        self._fit_nodes: set[str] = set()
        self._fitted = False

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    @staticmethod
    def _wide_index(df: pd.DataFrame) -> pd.DataFrame:
        for col in ID_COLUMNS:
            if col not in df.columns:
                raise ValueError(f"input frame missing column '{col}'")
        out = df.drop_duplicates(subset=list(ID_COLUMNS), keep="last")
        out = out.set_index(list(ID_COLUMNS)).sort_index()
        out.index = out.index.set_names(list(ID_COLUMNS))
        return out

    def _metrics_in(self, df: pd.DataFrame) -> list[str]:
        return [m for m in self.metric_allowlist if m in df.columns]

    def _workload_frame(self, wide: pd.DataFrame) -> pd.DataFrame:
        """Per-window workload covariates computed from the batch."""
        windows = wide.index.get_level_values("window_id")
        grp = wide.groupby(level="window_id")
        n_nodes = grp.size().astype(float)
        if "cpu_pct_mean" in wide.columns:
            host_cpu = wide["cpu_pct_mean"].groupby(level="window_id").sum(min_count=1)
        else:
            host_cpu = pd.Series(0.0, index=n_nodes.index)
        if "pub_count" in wide.columns:
            pub_rate = wide["pub_count"].groupby(level="window_id").sum(min_count=1)
        else:
            pub_rate = pd.Series(0.0, index=n_nodes.index)
        out = pd.DataFrame(
            {
                WORKLOAD_HOST_CPU: host_cpu.fillna(0.0),
                WORKLOAD_ACTIVE_NODES: n_nodes,
                WORKLOAD_PUB_RATE: pub_rate.fillna(0.0),
            }
        )
        return out.reindex(sorted(set(windows)))

    def fit(self, df_clean: pd.DataFrame) -> "FeatureBuilder":
        """Freeze all statistics on a batch of CLEAN windows."""
        wide = self._wide_index(df_clean)
        metrics = self._metrics_in(wide)
        if not metrics:
            raise ValueError(
                f"no allowlisted metric in input columns {list(df_clean.columns)}"
            )

        # Per-series statistics: one column per node::metric.
        per_series = wide[metrics].unstack(level="node_name")
        per_series.columns = [
            series_key(node, metric) for metric, node in per_series.columns
        ]
        metric_of = {
            c: c.split("::", 1)[1] for c in per_series.columns
        }
        self._series_scaler.fit(per_series, metric_of)

        # Per-metric pooled fallback: rows are all (window, node) samples.
        self._metric_scaler.fit(wide[metrics])

        self._geometric_metrics = [
            m for m in metrics if m in set(self._metric_scaler.kept_series)
        ]
        self._derived_metrics = [
            m for m in self._geometric_metrics if m in set(self.monotone_metrics)
        ]

        wl = self._workload_frame(wide)
        self._workload_stats.clear()
        for name in WORKLOAD_COVARIATES:
            v = wl[name].to_numpy(dtype=np.float64)
            med = float(np.median(v))
            mad = float(np.median(np.abs(v - med)))
            floor = float(self._workload_floors.get(name, _WORKLOAD_MAD_FLOOR))
            self._workload_stats[name] = (med, max(mad, floor))

        self._fit_nodes = set(wide.index.get_level_values("node_name"))
        self._fitted = True
        return self

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    @property
    def any_change_series(self) -> list[str]:
        """Series (node::metric) excluded from the geometric vector."""
        if not self._fitted:
            raise RuntimeError("FeatureBuilder is not fitted")
        return self._series_scaler.any_change_series

    @property
    def geometric_metrics(self) -> list[str]:
        if not self._fitted:
            raise RuntimeError("FeatureBuilder is not fitted")
        return list(self._geometric_metrics)

    @property
    def feature_names(self) -> list[str]:
        if not self._fitted:
            raise RuntimeError("FeatureBuilder is not fitted")
        derived = [f"slope_{m}" for m in self._derived_metrics]
        derived += [f"delta_{m}" for m in self._derived_metrics]
        return self._geometric_metrics + derived + list(WORKLOAD_COVARIATES)

    # ------------------------------------------------------------------
    # Transform
    # ------------------------------------------------------------------

    def _scale_metric(self, wide: pd.DataFrame, metric: str) -> np.ndarray:
        """Scale one metric column for all rows, series stats first."""
        n_rows = len(wide)
        out = np.zeros(n_rows, dtype=np.float64)
        raw_all = (
            wide[metric].to_numpy(dtype=np.float64)
            if metric in wide.columns
            else np.full(n_rows, np.nan)
        )
        nodes = wide.index.get_level_values("node_name").to_numpy()
        for node in np.unique(nodes):
            sel = nodes == node
            key = series_key(str(node), metric)
            if self._series_scaler.is_kept(key):
                out[sel] = self._series_scaler.transform_column(key, raw_all[sel])
            elif self._series_scaler.is_any_change(key):
                out[sel] = 0.0  # covered by the any-change lane
            else:
                # Node (or series) unseen at fit: pooled per-metric stats.
                out[sel] = self._metric_scaler.transform_column(metric, raw_all[sel])
        return out

    def _derived_features(self, scaled: pd.DataFrame) -> pd.DataFrame:
        """Sen slope and k-delta on the node's own observed window sequence."""
        k = self.k_derived
        min_h = self.min_derived_history
        cols = {}
        for m in self._derived_metrics:
            cols[f"slope_{m}"] = np.zeros(len(scaled))
            cols[f"delta_{m}"] = np.zeros(len(scaled))
        out = pd.DataFrame(cols, index=scaled.index)
        nodes = scaled.index.get_level_values("node_name")
        for node in nodes.unique():
            sel = nodes == node
            sub = scaled.loc[sel]  # already sorted by window_id
            for m in self._derived_metrics:
                v = sub[m].to_numpy(dtype=np.float64)
                slopes = np.zeros(v.size)
                deltas = np.zeros(v.size)
                for t in range(v.size):
                    hist = v[max(0, t - k + 1): t + 1]
                    if hist.size >= min_h:
                        slopes[t] = sen_slope(hist)
                    ref = t - k if t >= k else 0
                    if t - ref + 1 >= min_h:
                        deltas[t] = v[t] - v[ref]
                out.loc[sel, f"slope_{m}"] = slopes
                out.loc[sel, f"delta_{m}"] = deltas
        return out

    def transform(self, df: pd.DataFrame) -> FeatureBatch:
        """Build the feature batch for a session (clean or under test).

        Derived features are computed from the trailing windows INSIDE
        the given batch: include at least ``k_derived`` context windows
        before the region of interest.
        """
        if not self._fitted:
            raise RuntimeError("FeatureBuilder is not fitted")
        wide = self._wide_index(df)

        scaled = pd.DataFrame(
            {m: self._scale_metric(wide, m) for m in self._geometric_metrics},
            index=wide.index,
        )
        derived = self._derived_features(scaled)

        wl = self._workload_frame(wide)
        wl_scaled = {}
        for name in WORKLOAD_COVARIATES:
            med, scale = self._workload_stats[name]
            per_window = (wl[name].to_numpy(dtype=np.float64) - med) / scale
            wl_map = pd.Series(per_window, index=wl.index)
            wl_scaled[name] = (
                wl_map.reindex(wide.index.get_level_values("window_id")).to_numpy()
            )
        wl_frame = pd.DataFrame(wl_scaled, index=wide.index)

        features = pd.concat([scaled, derived, wl_frame], axis=1)
        features = features[self.feature_names]

        # Any-change flags for the batch's nodes.
        flags = {}
        batch_nodes = set(wide.index.get_level_values("node_name"))
        nodes_arr = wide.index.get_level_values("node_name").to_numpy()
        for key in self._series_scaler.any_change_series:
            node, metric = key.split("::", 1)
            if node not in batch_nodes:
                continue
            col = np.zeros(len(wide), dtype=bool)
            if metric in wide.columns:
                sel = nodes_arr == node
                raw = wide.loc[sel, metric].to_numpy(dtype=np.float64)
                const = self._series_scaler.constant_of(key)
                tol = _CONST_ATOL * max(1.0, abs(const))
                col[sel] = np.isfinite(raw) & (np.abs(raw - const) > tol)
            flags[key] = col
        any_change = pd.DataFrame(flags, index=wide.index, dtype=bool)

        presence = (
            pd.Series(True, index=wide.index).unstack(level="node_name").notna()
        )
        return FeatureBatch(features=features, any_change=any_change, presence=presence)
