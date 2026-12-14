"""
Data loading and window-matrix construction for the L2 detector.

Two input sources, both converted to the same LONG format (the gating.csv
contract, see docs/analysis/data_contracts/gating_csv_schema.md):

  - gating.csv produced by L1 (`load_gating`): one row per (series, window)
    with an is_clean flag.
  - aggregated_*.csv produced by the collector (`load_aggregated`): WIDE
    format, one row per (window, node) with one column per metric. Converted
    to the long format with is_clean=1 (a baseline session is clean by
    construction).

`build_matrix` pivots the long format into a (window_id x series_key) matrix
plus a presence mask and per-series metadata. `impute` fills the holes with
an explicit, documented policy so that models downstream never have to guess
what a NaN means.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Columns of the gating.csv contract (v1.0).
GATING_COLUMNS = [
    "window_id", "series_key", "node_name", "metric",
    "value", "is_clean", "violations_count",
]

# ─────────────────────────────────────────────────────────────────────────
# THE METRIC SETS. Versioned and declared.
#
# The rows of gating.csv do NOT map 1:1 onto the cells of the matrix: the three
# levels do not monitor the same metrics.
#
#     L1 (config.yaml)          13 metrics
#     L2 (this allowlist)       16 metrics
#     L3 (build_slow_drift_bench) 13 metrics
#     core shared by the three  10 metrics
#
#     in L2 and not in L1 : io_read_kbs, io_write_kbs, num_threads_mean
#     in L3 and not in L2 : vms_mb_mean
#     in L2 and not in L3 : cb_cpu_share, cb_max_us, cb_p99_us, io_read_kbs
#
# And two entries of this tuple never reach the models, because
# build_dataset.py:105 (DROP_COLUMNS) deletes them upstream: cb_cpu_share and
# io_read_kbs. The EFFECTIVE set of L2 therefore has 14 metrics, not 16.
#
# WHY V1 IS NOT TOUCHED. Changing this tuple moves EVERY frozen number of the
# project without anyone noticing. The project rule is that results are never
# overwritten: v1 stays bit for bit the one the existing benches were measured
# with, and whoever wants another set asks for it explicitly. Recalibration is
# unavoidable, hiding it is not: when v2 is used, the tables must be redone and
# the v1/v2 comparison must be PUBLISHED as a measurement, not applied
# silently.
# ─────────────────────────────────────────────────────────────────────────

#: Historical set. Frozen: the benches of the campaign were measured with it.
#: DO NOT MODIFY: if a different set is needed, add a new version below.
METRIC_ALLOWLIST_V1 = (
    "cb_count", "cb_cpu_share", "cb_max_us", "cb_mean_us", "cb_p95_us",
    "cb_p99_us", "cb_std_us", "cpu_pct_max", "cpu_pct_mean",
    "invol_ctx_per_s", "io_read_kbs", "io_write_kbs", "num_threads_mean",
    "pub_count", "rss_mb_mean", "vol_ctx_per_s",
)

#: Set of the multi-type campaign, declared and not used by default. Three
#: differences from v1, each with its reason:
#:   + majflt_per_s, minflt_per_s : page faults are the channel through which
#:     memory PRESSURE is observed, which v1 cannot see. Without them the
#:     memory family is blind and there is no point injecting it.
#:   + vms_mb_mean : L3 already uses it and it was missing here: it is one of
#:     the divergences.
#:   - cb_cpu_share, io_read_kbs : they were declared and then deleted by
#:     DROP_COLUMNS, so they promised 16 metrics and delivered 14. Removing
#:     them from the declaration makes the set honest instead of optimistic.
#:   + take_count, take_lat_mean_us, take_lat_p95_us, take_lat_max_us :
#:     from the ros2:rmw_take tracepoint. They measure how long a message
#:     WAITED to arrive, which is a different quantity from how long the
#:     callback ran. Measured on a CPU starvation at 5% of one core on
#:     /move_group: take_lat_p95_us responds 468x while cb_p95_us stays at
#:     0.97x, that is, it is BLIND to that fault; and all the other nodes stay
#:     between 0.98x and 1.07x, so the signal does not smear across the machine.
#:     Level of evidence: exploratory measurement, one fault and one machine.
METRIC_ALLOWLIST_V2 = (
    "cb_count", "cb_max_us", "cb_mean_us", "cb_p95_us", "cb_p99_us",
    "cb_std_us", "cpu_pct_max", "cpu_pct_mean", "invol_ctx_per_s",
    "io_write_kbs", "majflt_per_s", "minflt_per_s", "num_threads_mean",
    "pub_count", "rss_mb_mean", "vms_mb_mean", "vol_ctx_per_s",
    "take_count", "take_lat_mean_us", "take_lat_p95_us", "take_lat_max_us",
)

#: What is used when nobody asks for anything else: V1, until the v1/v2
#: comparison is published.
DEFAULT_METRIC_ALLOWLIST = METRIC_ALLOWLIST_V1

#: The columns that build_dataset.py deletes upstream: declaring them here
#: makes it possible to compute the EFFECTIVE set instead of the promised one.
DROPPED_UPSTREAM_COLUMNS = (
    "io_read_kbs", "gpu_util_pct", "gpu_mem_used_mb", "gpu_mem_total_mb",
    "gpu_temp_c", "cb_cpu_share", "cpu_freq_ghz", "pid",
)


def effective_allowlist(allowlist=DEFAULT_METRIC_ALLOWLIST):
    """The metrics that ACTUALLY reach the models, minus the deleted ones.

    It exists so as not to repeat the mistake of the old comment: a tuple of sixteen names that delivers fourteen is a promise nobody checks.
    """
    return tuple(m for m in allowlist if m not in DROPPED_UPSTREAM_COLUMNS)


def _validate_gating_columns(df: pd.DataFrame, source: str) -> None:
    missing = set(GATING_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"{source}: missing required columns {sorted(missing)}")


def load_gating(path: Path | str) -> pd.DataFrame:
    """
    Load a gating.csv (L1 output, long format) and validate its columns.

    Returns the DataFrame with at least the GATING_COLUMNS, sorted by
    window_id (the file is already ordered per contract, but we don't rely
    on it).
    """
    path = Path(path)
    df = pd.read_csv(path)
    _validate_gating_columns(df, str(path))
    return df.sort_values("window_id", kind="stable").reset_index(drop=True)


def load_aggregated(
    session_dir: Path | str,
    metric_allowlist: tuple[str, ...] = DEFAULT_METRIC_ALLOWLIST,
    renormalize_window_ids: bool = True,
) -> pd.DataFrame:
    """
    Load all aggregated_*.csv of a collector session and convert them to the
    long gating format.

    The collector wide format has one row per (window, node) with one column
    per metric (plus id columns window_start/window_end/window_id/node_name/pid
    and host-global columns). Only the metrics in `metric_allowlist` that are
    actually present in the CSV header are kept.

    Conversion rules:
      - series_key = "{node_name}::{metric}"
      - is_clean = 1, violations_count = 0 (a session loaded this way is
        treated as clean by construction; L1 gating is a separate input)
      - rows whose metric value is NaN are dropped (absent series/window)
      - if `renormalize_window_ids`, window_id is shifted so the first
        observed window is 0 (collector sessions already start at 0, but
        partial copies may not)
    """
    session_dir = Path(session_dir)
    files = sorted(session_dir.glob("aggregated_*.csv"))
    if not files:
        raise FileNotFoundError(f"no aggregated_*.csv in {session_dir}")
    wide = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    # Under a wider column set that reads the page faults, they stay only on the row of the owner of the process, as the
    # other process columns (column_sets.mask_faults). Under v1_launch, v1, v2 or without BENCH_SET the same DataFrame
    # comes back and nothing changes.
    from .column_sets import mask_faults
    wide = mask_faults(wide, metric_allowlist)

    for col in ("window_id", "node_name"):
        if col not in wide.columns:
            raise ValueError(f"{session_dir}: aggregated CSV missing column '{col}'")
    metrics = [c for c in wide.columns if c in set(metric_allowlist)]
    if not metrics:
        raise ValueError(
            f"{session_dir}: no allowlisted metric found in header "
            f"(allowlist: {sorted(metric_allowlist)})"
        )

    long = wide.melt(
        id_vars=["window_id", "node_name"],
        value_vars=metrics,
        var_name="metric",
        value_name="value",
    ).dropna(subset=["value"])

    if renormalize_window_ids and len(long) > 0:
        first = int(long["window_id"].min())
        if first != 0:
            logger.info("%s: renormalizing window_id (first=%d -> 0)", session_dir, first)
            long["window_id"] = long["window_id"] - first

    long["series_key"] = long["node_name"] + "::" + long["metric"]
    long["is_clean"] = 1
    long["violations_count"] = 0
    long = long[GATING_COLUMNS].sort_values("window_id", kind="stable")
    return long.reset_index(drop=True)


@dataclass
class WindowMatrix:
    """
    Windows x series matrix view of a long-format session.

    Attributes:
        values: DataFrame indexed by window_id, one column per series_key,
            NaN where the (window, series) cell was not observed.
        presence: boolean DataFrame, same shape, True where the cell was
            actually observed (before any imputation).
        series_meta: DataFrame indexed by series_key with columns
            [node_name, metric], aligned with values.columns.
    """

    values: pd.DataFrame
    presence: pd.DataFrame
    series_meta: pd.DataFrame

    def per_node(self) -> Iterator[tuple[str, pd.DataFrame]]:
        """Yield (node_name, sub-matrix of that node's series columns)."""
        for node, meta in self.series_meta.groupby("node_name", sort=True):
            yield node, self.values[list(meta.index)]


def build_matrix(df_long: pd.DataFrame, clean_only: bool = False) -> WindowMatrix:
    """
    Pivot a long-format DataFrame (gating contract) into a WindowMatrix.

    Args:
        df_long: long format with the GATING_COLUMNS.
        clean_only: if True, drop rows with is_clean=0 BEFORE pivoting, so
            L1-dirty cells become NaN (and presence=False) exactly like
            never-observed cells. This is the training-side filter mandated
            by the gating contract.

    Duplicate (window_id, series_key) rows are resolved keeping the last one.
    """
    _validate_gating_columns(df_long, "df_long")
    df = df_long
    if clean_only:
        df = df[df["is_clean"] == 1]
    df = df.drop_duplicates(subset=["window_id", "series_key"], keep="last")

    values = (
        df.pivot(index="window_id", columns="series_key", values="value")
        .sort_index()
        .sort_index(axis=1)
    )
    presence = values.notna()
    series_meta = (
        df.drop_duplicates("series_key")
        .set_index("series_key")[["node_name", "metric"]]
        .reindex(values.columns)
    )
    return WindowMatrix(values=values, presence=presence, series_meta=series_meta)


def impute(
    matrix: WindowMatrix,
    train_medians: pd.Series | dict[str, float],
    ffill_limit: int = 2,
) -> tuple[WindowMatrix, list[str]]:
    """
    Fill the NaN holes of a WindowMatrix with an explicit policy.

    Policy, applied per series (column):
      1. Forward-fill gaps of at most `ffill_limit` windows, but only INSIDE
         the life of the series (between its first and last observed window).
         A short dropout keeps the last known value.
      2. Every remaining NaN (longer gaps, before birth, after death, series
         absent from this session) is filled with the TRAINING median of that
         series (`train_medians`), i.e. "this series looks nominal".
      3. Series with no training median at all (not in `train_medians`, or a
         NaN median) are the "new node" case: they are left UNTOUCHED
         (observed values kept, NaN elsewhere) and returned in
         `unseen_series`. Downstream models decide how to treat them.

    Returns:
        (imputed_matrix, unseen_series). presence and series_meta are copied
        unchanged: presence keeps recording what was actually observed.
    """
    medians = pd.Series(train_medians, dtype=float)
    values = matrix.values.copy()

    unseen_series = [
        c for c in values.columns
        if c not in medians.index or pd.isna(medians[c])
    ]
    seen = [c for c in values.columns if c not in set(unseen_series)]

    if seen:
        filled = values[seen].ffill(limit=ffill_limit)
        # ffill also extends past the last observation (outside the series'
        # life): revert those cells so step 2 gives them the median instead.
        for col in seen:
            last = matrix.values[col].last_valid_index()
            if last is not None:
                filled.loc[filled.index > last, col] = np.nan
        filled = filled.fillna(medians[seen])
        values[seen] = filled

    imputed = WindowMatrix(
        values=values,
        presence=matrix.presence.copy(),
        series_meta=matrix.series_meta.copy(),
    )
    return imputed, sorted(unseen_series)
