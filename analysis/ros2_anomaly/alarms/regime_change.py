"""Regime changes declared from the callback and publication counts of a recording.

A node changes regime at window ``c`` when, for ``persistence`` windows in a row starting at ``c``, its callback count
or its publication count stays outside ``[m / factor, factor * m]``, where ``m`` is the median of that count over the
first ``reference_windows`` windows of the recording and ``m >= min_median``. The change of a recording is the earliest
such window over its nodes and the two counts, searched after the reference windows. Windows are counted from the first
window of the recording (``window_id`` minus its smallest value).

The Step method uses the rule with a reference of 24 windows (``REFERENCE_WINDOWS``): a warning of the gate that opens
within a few windows of the declared change is a regime change, not a false alarm (``gate_and_scale.py``). The same
rule with the reference of the launch, ``ceil(0.6 * n_pre_windows)`` windows, gives the changes of the launch.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

REFERENCE_WINDOWS = 24          # the reference of the Step method: the first 24 windows of the recording
PERSISTENCE_WINDOWS = 30        # windows in a row outside the band
FACTOR = 3.0                    # the band is [m / 3, 3 m]
MIN_MEDIAN = 10.0               # a count with a median below this on the reference is not watched
COUNTS = ("cb_count", "pub_count")
WINDOW_SECONDS = 10.0


def launch_reference_windows(n_pre_windows: int) -> int:
    """The reference of the launch: the first ceil(0.6 * n_pre_windows) windows."""
    return int(math.ceil(0.6 * n_pre_windows))


@dataclass(frozen=True)
class RegimeChange:
    """The first regime change of a recording: its window, the node, the count that moved and the ratio between the
    median of that count over the ``persistence`` windows from the change and its median on the reference."""
    window: int
    node: str
    count: str
    ratio: float


def first_change(counts: pd.DataFrame, reference_windows: int, persistence: int = PERSISTENCE_WINDOWS,
                 factor: float = FACTOR, min_median: float = MIN_MEDIAN) -> tuple[RegimeChange | None, int]:
    """The first regime change of a recording, or None, and the number of windows of the recording.

    counts: one row per window and node, with the columns window_id, node_name, cb_count and pub_count."""
    d = counts if "window_id" in counts.columns else counts.reset_index()
    d = d.copy()
    d["w"] = d["window_id"] - d["window_id"].min()
    n_windows = int(d["w"].max()) + 1
    first = None
    for count in COUNTS:
        table = d.pivot_table(index="w", columns="node_name", values=count, aggfunc="first", observed=True)
        table = table.reindex(range(n_windows))
        median = table.iloc[:reference_windows].median()
        nodes = median[median >= min_median].index
        if len(nodes) == 0 or reference_windows == 0:
            continue
        x = table[nodes]
        outside = ((x < median[nodes] / factor) | (x > median[nodes] * factor)) & x.notna()
        outside.iloc[:reference_windows] = False
        run_length = outside.astype(int).rolling(persistence).sum()
        for node in nodes:
            hit = np.where(run_length[node].to_numpy() >= persistence)[0]
            if len(hit):
                c = int(hit[0]) - persistence + 1
                if first is None or c < first.window:
                    after = float(x[node].iloc[c:c + persistence].median())
                    first = RegimeChange(window=c, node=node, count=count, ratio=round(after / float(median[node]), 2))
    return first, n_windows


def where(change: RegimeChange | None, start_s: float, end_s: float, long_clean: bool) -> str:
    """Where the change falls: never, long_clean (a clean recording of two hours), prologue (before the fault),
    fault (between its start and its end, both included) or tail (after the fault)."""
    if change is None:
        return "never"
    if long_clean:
        return "long_clean"
    if change.window < start_s / WINDOW_SECONDS:
        return "prologue"
    if change.window <= end_s / WINDOW_SECONDS:
        return "fault"
    return "tail"


def change_row(counts: pd.DataFrame, name: str, run: dict, reference_windows: int, **rule) -> dict:
    """One row of the table of regime changes for the recording `name`.

    run: the entry of the recording in the dataset manifest (n_pre_windows, start_seconds, end_seconds,
    anomaly_type, target, long_clean). The windows of the fault are start_seconds / 10 and end_seconds / 10. A
    recording is a long clean one if the manifest says so or if its name says so."""
    change, n_windows = first_change(counts, reference_windows, **rule)
    long_clean = bool(run.get("long_clean")) or "long_clean" in name
    start_w = (run.get("start_seconds") or 0) / WINDOW_SECONDS
    end_w = (run.get("end_seconds") or 0) / WINDOW_SECONDS
    return dict(run_type=run.get("anomaly_type"), long_clean=long_clean, target=run.get("target"),
                windows=n_windows, reference_windows=reference_windows, start_window=round(start_w, 1),
                end_window=round(end_w, 1), change_window=None if change is None else change.window,
                node=None if change is None else change.node, count=None if change is None else change.count,
                ratio=None if change is None else change.ratio,
                where=where(change, (run.get("start_seconds") or 0), (run.get("end_seconds") or 0), long_clean),
                minutes_after_start=None if change is None or long_clean else round((change.window - start_w) / 6, 1))


def read_counts(session: Path) -> pd.DataFrame:
    """The window and node counts of a recorded session: the aggregated CSV files of the session folder, in name
    order, with the four columns the rule reads."""
    parts = sorted(Path(session).glob("aggregated_*.csv"))
    if not parts:
        raise FileNotFoundError(f"{session}: no aggregated_*.csv")
    return pd.concat([pd.read_csv(f, usecols=["window_id", "node_name", *COUNTS]) for f in parts], ignore_index=True)
