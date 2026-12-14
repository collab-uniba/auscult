"""Minimal synthetic-injection harness.

Pure functions: each takes a WIDE DataFrame of clean windows
(window_id, node_name, metric columns), returns a MODIFIED COPY plus a
ground-truth DataFrame; the input is never mutated. Used by the tests
and by the future label-free model selection (AutoTSAD recipe).

Ground truth format: one row per injected (window, node, metric) cell,
columns ``GROUND_TRUTH_COLUMNS``.
"""

from __future__ import annotations

import math
from typing import Sequence

import pandas as pd

GROUND_TRUTH_COLUMNS = ("window_id", "node_name", "metric", "kind")


def _validate(df: pd.DataFrame, node_name: str, metric: str) -> None:
    for col in ("window_id", "node_name"):
        if col not in df.columns:
            raise ValueError(f"input frame missing column '{col}'")
    if metric not in df.columns:
        raise ValueError(f"metric column '{metric}' not in frame")
    if not (df["node_name"] == node_name).any():
        raise ValueError(f"node '{node_name}' not in frame")


def _ground_truth(rows: pd.DataFrame, metric: str, kind: str) -> pd.DataFrame:
    gt = rows[["window_id", "node_name"]].copy()
    gt["metric"] = metric
    gt["kind"] = kind
    return gt[list(GROUND_TRUTH_COLUMNS)].reset_index(drop=True)


def inject_spike(
    df: pd.DataFrame,
    node_name: str,
    metric: str,
    windows: Sequence[int],
    magnitude: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add ``magnitude`` to (node, metric) at the given windows."""
    _validate(df, node_name, metric)
    out = df.copy()
    sel = (out["node_name"] == node_name) & (out["window_id"].isin(set(windows)))
    out.loc[sel, metric] = out.loc[sel, metric] + magnitude
    return out, _ground_truth(out.loc[sel], metric, "spike")


def inject_level_shift(
    df: pd.DataFrame,
    node_name: str,
    metric: str,
    start_window: int,
    magnitude: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add ``magnitude`` to (node, metric) from ``start_window`` onward."""
    _validate(df, node_name, metric)
    out = df.copy()
    sel = (out["node_name"] == node_name) & (out["window_id"] >= start_window)
    out.loc[sel, metric] = out.loc[sel, metric] + magnitude
    return out, _ground_truth(out.loc[sel], metric, "level_shift")


def inject_ramp(
    df: pd.DataFrame,
    node_name: str,
    metric: str,
    start_window: int,
    slope: float,
    end_window: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Linear ramp (the creep case): += slope * (w - start_window + 1).

    ``slope`` is in metric units per window; the ramp holds until
    ``end_window`` (inclusive) or the end of the session.
    """
    _validate(df, node_name, metric)
    out = df.copy()
    sel = (out["node_name"] == node_name) & (out["window_id"] >= start_window)
    if end_window is not None:
        sel &= out["window_id"] <= end_window
    steps = out.loc[sel, "window_id"] - start_window + 1
    out.loc[sel, metric] = out.loc[sel, metric] + slope * steps
    return out, _ground_truth(out.loc[sel], metric, "ramp")


def inject_correlated_tail(
    df: pd.DataFrame,
    targets: Sequence[tuple[str, str]],
    slope: float,
    tail_fraction: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Correlated contamination in the SESSION TAIL (the creep-in-the-
    training-set case that no paper tests).

    A common ramp of ``slope`` units/window is applied to every
    (node_name, metric) pair in ``targets`` over the last
    ``tail_fraction`` of the observed windows.
    """
    if not 0 < tail_fraction <= 1:
        raise ValueError(f"tail_fraction must be in (0,1], got {tail_fraction}")
    if not targets:
        raise ValueError("need at least one (node, metric) target")
    for node_name, metric in targets:
        _validate(df, node_name, metric)
    windows = sorted(df["window_id"].unique())
    n_tail = max(1, math.ceil(tail_fraction * len(windows)))
    start_window = windows[-n_tail]

    out = df.copy()
    gts = []
    for node_name, metric in targets:
        sel = (out["node_name"] == node_name) & (out["window_id"] >= start_window)
        steps = out.loc[sel, "window_id"] - start_window + 1
        out.loc[sel, metric] = out.loc[sel, metric] + slope * steps
        gts.append(_ground_truth(out.loc[sel], metric, "correlated_tail"))
    gt = pd.concat(gts, ignore_index=True)
    return out, gt
