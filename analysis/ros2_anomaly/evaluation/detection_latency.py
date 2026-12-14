"""
Detection latency: time elapsed from the START of a ground-truth anomaly
segment to the FIRST positive prediction inside that segment.

A natural metric for online anomaly detection: how fast does the detector
react? Standard F1 ignores latency entirely; PA-F1 rewards any detection
inside a segment regardless of position.

This module computes:
    - per-anomaly latency (one value per ground-truth segment)
    - aggregate statistics (mean, median, p95) and miss-rate

When an anomaly is never detected, its latency is reported as None and the
miss-rate is incremented. Aggregate statistics are computed only on detected
anomalies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


def _to_binary_array(x) -> np.ndarray:
    arr = np.asarray(x).astype(int)
    if arr.ndim != 1:
        raise ValueError(f"expected 1-D array, got shape {arr.shape}")
    if not np.all(np.isin(arr, [0, 1])):
        raise ValueError("input must be binary (0/1 only)")
    return arr


def _segments(y: np.ndarray) -> list[tuple[int, int]]:
    segs = []
    in_seg = False
    seg_start = 0
    for i, v in enumerate(y):
        if v == 1 and not in_seg:
            in_seg = True
            seg_start = i
        elif v == 0 and in_seg:
            in_seg = False
            segs.append((seg_start, i))
    if in_seg:
        segs.append((seg_start, len(y)))
    return segs


@dataclass(frozen=True)
class LatencyResult:
    per_anomaly_seconds: list[Optional[float]]
    n_anomalies: int
    n_detected: int
    n_missed: int
    miss_rate: float
    mean_seconds: Optional[float]
    median_seconds: Optional[float]
    p95_seconds: Optional[float]


def detection_latency(
    y_true,
    y_pred,
    window_size_s: float,
) -> LatencyResult:
    """
    Compute detection latency per anomaly segment + aggregates.

    Args:
        y_true: binary array, 1 = anomaly (per-window ground truth)
        y_pred: binary array, 1 = anomaly (per-window prediction)
        window_size_s: width of one window in seconds (collector default 10s)

    Returns:
        LatencyResult with per-anomaly latencies and aggregate stats.
        For never-detected anomalies the per-anomaly value is None.
    """
    y_true = _to_binary_array(y_true)
    y_pred = _to_binary_array(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"y_true {y_true.shape} and y_pred {y_pred.shape} must have same length"
        )
    if window_size_s <= 0:
        raise ValueError(f"window_size_s must be > 0, got {window_size_s}")

    segs = _segments(y_true)
    per: list[Optional[float]] = []
    for start, end in segs:
        first_hit = None
        for i in range(start, end):
            if y_pred[i] == 1:
                first_hit = i
                break
        if first_hit is None:
            per.append(None)
        else:
            per.append((first_hit - start) * window_size_s)

    detected = [v for v in per if v is not None]
    n = len(per)
    n_det = len(detected)
    n_miss = n - n_det

    return LatencyResult(
        per_anomaly_seconds=per,
        n_anomalies=n,
        n_detected=n_det,
        n_missed=n_miss,
        miss_rate=n_miss / n if n > 0 else 0.0,
        mean_seconds=float(np.mean(detected)) if detected else None,
        median_seconds=float(np.median(detected)) if detected else None,
        p95_seconds=float(np.percentile(detected, 95)) if detected else None,
    )
