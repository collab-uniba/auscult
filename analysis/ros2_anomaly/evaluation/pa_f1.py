"""
Point-Adjusted F1 (Xu et al., "Unsupervised Anomaly Detection via Variational
Auto-Encoder for Seasonal KPIs in Web Applications", WWW 2018).

Standard F1 on time-series anomaly detection penalises a detector that flags
only part of an anomaly segment. Point-Adjusted F1 fixes this: if any point
inside a ground-truth anomaly segment is flagged, ALL points in that segment
are counted as true positives. This matches the practical use case where
operators only need ONE alert per anomaly to react.

PA-F1 is the de-facto standard in the streaming anomaly detection literature
(Siffer 2017, Su 2019, Audibert 2020, etc.).
"""

from __future__ import annotations

import numpy as np


def _to_binary_array(x) -> np.ndarray:
    arr = np.asarray(x).astype(int)
    if arr.ndim != 1:
        raise ValueError(f"expected 1-D array, got shape {arr.shape}")
    if not np.all(np.isin(arr, [0, 1])):
        raise ValueError("input must be binary (0/1 only)")
    return arr


def point_adjust(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """
    Apply point-adjustment to y_pred: any segment of consecutive 1s in y_true
    that overlaps at least one 1 in y_pred becomes entirely 1 in the output.

    Returns the adjusted prediction array (does not modify y_pred in place).
    """
    y_true = _to_binary_array(y_true)
    y_pred = _to_binary_array(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"y_true {y_true.shape} and y_pred {y_pred.shape} must have same length"
        )

    adjusted = y_pred.copy()
    in_segment = False
    seg_start = -1
    for i in range(len(y_true)):
        if y_true[i] == 1 and not in_segment:
            in_segment = True
            seg_start = i
        elif y_true[i] == 0 and in_segment:
            in_segment = False
            if np.any(y_pred[seg_start:i] == 1):
                adjusted[seg_start:i] = 1
    if in_segment and np.any(y_pred[seg_start:] == 1):
        adjusted[seg_start:] = 1

    return adjusted


def pa_f1(y_true, y_pred) -> float:
    """
    Compute Point-Adjusted F1.

    Args:
        y_true: binary array, 1 = anomaly (ground truth)
        y_pred: binary array, 1 = anomaly (prediction)

    Returns:
        F1 score in [0, 1] after point-adjustment of y_pred.
        Returns 0.0 if there are no true anomalies (precision/recall undefined).
    """
    y_true = _to_binary_array(y_true)
    y_pred = _to_binary_array(y_pred)

    adjusted = point_adjust(y_true, y_pred)

    tp = int(np.sum((y_true == 1) & (adjusted == 1)))
    fp = int(np.sum((y_true == 0) & (adjusted == 1)))
    fn = int(np.sum((y_true == 1) & (adjusted == 0)))

    if tp + fp == 0 or tp + fn == 0:
        return 0.0

    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)
