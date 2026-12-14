"""
Range-based F1 (Tatbul et al., "Precision and Recall for Time Series",
NeurIPS 2018).

PA-F1 is binary per-segment: an anomaly is either fully detected or fully
missed. Range-F1 instead rewards PARTIAL detection, weighting by overlap
ratio. It also separates four orthogonal aspects:

    - existence: was the anomaly detected at all?
    - cardinality: how many predicted ranges overlap each ground-truth range?
    - position: WHERE in the anomaly the detection happened?
    - size: how MUCH of the anomaly was covered?

This implementation uses simple defaults from the paper:
    alpha = 0.0       (no existence reward beyond overlap)
    bias = "flat"     (all positions inside the range are equally important)
    cardinality_fn:   1/n_overlaps (penalise fragmented detection)

Citation: Tatbul, N. et al. "Precision and Recall for Time Series",
Advances in Neural Information Processing Systems 31, NeurIPS 2018.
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


def _segments(y: np.ndarray) -> list[tuple[int, int]]:
    """Return list of (start, end_exclusive) for runs of 1s in y."""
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


def _overlap_size(a: tuple[int, int], b: tuple[int, int]) -> int:
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


def _existence_reward(real: tuple[int, int], preds: list[tuple[int, int]]) -> float:
    return 1.0 if any(_overlap_size(real, p) > 0 for p in preds) else 0.0


def _overlap_reward(
    real: tuple[int, int], preds: list[tuple[int, int]]
) -> tuple[float, int]:
    """Return (overlap_size_total, n_overlapping_predictions)."""
    total = 0
    n_overlap = 0
    for p in preds:
        size = _overlap_size(real, p)
        if size > 0:
            total += size
            n_overlap += 1
    return total, n_overlap


def range_f1(
    y_true,
    y_pred,
    alpha: float = 0.0,
    cardinality_penalty: bool = True,
) -> float:
    """
    Compute range-based F1.

    Args:
        y_true: binary array, 1 = anomaly (ground truth)
        y_pred: binary array, 1 = anomaly (prediction)
        alpha: weight of existence reward in [0, 1]. 0 = pure overlap.
        cardinality_penalty: if True, divide overlap by number of overlapping
                             predicted ranges (penalise fragmentation).

    Returns:
        F1 in [0, 1].
    """
    y_true = _to_binary_array(y_true)
    y_pred = _to_binary_array(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"y_true {y_true.shape} and y_pred {y_pred.shape} must have same length"
        )

    real_segs = _segments(y_true)
    pred_segs = _segments(y_pred)

    if not real_segs and not pred_segs:
        return 1.0
    if not real_segs or not pred_segs:
        return 0.0

    recall_terms = []
    for r in real_segs:
        existence = _existence_reward(r, pred_segs)
        overlap_total, n_overlap = _overlap_reward(r, pred_segs)
        size = max(1, r[1] - r[0])
        overlap_ratio = overlap_total / size
        if cardinality_penalty and n_overlap > 0:
            overlap_ratio = overlap_ratio / n_overlap
        recall_terms.append(alpha * existence + (1 - alpha) * overlap_ratio)
    recall = float(np.mean(recall_terms)) if recall_terms else 0.0

    precision_terms = []
    for p in pred_segs:
        overlap_total, n_overlap = _overlap_reward(p, real_segs)
        size = max(1, p[1] - p[0])
        overlap_ratio = overlap_total / size
        if cardinality_penalty and n_overlap > 0:
            overlap_ratio = overlap_ratio / n_overlap
        precision_terms.append(overlap_ratio)
    precision = float(np.mean(precision_terms)) if precision_terms else 0.0

    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)
