"""Lead time of one detector over another, on the same fault.

This is the metric the sequential level needs, and none of the metrics already in the repository replaces it. VUS-PR, PA-F1 and range-F1 answer "which windows did you flag"; ``detection_latency`` answers "how long did you take". None of the three answers the question L3 exists for, which is "how much BEFORE L1", and that is a paired question: it is about two detectors on the same segment, not about one detector in absolute terms.

The case that makes the metric delicate is the slowly rising fault. There the two detectors almost always both fire (the ramp eventually leaves the band on its own and L1 catches it anyway) and the whole value of the sequential level lies in the minutes between the two instants. An unpaired comparison loses it: two mean latencies computed on different sets of segments cannot be subtracted.

SIGN CONVENTION: positive lead time = the challenger flagged BEFORE the reference. It is the direction we hope L3 goes against L1.

Missed detections are not passed off as infinite lead time. A segment where the reference never fires and the challenger does has no numeric lead time: it ends up in ``n_challenger_only`` and stays out of the statistics. It is exactly the count that, absorbed into a mean, produces "gains" that do not exist.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np


def _to_binary_array(x) -> np.ndarray:
    arr = np.asarray(x).astype(int)
    if arr.ndim != 1:
        raise ValueError(f"expected a one-dimensional sequence, got {arr.shape}")
    if not np.all(np.isin(arr, [0, 1])):
        raise ValueError("expected only 0/1 values")
    return arr


def _segments(y: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous runs of 1 as [start, end) pairs."""
    out: list[tuple[int, int]] = []
    start: int | None = None
    for i, v in enumerate(y):
        if v == 1 and start is None:
            start = i
        elif v == 0 and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(y)))
    return out


def _first_hit(y_pred: np.ndarray, start: int, end: int) -> Optional[int]:
    """Index of the first positive inside [start, end), None if there is none."""
    for i in range(start, end):
        if y_pred[i] == 1:
            return i
    return None


@dataclass(frozen=True)
class LeadTimeResult:
    """Lead time of the challenger over the reference, segment by segment.

    ``per_segment_seconds`` has one element per ground-truth segment: the value is the lead time in seconds when BOTH detected, None otherwise. The aggregate statistics are computed only on the segments with both detections, which are the only ones where the difference is defined.
    """

    per_segment_seconds: list[Optional[float]]
    n_segments: int
    n_both: int
    n_challenger_only: int
    n_reference_only: int
    n_neither: int
    mean_seconds: Optional[float]
    median_seconds: Optional[float]
    min_seconds: Optional[float]
    max_seconds: Optional[float]
    # Fraction of segments, among those with both detections, where the
    # challenger arrived STRICTLY first. More honest than the mean when the
    # segments are few: it says how often it won, not by how much.
    challenger_first_share: Optional[float]


# The field names of LeadTimeResult as they leave the process: the Slow Drift run writes asdict(result) into its run
# summary as columns `<prefix>__<field>`, so these names are part of its outputs.
LEGACY_FIELD_NAMES = {
    "per_segment_seconds": "per_segment_seconds",
    "n_segments": "n_segments",
    "n_both": "n_both",
    "n_challenger_only": "n_only_challenger",
    "n_reference_only": "n_only_reference",
    "n_neither": "n_none",
    "mean_seconds": "seconds_mean",
    "median_seconds": "seconds_median",
    "min_seconds": "min_seconds",
    "max_seconds": "max_seconds",
    "challenger_first_share": "share_challenger_before",
}


def legacy_asdict(result: LeadTimeResult) -> dict:
    """asdict(result) with the field names of the frozen code, in the same order."""
    return {LEGACY_FIELD_NAMES[k]: v for k, v in asdict(result).items()}


def lead_time(
    y_true,
    y_pred_challenger,
    y_pred_reference,
    window_size_s: float,
) -> LeadTimeResult:
    """Paired lead time of the challenger over the reference.

    Args:
        y_true: per-window ground truth, 1 = anomaly.
        y_pred_challenger: predictions of the detector whose lead time is measured (typically L3).
        y_pred_reference: predictions of the comparison detector (typically L1, or per-window L2).
        window_size_s: duration of one window in seconds.

    Returns:
        LeadTimeResult. Positive lead time = the challenger flagged first.

    The first positive is searched INSIDE the ground-truth segment, as in ``detection_latency``: an alarm before the fault starts is a false positive, not a lead, and counting it as a merit would reward the detector that always fires.
    """
    y_true = _to_binary_array(y_true)
    y_ch = _to_binary_array(y_pred_challenger)
    y_ref = _to_binary_array(y_pred_reference)
    if not (y_true.shape == y_ch.shape == y_ref.shape):
        raise ValueError(
            f"different lengths: ground truth {y_true.shape}, challenger {y_ch.shape}, "
            f"reference {y_ref.shape}"
        )
    if window_size_s <= 0:
        raise ValueError(f"window_size_s must be > 0, got {window_size_s}")

    per: list[Optional[float]] = []
    n_both = n_ch_only = n_ref_only = n_neither = 0

    for start, end in _segments(y_true):
        h_ch = _first_hit(y_ch, start, end)
        h_ref = _first_hit(y_ref, start, end)
        if h_ch is not None and h_ref is not None:
            n_both += 1
            per.append((h_ref - h_ch) * window_size_s)
        else:
            per.append(None)
            if h_ch is not None:
                n_ch_only += 1
            elif h_ref is not None:
                n_ref_only += 1
            else:
                n_neither += 1

    values = [v for v in per if v is not None]
    if values:
        arr = np.asarray(values, dtype=float)
        mean = float(arr.mean())
        median = float(np.median(arr))
        vmin, vmax = float(arr.min()), float(arr.max())
        share = float((arr > 0).mean())
    else:
        mean = median = vmin = vmax = share = None

    return LeadTimeResult(
        per_segment_seconds=per,
        n_segments=len(per),
        n_both=n_both,
        n_challenger_only=n_ch_only,
        n_reference_only=n_ref_only,
        n_neither=n_neither,
        mean_seconds=mean,
        median_seconds=median,
        min_seconds=vmin,
        max_seconds=vmax,
        challenger_first_share=share,
    )
