"""
Ground-truth labelling for L1 experimental output.

Given an L1 gating.csv (one row per (series, window)) plus a list of
anomaly intervals expressed in window_id ranges, produce:

    - labels.csv: one row per window_id with columns (window_id, label)
                  where label=1 if the window falls inside any anomaly interval
    - metrics.json: PA-F1, range-F1, latency stats, FPR, raw counts

The "is_clean" aggregation policy across series within the same window:
    a window is "predicted anomalous" if AT LEAST ONE series is dirty.
This matches the gating semantics of L1 (a single dirty series flags the
window for L2 exclusion).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.evaluation.detection_latency import detection_latency
from ros2_anomaly.evaluation.pa_f1 import pa_f1
from ros2_anomaly.evaluation.range_f1 import range_f1


@dataclass(frozen=True)
class LabelMetrics:
    n_windows: int
    n_anomaly_windows: int
    n_predicted_anomaly_windows: int
    min_dirty_series: int
    pa_f1: float
    range_f1: float
    fpr: float
    n_anomaly_segments: int
    n_detected_segments: int
    n_missed_segments: int
    detection_miss_rate: float
    latency_mean_seconds: float | None
    latency_median_seconds: float | None
    latency_p95_seconds: float | None
    per_segment_latency_seconds: list[float | None]


def parse_intervals(spec: str) -> list[tuple[int, int]]:
    """
    Parse an interval specification string into a list of (start, end_inclusive) tuples.

    Examples:
        "150-180"           -> [(150, 180)]
        "150-180,250-260"   -> [(150, 180), (250, 260)]
        ""                  -> []
    """
    spec = (spec or "").strip()
    if not spec:
        return []
    out: list[tuple[int, int]] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" not in part:
            raise ValueError(f"interval '{part}' missing '-'")
        a, b = part.split("-", 1)
        start = int(a.strip())
        end = int(b.strip())
        if end < start:
            raise ValueError(f"interval '{part}' has end < start")
        out.append((start, end))
    return out


def time_range_to_window_ids(
    start_seconds: float,
    end_seconds: float,
    window_size_s: float = 10.0,
) -> tuple[int, int]:
    """
    Convert a time interval (seconds from L1 session start) to window_id range.

    L1 numbers windows from 0 at the start of the live (or batch) data, so
    knowing the offset in seconds is enough; no absolute timestamp needed.

    Args:
        start_seconds: anomaly onset, seconds from start of L1 session
        end_seconds: anomaly end (inclusive), seconds from start of L1 session
        window_size_s: collector window width (default 10s)

    Returns:
        (start_window_id, end_window_id) inclusive
    """
    if window_size_s <= 0:
        raise ValueError(f"window_size_s must be > 0, got {window_size_s}")
    if end_seconds < start_seconds:
        raise ValueError(
            f"end_seconds {end_seconds} < start_seconds {start_seconds}"
        )
    start_wid = int(start_seconds // window_size_s)
    end_wid = int(end_seconds // window_size_s)
    return start_wid, end_wid


def parse_time_intervals(
    spec: str,
    window_size_s: float = 10.0,
) -> list[tuple[int, int]]:
    """
    Parse a time-range specification (in seconds) into a list of window_id intervals.

    Examples (with window_size_s=10):
        "300-360"           -> [(30, 36)]
        "300-360,500-510"   -> [(30, 36), (50, 51)]
        ""                  -> []
    """
    spec = (spec or "").strip()
    if not spec:
        return []
    out: list[tuple[int, int]] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" not in part:
            raise ValueError(f"time interval '{part}' missing '-'")
        a, b = part.split("-", 1)
        start_s = float(a.strip())
        end_s = float(b.strip())
        out.append(time_range_to_window_ids(start_s, end_s, window_size_s))
    return out


def load_anomaly_log(log_path: Path, window_size_s: float = 10.0) -> list[tuple[int, int]]:
    """
    Read an anomaly_log.json (produced by anomaly_injector.py in Phase 3+)
    and return the corresponding window_id intervals.

    Expected JSON schema (one or many entries):
        {
          "anomalies": [
            {
              "anomaly_type": "cpu_burst_60s",
              "start_seconds_from_session": 300.0,
              "end_seconds_from_session": 360.0,
              "command": "stress-ng --cpu 4 --timeout 60"
            },
            ...
          ]
        }

    For backward-compatibility, also accepts a single object (no "anomalies"
    list) describing one anomaly.
    """
    import json as _json

    with log_path.open() as f:
        data = _json.load(f)
    entries = data.get("anomalies", [data]) if isinstance(data, dict) else data
    out: list[tuple[int, int]] = []
    for e in entries:
        s = float(e["start_seconds_from_session"])
        t = float(e["end_seconds_from_session"])
        out.append(time_range_to_window_ids(s, t, window_size_s))
    return out


def _aggregate_gating_per_window(
    gating_df: pd.DataFrame,
    min_dirty_series: int = 1,
) -> pd.DataFrame:
    """
    Reduce a gating.csv (rows = (series, window)) to one row per window_id.

    A window is "predicted_dirty" if AT LEAST `min_dirty_series` series are
    dirty (is_clean=0) in that window.

    Output columns: window_id, n_dirty_series, predicted_dirty.

    Args:
        gating_df: DataFrame loaded from gating.csv (must have window_id, is_clean).
        min_dirty_series: aggregation threshold. K=1 (default) is the strict policy
            that matches L1's gating semantics for L2 (any dirty series excludes
            the window). K>1 is more lenient: only call the window dirty if at
            least K independent series flag together.
    """
    required = {"window_id", "is_clean"}
    if not required.issubset(gating_df.columns):
        raise ValueError(
            f"gating df missing required columns: {required - set(gating_df.columns)}"
        )
    if min_dirty_series < 1:
        raise ValueError(f"min_dirty_series must be >= 1, got {min_dirty_series}")

    n_dirty = (
        gating_df.assign(_dirty=(gating_df["is_clean"] == 0).astype(int))
        .groupby("window_id")["_dirty"]
        .sum()
        .reset_index(name="n_dirty_series")
    )
    n_dirty["predicted_dirty"] = (
        n_dirty["n_dirty_series"] >= min_dirty_series
    ).astype(int)
    return n_dirty[["window_id", "n_dirty_series", "predicted_dirty"]].sort_values(
        "window_id"
    )


def label_windows(
    gating_csv: Path,
    anomaly_intervals: list[tuple[int, int]],
    window_size_s: float = 10.0,
    min_dirty_series: int = 1,
) -> tuple[pd.DataFrame, LabelMetrics]:
    """
    Build labels.csv DataFrame and compute metrics.

    Args:
        gating_csv: path to L1 gating.csv
        anomaly_intervals: list of (start_window_id, end_window_id_inclusive)
        window_size_s: window width for latency conversion (default 10s)
        min_dirty_series: aggregation threshold for per-window dirty calling.
            K=1 (default) = strict (matches L1 gating semantics).
            K>1 = lenient (window is dirty only if K+ series flag together).

    Returns:
        (labels_df, metrics) where labels_df has columns
        [window_id, label, predicted_dirty, n_dirty_series]
    """
    gating_df = pd.read_csv(gating_csv)
    per_window = _aggregate_gating_per_window(
        gating_df, min_dirty_series=min_dirty_series
    )

    window_ids = per_window["window_id"].values.astype(int)
    n = len(window_ids)
    if n == 0:
        raise ValueError(f"no rows in {gating_csv}")

    label = np.zeros(n, dtype=int)
    for start, end in anomaly_intervals:
        mask = (window_ids >= start) & (window_ids <= end)
        label[mask] = 1

    pred = per_window["predicted_dirty"].values.astype(int)
    n_dirty = per_window["n_dirty_series"].values.astype(int)

    labels_df = pd.DataFrame(
        {
            "window_id": window_ids,
            "label": label,
            "predicted_dirty": pred,
            "n_dirty_series": n_dirty,
        }
    )

    pa = pa_f1(label, pred)
    rf = range_f1(label, pred)
    lat = detection_latency(label, pred, window_size_s=window_size_s)

    n_pos = int(label.sum())
    n_neg = n - n_pos
    fp = int(((label == 0) & (pred == 1)).sum())
    fpr = fp / n_neg if n_neg > 0 else 0.0

    metrics = LabelMetrics(
        n_windows=n,
        n_anomaly_windows=n_pos,
        n_predicted_anomaly_windows=int(pred.sum()),
        min_dirty_series=min_dirty_series,
        pa_f1=pa,
        range_f1=rf,
        fpr=fpr,
        n_anomaly_segments=lat.n_anomalies,
        n_detected_segments=lat.n_detected,
        n_missed_segments=lat.n_missed,
        detection_miss_rate=lat.miss_rate,
        latency_mean_seconds=lat.mean_seconds,
        latency_median_seconds=lat.median_seconds,
        latency_p95_seconds=lat.p95_seconds,
        per_segment_latency_seconds=list(lat.per_anomaly_seconds),
    )
    return labels_df, metrics


def main() -> None:
    """CLI entry point: python -m ros2_anomaly.evaluation.labeller ..."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Label L1 gating.csv with ground truth and compute metrics"
    )
    parser.add_argument("--gating", type=Path, required=True, help="path to gating.csv")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--anomaly-windows",
        type=str,
        default="",
        help="comma-separated WINDOW_ID intervals, e.g. '150-180' (inclusive). Empty = no anomalies.",
    )
    group.add_argument(
        "--anomaly-time-range",
        type=str,
        default="",
        help="comma-separated TIME intervals in seconds from session start, e.g. '300-360'. Converted to window_ids using --window-size-s.",
    )
    group.add_argument(
        "--anomaly-log",
        type=Path,
        default=None,
        help="path to anomaly_log.json produced by anomaly_injector.py (Phase 3+).",
    )
    parser.add_argument("--window-size-s", type=float, default=10.0)
    parser.add_argument(
        "--min-dirty-series",
        type=int,
        default=1,
        help=(
            "Aggregation threshold K: a window is 'predicted dirty' if at least "
            "K series flag together. K=1 (default) is strict (any series dirty), "
            "matching L1 gating semantics. K>1 is lenient and reduces FPR on "
            "noisy multivariate data."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="output directory; labels.csv and metrics.json will be written here",
    )
    args = parser.parse_args()

    if args.anomaly_log is not None:
        intervals = load_anomaly_log(args.anomaly_log, window_size_s=args.window_size_s)
    elif args.anomaly_time_range:
        intervals = parse_time_intervals(args.anomaly_time_range, window_size_s=args.window_size_s)
    else:
        intervals = parse_intervals(args.anomaly_windows)

    labels_df, metrics = label_windows(
        gating_csv=args.gating,
        anomaly_intervals=intervals,
        window_size_s=args.window_size_s,
        min_dirty_series=args.min_dirty_series,
    )

    args.output.mkdir(parents=True, exist_ok=True)
    labels_df.to_csv(args.output / "labels.csv", index=False)
    with (args.output / "metrics.json").open("w") as f:
        json.dump(asdict(metrics), f, indent=2)

    print(f"Wrote {args.output / 'labels.csv'} ({len(labels_df)} rows)")
    print(f"Wrote {args.output / 'metrics.json'}")
    print(f"  PA-F1     = {metrics.pa_f1:.4f}")
    print(f"  Range-F1  = {metrics.range_f1:.4f}")
    print(f"  FPR       = {metrics.fpr:.4f}")
    print(
        f"  Detected  = {metrics.n_detected_segments}/{metrics.n_anomaly_segments} segments"
    )
    if metrics.latency_median_seconds is not None:
        print(f"  Latency   = median {metrics.latency_median_seconds:.1f}s, mean {metrics.latency_mean_seconds:.1f}s")


if __name__ == "__main__":
    main()
