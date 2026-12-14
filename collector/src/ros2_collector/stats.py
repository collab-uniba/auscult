"""
Statistical helper functions for window aggregation.

These functions are called by WindowFlusher when computing aggregated
metrics from raw sample lists. They handle empty lists gracefully
(returning 0.0) to avoid crashes on windows with missing data.
"""

import math
from datetime import datetime, timezone


def percentile(data: list, p: float) -> float:
    """Compute the p-th percentile using linear interpolation.

    Args:
        data: List of numeric values (unsorted, may be empty).
        p: Percentile to compute (0-100). E.g., 95 for P95.

    Returns:
        The p-th percentile value, or 0.0 if data is empty.
    """
    if not data:
        return 0.0
    sorted_data = sorted(data)
    k = (len(sorted_data) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_data[int(k)]
    # Linear interpolation between adjacent elements
    return sorted_data[f] * (c - k) + sorted_data[c] * (k - f)


def safe_mean(data: list) -> float:
    """Compute mean, returning 0.0 for empty lists."""
    return sum(data) / len(data) if data else 0.0


def safe_std(data: list) -> float:
    """Compute sample standard deviation, returning 0.0 for <2 elements."""
    if len(data) < 2:
        return 0.0
    m = safe_mean(data)
    return math.sqrt(sum((x - m) ** 2 for x in data) / (len(data) - 1))


def safe_max(data: list) -> float:
    """Return max of list, or 0.0 if empty."""
    return max(data) if data else 0.0


def safe_min(data: list) -> float:
    """Return min of list, or 0.0 if empty."""
    return min(data) if data else 0.0


def ns_to_iso(ns: int) -> str:
    """Convert nanosecond wall-clock timestamp to ISO 8601 UTC string.

    Example: 1712345678000000000 → "2024-04-05T18:21:18+00:00"
    """
    dt = datetime.fromtimestamp(ns / 1e9, tz=timezone.utc)
    return dt.isoformat()
