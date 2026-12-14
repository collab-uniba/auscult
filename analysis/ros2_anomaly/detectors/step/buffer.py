"""Reference buffer that stores the history of each observed time series.

Each series has its own ring buffer of (value, timestamp_ns) pairs. The
buffer has a hard cap on its size (FIFO eviction of the oldest samples when
exceeded) and exposes utilities to answer the two questions the detector
cares about:

* How many samples are currently stored for this series?
* How much wall-clock time does that history span?

The first question governs the "N_min_samples" gate: a series with too few
samples cannot be compared against a stable threshold, so L1 stays silent.
The second question governs the "T_max_seconds" cap: if a series is too
slow to accumulate N_min samples, L1 starts flagging anyway after the cap,
rather than waiting indefinitely.

The buffer does not know about estimators or detection logic. It is a
passive storage with eviction semantics.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Iterator


@dataclass(frozen=True, slots=True)
class TimestampedSample:
    """A single observation with an associated wall-clock timestamp."""
    value: float
    timestamp_ns: int


class SeriesBuffer:
    """Ring buffer for a single time series.

    When the capacity is exceeded, the oldest sample is evicted (FIFO).
    This lets the buffer slowly follow legitimate workload drift without
    manual intervention: after enough new samples, old behaviour is
    forgotten.

    Attributes:
        capacity: Maximum number of samples retained.
    """

    __slots__ = ("capacity", "_samples")

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError(f"capacity must be positive, got {capacity}")
        self.capacity = int(capacity)
        self._samples: deque[TimestampedSample] = deque(maxlen=self.capacity)

    def add(self, value: float, timestamp_ns: int) -> None:
        """Append a sample. Oldest is evicted if the buffer is full."""
        self._samples.append(
            TimestampedSample(value=float(value), timestamp_ns=int(timestamp_ns))
        )

    def values(self) -> list[float]:
        """Return the list of stored values in chronological order.

        A fresh list is returned each call so callers can mutate safely.
        Callers who need performance should iterate over ``iter_values``
        instead.
        """
        return [s.value for s in self._samples]

    def iter_values(self) -> Iterator[float]:
        """Iterate over stored values without materialising a list."""
        for sample in self._samples:
            yield sample.value

    def size(self) -> int:
        return len(self._samples)

    def is_empty(self) -> bool:
        return not self._samples

    def oldest_timestamp_ns(self) -> int | None:
        """Timestamp of the oldest stored sample, or None if empty."""
        if not self._samples:
            return None
        return self._samples[0].timestamp_ns

    def newest_timestamp_ns(self) -> int | None:
        """Timestamp of the newest stored sample, or None if empty."""
        if not self._samples:
            return None
        return self._samples[-1].timestamp_ns

    def span_seconds(self) -> float:
        """Wall-clock time span between the oldest and newest samples.

        Returns 0.0 if the buffer has fewer than two samples.
        """
        if len(self._samples) < 2:
            return 0.0
        delta_ns = self._samples[-1].timestamp_ns - self._samples[0].timestamp_ns
        return delta_ns / 1e9

    def clear(self) -> None:
        self._samples.clear()


class ReferenceBuffer:
    """Collection of per-series SeriesBuffer objects, lazily created.

    A new SeriesBuffer is allocated on first write to an unseen series key.
    All buffers share the same capacity. The series key is an arbitrary
    string; the caller decides how to build it (for example
    ``"{node_name}::{metric_name}"``).
    """

    __slots__ = ("capacity", "_series")

    def __init__(self, capacity: int = 2000) -> None:
        if capacity <= 0:
            raise ValueError(f"capacity must be positive, got {capacity}")
        self.capacity = int(capacity)
        self._series: dict[str, SeriesBuffer] = {}

    def add(self, series_key: str, value: float, timestamp_ns: int) -> None:
        """Append a sample to the given series, creating the buffer if needed."""
        buf = self._series.get(series_key)
        if buf is None:
            buf = SeriesBuffer(capacity=self.capacity)
            self._series[series_key] = buf
        buf.add(value, timestamp_ns)

    def get_values(self, series_key: str) -> list[float]:
        """Snapshot of the values currently stored for the given series."""
        buf = self._series.get(series_key)
        if buf is None:
            return []
        return buf.values()

    def size(self, series_key: str) -> int:
        buf = self._series.get(series_key)
        return 0 if buf is None else buf.size()

    def span_seconds(self, series_key: str) -> float:
        buf = self._series.get(series_key)
        return 0.0 if buf is None else buf.span_seconds()

    def has_series(self, series_key: str) -> bool:
        return series_key in self._series

    def series_keys(self) -> list[str]:
        return list(self._series.keys())

    def total_samples(self) -> int:
        return sum(buf.size() for buf in self._series.values())

    def clear(self) -> None:
        for buf in self._series.values():
            buf.clear()
        self._series.clear()
