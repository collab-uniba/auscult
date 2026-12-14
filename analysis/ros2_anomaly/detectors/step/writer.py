"""Output writers: alert stream and gating matrix.

Both writers produce rolling-friendly CSV files (header written once at
open, rows appended and flushed eagerly so downstream consumers can tail
the file in near-real-time).

The alert writer receives flagged detection results, one row per flag.
The gating writer receives gating entries, one row per (series, window)
pair that was observed.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import TextIO

from .detector import DetectionResult, GatingEntry, Reason


_ALERT_COLUMNS = [
    "window_id",
    "window_start_ns",
    "node_name",
    "metric",
    "series_key",
    "value",
    "lower_bound",
    "upper_bound",
    "reason",
]


_GATING_COLUMNS = [
    "window_id",
    "series_key",
    "node_name",
    "metric",
    "value",
    "is_clean",
    "violations_count",
]


class _BaseCsvWriter:
    """Shared append-and-flush behaviour."""

    def __init__(self, path: Path, columns: list[str]) -> None:
        self.path = Path(path)
        self.columns = columns
        self._fh: TextIO | None = None
        self._writer: csv.DictWriter | None = None

    def open(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        existed = self.path.exists() and self.path.stat().st_size > 0
        self._fh = self.path.open("a", encoding="utf-8", newline="")
        self._writer = csv.DictWriter(self._fh, fieldnames=self.columns)
        if not existed:
            self._writer.writeheader()
            self._fh.flush()

    def close(self) -> None:
        if self._fh is not None:
            self._fh.flush()
            self._fh.close()
            self._fh = None
            self._writer = None

    def _write_row(self, row: dict[str, object]) -> None:
        if self._writer is None or self._fh is None:
            raise RuntimeError("Writer is not open")
        # Coerce to the expected column set to avoid DictWriter errors on
        # extra keys, and to ensure missing keys become empty strings.
        safe = {col: row.get(col, "") for col in self.columns}
        self._writer.writerow(safe)
        self._fh.flush()

    def __enter__(self) -> "_BaseCsvWriter":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class AlertWriter(_BaseCsvWriter):
    """Streams flagged detection results to a CSV file."""

    def __init__(self, path: Path) -> None:
        super().__init__(path=path, columns=list(_ALERT_COLUMNS))

    def write(self, result: DetectionResult, *, window_start_ns: int) -> None:
        if not result.is_flagged:
            return
        self._write_row(
            {
                "window_id": result.window_id,
                "window_start_ns": window_start_ns,
                "node_name": result.node_name,
                "metric": result.metric,
                "series_key": result.series_key,
                "value": _format_float(result.value),
                "lower_bound": _format_float(result.lower_bound),
                "upper_bound": _format_float(result.upper_bound),
                "reason": result.reason.value if isinstance(result.reason, Reason)
                else str(result.reason),
            }
        )


class GatingWriter(_BaseCsvWriter):
    """Streams per-series gating entries to a CSV file."""

    def __init__(self, path: Path) -> None:
        super().__init__(path=path, columns=list(_GATING_COLUMNS))

    def write(self, entry: GatingEntry) -> None:
        self._write_row(
            {
                "window_id": entry.window_id,
                "series_key": entry.series_key,
                "node_name": entry.node_name,
                "metric": entry.metric,
                "value": _format_float(entry.value),
                "is_clean": int(entry.is_clean),
                "violations_count": entry.violations_count,
            }
        )


def _format_float(value: float | None) -> str:
    """Consistent float rendering for CSV output.

    Using a fixed repr keeps downstream parsing straightforward and avoids
    locale-dependent formatting.
    """
    if value is None:
        return ""
    return f"{value:.6g}"
