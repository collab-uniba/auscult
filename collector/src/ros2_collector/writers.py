"""
Rolling CSV file writer.

Manages output CSV files with automatic rotation. When rolling_minutes
elapses, the current file is closed and a new one is opened with an
incremented index: aggregated_000.csv → aggregated_001.csv → ...

Each file gets a header row on creation. Rows are flushed every 100
writes for crash safety.
"""

import csv
import logging
import time
from pathlib import Path

log = logging.getLogger("ros2_collector")


class RollingCSVWriter:
    """Writes CSV rows with automatic file rotation."""

    def __init__(self, output_dir: Path, prefix: str, columns: list,
                 rolling_minutes: int):
        """
        Args:
            output_dir: Directory to write files into.
            prefix: File name prefix (e.g. "aggregated" → aggregated_000.csv).
            columns: List of column names (written as header).
            rolling_minutes: Rotate file after N minutes. 0 = no rotation.
        """
        self.output_dir = output_dir
        self.prefix = prefix
        self.columns = columns
        self.rolling_minutes = rolling_minutes
        self.file_index = 0
        self.rows_written = 0
        self._file = None
        self._writer = None
        self._file_start_time = None
        self._current_path = None
        self._open_new_file()

    def write_row(self, row: dict):
        """Write a single row, rotating file if needed."""
        if self._should_rotate():
            self._rotate()
        self._writer.writerow(row)
        self.rows_written += 1
        if self.rows_written % 100 == 0:
            self._file.flush()

    def write_rows(self, rows: list[dict]):
        """Write multiple rows."""
        for row in rows:
            self.write_row(row)

    def close(self):
        """Flush and close the current file."""
        if self._file and not self._file.closed:
            self._file.flush()
            self._file.close()
            log.info("Closed %s (%d rows)", self._current_path, self.rows_written)

    @property
    def files_written(self) -> int:
        """Total number of files created (including current)."""
        return self.file_index + 1

    # ── Private ──

    def _open_new_file(self):
        self._current_path = self.output_dir / f"{self.prefix}_{self.file_index:03d}.csv"
        self._file = open(self._current_path, "w", newline="")
        self._writer = csv.DictWriter(
            self._file, fieldnames=self.columns, extrasaction="ignore"
        )
        self._writer.writeheader()
        self._file_start_time = time.time()
        log.info("Opened %s", self._current_path)

    def _should_rotate(self) -> bool:
        if self.rolling_minutes <= 0:
            return False
        elapsed = time.time() - self._file_start_time
        return elapsed >= self.rolling_minutes * 60

    def _rotate(self):
        self.close()
        self.file_index += 1
        self.rows_written = 0
        self._open_new_file()
