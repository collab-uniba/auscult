"""Sequential reader for the collector's rolling CSV output.

The collector writes into a session directory (``traces/session_<ts>/``)
and produces a sequence of files named ``aggregated_000.csv``,
``aggregated_001.csv``, etc. Each file contains a header row and one
data row per (node, window). Rotation happens when a size threshold is
reached, which is opaque to L1.

This reader polls the directory and yields rows in order across the
ENTIRE sequence of files (not just the latest one), handling four cases
transparently:

1. No files yet: returns nothing, caller will retry.
2. First poll with files present (typical batch mode): starts at
   ``aggregated_000.csv`` and advances through every file in lexicographic
   order, yielding all rows.
3. Current file grew: yields the new complete lines appended since the
   last read.
4. Rotation while reading: when a newer file appears, the reader first
   finishes the current file (no data loss), then advances. Both batch
   and live mode work the same way; live just adds the polling latency.

The reader is deliberately polling-based rather than inotify-based
because the latency bar (2-5 seconds end-to-end) is loose and polling
removes a platform dependency. The poll interval is controlled by the
caller.

The reader never consumes a partial (non-newline-terminated) line; such
a line is kept pending until the collector finishes writing it.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator


@dataclass(slots=True)
class RollingCsvRow:
    """One row yielded by the reader.

    Attributes:
        source_file: Absolute path of the file the row was read from.
        fields: Mapping from header name to cell value as a string. All
            values are strings; type coercion is the caller's job.
    """
    source_file: Path
    fields: dict[str, str]


class RollingCsvReader:
    """Polling-based reader for a sequence of CSV files with shared schema.

    Args:
        directory: Directory to scan for CSV files.
        prefix: Filename prefix. A file qualifies if its stem starts with
            ``"{prefix}_"`` (the suffix after the underscore is a rotation
            index that is compared lexicographically).
    """

    def __init__(self, directory: Path | str, prefix: str) -> None:
        self.directory = Path(directory)
        self.prefix = prefix
        self._current_file: Path | None = None
        self._byte_position: int = 0
        self._headers: list[str] | None = None

    def poll(self) -> Iterator[RollingCsvRow]:
        """Yield new rows available since the last poll, across all files.

        On first poll, starts at the EARLIEST matching file and walks the
        whole sequence in order. On later polls, resumes from the
        last-known byte position. When a file has been fully consumed and
        a newer one exists, advances to it (no data lost, regardless of
        batch vs live mode).
        """
        files = self._find_all_files()
        if not files:
            return

        if self._current_file is None:
            self._current_file = files[0]
            self._byte_position = 0
            self._headers = None

        try:
            idx = files.index(self._current_file)
        except ValueError:
            # Current file has been removed (unusual; collector cleanup).
            # Restart from the earliest available file.
            idx = 0
            self._current_file = files[0]
            self._byte_position = 0
            self._headers = None

        while idx < len(files):
            path = files[idx]
            if path != self._current_file:
                self._current_file = path
                self._byte_position = 0
                self._headers = None

            yielded_eof = yield from self._read_one_file(path)
            if not yielded_eof:
                # Hit an incomplete line; the writer is mid-write.
                # Do not advance to the next file even if one exists,
                # because completing the current line is the priority.
                return

            if idx < len(files) - 1:
                # We finished reading this file fully and there is a
                # successor: advance to it on the next loop iteration.
                idx += 1
            else:
                # Reached the end of the LAST known file. In live mode
                # the collector may append more or rotate later; in
                # batch mode the caller will stop polling. Either way,
                # return now and resume on the next poll.
                return

    def _read_one_file(self, path: Path) -> Iterator[RollingCsvRow]:
        """Read all complete lines available at or beyond ``_byte_position``.

        Yields rows; returns True if EOF was reached cleanly, False if a
        partial line was encountered (writer mid-write).
        """
        with path.open("r", encoding="utf-8", newline="") as f:
            if self._headers is None:
                header_line = f.readline()
                if not header_line:
                    return True
                self._headers = self._parse_csv_line(header_line)
                self._byte_position = f.tell()
            else:
                f.seek(self._byte_position)

            while True:
                line = f.readline()
                if not line:
                    return True
                # A line that does not end with a newline is an
                # incomplete write from the collector. Do not advance
                # byte_position so that on the next poll we re-read
                # it from its start, hopefully now complete.
                if not line.endswith("\n"):
                    return False
                self._byte_position = f.tell()
                fields = self._parse_csv_line(line)
                if len(fields) != len(self._headers):
                    # Corrupted row or schema change; skip silently.
                    continue
                yield RollingCsvRow(
                    source_file=path,
                    fields=dict(zip(self._headers, fields)),
                )

    def _find_all_files(self) -> list[Path]:
        """Return all matching files in lexicographic order.

        The collector rotates its output as ``aggregated_000.csv``,
        ``aggregated_001.csv`` and so on, but the archiving script merges those into
        a single ``aggregated.csv`` when a session is archived. Every session
        in the archive therefore has the merged name, and matching only the
        rotated pattern made L1 read zero rows on all historical data without
        reporting an error: the summary showed ``rows_consumed=0`` and a clean
        exit, which reads as "nothing anomalous" instead of "no input".

        The rotated files win when both exist, because in a live session
        directory the merged file would be a stale partial copy.
        """
        if not self.directory.is_dir():
            return []
        rotated = sorted(self.directory.glob(f"{self.prefix}_*.csv"))
        if rotated:
            return rotated
        merged = self.directory / f"{self.prefix}.csv"
        return [merged] if merged.is_file() else []

    def _find_latest_file(self) -> Path | None:
        """Backward-compatible helper: returns the latest file only."""
        files = self._find_all_files()
        return files[-1] if files else None

    @staticmethod
    def _parse_csv_line(line: str) -> list[str]:
        """Parse a single CSV line using the standard csv module."""
        reader = csv.reader(io.StringIO(line))
        try:
            return next(reader)
        except StopIteration:
            return []
