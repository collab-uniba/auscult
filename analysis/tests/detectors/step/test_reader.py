"""Tests for RollingCsvReader.

Exercise the three cases the reader must handle:

1. Streaming appends to a single file.
2. File rotation: a new file appears, reader switches to it.
3. Partial lines: the collector is mid-write, we should not consume
   an incomplete line.
"""

from __future__ import annotations

from pathlib import Path

from ros2_anomaly.detectors.step.reader import RollingCsvReader


HEADERS = "window_id,node_name,cb_mean_us\n"


def _write_row(path: Path, window_id: int, node_name: str, cb_mean_us: float) -> None:
    """Append a single CSV row to the file, creating it if needed."""
    exists = path.exists() and path.stat().st_size > 0
    mode = "a" if exists else "w"
    with path.open(mode, encoding="utf-8") as f:
        if not exists:
            f.write(HEADERS)
        f.write(f"{window_id},{node_name},{cb_mean_us}\n")


class TestRollingCsvReader:
    def test_returns_nothing_when_no_files(self, tmp_workdir: Path):
        reader = RollingCsvReader(tmp_workdir, "aggregated")
        assert list(reader.poll()) == []

    def test_reads_all_rows_on_first_poll(self, tmp_workdir: Path):
        f = tmp_workdir / "aggregated_000.csv"
        _write_row(f, 0, "/a", 1.0)
        _write_row(f, 0, "/b", 2.0)
        _write_row(f, 1, "/a", 1.5)

        reader = RollingCsvReader(tmp_workdir, "aggregated")
        rows = list(reader.poll())
        assert len(rows) == 3
        assert rows[0].fields["node_name"] == "/a"
        assert rows[0].fields["cb_mean_us"] == "1.0"
        assert rows[2].fields["window_id"] == "1"

    def test_subsequent_polls_yield_only_new_rows(self, tmp_workdir: Path):
        f = tmp_workdir / "aggregated_000.csv"
        _write_row(f, 0, "/a", 1.0)

        reader = RollingCsvReader(tmp_workdir, "aggregated")
        first = list(reader.poll())
        assert len(first) == 1

        # Nothing new yet.
        assert list(reader.poll()) == []

        _write_row(f, 1, "/a", 2.0)
        _write_row(f, 1, "/b", 3.0)

        second = list(reader.poll())
        assert len(second) == 2
        assert second[0].fields["window_id"] == "1"
        assert second[1].fields["node_name"] == "/b"

    def test_handles_file_rotation(self, tmp_workdir: Path):
        f0 = tmp_workdir / "aggregated_000.csv"
        _write_row(f0, 0, "/a", 1.0)

        reader = RollingCsvReader(tmp_workdir, "aggregated")
        assert len(list(reader.poll())) == 1

        # Rotation: new file appears.
        f1 = tmp_workdir / "aggregated_001.csv"
        _write_row(f1, 5, "/a", 10.0)
        _write_row(f1, 5, "/b", 20.0)

        rows = list(reader.poll())
        assert len(rows) == 2
        assert rows[0].fields["window_id"] == "5"
        assert rows[0].source_file == f1

    def test_does_not_consume_partial_lines(self, tmp_workdir: Path):
        f = tmp_workdir / "aggregated_000.csv"
        # Write header and one complete row, plus a partial line (no newline).
        with f.open("w", encoding="utf-8") as fh:
            fh.write(HEADERS)
            fh.write("0,/a,1.0\n")
            fh.write("1,/b,2.0")  # no trailing newline

        reader = RollingCsvReader(tmp_workdir, "aggregated")
        rows = list(reader.poll())
        # Only the complete row should be yielded.
        assert len(rows) == 1
        assert rows[0].fields["node_name"] == "/a"

        # After the partial line gets completed, the next poll yields it.
        with f.open("a", encoding="utf-8") as fh:
            fh.write("\n")
            fh.write("2,/c,3.0\n")

        more = list(reader.poll())
        # Both the now-complete row and the new row are yielded.
        assert len(more) == 2
        assert more[0].fields["node_name"] == "/b"
        assert more[1].fields["node_name"] == "/c"

    def test_skips_malformed_rows(self, tmp_workdir: Path):
        f = tmp_workdir / "aggregated_000.csv"
        with f.open("w", encoding="utf-8") as fh:
            fh.write(HEADERS)
            fh.write("0,/a,1.0\n")
            fh.write("broken,row\n")  # wrong column count
            fh.write("1,/b,2.0\n")

        reader = RollingCsvReader(tmp_workdir, "aggregated")
        rows = list(reader.poll())
        assert len(rows) == 2
        assert rows[0].fields["node_name"] == "/a"
        assert rows[1].fields["node_name"] == "/b"

    def test_empty_directory_does_not_raise(self, tmp_workdir: Path):
        reader = RollingCsvReader(tmp_workdir, "aggregated")
        # Should handle no-matching-file quietly across multiple polls.
        for _ in range(3):
            assert list(reader.poll()) == []

    def test_source_file_reflects_rotation(self, tmp_workdir: Path):
        f0 = tmp_workdir / "aggregated_000.csv"
        f1 = tmp_workdir / "aggregated_001.csv"
        _write_row(f0, 0, "/a", 1.0)
        _write_row(f1, 1, "/a", 2.0)

        reader = RollingCsvReader(tmp_workdir, "aggregated")
        rows = list(reader.poll())
        # Both files are consumed in order (sequential reader). Each row
        # carries the path of the file it actually came from.
        assert len(rows) == 2
        assert rows[0].source_file == f0
        assert rows[0].fields["window_id"] == "0"
        assert rows[1].source_file == f1
        assert rows[1].fields["window_id"] == "1"

    def test_batch_mode_consumes_all_pre_existing_files(self, tmp_workdir: Path):
        # Simulates the batch case: collector has already written 3 files
        # before L1 starts. Reader must process every file from _000 to _002
        # without skipping the earlier ones.
        for idx in range(3):
            f = tmp_workdir / f"aggregated_{idx:03d}.csv"
            _write_row(f, idx * 10, "/a", float(idx))
            _write_row(f, idx * 10 + 1, "/b", float(idx) + 0.5)

        reader = RollingCsvReader(tmp_workdir, "aggregated")
        rows = list(reader.poll())
        assert len(rows) == 6
        # Order is preserved across files
        assert rows[0].fields["window_id"] == "0"
        assert rows[1].fields["window_id"] == "1"
        assert rows[2].fields["window_id"] == "10"
        assert rows[3].fields["window_id"] == "11"
        assert rows[4].fields["window_id"] == "20"
        assert rows[5].fields["window_id"] == "21"

    def test_live_rotation_does_not_lose_tail_of_previous_file(self, tmp_workdir: Path):
        # Live mode: reader is mid-way through _000 when _001 appears.
        # The tail of _000 must still be delivered before switching.
        f0 = tmp_workdir / "aggregated_000.csv"
        _write_row(f0, 0, "/a", 1.0)

        reader = RollingCsvReader(tmp_workdir, "aggregated")
        first = list(reader.poll())
        assert len(first) == 1

        # Append to _000 and ALSO create _001 before next poll.
        _write_row(f0, 1, "/a", 2.0)
        f1 = tmp_workdir / "aggregated_001.csv"
        _write_row(f1, 100, "/a", 99.0)

        rows = list(reader.poll())
        assert len(rows) == 2
        # Tail of _000 first
        assert rows[0].source_file == f0
        assert rows[0].fields["window_id"] == "1"
        # Then new content of _001
        assert rows[1].source_file == f1
        assert rows[1].fields["window_id"] == "100"
