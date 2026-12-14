"""Tests for AlertWriter and GatingWriter."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from ros2_anomaly.detectors.step.detector import DetectionResult, GatingEntry, Reason
from ros2_anomaly.detectors.step.writer import AlertWriter, GatingWriter


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class TestAlertWriter:
    def test_writes_header_then_row(self, tmp_workdir: Path):
        path = tmp_workdir / "alerts.csv"
        w = AlertWriter(path)
        w.open()
        result = DetectionResult(
            series_key="/nav::cb_mean_us",
            metric="cb_mean_us",
            node_name="/nav",
            window_id=7,
            value=15.3,
            is_flagged=True,
            lower_bound=1.5,
            upper_bound=3.0,
            reason=Reason.ABOVE_BOUND,
        )
        w.write(result, window_start_ns=1_000_000_000)
        w.close()

        rows = _read_csv(path)
        assert len(rows) == 1
        row = rows[0]
        assert row["node_name"] == "/nav"
        assert row["metric"] == "cb_mean_us"
        assert row["window_id"] == "7"
        assert row["reason"] == "above_bound"
        assert float(row["value"]) == pytest.approx(15.3)
        assert float(row["upper_bound"]) == pytest.approx(3.0)

    def test_does_not_write_non_flagged_results(self, tmp_workdir: Path):
        path = tmp_workdir / "alerts.csv"
        w = AlertWriter(path)
        w.open()
        result = DetectionResult(
            series_key="/n::m",
            metric="m",
            node_name="/n",
            window_id=0,
            value=1.0,
            is_flagged=False,
            lower_bound=0.0,
            upper_bound=2.0,
            reason=Reason.OK,
        )
        w.write(result, window_start_ns=0)
        w.close()

        rows = _read_csv(path)
        assert rows == []

    def test_appends_when_file_exists(self, tmp_workdir: Path):
        path = tmp_workdir / "alerts.csv"
        # First session.
        w1 = AlertWriter(path)
        w1.open()
        w1.write(
            DetectionResult(
                series_key="a", metric="m", node_name="/n", window_id=0,
                value=1.0, is_flagged=True, lower_bound=0.0, upper_bound=0.5,
                reason=Reason.ABOVE_BOUND,
            ),
            window_start_ns=0,
        )
        w1.close()

        # Second session, same file.
        w2 = AlertWriter(path)
        w2.open()
        w2.write(
            DetectionResult(
                series_key="b", metric="m", node_name="/n", window_id=1,
                value=2.0, is_flagged=True, lower_bound=0.0, upper_bound=0.5,
                reason=Reason.ABOVE_BOUND,
            ),
            window_start_ns=30_000_000_000,
        )
        w2.close()

        rows = _read_csv(path)
        # Header written once, both alerts present.
        assert len(rows) == 2

    def test_context_manager(self, tmp_workdir: Path):
        path = tmp_workdir / "alerts.csv"
        with AlertWriter(path) as w:
            w.write(
                DetectionResult(
                    series_key="a", metric="m", node_name="/n", window_id=0,
                    value=1.0, is_flagged=True, lower_bound=0.0, upper_bound=0.5,
                    reason=Reason.ABOVE_BOUND,
                ),
                window_start_ns=0,
            )
        # File flushed and closed on exit.
        rows = _read_csv(path)
        assert len(rows) == 1


class TestGatingWriter:
    def test_writes_clean_and_dirty(self, tmp_workdir: Path):
        path = tmp_workdir / "gating.csv"
        w = GatingWriter(path)
        w.open()
        w.write(
            GatingEntry(
                series_key="/a::m", metric="m", node_name="/a", window_id=0,
                value=1.5, is_clean=True, violations_count=0,
            )
        )
        w.write(
            GatingEntry(
                series_key="/b::m", metric="m", node_name="/b", window_id=0,
                value=99.9, is_clean=False, violations_count=1,
            )
        )
        w.close()

        rows = _read_csv(path)
        assert len(rows) == 2
        assert rows[0]["is_clean"] == "1"
        assert rows[0]["violations_count"] == "0"
        assert rows[1]["is_clean"] == "0"
        assert rows[1]["violations_count"] == "1"

    def test_creates_parent_directory(self, tmp_workdir: Path):
        path = tmp_workdir / "nested" / "subdir" / "gating.csv"
        with GatingWriter(path) as w:
            w.write(
                GatingEntry(
                    series_key="x", metric="m", node_name="/n", window_id=0,
                    value=1.0, is_clean=True, violations_count=0,
                )
            )
        assert path.exists()
