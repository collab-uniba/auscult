"""Tests for ros2_anomaly.evaluation.labeller."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from ros2_anomaly.evaluation.labeller import (label_windows, load_anomaly_log, parse_intervals, parse_time_intervals, time_range_to_window_ids)


class TestParseIntervals:
    def test_empty(self):
        assert parse_intervals("") == []
        assert parse_intervals("   ") == []
        assert parse_intervals(None) == []

    def test_single(self):
        assert parse_intervals("150-180") == [(150, 180)]

    def test_multiple(self):
        assert parse_intervals("150-180,250-260") == [(150, 180), (250, 260)]

    def test_whitespace_tolerated(self):
        assert parse_intervals(" 150 - 180 , 250 - 260 ") == [(150, 180), (250, 260)]

    def test_invalid_no_dash(self):
        with pytest.raises(ValueError):
            parse_intervals("150")

    def test_invalid_reversed(self):
        with pytest.raises(ValueError):
            parse_intervals("180-150")


class TestTimeRangeToWindowIds:
    def test_basic(self):
        assert time_range_to_window_ids(300.0, 360.0, window_size_s=10.0) == (30, 36)

    def test_non_integer_seconds(self):
        # 305.5s with 10s windows → window 30
        assert time_range_to_window_ids(305.5, 359.9, window_size_s=10.0) == (30, 35)

    def test_different_window_size(self):
        assert time_range_to_window_ids(60.0, 120.0, window_size_s=5.0) == (12, 24)

    def test_zero_start(self):
        assert time_range_to_window_ids(0.0, 30.0, window_size_s=10.0) == (0, 3)

    def test_invalid_window_size(self):
        with pytest.raises(ValueError):
            time_range_to_window_ids(0.0, 30.0, window_size_s=0)

    def test_invalid_reversed(self):
        with pytest.raises(ValueError):
            time_range_to_window_ids(60.0, 30.0, window_size_s=10.0)


class TestParseTimeIntervals:
    def test_empty(self):
        assert parse_time_intervals("") == []

    def test_single(self):
        assert parse_time_intervals("300-360", window_size_s=10.0) == [(30, 36)]

    def test_multiple(self):
        out = parse_time_intervals("300-360,500-510", window_size_s=10.0)
        assert out == [(30, 36), (50, 51)]


class TestLoadAnomalyLog:
    def test_dict_with_anomalies_list(self, tmp_path: Path):
        log = tmp_path / "anomaly_log.json"
        log.write_text(
            json.dumps(
                {
                    "anomalies": [
                        {
                            "anomaly_type": "cpu_burst_60s",
                            "start_seconds_from_session": 300.0,
                            "end_seconds_from_session": 360.0,
                            "command": "stress-ng --cpu 4 --timeout 60",
                        },
                        {
                            "anomaly_type": "ram_exhaust_90s",
                            "start_seconds_from_session": 500.0,
                            "end_seconds_from_session": 590.0,
                            "command": "stress-ng --vm 2 --vm-bytes 2G --timeout 90",
                        },
                    ]
                }
            )
        )
        out = load_anomaly_log(log, window_size_s=10.0)
        assert out == [(30, 36), (50, 59)]

    def test_single_dict_compat(self, tmp_path: Path):
        log = tmp_path / "anomaly_log.json"
        log.write_text(
            json.dumps(
                {
                    "anomaly_type": "cpu_burst_60s",
                    "start_seconds_from_session": 300.0,
                    "end_seconds_from_session": 360.0,
                }
            )
        )
        out = load_anomaly_log(log, window_size_s=10.0)
        assert out == [(30, 36)]


def _make_gating_csv(tmp_path: Path, rows: list[dict]) -> Path:
    """Helper: write a minimal gating.csv for testing."""
    df = pd.DataFrame(rows)
    out = tmp_path / "gating.csv"
    df.to_csv(out, index=False)
    return out


class TestLabelWindows:
    def test_clean_run_no_anomalies(self, tmp_path: Path):
        rows = [
            {"window_id": w, "series_key": "/n::m", "node_name": "/n", "metric": "m",
             "value": 0.0, "is_clean": 1, "violations_count": 0}
            for w in range(10)
        ]
        gating_csv = _make_gating_csv(tmp_path, rows)
        labels_df, m = label_windows(gating_csv, anomaly_intervals=[])
        assert m.n_windows == 10
        assert m.n_anomaly_windows == 0
        assert m.fpr == pytest.approx(0.0)
        assert m.pa_f1 == pytest.approx(0.0)  # no real anomalies → undefined
        assert (labels_df["label"] == 0).all()

    def test_perfect_detection(self, tmp_path: Path):
        rows = []
        for w in range(10):
            is_clean = 1 if w not in (3, 4, 5) else 0
            rows.append({
                "window_id": w, "series_key": "/n::m", "node_name": "/n",
                "metric": "m", "value": 0.0, "is_clean": is_clean,
                "violations_count": 0 if is_clean else 1,
            })
        gating_csv = _make_gating_csv(tmp_path, rows)
        labels_df, m = label_windows(gating_csv, anomaly_intervals=[(3, 5)])
        assert m.n_windows == 10
        assert m.n_anomaly_windows == 3
        assert m.pa_f1 == pytest.approx(1.0)
        assert m.range_f1 == pytest.approx(1.0)
        assert m.n_detected_segments == 1
        assert m.n_missed_segments == 0
        assert m.latency_median_seconds == pytest.approx(0.0)

    def test_aggregation_min_is_clean_per_window(self, tmp_path: Path):
        # Two series in window 5: one clean, one dirty → window dirty (min=0).
        rows = []
        for w in range(10):
            for series in ("/a::m", "/b::m"):
                if w == 5 and series == "/b::m":
                    is_clean = 0
                else:
                    is_clean = 1
                rows.append({
                    "window_id": w, "series_key": series, "node_name": series.split("::")[0],
                    "metric": "m", "value": 0.0, "is_clean": is_clean,
                    "violations_count": 0 if is_clean else 1,
                })
        gating_csv = _make_gating_csv(tmp_path, rows)
        labels_df, _ = label_windows(gating_csv, anomaly_intervals=[(5, 5)])
        # window 5 should be predicted dirty
        row5 = labels_df[labels_df["window_id"] == 5].iloc[0]
        assert row5["predicted_dirty"] == 1
        assert row5["label"] == 1

    def test_missing_required_column_raises(self, tmp_path: Path):
        out = tmp_path / "bad.csv"
        pd.DataFrame({"window_id": [0]}).to_csv(out, index=False)
        with pytest.raises(ValueError):
            label_windows(out, anomaly_intervals=[])

    def test_empty_gating_raises(self, tmp_path: Path):
        out = tmp_path / "empty.csv"
        pd.DataFrame(columns=["window_id", "is_clean"]).to_csv(out, index=False)
        with pytest.raises(ValueError):
            label_windows(out, anomaly_intervals=[])


class TestMinDirtySeriesAggregation:
    """Verify the K-of-N aggregation reduces per-window FPR on clean data."""

    def _three_series_clean_with_one_flag_per_window(self, tmp_path: Path) -> Path:
        # 10 windows × 3 series. In each window, exactly ONE series is dirty.
        # No two series are dirty together.
        rows = []
        for w in range(10):
            for i, s in enumerate(("/a::m", "/b::m", "/c::m")):
                # Round-robin: in window w, only series w%3 is dirty.
                is_clean = 0 if i == (w % 3) else 1
                rows.append({
                    "window_id": w, "series_key": s, "node_name": s.split("::")[0],
                    "metric": "m", "value": 0.0, "is_clean": is_clean,
                    "violations_count": 0 if is_clean else 1,
                })
        return _make_gating_csv(tmp_path, rows)

    def test_strict_k1_marks_every_window_dirty(self, tmp_path: Path):
        # With K=1 (default), every window has at least 1 dirty series → all dirty.
        gating = self._three_series_clean_with_one_flag_per_window(tmp_path)
        labels_df, m = label_windows(gating, anomaly_intervals=[], min_dirty_series=1)
        assert m.n_predicted_anomaly_windows == 10
        assert m.fpr == pytest.approx(1.0)

    def test_lenient_k2_reduces_fpr_to_zero(self, tmp_path: Path):
        # With K=2: no window has 2 series dirty together → 0 dirty windows.
        gating = self._three_series_clean_with_one_flag_per_window(tmp_path)
        labels_df, m = label_windows(gating, anomaly_intervals=[], min_dirty_series=2)
        assert m.n_predicted_anomaly_windows == 0
        assert m.fpr == pytest.approx(0.0)
        assert m.min_dirty_series == 2

    def test_n_dirty_series_column_in_labels(self, tmp_path: Path):
        gating = self._three_series_clean_with_one_flag_per_window(tmp_path)
        labels_df, _ = label_windows(gating, anomaly_intervals=[], min_dirty_series=1)
        assert "n_dirty_series" in labels_df.columns
        assert (labels_df["n_dirty_series"] == 1).all()

    def test_invalid_min_dirty_series_raises(self, tmp_path: Path):
        rows = [{"window_id": 0, "series_key": "/n::m", "node_name": "/n",
                 "metric": "m", "value": 0.0, "is_clean": 1, "violations_count": 0}]
        gating = _make_gating_csv(tmp_path, rows)
        with pytest.raises(ValueError):
            label_windows(gating, anomaly_intervals=[], min_dirty_series=0)

    def test_strict_recovers_old_strict_behavior(self, tmp_path: Path):
        # Sanity: K=1 must give the SAME predicted_dirty as the old "any-series" rule.
        rows = []
        for w in range(5):
            for s in ("/a::m", "/b::m"):
                is_clean = 0 if (w == 2 and s == "/b::m") else 1
                rows.append({
                    "window_id": w, "series_key": s, "node_name": s.split("::")[0],
                    "metric": "m", "value": 0.0, "is_clean": is_clean,
                    "violations_count": 0 if is_clean else 1,
                })
        gating = _make_gating_csv(tmp_path, rows)
        labels_df, _ = label_windows(gating, anomaly_intervals=[(2, 2)], min_dirty_series=1)
        # only window 2 should be predicted dirty
        assert labels_df.loc[labels_df["window_id"] == 2, "predicted_dirty"].iloc[0] == 1
        assert labels_df.loc[labels_df["window_id"] != 2, "predicted_dirty"].sum() == 0
