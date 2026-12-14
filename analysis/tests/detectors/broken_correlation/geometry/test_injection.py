"""Tests for the pure synthetic-injection harness."""

from __future__ import annotations

import pandas as pd
import pytest

from ros2_anomaly.detectors.broken_correlation.geometry.injection import (GROUND_TRUTH_COLUMNS, inject_correlated_tail, inject_level_shift, inject_ramp, inject_spike)


class TestPurity:
    def test_input_never_mutated(self, make_session):
        df = make_session(n_windows=30)
        snapshot = df.copy(deep=True)
        inject_spike(df, "/nav", "cpu_pct_mean", windows=[5], magnitude=10.0)
        inject_level_shift(df, "/nav", "cpu_pct_mean", start_window=10, magnitude=5.0)
        inject_ramp(df, "/nav", "cpu_pct_mean", start_window=10, slope=1.0)
        inject_correlated_tail(df, [("/nav", "cpu_pct_mean")], slope=1.0)
        pd.testing.assert_frame_equal(df, snapshot)


class TestSpike:
    def test_only_selected_cells_modified(self, make_session):
        df = make_session(n_windows=30)
        out, gt = inject_spike(df, "/nav", "cpu_pct_mean", windows=[5, 7], magnitude=10.0)
        assert list(gt.columns) == list(GROUND_TRUTH_COLUMNS)
        assert sorted(gt["window_id"]) == [5, 7]
        assert (gt["kind"] == "spike").all()
        sel = (df["node_name"] == "/nav") & (df["window_id"] == 5)
        assert float(out.loc[sel, "cpu_pct_mean"].iloc[0]) == pytest.approx(
            float(df.loc[sel, "cpu_pct_mean"].iloc[0]) + 10.0
        )
        untouched = ~(
            (df["node_name"] == "/nav") & (df["window_id"].isin([5, 7]))
        )
        pd.testing.assert_frame_equal(out[untouched], df[untouched])

    def test_unknown_node_raises(self, make_session):
        with pytest.raises(ValueError):
            inject_spike(make_session(10), "/nope", "cpu_pct_mean", [1], 1.0)


class TestLevelShift:
    def test_shift_from_start_window(self, make_session):
        df = make_session(n_windows=20)
        out, gt = inject_level_shift(df, "/ctrl", "rss_mb_mean", start_window=12, magnitude=50.0)
        assert set(gt["window_id"]) == set(range(12, 20))
        before = (out["node_name"] == "/ctrl") & (out["window_id"] < 12)
        pd.testing.assert_series_equal(
            out.loc[before, "rss_mb_mean"], df.loc[before, "rss_mb_mean"]
        )


class TestRamp:
    def test_slope_per_window(self, make_session):
        df = make_session(n_windows=20)
        out, gt = inject_ramp(df, "/nav", "cpu_pct_mean", start_window=10, slope=2.0)
        for w, expected_step in [(10, 1), (15, 6), (19, 10)]:
            sel = (df["node_name"] == "/nav") & (df["window_id"] == w)
            delta = float(out.loc[sel, "cpu_pct_mean"].iloc[0]) - float(
                df.loc[sel, "cpu_pct_mean"].iloc[0]
            )
            assert delta == pytest.approx(2.0 * expected_step)
        assert (gt["kind"] == "ramp").all()

    def test_end_window_bounds_the_ramp(self, make_session):
        df = make_session(n_windows=20)
        out, gt = inject_ramp(
            df, "/nav", "cpu_pct_mean", start_window=5, slope=1.0, end_window=8
        )
        assert set(gt["window_id"]) == {5, 6, 7, 8}
        after = (df["node_name"] == "/nav") & (df["window_id"] > 8)
        pd.testing.assert_series_equal(
            out.loc[after, "cpu_pct_mean"], df.loc[after, "cpu_pct_mean"]
        )


class TestCorrelatedTail:
    def test_tail_windows_and_targets_only(self, make_session):
        df = make_session(n_windows=50)
        targets = [("/nav", "cpu_pct_mean"), ("/ctrl", "rss_mb_mean")]
        out, gt = inject_correlated_tail(df, targets, slope=1.0, tail_fraction=0.2)
        assert (gt["kind"] == "correlated_tail").all()
        assert set(gt["window_id"]) == set(range(40, 50))
        assert set(zip(gt["node_name"], gt["metric"])) == set(targets)
        head = df["window_id"] < 40
        pd.testing.assert_frame_equal(out[head], df[head])

    def test_bad_fraction_raises(self, make_session):
        with pytest.raises(ValueError):
            inject_correlated_tail(
                make_session(10), [("/nav", "cpu_pct_mean")], slope=1.0, tail_fraction=0.0
            )

    def test_empty_targets_raise(self, make_session):
        with pytest.raises(ValueError):
            inject_correlated_tail(make_session(10), [], slope=1.0)
