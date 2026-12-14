"""Tests for the feature builder: frozen scaling, MAD=0 policy,
derived features, workload covariates, presence mask."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ros2_anomaly.detectors.broken_correlation.geometry.features import (WORKLOAD_ACTIVE_NODES, WORKLOAD_COVARIATES, WORKLOAD_HOST_CPU, FeatureBuilder, RobustScalerFrozen, load_aggregated_windows, sen_slope, series_key)
from ros2_anomaly.detectors.broken_correlation.geometry.injection import inject_ramp


def small_builder(**kwargs) -> FeatureBuilder:
    kwargs.setdefault("k_derived", 10)
    return FeatureBuilder(**kwargs)


# ----------------------------------------------------------------------
# RobustScalerFrozen
# ----------------------------------------------------------------------

class TestRobustScalerFrozen:
    def test_log1p_applied_to_multiplicative_metric(self):
        vals = pd.DataFrame({"cb_mean_us": [10.0, 20.0, 30.0, 40.0, 100.0]})
        scaler = RobustScalerFrozen().fit(vals)
        y = np.log1p(vals["cb_mean_us"].to_numpy())
        med = np.median(y)
        mad = np.median(np.abs(y - med))
        expected = (np.log1p(100.0) - med) / mad
        out = scaler.transform(vals)
        assert out["cb_mean_us"].iloc[-1] == pytest.approx(expected)

    def test_additive_metric_not_logged(self):
        vals = pd.DataFrame({"cpu_pct_mean": [10.0, 20.0, 30.0]})
        scaler = RobustScalerFrozen().fit(vals)
        assert scaler.transform(vals)["cpu_pct_mean"].iloc[0] == pytest.approx(-1.0)

    def test_statistics_are_frozen(self):
        train = pd.DataFrame({"cpu_pct_mean": [10.0, 20.0, 30.0]})
        scaler = RobustScalerFrozen().fit(train)
        shifted = pd.DataFrame({"cpu_pct_mean": [110.0, 120.0, 130.0]})
        out1 = scaler.transform(shifted)
        out2 = scaler.transform(shifted)
        assert (out1["cpu_pct_mean"] > 5).all()
        pd.testing.assert_frame_equal(out1, out2)

    def test_mad_zero_with_floor_keeps_series(self):
        vals = pd.DataFrame({"num_threads_mean": [8.0] * 10})
        scaler = RobustScalerFrozen(mad_floors={"num_threads_mean": 0.5}).fit(vals)
        assert scaler.is_kept("num_threads_mean")
        out = scaler.transform(pd.DataFrame({"num_threads_mean": [9.0]}))
        assert out["num_threads_mean"].iloc[0] == pytest.approx(2.0)

    def test_mad_zero_without_floor_goes_to_any_change(self):
        vals = pd.DataFrame({"num_threads_mean": [8.0] * 10})
        scaler = RobustScalerFrozen().fit(vals)
        assert scaler.any_change_series == ["num_threads_mean"]
        assert not scaler.is_kept("num_threads_mean")

    def test_any_change_flags_fire_only_on_change(self):
        scaler = RobustScalerFrozen().fit(
            pd.DataFrame({"num_threads_mean": [8.0] * 10})
        )
        probe = pd.DataFrame({"num_threads_mean": [8.0, 9.0, np.nan, 8.0]})
        flags = scaler.any_change_flags(probe)["num_threads_mean"]
        assert flags.tolist() == [False, True, False, False]

    def test_nan_transforms_to_neutral_zero(self):
        scaler = RobustScalerFrozen().fit(
            pd.DataFrame({"cpu_pct_mean": [10.0, 20.0, 30.0]})
        )
        out = scaler.transform(pd.DataFrame({"cpu_pct_mean": [np.nan]}))
        assert out["cpu_pct_mean"].iloc[0] == 0.0


# ----------------------------------------------------------------------
# Sen slope
# ----------------------------------------------------------------------

class TestSenSlope:
    def test_exact_on_line(self):
        assert sen_slope(np.arange(10) * 2.0) == pytest.approx(2.0)

    def test_robust_to_single_outlier(self):
        x = np.arange(20) * 1.0
        x[10] += 100.0
        assert sen_slope(x) == pytest.approx(1.0, abs=0.2)

    def test_short_series(self):
        assert sen_slope(np.array([5.0])) == 0.0


# ----------------------------------------------------------------------
# FeatureBuilder
# ----------------------------------------------------------------------

class TestFeatureBuilder:
    def test_constant_series_excluded_and_covered_by_any_change(self, make_session):
        df = make_session(n_windows=60)
        fb = small_builder().fit(df)
        key = series_key("/ctrl", "num_threads_mean")
        assert key in fb.any_change_series

        # The constant changes value in the probe batch: flag fires.
        probe = df.copy()
        sel = (probe["node_name"] == "/ctrl") & (probe["window_id"] == 30)
        probe.loc[sel, "num_threads_mean"] = 11.0
        batch = fb.transform(probe)
        assert bool(batch.any_change.loc[(30, "/ctrl"), key])
        assert not batch.any_change.loc[(29, "/ctrl"), key]
        # The excluded cell is neutral in the geometric vector.
        assert batch.features.loc[(30, "/ctrl"), "num_threads_mean"] == 0.0

    def test_globally_constant_metric_leaves_the_vector(self, make_session):
        df = make_session(n_windows=40)
        df["io_write_kbs"] = 3.0
        fb = small_builder().fit(df)
        assert "io_write_kbs" not in fb.geometric_metrics
        assert "io_write_kbs" not in fb.transform(df).features.columns

    def test_feature_names_layout(self, make_session):
        fb = small_builder().fit(make_session(n_windows=40))
        names = fb.feature_names
        for wl in WORKLOAD_COVARIATES:
            assert wl in names
        assert "slope_cpu_pct_mean" in names
        assert "delta_cpu_pct_mean" in names
        batch = fb.transform(make_session(n_windows=40, seed=1))
        assert list(batch.features.columns) == names

    def test_slope_near_zero_on_stationary_data(self, make_session):
        df = make_session(n_windows=80, seed=3)
        fb = small_builder().fit(df)
        batch = fb.transform(df)
        slopes = batch.features["slope_cpu_pct_mean"]
        assert abs(float(slopes.tail(40).median())) < 0.3

    def test_ramp_visible_in_slope_feature(self, make_session):
        df = make_session(n_windows=120, seed=4)
        rigged, _ = inject_ramp(df, "/nav", "cpu_pct_mean", start_window=80, slope=1.0)
        fb = small_builder().fit(df)
        batch = fb.transform(rigged)
        # Within k=10 windows of the ramp start the Sen slope must be
        # clearly positive (scaled units per window); medians over a
        # short stretch to be robust to the single-window noise.
        probe = [(w, "/nav") for w in range(88, 96)]
        val = float(batch.features.loc[probe, "slope_cpu_pct_mean"].median())
        assert val > 0.4
        # Untouched node stays flat on the same stretch.
        other_rows = [(w, "/ctrl") for w in range(88, 96)]
        other = float(batch.features.loc[other_rows, "slope_cpu_pct_mean"].median())
        assert abs(other) < 0.3

    def test_delta_reflects_level_shift(self, make_session):
        df = make_session(n_windows=60, seed=5)
        sel = (df["node_name"] == "/nav") & (df["window_id"] >= 40)
        df.loc[sel, "cpu_pct_mean"] += 20.0
        fb = small_builder().fit(make_session(n_windows=60, seed=6))
        batch = fb.transform(df)
        # k=10: window 45 compares post-shift vs pre-shift (45 - 10 = 35).
        assert float(batch.features.loc[(45, "/nav"), "delta_cpu_pct_mean"]) > 3.0

    def test_workload_covariates_respond_to_global_load(self, make_session):
        train = make_session(n_windows=60, seed=7)
        fb = small_builder().fit(train)
        loaded = make_session(n_windows=60, seed=8)
        loaded["cpu_pct_mean"] += 50.0
        batch = fb.transform(loaded)
        assert float(batch.features[WORKLOAD_HOST_CPU].median()) > 3.0

    def test_presence_mask_records_absent_rows(self, make_session):
        df = make_session(n_windows=20)
        df = df[~((df["node_name"] == "/lidar") & (df["window_id"] == 5))]
        fb = small_builder().fit(df)
        batch = fb.transform(df)
        assert not bool(batch.presence.loc[5, "/lidar"])
        assert bool(batch.presence.loc[5, "/nav"])
        assert (5, "/lidar") not in batch.features.index

    def test_unseen_node_scaled_with_pooled_metric_stats(self, make_session):
        train = make_session(n_windows=40)
        fb = small_builder().fit(train)
        probe = make_session(n_windows=10, nodes=("/ghost",), seed=9)
        batch = fb.transform(probe)
        assert batch.features.shape[0] == 10
        assert np.isfinite(batch.features.to_numpy()).all()

    def test_active_nodes_covariate_counts_rows(self, make_session):
        df = make_session(n_windows=30)
        fb = small_builder().fit(df)
        half = df[df["node_name"] != "/nav"]
        batch = fb.transform(half)
        # Fewer active nodes than at fit: covariate goes negative.
        assert float(batch.features[WORKLOAD_ACTIVE_NODES].median()) < 0.0

    def test_transform_before_fit_raises(self, make_session):
        with pytest.raises(RuntimeError):
            FeatureBuilder().transform(make_session(n_windows=5))


# ----------------------------------------------------------------------
# Loader
# ----------------------------------------------------------------------

class TestLoader:
    def test_load_aggregated_windows(self, tmp_path, make_session):
        df = make_session(n_windows=10)
        df["window_start"] = 0.0  # extra collector column, must be dropped
        df.iloc[:5].to_csv(tmp_path / "aggregated_0.csv", index=False)
        df.iloc[5:].to_csv(tmp_path / "aggregated_1.csv", index=False)
        out = load_aggregated_windows(tmp_path)
        assert len(out) == len(df)
        assert "window_start" not in out.columns
        assert {"window_id", "node_name", "cpu_pct_mean"} <= set(out.columns)

    def test_missing_dir_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_aggregated_windows(tmp_path / "nope")
