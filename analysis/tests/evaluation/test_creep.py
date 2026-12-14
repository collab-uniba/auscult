"""Tests of the five slow-drift metrics.

Most of the tests cover three points that, if wrong, produce numbers that look good: the censoring of the lead time when the reference never fires, the ratio between slopes when the clean data are flat, and the prefix scan, which is a repeated test and without correction fires on noise.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from ros2_anomaly.config import CREEP_DATASET_DIR
from ros2_anomaly.evaluation.creep import (N_MIN_RISE, aggregate_lead_times, censored_lead_time, ramp_coverage, monotone_rise_onset, mann_kendall, creep_metrics, slope, slope_with_null, slope_ratio)
from ros2_anomaly.evaluation.creep import _mann_kendall_scan, _s_and_ties


# --------------------------------------------------------------------------
# Mann-Kendall
# --------------------------------------------------------------------------

class TestMannKendall:
    def test_increasing_series_is_significant_and_rising(self):
        r = mann_kendall(np.arange(20.0))
        assert r.direction == 1
        assert r.p < 1e-6
        assert r.tau == pytest.approx(1.0)

    def test_decreasing_series_has_negative_direction(self):
        r = mann_kendall(np.arange(20.0)[::-1])
        assert r.direction == -1
        assert r.p < 1e-6

    def test_constant_series_is_degenerate_not_significant(self):
        r = mann_kendall(np.full(20, 3.0))
        assert r.direction == 0
        assert r.p == 1.0

    def test_below_three_points_nothing_is_decided(self):
        assert mann_kendall([1.0, 2.0]).method == "degenerate"
        assert mann_kendall([1.0, 2.0]).p == 1.0

    def test_below_n_exact_max_and_without_ties_uses_the_exact_distribution(self):
        r = mann_kendall(np.arange(10.0))
        assert r.method == "exact"
        expected = stats.kendalltau(np.arange(10), np.arange(10.0), method="exact").pvalue
        assert r.p == pytest.approx(expected)

    def test_with_ties_falls_back_to_the_normal_approximation(self):
        # Kendall's exact computation is not valid with ties.
        r = mann_kendall([1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
        assert r.method == "normal"

    def test_above_n_exact_max_uses_the_normal_approximation(self):
        r = mann_kendall(np.arange(60.0))
        assert r.method == "normal"

    def test_non_finite_values_are_removed_without_breaking(self):
        r = mann_kendall([1.0, np.nan, 2.0, 3.0, np.inf, 4.0])
        assert r.n == 4
        assert r.direction == 1


class TestIncrementalScan:
    """The scan updates S instead of recomputing it: it must give the same S."""

    def test_incremental_s_equals_direct_computation(self):
        rng = np.random.default_rng(20261017)
        for _ in range(30):
            v = rng.random(25)
            for j, s, _p in _mann_kendall_scan(v, 3):
                expected, _ = _s_and_ties(v[: j + 1])
                assert s == pytest.approx(expected)

    def test_incremental_s_correct_even_with_many_ties(self):
        rng = np.random.default_rng(7)
        v = np.round(rng.random(40) * 3.0)
        for j, s, _p in _mann_kendall_scan(v, 3):
            expected, _ = _s_and_ties(v[: j + 1])
            assert s == pytest.approx(expected)

    def test_incremental_p_equals_direct_normal_p(self):
        from ros2_anomaly.evaluation.creep import _p_normal

        rng = np.random.default_rng(3)
        v = rng.random(30)
        for j, s, p in _mann_kendall_scan(v, 5):
            s_dir, ties = _s_and_ties(v[: j + 1])
            _, p_dir = _p_normal(s_dir, j + 1, ties)
            assert p == pytest.approx(p_dir)


# --------------------------------------------------------------------------
# Metric 1: slope with its null
# --------------------------------------------------------------------------

class TestSlope:
    def test_known_ramp_finds_its_slope_per_minute(self):
        # 1.0 unit per minute, 10 s windows: 1/6 of a unit per window.
        step = 10.0
        v = np.arange(60) * (1.0 * step / 60.0)
        p = slope(v, step_s=step)
        assert p.per_minute == pytest.approx(1.0)
        assert p.significant

    def test_theil_sen_withstands_a_spike_that_would_move_least_squares(self):
        step = 10.0
        v = np.arange(60) * (1.0 * step / 60.0)
        dirty = v.copy()
        dirty[30] += 500.0  # a single spike
        ts = slope(dirty, step_s=step).per_minute
        minutes = np.arange(60) * (step / 60.0)
        ols = float(np.polyfit(minutes, dirty, 1)[0])
        assert ts == pytest.approx(1.0, abs=0.05)
        assert abs(ols - 1.0) > abs(ts - 1.0)

    def test_step_scales_the_slope(self):
        v = np.arange(60, dtype=float)
        a = slope(v, step_s=10.0).per_minute
        b = slope(v, step_s=20.0).per_minute
        assert a == pytest.approx(2.0 * b)

    def test_holes_do_not_renumber_the_time_axis(self):
        step = 10.0
        v = np.arange(60) * (1.0 * step / 60.0)
        holed = v.copy()
        holed[10:20] = np.nan
        assert slope(holed, step_s=step).per_minute == pytest.approx(1.0)

    def test_non_positive_step_is_an_error(self):
        with pytest.raises(ValueError):
            slope([1.0, 2.0, 3.0], step_s=0.0)


class TestSlopeWithNull:
    def test_real_ramp_against_flat_clean(self):
        rng = np.random.default_rng(20261017)
        step = 10.0
        ramp = np.arange(80) * (1.0 * step / 60.0) + rng.normal(0, 0.05, 80)
        clean = rng.normal(5.0, 0.05, 80)
        r = slope_with_null(ramp, step, clean)
        assert r.drift_in_ramp
        assert r.drift_in_clean_too is False
        assert r.ramp.per_minute == pytest.approx(1.0, abs=0.05)

    def test_without_clean_the_empirical_null_stays_empty(self):
        r = slope_with_null(np.arange(30.0), 10.0)
        assert r.clean is None
        assert r.drift_in_clean_too is None

    def test_says_so_if_the_clean_data_drift_too(self):
        step = 10.0
        rise = np.arange(80) * (1.0 * step / 60.0)
        r = slope_with_null(rise, step, rise)
        assert r.drift_in_ramp
        assert r.drift_in_clean_too is True


# --------------------------------------------------------------------------
# Metric 2: onset of the monotone rise
# --------------------------------------------------------------------------

class TestMonotoneRiseOnset:
    def test_clean_ramp_is_declared_early(self):
        v = np.arange(100, dtype=float)
        r = monotone_rise_onset(v, step_s=10.0)
        assert not r.never_rose
        assert r.index is not None
        # With Bonferroni over 96 prefixes p <= 5.2e-4 is needed, which on a
        # perfect series arrives shortly after the minimum of 5 points.
        assert r.index < 15
        assert r.seconds_from_start == pytest.approx(r.index * 10.0)

    def test_flat_series_never_rises(self):
        r = monotone_rise_onset(np.full(60, 2.0), step_s=10.0)
        assert r.never_rose
        assert r.index is None
        assert r.seconds_from_start is None

    def test_descending_series_does_not_count_as_a_rise(self):
        r = monotone_rise_onset(np.arange(60.0)[::-1], step_s=10.0)
        assert r.never_rose

    def test_ramp_starting_halfway_is_declared_later(self):
        flat = np.full(60, 1.0)
        rise = np.arange(60, dtype=float) * 0.5 + 1.0
        late = monotone_rise_onset(np.concatenate([flat, rise]), step_s=10.0)
        immediate = monotone_rise_onset(rise, step_s=10.0)
        assert late.index > immediate.index

    def test_consumed_fraction_lies_between_zero_and_one(self):
        r = monotone_rise_onset(np.arange(100.0), step_s=10.0)
        assert 0.0 < r.ramp_fraction_consumed <= 1.0

    def test_bonferroni_is_stricter_than_no_correction(self):
        v = np.arange(100, dtype=float)
        with_corr = monotone_rise_onset(v, 10.0, correction="bonferroni")
        without = monotone_rise_onset(v, 10.0, correction="none")
        assert with_corr.effective_alpha < without.effective_alpha
        assert with_corr.index >= without.index

    def test_null_check_runs_the_same_procedure_on_clean(self):
        rng = np.random.default_rng(20261017)
        ramp = np.arange(100, dtype=float)
        clean = rng.normal(0.0, 1.0, 100)
        r = monotone_rise_onset(ramp, 10.0, clean_values=clean)
        assert r.null_fired is False
        assert r.null_index is None

    def test_null_check_flags_a_rising_clean(self):
        r = monotone_rise_onset(
            np.arange(100.0), 10.0, clean_values=np.arange(100.0)
        )
        assert r.null_fired is True
        assert r.null_index is not None

    def test_without_clean_the_check_stays_empty(self):
        r = monotone_rise_onset(np.arange(50.0), 10.0)
        assert r.null_fired is None

    def test_below_the_minimum_points_nothing_is_decided(self):
        r = monotone_rise_onset(np.arange(float(N_MIN_RISE - 1)), 10.0)
        assert r.never_rose
        assert r.n_prefixes_tried == 0

    def test_unknown_correction_is_an_error(self):
        with pytest.raises(ValueError):
            monotone_rise_onset(np.arange(30.0), 10.0, correction="olm")

    def test_bonferroni_cuts_false_alarms_on_white_noise(self):
        """The measurement that justifies the default correction, on fake data.

        The number on real data is in the comment of the constant; here only the direction is checked again, i.e. that the correction is really needed.
        """
        rng = np.random.default_rng(20261017)
        series = [rng.normal(0.0, 1.0, 120) for _ in range(200)]
        without = sum(
            1 for s in series
            if not monotone_rise_onset(s, 10.0, correction="none").never_rose
        )
        with_corr = sum(
            1 for s in series
            if not monotone_rise_onset(s, 10.0, correction="bonferroni").never_rose
        )
        assert without > with_corr
        assert with_corr <= 0.05 * len(series)


# --------------------------------------------------------------------------
# Metric 3: ramp coverage
# --------------------------------------------------------------------------

class TestRampCoverage:
    def test_total_coverage(self):
        r = ramp_coverage([1, 1, 1, 1])
        assert r.coverage == 1.0
        assert r.longest_run == 4

    def test_zero_coverage(self):
        r = ramp_coverage([0, 0, 0, 0])
        assert r.coverage == 0.0
        assert r.first_covered_index is None
        assert r.coverage_after_first is None

    def test_coverage_after_first_tells_apart_late_but_holding(self):
        late = ramp_coverage([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
        sparse = ramp_coverage([1, 0, 1, 0, 1, 0, 1, 0, 1, 0])
        assert late.coverage == sparse.coverage == 0.5
        assert late.coverage_after_first == 1.0
        assert sparse.coverage_after_first == 0.5
        assert late.longest_run == 5
        assert sparse.longest_run == 1

    def test_net_coverage_unmasks_the_always_on_detector(self):
        always = ramp_coverage([1] * 10, y_pred_clean=[1] * 10)
        good = ramp_coverage([1] * 10, y_pred_clean=[0] * 10)
        assert always.coverage == good.coverage == 1.0
        assert always.net_coverage == 0.0
        assert good.net_coverage == 1.0

    def test_without_clean_the_net_stays_empty(self):
        r = ramp_coverage([1, 0, 1])
        assert r.net_coverage is None
        assert r.clean_coverage is None

    def test_empty_ramp_is_an_error(self):
        with pytest.raises(ValueError):
            ramp_coverage([])

    def test_non_binary_values_are_an_error(self):
        with pytest.raises(ValueError):
            ramp_coverage([0, 1, 2])


# --------------------------------------------------------------------------
# Metric 4: ratio between the slopes
# --------------------------------------------------------------------------

class TestSlopeRatio:
    def test_ratio_on_two_clear_slopes(self):
        step = 10.0
        ramp = np.arange(60) * (1.0 * step / 60.0)
        clean = np.arange(60) * (0.1 * step / 60.0)
        r = slope_ratio(ramp, clean, step)
        assert r.ratio == pytest.approx(10.0, rel=1e-6)

    def test_raw_ratio_flips_sign_when_clean_is_noise(self):
        """The reason the conservative ratio exists.

        Two statistically indistinguishable clean series, one that by chance rises very slightly and one that by chance falls: the raw ratio changes sign, the conservative one does not.
        """
        step = 10.0
        ramp = np.arange(80) * (1.0 * step / 60.0)
        clean_up = np.arange(80) * (0.001 * step / 60.0)
        clean_down = -clean_up
        up = slope_ratio(ramp, clean_up, step)
        down = slope_ratio(ramp, clean_down, step)
        assert up.ratio > 0 and down.ratio < 0
        assert up.conservative_ratio > 0 and down.conservative_ratio > 0

    def test_conservative_never_exceeds_raw_in_absolute_value(self):
        rng = np.random.default_rng(20261017)
        step = 10.0
        for _ in range(50):
            ramp = np.arange(60) * (1.0 * step / 60.0) + rng.normal(0, 0.1, 60)
            clean = rng.normal(0.0, 0.1, 60)
            r = slope_ratio(ramp, clean, step)
            if r.ratio is not None and r.conservative_ratio is not None:
                assert abs(r.conservative_ratio) <= abs(r.ratio) + 1e-9

    def test_constant_clean_gives_no_ratio(self):
        r = slope_ratio(np.arange(60.0), np.full(60, 7.0), 10.0)
        assert r.ratio is None
        assert r.conservative_ratio is None
        assert "constant" in r.reason

    def test_declares_that_the_clean_is_flat(self):
        rng = np.random.default_rng(1)
        r = slope_ratio(np.arange(60.0), rng.normal(0, 1, 60), 10.0)
        assert r.clean_flat is True


# --------------------------------------------------------------------------
# Metric 5: censored lead time
# --------------------------------------------------------------------------

class TestCensoredLeadTime:
    def test_both_fire_the_lead_is_observed(self):
        chal = [0, 1, 0, 0, 0, 0]
        ref = [0, 0, 0, 1, 0, 0]
        r = censored_lead_time(chal, ref, step_s=10.0)
        assert r.outcome == "observed"
        assert r.lead_time_s == 20.0
        assert r.lower_bound_s is None

    def test_reference_never_fires_gives_a_lower_bound(self):
        """The case of slow drift on the 238: L1 never leaves the band."""
        chal = [0, 0, 1, 0, 0, 0, 0, 0, 0, 0]
        ref = [0] * 10
        r = censored_lead_time(chal, ref, step_s=10.0)
        assert r.outcome == "right_censored"
        assert r.lead_time_s is None
        assert r.lower_bound_s == 80.0  # (10 - 2) windows
        assert r.reference_instant_s is None

    def test_only_reference_fires_gives_a_negative_upper_bound(self):
        chal = [0] * 10
        ref = [0, 0, 0, 1, 0, 0, 0, 0, 0, 0]
        r = censored_lead_time(chal, ref, step_s=10.0)
        assert r.outcome == "left_censored"
        assert r.upper_bound_s == -70.0
        assert r.upper_bound_s < 0

    def test_neither_does_not_invent_a_number(self):
        r = censored_lead_time([0] * 8, [0] * 8, step_s=10.0)
        assert r.outcome == "neither"
        assert r.lead_time_s is None
        assert r.lower_bound_s is None
        assert r.upper_bound_s is None

    def test_alarm_before_the_ramp_does_not_count_as_lead(self):
        # The challenger fires at window 0, but the ramp starts at 4.
        chal = [1, 0, 0, 0, 0, 0, 0, 0]
        ref = [0, 0, 0, 0, 0, 0, 1, 0]
        r = censored_lead_time(chal, ref, step_s=10.0, start=4, end=8)
        assert r.outcome == "left_censored"

    def test_instants_are_relative_to_the_ramp_start(self):
        chal = [0, 0, 0, 0, 0, 1, 0, 0]
        ref = [0, 0, 0, 0, 0, 0, 0, 1]
        r = censored_lead_time(chal, ref, step_s=10.0, start=4, end=8)
        assert r.challenger_instant_s == 10.0
        assert r.reference_instant_s == 30.0
        assert r.lead_time_s == 20.0
        assert r.observed_duration_s == 40.0

    def test_lower_bound_grows_with_longer_observation(self):
        chal = [0, 1] + [0] * 18
        short = censored_lead_time(chal[:10], [0] * 10, 10.0)
        long = censored_lead_time(chal, [0] * 20, 10.0)
        assert long.lower_bound_s > short.lower_bound_s

    def test_different_lengths_are_an_error(self):
        with pytest.raises(ValueError):
            censored_lead_time([0, 1], [0, 1, 0], 10.0)

    def test_invalid_interval_is_an_error(self):
        with pytest.raises(ValueError):
            censored_lead_time([0] * 5, [0] * 5, 10.0, start=3, end=2)


class TestAggregateLeadTimes:
    def _make(self, pairs, step=10.0, n=20):
        out = []
        for i_ch, i_ref in pairs:
            ch = np.zeros(n, dtype=int)
            ref = np.zeros(n, dtype=int)
            if i_ch is not None:
                ch[i_ch] = 1
            if i_ref is not None:
                ref[i_ref] = 1
            out.append(censored_lead_time(ch, ref, step))
        return out

    def test_counts_the_outcomes(self):
        a = aggregate_lead_times(self._make([(2, 5), (3, None), (None, 4), (None, None)]))
        assert (a.n, a.n_observed) == (4, 1)
        assert a.n_right_censored == 1
        assert a.n_left_censored == 1
        assert a.n_neither == 1

    def test_conservative_median_exists_only_with_right_censoring(self):
        right_only = aggregate_lead_times(self._make([(2, 5), (3, None)]))
        assert right_only.conservative_median_s is not None
        with_left = aggregate_lead_times(self._make([(2, 5), (None, 4)]))
        assert with_left.conservative_median_s is None
        assert "left" in with_left.conservative_median_reason

    def test_conservative_median_underestimates_the_true_one(self):
        """The censored value enters with its bound, which is lower than the true value."""
        # Challenger at 2, reference never: bound = (20 - 2) * 10 = 180 s.
        # Had the reference fired beyond the end, the lead time would have
        # been larger than 180.
        a = aggregate_lead_times(self._make([(2, None)]))
        assert a.conservative_median_s == 180.0
        assert a.observed_median_s is None

    def test_empty_list_does_not_break(self):
        a = aggregate_lead_times([])
        assert a.n == 0
        assert a.observed_median_s is None
        assert a.conservative_median_s is None


# --------------------------------------------------------------------------
# The five together
# --------------------------------------------------------------------------

class TestCreepMetricsTogether:
    def test_all_five_on_a_fake_ramp(self):
        rng = np.random.default_rng(20261017)
        step, n = 10.0, 80
        ramp = np.arange(n) * (1.0 * step / 60.0) + rng.normal(0, 0.05, n)
        clean = rng.normal(0.0, 0.05, n)
        y_ramp = (np.arange(n) >= 20).astype(int)
        y_clean = np.zeros(n, dtype=int)
        y_ref = np.zeros(n, dtype=int)  # the reference never fires

        m = creep_metrics(
            ramp, clean, step,
            y_pred_ramp=y_ramp,
            y_pred_clean=y_clean,
            y_pred_reference_ramp=y_ref,
        )
        assert m.slope.drift_in_ramp
        assert m.slope.drift_in_clean_too is False
        assert not m.rise_onset.never_rose
        assert m.coverage.net_coverage == pytest.approx(0.75)
        assert m.ratio.conservative_ratio > 1.0
        assert m.lead_time.outcome == "right_censored"
        assert m.lead_time.lower_bound_s == 600.0

    def test_without_binary_decisions_the_fields_stay_empty(self):
        m = creep_metrics(np.arange(60.0), np.zeros(60), 10.0)
        assert m.coverage is None
        assert m.lead_time is None
        assert m.ratio is not None

    def test_without_clean_ratio_and_null_stay_empty_too(self):
        m = creep_metrics(np.arange(60.0), None, 10.0)
        assert m.ratio is None
        assert m.slope.clean is None


# --------------------------------------------------------------------------
# On the two real ramps
# --------------------------------------------------------------------------

DS_CREEP = CREEP_DATASET_DIR

# The two long creep recordings and their ramp intervals, taken from the
# meta.json of the dataset and converted with the repository labeller rule
# (window_id = floor(seconds / 10)).
REAL_RAMPS = {
    "creep_slow_05": (179, 899),
    "creep_fast_10": (119, 359),
}


def _real_series(name: str, column: str = "cpu_pct_mean"):
    """Ramp and clean data of the injected node, from a real recording."""
    pd = pytest.importorskip("pandas")
    w0, w1 = REAL_RAMPS[name]
    d = pd.read_csv(DS_CREEP / "sessions" / f"{name}__test" / "aggregated_000.csv")
    g = d[d.node_name == "/creeping_node"].sort_values("window_id")
    wid = g.window_id.to_numpy()
    v = g[column].to_numpy(float)
    inside = (wid >= w0) & (wid <= w1)
    return v[inside], v[wid < w0]


@pytest.mark.skipif(not DS_CREEP.exists(), reason="creep dataset (experiments/dataset_creep) missing")
class TestOnRealRamps:
    """The metrics run on the two creep recordings of the dataset.

    The tolerances are wide on purpose: these tests serve to find out whether the module stops working on real data, not to pin a figure.
    """

    def test_slow_ramp_rises_by_about_half_a_point_per_minute(self):
        ramp, clean = _real_series("creep_slow_05")
        assert len(ramp) == 721 and len(clean) == 177
        r = slope_with_null(ramp, 10.0, clean)
        assert 0.40 < r.ramp.per_minute < 0.55
        assert r.ramp.mk.p < 1e-50
        assert r.drift_in_ramp
        assert r.drift_in_clean_too is False
        assert abs(r.clean.per_minute) < 0.05

    def test_fast_ramp_rises_by_about_one_point_per_minute(self):
        ramp, clean = _real_series("creep_fast_10")
        assert len(ramp) == 241 and len(clean) == 117
        r = slope_with_null(ramp, 10.0, clean)
        assert 0.90 < r.ramp.per_minute < 1.10
        assert r.ramp.mk.p < 1e-30
        assert r.drift_in_clean_too is False

    def test_on_real_data_raw_ratio_changes_sign_and_conservative_does_not(self):
        """The ratio trap, reproduced on real data.

        In the slow ramp the slope of the clean data is -0.0024 pp/min, i.e. noise, and the raw ratio comes out NEGATIVE on a rising ramp: because of the sign of a denominator that cannot be told apart from zero. The conservative one stays positive in both recordings.
        """
        raw_signs = []
        for name in REAL_RAMPS:
            ramp, clean = _real_series(name)
            q = slope_ratio(ramp, clean, 10.0)
            assert q.clean_flat is True
            assert q.conservative_ratio > 1.0
            raw_signs.append(np.sign(q.ratio))
        assert set(raw_signs) == {-1.0, 1.0}

    def test_rise_is_declared_early_and_the_null_does_not_fire(self):
        for name in REAL_RAMPS:
            ramp, clean = _real_series(name)
            s = monotone_rise_onset(ramp, 10.0, clean_values=clean)
            assert not s.never_rose
            assert s.ramp_fraction_consumed < 0.30
            assert s.null_fired is False


# --------------------------------------------------------------------------
# Adversarial check of 17 October 2026: cases the author had not tried
# --------------------------------------------------------------------------

class TestAdversarialCheck:
    """Edge cases found by rereading the module against it, not in its favour."""

    def test_a_matrix_no_longer_passes_as_a_series(self):
        """Before, ravel flattened silently: slope on 2x2 gave +6.0."""
        with pytest.raises(ValueError):
            slope(np.array([[1.0, 2.0], [3.0, 4.0]]), 10.0)
        with pytest.raises(ValueError):
            mann_kendall(np.zeros((3, 4)))

    def test_probabilities_no_longer_pass_as_decisions(self):
        """0.9 was truncated to 0 and the coverage came out 0.0 without saying so."""
        with pytest.raises(ValueError):
            ramp_coverage([0.9, 0.9, 0.9, 0.9])
        with pytest.raises(ValueError):
            ramp_coverage([1.999, 1.999])
        with pytest.raises(ValueError):
            censored_lead_time([0.4, 0.6], [0, 1], 10.0)
        # NaN stays an error, not a random conversion.
        with pytest.raises(ValueError):
            ramp_coverage([0.0, np.nan])

    def test_true_zeros_and_ones_still_pass(self):
        assert ramp_coverage([0.0, 1.0, 1.0]).coverage == pytest.approx(2.0 / 3.0)
        assert ramp_coverage(np.array([True, False, True])).n_covered == 2

    def test_absent_clean_is_not_called_constant(self):
        """Clean data with a single finite sample are not flat, they are missing."""
        clean = np.full(50, np.nan)
        clean[7] = 3.0
        r = slope_ratio(np.arange(60.0), clean, 10.0)
        assert r.conservative_ratio is None
        assert "cannot be estimated" in r.reason
        assert "constant" not in r.reason

    def test_empty_list_does_not_declare_censoring_that_is_not_there(self):
        a = aggregate_lead_times([])
        assert a.conservative_median_s is None
        assert a.conservative_median_reason == "no lead time to aggregate"
        assert "left" not in a.conservative_median_reason

    def test_rise_index_depends_on_the_total_ramp_length(self):
        """Declared USE OF THE FUTURE: with Bonferroni alpha depends on n.

        The first 120 points are bit-for-bit identical in the two calls, yet the declared onset moves. It is a retrospective measure, not an online latency, and two ramps of different length are not compared.
        """
        rng = np.random.default_rng(20261017)
        head = np.arange(120, dtype=float) * 0.05 + rng.normal(0, 0.5, 120)
        tail = np.arange(600, dtype=float) * 0.05 + 6.0 + rng.normal(0, 0.5, 600)
        short = monotone_rise_onset(head, 10.0)
        long = monotone_rise_onset(np.concatenate([head, tail]), 10.0)
        assert long.effective_alpha < short.effective_alpha
        assert long.index > short.index

    def test_scan_uses_normal_even_where_mann_kendall_uses_exact(self):
        """Documented in N_MIN_RISE: the two routes give different p below 40."""
        from ros2_anomaly.evaluation.creep import _p_normal

        v = np.arange(5.0)
        exact = mann_kendall(v)
        s, ties = _s_and_ties(v)
        _, normal = _p_normal(s, 5, ties)
        assert exact.method == "exact"
        assert exact.p == pytest.approx(0.016667, abs=1e-5)
        assert normal == pytest.approx(0.027486, abs=1e-5)
        # The minimum of 5 points holds anyway with both routes.
        v4 = np.arange(4.0)
        s4, ties4 = _s_and_ties(v4)
        assert _p_normal(s4, 4, ties4)[1] > 0.05

    def test_metric_5_rewards_the_always_on_detector(self):
        """The hole declared in the module docstring, pinned here.

        It serves to make the test fail if someone adds a net lead time and forgets to remove the warning, or vice versa.
        """
        n = 100
        ref = np.zeros(n, dtype=int)
        good = np.zeros(n, dtype=int)
        good[40] = 1
        always = np.ones(n, dtype=int)
        lead_good = censored_lead_time(good, ref, 10.0)
        lead_always = censored_lead_time(always, ref, 10.0)
        assert lead_good.lower_bound_s == 600.0
        assert lead_always.lower_bound_s == 1000.0
        assert lead_always.lower_bound_s > lead_good.lower_bound_s
        # Metric 3, with the clean data, unmasks it: that is the pair.
        assert ramp_coverage(always, y_pred_clean=np.ones(n, dtype=int)).net_coverage == 0.0
        assert ramp_coverage(good, y_pred_clean=np.zeros(n, dtype=int)).net_coverage > 0.0

    def test_the_other_four_metrics_do_not_reward_chance(self):
        rng = np.random.default_rng(5)
        n, step = 300, 10.0
        m = creep_metrics(
            rng.normal(0.0, 1.0, n), rng.normal(0.0, 1.0, n), step,
            y_pred_ramp=(rng.random(n) < 0.5).astype(int),
            y_pred_clean=(rng.random(n) < 0.5).astype(int),
            y_pred_reference_ramp=np.zeros(n, dtype=int),
        )
        assert m.slope.drift_in_ramp is False
        assert m.rise_onset.never_rose is True
        assert abs(m.coverage.net_coverage) < 0.10
        assert abs(m.ratio.conservative_ratio) < 3.0

    def test_a_single_window_breaks_none_of_the_five(self):
        m = creep_metrics([5.0], [3.0], 10.0, y_pred_ramp=[1],
                          y_pred_reference_ramp=[0])
        assert m.slope.drift_in_ramp is False
        assert m.rise_onset.never_rose is True
        assert m.coverage.coverage == 1.0
        assert m.lead_time.outcome == "right_censored"
        assert m.ratio.ratio is None
