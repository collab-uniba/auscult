"""Tests for the conformal core: p-values, multiple testing, e-values,
martingale, two-window. Property tests use seeded RNGs for determinism."""

import math

import numpy as np
import pytest

from ros2_anomaly.stats.conformal import (SimpleJumperMartingale, SplitConformal, benjamini_hochberg, benjamini_yekutieli, binomial_evalue, cross_conformal_pvalue, e_benjamini_hochberg, mean_evalue, p_to_e_calibrator, two_window_test)


# ----------------------------------------------------------------------
# SplitConformal
# ----------------------------------------------------------------------

class TestSplitConformal:
    def test_pvalue_formula_exact(self):
        sc = SplitConformal().fit([1.0, 2.0, 3.0, 4.0])
        # score 5.0: no calibration score >= 5 -> p = 1/5
        assert sc.pvalue(5.0) == pytest.approx(1 / 5)
        # score 2.5: two scores >= 2.5 -> p = 3/5
        assert sc.pvalue(2.5) == pytest.approx(3 / 5)
        # score below all -> p = 1
        assert sc.pvalue(0.0) == pytest.approx(1.0)

    def test_ties_are_conservative(self):
        sc = SplitConformal().fit([1.0, 2.0, 2.0, 3.0])
        # score == 2.0 counts both ties as >= -> (1+3)/5
        assert sc.pvalue(2.0) == pytest.approx(4 / 5)

    def test_resolution_floor(self):
        sc = SplitConformal().fit(np.arange(100))
        assert sc.resolution_floor == pytest.approx(1 / 101)
        assert sc.pvalue(1e9) == pytest.approx(1 / 101)

    def test_fpr_control_property(self):
        """Empirical FPR <= alpha for exchangeable data (property test)."""
        rng = np.random.default_rng(7)
        alpha = 0.1
        n_trials = 400
        false_positives = 0
        for _ in range(n_trials):
            data = rng.standard_normal(101)
            sc = SplitConformal().fit(data[:100])
            if sc.pvalue(data[100]) <= alpha:
                false_positives += 1
        fpr = false_positives / n_trials
        # Binomial tolerance: 3 sigma above alpha
        assert fpr <= alpha + 3 * math.sqrt(alpha * (1 - alpha) / n_trials)

    def test_extend_grows_resolution(self):
        sc = SplitConformal().fit(np.arange(50))
        floor_before = sc.resolution_floor
        sc.extend(np.arange(50, 100))
        assert sc.resolution_floor < floor_before
        assert sc.n_calibration == 100

    def test_nan_score_is_p1(self):
        sc = SplitConformal().fit([1.0, 2.0])
        assert sc.pvalue(float("nan")) == 1.0

    def test_vectorised_matches_scalar(self):
        rng = np.random.default_rng(3)
        cal = rng.standard_normal(64)
        sc = SplitConformal().fit(cal)
        tests = rng.standard_normal(32)
        vec = sc.pvalues(tests)
        for t, p in zip(tests, vec):
            assert p == pytest.approx(sc.pvalue(float(t)))

    def test_empty_calibration_raises(self):
        with pytest.raises(ValueError):
            SplitConformal().fit([float("nan")])


class TestCrossConformal:
    def test_matches_split_with_single_fold(self):
        cal = [1.0, 2.0, 3.0, 4.0]
        p_cross = cross_conformal_pvalue([cal], [2.5])
        assert p_cross == pytest.approx(SplitConformal().fit(cal).pvalue(2.5))

    def test_aggregates_over_folds(self):
        p = cross_conformal_pvalue([[1.0, 2.0], [3.0, 4.0]], [1.5, 3.5])
        # fold1: one score >= 1.5; fold2: one score >= 3.5 -> (1+2)/5
        assert p == pytest.approx(3 / 5)


# ----------------------------------------------------------------------
# Multiple testing
# ----------------------------------------------------------------------

class TestMultipleTesting:
    def test_bh_known_example(self):
        p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205])
        mask = benjamini_hochberg(p, alpha=0.05)
        # By hand: thresholds k*0.05/8; p_(2)=0.008 <= 0.0125 passes,
        # p_(3)=0.039 > 0.01875 fails -> max k = 2, reject first two.
        assert mask.tolist() == [True, True, False, False, False, False, False, False]

    def test_by_more_conservative_than_bh(self):
        rng = np.random.default_rng(11)
        p = rng.uniform(size=50)
        p[:5] = 1e-4
        bh = benjamini_hochberg(p, alpha=0.1)
        by = benjamini_yekutieli(p, alpha=0.1)
        assert by.sum() <= bh.sum()
        assert by[:5].all()  # strong signals survive BY

    def test_by_no_rejections_under_null(self):
        rng = np.random.default_rng(13)
        n_reject = 0
        trials = 200
        for _ in range(trials):
            p = rng.uniform(size=72)
            n_reject += benjamini_yekutieli(p, alpha=0.1).any()
        # Family-wise trigger rate under the null stays low
        assert n_reject / trials < 0.15

    def test_ebh_basic(self):
        e = np.array([1.0, 0.5, 200.0, 3.0])
        mask = e_benjamini_hochberg(e, alpha=0.1)
        # m/(alpha*1) = 40: only e=200 clears it
        assert mask.tolist() == [False, False, True, False]

    def test_ebh_rejects_negative_evalues(self):
        with pytest.raises(ValueError):
            e_benjamini_hochberg([-1.0, 2.0], alpha=0.1)


# ----------------------------------------------------------------------
# E-values
# ----------------------------------------------------------------------

class TestEvalues:
    def test_calibrator_validity_under_null(self):
        """E[1/(2 sqrt(p))] <= 1 for uniform p (empirical)."""
        rng = np.random.default_rng(17)
        p = rng.uniform(size=200_000)
        e = 1.0 / (2.0 * np.sqrt(p))
        assert e.mean() == pytest.approx(1.0, abs=0.05)

    def test_calibrator_values(self):
        assert p_to_e_calibrator(0.25) == pytest.approx(1.0)
        assert p_to_e_calibrator(0.01) == pytest.approx(5.0)
        assert p_to_e_calibrator(0.0) == 1e6  # capped

    def test_binomial_evalue_null_mean(self):
        """Under the baseline rate the LR e-value has mean <= 1."""
        rng = np.random.default_rng(19)
        n_cells, p0 = 16, 0.05
        es = [
            binomial_evalue(int(rng.binomial(n_cells, p0)), n_cells, p0)
            for _ in range(20_000)
        ]
        assert np.mean(es) <= 1.05

    def test_binomial_evalue_grows_under_alternative(self):
        e_low = binomial_evalue(1, 16, 0.05)
        e_high = binomial_evalue(10, 16, 0.05)
        assert e_high > e_low
        assert e_high > 100

    def test_mean_evalue(self):
        assert mean_evalue([1.0, 3.0, 5.0]) == pytest.approx(3.0)
        with pytest.raises(ValueError):
            mean_evalue([])


# ----------------------------------------------------------------------
# Martingale
# ----------------------------------------------------------------------

class TestSimpleJumperMartingale:
    def test_no_alarm_under_uniform_pvalues(self):
        """Ville: with threshold 20, trigger prob <= 5%; over seeded
        streams the empirical rate must stay near that."""
        rng = np.random.default_rng(23)
        triggers = 0
        trials = 200
        for _ in range(trials):
            m = SimpleJumperMartingale(threshold=20.0)
            for p in rng.uniform(size=500):
                m.update(float(p))
            triggers += m.triggered
        assert triggers / trials <= 0.08  # 5% bound + sampling slack

    def test_grows_under_small_pvalues(self):
        m = SimpleJumperMartingale(threshold=100.0)
        for _ in range(200):
            m.update(0.02)
        assert m.triggered
        assert m.max_capital > 100.0

    def test_alarm_on_running_max_not_current(self):
        m = SimpleJumperMartingale(threshold=100.0)
        for _ in range(200):
            m.update(0.02)
        # Decay phase: uniform p-values erode current capital
        rng = np.random.default_rng(29)
        for p in rng.uniform(size=300):
            m.update(float(p))
        assert m.triggered  # max survives the decay

    def test_alpha_spending_reset(self):
        m = SimpleJumperMartingale(threshold=100.0)
        assert m.current_threshold == 100.0
        m.reset()
        assert m.current_threshold == 200.0
        assert m.capital == 1.0
        m.reset()
        assert m.current_threshold == 400.0
        # Lifetime budget: sum(1/c_r) = 1/100 + 1/200 + 1/400 + ... <= 2/100

    def test_state_roundtrip(self):
        m = SimpleJumperMartingale()
        for p in [0.1, 0.4, 0.02]:
            m.update(p)
        state = m.get_state()
        m2 = SimpleJumperMartingale()
        m2.set_state(state)
        m.update(0.3)
        m2.update(0.3)
        assert m.capital == pytest.approx(m2.capital)

    def test_rejects_invalid_pvalue(self):
        m = SimpleJumperMartingale()
        with pytest.raises(ValueError):
            m.update(1.5)


# ----------------------------------------------------------------------
# Two-window test
# ----------------------------------------------------------------------

class TestTwoWindow:
    def test_no_drift_same_distribution(self):
        rng = np.random.default_rng(31)
        ref = rng.standard_normal(200)
        false_alarms = sum(
            two_window_test(ref, rng.standard_normal(40), rng=rng).drifted
            for _ in range(50)
        )
        assert false_alarms / 50 < 0.1

    def test_detects_mean_shift(self):
        rng = np.random.default_rng(37)
        ref = rng.standard_normal(200)
        res = two_window_test(ref, rng.standard_normal(40) + 2.0, rng=rng)
        assert res.drifted

    def test_detects_slow_creep_accumulated(self):
        """The frozen reference sees the creep once the level has moved:
        a +2%/min ramp on a 10 s cadence shifts the recent window mean
        by ~4 units of noise after one hour."""
        rng = np.random.default_rng(41)
        ref = rng.standard_normal(200)
        ramp_level = 4.0  # accumulated drift in sigma units
        recent = rng.standard_normal(40) + ramp_level
        assert two_window_test(ref, recent, rng=rng).drifted

    def test_constant_reference_any_change(self):
        ref = np.full(50, 3.0)
        rng = np.random.default_rng(43)
        same = two_window_test(ref, np.full(10, 3.0), rng=rng)
        assert not same.drifted
        changed = two_window_test(ref, np.full(10, 3.5), rng=rng)
        assert changed.drifted

    def test_small_windows_raise(self):
        with pytest.raises(ValueError):
            two_window_test([1.0] * 4, [1.0] * 10)
