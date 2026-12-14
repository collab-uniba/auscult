"""Tests for ros2_anomaly.evaluation.vus_pr: dilated_ap and the real VUS-PR."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from ros2_anomaly.evaluation.vus_pr import default_l_max, default_vus_window, dilated_ap, vus_pr


class TestDilatedAp:
    def test_perfect_ranking_returns_one(self):
        # Anomalous points have the highest scores → AUC-PR = 1 at any L.
        y_true = np.array([0, 0, 1, 1, 0, 0, 0, 0, 0, 0])
        scores = np.array([0.0, 0.1, 0.99, 0.95, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0])
        v = dilated_ap(scores, y_true, l_max=4)
        assert v == pytest.approx(1.0, abs=1e-6)

    def test_anti_perfect_ranking_below_perfect(self):
        # Anomalous points have the LOWEST scores. Without dilation (l_max=0),
        # this ranking is the worst possible and AUC-PR is much below 1.
        y_true = np.array([0, 0, 1, 1, 0, 0, 0, 0, 0, 0])
        scores = np.array([0.99, 0.95, 0.0, 0.1, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3])
        v_no_dilation = dilated_ap(scores, y_true, l_max=0)
        v_with_dilation = dilated_ap(scores, y_true, l_max=2)
        # No dilation: anti-perfect should be far below 1.0.
        assert v_no_dilation < 0.3
        # With L>0, the dilated ground truth makes near-misses count, so the
        # score climbs but should still stay strictly below 1.
        assert v_with_dilation < 1.0

    def test_no_anomaly_returns_zero(self):
        y_true = np.array([0, 0, 0, 0, 0])
        scores = np.array([0.5, 0.6, 0.7, 0.8, 0.9])
        v = dilated_ap(scores, y_true, l_max=2)
        assert v == pytest.approx(0.0)

    def test_random_scores_below_perfect(self):
        rng = np.random.default_rng(42)
        y_true = np.zeros(100, dtype=int)
        y_true[40:50] = 1
        scores = rng.uniform(0, 1, size=100)
        v = dilated_ap(scores, y_true, l_max=8)
        # random ranking should give roughly the prevalence (~0.1)
        assert 0.0 < v < 0.5

    def test_l_max_zero_equals_auc_pr(self):
        # With l_max=0 we only do the L=0 case (classical AUC-PR).
        y_true = np.array([0, 1, 1, 0, 0])
        scores = np.array([0.1, 0.9, 0.8, 0.2, 0.1])
        v = dilated_ap(scores, y_true, l_max=0)
        # With perfect ranking, AUC-PR = 1
        assert v == pytest.approx(1.0)

    def test_invalid_shape_mismatch(self):
        with pytest.raises(ValueError):
            dilated_ap(np.array([0.1, 0.9]), np.array([0, 1, 0]))

    def test_invalid_l_max(self):
        with pytest.raises(ValueError):
            dilated_ap(np.array([0.1, 0.9]), np.array([0, 1]), l_max=-1)

    def test_invalid_l_step(self):
        with pytest.raises(ValueError):
            dilated_ap(np.array([0.1, 0.9]), np.array([0, 1]), l_step=0)


def _project_scale_run(rng=None):
    """A run at this project's real scale: 55 windows, one 7-window anomaly.

    Matches the median injection run of the TIAGo Pro campaign (prevalence
    12.7%). The metric has to work HERE, not on toy arrays.
    """
    y = np.zeros(55, dtype=int)
    y[25:32] = 1
    perfect = y.astype(float)
    return y, perfect


class TestLMaxDerivation:
    """The derived tolerance: half an event, but within the cap on clean points.

    The cap arrived on 17 October 2026: without it the buffer grew with the event and raised the random floor. These tests pin the numbers the new rule must give, so that anyone touching CLEAN_FRACTION_FOR_BUFFER notices at once.
    """

    def test_half_event_when_the_series_allows_it(self):
        y = np.zeros(55, dtype=int)
        y[25:32] = 1  # one segment of length 7
        # half an event would be 3, but the cap leaves 0.10*48/2 = 2.4 -> 2.
        assert default_l_max(y) == 2

    def test_two_segments_pay_the_buffer_twice(self):
        y = np.zeros(60, dtype=int)
        y[10:14] = 1  # length 4
        y[40:50] = 1  # length 10
        # half the median 7 would be 3, but two segments share the cap:
        # 0.10*46/(2*2) = 1.15 -> 1.
        assert default_l_max(y) == 1

    def test_no_anomaly_gives_zero(self):
        assert default_l_max(np.zeros(20, dtype=int)) == 0

    def test_too_short_series_zeroes_the_tolerance(self):
        y = np.zeros(20, dtype=int)
        y[5] = 1
        # 0.10*19/2 = 0.95 -> 0. No buffer: on 20 points the tolerance cannot
        # be afforded. It is the honest answer, not an error.
        assert default_l_max(y) == 0


class TestSeparationAtProjectScale:
    """Regression guard for the l_max=16 saturation defect.

    With the old fixed default, on a 55-window run a perfect detector scored
    0.702 while the best of 2000 random detectors scored 0.704: the metric
    could not tell them apart. These tests fail if that regime returns.
    """

    def test_derived_l_max_separates_perfect_from_random(self):
        """The invariant that the old default violated: random never wins.

        With l_max=16 the best of 2000 random detectors scored 0.704 against a
        perfect detector's 0.702. With the derived l_max the perfect detector
        must beat every random draw, by a wide margin on average.
        """
        y, perfect = _project_scale_run()
        rng = np.random.default_rng(0)
        v_perfect = dilated_ap(perfect, y)  # derived l_max
        randoms = [dilated_ap(rng.uniform(0, 1, size=55), y) for _ in range(2000)]
        assert v_perfect > 0.8
        assert max(randoms) < v_perfect, (
            f"a random detector reached {max(randoms):.3f} against a perfect "
            f"detector's {v_perfect:.3f}: the metric is not discriminating"
        )
        assert v_perfect - float(np.mean(randoms)) > 0.5

    def test_large_l_max_collapses_the_separation(self):
        """Documents WHY the default changed: the old value destroys the gap."""
        y, perfect = _project_scale_run()
        rng = np.random.default_rng(0)
        with pytest.warns(RuntimeWarning, match="saturates"):
            v_perfect = dilated_ap(perfect, y, l_max=16)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            randoms = [dilated_ap(rng.uniform(0, 1, size=55), y, l_max=16) for _ in range(200)]
        gap_wide = v_perfect - float(np.mean(randoms))
        v_ok = dilated_ap(perfect, y)
        randoms_ok = [dilated_ap(rng.uniform(0, 1, size=55), y) for _ in range(200)]
        gap_ok = v_ok - float(np.mean(randoms_ok))
        assert gap_ok > 2 * gap_wide, (
            f"derived l_max must separate far better than l_max=16 "
            f"(got {gap_ok:.3f} vs {gap_wide:.3f})"
        )

    def test_saturation_warning_names_the_coverage(self):
        y, perfect = _project_scale_run()
        with pytest.warns(RuntimeWarning, match=r"covers \d+% of 55 points"):
            dilated_ap(perfect, y, l_max=16)

    def test_no_warning_at_derived_l_max(self):
        y, perfect = _project_scale_run()
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            dilated_ap(perfect, y)  # must not warn


class TestVusPrIsTheRealThing:
    def test_vus_pr_is_not_dilated_ap(self):
        assert vus_pr is not dilated_ap

    def test_perfect_detector_scores_one(self):
        y, perfect = _project_scale_run()
        assert vus_pr(perfect, y) == pytest.approx(1.0, abs=1e-9)

    def test_random_never_beats_perfect(self):
        y, perfect = _project_scale_run()
        rng = np.random.default_rng(0)
        v = vus_pr(perfect, y)
        randoms = [vus_pr(rng.uniform(0, 1, size=55), y) for _ in range(300)]
        assert max(randoms) < v
        assert v - float(np.mean(randoms)) > 0.7

    def test_no_anomaly_returns_zero(self):
        assert vus_pr(np.array([0.5, 0.6, 0.7]), np.array([0, 0, 0])) == 0.0

    def test_default_window_is_twice_the_half_width(self):
        y = np.zeros(55, dtype=int)
        y[25:32] = 1
        # The window is always twice the half-width, so window//2 is exactly
        # that and no point is lost to rounding. It was 7 (the median) until
        # 17 October 2026.
        assert default_vus_window(y) == 2 * default_l_max(y) == 4

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError):
            vus_pr(np.array([0.1, 0.9]), np.array([0, 1, 0]))


class TestAgreesWithOfficialTSBAD:
    """Numerical equivalence with github.com/TheDatumOrg/TSB-AD.

    Skipped when the package is absent: the port exists precisely so the
    repository does not depend on it at runtime.
    """

    @staticmethod
    def _official(y, s, window):
        gc = pytest.importorskip(
            "TSB_AD.evaluation.basic_metrics",
            reason="TSB-AD not installed; equivalence check skipped",
        ).generate_curve
        return gc(y.astype(int), s, window)[-1]

    @pytest.mark.parametrize(
        "n,segs,window",
        [
            (55, [(25, 32)], 6),
            (100, [(40, 50)], 10),
            (200, [(30, 45), (120, 130)], 12),
            (300, [(10, 20), (150, 170), (250, 255)], 8),
            (80, [(0, 6)], 6),      # anomaly at the very start
            (80, [(72, 79)], 6),    # anomaly at the very end
        ],
    )
    def test_matches_reference(self, n, segs, window):
        rng = np.random.default_rng(7)
        y = np.zeros(n, dtype=int)
        for a, b in segs:
            y[a:b] = 1
        for _ in range(3):
            s = rng.uniform(0, 1, size=n)
            assert vus_pr(s, y, window=window) == pytest.approx(
                self._official(y, s, window), abs=1e-9
            )


class TestDegenerateInputs:
    """Adversarial check of 17 October 2026: the two inputs that gave a
    plausible number instead of an error.

    They are the most dangerous because the number ends up in a table. All the values quoted here were measured before the fix, with the same code.
    """

    def test_nan_scores_rejected_instead_of_giving_a_number(self):
        """Before: -0.1148, i.e. outside the declared range [0, 1]."""
        y = np.zeros(55, dtype=int)
        y[25:32] = 1
        s = np.random.default_rng(0).uniform(0, 1, 55)
        s[y == 1] = np.nan
        with pytest.raises(ValueError, match="NaN"):
            vus_pr(s, y)
        with pytest.raises(ValueError, match="NaN"):
            dilated_ap(s, y)

    def test_infinity_stays_allowed(self):
        """Infinity has a well-defined order: it is not the NaN case."""
        y = np.zeros(55, dtype=int)
        y[25:32] = 1
        s = np.zeros(55)
        s[y == 1] = np.inf
        assert vus_pr(s, y) == pytest.approx(1.0, abs=1e-9)

    def test_all_anomalous_series_rejected_instead_of_giving_zero(self):
        """Before: 0.0 for the perfect detector, the same as "no anomaly".

        On the same series dilated_ap and sklearn give 1.0, and the TSB-AD reference raises IndexError. The zero was the only one of the three not to say so.
        """
        y = np.ones(20, dtype=int)
        with pytest.raises(ValueError, match="all anomalous"):
            vus_pr(y.astype(float), y)
        # Series of a single anomalous point: same degenerate case.
        with pytest.raises(ValueError, match="all anomalous"):
            vus_pr(np.array([0.9]), np.array([1]))

    def test_no_anomaly_stays_zero(self):
        """The documented case must not be swept away by the degenerate one."""
        assert vus_pr(np.array([0.5, 0.6, 0.7]), np.array([0, 0, 0])) == 0.0


class TestRankInvariance:
    """A rank metric must not look at the scale of the scores.

    Measured on 17 October 2026: vus_pr is invariant to exact precision (gap 0.0) under multiplication, translation, exponential and replacement by rank. It is a safety net for the day someone normalises the scores upstream.
    """

    def test_vus_pr_unchanged_by_a_monotone_transform(self):
        y = np.zeros(55, dtype=int)
        y[25:32] = 1
        s = np.random.default_rng(11).uniform(0, 1, 55)
        expected = vus_pr(s, y)
        for transform in (lambda x: x * 1000.0, lambda x: x - 7.0, np.exp,
                          lambda x: np.argsort(np.argsort(x)).astype(float)):
            assert vus_pr(transform(s), y) == pytest.approx(expected, abs=1e-12)

    def test_always_alarm_detector_scores_about_the_prevalence(self):
        """Constant score: no ordering, so nothing more than the prevalence.
        Measured 0.5177 at prevalence 0.509 and 0.0631 at 0.055."""
        for start, end, expected in ((25, 32, 0.13), (14, 42, 0.52)):
            y = np.zeros(55, dtype=int)
            y[start:end] = 1
            v = vus_pr(np.ones(55), y)
            assert v == pytest.approx(float(y.mean()), abs=0.05), (
                f"constant scores {v:.4f} at prevalence {y.mean():.4f}"
            )
            assert v < expected + 0.1
