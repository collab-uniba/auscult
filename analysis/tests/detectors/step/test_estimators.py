"""Tests for the statistical estimators.

The focus is on two properties:

1. Numerical correctness on synthetic data (Gaussian, log-normal).
2. Robustness of the median/MAD estimator versus the mean/std one
   when contamination is introduced, which is the core motivation for
   offering both.
"""

from __future__ import annotations


import numpy as np
import pytest

from ros2_anomaly.detectors.step.estimators import MeanStdEstimator, MedianMadEstimator, build_estimator


class TestMeanStdEstimator:
    def test_fit_on_zeros_gives_zero_bounds(self):
        est = MeanStdEstimator(k=3.0)
        est.fit([0.0, 0.0, 0.0, 0.0])
        lo, hi = est.bounds()
        assert lo == pytest.approx(0.0)
        assert hi == pytest.approx(0.0)

    def test_fit_on_constant_gives_point_bounds(self):
        est = MeanStdEstimator(k=3.0)
        est.fit([5.0] * 20)
        lo, hi = est.bounds()
        assert lo == pytest.approx(5.0)
        assert hi == pytest.approx(5.0)

    def test_bounds_cover_three_sigma_for_gaussian(self):
        rng = np.random.default_rng(seed=42)
        samples = rng.normal(loc=10.0, scale=2.0, size=10_000)
        est = MeanStdEstimator(k=3.0)
        est.fit(samples)
        lo, hi = est.bounds()
        # ~99.7% of a Gaussian falls within +/- 3 sigma.
        fraction_inside = ((samples >= lo) & (samples <= hi)).mean()
        assert fraction_inside > 0.99
        # Bounds should be centred on mu.
        assert est.mu == pytest.approx(10.0, abs=0.1)
        assert est.sigma == pytest.approx(2.0, abs=0.1)

    def test_bounds_raise_when_not_fitted(self):
        est = MeanStdEstimator(k=3.0)
        with pytest.raises(RuntimeError):
            est.bounds()

    def test_rejects_invalid_k(self):
        with pytest.raises(ValueError):
            MeanStdEstimator(k=0)
        with pytest.raises(ValueError):
            MeanStdEstimator(k=-1)

    def test_fit_is_idempotent(self):
        est = MeanStdEstimator(k=3.0)
        est.fit([1.0, 2.0, 3.0, 4.0, 5.0])
        first = est.bounds()
        est.fit([1.0, 2.0, 3.0, 4.0, 5.0])
        second = est.bounds()
        assert first == second

    def test_rejects_insufficient_samples(self):
        est = MeanStdEstimator(k=3.0)
        est.fit([])
        assert not est.is_fitted()
        est.fit([42.0])
        assert not est.is_fitted()


class TestMedianMadEstimator:
    def test_bounds_on_symmetric_data(self):
        est = MedianMadEstimator(k=4.45)
        est.fit([1, 2, 3, 4, 5, 6, 7, 8, 9])
        lo, hi = est.bounds()
        assert est.median == pytest.approx(5.0)
        # MAD of 1..9 around 5 is median of [4,3,2,1,0,1,2,3,4] = 2.
        assert est.mad == pytest.approx(2.0)
        assert lo == pytest.approx(5.0 - 4.45 * 2.0)
        assert hi == pytest.approx(5.0 + 4.45 * 2.0)

    def test_default_k_approximates_three_sigma_for_gaussian(self):
        rng = np.random.default_rng(seed=123)
        samples = rng.normal(loc=0.0, scale=1.0, size=50_000)
        est_robust = MedianMadEstimator()  # default k ~ 4.45
        est_robust.fit(samples)
        lo_r, hi_r = est_robust.bounds()
        # Expected coverage under a Gaussian is ~99.7%, same as 3-sigma.
        fraction_inside = ((samples >= lo_r) & (samples <= hi_r)).mean()
        assert fraction_inside == pytest.approx(0.997, abs=0.01)

    def test_mean_std_and_median_mad_agree_on_clean_gaussian(self):
        rng = np.random.default_rng(seed=7)
        samples = rng.normal(loc=5.0, scale=1.5, size=20_000)

        mean_std = MeanStdEstimator(k=3.0)
        mean_std.fit(samples)
        lo_m, hi_m = mean_std.bounds()

        median_mad = MedianMadEstimator()
        median_mad.fit(samples)
        lo_r, hi_r = median_mad.bounds()

        # Within ~5% on a clean sample of this size.
        assert lo_r == pytest.approx(lo_m, rel=0.05)
        assert hi_r == pytest.approx(hi_m, rel=0.05)

    def test_median_mad_resists_contamination_better_than_mean_std(self):
        """Core rationale for offering the robust estimator.

        Add a small number of extreme outliers to an otherwise clean
        Gaussian dataset. The mean/std threshold should widen dramatically;
        the median/MAD threshold should barely move.
        """
        rng = np.random.default_rng(seed=99)
        clean = rng.normal(loc=2.0, scale=0.3, size=1_000)
        outliers = np.array([15.0, 20.0, 18.0, 17.0, 16.0])
        contaminated = np.concatenate([clean, outliers])

        mean_std = MeanStdEstimator(k=3.0)
        mean_std.fit(contaminated)
        lo_m, hi_m = mean_std.bounds()

        median_mad = MedianMadEstimator()
        median_mad.fit(contaminated)
        lo_r, hi_r = median_mad.bounds()

        # The mean/std upper bound should be pulled well above the true
        # distribution's 3-sigma (2.0 + 0.9 = 2.9), failing to flag outliers.
        assert hi_m > 3.0
        # The median/MAD upper bound should stay close to the true
        # distribution.
        assert hi_r < 3.5
        # And crucially, the robust bound must flag a 15.0 outlier.
        assert 15.0 > hi_r

    def test_rejects_invalid_k(self):
        with pytest.raises(ValueError):
            MedianMadEstimator(k=0)

    def test_not_fitted_on_insufficient_samples(self):
        est = MedianMadEstimator()
        est.fit([7.0])
        assert not est.is_fitted()


class TestFactory:
    def test_build_mean_std_with_default_k(self):
        est = build_estimator("mean_std")
        assert isinstance(est, MeanStdEstimator)
        assert est.k == 3.0

    def test_build_median_mad_with_default_k(self):
        est = build_estimator("median_mad")
        assert isinstance(est, MedianMadEstimator)
        assert est.k == pytest.approx(4.4478, abs=0.001)

    def test_build_with_explicit_k(self):
        est = build_estimator("mean_std", k=2.5)
        assert est.k == 2.5

    def test_factory_accepts_variants_of_kind_string(self):
        build_estimator("MEAN_STD")
        build_estimator("Median-MAD")

    def test_factory_rejects_unknown_kind(self):
        with pytest.raises(ValueError):
            build_estimator("isolation_forest")
