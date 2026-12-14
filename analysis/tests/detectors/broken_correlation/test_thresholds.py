"""Tests for threshold selection (quantile and POT/GPD)."""

from __future__ import annotations

import numpy as np
import pytest

from ros2_anomaly.detectors.broken_correlation.thresholds import apply_threshold, pooled_pot, pot, quantile, robust_std


def test_quantile_matches_numpy():
    scores = np.arange(100.0)
    assert quantile(scores, q=0.995) == pytest.approx(np.quantile(scores, 0.995))


def test_quantile_ignores_nan():
    scores = np.array([0.0, 1.0, np.nan, 2.0])
    assert quantile(scores, q=1.0) == 2.0


def test_apply_threshold_is_strict():
    pred = apply_threshold(np.array([0.5, 1.0, 1.5, np.nan]), 1.0)
    assert pred.dtype == bool
    assert list(pred) == [False, False, True, False]


def test_pot_on_known_gpd_sample():
    """
    Sample from a GPD with known shape/scale via the inverse CDF and check
    the POT threshold is finite and above the initial (0.98) quantile.
    """
    rng = np.random.default_rng(42)
    gamma, sigma = 0.25, 1.0
    u = rng.uniform(size=5000)
    scores = (sigma / gamma) * ((1.0 - u) ** (-gamma) - 1.0)

    thr = pot(scores, q_risk=1e-3, init_quantile=0.98)
    assert np.isfinite(thr)
    assert thr > np.quantile(scores, 0.98)
    # q_risk=1e-3 extrapolates towards the 0.999 quantile: the threshold must
    # be in a plausible neighbourhood of it, not at the fallback max+3*range.
    assert thr > np.quantile(scores, 0.99)
    assert thr < scores.max() + 3.0 * (scores.max() - scores.min())


def test_pot_small_sample_fallback_is_reachable():
    # n=30: even the adaptive 0.90 tail has < 5 excesses -> fallback to the
    # empirical quantile(0.995), which is finite and REACHABLE (not the old
    # max + 3 * range that no test score could exceed).
    scores = np.arange(30.0)
    thr = pot(scores)
    assert np.isfinite(thr)
    assert thr == pytest.approx(np.quantile(scores, 0.995))
    assert thr <= scores.max()


def test_pot_degenerate_scores():
    # All-zero training scores (e.g. the `zero` model): quantile fallback
    # gives 0.0 and the STRICT > of apply_threshold still flags nothing.
    thr = pot(np.zeros(30))
    assert np.isfinite(thr)
    assert thr == 0.0
    assert not apply_threshold(np.zeros(10), thr).any()


def test_pot_sparse_tail_fallback():
    # Constant scores with n >= 50: every candidate tail is empty ->
    # quantile fallback; strict > still flags nothing.
    scores = np.full(100, 5.0)
    thr = pot(scores)
    assert np.isfinite(thr)
    assert thr == 5.0
    assert not apply_threshold(scores, thr).any()


def test_pot_adaptive_short_training():
    # n=61 (the phase5 regime): 0.98 leaves ~1 excess, the adaptive default
    # retries at 0.90 (6 excesses) and fits a real GPD tail instead of
    # falling back. The threshold extrapolates above the training max but
    # stays in a reachable neighbourhood, far below max + 3 * range.
    rng = np.random.default_rng(7)
    scores = rng.lognormal(mean=0.0, sigma=0.5, size=61)
    thr = pot(scores)
    assert np.isfinite(thr)
    assert thr > np.quantile(scores, 0.90)
    assert thr < scores.max() + 3.0 * (scores.max() - scores.min())
    # Explicit init_quantile disables the adaptive retry: 0.98 on n=61 has
    # a too-sparse tail -> quantile(0.995) fallback.
    assert pot(scores, init_quantile=0.98) == pytest.approx(
        np.quantile(scores, 0.995)
    )


def test_robust_std():
    rng = np.random.default_rng(0)
    scores = rng.normal(loc=5.0, scale=2.0, size=5000)
    # 1.4826 * MAD is a consistent estimator of the Gaussian std.
    assert robust_std(scores) == pytest.approx(2.0, rel=0.1)
    # Degenerate distribution: floored, never a zero divisor.
    assert robust_std(np.zeros(50)) > 0.0


def test_pooled_pot_centers_per_run_offsets():
    # FIX A: standardization must CENTER on the per-run median, not just
    # divide by the per-run robust std. Two runs with identical shape but a
    # +100 offset must get the same threshold shifted by exactly +100, and
    # the offset run must not drag the other run's threshold.
    rng = np.random.default_rng(3)
    base = rng.lognormal(mean=0.0, sigma=0.5, size=200)
    thr_std, thrs = pooled_pot([base, base + 100.0])
    assert len(thrs) == 2
    assert thrs[1] - thrs[0] == pytest.approx(100.0)
    # Centered standardized scores are offset-invariant: pooling with the
    # shifted run matches pooling the run with itself (up to the float
    # rounding of (x + 100) - (median + 100), which can move one borderline
    # excess in or out of the GPD tail).
    thr_std_same, thrs_same = pooled_pot([base, base])
    assert thr_std == pytest.approx(thr_std_same, rel=0.02)
    assert thrs[0] == pytest.approx(thrs_same[0], rel=0.02)
    # The mapped-back threshold sits above the run's bulk, in its own units.
    assert thrs[0] > np.quantile(base, 0.9)
    # Without centering (the old behaviour) the offset run's threshold would
    # be thr_std * scale, FAR below its own median: it must not be.
    assert thrs[1] > np.median(base + 100.0)


def test_pooled_pot_rejects_empty():
    with pytest.raises(ValueError):
        pooled_pot([])
