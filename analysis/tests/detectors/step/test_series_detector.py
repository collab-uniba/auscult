"""
Tests for L1StatGateDetector (per-series adapter for the L1 stat gate).

Covers:
  - Basic detection (large outlier flagged, normal sample not flagged)
  - Transform=log applied correctly to heavy-tail metrics
  - Estimator switch (median_mad vs mean_std)
  - n_min_samples gates the detection
  - exclude_flagged_from_buffer prevents drift attack
  - absolute_floor_gating widens too-tight bands
  - Factory integration
"""

from __future__ import annotations

import random


from ros2_anomaly.detectors.step.series_detector import L1StatGateDetector


# ────────────────────────────────────────────────────────────────────────
# basic
# ────────────────────────────────────────────────────────────────────────


def _gaussian(n: int = 500, mu: float = 0.0, sigma: float = 1.0,
              seed: int = 0) -> list[float]:
    rng = random.Random(seed)
    return [rng.gauss(mu, sigma) for _ in range(n)]


def test_flags_large_outlier_with_default_config():
    det = L1StatGateDetector(estimator="median_mad", k_gating=1.5,
                             n_min_samples=20)
    det.fit(_gaussian(n=200))
    # Normal sample: not flagged
    assert det.predict(0.5) is False
    # Big outlier: flagged
    assert det.predict(20.0) is True


def test_does_not_flag_before_n_min_samples():
    det = L1StatGateDetector(n_min_samples=50)
    det.fit([])  # empty
    # First 50 predictions must NOT flag (still accumulating). Each one
    # appends to the buffer, so by the 50th prediction the buffer has 50.
    for v in _gaussian(n=50):
        assert det.predict(v) is False
    # NOW buffer has reached n_min_samples: the next outlier should flag.
    assert det.predict(100.0) is True


def test_mean_std_estimator_works():
    det = L1StatGateDetector(estimator="mean_std", k_gating=3.0,
                             n_min_samples=20)
    det.fit(_gaussian(n=200))
    assert det.predict(0.0) is False
    assert det.predict(10.0) is True


# ────────────────────────────────────────────────────────────────────────
# transform=log
# ────────────────────────────────────────────────────────────────────────


def test_log_transform_handles_heavy_tail():
    """A heavy-tail signal that has rare large spikes should NOT be flagged
    in log-space if those spikes are within the baseline distribution."""
    det = L1StatGateDetector(transform="log", estimator="median_mad",
                             k_gating=4.45, n_min_samples=20)
    # Baseline: mostly small values, occasional large
    rng = random.Random(0)
    baseline = [rng.lognormvariate(6.0, 0.5) for _ in range(500)]
    det.fit(baseline)
    # New "normal" sample similar to baseline
    assert det.predict(500.0) is False
    # Sample WAY outside log-space distribution
    assert det.predict(100_000.0) is True


def test_log_transform_skips_non_positive():
    det = L1StatGateDetector(transform="log", n_min_samples=20)
    det.fit(_gaussian(n=200, mu=10, sigma=1, seed=1))
    # Negative values cannot be log-transformed → not flagged (safe default)
    assert det.predict(-5.0) is False
    assert det.predict(0.0) is False


# ────────────────────────────────────────────────────────────────────────
# floor
# ────────────────────────────────────────────────────────────────────────


def test_absolute_floor_widens_tight_bands():
    """If the natural half-width is tiny but floor is large, the band
    should be widened to ±floor."""
    # Baseline with very low variance
    constant = [5.0] * 200
    det = L1StatGateDetector(absolute_floor_gating=10.0, n_min_samples=20)
    det.fit(constant)
    # Without floor, ANY deviation from 5.0 would flag.
    # With floor=10, [5-10, 5+10] = [-5, 15] is the band.
    assert det.predict(5.5) is False        # within ±10
    assert det.predict(14.0) is False       # within ±10
    assert det.predict(20.0) is True        # outside


# ────────────────────────────────────────────────────────────────────────
# anti-drift
# ────────────────────────────────────────────────────────────────────────


def test_exclude_flagged_prevents_drift_attack():
    """If exclude_flagged=True, dirty samples should NOT enter the buffer
    and the bounds should NOT drift towards them."""
    det_strict = L1StatGateDetector(
        exclude_flagged_from_buffer=True, n_min_samples=20, k_gating=3.0,
    )
    det_loose = L1StatGateDetector(
        exclude_flagged_from_buffer=False, n_min_samples=20, k_gating=3.0,
    )
    base = _gaussian(n=200)
    det_strict.fit(base)
    det_loose.fit(base)
    # Stream a series of large outliers (drift attack)
    for v in [10.0] * 100:
        det_strict.predict(v)
        det_loose.predict(v)
    # After many "10.0" injected, the loose one's mean has shifted significantly
    # and might no longer flag a value of 5.0.
    # The strict one's buffer has NOT seen them: should still flag 5.0.
    # (5.0 is well outside the original N(0,1) baseline)
    assert det_strict.predict(5.0) is True, \
        "strict detector should still flag 5.0 after drift attack"


# ────────────────────────────────────────────────────────────────────────
# factory
# ────────────────────────────────────────────────────────────────────────


def test_factory_creates_l1_stat_gate():
    from ros2_anomaly.detectors.step.baselines import make_detector
    d = make_detector("median_mad_band", k_gating=2.0, n_min_samples=10)
    assert d.name == "median_mad_band"
    # Also accessible via short name
    d2 = make_detector("l1")
    assert d2.name == "median_mad_band"


def test_factory_passes_kwargs_correctly():
    from ros2_anomaly.detectors.step.baselines import make_detector
    d = make_detector("median_mad_band",
                      transform="log",
                      k_gating=1.5,
                      absolute_floor_gating=50,
                      n_min_samples=30)
    assert d.transform == "log"
    assert d.k_gating == 1.5
    assert d.absolute_floor_gating == 50
    assert d.n_min_samples == 30


# ────────────────────────────────────────────────────────────────────────
# protocol conformance
# ────────────────────────────────────────────────────────────────────────


def test_implements_series_detector_protocol():
    from ros2_anomaly.detectors.step.baselines.base import SeriesDetector
    d = L1StatGateDetector()
    assert isinstance(d, SeriesDetector)


def test_reset_clears_buffer():
    det = L1StatGateDetector(n_min_samples=10)
    det.fit(_gaussian(n=200))
    assert len(det._buffer) > 0
    det.reset()
    assert len(det._buffer) == 0
