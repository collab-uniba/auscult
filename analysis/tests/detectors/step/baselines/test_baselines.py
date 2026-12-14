"""Smoke tests for the 3 SotA baselines.

We don't try to validate exact numerical equivalence with reference
implementations (river/spot-detector). The goal is:
  - Each detector implements the protocol.
  - On a clear toy signal (Gaussian baseline, large spike at the end),
    each detector flags the spike and does NOT flag the normal samples.
"""

from __future__ import annotations

import random

from ros2_anomaly.detectors.step.baselines import ADWINDetector, SPOTDetector, ZScoreDetector, make_detector


def _toy_baseline(n: int = 500, seed: int = 0) -> list[float]:
    """N(0, 1) baseline."""
    rng = random.Random(seed)
    return [rng.gauss(0.0, 1.0) for _ in range(n)]


# ─────────────────── ZScore ───────────────────


def test_zscore_flags_large_spike():
    det = ZScoreDetector(k_threshold=3.0)
    det.fit(_toy_baseline())
    # Normal sample should not flag
    assert det.predict(0.5) is False
    # Big spike should flag
    assert det.predict(10.0) is True


def test_zscore_no_fit_no_flag():
    det = ZScoreDetector()
    # Without fit, predict returns False (safe default)
    assert det.predict(100.0) is False


def test_zscore_robust_uses_mad():
    det = ZScoreDetector(k_threshold=3.0, use_robust=True)
    det.fit(_toy_baseline(n=100))
    # MAD/median is more robust than mean/std
    assert det.predict(0.0) is False
    assert det.predict(20.0) is True


def test_zscore_handles_nan():
    det = ZScoreDetector()
    det.fit([1.0, 2.0, 3.0, 4.0, 5.0])
    # NaN value should not cause an error and should not flag
    assert det.predict(float("nan")) is False


# ─────────────────── SPOT ───────────────────


def test_spot_flags_extreme_value():
    det = SPOTDetector(q=1e-3)
    det.fit(_toy_baseline(n=1000))
    assert det.predict(0.5) is False
    # Way above the 99.9th percentile of N(0,1) ≈ 3.09
    assert det.predict(10.0) is True


def test_spot_handles_too_few_baseline_samples():
    """With < 50 baseline samples we use a max-based fallback, no crash."""
    det = SPOTDetector()
    det.fit([1.0, 2.0, 3.0])
    # Should not crash; behavior is implementation-defined for tiny baselines.
    assert det.predict(100.0) is True


def test_spot_q_controls_sensitivity():
    """Smaller q → fewer alarms (more conservative threshold)."""
    base = _toy_baseline(n=1000)
    d_loose = SPOTDetector(q=1e-2)
    d_tight = SPOTDetector(q=1e-5)
    d_loose.fit(base)
    d_tight.fit(base)
    # The tight threshold should be at least as high as the loose one
    assert d_tight.zq is not None
    assert d_loose.zq is not None
    assert d_tight.zq >= d_loose.zq


# ─────────────────── ADWIN ───────────────────


def test_adwin_detects_mean_shift():
    """ADWIN should flag a clear distribution shift after enough samples."""
    det = ADWINDetector(delta=0.002)
    det.fit(_toy_baseline(n=200))
    # Stream a number of "drifted" samples; expect at least one detection.
    rng = random.Random(1)
    detections = 0
    for _ in range(50):
        v = rng.gauss(5.0, 1.0)  # mean shifted by 5σ
        if det.predict(v):
            detections += 1
    assert detections >= 1


def test_adwin_no_drift_under_stationary():
    """ADWIN on a stationary stream should rarely fire."""
    det = ADWINDetector(delta=0.002)
    det.fit(_toy_baseline(n=200))
    rng = random.Random(2)
    detections = 0
    for _ in range(50):
        v = rng.gauss(0.0, 1.0)  # same distribution
        if det.predict(v):
            detections += 1
    # With small delta we expect < 5% spurious detections in 50 samples.
    assert detections <= 3, f"Got {detections} false positives, expected ≤ 3"


# ─────────────────── factory ───────────────────


def test_factory_creates_known_detectors():
    for name in ["zscore", "spot", "adwin", "zscore_robust"]:
        d = make_detector(name)
        assert d.name in {"zscore", "spot", "adwin"}


def test_factory_rejects_unknown():
    import pytest
    with pytest.raises(ValueError):
        make_detector("does_not_exist")


# ─────────────────── Ensemble voting ───────────────────


from ros2_anomaly.detectors.step.baselines import (EnsembleVoter, VOTING_RULES, ensemble_predictions, make_threshold_rule)


def test_voting_rule_any():
    fn = VOTING_RULES["any"]
    assert fn([0, 0, 0, 0]) == 0
    assert fn([1, 0, 0, 0]) == 1
    assert fn([1, 1, 1, 1]) == 1


def test_voting_rule_majority():
    fn = VOTING_RULES["majority"]
    assert fn([0, 0, 0, 0]) == 0
    assert fn([1, 0, 0, 0]) == 0      # 1 vote, NOT majority
    assert fn([1, 1, 0, 0]) == 1      # 2 votes, majority
    assert fn([1, 1, 1, 0]) == 1


def test_voting_rule_strict():
    fn = VOTING_RULES["strict"]
    assert fn([1, 1, 0, 0]) == 0      # only 2 votes
    assert fn([1, 1, 1, 0]) == 1      # 3 votes
    assert fn([1, 1, 1, 1]) == 1


def test_voting_rule_unanimous():
    fn = VOTING_RULES["unanimous"]
    assert fn([1, 1, 1, 0]) == 0      # one detractor
    assert fn([1, 1, 1, 1]) == 1
    assert fn([0, 0, 0, 0]) == 0      # all-zero is not unanimous-anomaly


def test_make_threshold_rule_custom():
    fn = make_threshold_rule(min_votes=3)
    assert fn([1, 1, 0, 0]) == 0
    assert fn([1, 1, 1, 0]) == 1
    assert fn([1, 1, 1, 1, 1]) == 1


def test_ensemble_predictions_majority():
    votes = {
        0: [0, 0, 0, 0],   # all clean
        1: [1, 0, 0, 0],   # only L1
        2: [1, 1, 0, 0],   # L1 + Z
        3: [1, 1, 1, 0],   # 3/4
        4: [1, 1, 1, 1],   # all
    }
    pred = ensemble_predictions(votes, rule="majority")
    assert pred == {0: 0, 1: 0, 2: 1, 3: 1, 4: 1}


def test_ensemble_predictions_unanimous():
    votes = {0: [1, 1, 1, 0], 1: [1, 1, 1, 1]}
    pred = ensemble_predictions(votes, rule="unanimous")
    assert pred == {0: 0, 1: 1}


def test_ensemble_predictions_unknown_rule():
    import pytest
    with pytest.raises(ValueError):
        ensemble_predictions({0: [1, 0]}, rule="not_a_rule")


def test_ensemble_voter_streaming():
    voter = EnsembleVoter(rule="majority", n_detectors=4)
    voter.vote(0, 1)  # L1
    voter.vote(1, 0)  # Z-score
    voter.vote(2, 1)  # SPOT
    voter.vote(3, 0)  # ADWIN
    assert voter.decide() == 1   # 2/4 majority
    voter.reset()
    voter.vote(0, 0)
    voter.vote(1, 0)
    voter.vote(2, 0)
    voter.vote(3, 0)
    assert voter.decide() == 0


def test_ensemble_voter_missing_votes_treated_as_zero():
    """If only 2/4 detectors voted, the missing 2 are treated as 0."""
    voter = EnsembleVoter(rule="majority", n_detectors=4)
    voter.vote(0, 1)
    voter.vote(1, 1)
    # 2 detectors haven't voted: treated as 0 → 2/4 → majority → flag
    assert voter.decide() == 1
    voter.reset()
    voter.vote(0, 1)  # only one voted
    assert voter.decide() == 0   # 1/4 not majority
