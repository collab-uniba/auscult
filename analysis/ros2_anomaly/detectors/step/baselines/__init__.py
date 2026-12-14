"""SotA baselines + ensemble voting for Phase 4 comparison."""

from .adwin import ADWINDetector
from .base import SeriesDetector
from .ensemble import (
    VOTING_RULES,
    EnsembleVoter,
    ensemble_predictions,
    make_threshold_rule,
)
from .spot import SPOTDetector
from .zscore import ZScoreDetector


def make_detector(name: str, **kwargs) -> SeriesDetector:
    """Factory: instantiate a detector by short name.

    Recognised names:
      - "zscore": vanilla 3σ Z-score (use_robust=True for median/MAD variant)
      - "zscore_robust": median/MAD Z-score with k=4.45 (Gaussian-equivalent)
      - "spot": Streaming Peaks Over Threshold (Siffer KDD'17, simplified)
      - "adwin": Adaptive Windowing (Bifet & Gavaldà SDM'07, single-window)
      - "l1" or "median_mad_band": per-series L1 statistical gate (lazy-loaded
        from ros2_anomaly.detectors.step.series_detector to avoid a circular import)
    """
    name_l = name.strip().lower()
    if name_l == "zscore":
        return ZScoreDetector(**kwargs)
    if name_l == "zscore_robust":
        kwargs.setdefault("use_robust", True)
        kwargs.setdefault("k_threshold", 4.45)
        return ZScoreDetector(**kwargs)
    if name_l == "spot":
        return SPOTDetector(**kwargs)
    if name_l == "adwin":
        return ADWINDetector(**kwargs)
    if name_l in ("l1", "median_mad_band"):
        # Lazy import: L1StatGateDetector lives in the step package, which
        # depends on numpy/yaml that the baselines should not require.
        from ros2_anomaly.detectors.step.series_detector import L1StatGateDetector
        return L1StatGateDetector(**kwargs)
    raise ValueError(f"unknown detector: {name}")


__all__ = [
    "SeriesDetector",
    "ZScoreDetector",
    "SPOTDetector",
    "ADWINDetector",
    "make_detector",
    # Ensemble
    "VOTING_RULES",
    "EnsembleVoter",
    "ensemble_predictions",
    "make_threshold_rule",
]
