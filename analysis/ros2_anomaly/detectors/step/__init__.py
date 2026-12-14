"""Level 1 statistical anomaly detector for the ROS 2 runtime monitoring framework.

L1 reads the rolling CSV produced by the collector (ros2_collector), computes adaptive
thresholds per (node, metric) series, and flags samples that fall outside the
thresholds. Flagged samples are written to an alert stream; per-series clean/dirty
labels are written to a gating stream that feeds L2 and L3 downstream.

Design reference: see docs/analysis/step/design_decisions.md.
"""

__version__ = "0.1.0"

from .estimators import (
    EstimatorProtocol,
    MeanStdEstimator,
    MedianMadEstimator,
    build_estimator,
)
from .buffer import ReferenceBuffer, SeriesBuffer
from .detector import (
    DetectionResult,
    GatingEntry,
    L1Detector,
    MetricConfig,
    Phase,
    ReadinessStats,
    Reason,
    Transform,
)
from .config import (
    BaselineParams,
    Config,
    DetectorParams,
    InputParams,
    OutputParams,
    load_config,
)
from .runner import L1Runner

__all__ = [
    "EstimatorProtocol",
    "MeanStdEstimator",
    "MedianMadEstimator",
    "build_estimator",
    "ReferenceBuffer",
    "SeriesBuffer",
    "L1Detector",
    "DetectionResult",
    "GatingEntry",
    "MetricConfig",
    "Phase",
    "ReadinessStats",
    "Reason",
    "Transform",
    "BaselineParams",
    "Config",
    "DetectorParams",
    "InputParams",
    "OutputParams",
    "load_config",
    "L1Runner",
]
