"""Slow Drift (L3) evidence layer: sequential charts, regimes, reference lifecycle,
e-value fusion. Builds on ``ros2_anomaly.stats.conformal``.
"""

from .charts import (
    ChartState,
    HostLane,
    PvalueCusum,
    RegimeAwareCusum,
    SequentialChart,
    TrendResult,
    TrendVote,
    mann_kendall_test,
    sen_slope,
)
from .fusion import FusionResult, LevelFusion, NodeEvidence
from .gate import GateDecision, MetaMonitor, SafeUpdateGate
from .lifecycle import ReferenceLifecycle, RetrainOutcome
from .regimes import (
    CandidateDecision,
    RegimeCandidate,
    RegimeConfig,
    RegimeLayer,
    RegimeStatus,
    RegimeUpdate,
)

__all__ = [
    "ChartState",
    "SequentialChart",
    "PvalueCusum",
    "RegimeAwareCusum",
    "TrendVote",
    "TrendResult",
    "HostLane",
    "mann_kendall_test",
    "sen_slope",
    "GateDecision",
    "SafeUpdateGate",
    "MetaMonitor",
    "RegimeConfig",
    "RegimeLayer",
    "RegimeStatus",
    "RegimeUpdate",
    "RegimeCandidate",
    "CandidateDecision",
    "ReferenceLifecycle",
    "RetrainOutcome",
    "LevelFusion",
    "NodeEvidence",
    "FusionResult",
]
