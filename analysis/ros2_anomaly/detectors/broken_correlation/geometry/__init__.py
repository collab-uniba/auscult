"""L2: the geometric per-window level.

Score convention everywhere: higher = more anomalous.
"""

from .conformal_wrapper import ConformalL2
from .features import (
    FeatureBatch,
    FeatureBuilder,
    RobustScalerFrozen,
    load_aggregated_windows,
    sen_slope,
    series_key,
)
from .fusion import OEAverageFusion, RobustScoreNormalizer, Stage2Fusion
from .injection import (
    GROUND_TRUTH_COLUMNS,
    inject_correlated_tail,
    inject_level_shift,
    inject_ramp,
    inject_spike,
)
from .scorers import (
    ECODScorer,
    MahaNodeScorer,
    NodeScorerBank,
    PCANodeScorer,
    PerWindowScorer,
    PooledScorer,
)

__all__ = [
    "ConformalL2",
    "FeatureBatch",
    "FeatureBuilder",
    "RobustScalerFrozen",
    "load_aggregated_windows",
    "sen_slope",
    "series_key",
    "PerWindowScorer",
    "PCANodeScorer",
    "MahaNodeScorer",
    "PooledScorer",
    "ECODScorer",
    "NodeScorerBank",
    "RobustScoreNormalizer",
    "OEAverageFusion",
    "Stage2Fusion",
    "GROUND_TRUTH_COLUMNS",
    "inject_spike",
    "inject_level_shift",
    "inject_ramp",
    "inject_correlated_tail",
]
