"""Score normalization and fusion for L2.

* ``RobustScoreNormalizer``: Kriegel-style gaussian scaling with robust
  statistics: normalized = max(0, erf((s - median) / (MAD * sqrt(2)))),
  with median/MAD estimated on training scores and FROZEN. Output in
  [0, 1), higher = more anomalous; below-median scores map to 0.
* ``OEAverageFusion``: simple arithmetic mean of the normalized member
  scores (OE-AVG). No SELECT pruning: rejected twice by the evidence
  (AutoTSAD, TSB-AutoAD, see 91).
* ``Stage2Fusion``: Ledoit-Wolf Mahalanobis on the SYSTEM vector
  [normalized per-node scores in frozen node order + aggregates
  (max, mean, n_active_nodes)]: catches cross-node anomalies that no
  per-node score sees on its own.
"""

from __future__ import annotations

import logging
import math
from typing import Mapping

import numpy as np
import pandas as pd
from scipy.special import erf
from sklearn.covariance import LedoitWolf

logger = logging.getLogger(__name__)

_EPS = 1e-9

SCORE_FRAME_COLUMNS = ("window_id", "node_name", "score")


class RobustScoreNormalizer:
    """Frozen erf normalizer for raw anomaly scores."""

    def __init__(self, mad_floor: float = 1e-6) -> None:
        self.mad_floor = float(mad_floor)
        self.median_: float | None = None
        self.scale_: float | None = None

    def fit(self, scores) -> "RobustScoreNormalizer":
        s = np.asarray(scores, dtype=np.float64)
        s = s[np.isfinite(s)]
        if s.size == 0:
            raise ValueError("no finite training score")
        self.median_ = float(np.median(s))
        mad = float(np.median(np.abs(s - self.median_)))
        self.scale_ = max(mad, self.mad_floor)
        return self

    def transform(self, scores) -> np.ndarray:
        if self.median_ is None or self.scale_ is None:
            raise RuntimeError("RobustScoreNormalizer is not fitted")
        s = np.asarray(scores, dtype=np.float64)
        z = (s - self.median_) / (self.scale_ * math.sqrt(2.0))
        out = np.maximum(0.0, erf(z))
        return np.where(np.isfinite(s), out, 0.0)


class OEAverageFusion:
    """OE-AVG: mean of robust-normalized member scores.

    ``fit`` freezes one normalizer per member on its training scores;
    ``fuse`` requires exactly the fitted member names.
    """

    def __init__(self, mad_floor: float = 1e-6) -> None:
        self.mad_floor = float(mad_floor)
        self._normalizers: dict[str, RobustScoreNormalizer] = {}

    @property
    def members(self) -> list[str]:
        return sorted(self._normalizers)

    def fit(self, member_scores: Mapping[str, np.ndarray]) -> "OEAverageFusion":
        if not member_scores:
            raise ValueError("need at least one member")
        self._normalizers = {
            name: RobustScoreNormalizer(self.mad_floor).fit(scores)
            for name, scores in member_scores.items()
        }
        return self

    def fuse(self, member_scores: Mapping[str, np.ndarray]) -> np.ndarray:
        if not self._normalizers:
            raise RuntimeError("OEAverageFusion is not fitted")
        if set(member_scores) != set(self._normalizers):
            raise ValueError(
                f"members {sorted(member_scores)} differ from fitted {self.members}"
            )
        stacked = np.stack(
            [self._normalizers[m].transform(member_scores[m]) for m in self.members]
        )
        return stacked.mean(axis=0)


class Stage2Fusion:
    """Cross-node stage-2: Mahalanobis on the per-window system vector.

    The vector is [normalized score of each node in the FROZEN node
    order (0.0 when the node is absent from the window) + max + mean of
    the present nodes' normalized scores + number of active nodes].
    Normalizers are per-node, frozen at fit. Nodes unseen at fit time
    only contribute to ``n_active``.
    """

    def __init__(self, mad_floor: float = 1e-6) -> None:
        self.mad_floor = float(mad_floor)
        self._normalizers: dict[str, RobustScoreNormalizer] = {}
        self._nodes: list[str] = []
        self.location_: np.ndarray | None = None
        self.precision_: np.ndarray | None = None

    @staticmethod
    def _check_frame(score_frame: pd.DataFrame) -> None:
        missing = set(SCORE_FRAME_COLUMNS) - set(score_frame.columns)
        if missing:
            raise ValueError(f"score frame missing columns {sorted(missing)}")

    def _vectors(self, score_frame: pd.DataFrame) -> tuple[np.ndarray, list]:
        windows = sorted(score_frame["window_id"].unique())
        by_window = {w: g for w, g in score_frame.groupby("window_id")}
        n_nodes = len(self._nodes)
        M = np.zeros((len(windows), n_nodes + 3), dtype=np.float64)
        for r, w in enumerate(windows):
            g = by_window[w]
            present: list[float] = []
            node_scores = dict(zip(g["node_name"], g["score"]))
            for c, node in enumerate(self._nodes):
                if node in node_scores:
                    v = float(
                        self._normalizers[node].transform([node_scores[node]])[0]
                    )
                    M[r, c] = v
                    present.append(v)
            M[r, n_nodes] = max(present) if present else 0.0
            M[r, n_nodes + 1] = float(np.mean(present)) if present else 0.0
            M[r, n_nodes + 2] = float(len(g))
        return M, windows

    def fit(self, score_frame: pd.DataFrame) -> "Stage2Fusion":
        """Fit on the per-node scores of CLEAN windows."""
        self._check_frame(score_frame)
        self._nodes = sorted(score_frame["node_name"].unique())
        self._normalizers = {
            node: RobustScoreNormalizer(self.mad_floor).fit(g["score"].to_numpy())
            for node, g in score_frame.groupby("node_name")
        }
        M, _ = self._vectors(score_frame)
        if M.shape[0] < 2:
            raise ValueError("need at least 2 windows to fit Stage2Fusion")
        est = LedoitWolf().fit(M)
        logger.info("stage-2 Ledoit-Wolf shrinkage intensity: %.4f", est.shrinkage_)
        self.location_ = est.location_
        self.precision_ = est.precision_
        return self

    def score(self, score_frame: pd.DataFrame) -> pd.DataFrame:
        """Per-window system score: DataFrame [window_id, score]."""
        if self.location_ is None or self.precision_ is None:
            raise RuntimeError("Stage2Fusion is not fitted")
        self._check_frame(score_frame)
        M, windows = self._vectors(score_frame)
        D = M - self.location_
        scores = np.einsum("ij,jk,ik->i", D, self.precision_, D)
        return pd.DataFrame({"window_id": windows, "score": scores})
