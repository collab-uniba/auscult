"""
Robust per-series normalization for L2 window matrices.

Per series: z = (x - median) / IQR, both estimated on the TRAINING matrix.
Median/IQR are robust to the occasional contaminated window that survives L1
gating. Heavy-tailed metric families (callback latencies, IO rates, context
switches) are passed through log1p BEFORE the robust scaling, so a 10x burst
does not dominate the multivariate distance.

Degenerate series are handled explicitly:
  - IQR = 0 but some spread: scale = max |x - median| (training z in [-1, 1])
  - constant series: scale = 1.0, so training z is exactly 0 (no blow-up)
"""

from __future__ import annotations

import logging
from fnmatch import fnmatch

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Metric-name patterns (fnmatch) of heavy-tailed families, matched against
# the metric part of series_key ("node::metric").
DEFAULT_LOG1P_PATTERNS = (
    "cb_*_us",
    "io_*_kbs",
    "vol_ctx_per_s",
    "invol_ctx_per_s",
)


class RobustNormalizer:
    """Median/IQR scaler with optional log1p for heavy-tailed metric families."""

    def __init__(
        self,
        log1p_patterns: tuple[str, ...] = DEFAULT_LOG1P_PATTERNS,
        scale_floor: float = 1e-9,
    ) -> None:
        self.log1p_patterns = tuple(log1p_patterns)
        self.scale_floor = float(scale_floor)
        self.shift_: dict[str, float] = {}
        self.scale_: dict[str, float] = {}
        self.log1p_: dict[str, bool] = {}

    @staticmethod
    def _metric_of(series_key: str) -> str:
        return series_key.split("::", 1)[1] if "::" in series_key else series_key

    def _wants_log1p(self, series_key: str) -> bool:
        metric = self._metric_of(series_key)
        return any(fnmatch(metric, pat) for pat in self.log1p_patterns)

    @staticmethod
    def _pre(v: np.ndarray, use_log: bool) -> np.ndarray:
        if use_log:
            # Metrics in the log1p families are non-negative by construction;
            # clip guards against numeric noise below zero.
            return np.log1p(np.clip(v, 0.0, None))
        return v

    def fit(self, X: pd.DataFrame) -> "RobustNormalizer":
        """
        Estimate per-series shift/scale on a training matrix
        (windows x series_key). NaN cells are ignored.
        """
        self.shift_.clear()
        self.scale_.clear()
        self.log1p_.clear()
        for col in X.columns:
            use_log = self._wants_log1p(col)
            v = self._pre(X[col].to_numpy(dtype=float), use_log)
            v = v[~np.isnan(v)]
            if v.size == 0:
                shift, scale = 0.0, 1.0
            else:
                shift = float(np.median(v))
                q75, q25 = np.percentile(v, [75, 25])
                scale = float(q75 - q25)
                if scale < self.scale_floor:
                    spread = float(np.max(np.abs(v - shift)))
                    scale = spread if spread > self.scale_floor else 1.0
            self.shift_[col] = shift
            self.scale_[col] = max(scale, self.scale_floor)
            self.log1p_[col] = use_log
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Apply the fitted normalization. All columns of X must have been seen
        at fit time (align the matrix first). NaN cells stay NaN.
        """
        unknown = [c for c in X.columns if c not in self.shift_]
        if unknown:
            raise ValueError(f"columns not seen at fit time: {unknown}")
        out = {}
        for col in X.columns:
            v = self._pre(X[col].to_numpy(dtype=float), self.log1p_[col])
            out[col] = (v - self.shift_[col]) / self.scale_[col]
        return pd.DataFrame(out, index=X.index, columns=X.columns)

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.fit(X).transform(X)

    def to_dict(self) -> dict:
        """Serializable state (JSON/YAML friendly)."""
        return {
            "log1p_patterns": list(self.log1p_patterns),
            "scale_floor": self.scale_floor,
            "shift": dict(self.shift_),
            "scale": dict(self.scale_),
            "log1p": dict(self.log1p_),
        }

    @classmethod
    def from_dict(cls, state: dict) -> "RobustNormalizer":
        norm = cls(
            log1p_patterns=tuple(state["log1p_patterns"]),
            scale_floor=float(state["scale_floor"]),
        )
        norm.shift_ = {k: float(v) for k, v in state["shift"].items()}
        norm.scale_ = {k: float(v) for k, v in state["scale"].items()}
        norm.log1p_ = {k: bool(v) for k, v in state["log1p"].items()}
        return norm
