"""
Simplified ECOD (Li et al., TKDE 2022): per-feature empirical tail
probabilities, no interaction terms.

Per feature, the training ECDF gives Laplace-smoothed left/right tail
probabilities; the per-feature term is -log(min(left, right)) (simplified
two-sided tail, following the paper's left/right tail aggregation) and the
window score is the sum of the terms.

DELIBERATELY BLIND TO CORRELATIONS: each feature is scored against its own
marginal distribution only. This model is a diagnostic control: if
ecod_control detects an anomaly, the anomaly was visible in some marginal
and was NOT a pure correlation break.

NaN strategy: NaN cells contribute no term and the sum of the valid terms is
rescaled by d / n_valid, so scores stay comparable across windows with
different missingness. Features with no finite training value have no ECDF
and are treated like NaN cells at score time. A window with no valid cell
scores 0.0.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.detectors.broken_correlation.models.registry import register


@register("ecod_simplified")
class ECODControlModel:
    """Correlation-blind marginal-tail scorer (diagnostic control)."""

    name = "ecod_simplified"

    def __init__(self) -> None:
        self._sorted: list[np.ndarray] = []  # per-feature sorted finite train values
        self._d = 0

    # ------------------------------------------------------------------ #

    def _terms(self, X: np.ndarray) -> np.ndarray:
        """(n, d) matrix of -log two-sided tail probabilities; NaN where the
        cell is missing or the feature has no training ECDF."""
        X = np.asarray(X, dtype=float)
        terms = np.full(X.shape, np.nan)
        for j in range(self._d):
            ref = self._sorted[j]
            n = ref.size
            if n == 0:
                continue
            x = X[:, j]
            mask = np.isfinite(x)
            if not mask.any():
                continue
            xv = x[mask]
            n_le = np.searchsorted(ref, xv, side="right")
            n_ge = n - np.searchsorted(ref, xv, side="left")
            f_left = (n_le + 1.0) / (n + 2.0)
            f_right = (n_ge + 1.0) / (n + 2.0)
            terms[mask, j] = -np.log(np.minimum(f_left, f_right))
        return terms

    # ------------------------------------------------------------------ #

    def fit(self, X: np.ndarray, series_meta: pd.DataFrame) -> None:
        X = np.asarray(X, dtype=float)
        self._d = int(X.shape[1])
        self._sorted = []
        for j in range(self._d):
            v = X[:, j]
            self._sorted.append(np.sort(v[np.isfinite(v)]))

    def score(self, X: np.ndarray) -> np.ndarray:
        terms = self._terms(X)
        valid = np.isfinite(terms)
        n_valid = valid.sum(axis=1)
        sums = np.where(valid, terms, 0.0).sum(axis=1)
        return np.where(
            n_valid > 0, sums * (self._d / np.maximum(n_valid, 1)), 0.0
        )

    def contributions(self, X: np.ndarray) -> np.ndarray | None:
        """Raw per-feature -log tail terms (missing cells contribute 0.0)."""
        terms = self._terms(X)
        return np.where(np.isfinite(terms), terms, 0.0)

    def save(self, path: Path) -> None:
        state = {
            "name": self.name,
            "d": self._d,
            "sorted": [v.tolist() for v in self._sorted],
        }
        Path(path).write_text(json.dumps(state))

    def load(self, path: Path) -> None:
        state = json.loads(Path(path).read_text())
        self._d = int(state["d"])
        self._sorted = [np.asarray(v, dtype=float) for v in state["sorted"]]
