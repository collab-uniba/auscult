"""Trivial baseline model: scores every window 0.0. Used only in tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.detectors.broken_correlation.models.registry import register


@register("zero")
class ZeroModel:
    """Predicts "everything is nominal". Sanity floor for the eval harness."""

    name = "zero"

    def __init__(self) -> None:
        self._n_features: int | None = None

    def fit(self, X: np.ndarray, series_meta: pd.DataFrame) -> None:
        self._n_features = int(X.shape[1])

    def score(self, X: np.ndarray) -> np.ndarray:
        return np.zeros(X.shape[0], dtype=float)

    def contributions(self, X: np.ndarray) -> np.ndarray | None:
        return None

    def save(self, path: Path) -> None:
        Path(path).write_text(
            json.dumps({"name": self.name, "n_features": self._n_features})
        )

    def load(self, path: Path) -> None:
        state = json.loads(Path(path).read_text())
        self._n_features = state.get("n_features")
