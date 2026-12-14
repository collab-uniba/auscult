"""
PCA reconstruction model on the global window vector.

The reference baseline of the literature (cf. "Quo Vadis, Unsupervised Time
Series Anomaly Detection?", ICML 2024): fit a linear subspace of the nominal
windows, then score each window with the classic complementary pair

  - SPE (Q-statistic): squared reconstruction error OUTSIDE the subspace,
    high when the correlation structure between features breaks;
  - Hotelling T^2: variance-scaled distance INSIDE the subspace, high when
    the window moves too far along nominal directions.

Each statistic is standardized against its training distribution (mean/std
of the training values) and the window score is max(z_SPE, z_T2), so either
failure mode raises the score.

NaN strategy: NaN cells are imputed with the per-column TRAINING median
(stored at fit time); columns entirely NaN in training fall back to 0.0,
the nominal value in the normalized space. Missing therefore reads as
"nominal", never as anomalous.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from ros2_anomaly.detectors.broken_correlation.models.registry import register

_EPS = 1e-12


@register("pca_whole_window")
class PCAGlobalModel:
    """PCA subspace model scoring max of standardized SPE and Hotelling T^2."""

    name = "pca_whole_window"

    def __init__(
        self,
        n_components: int | None = None,
        variance_target: float = 0.9,
        seed: int = 0,
    ) -> None:
        """
        Args:
            n_components: fixed subspace size; None picks the smallest k
                explaining `variance_target` of the variance. Either way k is
                capped at min(n_train - 1, n_features).
            variance_target: explained-variance heuristic used when
                n_components is None.
            seed: sklearn random_state (the full SVD solver is deterministic
                anyway; kept explicit per project policy).
        """
        self.n_components = n_components
        self.variance_target = float(variance_target)
        self.seed = int(seed)
        self._medians: np.ndarray | None = None
        self._mean: np.ndarray | None = None
        self._components: np.ndarray | None = None  # (k, d)
        self._eigvals: np.ndarray | None = None     # (k,)
        self._spe_loc = 0.0
        self._spe_scale = 1.0
        self._t2_loc = 0.0
        self._t2_scale = 1.0

    # ------------------------------------------------------------------ #

    def _impute(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        return np.where(np.isnan(X), self._medians, X)

    def _spe_t2(self, Xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Xc = Xi - self._mean
        T = Xc @ self._components.T
        R = Xc - T @ self._components
        spe = np.einsum("ij,ij->i", R, R)
        lam = np.maximum(self._eigvals, _EPS)
        t2 = ((T * T) / lam).sum(axis=1)
        return spe, t2

    # ------------------------------------------------------------------ #

    def fit(self, X: np.ndarray, series_meta: pd.DataFrame) -> None:
        X = np.asarray(X, dtype=float)
        with warnings.catch_warnings():
            # all-NaN columns are expected (never-observed series) and fall
            # back to 0.0 below; silence numpy's all-NaN slice warning.
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(X, axis=0)
        self._medians = np.where(np.isfinite(med), med, 0.0)
        Xi = self._impute(X)

        n, d = Xi.shape
        max_rank = max(1, min(n - 1, d))
        pca = PCA(n_components=None, svd_solver="full", random_state=self.seed)
        pca.fit(Xi)
        if self.n_components is not None:
            k = int(self.n_components)
        else:
            cum = np.cumsum(pca.explained_variance_ratio_)
            k = int(np.searchsorted(cum, self.variance_target) + 1)
        k = max(1, min(k, max_rank, pca.components_.shape[0]))
        self._mean = pca.mean_
        self._components = pca.components_[:k]
        self._eigvals = pca.explained_variance_[:k]

        spe, t2 = self._spe_t2(Xi)
        self._spe_loc = float(spe.mean())
        self._spe_scale = float(max(spe.std(), _EPS))
        self._t2_loc = float(t2.mean())
        self._t2_scale = float(max(t2.std(), _EPS))

    def score(self, X: np.ndarray) -> np.ndarray:
        spe, t2 = self._spe_t2(self._impute(X))
        z_spe = (spe - self._spe_loc) / self._spe_scale
        z_t2 = (t2 - self._t2_loc) / self._t2_scale
        return np.maximum(z_spe, z_t2)

    def contributions(self, X: np.ndarray) -> np.ndarray | None:
        """
        Per-feature squared SPE residuals plus |T^2| terms (the exact
        decomposition Xc_j * (M Xc)_j, which sums to T^2 per window), each
        divided by the training scale of its statistic so both parts live on
        the same relative scale as the score.
        """
        Xi = self._impute(X)
        Xc = Xi - self._mean
        T = Xc @ self._components.T
        R = Xc - T @ self._components
        lam = np.maximum(self._eigvals, _EPS)
        M = self._components.T @ (self._components / lam[:, None])
        t2_feat = np.abs(Xc * (Xc @ M))
        return (R * R) / self._spe_scale + t2_feat / self._t2_scale

    def save(self, path: Path) -> None:
        state = {
            "name": self.name,
            "n_components": self.n_components,
            "variance_target": self.variance_target,
            "seed": self.seed,
            "medians": self._medians.tolist(),
            "mean": self._mean.tolist(),
            "components": self._components.tolist(),
            "eigvals": self._eigvals.tolist(),
            "spe_loc": self._spe_loc,
            "spe_scale": self._spe_scale,
            "t2_loc": self._t2_loc,
            "t2_scale": self._t2_scale,
        }
        Path(path).write_text(json.dumps(state))

    def load(self, path: Path) -> None:
        state = json.loads(Path(path).read_text())
        self.n_components = state["n_components"]
        self.variance_target = float(state["variance_target"])
        self.seed = int(state["seed"])
        self._medians = np.asarray(state["medians"], dtype=float)
        self._mean = np.asarray(state["mean"], dtype=float)
        self._components = np.asarray(state["components"], dtype=float)
        self._eigvals = np.asarray(state["eigvals"], dtype=float)
        self._spe_loc = float(state["spe_loc"])
        self._spe_scale = float(state["spe_scale"])
        self._t2_loc = float(state["t2_loc"])
        self._t2_scale = float(state["t2_scale"])
