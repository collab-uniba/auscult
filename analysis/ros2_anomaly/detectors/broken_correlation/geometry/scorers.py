"""Per-window scorer members of the L2 geometric level.

Contract (``PerWindowScorer``): ``fit(clean windows) -> self``,
``score(X) -> per-row scores``, ``contrib(x) -> per-feature contributions``.
NO state across windows: sequential accumulation belongs to L3.

Score convention everywhere: higher = more anomalous. ``contrib`` follows
the same convention: the arg-max feature is the most anomalous one.

Members:
* ``PCANodeScorer``: mini-PCA, score = normalized SPE + T2 (primary).
* ``MahaNodeScorer``: robust Mahalanobis (Ledoit-Wolf, optional MCD).
* ``PooledScorer``: any member fitted on the cross-node pool in the
  common feature space (judges unseen nodes, anchors peers).
* ``ECODScorer``: minimal ECOD-style marginal-tail scorer.

``NodeScorerBank`` manages one scorer per node with pooled fallback for
nodes never seen or with too little history.
"""

from __future__ import annotations

import logging
from typing import Callable, Protocol, runtime_checkable

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf, MinCovDet

logger = logging.getLogger(__name__)

_EPS = 1e-9


def _as_matrix(X, mask: np.ndarray | None = None) -> np.ndarray:
    A = np.asarray(X, dtype=np.float64)
    if A.ndim == 1:
        A = A.reshape(1, -1)
    if A.ndim != 2:
        raise ValueError(f"X must be 2-D, got shape {A.shape}")
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if m.shape != (A.shape[0],):
            raise ValueError("mask must be a per-row boolean of length n_rows")
        A = A[m]
    return A


@runtime_checkable
class PerWindowScorer(Protocol):
    """Stateless-between-windows scorer contract."""

    def fit(self, X: np.ndarray, mask: np.ndarray | None = None) -> "PerWindowScorer":
        """Fit on clean windows; ``mask`` selects the valid rows."""
        ...

    def score(self, X: np.ndarray) -> np.ndarray:
        """Per-row anomaly scores, higher = more anomalous."""
        ...

    def contrib(self, x: np.ndarray) -> np.ndarray:
        """Per-feature contributions for one row, arg-max = most anomalous."""
        ...


class PCANodeScorer:
    """Mini-PCA per-window scorer: score = SPE + T2, each normalized by
    its training median so the two parts are commensurable.

    ``n_components`` is capped at the numerical rank of the training
    data. ``contrib`` returns, per feature, the squared reconstruction
    residual (the SPE decomposition) plus the standard per-feature T2
    attribution x_i * (V diag(1/var) V^T x)_i: without the T2 part an
    anomaly captured by the principal subspace would be invisible to
    the localizer. Both parts use the training normalization; the T2
    terms can be individually negative (cross-loading corrections).
    """

    def __init__(self, n_components: int = 4, scale_floor: float = 1e-6) -> None:
        if n_components < 0:
            raise ValueError(f"n_components must be >= 0, got {n_components}")
        self.n_components = int(n_components)
        self.scale_floor = float(scale_floor)
        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None
        self.explained_variance_: np.ndarray | None = None
        self._t2_scale = 1.0
        self._spe_scale = 1.0

    def fit(self, X: np.ndarray, mask: np.ndarray | None = None) -> "PCANodeScorer":
        A = _as_matrix(X, mask)
        if A.shape[0] < 2:
            raise ValueError(f"need at least 2 rows to fit, got {A.shape[0]}")
        self.mean_ = A.mean(axis=0)
        Ac = A - self.mean_
        _, s, vt = np.linalg.svd(Ac, full_matrices=False)
        tol = (s[0] * 1e-9) if s.size and s[0] > 0 else 0.0
        rank = int(np.sum(s > tol))
        k = min(self.n_components, rank)
        self.components_ = vt[:k]
        self.explained_variance_ = (s[:k] ** 2) / (A.shape[0] - 1)
        t2, spe = self._t2_spe(A)
        self._t2_scale = max(float(np.median(t2)), self.scale_floor)
        self._spe_scale = max(float(np.median(spe)), self.scale_floor)
        return self

    def _t2_spe(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        assert self.mean_ is not None and self.components_ is not None
        Xc = np.atleast_2d(np.asarray(X, dtype=np.float64)) - self.mean_
        if self.components_.shape[0] == 0:
            t2 = np.zeros(Xc.shape[0])
            resid = Xc
        else:
            proj = Xc @ self.components_.T
            t2 = np.sum(proj ** 2 / np.maximum(self.explained_variance_, _EPS), axis=1)
            resid = Xc - proj @ self.components_
        spe = np.sum(resid ** 2, axis=1)
        return t2, spe

    def score(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None:
            raise RuntimeError("PCANodeScorer is not fitted")
        t2, spe = self._t2_spe(X)
        return t2 / self._t2_scale + spe / self._spe_scale

    def contrib(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None:
            raise RuntimeError("PCANodeScorer is not fitted")
        xc = (np.asarray(x, dtype=np.float64).reshape(1, -1) - self.mean_)[0]
        if self.components_ is not None and self.components_.shape[0] > 0:
            proj = self.components_ @ xc
            resid = xc - self.components_.T @ proj
            t2_part = xc * (
                self.components_.T @ (proj / np.maximum(self.explained_variance_, _EPS))
            )
        else:
            resid = xc
            t2_part = np.zeros_like(xc)
        return resid ** 2 / self._spe_scale + t2_part / self._t2_scale


class MahaNodeScorer:
    """Robust Mahalanobis per-window scorer.

    ``method``: ``"lw"`` (Ledoit-Wolf, always feasible), ``"mcd"``
    (MinCovDet), or ``"auto"`` (MCD when n >= 3p, else Ledoit-Wolf, per
    the design). The Ledoit-Wolf shrinkage intensity is logged.

    ``contrib`` returns the per-feature components of the quadratic form
    d_i * (P d)_i, which sum to the score (individual terms can be
    negative: they are corrective cross-covariance terms).
    """

    def __init__(self, method: str = "auto", random_state: int = 0) -> None:
        if method not in ("auto", "lw", "mcd"):
            raise ValueError(f"method must be auto|lw|mcd, got {method!r}")
        self.method = method
        # Fixed seed: MCD subsampling must be reproducible, a frozen
        # reference cannot change across identical re-fits.
        self.random_state = int(random_state)
        self.location_: np.ndarray | None = None
        self.precision_: np.ndarray | None = None
        self.estimator_used_: str | None = None

    def fit(self, X: np.ndarray, mask: np.ndarray | None = None) -> "MahaNodeScorer":
        A = _as_matrix(X, mask)
        n, p = A.shape
        if n < 2:
            raise ValueError(f"need at least 2 rows to fit, got {n}")
        use_mcd = self.method == "mcd" or (self.method == "auto" and n >= 3 * p and n > p + 1)
        if use_mcd:
            try:
                est = MinCovDet(random_state=self.random_state).fit(A)
                self.location_ = est.location_
                cov = est.covariance_
                self.precision_ = np.linalg.pinv(cov + _EPS * np.eye(p))
                self.estimator_used_ = "mcd"
                return self
            except Exception as exc:  # singular support etc.: fall back
                logger.warning("MCD failed (%s), falling back to Ledoit-Wolf", exc)
        est = LedoitWolf().fit(A)
        logger.info("Ledoit-Wolf shrinkage intensity: %.4f", est.shrinkage_)
        self.location_ = est.location_
        self.precision_ = est.precision_
        self.estimator_used_ = "lw"
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        if self.location_ is None or self.precision_ is None:
            raise RuntimeError("MahaNodeScorer is not fitted")
        D = np.atleast_2d(np.asarray(X, dtype=np.float64)) - self.location_
        return np.einsum("ij,jk,ik->i", D, self.precision_, D)

    def contrib(self, x: np.ndarray) -> np.ndarray:
        if self.location_ is None or self.precision_ is None:
            raise RuntimeError("MahaNodeScorer is not fitted")
        d = np.asarray(x, dtype=np.float64).ravel() - self.location_
        return d * (self.precision_ @ d)


class ECODScorer:
    """Minimal ECOD-style scorer: per-feature left/right ECDF tails,
    aggregated as the sum of -log two-sided tail probabilities.

    ``contrib`` returns the per-feature -log tail probability (same
    higher-is-more-anomalous convention as every other member).
    """

    def __init__(self) -> None:
        self._sorted: np.ndarray | None = None

    def fit(self, X: np.ndarray, mask: np.ndarray | None = None) -> "ECODScorer":
        A = _as_matrix(X, mask)
        if A.shape[0] < 2:
            raise ValueError(f"need at least 2 rows to fit, got {A.shape[0]}")
        self._sorted = np.sort(A, axis=0)
        return self

    def _tail_probs(self, X: np.ndarray) -> np.ndarray:
        assert self._sorted is not None
        A = np.atleast_2d(np.asarray(X, dtype=np.float64))
        n = self._sorted.shape[0]
        left = np.empty_like(A)
        right = np.empty_like(A)
        for j in range(A.shape[1]):
            col = self._sorted[:, j]
            # left tail: P(train <= x); right tail: P(train >= x), Laplace-smoothed.
            left[:, j] = (1 + np.searchsorted(col, A[:, j], side="right")) / (n + 1)
            right[:, j] = (1 + n - np.searchsorted(col, A[:, j], side="left")) / (n + 1)
        return np.clip(np.minimum(left, right), _EPS, 1.0)

    def score(self, X: np.ndarray) -> np.ndarray:
        if self._sorted is None:
            raise RuntimeError("ECODScorer is not fitted")
        return np.sum(-np.log(self._tail_probs(X)), axis=1)

    def contrib(self, x: np.ndarray) -> np.ndarray:
        if self._sorted is None:
            raise RuntimeError("ECODScorer is not fitted")
        return -np.log(self._tail_probs(np.asarray(x).reshape(1, -1)))[0]


class PooledScorer:
    """A PerWindowScorer fitted on the CROSS-NODE pool in the common
    feature space (same columns for every node).

    Judges nodes without history and anchors single-node normality
    against the peers. Pure delegation: the pooled role is in WHAT it
    is fitted on, not in the scoring math.
    """

    def __init__(self, inner: PerWindowScorer) -> None:
        self.inner = inner

    def fit(self, X: np.ndarray, mask: np.ndarray | None = None) -> "PooledScorer":
        self.inner.fit(X, mask)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return self.inner.score(X)

    def contrib(self, x: np.ndarray) -> np.ndarray:
        return self.inner.contrib(x)


class NodeScorerBank:
    """One scorer per node, pooled fallback for the rest.

    A node gets its own scorer when it has at least ``min_history``
    clean windows at fit time; every other node (including nodes never
    seen before) is judged by the ``PooledScorer`` fitted on all rows.
    """

    def __init__(
        self,
        scorer_factory: Callable[[], PerWindowScorer] | None = None,
        pooled_factory: Callable[[], PerWindowScorer] | None = None,
        min_history: int = 30,
        top_k_features: int = 3,
    ) -> None:
        self._scorer_factory = scorer_factory or (lambda: PCANodeScorer())
        self._pooled_factory = pooled_factory or self._scorer_factory
        self.min_history = int(min_history)
        self.top_k_features = int(top_k_features)
        self.pooled: PooledScorer | None = None
        self.node_scorers: dict[str, PerWindowScorer] = {}
        self._feature_names: list[str] = []

    def fit(self, features: pd.DataFrame) -> "NodeScorerBank":
        """Fit on clean windows: ``features`` indexed by (window_id, node_name)."""
        self._feature_names = [str(c) for c in features.columns]
        X_all = features.to_numpy(dtype=np.float64)
        if X_all.shape[0] < 2:
            raise ValueError("need at least 2 clean rows to fit the bank")
        self.pooled = PooledScorer(self._pooled_factory()).fit(X_all)
        self.node_scorers.clear()
        for node, sub in features.groupby(level="node_name", sort=True):
            if len(sub) >= self.min_history:
                self.node_scorers[str(node)] = self._scorer_factory().fit(
                    sub.to_numpy(dtype=np.float64)
                )
            else:
                logger.info(
                    "node %s has %d < %d clean windows: pooled fallback",
                    node, len(sub), self.min_history,
                )
        return self

    def _check_features(self, features: pd.DataFrame) -> None:
        if self.pooled is None:
            raise RuntimeError("NodeScorerBank is not fitted")
        cols = [str(c) for c in features.columns]
        if cols != self._feature_names:
            raise ValueError("feature columns differ from the fitted ones")

    def scorer_for(self, node: str) -> tuple[PerWindowScorer, str]:
        """Return (scorer, source) for a node: its own or the pooled one."""
        if self.pooled is None:
            raise RuntimeError("NodeScorerBank is not fitted")
        if node in self.node_scorers:
            return self.node_scorers[node], "node"
        return self.pooled, "pooled"

    def pooled_scores(self, features: pd.DataFrame) -> np.ndarray:
        """Scores of the pooled member for every row (peer-anchor view)."""
        self._check_features(features)
        assert self.pooled is not None
        return self.pooled.score(features.to_numpy(dtype=np.float64))

    def score_frame(self, features: pd.DataFrame) -> pd.DataFrame:
        """Score a batch: one row per (window, node).

        Returns columns [window_id, node_name, score, source,
        top_features], where ``top_features`` is a "|"-joined list of
        the ``top_k_features`` largest per-feature contributions.
        """
        self._check_features(features)
        records = []
        names = np.asarray(self._feature_names)
        for node, sub in features.groupby(level="node_name", sort=True):
            scorer, source = self.scorer_for(str(node))
            X = sub.to_numpy(dtype=np.float64)
            scores = scorer.score(X)
            for i, ((window_id, _), s) in enumerate(zip(sub.index, scores)):
                c = np.asarray(scorer.contrib(X[i]), dtype=np.float64)
                top = names[np.argsort(-c)[: self.top_k_features]]
                records.append(
                    {
                        "window_id": window_id,
                        "node_name": str(node),
                        "score": float(s),
                        "source": source,
                        "top_features": "|".join(top),
                    }
                )
        out = pd.DataFrame.from_records(
            records,
            columns=["window_id", "node_name", "score", "source", "top_features"],
        )
        return out.sort_values(["window_id", "node_name"], kind="stable").reset_index(
            drop=True
        )
