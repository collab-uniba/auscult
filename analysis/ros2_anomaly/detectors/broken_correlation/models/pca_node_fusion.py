"""
Two-stage per-node PCA + fusion window model.

Stage 1, per-node mini-PCA: for every node with enough training data a
small PCA is fitted on the node's live features. The number of components
is the smallest k reaching `evr_target` explained variance, clamped to
[min_components, max_components] and always leaving at least one residual
dimension. Each (node, window) gets a squared prediction error (SPE),
standardized on that node's training SPEs. Nodes without a per-node model
(unseen at training, or too little data) are scored by a POOLED mini-PCA
fitted on the (node, window) metric vectors of the whole training
population, canonicalized into the shared metric space: a node born
anomalous still yields a high SPE.

Stage 2, fusion: a Ledoit-Wolf Mahalanobis model is fitted on the training
fusion vectors = [standardized SPE of every TRAINED node] + three robust
aggregates (max SPE, mean SPE, active-node count, each standardized on
training with a std floor of `agg_std_floor` so a degenerate spread: the
count is typically constant in training: cannot blow up). The window
score is the stage-2 Mahalanobis distance. The per-node vector is fixed at
fit time, so unseen/pooled nodes enter the score ONLY through the
aggregates (their SPE moves max/mean and bumps the active count); this is
by design and keeps the model robust to a churning node population.

NaN strategy: stage-1 training rows are used when at least `row_obs_frac`
of the node's live features are observed; holes are median-imputed (node
medians, pooled medians for the pooled model). At score time a node is
active in a window if at least one of its features is observed; inactive
trained nodes contribute a nominal 0.0 to the fusion vector and are
excluded from the aggregates (the active count captures the loss).
Deterministic: PCA uses the full SVD solver, no randomness anywhere.

Unseen-series capability (`handles_unseen = True`, see models/base.py):
`score`/`contributions`/`node_scores` accept an optional `series_meta`
describing a matrix with the fit-time columns FIRST (fit order) followed
by columns of nodes unseen at fit time. Unseen nodes get a pooled-PCA SPE
in stage 1 and enter the stage-2 score through the aggregates (max/mean/
count) (the per-node fusion vector stays fixed by design) and their SPE
is spread over their own columns in `contributions`, so the injected node
of the phase5 benchmark is both visible and localizable.
"""

from __future__ import annotations

import io
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA

from ros2_anomaly.compat import load_pickle
from ros2_anomaly.detectors.broken_correlation.models.maha_node import (EPS, canonical_metric_space, canonicalize_node, col_medians, dist_stats, extra_node_groups, live_columns, node_groups, pooled_training_samples)
from ros2_anomaly.detectors.broken_correlation.models.registry import register


def _residuals(A: np.ndarray, mean: np.ndarray, comps: np.ndarray):
    """Return (spe, r): squared prediction error and per-feature residuals."""
    xc = A - mean
    r = xc - (xc @ comps.T) @ comps
    return np.einsum("ij,ij->i", r, r), r


@register("pca_node_two_stage")
class PcaNodeFusionModel:
    """Per-node mini-PCA SPE + Mahalanobis fusion stage (see module doc)."""

    name = "pca_node_two_stage"
    handles_unseen = True  # capability contract, see models/base.py

    def __init__(
        self,
        evr_target: float = 0.9,
        min_components: int = 2,
        max_components: int = 4,
        min_windows: int = 20,
        row_obs_frac: float = 0.7,
        agg_std_floor: float = 1.0,
    ) -> None:
        self.evr_target = float(evr_target)
        self.min_components = int(min_components)
        self.max_components = int(max_components)
        self.min_windows = int(min_windows)
        self.row_obs_frac = float(row_obs_frac)
        self.agg_std_floor = float(agg_std_floor)
        # Fitted state.
        self._n_features: int | None = None
        self._nodes: list[str] | None = None
        self._groups: dict[str, np.ndarray] = {}
        self._col_metrics: np.ndarray | None = None
        self._metric_index: dict[str, int] = {}
        self._node_models: dict[str, dict] = {}
        self._pooled: dict | None = None
        self._trained_idx: np.ndarray | None = None
        self._agg_mean: np.ndarray | None = None
        self._agg_std: np.ndarray | None = None
        self._lw2: LedoitWolf | None = None
        self._fit_index: list[str] = []

    # -- fitting --------------------------------------------------------------

    def fit(self, X: np.ndarray, series_meta: pd.DataFrame) -> None:
        X = np.asarray(X, dtype=float)
        self._n_features = int(X.shape[1])
        self._fit_index = [str(c) for c in series_meta.index]
        self._groups = node_groups(series_meta)
        self._nodes = sorted(self._groups)
        self._col_metrics = series_meta["metric"].astype(str).to_numpy()
        self._metric_index = {m: j for j, m in enumerate(canonical_metric_space(series_meta))}
        self._node_models = {}
        for node in self._nodes:
            nm = self._fit_node(X, self._groups[node])
            if nm is not None:
                self._node_models[node] = nm
        self._trained_idx = np.asarray(
            [k for k, node in enumerate(self._nodes) if node in self._node_models],
            dtype=int,
        )
        self._pooled = self._fit_pooled(X)

        z1, _, _ = self._stage1(X)
        agg = self._raw_aggregates(z1)
        self._agg_mean = agg.mean(axis=0)
        self._agg_std = np.maximum(agg.std(axis=0), self.agg_std_floor)
        self._lw2 = LedoitWolf().fit(self._fusion_matrix(z1, agg))

    def _fit_pca_block(self, sub: np.ndarray) -> dict:
        pca = PCA(svd_solver="full").fit(sub)
        evr = np.cumsum(pca.explained_variance_ratio_)
        k = int(np.searchsorted(evr, self.evr_target)) + 1
        k = max(k, self.min_components)
        k = min(k, self.max_components, sub.shape[1] - 1, len(pca.components_))
        k = max(k, 1)
        comps = pca.components_[:k]
        spe, _ = _residuals(sub, pca.mean_, comps)
        spe_mean, spe_std = dist_stats(spe)
        return {
            "mean": pca.mean_, "components": comps,
            "spe_mean": spe_mean, "spe_std": spe_std,
        }

    def _fit_node(self, X: np.ndarray, cols: np.ndarray) -> dict | None:
        live = live_columns(X, cols)
        if live.size < 2:  # need at least one residual dimension
            return None
        blk = X[:, live]
        rows = (~np.isnan(blk)).mean(axis=1) >= self.row_obs_frac
        if int(rows.sum()) < self.min_windows:
            return None
        sub = blk[rows]
        med = col_medians(sub)
        nm = self._fit_pca_block(np.where(np.isnan(sub), med, sub))
        nm["cols"] = live
        nm["medians"] = med
        return nm

    def _fit_pooled(self, X: np.ndarray) -> dict | None:
        if len(self._metric_index) < 2:
            return None
        res = pooled_training_samples(X, self._groups, self._col_metrics, self._metric_index)
        if res is None:
            return None
        samples, med = res
        if samples.shape[0] < self.min_windows:
            return None
        pm = self._fit_pca_block(samples)
        pm["medians"] = med
        return pm

    # -- scoring --------------------------------------------------------------

    def _check_X(self, X: np.ndarray, series_meta: pd.DataFrame | None = None) -> np.ndarray:
        if self._nodes is None:
            raise RuntimeError(f"{self.name}: fit() must be called before scoring")
        X = np.asarray(X, dtype=float)
        width_ok = X.ndim == 2 and (
            X.shape[1] == self._n_features
            or (series_meta is not None and X.shape[1] > self._n_features)
        )
        if not width_ok:
            raise ValueError(f"expected (n_windows, {self._n_features}) matrix, got {X.shape}")
        return X

    def _score_node_pooled(
        self,
        X: np.ndarray,
        cols: np.ndarray,
        col_metrics: np.ndarray,
        z: np.ndarray,
        k: int,
        contrib: np.ndarray,
    ) -> None:
        """
        Stage-1 SPE of one node via the POOLED mini-PCA: canonicalize the
        node's columns (metrics unknown at fit time are dropped), write the
        standardized SPE into z[:, k] and the residual-weighted terms into
        the node's contrib columns.
        """
        if self._pooled is None:
            return
        keep = np.asarray(
            [j for j, m in enumerate(col_metrics) if str(m) in self._metric_index],
            dtype=int,
        )
        if keep.size == 0:
            return
        cols, col_metrics = cols[keep], col_metrics[keep]
        blk = canonicalize_node(X, cols, col_metrics, self._metric_index)
        active = ~np.isnan(blk).all(axis=1)
        if not active.any():
            return
        pm = self._pooled
        filled = np.where(np.isnan(blk), pm["medians"], blk)
        spe, r = _residuals(filled, pm["mean"], pm["components"])
        zk = (spe - pm["spe_mean"]) / pm["spe_std"]
        z[active, k] = zk[active]
        w = r ** 2
        scale = np.clip(zk, 0.0, None) / np.maximum(w.sum(axis=1), EPS)
        terms = w * scale[:, None]
        # Canonical-metric residuals mapped back to the node's columns.
        for c, m in zip(cols, col_metrics):
            contrib[active, c] = terms[active, self._metric_index[str(m)]]

    def _stage1(
        self, X: np.ndarray, series_meta: pd.DataFrame | None = None
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """
        Per-window standardized SPE per node (NaN = node absent) plus the
        per-feature contribution matrix (residual-weighted, see
        contributions) and the node column order. Columns beyond the
        fit-time ones (unseen nodes, described by `series_meta`) are scored
        by the pooled mini-PCA and appended AFTER the fit-time nodes, so
        `self._trained_idx` keeps addressing the fusion vector correctly.
        """
        X = self._check_X(X, series_meta)
        extra = extra_node_groups(
            series_meta, self._n_features, X.shape[1], self._fit_index
        )
        extra_nodes = sorted(extra)
        n = X.shape[0]
        z = np.full((n, len(self._nodes) + len(extra_nodes)), np.nan)
        contrib = np.zeros((n, X.shape[1]))
        for k, node in enumerate(self._nodes):
            cols_all = self._groups[node]
            nm = self._node_models.get(node)
            if nm is not None:
                cols = nm["cols"]
                blk = X[:, cols]
                active = ~np.isnan(blk).all(axis=1)
                if not active.any():
                    continue
                filled = np.where(np.isnan(blk), nm["medians"], blk)
                spe, r = _residuals(filled, nm["mean"], nm["components"])
                zk = (spe - nm["spe_mean"]) / nm["spe_std"]
                z[active, k] = zk[active]
                w = r ** 2
                scale = np.clip(zk, 0.0, None) / np.maximum(w.sum(axis=1), EPS)
                terms = w * scale[:, None]
                contrib[np.ix_(np.where(active)[0], cols)] = terms[active]
            else:
                self._score_node_pooled(
                    X, cols_all, self._col_metrics[cols_all], z, k, contrib
                )
        for j, node in enumerate(extra_nodes):
            cols = extra[node]
            metrics = series_meta["metric"].astype(str).to_numpy()[cols]
            self._score_node_pooled(X, cols, metrics, z, len(self._nodes) + j, contrib)
        return z, contrib, list(self._nodes) + extra_nodes

    def _raw_aggregates(self, z: np.ndarray) -> np.ndarray:
        """
        Per-window [max SPE, mean SPE, active-node count]. Max and mean run
        over ALL active nodes (including unseen ones appended by _stage1, so
        a deviating unseen node moves them); the count covers the FIT-TIME
        population only: it exists to capture node LOSS, and the mere birth
        of a new node in the test session must not shift every window.
        """
        active = ~np.isnan(z)
        n_all = active.sum(axis=1).astype(float)
        mx = np.where(n_all > 0, np.where(active, z, -np.inf).max(axis=1), 0.0)
        mean = np.where(
            n_all > 0, np.where(active, z, 0.0).sum(axis=1) / np.maximum(n_all, 1.0), 0.0
        )
        count = active[:, : len(self._nodes)].sum(axis=1).astype(float)
        return np.column_stack([mx, mean, count])

    def _fusion_matrix(self, z: np.ndarray, agg: np.ndarray) -> np.ndarray:
        base = z[:, self._trained_idx] if self._trained_idx.size else np.zeros((len(z), 0))
        base = np.where(np.isnan(base), 0.0, base)  # absent trained node = nominal
        agg_z = (agg - self._agg_mean) / self._agg_std
        return np.hstack([base, agg_z])

    def score(
        self, X: np.ndarray, series_meta: pd.DataFrame | None = None
    ) -> np.ndarray:
        """Stage-2 Mahalanobis distance per window, higher = more anomalous.
        With `series_meta`, unseen nodes get a pooled SPE and enter the
        score through the stage-2 aggregates (module docstring)."""
        z1, _, _ = self._stage1(X, series_meta)
        F = self._fusion_matrix(z1, self._raw_aggregates(z1))
        return np.sqrt(np.maximum(self._lw2.mahalanobis(F), 0.0))

    def node_scores(
        self, X: np.ndarray, series_meta: pd.DataFrame | None = None
    ) -> pd.DataFrame:
        """
        Standardized per-node SPEs: rows follow X, one column per node seen
        at fit time (plus any unseen node when `series_meta` is passed),
        NaN where the node is absent from the window.
        """
        z1, _, nodes = self._stage1(X, series_meta)
        return pd.DataFrame(z1, columns=nodes)

    def contributions(
        self, X: np.ndarray, series_meta: pd.DataFrame | None = None
    ) -> np.ndarray | None:
        """
        Stage-1 localization signal: each active node's SPE is spread over
        its features with weight = squared per-feature stage-1 residual,
        rescaled so the block sums to the node's clipped standardized SPE
        (comparable across nodes, non-negative). Note these attribute the
        stage-1 SPEs, not the exact stage-2 distance: by construction the
        fusion stage has no per-feature view. Features of absent nodes are
        0. Output width matches X, including any unseen columns.
        """
        _, contrib, _ = self._stage1(X, series_meta)
        return contrib

    # -- persistence ----------------------------------------------------------

    def save(self, path: Path) -> None:
        Path(path).write_bytes(pickle.dumps(self.__dict__))

    def load(self, path: Path) -> None:
        self.__dict__.update(load_pickle(io.BytesIO(Path(path).read_bytes())))
