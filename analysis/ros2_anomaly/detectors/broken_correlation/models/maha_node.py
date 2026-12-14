"""
Per-node Mahalanobis window model with Ledoit-Wolf shrinkage and a
population-pooled fallback for unseen nodes.

For every node with at least `min_windows` usable training windows, a
Gaussian (mu, Sigma) is fitted with Ledoit-Wolf shrinkage on the node's
live features. A single POOLED model is also fitted on the metric vectors
of every (node, window) training sample, canonicalized into the shared
metric space, and scores nodes without a per-node model (a node that only
appears at test time, or with too little training data): a node that is
born anomalous lands far from the training population and scores high.

Window score = aggregation over the nodes active in the window of the
STANDARDIZED Mahalanobis distance ((d - mean_d) / std_d, mean/std taken
from the training distances of whichever model scored the node), which
makes per-node and pooled distances comparable before aggregation. The
default aggregator is `max`: one broken node must dominate the window no
matter how many healthy nodes would dilute a mean; `mean` and `topk_mean`
are available for smoother behaviour.

NaN strategy: at fit, a node's rows are used when at least `row_obs_frac`
of its live features are observed; remaining holes get the node's
per-feature training median (pooled medians for the pooled model).
Features all-NaN or constant zero for a node are dropped and remembered.
At score time a node is scored only if at least one of its features is
observed in the window; missing cells get the same training medians
("looks nominal"), so partial windows never crash and never inflate the
distance. Fully deterministic: no random number generation anywhere.

Unseen-series capability (`handles_unseen = True`, see models/base.py):
`score`/`contributions`/`node_scores` accept an optional `series_meta`
describing a matrix whose columns are the fit-time columns FIRST (in fit
order) followed by columns of nodes unseen at fit time. The unseen columns
are canonicalized into the shared metric space and scored by the POOLED
model, entering the window aggregation and the contribution matrix exactly
like a fit-time node without a per-node model: so an injected node that
only exists in the test session is visible and localizable.
"""

from __future__ import annotations

import io
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from ros2_anomaly.compat import load_pickle
from ros2_anomaly.detectors.broken_correlation.models.registry import register

# Numerical guards, shared with pca_node_fusion.
STD_FLOOR = 1e-6
EPS = 1e-12

AGGREGATORS = ("max", "mean", "topk_mean")


# --- helpers shared with pca_node_fusion ------------------------------------

def node_groups(series_meta: pd.DataFrame) -> dict[str, np.ndarray]:
    """Map node_name -> integer positions of its columns in X (meta order)."""
    pos = pd.Series(np.arange(len(series_meta)), index=series_meta.index)
    return {
        str(node): pos.loc[meta.index].to_numpy(dtype=int)
        for node, meta in series_meta.groupby("node_name", sort=True)
    }


def canonical_metric_space(series_meta: pd.DataFrame) -> list[str]:
    """Sorted metric names spanning the shared per-node feature space."""
    return sorted(series_meta["metric"].astype(str).unique())


def canonicalize_node(
    X: np.ndarray,
    cols: np.ndarray,
    col_metrics: np.ndarray,
    metric_index: dict[str, int],
) -> np.ndarray:
    """
    Project a node's columns of X into the canonical metric space:
    (n_windows, n_metrics), NaN where the node lacks a metric.
    """
    out = np.full((X.shape[0], len(metric_index)), np.nan)
    for c, m in zip(cols, col_metrics):
        out[:, metric_index[str(m)]] = X[:, c]
    return out


def live_columns(X: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Node columns that carry information: not all-NaN, not constant zero."""
    keep = []
    for c in cols:
        v = X[:, c]
        v = v[~np.isnan(v)]
        if v.size == 0 or float(np.max(np.abs(v))) <= EPS:
            continue
        keep.append(int(c))
    return np.asarray(keep, dtype=int)


def col_medians(A: np.ndarray) -> np.ndarray:
    """Per-column median ignoring NaN; all-NaN columns get 0.0 (nominal)."""
    out = np.zeros(A.shape[1], dtype=float)
    for j in range(A.shape[1]):
        v = A[:, j]
        v = v[~np.isnan(v)]
        if v.size:
            out[j] = float(np.median(v))
    return out


def pooled_training_samples(
    X: np.ndarray,
    groups: dict[str, np.ndarray],
    col_metrics: np.ndarray,
    metric_index: dict[str, int],
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Stack the canonicalized metric vector of every (node, window) training
    sample. Rows with no observation are dropped; remaining NaNs are imputed
    with the pooled per-metric median. Returns (samples, medians) or None.
    """
    blocks = []
    for node in sorted(groups):
        cols = groups[node]
        blk = canonicalize_node(X, cols, col_metrics[cols], metric_index)
        keep = ~np.isnan(blk).all(axis=1)
        if keep.any():
            blocks.append(blk[keep])
    if not blocks:
        return None
    samples = np.vstack(blocks)
    med = col_medians(samples)
    return np.where(np.isnan(samples), med, samples), med


def dist_stats(d: np.ndarray) -> tuple[float, float]:
    """Mean/std of training distances, std floored for standardization."""
    return float(np.mean(d)), float(max(np.std(d), STD_FLOOR))


def extra_node_groups(
    series_meta: pd.DataFrame | None,
    n_fit_features: int,
    n_features: int,
    fit_index: list[str],
) -> dict[str, np.ndarray]:
    """
    Validate the fit-columns-first ordering contract (models/base.py) and
    group the columns BEYOND the fit-time ones by node. Returns
    node_name -> absolute column positions in X. Shared with
    pca_node_fusion.
    """
    if n_features == n_fit_features:
        return {}
    if series_meta is None:
        raise ValueError(
            f"matrix has {n_features} columns but the model was fitted on "
            f"{n_fit_features}; pass series_meta to score unseen columns"
        )
    if len(series_meta) != n_features:
        raise ValueError(
            f"series_meta has {len(series_meta)} rows for a {n_features}-column matrix"
        )
    if [str(c) for c in series_meta.index[:n_fit_features]] != fit_index:
        raise ValueError(
            "series_meta violates the ordering contract: the first "
            f"{n_fit_features} columns must be the fit-time columns in fit order"
        )
    extra = series_meta.iloc[n_fit_features:]
    pos = pd.Series(np.arange(n_fit_features, n_features), index=extra.index)
    return {
        str(node): pos.loc[meta.index].to_numpy(dtype=int)
        for node, meta in extra.groupby("node_name", sort=True)
    }


def _mahalanobis_terms(lw: LedoitWolf, filled: np.ndarray):
    """Return (d2, xc, px): squared distances plus the terms xc_i*(P xc)_i."""
    xc = filled - lw.location_
    px = xc @ lw.precision_
    d2 = np.maximum(np.einsum("ij,ij->i", xc, px), 0.0)
    return d2, xc, px


# --- model -------------------------------------------------------------------

@register("mahalanobis_node_ledoit_wolf")
class MahaNodeModel:
    """Per-node Ledoit-Wolf Mahalanobis with pooled fallback (see module doc)."""

    name = "mahalanobis_node_ledoit_wolf"
    handles_unseen = True  # capability contract, see models/base.py

    def __init__(
        self,
        min_windows: int = 20,
        row_obs_frac: float = 0.7,
        aggregator: str = "max",
        topk: int = 3,
    ) -> None:
        if aggregator not in AGGREGATORS:
            raise ValueError(f"aggregator must be one of {AGGREGATORS}, got '{aggregator}'")
        if topk < 1:
            raise ValueError("topk must be >= 1")
        self.min_windows = int(min_windows)
        self.row_obs_frac = float(row_obs_frac)
        self.aggregator = aggregator
        self.topk = int(topk)
        # Fitted state.
        self._n_features: int | None = None
        self._nodes: list[str] | None = None
        self._groups: dict[str, np.ndarray] = {}
        self._col_metrics: np.ndarray | None = None
        self._metric_index: dict[str, int] = {}
        self._node_models: dict[str, dict] = {}
        self._pooled: dict | None = None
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
        self._pooled = self._fit_pooled(X)

    def _fit_node(self, X: np.ndarray, cols: np.ndarray) -> dict | None:
        live = live_columns(X, cols)
        if live.size == 0:
            return None
        blk = X[:, live]
        rows = (~np.isnan(blk)).mean(axis=1) >= self.row_obs_frac
        if int(rows.sum()) < self.min_windows:
            return None
        sub = blk[rows]
        med = col_medians(sub)
        sub = np.where(np.isnan(sub), med, sub)
        lw = LedoitWolf().fit(sub)
        d = np.sqrt(np.maximum(lw.mahalanobis(sub), 0.0))
        d_mean, d_std = dist_stats(d)
        return {"cols": live, "medians": med, "lw": lw, "d_mean": d_mean, "d_std": d_std}

    def _fit_pooled(self, X: np.ndarray) -> dict | None:
        res = pooled_training_samples(X, self._groups, self._col_metrics, self._metric_index)
        if res is None:
            return None
        samples, med = res
        if samples.shape[0] < self.min_windows:
            return None
        lw = LedoitWolf().fit(samples)
        d = np.sqrt(np.maximum(lw.mahalanobis(samples), 0.0))
        d_mean, d_std = dist_stats(d)
        return {"medians": med, "lw": lw, "d_mean": d_mean, "d_std": d_std}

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
        Score one node with the POOLED model: canonicalize its columns into
        the shared metric space (metrics unknown at fit time are dropped),
        write the standardized distance into z[:, k] and the per-feature
        terms into the node's contrib columns.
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
        d2, xc, px = _mahalanobis_terms(pm["lw"], filled)
        zk = (np.sqrt(d2) - pm["d_mean"]) / pm["d_std"]
        z[active, k] = zk[active]
        scale = np.clip(zk, 0.0, None) / np.maximum(d2, EPS)
        terms = xc * px * scale[:, None]
        # Map canonical-metric terms back onto the node's real columns
        # (terms of metrics the node does not export are dropped).
        for c, m in zip(cols, col_metrics):
            contrib[active, c] = terms[active, self._metric_index[str(m)]]

    def _evaluate(
        self, X: np.ndarray, series_meta: pd.DataFrame | None = None
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """
        Per-window standardized distance per node (NaN = node absent) plus
        the per-feature contribution matrix and the node column order.
        Columns beyond the fit-time ones (unseen nodes, described by
        `series_meta`) are scored by the pooled model.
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
                d2, xc, px = _mahalanobis_terms(nm["lw"], filled)
                zk = (np.sqrt(d2) - nm["d_mean"]) / nm["d_std"]
                z[active, k] = zk[active]
                scale = np.clip(zk, 0.0, None) / np.maximum(d2, EPS)
                terms = xc * px * scale[:, None]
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

    def _aggregate(self, z: np.ndarray) -> np.ndarray:
        out = np.zeros(z.shape[0], dtype=float)
        for i in range(z.shape[0]):
            row = z[i][~np.isnan(z[i])]
            if row.size == 0:
                continue
            if self.aggregator == "max":
                out[i] = float(row.max())
            elif self.aggregator == "mean":
                out[i] = float(row.mean())
            else:  # topk_mean
                out[i] = float(np.sort(row)[-min(self.topk, row.size):].mean())
        return out

    def score(
        self, X: np.ndarray, series_meta: pd.DataFrame | None = None
    ) -> np.ndarray:
        """One score per window, higher = more anomalous (see module doc).
        `series_meta` enables the unseen-columns path (module docstring)."""
        z, _, _ = self._evaluate(X, series_meta)
        return self._aggregate(z)

    def node_scores(
        self, X: np.ndarray, series_meta: pd.DataFrame | None = None
    ) -> pd.DataFrame:
        """
        Standardized per-node distances: rows follow X, one column per node
        seen at fit time (plus any unseen node when `series_meta` is
        passed), NaN where the node is absent from the window.
        """
        z, _, nodes = self._evaluate(X, series_meta)
        return pd.DataFrame(z, columns=nodes)

    def contributions(
        self, X: np.ndarray, series_meta: pd.DataFrame | None = None
    ) -> np.ndarray | None:
        """
        Approximate MYT-style decomposition of each node's squared distance:
        term_i = (x - mu)_i * [Sigma^-1 (x - mu)]_i, which sums to d^2 but,
        unlike exact conditional MYT terms, individual values can be negative
        (the harness takes |.|). Each node block is rescaled by max(z, 0)/d^2
        so blocks sum to the node's clipped standardized score and are
        comparable across nodes. Features of absent nodes are 0. Output
        width matches X, including any unseen columns.
        """
        _, contrib, _ = self._evaluate(X, series_meta)
        return contrib

    # -- persistence ----------------------------------------------------------

    def save(self, path: Path) -> None:
        Path(path).write_bytes(pickle.dumps(self.__dict__))

    def load(self, path: Path) -> None:
        self.__dict__.update(load_pickle(io.BytesIO(Path(path).read_bytes())))
