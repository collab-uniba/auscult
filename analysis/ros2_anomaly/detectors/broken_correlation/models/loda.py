"""
LODA: Lightweight On-line Detector of Anomalies (Pevny, Machine Learning
2016).

k sparse random projections, each with ceil(sqrt(d)) non-zero N(0, 1)
components; per projection a 1D histogram estimator fitted on the projected
training windows (Freedman-Diaconis bin width, capped at `max_bins`,
Laplace-smoothed bin probabilities). Window score = mean of -log probability
over the projections applicable to that window. Bin probabilities (not
densities) keep magnitudes comparable across projections with very
different support widths, and make an out-of-range value the most
surprising outcome of its projection.

NaN strategy (the distinctive LODA property, implemented for real): a
projection is applicable to a window only if ALL the features it touches are
observed; the score averages -log probability over the applicable
projections only, so a missing feature silently removes the projections
that need it.
At fit time each histogram uses only the training rows fully observed on its
features; projections with fewer than `min_train_rows` such rows are
dropped (features all-NaN in training are never selected). A window with no
applicable projection scores 0.0.

Contributions (paper, sec. 5): per feature, a one-tailed two-sample
t-statistic comparing the per-projection -log probabilities of the
applicable projections WITH the feature vs WITHOUT it; negative statistics
(feature does not raise the score) are clipped to 0.

Determinism: all randomness comes from one np.random.Generator seeded with
`seed` (default 0); the draws are consumed in a fixed order, including for
projections later dropped.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.detectors.broken_correlation.models.registry import register

_EPS = 1e-12
_T_DENOM_FLOOR = 1e-6


@register("loda")
class LODAModel:
    """Ensemble of sparse random projections + 1D histogram estimators."""

    name = "loda"

    def __init__(
        self,
        n_projections: int = 100,
        seed: int = 0,
        max_bins: int = 50,
        min_train_rows: int = 8,
    ) -> None:
        self.n_projections = int(n_projections)
        self.seed = int(seed)
        self.max_bins = int(max_bins)
        self.min_train_rows = int(min_train_rows)
        self._d = 0
        self._idx: np.ndarray | None = None      # (k, s) feature indices
        self._w: np.ndarray | None = None        # (k, s) projection weights
        self._edges: list[np.ndarray] = []       # per projection bin edges
        self._logdens: list[np.ndarray] = []     # per projection log densities
        self._out_logdens: np.ndarray | None = None  # (k,) out-of-range log density

    # ------------------------------------------------------------------ #

    def _fit_hist(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """Freedman-Diaconis histogram with Laplace smoothing on projected
        training values. Returns (edges, log bin probabilities, out-of-range
        log probability = the zero-count case)."""
        n = p.size
        lo, hi = float(p.min()), float(p.max())
        q75, q25 = np.percentile(p, [75, 25])
        iqr = float(q75 - q25)
        span = hi - lo
        if span <= _EPS or iqr <= _EPS:
            nbins = 1
        else:
            width_fd = 2.0 * iqr / np.cbrt(n)
            nbins = int(np.clip(np.ceil(span / width_fd), 1, self.max_bins))
        if span <= _EPS:
            lo, hi = lo - 0.5, hi + 0.5
            span = hi - lo
        edges = np.linspace(lo, hi, nbins + 1)
        counts, _ = np.histogram(p, bins=edges)
        probs = (counts + 1.0) / (n + nbins)
        out_prob = 1.0 / (n + nbins)
        return edges, np.log(probs), float(np.log(out_prob))

    def _nll_matrix(self, X: np.ndarray) -> np.ndarray:
        """(n_windows, k) matrix of -log probability per projection; NaN
        where the projection touches a missing feature of that window."""
        X = np.asarray(X, dtype=float)
        k = len(self._edges)
        out = np.full((X.shape[0], k), np.nan)
        for j in range(k):
            sub = X[:, self._idx[j]]
            rows = ~np.isnan(sub).any(axis=1)
            if not rows.any():
                continue
            p = sub[rows] @ self._w[j]
            edges, logd = self._edges[j], self._logdens[j]
            b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, logd.size - 1)
            inside = (p >= edges[0]) & (p <= edges[-1])
            out[rows, j] = -np.where(inside, logd[b], self._out_logdens[j])
        return out

    # ------------------------------------------------------------------ #

    def fit(self, X: np.ndarray, series_meta: pd.DataFrame) -> None:
        X = np.asarray(X, dtype=float)
        n, d = X.shape
        self._d = d
        rng = np.random.default_rng(self.seed)
        usable = np.where(np.any(np.isfinite(X), axis=0))[0]
        s = min(max(1, int(np.ceil(np.sqrt(d)))), usable.size)

        idxs, ws = [], []
        self._edges, self._logdens = [], []
        out_logdens = []
        for _ in range(self.n_projections if s > 0 else 0):
            idx = np.sort(rng.choice(usable, size=s, replace=False))
            w = rng.standard_normal(s)
            sub = X[:, idx]
            rows = ~np.isnan(sub).any(axis=1)
            if int(rows.sum()) < self.min_train_rows:
                continue
            edges, logd, out_ld = self._fit_hist(sub[rows] @ w)
            idxs.append(idx)
            ws.append(w)
            self._edges.append(edges)
            self._logdens.append(logd)
            out_logdens.append(out_ld)

        self._idx = np.asarray(idxs, dtype=int).reshape(len(idxs), s if idxs else 0)
        self._w = np.asarray(ws, dtype=float).reshape(len(ws), s if ws else 0)
        self._out_logdens = np.asarray(out_logdens, dtype=float)

    def score(self, X: np.ndarray) -> np.ndarray:
        nll = self._nll_matrix(X)
        valid = np.isfinite(nll)
        cnt = valid.sum(axis=1)
        sums = np.where(valid, nll, 0.0).sum(axis=1)
        return np.where(cnt > 0, sums / np.maximum(cnt, 1), 0.0)

    def contributions(self, X: np.ndarray) -> np.ndarray | None:
        nll = self._nll_matrix(X)
        n_rows = nll.shape[0]
        contrib = np.zeros((n_rows, self._d))
        k = len(self._edges)
        if k == 0:
            return contrib
        member = np.zeros((k, self._d))
        for j in range(k):
            member[j, self._idx[j]] = 1.0

        for i in range(n_rows):
            o = nll[i]
            v = np.isfinite(o)
            if int(v.sum()) < 4:  # need >= 2 samples on each side
                continue
            vf = v.astype(float)
            ov = np.where(v, o, 0.0)
            ov2 = ov * ov
            n1 = member.T @ vf
            s1 = member.T @ ov
            q1 = member.T @ ov2
            n0 = vf.sum() - n1
            s0 = ov.sum() - s1
            q0 = ov2.sum() - q1
            mu1 = np.divide(s1, n1, out=np.zeros_like(s1), where=n1 > 0)
            mu0 = np.divide(s0, n0, out=np.zeros_like(s0), where=n0 > 0)
            var1 = np.maximum(q1 - n1 * mu1 * mu1, 0.0) / np.maximum(n1 - 1, 1)
            var0 = np.maximum(q0 - n0 * mu0 * mu0, 0.0) / np.maximum(n0 - 1, 1)
            denom = np.sqrt(
                var1 / np.maximum(n1, 1) + var0 / np.maximum(n0, 1)
            )
            t = (mu1 - mu0) / np.maximum(denom, _T_DENOM_FLOOR)
            ok = (n1 >= 2) & (n0 >= 2)
            contrib[i] = np.where(ok, np.maximum(t, 0.0), 0.0)
        return contrib

    def save(self, path: Path) -> None:
        state = {
            "name": self.name,
            "n_projections": self.n_projections,
            "seed": self.seed,
            "max_bins": self.max_bins,
            "min_train_rows": self.min_train_rows,
            "d": self._d,
            "idx": self._idx.tolist(),
            "w": self._w.tolist(),
            "edges": [e.tolist() for e in self._edges],
            "logdens": [l.tolist() for l in self._logdens],
            "out_logdens": self._out_logdens.tolist(),
        }
        Path(path).write_text(json.dumps(state))

    def load(self, path: Path) -> None:
        state = json.loads(Path(path).read_text())
        self.n_projections = int(state["n_projections"])
        self.seed = int(state["seed"])
        self.max_bins = int(state["max_bins"])
        self.min_train_rows = int(state["min_train_rows"])
        self._d = int(state["d"])
        self._idx = np.asarray(state["idx"], dtype=int)
        self._w = np.asarray(state["w"], dtype=float)
        self._edges = [np.asarray(e, dtype=float) for e in state["edges"]]
        self._logdens = [np.asarray(l, dtype=float) for l in state["logdens"]]
        self._out_logdens = np.asarray(state["out_logdens"], dtype=float)
