"""
Detector of RELATION breaks between pairs of metrics inside a node.

Idea: correlation anomalies do not move the single metrics, they break the line that ties them together (measured: residuals between 11 and 1500 sigma with respect to the line of the relation). The RATIO y/x varies along the baseline when the relation has an intercept; the residual from the line does not. So for each node y = a*x + b is estimated on the training windows only, and at test time the model measures how far the window moves from the line, in units of the robust scale of the training residual.

FIXED, generic (y, x) pairs, chosen a priori from the physics of the collector (none was chosen by looking at the results of the 25 runs):
    (cb_p95_us,     cb_mean_us)        tail against centre of the latency
    (cb_std_us,     cb_mean_us)        spread against centre
    (cb_max_us,     cb_p95_us)         extreme against tail
    (pub_count,     cb_count)          publications per callback
    (cpu_pct_mean,  cb_count)          CPU cost per callback
    (cpu_pct_mean,  num_threads_mean)  CPU cost per thread
    (invol_ctx_per_s, vol_ctx_per_s)   preemption against cooperation

Estimate per (node, pair), only on training windows where both metrics are observed:
  - at least `min_windows` (12) windows are required, and a robust spread of x (1.4826 * MAD) above the quantization step of x (smallest positive difference between unique training values); otherwise the pair is skipped: without excursion the slope is not identifiable;
  - plain Theil-Sen: a = median of the slopes over all pairs of points (dx != 0), b = median(y - a*x);
  - residual scale = max(1.4826 * MAD of the residuals, quantization floor max(step_y, |a| * step_x), 1e-9): below one grid step the residual cannot be resolved and must not produce huge z values.

Node score per window = maximum |residual|/scale over the valid pairs; window score = aggregation over the nodes: "max" or "second_max" (the second highest value, robust to a single node blowing up on its own).

Honest by construction: handles_unseen = False (the harness NEVER passes the columns born only in the test session, so no d30 channel of the probe); the fit sees only the baseline session already normalized by the harness, never labels, never the anomaly type. The per-series normalization of the harness is monotone per column (log1p on the heavy-tailed families, then an affine robust scale): on the log1p families a line in the raw space does not stay exactly a line, but the model estimates and measures the relation in the SAME normalized space, so the residual stays consistent with what it learned.

Choice of the aggregator ("max" against "second_max"): made BEFORE looking at the 25 runs, on the single declared development run only (the first in alphabetical order, a callback_correlation run of block 5), quantile threshold: VUS-PR max 0.0886, second_max 0.1455. On the dev run the pure maximum is dominated by a systematic false positive: the BIRTH of the probe (windows 22-23, start-up transient of the context switches, ~3600 sigma) exceeds the real break (~20 sigma). Frozen choice: default "second_max". No other hyperparameter was touched after looking at the development run.
"""

from __future__ import annotations

import io
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.compat import load_pickle
from ros2_anomaly.detectors.broken_correlation.models.maha_node import node_groups
from ros2_anomaly.detectors.broken_correlation.models.registry import register

PAIRS = (
    ("cb_p95_us", "cb_mean_us"),
    ("cb_std_us", "cb_mean_us"),
    ("cb_max_us", "cb_p95_us"),
    ("pub_count", "cb_count"),
    ("cpu_pct_mean", "cb_count"),
    ("cpu_pct_mean", "num_threads_mean"),
    ("invol_ctx_per_s", "vol_ctx_per_s"),
)

AGGREGATORS = ("max", "second_max")

_EPS = 1e-9


def _quantization_step(v: np.ndarray) -> float:
    """Smallest positive difference between unique values: the grid step
    of the data (integer counters and quantized quantiles survive the affine
    normalization as a fixed-step grid)."""
    u = np.unique(v)
    if u.size < 2:
        return 0.0
    d = np.diff(u)
    d = d[d > _EPS]
    return float(d.min()) if d.size else 0.0


def _theil_sen(x: np.ndarray, y: np.ndarray) -> tuple[float, float] | None:
    """Median of the slopes over all pairs of points, then
    b = median(y - a*x). Deterministic, no sampling."""
    dx = x[:, None] - x[None, :]
    dy = y[:, None] - y[None, :]
    iu = np.triu_indices(len(x), k=1)
    dx, dy = dx[iu], dy[iu]
    keep = np.abs(dx) > _EPS
    if not keep.any():
        return None
    a = float(np.median(dy[keep] / dx[keep]))
    b = float(np.median(y - a * x))
    return a, b


@register("theil_sen_pair_residual")
class RelResidualModel:
    """Robust regression residual for fixed pairs inside the node."""

    name = "theil_sen_pair_residual"
    handles_unseen = False  # honest by construction, see the module docstring

    def __init__(self, min_windows: int = 12, aggregator: str = "second_max") -> None:
        # min_windows (minimum windows) and aggregatore (aggregator) are the
        # constructor arguments named in configs/models.yaml and in the cells.
        if aggregator not in AGGREGATORS:
            raise ValueError(f"aggregatore must be in {AGGREGATORS}, not '{aggregator}'")
        self.min_windows = int(min_windows)
        self.aggregator = aggregator
        # Fitted state: one row per valid pair (node, y, x). The attribute
        # names are read by name from other modules (bench, orchestration
        # worker) and are saved in the pickled __dict__: they stay as they are.
        self._n_features: int | None = None
        self._nodes: list[str] = []
        self._id_node: np.ndarray | None = None   # node index of each pair
        self._cy: np.ndarray | None = None        # column of y in X
        self._cx: np.ndarray | None = None        # column of x in X
        self._a: np.ndarray | None = None
        self._b: np.ndarray | None = None
        self._scale: np.ndarray | None = None

    # -- training ---------------------------------------------------------------

    def fit(self, X: np.ndarray, series_meta: pd.DataFrame) -> None:
        X = np.asarray(X, dtype=float)
        self._n_features = int(X.shape[1])
        metric = series_meta["metric"].astype(str).to_numpy()
        groups = node_groups(series_meta)
        self._nodes = sorted(groups)
        rows: list[tuple[int, int, int, float, float, float]] = []
        for k, node in enumerate(self._nodes):
            cols = groups[node]
            col_of = {metric[c]: int(c) for c in cols}
            for my, mx in PAIRS:
                cy, cx = col_of.get(my), col_of.get(mx)
                if cy is None or cx is None:
                    continue
                y, x = X[:, cy], X[:, cx]
                ok = np.isfinite(y) & np.isfinite(x)
                if int(ok.sum()) < self.min_windows:
                    continue
                y, x = y[ok], x[ok]
                step_x = _quantization_step(x)
                mad_x = float(np.median(np.abs(x - np.median(x))))
                if step_x <= 0.0 or 1.4826 * mad_x <= step_x:
                    continue  # x almost constant: slope not identifiable
                ts = _theil_sen(x, y)
                if ts is None:
                    continue
                a, b = ts
                res = y - (a * x + b)
                mad_r = float(np.median(np.abs(res - np.median(res))))
                floor = max(_quantization_step(y), abs(a) * step_x)
                scale = max(1.4826 * mad_r, floor, _EPS)
                rows.append((k, cy, cx, a, b, scale))
        if rows:
            arr = np.asarray(rows, dtype=float)
            self._id_node = arr[:, 0].astype(int)
            self._cy = arr[:, 1].astype(int)
            self._cx = arr[:, 2].astype(int)
            self._a, self._b, self._scale = arr[:, 3], arr[:, 4], arr[:, 5]
        else:
            self._id_node = np.zeros(0, dtype=int)
            self._cy = np.zeros(0, dtype=int)
            self._cx = np.zeros(0, dtype=int)
            self._a = self._b = self._scale = np.zeros(0)

    # -- scoring ----------------------------------------------------------------

    def _residuals_norm(self, X: np.ndarray) -> np.ndarray:
        """|residual|/scale per (window, pair); NaN where y or x is missing."""
        if self._n_features is None:
            raise RuntimeError(f"{self.name}: fit() before score()")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self._n_features:
            raise ValueError(
                f"expected a matrix (n, {self._n_features}), got {X.shape}"
            )
        if self._cy.size == 0:
            return np.zeros((X.shape[0], 0))
        y, x = X[:, self._cy], X[:, self._cx]
        r = np.abs(y - (self._a * x + self._b)) / self._scale
        return np.where(np.isfinite(y) & np.isfinite(x), r, np.nan)

    def score(
        self, X: np.ndarray, series_meta: pd.DataFrame | None = None
    ) -> np.ndarray:
        """One score per window, higher = more anomalous."""
        r = self._residuals_norm(X)
        n = r.shape[0]
        if r.shape[1] == 0:
            return np.zeros(n)
        # maximum per node, then maximum (or second maximum) over the nodes
        n_nodes = len(self._nodes)
        per_node = np.full((n, n_nodes), np.nan)
        for k in range(n_nodes):
            sel = self._id_node == k
            if sel.any():
                block = r[:, sel]
                all_nan = np.isnan(block).all(axis=1)
                v = np.nanmax(np.where(np.isnan(block), -np.inf, block), axis=1)
                per_node[~all_nan, k] = v[~all_nan]
        out = np.zeros(n)
        for i in range(n):
            row = per_node[i][~np.isnan(per_node[i])]
            if row.size == 0:
                continue
            if self.aggregator == "max" or row.size == 1:
                out[i] = float(row.max())
            else:
                out[i] = float(np.sort(row)[-2])
        return out

    def contributions(
        self, X: np.ndarray, series_meta: pd.DataFrame | None = None
    ) -> np.ndarray | None:
        """Normalized residual attributed to the y column of the pair
        (the maximum if several pairs share the same y); used only by the
        per-node localization of the harness."""
        r = self._residuals_norm(X)
        contrib = np.zeros((r.shape[0], self._n_features))
        for j in range(r.shape[1]):
            v = np.where(np.isnan(r[:, j]), 0.0, r[:, j])
            c = self._cy[j]
            contrib[:, c] = np.maximum(contrib[:, c], v)
        return contrib

    # -- persistence ------------------------------------------------------------

    def save(self, path: Path) -> None:
        Path(path).write_bytes(pickle.dumps(self.__dict__))

    def load(self, path: Path) -> None:
        self.__dict__.update(load_pickle(io.BytesIO(Path(path).read_bytes())))
