"""
Dense autoencoder window model (PyTorch, CPU by default).

Modes (`mode` constructor argument):
  - "global" (default): one autoencoder over the full window vector
    (d = number of series_key columns). Captures cross-series correlations
    among the series seen at fit time.
  - "pooled": POPULATION-POOLED per-node scorer. Every (node, window) pair
    is canonicalized into the shared metric space (the sorted metrics of the
    fit-time series_meta, i.e. the 16 collector metrics) and ONE model is fit
    on the metric vectors of ALL training nodes. Window score = max over
    nodes of the standardized node error. Because the model lives in metric
    space it can also score nodes never seen at fit time (`score_nodes` with
    a test-side series_meta): a new node that is born anomalous scores high.
    This matters because in the benchmark runs the anomalous node exists
    only in the test session, never in training.

NaN strategy: NaN cells are filled with the per-column TRAINING median
(stored at fit) before entering the network; a boolean mask excludes those
cells from both the training loss (masked MSE, M-ELBO style) and the
per-window reconstruction error, so missing data neither trains nor scores.
A row with no observed cell gets raw error 0 (global mode) or is excluded
from the node max (pooled mode).

Inputs arrive already normalized by the harness (RobustNormalizer); the
model never re-normalizes. Scores are standardized on the training
reconstruction errors (higher = more anomalous). contributions = masked
per-feature squared reconstruction error (same relative scale across
features, used by the harness for node localization). All randomness
(weight init, dropout, validation split) derives from `seed` (default 0).

Unseen-series capability: in POOLED mode `handles_unseen` is True (see
models/base.py) and `score`/`contributions` accept an optional
`series_meta` describing ALL the columns of X (fit-time columns first,
then unseen ones). The population model lives in metric space, so unseen
nodes are pooled and scored exactly like fit-time ones and appear in the
window max and in `contributions`. In global mode the capability is off
and passing `series_meta` with extra columns raises.
"""

from __future__ import annotations

import copy
import logging
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import torch
    from torch import nn
except ImportError as exc:  # module-level: the models auto-import skips us
    raise ImportError("models.dense_autoencoder requires torch") from exc

from ros2_anomaly.detectors.broken_correlation.models.registry import register

logger = logging.getLogger(__name__)

_SIGMA_FLOOR = 1e-9


def _column_medians(rows: np.ndarray) -> np.ndarray:
    """NaN-aware per-column medians; all-NaN columns get 0.0 (= nominal z)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(rows, axis=0)
    return np.where(np.isfinite(med), med, 0.0)


def _fill_and_mask(rows: np.ndarray, medians: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Median-fill NaN cells; mask is True where the cell was observed."""
    mask = ~np.isnan(rows)
    filled = np.where(mask, rows, medians[None, :])
    return filled.astype(np.float32), mask


def _masked_mse(xhat: torch.Tensor, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """Mean squared error over observed cells only."""
    return (((xhat - x) ** 2) * m).sum() / m.sum().clamp(min=1.0)


def _canonical_map(
    series_meta: pd.DataFrame, metrics: list[str]
) -> tuple[list[str], list[tuple[int, int, int]]]:
    """
    Map matrix columns onto the canonical (node, metric) grid.

    Returns (nodes, col_map) with col_map entries (col_idx, node_idx,
    metric_idx). Columns whose metric is outside `metrics` are dropped.
    """
    nodes = sorted(pd.unique(series_meta["node_name"]))
    node_idx = {n: i for i, n in enumerate(nodes)}
    metric_idx = {m: i for i, m in enumerate(metrics)}
    col_map, dropped = [], []
    for j, (node, metric) in enumerate(
        zip(series_meta["node_name"], series_meta["metric"])
    ):
        mi = metric_idx.get(metric)
        if mi is None:
            dropped.append(str(series_meta.index[j]))
            continue
        col_map.append((j, node_idx[node], mi))
    if dropped:
        logger.warning(
            "pooled scorer: %d series with metrics outside the canonical "
            "space, ignored: %s", len(dropped), dropped,
        )
    return nodes, col_map


def _pool(
    X: np.ndarray, n_nodes: int, n_metrics: int, col_map: list[tuple[int, int, int]]
) -> np.ndarray:
    """(windows x cols) -> (windows x nodes x metrics), NaN where unmapped."""
    arr = np.full((X.shape[0], n_nodes, n_metrics), np.nan)
    for j, k, mi in col_map:
        arr[:, k, mi] = X[:, j]
    return arr


class _AENet(nn.Module):
    """d -> hidden -> bottleneck -> hidden -> d, ReLU + dropout."""

    def __init__(self, d: int, hidden: int, bottleneck: int, dropout: float) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, bottleneck),
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, d),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class _MaskedAEBase:
    """
    Shared skeleton of the deep window models (dense AE, USAD): NaN handling,
    global/pooled canonicalization, deterministic fit, score standardization,
    save/load. Subclasses implement network construction, training, and the
    per-cell squared-error map.
    """

    name = "masked_ae_base"

    def __init__(
        self,
        mode: str = "global",
        bottleneck: int | None = None,
        hidden: int | None = None,
        dropout: float = 0.1,
        lr: float = 1e-3,
        max_epochs: int = 500,
        patience: int = 10,
        val_fraction: float = 0.2,
        seed: int = 0,
        device: str = "cpu",
    ) -> None:
        if mode not in ("global", "pooled"):
            raise ValueError(f"mode must be 'global' or 'pooled', got {mode!r}")
        self.mode = mode
        self.bottleneck = bottleneck
        self.hidden = hidden
        self.dropout = float(dropout)
        self.lr = float(lr)
        self.max_epochs = int(max_epochs)
        self.patience = int(patience)
        self.val_fraction = float(val_fraction)
        self.seed = int(seed)
        self.device = device
        # Fitted state.
        self.columns_: list[str] | None = None
        self.series_meta_: pd.DataFrame | None = None
        self.metrics_: list[str] | None = None
        self._fit_nodes: list[str] | None = None
        self._fit_colmap: list[tuple[int, int, int]] | None = None
        self.medians_: np.ndarray | None = None
        self.mu_: float = 0.0
        self.sigma_: float = 1.0
        self.dims_: dict | None = None

    @property
    def handles_unseen(self) -> bool:
        """Capability contract (models/base.py): only the POOLED population
        scorer can score columns unseen at fit time. A property so that
        load() switching `mode` keeps it consistent."""
        return self.mode == "pooled"

    # --- subclass hooks -------------------------------------------------
    def _init_nets(self, d: int, hidden: int, bottleneck: int) -> None:
        raise NotImplementedError

    def _train(
        self, xt: torch.Tensor, mt: torch.Tensor,
        xv: torch.Tensor, mv: torch.Tensor,
    ) -> None:
        raise NotImplementedError

    def _cell_errors_t(self, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        """Masked per-cell squared error (0 at unobserved cells)."""
        raise NotImplementedError

    def _modules(self) -> dict[str, nn.Module]:
        raise NotImplementedError

    # --- shared fit/score machinery -------------------------------------
    def _to_rows(self, X: np.ndarray) -> np.ndarray:
        """Model-input rows: windows (global) or (window, node) pairs (pooled)."""
        if self.mode == "global":
            return X
        return _pool(
            X, len(self._fit_nodes), len(self.metrics_), self._fit_colmap
        ).reshape(-1, len(self.metrics_))

    def _resolve_dims(self, d: int, n_train: int) -> tuple[int, int]:
        hidden = int(self.hidden) if self.hidden is not None else max(16, d // 4)
        if self.bottleneck is not None:
            bneck = int(self.bottleneck)
        else:
            bneck = min(16, max(4, n_train // 8))
            if n_train < 30:
                logger.warning(
                    "%s: only %d training rows, degrading bottleneck to 2",
                    self.name, n_train,
                )
                bneck = 2
            # Keep the AE undercomplete even in the low-d pooled space.
            bneck = max(1, min(bneck, max(1, d // 2)))
        return max(hidden, bneck), bneck

    def fit(self, X: np.ndarray, series_meta: pd.DataFrame) -> None:
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != len(series_meta):
            raise ValueError(
                f"X shape {X.shape} does not match series_meta ({len(series_meta)})"
            )
        self.series_meta_ = series_meta.copy()
        self.columns_ = [str(c) for c in series_meta.index]
        if self.mode == "pooled":
            self.metrics_ = sorted(pd.unique(series_meta["metric"]))
            self._fit_nodes, self._fit_colmap = _canonical_map(
                series_meta, self.metrics_
            )
        rows = self._to_rows(X)
        self.medians_ = _column_medians(rows)
        filled, mask = _fill_and_mask(rows, self.medians_)
        keep = mask.any(axis=1)  # pooled: drop (window, node) pairs never observed
        x_all, m_all = filled[keep], mask[keep]
        n, d = x_all.shape
        if n < 2:
            raise ValueError(f"{self.name}: need at least 2 training rows, got {n}")

        hidden, bneck = self._resolve_dims(d, n)
        self.dims_ = {"d": d, "hidden": hidden, "bottleneck": bneck}
        torch.manual_seed(self.seed)
        self._init_nets(d, hidden, bneck)

        rng = np.random.default_rng(self.seed)
        perm = rng.permutation(n)
        n_val = int(round(self.val_fraction * n))
        if n_val < 1 or n - n_val < 2:
            tr_idx = va_idx = perm  # too small to split: validate on train
        else:
            va_idx, tr_idx = perm[:n_val], perm[n_val:]
        t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=self.device)
        self._train(
            t(x_all[tr_idx]), t(m_all[tr_idx].astype(np.float32)),
            t(x_all[va_idx]), t(m_all[va_idx].astype(np.float32)),
        )

        raw, _, _ = self._forward_errors(rows[keep])
        self.mu_ = float(raw.mean())
        self.sigma_ = max(float(raw.std()), _SIGMA_FLOOR)

    def _forward_errors(
        self, rows: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Raw per-row errors, per-cell errors, and observed-cell counts."""
        filled, mask = _fill_and_mask(rows, self.medians_)
        x = torch.as_tensor(filled, dtype=torch.float32, device=self.device)
        m = torch.as_tensor(
            mask.astype(np.float32), dtype=torch.float32, device=self.device
        )
        for mod in self._modules().values():
            mod.eval()
        with torch.no_grad():
            cells = self._cell_errors_t(x, m)
            counts = m.sum(dim=1)
            raw = cells.sum(dim=1) / counts.clamp(min=1.0)
        return (
            raw.cpu().numpy().astype(float),
            cells.cpu().numpy().astype(float),
            counts.cpu().numpy().astype(float),
        )

    def _check_fitted(
        self, X: np.ndarray, series_meta: pd.DataFrame | None = None
    ) -> np.ndarray:
        if self.columns_ is None:
            raise RuntimeError(f"{self.name}: fit before score/contributions")
        X = np.asarray(X, dtype=float)
        expected = len(series_meta) if series_meta is not None else len(self.columns_)
        if X.ndim != 2 or X.shape[1] != expected:
            raise ValueError(
                f"X shape {X.shape} does not match the {expected} "
                "expected columns"
            )
        return X

    def _resolve_map(
        self, series_meta: pd.DataFrame | None
    ) -> tuple[list[str], list[tuple[int, int, int]]]:
        """Pooled canonical map: fit-time by default, or rebuilt from a
        caller-side `series_meta` covering unseen columns (models/base.py)."""
        if series_meta is None:
            return self._fit_nodes, self._fit_colmap
        if self.mode != "pooled":
            raise RuntimeError(
                f"{self.name}: mode='global' cannot score unseen columns "
                "(handles_unseen is False); do not pass series_meta"
            )
        return _canonical_map(series_meta, self.metrics_)

    def score(
        self, X: np.ndarray, series_meta: pd.DataFrame | None = None
    ) -> np.ndarray:
        X = self._check_fitted(X, series_meta)
        if self.mode == "global":
            self._resolve_map(series_meta)  # raises if series_meta was passed
            raw, _, _ = self._forward_errors(X)
            return (raw - self.mu_) / self.sigma_
        nodes, col_map = self._resolve_map(series_meta)
        rows = _pool(X, len(nodes), len(self.metrics_), col_map).reshape(
            -1, len(self.metrics_)
        )
        raw, _, counts = self._forward_errors(rows)
        z = (raw - self.mu_) / self.sigma_
        z = np.where(counts > 0, z, -np.inf).reshape(X.shape[0], len(nodes))
        best = z.max(axis=1)
        return np.where(np.isfinite(best), best, 0.0)

    def contributions(
        self, X: np.ndarray, series_meta: pd.DataFrame | None = None
    ) -> np.ndarray | None:
        X = self._check_fitted(X, series_meta)
        if self.mode == "global":
            self._resolve_map(series_meta)  # raises if series_meta was passed
            _, cells, _ = self._forward_errors(X)
            return cells
        nodes, col_map = self._resolve_map(series_meta)
        rows = _pool(X, len(nodes), len(self.metrics_), col_map).reshape(
            -1, len(self.metrics_)
        )
        _, cells, _ = self._forward_errors(rows)
        cells = cells.reshape(X.shape[0], len(nodes), len(self.metrics_))
        out = np.zeros((X.shape[0], X.shape[1]))
        for j, k, mi in col_map:
            out[:, j] = cells[:, k, mi]
        return out

    def score_nodes(
        self, X: np.ndarray, series_meta: pd.DataFrame | None = None
    ) -> pd.DataFrame:
        """
        Pooled mode only: standardized error per (window, node), as a
        DataFrame (windows x node_name). Pass a test-side `series_meta`
        aligned with X's columns to score nodes UNSEEN at fit time: the
        population model lives in metric space, so a brand-new node that is
        already anomalous gets a high score. X must be in the same
        normalized space as the training data. NaN where a node has no
        observed cell in a window.
        """
        if self.mode != "pooled":
            raise RuntimeError("score_nodes requires mode='pooled'")
        if self.columns_ is None:
            raise RuntimeError(f"{self.name}: fit before score_nodes")
        X = np.asarray(X, dtype=float)
        if series_meta is None:
            nodes, col_map = self._fit_nodes, self._fit_colmap
        else:
            if X.shape[1] != len(series_meta):
                raise ValueError(
                    f"X shape {X.shape} does not match series_meta "
                    f"({len(series_meta)})"
                )
            nodes, col_map = _canonical_map(series_meta, self.metrics_)
        rows = _pool(X, len(nodes), len(self.metrics_), col_map).reshape(
            -1, len(self.metrics_)
        )
        raw, _, counts = self._forward_errors(rows)
        z = (raw - self.mu_) / self.sigma_
        z = np.where(counts > 0, z, np.nan).reshape(X.shape[0], len(nodes))
        return pd.DataFrame(z, columns=nodes)

    # --- persistence -----------------------------------------------------
    def _config(self) -> dict:
        return {
            "mode": self.mode, "bottleneck": self.bottleneck,
            "hidden": self.hidden, "dropout": self.dropout, "lr": self.lr,
            "max_epochs": self.max_epochs, "patience": self.patience,
            "val_fraction": self.val_fraction, "seed": self.seed,
            "device": self.device,
        }

    def _state_extra(self) -> dict:
        return {}

    def _load_extra(self, state: dict) -> None:
        pass

    def save(self, path: Path) -> None:
        if self.columns_ is None:
            raise RuntimeError(f"{self.name}: fit before save")
        state = {
            "name": self.name,
            "config": self._config(),
            "dims": self.dims_,
            "columns": self.columns_,
            "series_meta": {
                "index": self.columns_,
                "node_name": list(self.series_meta_["node_name"]),
                "metric": list(self.series_meta_["metric"]),
            },
            "metrics": self.metrics_,
            "medians": self.medians_,
            "mu": self.mu_,
            "sigma": self.sigma_,
            "nets": {k: v.state_dict() for k, v in self._modules().items()},
            **self._state_extra(),
        }
        torch.save(state, Path(path))

    def load(self, path: Path) -> None:
        state = torch.load(Path(path), map_location="cpu", weights_only=False)
        for key, value in state["config"].items():
            setattr(self, key, value)
        self.dims_ = state["dims"]
        self.columns_ = state["columns"]
        sm = state["series_meta"]
        self.series_meta_ = pd.DataFrame(
            {"node_name": sm["node_name"], "metric": sm["metric"]},
            index=pd.Index(sm["index"], name="series_key"),
        )
        self.metrics_ = state["metrics"]
        if self.mode == "pooled":
            self._fit_nodes, self._fit_colmap = _canonical_map(
                self.series_meta_, self.metrics_
            )
        self.medians_ = np.asarray(state["medians"], dtype=float)
        self.mu_ = float(state["mu"])
        self.sigma_ = float(state["sigma"])
        d = self.dims_
        torch.manual_seed(self.seed)
        self._init_nets(d["d"], d["hidden"], d["bottleneck"])
        for key, mod in self._modules().items():
            mod.load_state_dict(state["nets"][key])
            mod.eval()
        self._load_extra(state)


@register("dense_autoencoder")
class DenseAEModel(_MaskedAEBase):
    """Small dense autoencoder; see module docstring for modes and NaN policy."""

    name = "dense_autoencoder"

    def _init_nets(self, d: int, hidden: int, bottleneck: int) -> None:
        self.net_ = _AENet(d, hidden, bottleneck, self.dropout).to(self.device)

    def _modules(self) -> dict[str, nn.Module]:
        return {"net": self.net_}

    def _train(
        self, xt: torch.Tensor, mt: torch.Tensor,
        xv: torch.Tensor, mv: torch.Tensor,
    ) -> None:
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr)
        best, best_state, wait = math.inf, None, 0
        for _ in range(self.max_epochs):
            self.net_.train()
            opt.zero_grad()
            loss = _masked_mse(self.net_(xt), xt, mt)  # full batch: tiny data
            loss.backward()
            opt.step()
            self.net_.eval()
            with torch.no_grad():
                vloss = float(_masked_mse(self.net_(xv), xv, mv))
            if not math.isfinite(vloss):
                break  # diverged: keep the best snapshot so far
            if vloss < best - 1e-7:
                best, wait = vloss, 0
                best_state = copy.deepcopy(self.net_.state_dict())
            else:
                wait += 1
                if wait >= self.patience:
                    break
        if best_state is not None:
            self.net_.load_state_dict(best_state)
        self.net_.eval()

    def _cell_errors_t(self, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        return ((self.net_(x) - x) ** 2) * m
