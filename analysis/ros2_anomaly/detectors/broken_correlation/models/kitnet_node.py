"""
KitNET domain-informed: per-node micro-autoencoder ensemble in pure numpy.

Reference: Mirsky et al., "Kitsune: An Ensemble of Autoencoders for Online
Network Intrusion Detection" (KitNET), NDSS 2018. CPU-only, no torch.

Two stages, as in KitNET:
  1. Ensemble stage: one micro-autoencoder per feature subset. Subsets are
     the per-node metric groups from series_meta (domain clustering). Each
     micro-AE is d -> ceil(0.75*d) -> d (KitNET's beta), tanh hidden and
     linear output, trained full-batch by gradient descent.
  2. Vote stage: an output autoencoder (or, with output_mode="mahalanobis",
     a regularized Mahalanobis distance) over the vector of standardized
     per-node reconstruction RMSEs augmented with robust aggregates
     (max, mean, active-node count) so nodes without a dedicated micro-AE
     still influence the score.

Population-pooled scorer: a single micro-AE is also trained on the metric
vectors of ALL training (node, window) pairs, canonicalized into the shared
metric space (the 16 L1 metrics in production; here derived from
series_meta). It scores nodes that have no usable training data: the
benchmark's empirical fact is that the anomalous node exists only in the
test session, so a node that is born anomalous must still yield a high
score through this pooled path and the vote-stage aggregates.

Declared differences vs the original KitNET (design choices, not bugs):
  - per-node feature clustering from the domain instead of KitNET's
    correlation clustering, which is unstable with 60-150 training windows;
  - robust median/IQR scaling upstream (done by the harness) instead of
    KitNET's incremental min/max normalization, fragile with heavy tails;
  - offline multi-epoch full-batch training instead of single-pass online
    SGD (this pipeline has no line-rate constraint);
  - the training matrix is pre-filtered by the L1 statistical gate
    upstream (anti-poisoning), so training windows are clean by design.

NaN strategy: per node, training columns that are all-NaN or constant are
dropped ("dead"); remaining training NaNs are filled with the node's
per-feature training median, and the same medians fill NaNs at score time.
A window where a node has no finite value at all is "inactive": it
contributes z=0 to the vote vector, NaN in node_scores and 0 contributions.
Nodes with no usable training data at all are scored by the pooled micro-AE
in the canonical metric space (pooled medians fill their missing metrics).

Determinism: every random draw comes from np.random.default_rng seeded from
`seed` (default 0) plus a fixed stream index, so fits are reproducible.

Scores: higher = more anomalous. The final score is the vote-stage RMSE
(or distance) standardized on the training windows.

Unseen-series capability (`handles_unseen = True`, see models/base.py):
`score`/`contributions`/`node_scores` accept an optional `series_meta`
describing a matrix with the fit-time columns FIRST (fit order) followed
by columns of nodes unseen at fit time. Unseen-node columns are
canonicalized into the fit-time metric space and scored by the pooled
micro-AE; their standardized RMSE enters the vote stage through the
aggregates (max/mean/active count) and their residuals spread the score
over their own columns in `contributions`, so the injected node of the
phase5 benchmark is both visible and localizable.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.detectors.broken_correlation.models.maha_node import extra_node_groups
from ros2_anomaly.detectors.broken_correlation.models.registry import register

# Below this, a standard deviation is treated as degenerate and replaced by
# 1.0 (same spirit as RobustNormalizer's constant-series rule): a constant
# statistic must not blow z-scores up to 1e9.
_SD_FLOOR = 1e-6

# Fixed rng stream indices for the shared (non-per-node) autoencoders.
_POOLED_STREAM = 1_000_003
_OUTPUT_STREAM = 1_000_033


def _safe_sd(sd: float) -> float:
    return float(sd) if sd > _SD_FLOOR else 1.0


class _TinyAE:
    """d -> ceil(ratio*d) -> d autoencoder: tanh hidden, linear output.

    Trained full-batch by gradient descent on the mean squared
    reconstruction error (mean over samples and dimensions). The linear
    output head (instead of KitNET's sigmoid) matches the unbounded
    robust-z inputs produced by the upstream normalizer.
    """

    def __init__(self, d: int, ratio: float, rng: np.random.Generator) -> None:
        h = max(1, int(np.ceil(ratio * d)))
        lim1 = np.sqrt(6.0 / (d + h))
        lim2 = np.sqrt(6.0 / (h + d))
        self.W1 = rng.uniform(-lim1, lim1, size=(d, h))
        self.b1 = np.zeros(h)
        self.W2 = rng.uniform(-lim2, lim2, size=(h, d))
        self.b2 = np.zeros(d)

    def train(self, X: np.ndarray, epochs: int, lr: float) -> None:
        n, d = X.shape
        for _ in range(epochs):
            H = np.tanh(X @ self.W1 + self.b1)
            E = 2.0 * ((H @ self.W2 + self.b2) - X) / (n * d)
            dH = (E @ self.W2.T) * (1.0 - H * H)
            self.W2 -= lr * (H.T @ E)
            self.b2 -= lr * E.sum(axis=0)
            self.W1 -= lr * (X.T @ dH)
            self.b1 -= lr * dH.sum(axis=0)

    def residual(self, X: np.ndarray) -> np.ndarray:
        return (np.tanh(X @ self.W1 + self.b1) @ self.W2 + self.b2) - X

    def rmse(self, X: np.ndarray) -> np.ndarray:
        R = self.residual(X)
        return np.sqrt(np.mean(R * R, axis=1))

    def to_state(self) -> dict:
        return {
            "W1": self.W1.tolist(), "b1": self.b1.tolist(),
            "W2": self.W2.tolist(), "b2": self.b2.tolist(),
        }

    @classmethod
    def from_state(cls, state: dict) -> "_TinyAE":
        obj = cls.__new__(cls)
        obj.W1 = np.asarray(state["W1"], dtype=float)
        obj.b1 = np.asarray(state["b1"], dtype=float)
        obj.W2 = np.asarray(state["W2"], dtype=float)
        obj.b2 = np.asarray(state["b2"], dtype=float)
        return obj


@register("kitnet_node")
class KitNetNodeModel:
    """KitNET-style two-stage ensemble with per-node micro-AEs (see module
    docstring for the full design and NaN policy)."""

    name = "kitnet_node"
    handles_unseen = True  # capability contract, see models/base.py

    def __init__(
        self,
        hidden_ratio: float = 0.75,
        epochs: int = 200,
        lr: float = 0.05,
        seed: int = 0,
        output_mode: str = "ae",
        input_clip: float = 6.0,
        min_node_windows: int = 8,
    ) -> None:
        if output_mode not in ("ae", "mahalanobis"):
            raise ValueError(
                f"output_mode must be 'ae' or 'mahalanobis', got {output_mode!r}"
            )
        self.hidden_ratio = float(hidden_ratio)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.seed = int(seed)
        self.output_mode = output_mode
        self.input_clip = float(input_clip)
        self.min_node_windows = int(min_node_windows)
        self._fitted = False

    # ------------------------------------------------------------- fitting

    def fit(self, X: np.ndarray, series_meta: pd.DataFrame) -> None:
        X = np.asarray(X, dtype=float)
        self._n_features = int(X.shape[1])
        self._fit_index = [str(c) for c in series_meta.index]
        node_col = series_meta["node_name"].to_numpy()
        metric_col = series_meta["metric"].to_numpy()
        self._nodes = sorted(set(node_col.tolist()))
        self._metrics = sorted(set(metric_col.tolist()))
        m_ix = {m: j for j, m in enumerate(self._metrics)}
        self._col_metric = np.array([m_ix[m] for m in metric_col], dtype=int)
        self._node_cols = {
            nd: np.where(node_col == nd)[0] for nd in self._nodes
        }

        # --- ensemble stage: one micro-AE per node with usable train data ---
        self._trained: dict[str, dict] = {}
        for i, nd in enumerate(self._nodes):
            cols = self._node_cols[nd]
            sub = X[:, cols]
            finite = np.isfinite(sub)
            live_local = np.array([
                bool(finite[:, j].sum() >= 2)
                and float(np.nanmax(sub[:, j])) > float(np.nanmin(sub[:, j]))
                for j in range(sub.shape[1])
            ], dtype=bool)
            live = cols[live_local]
            if live.size == 0:
                continue  # no usable data: pooled-scorer path
            sub_live = X[:, live]
            active = np.isfinite(sub_live).any(axis=1)
            if int(active.sum()) < self.min_node_windows:
                continue  # too few windows for a dedicated AE: pooled path
            med = np.nanmedian(sub_live[active], axis=0)
            filled = np.clip(
                np.where(np.isfinite(sub_live), sub_live, med),
                -self.input_clip, self.input_clip,
            )[active]
            ae = _TinyAE(
                live.size, self.hidden_ratio,
                np.random.default_rng([self.seed, i]),
            )
            ae.train(filled, self.epochs, self.lr)
            r = ae.rmse(filled)
            self._trained[nd] = {
                "live": live, "medians": med, "ae": ae,
                "mu": float(r.mean()), "sd": _safe_sd(float(r.std())),
            }
        self._trained_order = [nd for nd in self._nodes if nd in self._trained]

        # --- population-pooled micro-AE in the canonical metric space ---
        M = len(self._metrics)
        pool_rows = []
        for nd in self._nodes:
            cols = self._node_cols[nd]
            vals = X[:, cols]
            active = np.isfinite(vals).any(axis=1)
            if not active.any():
                continue
            canon = np.full((int(active.sum()), M), np.nan)
            canon[:, self._col_metric[cols]] = vals[active]
            pool_rows.append(canon)
        if pool_rows:
            P = np.vstack(pool_rows)
            med = np.array([
                float(np.median(P[np.isfinite(P[:, j]), j]))
                if np.isfinite(P[:, j]).any() else 0.0
                for j in range(M)
            ])
            Pf = np.clip(
                np.where(np.isfinite(P), P, med),
                -self.input_clip, self.input_clip,
            )
            pae = _TinyAE(
                M, self.hidden_ratio,
                np.random.default_rng([self.seed, _POOLED_STREAM]),
            )
            pae.train(Pf, self.epochs, self.lr)
            r = pae.rmse(Pf)
            self._pooled = {
                "ae": pae, "medians": med,
                "mu": float(r.mean()), "sd": _safe_sd(float(r.std())),
            }
        else:
            self._pooled = None

        # --- vote stage on the standardized augmented score vector ---
        aug = self._augment_raw(self._node_pass(X))
        self._mu_a = aug.mean(axis=0)
        self._sd_a = np.array([_safe_sd(float(s)) for s in aug.std(axis=0)])
        A = self._standardize_aug(aug)
        if self.output_mode == "ae":
            oae = _TinyAE(
                A.shape[1], self.hidden_ratio,
                np.random.default_rng([self.seed, _OUTPUT_STREAM]),
            )
            oae.train(A, self.epochs, self.lr)
            v = oae.rmse(A)
            self._output = {"ae": oae}
        else:
            mean = A.mean(axis=0)
            if A.shape[0] > 1:
                C = np.atleast_2d(np.cov(A, rowvar=False))
            else:
                C = np.eye(A.shape[1])
            ridge = 1e-3 * float(np.trace(C)) / C.shape[0] + 1e-9
            prec = np.linalg.inv(C + ridge * np.eye(C.shape[0]))
            D = A - mean
            v = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", D, prec, D), 0.0))
            self._output = {"mean": mean, "prec": prec}
        self._mu_o = float(v.mean())
        self._sd_o = _safe_sd(float(v.std()))
        self._fitted = True

    # ------------------------------------------------------------- scoring

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("kitnet_node: fit() must be called before use")

    def _pooled_entry(
        self, X: np.ndarray, cols: np.ndarray, mix: np.ndarray, extra: bool = False
    ) -> dict:
        """Score one node's columns with the pooled micro-AE. `mix` maps each
        column onto its canonical metric index; `extra` marks nodes outside
        the fit-time population (unseen columns from series_meta)."""
        vals = X[:, cols]
        a = np.isfinite(vals).any(axis=1)
        canon = np.full((X.shape[0], len(self._metrics)), np.nan)
        canon[:, mix] = vals
        filled = np.clip(
            np.where(np.isfinite(canon), canon, self._pooled["medians"]),
            -self.input_clip, self.input_clip,
        )
        R = self._pooled["ae"].residual(filled)
        rmse = np.sqrt(np.mean(R * R, axis=1))
        z = (rmse - self._pooled["mu"]) / self._pooled["sd"]
        return {
            "z": np.where(a, z, 0.0), "active": a, "resid": np.abs(R),
            "cols": cols, "mix": mix, "extra": extra,
        }

    def _node_pass(self, X: np.ndarray, series_meta: pd.DataFrame | None = None) -> dict:
        """Per-node standardized RMSEs, activity masks and |residuals|.
        Columns beyond the fit-time ones (unseen nodes, described by
        `series_meta` per the models/base.py contract) go to the pooled AE."""
        X = np.asarray(X, dtype=float)
        extra = extra_node_groups(
            series_meta, self._n_features, X.shape[1], self._fit_index
        )
        n = X.shape[0]
        K = len(self._trained_order)
        Z = np.zeros((n, K))
        act = np.zeros((n, K), dtype=bool)
        resid: dict[str, np.ndarray] = {}
        for k, nd in enumerate(self._trained_order):
            t = self._trained[nd]
            sub = X[:, t["live"]]
            finite = np.isfinite(sub)
            a = finite.any(axis=1)
            filled = np.clip(
                np.where(finite, sub, t["medians"]),
                -self.input_clip, self.input_clip,
            )
            R = t["ae"].residual(filled)
            rmse = np.sqrt(np.mean(R * R, axis=1))
            Z[:, k] = np.where(a, (rmse - t["mu"]) / t["sd"], 0.0)
            act[:, k] = a
            resid[nd] = np.abs(R)
        unseen: dict[str, dict] = {}
        if self._pooled is not None:
            for nd in self._nodes:
                if nd in self._trained:
                    continue
                cols = self._node_cols[nd]
                unseen[nd] = self._pooled_entry(X, cols, self._col_metric[cols])
            metric_ix = {m: j for j, m in enumerate(self._metrics)}
            for nd in sorted(extra):
                cols = extra[nd]
                metrics = series_meta["metric"].astype(str).to_numpy()[cols]
                keep = np.asarray(
                    [j for j, m in enumerate(metrics) if m in metric_ix], dtype=int
                )
                if keep.size == 0:
                    continue  # node exports no metric known at fit time
                mix = np.asarray([metric_ix[m] for m in metrics[keep]], dtype=int)
                unseen[nd] = self._pooled_entry(X, cols[keep], mix, extra=True)
        return {
            "n": n, "n_cols": X.shape[1], "Z": Z, "act": act,
            "resid": resid, "unseen": unseen,
        }

    def _augment_raw(self, ctx: dict) -> np.ndarray:
        """[per-trained-node z | max | mean | active count] per window.
        Max/mean run over ALL nodes (a deviating unseen node moves them);
        the count covers the FIT-TIME population only: it captures node
        loss, and the mere birth of a new node must not shift every window."""
        parts_z = [ctx["Z"]]
        parts_a = [ctx["act"]]
        count_parts = [ctx["act"]]
        for nd in sorted(ctx["unseen"]):
            u = ctx["unseen"][nd]
            parts_z.append(u["z"][:, None])
            parts_a.append(u["active"][:, None])
            if not u.get("extra", False):
                count_parts.append(u["active"][:, None])
        Zall = np.hstack(parts_z)
        Aall = np.hstack(parts_a)
        n = ctx["n"]
        if Zall.shape[1] == 0:
            zmax = zmean = count = np.zeros(n)
        else:
            n_all = Aall.sum(axis=1).astype(float)
            has = n_all > 0
            zmax = np.where(has, np.where(Aall, Zall, -np.inf).max(axis=1), 0.0)
            zmean = np.where(Aall, Zall, 0.0).sum(axis=1) / np.maximum(n_all, 1.0)
            count = np.hstack(count_parts).sum(axis=1).astype(float)
        return np.column_stack([ctx["Z"], zmax, zmean, count])

    def _standardize_aug(self, aug: np.ndarray) -> np.ndarray:
        return np.clip(
            (aug - self._mu_a) / self._sd_a, -self.input_clip, self.input_clip
        )

    def _output_raw(self, A: np.ndarray) -> np.ndarray:
        if self.output_mode == "ae":
            return self._output["ae"].rmse(A)
        D = A - self._output["mean"]
        return np.sqrt(
            np.maximum(np.einsum("ij,jk,ik->i", D, self._output["prec"], D), 0.0)
        )

    def score(
        self, X: np.ndarray, series_meta: pd.DataFrame | None = None
    ) -> np.ndarray:
        self._check_fitted()
        A = self._standardize_aug(self._augment_raw(self._node_pass(X, series_meta)))
        return (self._output_raw(A) - self._mu_o) / self._sd_o

    def node_scores(
        self, X: np.ndarray, series_meta: pd.DataFrame | None = None
    ) -> pd.DataFrame:
        """Standardized per-node scores, (windows x node_name). Trained nodes
        use their micro-AE, unseen nodes (fit-time or from `series_meta`)
        the pooled AE; NaN where the node has no observed data in the
        window."""
        self._check_fitted()
        ctx = self._node_pass(X, series_meta)
        out: dict[str, np.ndarray] = {}
        for k, nd in enumerate(self._trained_order):
            out[nd] = np.where(ctx["act"][:, k], ctx["Z"][:, k], np.nan)
        for nd, u in ctx["unseen"].items():
            out[nd] = np.where(u["active"], u["z"], np.nan)
        for nd in self._nodes:  # pooled unavailable: node stays all-NaN
            out.setdefault(nd, np.full(ctx["n"], np.nan))
        cols = sorted(out)
        return pd.DataFrame({nd: out[nd] for nd in cols}, columns=cols)

    def contributions(
        self, X: np.ndarray, series_meta: pd.DataFrame | None = None
    ) -> np.ndarray | None:
        """Spread each node's clipped-at-zero standardized score over that
        node's features, weighted by the micro-AE (or pooled-AE) per-feature
        |residual|. Summing |contributions| per node recovers the node score,
        which is what the harness localization needs. Output width matches
        X, including any unseen columns."""
        self._check_fitted()
        ctx = self._node_pass(X, series_meta)
        C = np.zeros((ctx["n"], ctx["n_cols"]))
        for k, nd in enumerate(self._trained_order):
            t = self._trained[nd]
            w = ctx["resid"][nd]
            s = np.maximum(ctx["Z"][:, k], 0.0) * ctx["act"][:, k]
            C[:, t["live"]] = s[:, None] * self._norm_weights(w)
        for nd, u in ctx["unseen"].items():
            w = u["resid"][:, u["mix"]]
            s = np.maximum(u["z"], 0.0) * u["active"]
            C[:, u["cols"]] = s[:, None] * self._norm_weights(w)
        return C

    @staticmethod
    def _norm_weights(w: np.ndarray) -> np.ndarray:
        """Rows of |residuals| -> weights summing to 1 (uniform if all 0)."""
        tot = w.sum(axis=1, keepdims=True)
        out = w / np.where(tot > 0, tot, 1.0)
        out[tot[:, 0] == 0] = 1.0 / w.shape[1]
        return out

    # ------------------------------------------------------- serialization

    def save(self, path: Path) -> None:
        self._check_fitted()
        state = {
            "name": self.name,
            "config": {
                "hidden_ratio": self.hidden_ratio, "epochs": self.epochs,
                "lr": self.lr, "seed": self.seed,
                "output_mode": self.output_mode,
                "input_clip": self.input_clip,
                "min_node_windows": self.min_node_windows,
            },
            "n_features": self._n_features,
            "fit_index": self._fit_index,
            "nodes": self._nodes,
            "metrics": self._metrics,
            "col_metric": self._col_metric.tolist(),
            "node_cols": {nd: c.tolist() for nd, c in self._node_cols.items()},
            "trained_order": self._trained_order,
            "trained": {
                nd: {
                    "live": t["live"].tolist(),
                    "medians": t["medians"].tolist(),
                    "mu": t["mu"], "sd": t["sd"],
                    "ae": t["ae"].to_state(),
                }
                for nd, t in self._trained.items()
            },
            "pooled": None if self._pooled is None else {
                "medians": self._pooled["medians"].tolist(),
                "mu": self._pooled["mu"], "sd": self._pooled["sd"],
                "ae": self._pooled["ae"].to_state(),
            },
            "mu_a": self._mu_a.tolist(),
            "sd_a": self._sd_a.tolist(),
            "output": (
                {"ae": self._output["ae"].to_state()}
                if self.output_mode == "ae"
                else {
                    "mean": self._output["mean"].tolist(),
                    "prec": self._output["prec"].tolist(),
                }
            ),
            "mu_o": self._mu_o,
            "sd_o": self._sd_o,
        }
        Path(path).write_text(json.dumps(state))

    def load(self, path: Path) -> None:
        state = json.loads(Path(path).read_text())
        cfg = state["config"]
        self.hidden_ratio = float(cfg["hidden_ratio"])
        self.epochs = int(cfg["epochs"])
        self.lr = float(cfg["lr"])
        self.seed = int(cfg["seed"])
        self.output_mode = str(cfg["output_mode"])
        self.input_clip = float(cfg["input_clip"])
        self.min_node_windows = int(cfg["min_node_windows"])
        self._n_features = int(state["n_features"])
        self._fit_index = [str(c) for c in state.get("fit_index", [])]
        self._nodes = list(state["nodes"])
        self._metrics = list(state["metrics"])
        self._col_metric = np.asarray(state["col_metric"], dtype=int)
        self._node_cols = {
            nd: np.asarray(c, dtype=int) for nd, c in state["node_cols"].items()
        }
        self._trained_order = list(state["trained_order"])
        self._trained = {
            nd: {
                "live": np.asarray(t["live"], dtype=int),
                "medians": np.asarray(t["medians"], dtype=float),
                "mu": float(t["mu"]), "sd": float(t["sd"]),
                "ae": _TinyAE.from_state(t["ae"]),
            }
            for nd, t in state["trained"].items()
        }
        p = state["pooled"]
        self._pooled = None if p is None else {
            "medians": np.asarray(p["medians"], dtype=float),
            "mu": float(p["mu"]), "sd": float(p["sd"]),
            "ae": _TinyAE.from_state(p["ae"]),
        }
        self._mu_a = np.asarray(state["mu_a"], dtype=float)
        self._sd_a = np.asarray(state["sd_a"], dtype=float)
        if self.output_mode == "ae":
            self._output = {"ae": _TinyAE.from_state(state["output"]["ae"])}
        else:
            self._output = {
                "mean": np.asarray(state["output"]["mean"], dtype=float),
                "prec": np.asarray(state["output"]["prec"], dtype=float),
            }
        self._mu_o = float(state["mu_o"])
        self._sd_o = float(state["sd_o"])
        self._fitted = True
