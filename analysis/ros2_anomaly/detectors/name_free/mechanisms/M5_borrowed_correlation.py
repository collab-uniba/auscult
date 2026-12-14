#!/usr/bin/env python3
"""M5. Borrowing ONLY the correlation from the nodes of the current machine.

Design and prediction are in the design note of the mechanism. Read that note before this file: the prediction is a preregistration and this code must not be run in full mode by whoever has to write it.

The mechanism in one line: mean and standard deviation stay those of the node and are never touched; only the CORRELATION MATRIX is borrowed, as the mean over the nodes of the current machine EXCLUDING the node itself, with the shrinkage weight computed in closed form from the data of the node.

Why there is no peer selection (ban 2 of the mandate): the behaviour fingerprint of `gate_impronta.impronta` imputes the missing cells with `np.where(np.isfinite(F), F, 0.0)` BEFORE standardisation across the nodes, so every node missing a metric receives the same fixed value on that coordinate. With 42.4% of the cells (node, metric) all NaN that fingerprint IS partly the missingness vector, which the mandate forbids. M5 does not use it.

Two objects in a single file:

  1. `MahaBorrowedCorr`, registered model `maha_borrowed_corr`, compliant with the protocol of `ros2_l2_detector.models.base`. Copied into `models/` it registers itself (`models/__init__.py` imports the siblings with pkgutil), so VUS-PR, event F1, FPR and latency are computed by the existing runner with the existing meter. NONE of those is recomputed here.
  2. A standalone meter of the five internal conditions and of the comparison between six arms, which produces NO operating point.

Modes:
  python -m ros2_anomaly.detectors.name_free.mechanisms.M5_borrowed_correlation --synthetic-trial
      checks on synthetic data: closed-form lambda, machine target, semidefiniteness, permutation invariance. No real data.
  python -m ros2_anomaly.detectors.name_free.mechanisms.M5_borrowed_correlation --trial-rename <dataset_dir>
      renaming invariance BIT FOR BIT on a real run. It prints only the equality verdict: no outcome column, so as not to contaminate the preregistration.
  python -m ros2_anomaly.detectors.name_free.mechanisms.M5_borrowed_correlation --measure <dataset_dir>
      full measurement. To be run ONLY after the prediction is written.
"""
from __future__ import annotations

import io
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from ros2_anomaly.compat import load_pickle
from ros2_anomaly.config import NAME_FREE_DIR
from ros2_anomaly.orchestration.launch import perimeter_names as PN

# --- declared constants, none is searched on a grid --------------------------

EPS = 1e-12
SD_FLOOR = 1e-6
STD_FLOOR = 1e-6
TARGET = "/move_group"

MIN_W = 20                 # minimum windows for a node's own model
ROW_OBS_FRAC = 0.7         # like maha_node: row usable if 70% observed
MIN_LIVE_COLUMNS = 5
MIN_SUPPORT = 45           # judgeability filter declared in meta.json
EMBARGO = 30               # windows per side at every boundary, by contract
SEEDS = (0, 1, 7, 42, 101, 555, 2024, 8888)
N_CUT_BLOCKS = 6           # contiguous blocks the seed assigns to A or B

# The six sealed boots: confirmation, out of training, validation
# and calibration. The perimeter says which they are for (machine, block): PN.is_sealed(run, dataset)
# (on C1-C3: 128 and 129 in simulation, 149 150 163 166 on the robot).

# Thresholds of the internal conditions, fixed BEFORE any outcome measurement.
C2_BAND = (0.50, 1.50)       # d2/p on unseen clean data
C2_BAND_SEEDS_MAX = 0.30      # maximum width across the eight seeds
C3_BAND = (0.10, 0.90)       # median lambda: outside = degenerate cell
C5_EIGEN_ALARM = -0.05        # below: declared target reconstructed

ARMS = (
    "own_raw",      # sample correlation of the node, bare
    "own_LW",          # Ledoit-Wolf on the node, on standardised data
    "M5",                  # borrowing of the correlation, closed-form lambda
    "pool_corr",           # lambda = 1: the machine target only
    "canonical",            # RAW rows stacked, that is the published bar
    "canonical_std",        # rows standardised inside the node: the repair
)

METRICS = [
    "cb_count", "cb_mean_us", "cb_std_us", "cb_min_us", "cb_max_us", "cb_p95_us",
    "cb_p99_us", "pub_count", "take_count", "take_lat_mean_us", "take_lat_p95_us",
    "take_lat_max_us", "cb_cpu_time_us", "cpu_pct_mean", "cpu_pct_max", "rss_mb_mean",
    "rss_mb_max", "vms_mb_mean", "num_threads_mean", "io_write_kbs", "vol_ctx_per_s",
    "invol_ctx_per_s", "majflt_per_s", "minflt_per_s",
    "r_pub_cb", "r_cpu_cb", "r_p95_mean", "r_std_mean", "r_max_p95", "r_ictx_vctx",
    "d30_rss_mb_mean", "d30_cpu_pct_mean", "d30_num_threads_mean",
    "d30_vol_ctx_per_s", "d30_invol_ctx_per_s",
]
N_METRICS = len(METRICS)


# --- numerical helpers -------------------------------------------------------

def corr_from_cov(C: np.ndarray) -> np.ndarray:
    """Correlation from a covariance, with the diagonal forced to 1."""
    s = np.sqrt(np.maximum(np.diag(C), EPS))
    R = C / np.outer(s, s)
    np.fill_diagonal(R, 1.0)
    return np.where(np.isfinite(R), R, 0.0)


def fill_median(A: np.ndarray) -> np.ndarray:
    """Imputes the NaN with the column median; all-NaN column -> 0."""
    B = A.copy()
    for j in range(B.shape[1]):
        v = B[:, j]
        m = v[~np.isnan(v)]
        B[np.isnan(v), j] = float(np.median(m)) if m.size else 0.0
    return B


def live_columns(A: np.ndarray) -> np.ndarray:
    """Columns that carry information: not all NaN, not constant at zero."""
    keep = []
    for j in range(A.shape[1]):
        v = A[:, j]
        v = v[~np.isnan(v)]
        if v.size and float(np.max(np.abs(v))) > EPS:
            keep.append(j)
    return np.asarray(keep, dtype=int)


def lw_corr(Z: np.ndarray) -> np.ndarray:
    """Ledoit-Wolf on already standardised data: scale invariant."""
    try:
        return corr_from_cov(LedoitWolf(assume_centered=False).fit(Z).covariance_)
    except Exception:
        return corr_from_cov(np.atleast_2d(np.cov(Z, rowvar=False)))


def precision(R: np.ndarray) -> np.ndarray | None:
    """pinv and not Cholesky: the sister sheet measured the arms with pinv and
    changing the inversion would change the numbers for a reason that is not the
    mechanism. The conditioning is reported separately."""
    try:
        return np.linalg.pinv(R)
    except np.linalg.LinAlgError:
        return None


def d2_mahalanobis(X: np.ndarray, mu: np.ndarray, sd: np.ndarray, P: np.ndarray) -> np.ndarray:
    Z = (X - mu) / sd
    return np.maximum(np.einsum("ij,jk,ik->i", Z, P, Z), 0.0)


def auc_mann_whitney(pos: np.ndarray, neg: np.ndarray) -> float:
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    n1, n0 = len(pos), len(neg)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


# --- the heart: closed-form lambda -------------------------------------------

def closed_form_lambda(Z: np.ndarray, R_own: np.ndarray, T: np.ndarray) -> tuple[float, float, float]:
    """Weight on the target, computed and not chosen.

        lambda = sum_{i<j} EstVar(r_ij) / sum_{i<j} (r_ij - t_ij)^2

    with EstVar(r_ij) = n/(n-1)^3 * sum_k (z_ki z_kj - mean_k)^2.

    Numerator: how much OUR estimate oscillates. Denominator: how much the target IS different. The weight rises by itself where the windows are few and falls by itself where the node is really particular, and there is nothing to tune, so nothing to tune badly.

    The case with identity target is the analytic estimate of Schaefer and Strimmer, SAGMB 4(1) art. 32, 2005, DOI 10.2202/1544-6115.1175; the extension to a generic target is the standard Ledoit-Wolf argument. I opened NEITHER of the two: the formula is written from memory and verified only numerically in `_lambda_check`. PDF request before the .bib.

    Returns (lambda, numerator, denominator).
    """
    n, p = Z.shape
    if n < 4 or p < 2:
        return 1.0, float("nan"), float("nan")
    off = ~np.eye(p, dtype=bool)
    # W[k, i, j] = z_ki * z_kj, without materialising the n x p x p cube.
    num = 0.0
    for i in range(p):
        Wi = Z * Z[:, i : i + 1]              # (n, p): z_ki * z_kj for each j
        med = Wi.mean(axis=0)
        var = (n / (n - 1.0) ** 3) * ((Wi - med) ** 2).sum(axis=0)
        var[i] = 0.0                          # the diagonal does not enter
        num += float(var.sum())
    num *= 0.5                                # i<j, not i!=j
    den = 0.5 * float(((R_own - T) ** 2)[off].sum())
    if not np.isfinite(num) or not np.isfinite(den) or den <= EPS:
        # target indistinguishable from the own estimate: taking it does no harm
        return 1.0, num, den
    return float(np.clip(num / den, 0.0, 1.0)), num, den


# --- the machine target, with the canonical order ----------------------------

def canonical_key(n_win: int, R: np.ndarray, M: np.ndarray) -> tuple:
    """Sorting key that does NOT contain the node name.

    Floating-point addition is not associative: if the accumulation order depends on the name, renaming the nodes changes the last bit and condition C4 (bit-for-bit invariance) fails. The key uses only data. Two nodes with identical key have identical matrices, so the order between them changes no bit.
    """
    iu = np.triu_indices(R.shape[0], k=1)
    return (int(n_win), int(M.sum()), tuple(R[iu].tolist()), tuple(M[iu].astype(np.int8).tolist()))


def total_sum(contributions: list[tuple[tuple, np.ndarray, np.ndarray, float]]):
    """Weighted sum of the per-node correlations, in canonical order.

    `contributions` are (key, R35, M35, weight). Returns (S_tot, N_tot).

    DEFECT FOUND AND REPAIRED ON 17 OCTOBER, running on the real data. The dimension was written by hand as `N_METRICS`, that is 35, the length of the `METRICS` list of this file. The STANDALONE METER always reads those 35 columns and the defect did not show; the REGISTERED MODEL receives from the runner only the metrics of the allowlist, which on the robot are 25 (27 declared minus `cb_cpu_share` and `io_read_kbs`, missing in the data), and builds R35/M35 at 25 x 25. Measured result: `ValueError: operands could not be broadcast together with shapes (35,35) (25,25) (35,35)` on 57 runs out of 57, that is the arm did not run at all. The synthetic check `_model_check` did not catch it because it draws the metrics FROM the list of the 35 over 30 nodes, so the union covers all 35 and the case nm < 35 was never exercised. The dimension now comes from the contributions. At nm = 35 the result is identical bit for bit: same zeros, same order.
    """
    nm = int(contributions[0][1].shape[0]) if contributions else N_METRICS
    S = np.zeros((nm, nm))
    N = np.zeros((nm, nm))
    for _, R, M, w in sorted(contributions, key=lambda t: t[0]):
        S += w * np.where(M, R, 0.0)
        N += w * M
    return S, N


def excluded_target(S: np.ndarray, N: np.ndarray, R_q: np.ndarray, M_q: np.ndarray,
                    w_q: float, alive: np.ndarray) -> tuple[np.ndarray, float, bool]:
    """Machine target for node q, EXCLUDING q, on its live columns.

    By subtraction from the total sum and not with a second sum: a second sum over 150 different sets would reintroduce 150 accumulation orders and C4 would go back to depending on the names.

    Returns (T, minimum eigenvalue before the projection, projection active).
    """
    S_ex = S - w_q * np.where(M_q, R_q, 0.0)
    N_ex = N - w_q * M_q
    sub_S = S_ex[np.ix_(alive, alive)]
    sub_N = N_ex[np.ix_(alive, alive)]
    T = np.where(sub_N > EPS, sub_S / np.where(sub_N > EPS, sub_N, 1.0), 0.0)
    np.fill_diagonal(T, 1.0)
    # C5: the cell-by-cell mean with different denominators is not guaranteed
    # positive semidefinite, because different pairs are averaged over different sets of
    # nodes (42.4% of the node-metric cells are all NaN).
    val, vec = np.linalg.eigh(T)
    amin = float(val.min())
    active = bool(amin < 0.0)
    if active:
        T = (vec * np.clip(val, 0.0, None)) @ vec.T
        d = np.sqrt(np.maximum(np.diag(T), EPS))
        T = T / np.outer(d, d)
        np.fill_diagonal(T, 1.0)
    return T, amin, active


# --- the registered model ----------------------------------------------------

try:  # pragma: no cover - depends on where the file lives
    from ros2_anomaly.detectors.broken_correlation.models.registry import register
except Exception:  # run from outside the package: no registry
    def register(_name):  # type: ignore[misc]
        def deco(cls):
            return cls
        return deco


@register("maha_borrowed_corr")
class MahaBorrowedCorr:
    """Per-node Mahalanobis with only the CORRELATION borrowed.

    The only difference from `maha_node`: the correlation of the node is replaced by `lambda * T + (1 - lambda) * R_own`, with `T` the mean over the nodes of the current machine excluding the node itself and `lambda` in closed form. `mu` and `sd` stay those of the node and never go through a function of the pool: condition C1 checks it by recomputing them.

    `handles_unseen = False`, and I declare it: for a node born at test time there is no own centre, and M5 does not lend the centre by construction. The bar to beat, 0.6673, is measured on the honest arm `--without-unseen`, so the comparison does not suffer from it; the family of the new injected node stays out of M5, and it is a declared limit.

    The instance attribute names (`_nodes`, `_groups`, `_metric_col`, `_metric_index`, `_models`, `_diagnostics`) are the keys of the pickled `__dict__` written by `save`: they stay as they are so that saved models remain loadable.
    """

    name = "maha_borrowed_corr"
    handles_unseen = False

    def __init__(self, min_windows: int = MIN_W, row_obs_frac: float = ROW_OBS_FRAC,
                 aggregator: str = "max", topk: int = 3) -> None:
        if aggregator not in ("max", "mean", "topk_mean"):
            raise ValueError(f"unknown aggregator: {aggregator}")
        self.min_windows = int(min_windows)
        self.row_obs_frac = float(row_obs_frac)
        self.aggregator = aggregator
        self.topk = int(topk)
        self._n_features: int | None = None
        self._nodes: list[str] = []
        self._groups: dict[str, np.ndarray] = {}
        self._metric_col: np.ndarray | None = None
        self._metric_index: dict[str, int] = {}
        self._models: dict[str, dict] = {}
        self._diagnostics: dict[str, dict] = {}

    # -- training -------------------------------------------------------------

    def fit(self, X: np.ndarray, series_meta: pd.DataFrame) -> None:
        X = np.asarray(X, dtype=float)
        self._n_features = int(X.shape[1])
        pos = pd.Series(np.arange(len(series_meta)), index=series_meta.index)
        self._groups = {
            str(node): pos.loc[m.index].to_numpy(dtype=int)
            for node, m in series_meta.groupby("node_name", sort=True)
        }
        self._nodes = sorted(self._groups)
        self._metric_col = series_meta["metric"].astype(str).to_numpy()
        self._metric_index = {
            m: j for j, m in enumerate(sorted(series_meta["metric"].astype(str).unique()))
        }
        nm = len(self._metric_index)

        # step 1: own statistics of every node, no borrowing
        raw: dict[str, dict] = {}
        contributions = []
        for node in self._nodes:
            r = self._fit_node(X, self._groups[node])
            if r is None:
                continue
            raw[node] = r
            R35 = np.zeros((nm, nm))
            M35 = np.zeros((nm, nm), dtype=bool)
            idx = r["idx_metric"]
            R35[np.ix_(idx, idx)] = r["R_own"]
            M35[np.ix_(idx, idx)] = True
            contributions.append((canonical_key(r["n"], R35, M35), R35, M35, float(r["n"])))
            r["R35"], r["M35"] = R35, M35

        if not raw:
            self._models = {}
            return

        # step 2: machine target, sum in canonical order
        S, N = total_sum(contributions)

        # step 3: shrinkage per node, excluding itself
        self._models = {}
        for node, r in raw.items():
            idx = r["idx_metric"]
            T, amin, projected = excluded_target(
                S, N, r["R35"], r["M35"], float(r["n"]), idx
            )
            lam, num, den = closed_form_lambda(r["Z"], r["R_own"], T)
            R_star = lam * T + (1.0 - lam) * r["R_own"]
            np.fill_diagonal(R_star, 1.0)
            P = precision(R_star)
            if P is None:
                continue
            d = np.sqrt(d2_mahalanobis(r["X_ref"], r["mu"], r["sd"], P))
            self._models[node] = {
                "cols": r["cols"], "mu": r["mu"], "sd": r["sd"], "medians": r["medians"],
                "P": P, "d_mean": float(np.mean(d)),
                "d_std": float(max(np.std(d), STD_FLOOR)),
            }
            self._diagnostics[node] = {
                "lambda": lam, "num": num, "den": den, "n": r["n"], "p": int(len(r["cols"])),
                "C5_eigval_min_pre": amin, "C5_active_projection": int(projected),
                "cond_R_star": float(np.linalg.cond(R_star)),
                # C1: independent recomputation of mu and sd from the rows of the node
                "C1_centre_bias": float(
                    np.max(np.abs(r["X_ref"].mean(axis=0) - r["mu"]) / r["sd"])
                ),
                "C1_scale_bias": float(
                    np.max(np.abs(r["X_ref"].std(axis=0, ddof=1) / r["sd"] - 1.0))
                ),
            }

    def _fit_node(self, X: np.ndarray, all_cols: np.ndarray) -> dict | None:
        """OWN statistics of a node. No data of other nodes enters here."""
        alive = live_columns(X[:, all_cols])
        if alive.size < MIN_LIVE_COLUMNS:
            return None
        cols = all_cols[alive]
        # Order of the columns INSIDE the node by canonical metric index and
        # not by series key. Without this line C4 fails: the series key
        # is "<node>::<metric>", so renaming the nodes reorders the
        # columns inside the node, and all the reductions that follow (cov, pinv,
        # einsum, the sum of closed_form_lambda) change the last bits.
        # MEASURED: without it, the window score moves by 1.3e-13
        # after a renaming. The name of the metric is not the name of a node:
        # it is our fixed vocabulary, the same on every machine.
        metric_idx = np.asarray(
            [self._metric_index[str(self._metric_col[c])] for c in cols], dtype=int
        )
        if len(set(metric_idx.tolist())) != len(metric_idx):
            raise ValueError(
                "a node exports the same metric twice: the canonical order "
                "inside the node is not defined and C4 would not be provable"
            )
        reorder = np.argsort(metric_idx, kind="stable")
        cols, metric_idx = cols[reorder], metric_idx[reorder]
        block = X[:, cols]
        rows = (~np.isnan(block)).mean(axis=1) >= self.row_obs_frac
        if int(rows.sum()) < self.min_windows:
            return None
        med = np.zeros(len(cols))
        for j in range(len(cols)):
            v = block[rows, j]
            v = v[~np.isnan(v)]
            med[j] = float(np.median(v)) if v.size else 0.0
        Xr = np.where(np.isnan(block[rows]), med, block[rows])
        mu = Xr.mean(axis=0)
        sd = np.maximum(Xr.std(axis=0, ddof=1), SD_FLOOR)
        Z = (Xr - mu) / sd
        R = corr_from_cov(np.atleast_2d(np.cov(Z, rowvar=False)))
        return {
            "cols": cols, "mu": mu, "sd": sd, "medians": med, "Z": Z, "X_ref": Xr,
            "R_own": R, "n": int(Xr.shape[0]), "idx_metric": metric_idx,
        }

    # -- score ----------------------------------------------------------------

    def _evaluate(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[str]]:
        if self._n_features is None:
            raise RuntimeError(f"{self.name}: fit() before score()")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self._n_features:
            raise ValueError(f"expected matrix (n, {self._n_features}), received {X.shape}")
        z = np.full((X.shape[0], len(self._nodes)), np.nan)
        contrib = np.zeros_like(X)
        for k, node in enumerate(self._nodes):
            m = self._models.get(node)
            if m is None:
                continue
            block = X[:, m["cols"]]
            active = ~np.isnan(block).all(axis=1)
            if not active.any():
                continue
            full = np.where(np.isnan(block), m["medians"], block)
            Zt = (full - m["mu"]) / m["sd"]
            px = Zt @ m["P"]
            d2 = np.maximum(np.einsum("ij,ij->i", Zt, px), 0.0)
            zk = (np.sqrt(d2) - m["d_mean"]) / m["d_std"]
            z[active, k] = zk[active]
            scale = np.clip(zk, 0.0, None) / np.maximum(d2, EPS)
            terms = Zt * px * scale[:, None]
            contrib[np.ix_(np.where(active)[0], m["cols"])] = terms[active]
        return z, contrib, list(self._nodes)

    def _aggregate(self, z: np.ndarray) -> np.ndarray:
        out = np.zeros(z.shape[0])
        for i in range(z.shape[0]):
            row = z[i][~np.isnan(z[i])]
            if row.size == 0:
                continue
            if self.aggregator == "max":
                out[i] = float(row.max())       # comparison, no sum
                continue
            # The sum is in order of VALUE and not of node: floating-point
            # addition is not associative, and the order of the nodes depends
            # on the names. Without the sort, `mean` and `topk_mean` would not pass C4.
            row = np.sort(row)
            if self.aggregator == "mean":
                out[i] = float(row.mean())
            else:
                out[i] = float(row[-min(self.topk, row.size):].mean())
        return out

    def score(self, X: np.ndarray, series_meta: pd.DataFrame | None = None) -> np.ndarray:
        z, _, _ = self._evaluate(X)
        return self._aggregate(z)

    def node_scores(self, X: np.ndarray, series_meta: pd.DataFrame | None = None) -> pd.DataFrame:
        z, _, nodes = self._evaluate(X)
        return pd.DataFrame(z, columns=nodes)

    def contributions(self, X: np.ndarray, series_meta: pd.DataFrame | None = None):
        _, c, _ = self._evaluate(X)
        return c

    # -- internal conditions --------------------------------------------------

    def conditions(self) -> dict:
        """C1, C3, C5 from the internal state. C2 and C4 need held-out
        data and a renaming, and live in the meter."""
        if not self._diagnostics:
            return {"C1_ok": 0, "C3_ok": 0, "C5_ok": 0, "reason": "no model"}
        lam = np.array([d["lambda"] for d in self._diagnostics.values()])
        broken_correlation = max(d["C1_centre_bias"] for d in self._diagnostics.values())
        bs = max(d["C1_scale_bias"] for d in self._diagnostics.values())
        amin = min(d["C5_eigval_min_pre"] for d in self._diagnostics.values())
        med = float(np.median(lam))
        side = "degenerate_towards_pool" if med > C3_BAND[1] else (
            "degenerate_towards_mahalanobis_node_ledoit_wolf" if med < C3_BAND[0] else "in_band"
        )
        return {
            "C1_centre_bias": broken_correlation, "C1_scale_bias": bs,
            # C1 is exact zero, not a tolerance: mu and sd are never
            # reassigned from data of other nodes.
            "C1_ok": int(broken_correlation == 0.0 and bs == 0.0),
            "C3_median_lambda": med,
            "C3_lambda_q05": float(np.quantile(lam, 0.05)),
            "C3_lambda_q95": float(np.quantile(lam, 0.95)),
            "C3_ok": int(C3_BAND[0] <= med <= C3_BAND[1]),
            "C3_side": side,
            "C5_eigval_min_pre": amin,
            "C5_active_projection": int(
                any(d["C5_active_projection"] for d in self._diagnostics.values())
            ),
            "C5_ok": 1,
            "C5_reconstructed_target": int(amin < C5_EIGEN_ALARM),
            "n_nodes_with_model": len(self._models),
        }

    # -- persistence ----------------------------------------------------------

    def save(self, path: Path) -> None:
        Path(path).write_bytes(pickle.dumps(self.__dict__))

    def load(self, path: Path) -> None:
        self.__dict__.update(load_pickle(io.BytesIO(Path(path).read_bytes())))


# --- standalone meter --------------------------------------------------------

def read_session(sess: Path) -> pd.DataFrame:
    pieces = [
        pd.read_csv(c, usecols=["window_id", "node_name"] + METRICS, low_memory=False)
        for c in sorted(sess.glob("aggregated_*.csv"))
    ]
    return pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()


def two_half_split(wid: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Two halves of the clean reference, with EMBARGO windows per side at every
    boundary. The seed assigns the contiguous blocks, the embargo is not touched.

    Returns (mask A, mask B) over the sorted windows.
    """
    n = len(wid)
    edges = np.linspace(0, n, N_CUT_BLOCKS + 1).astype(int)
    rng = np.random.default_rng(seed)
    labels = np.array([0, 1] * (N_CUT_BLOCKS // 2))
    rng.shuffle(labels)
    assign = np.empty(n, dtype=int)
    for b in range(N_CUT_BLOCKS):
        assign[edges[b]:edges[b + 1]] = labels[b]
    keep = np.ones(n, dtype=bool)
    for b in range(1, N_CUT_BLOCKS):
        if labels[b] != labels[b - 1]:
            i = edges[b]
            keep[max(0, i - EMBARGO):min(n, i + EMBARGO)] = False
    return (assign == 0) & keep, (assign == 1) & keep


def node_statistics(A: np.ndarray) -> dict | None:
    """mu, sd, Z, own correlation of a node, from its rows only."""
    alive = live_columns(A)
    if alive.size < MIN_LIVE_COLUMNS:
        return None
    sel = (~np.isnan(A[:, alive])).mean(axis=1) >= ROW_OBS_FRAC
    if int(sel.sum()) < MIN_W:
        return None
    X = fill_median(A[:, alive])[sel]
    mu = X.mean(axis=0)
    sd = np.maximum(X.std(axis=0, ddof=1), SD_FLOOR)
    Z = (X - mu) / sd
    R = corr_from_cov(np.atleast_2d(np.cov(Z, rowvar=False)))
    R35 = np.zeros((N_METRICS, N_METRICS))
    M35 = np.zeros((N_METRICS, N_METRICS), dtype=bool)
    R35[np.ix_(alive, alive)] = R
    M35[np.ix_(alive, alive)] = True
    return {"alive": alive, "mu": mu, "sd": sd, "Z": Z, "X": X, "R": R,
            "R35": R35, "M35": M35, "n": int(X.shape[0])}


def matrices_per_arm(ref: dict[str, dict], S: np.ndarray, N: np.ndarray) -> dict[str, dict]:
    """For every node and every arm the correlation to use, plus the
    diagnostics of C3 and C5. `canonical` and `canonical_std` are outside: they are
    a single model and are built only once."""
    out: dict[str, dict] = {}
    for name, r in ref.items():
        T, amin, projected = excluded_target(
            S, N, r["R35"], r["M35"], float(r["n"]), r["alive"]
        )
        lam, _, _ = closed_form_lambda(r["Z"], r["R"], T)
        R_lw = lw_corr(r["Z"])
        R_m5 = lam * T + (1.0 - lam) * r["R"]
        np.fill_diagonal(R_m5, 1.0)
        out[name] = {
            "own_raw": r["R"], "own_LW": R_lw, "M5": R_m5, "pool_corr": T,
            "lambda": lam, "C5_eigval_min_pre": amin,
            "C5_active_projection": int(projected),
        }
    return out


def single_model(dpre: pd.DataFrame, standardise_within_node: bool):
    """The model without names. With `standardise_within_node = False` it is
    `maha_node._fit_pooled` to the letter, that is the published bar: RAW rows
    stacked. With True it is the three-line repair of paragraph
    4.6 of the sheet. Returns (mu, sd, P, alive) or None."""
    blocks = []
    for _, sub in dpre.groupby("node_name", sort=True):
        A = sub.sort_values("window_id")[METRICS].to_numpy(dtype=float)
        keep = ~np.isnan(A).all(axis=1)
        if not keep.any():
            continue
        B = A[keep]
        if standardise_within_node:
            med = np.nanmedian(B, axis=0)
            B = np.where(np.isnan(B), np.where(np.isfinite(med), med, 0.0), B)
            m = B.mean(axis=0)
            s = np.maximum(np.nanstd(B, axis=0, ddof=1), SD_FLOOR)
            B = (B - m) / s
        blocks.append(B)
    if not blocks:
        return None
    S = np.vstack(blocks)
    med = np.nanmedian(S, axis=0)
    S = np.where(np.isnan(S), np.where(np.isfinite(med), med, 0.0), S)
    alive = np.where(S.std(axis=0) > 1e-9)[0]
    if alive.size < MIN_LIVE_COLUMNS:
        return None
    mu = S[:, alive].mean(axis=0)
    sd = np.maximum(S[:, alive].std(axis=0, ddof=1), SD_FLOOR)
    P = precision(lw_corr((S[:, alive] - mu) / sd))
    return None if P is None else (mu, sd, P, alive, standardise_within_node)


def run_scores(ds: Path, meta_file: Path, seeds=SEEDS, only_structure=False) -> dict | None:
    """One P0 run. With `only_structure` it computes and returns only what
    the renaming check needs: no outcome column."""
    meta = json.loads(meta_file.read_text())
    pre, test = ds / meta["baseline_session"], ds / meta["input_session"]
    if not pre.is_dir() or not test.is_dir():
        return None
    interval = (meta.get("anomaly") or {}).get("time_range_seconds")
    if not interval:
        return None
    a_s, b_s = (float(x) for x in str(interval).split("-", 1))
    wa, wb = int(a_s // 10.0), int(b_s // 10.0)

    dpre, dtest = read_session(pre), read_session(test)
    if dpre.empty or dtest.empty:
        return None

    support = {n: int(len(s)) for n, s in dpre.groupby("node_name")}
    ref: dict[str, dict] = {}
    for name, sub in dpre.groupby("node_name", sort=True):
        r = node_statistics(sub.sort_values("window_id")[METRICS].to_numpy(dtype=float))
        if r is not None:
            ref[name] = r
    if len(ref) < 20:
        return None

    contributions = [
        (canonical_key(r["n"], r["R35"], r["M35"]), r["R35"], r["M35"], float(r["n"]))
        for r in ref.values()
    ]
    S, N = total_sum(contributions)
    mat = matrices_per_arm(ref, S, N)

    if only_structure:
        # Only the matrix the renaming check compares bit for bit.
        return {"nodes": sorted(ref), "M5": {n: mat[n]["M5"] for n in ref},
                "pool": {n: mat[n]["pool_corr"] for n in ref},
                "alive": {n: ref[n]["alive"] for n in ref}}

    single = {
        "canonical": single_model(dpre, False),
        "canonical_std": single_model(dpre, True),
    }

    points: dict[str, dict] = {b: {} for b in ARMS}
    diag = {"lambda": [], "C5_eigval_min_pre": [], "C5_active_projection": 0,
            "C1_centre_bias": 0.0, "C1_scale_bias": 0.0}
    cal: dict[str, list] = {b: [] for b in ARMS if b not in ("canonical", "canonical_std")}
    cal_p, cal_n = [], []
    failed_cells, reasons = 0, []

    for name, r in ref.items():
        diag["lambda"].append(mat[name]["lambda"])
        diag["C5_eigval_min_pre"].append(mat[name]["C5_eigval_min_pre"])
        diag["C5_active_projection"] += mat[name]["C5_active_projection"]
        # C1: independent recomputation. Exact zero or the cell has failed.
        diag["C1_centre_bias"] = max(
            diag["C1_centre_bias"],
            float(np.max(np.abs(r["X"].mean(axis=0) - r["mu"]) / r["sd"])),
        )
        diag["C1_scale_bias"] = max(
            diag["C1_scale_bias"],
            float(np.max(np.abs(r["X"].std(axis=0, ddof=1) / r["sd"] - 1.0))),
        )

        sub_t = dtest[dtest["node_name"] == name].sort_values("window_id")
        if sub_t.empty:
            continue
        At_all = sub_t[METRICS].to_numpy(dtype=float)
        At = fill_median(At_all)[:, r["alive"]]
        wid = sub_t["window_id"].to_numpy()

        for b in ("own_raw", "own_LW", "M5", "pool_corr"):
            P = precision(mat[name][b])
            if P is None:
                continue
            dtr = np.sqrt(d2_mahalanobis(r["X"], r["mu"], r["sd"], P))
            dte = np.sqrt(d2_mahalanobis(At, r["mu"], r["sd"], P))
            points[b][name] = (wid, (dte - dtr.mean()) / max(dtr.std(), STD_FLOOR))

        for b in ("canonical", "canonical_std"):
            if single[b] is None:
                continue
            mu_g, sd_g, P_g, alive_g, std_within = single[b]
            Ag = fill_median(At_all)[:, alive_g]
            Opens = fill_median(
                dpre[dpre["node_name"] == name].sort_values("window_id")[METRICS]
                .to_numpy(dtype=float)
            )[:, alive_g]
            if std_within:
                m0 = Opens.mean(axis=0)
                s0 = np.maximum(Opens.std(axis=0, ddof=1), SD_FLOOR)
                Opens, Ag = (Opens - m0) / s0, (Ag - m0) / s0
            if Opens.shape[0] < MIN_W:
                continue
            dtr = np.sqrt(d2_mahalanobis(Opens, mu_g, sd_g, P_g))
            dte = np.sqrt(d2_mahalanobis(Ag, mu_g, sd_g, P_g))
            points[b][name] = (wid, (dte - dtr.mean()) / max(dtr.std(), STD_FLOOR))

        # C2: out-of-sample calibration of the TARGET, eight seeds, embargo.
        if name != TARGET:
            continue
        wid_pre = np.arange(r["Z"].shape[0])
        p = int(len(r["alive"]))
        cal_p.append(p)
        for seed in seeds:
            mA, mB = two_half_split(wid_pre, seed)
            nA, nB = int(mA.sum()), int(mB.sum())
            cal_n.append((seed, nA, nB))
            if nB - p <= 4 or nA - p <= 4:
                failed_cells += 1
                reasons.append(f"C2 seed {seed}: n_A={nA} n_B={nB} p={p}, n-p<=4")
                continue
            ZA, ZB = r["Z"][mA], r["Z"][mB]
            # Everything from half A, pool included: nothing of half B enters
            # the estimate, not even through the other nodes.
            contr_A = []
            itself = None
            for n2, r2 in ref.items():
                m2A, _ = two_half_split(np.arange(r2["Z"].shape[0]), seed)
                if int(m2A.sum()) < MIN_W:
                    continue
                Z2 = r2["Z"][m2A]
                R2 = corr_from_cov(np.atleast_2d(np.cov(Z2, rowvar=False)))
                R2_35 = np.zeros((N_METRICS, N_METRICS))
                M2_35 = np.zeros((N_METRICS, N_METRICS), dtype=bool)
                R2_35[np.ix_(r2["alive"], r2["alive"])] = R2
                M2_35[np.ix_(r2["alive"], r2["alive"])] = True
                contr_A.append(
                    (canonical_key(int(m2A.sum()), R2_35, M2_35), R2_35, M2_35,
                     float(m2A.sum()))
                )
                if n2 == name:
                    itself = (R2_35, M2_35, float(m2A.sum()), R2)
            if itself is None or not contr_A:
                # the target has no usable half A: cell FAILED,
                # not a result missing in silence
                failed_cells += 1
                reasons.append(f"C2 seed {seed}: half A of the target under {MIN_W} windows")
                continue
            R_selfA, M_selfA, w_selfA, R_ownA = itself
            S_A, N_A = total_sum(contr_A)
            T_A, _, _ = excluded_target(S_A, N_A, R_selfA, M_selfA, w_selfA, r["alive"])
            lam_A, _, _ = closed_form_lambda(ZA, R_ownA, T_A)
            R_lwA = lw_corr(ZA)
            R_m5A = lam_A * T_A + (1.0 - lam_A) * R_ownA
            np.fill_diagonal(R_m5A, 1.0)
            for b, Rb in (("own_raw", R_ownA), ("own_LW", R_lwA),
                          ("M5", R_m5A), ("pool_corr", T_A)):
                Pb = precision(Rb)
                if Pb is None:
                    continue
                cal[b].append(float(np.mean(np.einsum("ij,jk,ik->i", ZB, Pb, ZB))) / p)

    run_name = meta_file.parent.name
    lam = np.asarray(diag["lambda"], dtype=float)
    med_lam = float(np.median(lam)) if lam.size else float("nan")
    out = {
        "run": run_name,
        "sigillata": int(PN.is_sealed(run_name, ds)),
        "target_is_stack_node": int("stack_node" in run_name),
        "w_anomalous": f"{wa}-{wb}",
        "n_nodes_with_reference": len(ref),
        # C1
        "C1_centre_bias": diag["C1_centre_bias"],
        "C1_scale_bias": diag["C1_scale_bias"],
        "C1_ok": int(diag["C1_centre_bias"] == 0.0 and diag["C1_scale_bias"] == 0.0),
        # C3
        "C3_median_lambda": med_lam,
        "C3_lambda_q05": float(np.quantile(lam, 0.05)) if lam.size else float("nan"),
        "C3_lambda_q95": float(np.quantile(lam, 0.95)) if lam.size else float("nan"),
        "C3_ok": int(lam.size and C3_BAND[0] <= med_lam <= C3_BAND[1]),
        "C3_side": ("degenerate_towards_pool" if med_lam > C3_BAND[1]
                    else "degenerate_towards_mahalanobis_node_ledoit_wolf" if med_lam < C3_BAND[0] else "in_band"),
        # C5
        "C5_eigval_min_pre": float(np.min(diag["C5_eigval_min_pre"]))
        if diag["C5_eigval_min_pre"] else float("nan"),
        "C5_active_projection": diag["C5_active_projection"],
        "C5_reconstructed_target": int(
            bool(diag["C5_eigval_min_pre"])
            and float(np.min(diag["C5_eigval_min_pre"])) < C5_EIGEN_ALARM
        ),
        "failed_cells": failed_cells,
        "failure_reasons": " | ".join(reasons[:4]),
        "C2_p": cal_p[0] if cal_p else np.nan,
    }
    # C2 over eight seeds: minimum, median and maximum, all three.
    for b, vals in cal.items():
        v = np.asarray(vals, dtype=float)
        v = v[np.isfinite(v)]
        if v.size == 0:
            continue
        out[f"C2_d2_on_p_{b}_min"] = float(v.min())
        out[f"C2_d2_on_p_{b}_med"] = float(np.median(v))
        out[f"C2_d2_on_p_{b}_max"] = float(v.max())
        out[f"C2_seed_band_{b}"] = float(v.max() - v.min())
        out[f"C2_ok_{b}"] = int(C2_BAND[0] <= float(np.median(v)) <= C2_BAND[1])
        out[f"C2_stable_{b}"] = int(float(v.max() - v.min()) <= C2_BAND_SEEDS_MAX)

    judgeable = {n for n, s in support.items() if s >= MIN_SUPPORT}
    out["n_judgeable"] = len(judgeable)
    for b in ARMS:
        pb = {n: v for n, v in points[b].items() if n in judgeable}
        if TARGET not in pb or len(pb) < 20:
            continue
        wid_t, s_t = pb[TARGET]
        bad = (wid_t >= wa) & (wid_t <= wb)
        out[f"auc_{b}"] = auc_mann_whitney(s_t[bad], s_t[~bad])
        peak_abs, peak_var = {}, {}
        for n, (wid_n, s_n) in pb.items():
            m_n = (wid_n >= wa) & (wid_n <= wb)
            if not m_n.any():
                continue
            pre_n = wid_n < wa
            base = float(np.median(s_n[pre_n])) if pre_n.sum() >= 5 else float(np.median(s_n))
            peak_abs[n] = float(np.max(s_n[m_n]))
            peak_var[n] = float(np.max(s_n[m_n]) - base)
        for lab, dic in (("abs", peak_abs), ("var", peak_var)):
            if TARGET not in dic:
                continue
            ranked = sorted(dic.items(), key=lambda kv: -kv[1])
            rk = [n for n, _ in ranked].index(TARGET) + 1
            out[f"rank_{lab}_{b}"] = rk
            out[f"rangonorm_{lab}_{b}"] = rk / len(dic)
            out[f"first_{lab}_{b}"] = int(rk == 1)
            out[f"n_cand_{b}"] = len(dic)
    # The two floors, always, even if nobody asks for them.
    out["constant_numerator_floor"] = 1.000
    out["random_rank_floor"] = (out.get("n_cand_M5", np.nan) + 1) / 2.0 \
        if isinstance(out.get("n_cand_M5"), int) else np.nan
    return out


# --- checks ------------------------------------------------------------------

def _lambda_check() -> list[str]:
    """Numerical check of the closed-form lambda. The formula is not
    verified on a PDF: these are the only guarantees I have."""
    results = []
    rng = np.random.default_rng(12345)
    p = 8
    A = rng.normal(size=(p, p))
    Sigma = A @ A.T + np.eye(p)
    R_true = corr_from_cov(Sigma)
    L = np.linalg.cholesky(R_true)

    def sample(n):
        Xc = rng.normal(size=(n, p)) @ L.T
        Z = (Xc - Xc.mean(axis=0)) / np.maximum(Xc.std(axis=0, ddof=1), SD_FLOOR)
        return Z, corr_from_cov(np.atleast_2d(np.cov(Z, rowvar=False)))

    # 1. lambda decreases as n grows, fixed target
    T_fixed = 0.5 * R_true + 0.5 * np.eye(p)
    np.fill_diagonal(T_fixed, 1.0)
    lams = []
    for n in (30, 60, 120, 480, 2000):
        vals = [closed_form_lambda(*sample(n), T_fixed)[0] for _ in range(12)]
        lams.append(float(np.median(vals)))
    results.append(
        f"  lambda against n (30,60,120,480,2000): {[round(x, 4) for x in lams]}  "
        f"monotone decreasing: {all(lams[i] >= lams[i+1] for i in range(len(lams)-1))}"
    )

    # 2. target = truth -> high lambda; very different target -> low
    Z, R_emp = sample(80)
    l_near = closed_form_lambda(Z, R_emp, R_true)[0]
    T_far = np.eye(p) * 1.0
    for i in range(p):
        for j in range(p):
            if i != j:
                T_far[i, j] = 0.95 * (-1) ** (i + j)
    l_far = closed_form_lambda(Z, R_emp, T_far)[0]
    results.append(
        f"  target close to the truth: lambda {l_near:.4f}   far target: "
        f"lambda {l_far:.4f}   expected order (near > far): "
        f"{l_near > l_far}"
    )

    # 3. the shrunk matrix is positive semidefinite with unit diagonal
    R_star = l_near * R_true + (1 - l_near) * R_emp
    np.fill_diagonal(R_star, 1.0)
    amin = float(np.linalg.eigvalsh(R_star).min())
    results.append(
        f"  minimum eigenvalue of R* {amin:.6f} >= -1e-10: {amin >= -1e-10}   "
        f"unit diagonal: {np.allclose(np.diag(R_star), 1.0)}"
    )

    # 4. a singular correlation (n < p) becomes invertible with the borrowing
    Zs, Rs = sample(p - 2)
    results.append(
        f"  n<p: rank of the own one {np.linalg.matrix_rank(Rs)}/{p}, "
        f"minimum eigenvalue after borrowing at lambda 0.5 "
        f"{float(np.linalg.eigvalsh(0.5*R_true + 0.5*Rs).min()):.6f}"
    )
    return results


def _target_check() -> list[str]:
    """Machine target: exclusion of itself, canonical order,
    bit-for-bit invariance to the permutation of the nodes."""
    results = []
    rng = np.random.default_rng(999)
    nodes = []
    for q in range(40):
        p = int(rng.integers(6, N_METRICS + 1))
        alive = np.sort(rng.choice(N_METRICS, size=p, replace=False))
        n = int(rng.integers(45, 230))
        Xq = rng.normal(size=(n, p))
        Z = (Xq - Xq.mean(axis=0)) / np.maximum(Xq.std(axis=0, ddof=1), SD_FLOOR)
        R = corr_from_cov(np.atleast_2d(np.cov(Z, rowvar=False)))
        R35 = np.zeros((N_METRICS, N_METRICS))
        M35 = np.zeros((N_METRICS, N_METRICS), dtype=bool)
        R35[np.ix_(alive, alive)] = R
        M35[np.ix_(alive, alive)] = True
        nodes.append({"R35": R35, "M35": M35, "n": n, "alive": alive})

    contr = [(canonical_key(d["n"], d["R35"], d["M35"]), d["R35"], d["M35"], float(d["n"]))
             for d in nodes]
    S, N = total_sum(contr)
    T0 = [excluded_target(S, N, d["R35"], d["M35"], float(d["n"]), d["alive"])[0]
          for d in nodes]

    # permutation of the nodes: the canonical sum must come out IDENTICAL, bit for bit
    perm = rng.permutation(len(nodes))
    contr_p = [contr[i] for i in perm]
    S_p, N_p = total_sum(contr_p)
    results.append(
        f"  canonical sum invariant to the permutation, bit for bit: "
        f"{np.array_equal(S, S_p) and np.array_equal(N, N_p)}"
    )
    T1 = [excluded_target(S_p, N_p, nodes[i]["R35"], nodes[i]["M35"],
                          float(nodes[i]["n"]), nodes[i]["alive"])[0] for i in range(len(nodes))]
    results.append(
        f"  per-node targets identical bit for bit: "
        f"{all(np.array_equal(a, b) for a, b in zip(T0, T1))}"
    )

    # counter-check: in NAME order the sum is not guaranteed identical
    S_n = np.zeros((N_METRICS, N_METRICS))
    for i in range(len(nodes)):
        S_n += float(nodes[i]["n"]) * np.where(nodes[i]["M35"], nodes[i]["R35"], 0.0)
    S_r = np.zeros((N_METRICS, N_METRICS))
    for i in reversed(range(len(nodes))):
        S_r += float(nodes[i]["n"]) * np.where(nodes[i]["M35"], nodes[i]["R35"], 0.0)
    results.append(
        f"  counter-check, sum in two NON canonical orders identical: "
        f"{np.array_equal(S_n, S_r)}  (if False, the canonical order is needed)"
    )

    # exclusion of itself: the node does not enter its own target
    d = nodes[0]
    T_ex, _, _ = excluded_target(S, N, d["R35"], d["M35"], float(d["n"]), d["alive"])
    contr_without = [c for c, dd in zip(contr, nodes) if dd is not d]
    S2, N2 = total_sum(contr_without)
    sub = np.where(N2[np.ix_(d["alive"], d["alive"])] > EPS,
                   S2[np.ix_(d["alive"], d["alive"])]
                   / np.where(N2[np.ix_(d["alive"], d["alive"])] > EPS,
                              N2[np.ix_(d["alive"], d["alive"])], 1.0), 0.0)
    np.fill_diagonal(sub, 1.0)
    results.append(
        f"  exclusion of itself by subtraction equal to the recomputation "
        f"(within 1e-12): {float(np.max(np.abs(T_ex - sub))) < 1e-12}"
    )
    amins = [excluded_target(S, N, d["R35"], d["M35"], float(d["n"]), d["alive"])[1]
             for d in nodes]
    results.append(
        f"  minimum eigenvalue of the target before the projection: "
        f"min {min(amins):.6f}, active projections {sum(a < 0 for a in amins)}/{len(nodes)}"
    )
    return results


def _model_check() -> list[str]:
    """The registered model on a synthetic matrix: C1, C3, C5, determinism
    and C4 on the window score. No real data."""
    results = []
    rng = np.random.default_rng(7)
    nodes = [f"/node_{i}" for i in range(30)]
    keys, meta = [], []
    for n in nodes:
        for m in rng.choice(METRICS, size=int(rng.integers(8, N_METRICS + 1)), replace=False):
            keys.append(f"{n}::{m}")
            meta.append({"node_name": n, "metric": m})
    sm = pd.DataFrame(meta, index=keys)
    nc = len(keys)
    X = rng.normal(size=(120, nc)) * rng.uniform(0.5, 400, nc) + rng.uniform(-50, 900, nc)
    X[rng.random(X.shape) < 0.05] = np.nan
    # true correlation DIFFERENT per node: with a correlation equal for all
    # the target IS the truth and lambda correctly goes to 1, that is C3
    # declares the cell degenerate. Here the non-degenerate case is needed.
    for n in nodes:
        c = np.where(sm["node_name"].to_numpy() == n)[0]
        X[:, c] += rng.normal(size=(X.shape[0], 1)) * rng.uniform(0, 3) * np.nanstd(X[:, c], axis=0)
    Xt = X.copy()
    Xt[80:, :12] = Xt[80:, :12] * 9.0 + 400.0

    m1 = MahaBorrowedCorr()
    m1.fit(X, sm)
    s1 = m1.score(Xt)
    c1 = m1.conditions()
    results.append(
        f"  C1 centre bias {c1['C1_centre_bias']:.3e} scale {c1['C1_scale_bias']:.3e}  "
        f"C1_ok {bool(c1['C1_ok'])}  (threshold: exact zero)"
    )
    results.append(
        f"  C3 lambda q05 {c1['C3_lambda_q05']:.4f} median {c1['C3_median_lambda']:.4f} "
        f"q95 {c1['C3_lambda_q95']:.4f}  C3_ok {bool(c1['C3_ok'])}  {c1['C3_side']}"
    )
    results.append(
        f"  C5 minimum eigenvalue {c1['C5_eigval_min_pre']:.6f}  active projections "
        f"{c1['C5_active_projection']}  target reconstructed "
        f"{bool(c1['C5_reconstructed_target'])}"
    )
    results.append(
        f"  score: clean {s1[:80].mean():.3f} -> degraded {s1[80:].mean():.3f}, "
        f"all finite {bool(np.all(np.isfinite(s1)))}, contributions as wide as X "
        f"{m1.contributions(Xt).shape == Xt.shape}"
    )
    m_bis = MahaBorrowedCorr()
    m_bis.fit(X, sm)
    results.append(
        f"  determinism, two fits on the same data bit for bit: "
        f"{np.array_equal(s1, m_bis.score(Xt))}"
    )

    # C4 on the model: renaming and consistent reordering of the columns
    mapping = {n: f"/z{i:03d}" for i, n in enumerate(sorted(nodes, reverse=True))}
    new = np.array([mapping[n] for n in sm["node_name"]])
    new_keys = np.array([f"{a}::{b}" for a, b in zip(new, sm["metric"])])
    order = np.argsort(new_keys, kind="stable")
    sm2 = pd.DataFrame(
        {"node_name": new[order], "metric": sm["metric"].to_numpy()[order]},
        index=new_keys[order],
    )
    m2 = MahaBorrowedCorr()
    m2.fit(X[:, order], sm2)
    s2 = m2.score(Xt[:, order])
    ns1, ns2 = m1.node_scores(Xt), m2.node_scores(Xt[:, order])
    inv = {v: k for k, v in mapping.items()}
    ns2.columns = [inv[c] for c in ns2.columns]
    col = sorted(ns1.columns)
    results.append(
        f"  C4 window score identical bit for bit: {np.array_equal(s1, s2)}  "
        f"(maxdiff {float(np.max(np.abs(s1 - s2))):.3e})"
    )
    results.append(
        f"  C4 per-node matrix identical bit for bit: "
        f"{np.array_equal(ns1[col].to_numpy(), ns2[col].to_numpy(), equal_nan=True)}  "
        f"median lambda identical: "
        f"{c1['C3_median_lambda'] == m2.conditions()['C3_median_lambda']}"
    )
    return results


def _rewrite_names_only(src: Path, dst: Path, mapping: dict[str, str]) -> None:
    """Renames the nodes IN THE CSV replacing only the `node_name` field and
    leaving the text of every other field IDENTICAL byte for byte.

    Why not with pandas, and it is a defect of the data and not of the code. MEASURED on `aggregated_000.csv` of a __pre session of the 238: the CSVs carry 17-digit values that are NOT the canonical representation of the float64 they produce. Real example: the text `25.502545536825433` produces the float whose repr is `25.502545536825437`; rewritten and reread by pandas it becomes `25.50254553682544`, that is one ULP further. It happens on 128 rows out of 20,398 of the `r_max_p95` column alone, and on 8 columns out of 43, with maximum deviation 2.8e-14.

    Consequence: a round trip with `read_csv` plus `to_csv` changes the numbers, so a renaming check that rewrites the CSV with pandas FAILS even on a perfectly invariant mechanism. Measured: with the names INTACT and the round trip only, 78 correlations out of 118 come out different. Whoever redoes this check by rewriting the CSV gets a false KO.
    """
    lines = src.read_text().splitlines()
    header = lines[0].split(",")
    j = header.index("node_name")
    out = [lines[0]]
    for line in lines[1:]:
        if not line:
            continue
        fields = line.split(",")
        if len(fields) != len(header):
            raise ValueError(
                f"{src.name}: row with {len(fields)} fields instead of "
                f"{len(header)}: there is a comma inside a field and the "
                f"textual replacement is not safe"
            )
        fields[j] = mapping.get(fields[j], fields[j])
        out.append(",".join(fields))
    dst.write_text("\n".join(out) + "\n")


def _renaming_trial(ds: Path) -> int:
    """C4. Renaming invariance BIT FOR BIT on real data.

    It prints only the equality verdict: no outcome column, so as not to contaminate the preregistration of paragraph 3 of the sheet.
    """
    metas = sorted((ds / "P0").glob("*/meta.json"))
    metas = [m for m in metas if not PN.is_sealed(m.parent.name, ds)]
    if not metas:
        print("no open run")
        return 1
    meta_file = metas[0]
    print(f"C4 on {meta_file.parent.name} (open run, the first in order)")

    base = run_scores(ds, meta_file, only_structure=True)
    if base is None:
        print("run not usable")
        return 1

    # renaming: new labels that contain nothing of the original
    meta = json.loads(meta_file.read_text())
    nodes = base["nodes"]
    mapping = {n: f"/n{i:04d}" for i, n in enumerate(sorted(nodes, reverse=True))}

    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        fake_ds = Path(tmp) / "ds"
        for key in ("baseline_session", "input_session"):
            src, dst = ds / meta[key], fake_ds / meta[key]
            dst.mkdir(parents=True, exist_ok=True)
            for csv in sorted(src.glob("aggregated_*.csv")):
                _rewrite_names_only(csv, dst / csv.name, mapping)
        d_meta = fake_ds / "P0" / meta_file.parent.name
        d_meta.mkdir(parents=True, exist_ok=True)
        (d_meta / "meta.json").write_text(json.dumps(meta))
        renamed = run_scores(fake_ds, d_meta / "meta.json", only_structure=True)

    if renamed is None:
        print("  FAILED: the renamed run could not be computed")
        return 1

    equal, different, maxdiff = 0, 0, 0.0
    missing = 0
    for n in nodes:
        n2 = mapping[n]
        if n2 not in renamed["M5"]:
            missing += 1
            continue
        for key in ("M5", "pool"):
            A, B = base[key][n], renamed[key][n2]
            if A.shape != B.shape:
                different += 1
                continue
            if np.array_equal(A, B):
                equal += 1
            else:
                different += 1
                maxdiff = max(maxdiff, float(np.max(np.abs(A - B))))
        if not np.array_equal(base["alive"][n], renamed["alive"][n2]):
            different += 1

    print(f"  nodes compared {len(nodes) - missing}/{len(nodes)}, missing {missing}")
    print(f"  C4_identical        : {different == 0 and missing == 0}")
    print(f"  C4_n_different_cells : {different}")
    print(f"  C4_max_diff        : {maxdiff:.3e}")
    print(f"  matrices identical bit for bit: {equal}")
    print("  (np.array_equal, not np.allclose: the contract asks for bit for bit)")
    return 0 if (different == 0 and missing == 0) else 1


def _summary(out: pd.DataFrame) -> None:
    print(f"\n==== {len(out)} runs.  NO OPERATING POINT in this output: "
          f"a d2/p is not a threshold, and the threshold is calibrated by the runner per fold.")
    print(f"     failed cells in total: {int(out['failed_cells'].sum())}")
    for c in ("C1_ok", "C3_ok"):
        if c in out:
            print(f"     {c}: {int(out[c].sum())}/{len(out)} runs")
    if "C1_centre_bias" in out:
        print(f"     C1_centre_bias maximum over all runs: "
              f"{out['C1_centre_bias'].max():.3e}  (threshold: exact zero)")
    if "C3_median_lambda" in out:
        v = out["C3_median_lambda"].dropna()
        print(f"     C3 median lambda: min {v.min():.4f} median {v.median():.4f} "
              f"max {v.max():.4f}   declared band {C3_BAND}")
        outside = out[out["C3_ok"] == 0]
        if len(outside):
            print(f"     FAILED by degeneration: {len(outside)} runs, sides "
                  f"{sorted(set(outside['C3_side']))}")
    for b in ARMS:
        c = f"C2_d2_on_p_{b}_med"
        if c in out:
            v = out[c].dropna()
            band = out[f"C2_seed_band_{b}"].dropna()
            print(f"     C2 {b:18s} median d2/p {v.median():7.3f}  "
                  f"in band {int(out[f'C2_ok_{b}'].sum())}/{len(v)}  "
                  f"max band across the eight seeds {band.max():.3f} "
                  f"(unstable above {C2_BAND_SEEDS_MAX})")
    true_target = out[out["target_is_stack_node"] == 1]
    open_runs = true_target[true_target["sigillata"] == 0]
    print(f"\n-- runs with the true target: {len(true_target)} in total, {len(open_runs)} open, "
          f"{len(true_target) - len(open_runs)} sealed and excluded")
    print(f"{'arm':18s} {'AUC med':>9s} {'rank var':>10s} {'normrank':>10s} "
          f"{'first var':>10s} {'first abs':>10s}")
    for b in ARMS:
        if f"auc_{b}" not in open_runs:
            continue
        a = open_runs[f"auc_{b}"].dropna()
        rv = open_runs.get(f"rank_var_{b}", pd.Series(dtype=float)).dropna()
        rn = open_runs.get(f"rangonorm_var_{b}", pd.Series(dtype=float)).dropna()
        pv = open_runs.get(f"first_var_{b}", pd.Series(dtype=float)).dropna()
        pa = open_runs.get(f"first_abs_{b}", pd.Series(dtype=float)).dropna()
        print(f"{b:18s} {a.median():9.3f} {rv.median():10.1f} {rn.median():10.3f} "
              f"{int(pv.sum()):6d}/{len(pv):<3d} {int(pa.sum()):6d}/{len(pa):<3d}")
    nc = open_runs.get("n_cand_M5", pd.Series(dtype=float)).dropna()
    print(f"\n-- the two floors, on the same row as the rule requires")
    print(f"   constant nominator «{TARGET}»: accuracy 1.000 by construction")
    if len(nc):
        print(f"   expected random rank: {(nc.median()+1)/2:.1f} out of "
              f"{nc.median():.0f} candidates")
    print("\n-- every cell is read on TWO columns, false alarms and rank. Whoever reports "
          "only one of the two is choosing the wrong arm.")


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    mode = argv[1]
    if mode == "--synthetic-check":
        print("== closed-form lambda (numerical check, not on a PDF)")
        for r in _lambda_check():
            print(r)
        print("\n== machine target and canonical order")
        for r in _target_check():
            print(r)
        print("\n== the registered model: C1, C3, C5, determinism, C4")
        for r in _model_check():
            print(r)
        return 0
    if mode == "--rename-check":
        return _renaming_trial(Path(argv[2]))
    if mode == "--measure":
        ds = Path(argv[2])
        rows = []
        for meta_file in sorted((ds / "P0").glob("*/meta.json")):
            try:
                r = run_scores(ds, meta_file)
            except Exception as e:  # a broken run does not stop the measurement
                print(f"  ERROR {meta_file.parent.name}: {type(e).__name__} {e}", flush=True)
                continue
            if r is not None:
                rows.append(r)
                print(f"  done {r['run']}", flush=True)
        out = pd.DataFrame(rows)
        if out.empty:
            print("no run")
            return 1
        dest = NAME_FREE_DIR / f"M5_{ds.name}.csv"
        out.to_csv(dest, index=False)
        print(f"\nwritten {dest}")
        _summary(out)
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
