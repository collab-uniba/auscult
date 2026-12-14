"""
Regime features and GMM regime gate with open-set rejection (L3 stage 1).

The regime vector has a FIXED
dimension independent of which nodes exist (system-level aggregates only,
never per-node concatenations); the gate is a GaussianMixture on the
robust-scaled features, with BIC-based K selection, switching hysteresis
(min-duration anti-flapping) and NLL-based rejection to an UNKNOWN state.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.mixture import BayesianGaussianMixture, GaussianMixture

from ros2_anomaly.detectors.broken_correlation.normalize import RobustNormalizer

#: Label of the open-set "no known regime" state.
UNKNOWN = -1

#: Fixed regime feature space (order matters, columns of build_regime_features).
REGIME_FEATURES = (
    "cpu_total", "cpu_max", "cpu_mad",
    "rss_total", "rss_max", "rss_mad",
    "io_write_total", "vol_ctx_total", "pub_total", "cb_total",
    "n_active_nodes",
)

# metric name in the long format -> ((feature_name, aggregation), ...)
_METRIC_AGGS: dict[str, tuple[tuple[str, str], ...]] = {
    "cpu_pct_mean": (("cpu_total", "sum"), ("cpu_max", "max"), ("cpu_mad", "mad")),
    "rss_mb_mean": (("rss_total", "sum"), ("rss_max", "max"), ("rss_mad", "mad")),
    "io_write_kbs": (("io_write_total", "sum"),),
    "vol_ctx_per_s": (("vol_ctx_total", "sum"),),
    "pub_count": (("pub_total", "sum"),),
    "cb_count": (("cb_total", "sum"),),
}


def _mad(v: pd.Series) -> float:
    """Median absolute deviation (robust cross-node spread)."""
    med = v.median()
    return float((v - med).abs().median())


def build_regime_features(long_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build the fixed-dimension regime feature matrix (windows x REGIME_FEATURES)
    from a long-format session (gating.csv contract: window_id, series_key,
    node_name, metric, value).

    The vector is independent of WHICH nodes exist: per key metric only
    cross-node aggregates are kept (sum, max, robust deviation = median
    absolute deviation), plus the active-node count. The node count is itself
    a regime feature: nodes being born/dying between operating modes is a
    legitimate regime signal, not noise to impute away. A metric absent from
    a window contributes 0.0 (zero observed activity), which keeps the
    dimension fixed across sessions and robots.
    """
    df = long_df.dropna(subset=["value"]).drop_duplicates(
        subset=["window_id", "series_key"], keep="last"
    )
    windows = pd.Index(sorted(df["window_id"].unique()), name="window_id")
    out = pd.DataFrame(0.0, index=windows, columns=list(REGIME_FEATURES))

    for metric, aggs in _METRIC_AGGS.items():
        sub = df[df["metric"] == metric]
        if sub.empty:
            continue  # feature columns stay 0.0: metric not observed
        g = sub.groupby("window_id")["value"]
        for feature, how in aggs:
            if how == "sum":
                vals = g.sum()
            elif how == "max":
                vals = g.max()
            else:  # "mad"
                vals = g.apply(_mad)
            out[feature] = vals.reindex(windows).fillna(0.0)

    out["n_active_nodes"] = (
        df.groupby("window_id")["node_name"].nunique().reindex(windows).fillna(0)
    ).astype(float)
    return out


class RegimeGate:
    """
    GMM regime gate with open-set rejection and switching hysteresis.

    fit: robust-scale the regime features (reusing L2's RobustNormalizer,
    median/IQR) and fit a GaussianMixture with fixed K (`k`), or select K by
    BIC over `k_range`, or (with `bayesian=True`) a BayesianGaussianMixture
    with k_range[1] components that shrinks superfluous weights to ~0.

    Open-set rejection: for each component c, a threshold is calibrated as
    the `nll_quantile` (default 0.995) of the per-component NLLs
    (-log w_c N(x | c)) of the TRAINING points assigned to c. A new point
    whose best component exceeds its threshold (+ `nll_slack` nats of
    tolerance) is rejected to UNKNOWN (-1).

    Online (`update`): hysteresis anti-flapping: a raw label different from
    the current regime must persist for `min_duration` consecutive windows
    before the switch is accepted. UNKNOWN goes through the same hysteresis
    and additionally keeps a raw persistence counter (`unknown_streak`).
    """

    def __init__(
        self,
        k: int | None = None,
        k_range: tuple[int, int] = (2, 6),
        bayesian: bool = False,
        covariance_type: str = "diag",
        min_duration: int = 3,
        nll_quantile: float = 0.995,
        nll_slack: float = 0.0,
        reg_covar: float = 1e-6,
        n_init: int = 3,
        seed: int = 0,
    ) -> None:
        self.k = k
        self.k_range = (int(k_range[0]), int(k_range[1]))
        self.bayesian = bool(bayesian)
        self.covariance_type = covariance_type
        self.min_duration = int(min_duration)
        self.nll_quantile = float(nll_quantile)
        self.nll_slack = float(nll_slack)
        self.reg_covar = float(reg_covar)
        self.n_init = int(n_init)
        self.seed = int(seed)
        # Fitted state.
        self.feature_names_: list[str] | None = None
        self.normalizer_: RobustNormalizer | None = None
        self.gmm_ = None
        self.k_: int | None = None
        self.bics_: dict[int, float] = {}
        self.nll_thr_: np.ndarray | None = None
        # Online state.
        self.reset_stream()

    # -- fitting ---------------------------------------------------------------

    def _make_gmm(self, k: int):
        return GaussianMixture(
            n_components=k,
            covariance_type=self.covariance_type,
            reg_covar=self.reg_covar,
            n_init=self.n_init,
            max_iter=500,
            random_state=self.seed,
        )

    def fit(self, F: pd.DataFrame) -> "RegimeGate":
        """Fit normalizer + mixture + per-component NLL thresholds on F."""
        self.feature_names_ = list(F.columns)
        self.normalizer_ = RobustNormalizer().fit(F)
        Z = self.normalizer_.transform(F).to_numpy(dtype=float)

        self.bics_ = {}
        if self.k is not None:
            self.gmm_ = self._make_gmm(int(self.k)).fit(Z)
        elif self.bayesian:
            self.gmm_ = BayesianGaussianMixture(
                n_components=self.k_range[1],
                covariance_type=self.covariance_type,
                reg_covar=self.reg_covar,
                max_iter=500,
                random_state=self.seed,
            ).fit(Z)
        else:
            best = None
            for k in range(self.k_range[0], self.k_range[1] + 1):
                if k >= len(Z):
                    break
                gm = self._make_gmm(k).fit(Z)
                self.bics_[k] = float(gm.bic(Z))
                if best is None or self.bics_[k] < self.bics_[best.n_components]:
                    best = gm
            if best is None:
                raise ValueError(f"too few windows ({len(Z)}) for k_range {self.k_range}")
            self.gmm_ = best
        self.k_ = int(self.gmm_.n_components)

        nll_c = self._component_nll(Z)
        labels = nll_c.argmin(axis=1)
        thr = np.full(self.k_, -np.inf)  # empty component: always rejected
        for c in range(self.k_):
            pts = nll_c[labels == c, c]
            if pts.size:
                thr[c] = float(np.quantile(pts, self.nll_quantile))
        self.nll_thr_ = thr
        return self

    # -- batch assignment ------------------------------------------------------

    def _component_nll(self, Z: np.ndarray) -> np.ndarray:
        """Per-component NLL matrix (n, K): -log(w_c N(x | c)), public API only."""
        log_mix = self.gmm_.score_samples(Z)          # log p(x)
        resp = self.gmm_.predict_proba(Z)             # (n, K)
        with np.errstate(divide="ignore"):
            wlp = np.log(resp) + log_mix[:, None]     # log w_c N(x | c)
        return -wlp

    def _check_fitted(self) -> None:
        if self.gmm_ is None:
            raise RuntimeError("RegimeGate.fit() must be called first")

    def _scaled(self, F: pd.DataFrame) -> np.ndarray:
        return self.normalizer_.transform(F[self.feature_names_]).to_numpy(dtype=float)

    def assign(
        self, F: pd.DataFrame, reject: bool = True
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Batch MAP assignment (no hysteresis).

        Returns (labels, nll, rejected, posterior): best-component labels
        (UNKNOWN where rejected, if `reject`), the best-component NLL, the
        rejection mask, and the max posterior. `reject=False` is the
        training-side assignment used to fit the pool (baseline windows are
        in-distribution by construction).
        """
        self._check_fitted()
        Z = self._scaled(F)
        nll_c = self._component_nll(Z)
        labels = nll_c.argmin(axis=1)
        nll = nll_c[np.arange(len(labels)), labels]
        rejected = nll > (self.nll_thr_[labels] + self.nll_slack)
        out = labels.astype(int).copy()
        if reject:
            out[rejected] = UNKNOWN
        posterior = self.gmm_.predict_proba(Z).max(axis=1)
        return out, nll, rejected, posterior

    def posterior(self, F: pd.DataFrame) -> pd.DataFrame:
        """Full posterior responsibilities, one column per component."""
        self._check_fitted()
        resp = self.gmm_.predict_proba(self._scaled(F))
        return pd.DataFrame(resp, index=F.index, columns=range(self.k_))

    # -- online streaming ------------------------------------------------------

    def reset_stream(self) -> None:
        """Clear the online state (fitted model untouched)."""
        self.current_: int | None = None
        self.candidate_: int | None = None
        self.candidate_count_: int = 0
        self.unknown_streak_: int = 0
        self.history_: list[dict] = []

    @property
    def current_regime(self) -> int | None:
        return self.current_

    def update(self, row: pd.DataFrame | pd.Series) -> dict:
        """
        Consume one window and return the gate record:
        {raw, regime, nll, posterior, unknown, candidate, candidate_count,
         switched, unknown_streak}. `regime` is the hysteresis-stable label.
        """
        F = row.to_frame().T if isinstance(row, pd.Series) else row
        labels, nll, _, post = self.assign(F, reject=True)
        raw = int(labels[0])

        switched = False
        if self.current_ is None:
            self.current_ = raw  # first observation: no hysteresis possible
            self.candidate_, self.candidate_count_ = None, 0
        elif raw == self.current_:
            self.candidate_, self.candidate_count_ = None, 0
        else:
            if raw == self.candidate_:
                self.candidate_count_ += 1
            else:
                self.candidate_, self.candidate_count_ = raw, 1
            if self.candidate_count_ >= self.min_duration:
                self.current_ = raw
                switched = True
                self.candidate_, self.candidate_count_ = None, 0

        self.unknown_streak_ = self.unknown_streak_ + 1 if raw == UNKNOWN else 0

        rec = {
            "raw": raw,
            "regime": int(self.current_),
            "nll": float(nll[0]),
            "posterior": float(post[0]),
            "unknown": self.current_ == UNKNOWN,
            "candidate": self.candidate_,
            "candidate_count": self.candidate_count_,
            "switched": switched,
            "unknown_streak": self.unknown_streak_,
        }
        self.history_.append(rec)
        return rec

    @property
    def history_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.history_)
