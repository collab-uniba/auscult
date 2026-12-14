"""
Per-regime pool of L2 fusion models (L3 stage 2).

Each pool member is {scaler statistics (RobustNormalizer), one L2 window
model instantiated by name via ros2_l2_detector's registry, decision
threshold}. Members are fitted per regime on the training windows assigned
by the RegimeGate.

Small-regime merging: a regime with fewer than `min_windows` training
windows is merged into the NEAREST surviving regime (nearest = Euclidean
distance between the per-regime median vectors in the raw feature space).
Rationale: with 60-150 windows per session a model calibrated on <30
windows is pure variance; the merge trades regime resolution for
statistical stability. If every regime is small, a single member is fitted
on all windows.

UNKNOWN routing: windows the gate rejected are scored by ALL champion
members and the best case (least anomalous) is reported with unknown=True.
"Best case" is the minimum of the margin (score - threshold), not of the
raw score: raw scores of different members live on different scales, the
margin is each member's own calibrated unit. Challengers never take part
in routing until explicitly promoted.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ros2_anomaly.detectors.broken_correlation.models import get_model
from ros2_anomaly.detectors.broken_correlation.normalize import RobustNormalizer
from ros2_anomaly.detectors.broken_correlation.thresholds import pot as pot_threshold
from ros2_anomaly.detectors.broken_correlation.thresholds import quantile as quantile_threshold

from ros2_anomaly.detectors.slow_drift.adaptation.regime import UNKNOWN


@dataclass
class PoolMember:
    """One per-regime detector: scaler stats + L2 model + threshold."""

    member_id: int
    normalizer: RobustNormalizer
    model: object
    threshold: float
    n_train: int
    source_regimes: list[int] = field(default_factory=list)
    is_challenger: bool = False


class RegimePool:
    """Pool of per-regime {scaler, L2 model, threshold} (see module doc)."""

    def __init__(
        self,
        model_name: str = "pca_node_two_stage",
        model_kwargs: dict | None = None,
        threshold_quantile: float = 0.99,
        threshold_mode: str = "quantile",
        min_windows: int = 30,
    ) -> None:
        """
        Args:
            model_name: registered L2 model (ros2_l2_detector.models).
            model_kwargs: constructor kwargs for the model.
            threshold_quantile: per-regime threshold = this quantile of the
                regime's training scores (threshold_mode='quantile').
            threshold_mode: 'quantile' (default, spec) or 'pot' (L2's POT
                with conservative small-sample fallback).
            min_windows: regimes below this size are merged (see module doc).
        """
        if threshold_mode not in ("quantile", "pot"):
            raise ValueError(f"unknown threshold_mode '{threshold_mode}'")
        self.model_name = model_name
        self.model_kwargs = dict(model_kwargs or {})
        self.threshold_quantile = float(threshold_quantile)
        self.threshold_mode = threshold_mode
        self.min_windows = int(min_windows)
        # Fitted state.
        self.columns_: list[str] | None = None
        self.series_meta_: pd.DataFrame | None = None
        self.members_: dict[int, PoolMember] = {}
        self.challengers_: dict[int, PoolMember] = {}
        self.member_of_: dict[int, int] = {}
        self.merged_: list[tuple[int, int]] = []

    # -- fitting ---------------------------------------------------------------

    def _threshold(self, scores: np.ndarray) -> float:
        if self.threshold_mode == "pot":
            return float(pot_threshold(scores))
        return float(quantile_threshold(scores, q=self.threshold_quantile))

    def _fit_member(
        self,
        member_id: int,
        X_rows: pd.DataFrame,
        source_regimes: list[int],
        is_challenger: bool = False,
    ) -> PoolMember:
        normalizer = RobustNormalizer().fit(X_rows)
        Z = normalizer.transform(X_rows).to_numpy(dtype=float)
        model = get_model(self.model_name, **self.model_kwargs)
        model.fit(Z, self.series_meta_)
        scores = np.asarray(model.score(Z), dtype=float)
        return PoolMember(
            member_id=int(member_id),
            normalizer=normalizer,
            model=model,
            threshold=self._threshold(scores),
            n_train=int(len(X_rows)),
            source_regimes=[int(r) for r in source_regimes],
            is_challenger=is_challenger,
        )

    def fit(
        self,
        X: pd.DataFrame,
        series_meta: pd.DataFrame,
        regimes: np.ndarray,
    ) -> "RegimePool":
        """
        Fit one member per (surviving) regime.

        Args:
            X: training window matrix (windows x series_key), imputed,
               UN-normalized: each member fits its own scaler.
            series_meta: per-series metadata (node_name, metric), passed to
               the L2 models.
            regimes: regime label per row of X (gate.assign, reject=False).
        """
        regimes = np.asarray(regimes, dtype=int)
        if len(regimes) != len(X):
            raise ValueError(f"regimes ({len(regimes)}) != rows of X ({len(X)})")
        self.columns_ = list(X.columns)
        self.series_meta_ = series_meta
        self.members_, self.member_of_, self.merged_ = {}, {}, []

        counts = Counter(int(r) for r in regimes)
        big = sorted(l for l, c in counts.items() if c >= self.min_windows)
        if not big:
            # Every regime is small: single member on everything.
            big = [max(counts, key=lambda l: (counts[l], -l))]
        small = sorted(set(counts) - set(big))

        vals = X.to_numpy(dtype=float)
        centroids = {
            l: np.nan_to_num(np.nanmedian(vals[regimes == l], axis=0))
            for l in counts
        }
        for l in big:
            self.member_of_[l] = l
        for l in small:
            nearest = min(big, key=lambda b: float(np.linalg.norm(centroids[l] - centroids[b])))
            self.member_of_[l] = nearest
            self.merged_.append((l, nearest))

        for b in big:
            sources = sorted(l for l, m in self.member_of_.items() if m == b)
            mask = np.isin(regimes, sources)
            self.members_[b] = self._fit_member(b, X.loc[mask], sources)
        return self

    # -- scoring ---------------------------------------------------------------

    def _check_fitted(self) -> None:
        if self.columns_ is None:
            raise RuntimeError("RegimePool.fit() must be called first")

    def _align(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.reindex(columns=self.columns_)

    def _score_with(self, member: PoolMember, X_block: pd.DataFrame) -> np.ndarray:
        Z = member.normalizer.transform(X_block).to_numpy(dtype=float)
        return np.asarray(member.model.score(Z), dtype=float)

    def score(self, X: pd.DataFrame, regimes: np.ndarray) -> pd.DataFrame:
        """
        Route every window to the model of its regime.

        Returns a DataFrame aligned with X.index, columns
        [score, threshold, member, unknown]. UNKNOWN (or never-seen) regimes
        are scored by ALL champion members; the reported (score, threshold,
        member) is the one with the minimum margin score-threshold (best
        case, see module doc) and unknown=True.
        """
        self._check_fitted()
        regimes = np.asarray(regimes, dtype=int)
        if len(regimes) != len(X):
            raise ValueError(f"regimes ({len(regimes)}) != rows of X ({len(X)})")
        Xa = self._align(X)

        score = np.full(len(Xa), np.nan)
        thr = np.full(len(Xa), np.nan)
        member = np.full(len(Xa), -1, dtype=int)
        unknown = np.zeros(len(Xa), dtype=bool)

        for label in np.unique(regimes):
            idx = np.where(regimes == label)[0]
            block = Xa.iloc[idx]
            mid = self.member_of_.get(int(label))
            if label != UNKNOWN and mid is not None:
                m = self.members_[mid]
                score[idx] = self._score_with(m, block)
                thr[idx] = m.threshold
                member[idx] = m.member_id
            else:
                # UNKNOWN (or unseen label): best case over all champions.
                all_scores = np.stack(
                    [self._score_with(m, block) for m in self.members_.values()]
                )  # (n_members, n_rows)
                all_thr = np.array([m.threshold for m in self.members_.values()])
                ids = np.array([m.member_id for m in self.members_.values()])
                margins = all_scores - all_thr[:, None]
                best = margins.argmin(axis=0)
                rows = np.arange(len(idx))
                score[idx] = all_scores[best, rows]
                thr[idx] = all_thr[best]
                member[idx] = ids[best]
                unknown[idx] = True

        return pd.DataFrame(
            {"score": score, "threshold": thr, "member": member, "unknown": unknown},
            index=Xa.index,
        )

    def score_window(self, row: pd.DataFrame, regime: int) -> dict:
        """Score a single 1-row window DataFrame; returns a plain dict."""
        out = self.score(row, np.array([regime]))
        r = out.iloc[0]
        return {
            "score": float(r["score"]),
            "threshold": float(r["threshold"]),
            "member": int(r["member"]),
            "unknown": bool(r["unknown"]),
        }

    # -- adaptation ------------------------------------------------------------

    def recalibrate(self, member_id: int, X_rows: pd.DataFrame) -> float:
        """
        Slow-drift recalibration: refit the member's scaler and threshold on
        the given (gated: below-threshold AND L1-clean) windows. The model
        itself is NOT refitted: re-centering the scaler moves drifted inputs
        back toward the manifold the model learned, which is exactly the
        compensation slow drift needs; refitting the model on few windows
        would be variance, not adaptation.
        """
        self._check_fitted()
        m = self.members_[int(member_id)]
        Xa = self._align(X_rows)
        m.normalizer = RobustNormalizer().fit(Xa)
        scores = self._score_with(m, Xa)
        m.threshold = self._threshold(scores)
        return m.threshold

    def fit_challenger(self, X_rows: pd.DataFrame) -> int:
        """
        Fit a CHALLENGER member on an unknown-regime candidate buffer.
        The challenger does not participate in routing until it is promoted
        with `promote_challenger` (explicit API, never automatic).
        """
        self._check_fitted()
        used = list(self.members_) + list(self.challengers_)
        cid = (max(used) + 1) if used else 0
        self.challengers_[cid] = self._fit_member(
            cid, self._align(X_rows), source_regimes=[UNKNOWN], is_challenger=True
        )
        return cid

    def promote_challenger(self, challenger_id: int, regime_label: int) -> None:
        """Promote a challenger to champion for `regime_label` (explicit)."""
        cid = int(challenger_id)
        if cid not in self.challengers_:
            raise KeyError(f"no challenger with id {cid}")
        m = self.challengers_.pop(cid)
        m.is_challenger = False
        m.source_regimes = [int(regime_label)]
        self.members_[cid] = m
        self.member_of_[int(regime_label)] = cid

    # -- introspection ---------------------------------------------------------

    def summary(self) -> dict:
        """JSON-friendly snapshot (used by the policy.json contract)."""
        def _one(m: PoolMember) -> dict:
            return {
                "member_id": m.member_id,
                "threshold": float(m.threshold),
                "n_train": m.n_train,
                "source_regimes": m.source_regimes,
                "is_challenger": m.is_challenger,
            }

        return {
            "model_name": self.model_name,
            "threshold_mode": self.threshold_mode,
            "threshold_quantile": self.threshold_quantile,
            "min_windows": self.min_windows,
            "member_of": {str(k): v for k, v in self.member_of_.items()},
            "merged": [list(t) for t in self.merged_],
            "members": [_one(m) for m in self.members_.values()],
            "challengers": [_one(m) for m in self.challengers_.values()],
        }
