"""Regime layer: GMM + explicit admission state machine.

A regime is a mode of NOMINAL operation (idle / nav / manipulation), not
an anomaly. The layer assigns each window's aggregate feature vector to
a known regime (GMM with hysteresis) or tracks it as a candidate new
regime. Admission of a NEW regime requires stability, recurrence,
multi-node involvement AND the monotonicity veto to be clear: a
candidate whose windows drift monotonically away from the accepted
regimes (Mann-Kendall on the distance trajectory) or that appears while
the host lane is in alarm is host-level creep wearing a regime costume
and gets QUARANTINED, never silently promoted.

Grey zones fail loud: a candidate that lingers past the grace period
without meeting all criteria keeps status CANDIDATE with
``fail_loud=True`` so the operator is asked, never a silent promotion.
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from enum import Enum

import numpy as np
from sklearn.mixture import GaussianMixture

from .charts import HostLane, mann_kendall_test, sen_slope

logger = logging.getLogger(__name__)


class RegimeStatus(Enum):
    NO_REGIME = "no_regime"
    CANDIDATE = "candidate"
    ACCEPTED = "accepted"
    QUARANTINED = "quarantined"


@dataclass(slots=True)
class RegimeConfig:
    """Fixed configuration of the regime layer."""

    n_components: int = 3
    covariance_type: str = "diag"
    random_state: int = 0
    # Log-likelihood below this quantile of the training windows (minus a
    # margin, in nats) marks a window as novel w.r.t. the fitted GMM.
    novelty_quantile: float = 0.01
    novelty_margin: float = 2.0
    # Hysteresis: consecutive windows needed to switch between known
    # regimes / to open a candidate episode / to close it.
    hysteresis: int = 3
    # Admission guards.
    min_stability: int = 30
    min_recurrence: int = 2
    min_node_fraction: float = 0.5
    mk_alpha: float = 0.05
    # Candidate age (in candidate windows) past which an unresolved
    # candidate fails loud.
    grace_windows: int = 120
    # Below this training size BIC is logged as confirmation only.
    bic_n_min: int = 500
    # Memory bound for stored candidate vectors.
    max_candidate_vectors: int = 2000


@dataclass(slots=True)
class CandidateDecision:
    status: RegimeStatus
    fail_loud: bool
    reasons: list[str] = field(default_factory=list)


@dataclass
class RegimeCandidate:
    """A cluster of novel windows under evaluation as a possible regime."""

    candidate_id: int
    dim: int
    status: RegimeStatus = RegimeStatus.CANDIDATE
    fail_loud: bool = False
    n_windows: int = 0
    n_episodes: int = 0
    centroid: np.ndarray = field(default_factory=lambda: np.zeros(0))
    vectors: deque = field(default_factory=deque)
    distance_trace: list[float] = field(default_factory=list)
    node_fractions: list[float] = field(default_factory=list)

    def add_window(self, x: np.ndarray, distance: float, node_fraction: float) -> None:
        self.vectors.append(np.asarray(x, dtype=np.float64))
        self.n_windows += 1
        if self.centroid.size == 0:
            self.centroid = np.asarray(x, dtype=np.float64).copy()
        else:
            self.centroid += (x - self.centroid) / self.n_windows
        self.distance_trace.append(float(distance))
        self.node_fractions.append(float(node_fraction))


@dataclass(slots=True)
class RegimeUpdate:
    """Per-window output of the layer."""

    regime: int | None
    status: RegimeStatus
    fail_loud: bool
    candidate_id: int | None
    novelty: bool


class RegimeLayer:
    """GMM over aggregate features + hysteresis + admission policy.

    Usage: ``fit`` once on the bootstrap aggregate-feature matrix (the
    known regimes), then one ``update`` per closed window with that
    window's aggregate feature vector and the fraction of nodes whose
    behaviour changed in it (the multi-node guard input). Promoted
    regimes get ids ``K, K+1, ...`` after the fitted components.
    """

    def __init__(self, config: RegimeConfig | None = None, host_lane: HostLane | None = None):
        self.config = config if config is not None else RegimeConfig()
        self.host_lane = host_lane
        self._gmm: GaussianMixture | None = None
        self._novelty_threshold = -np.inf
        self.bic_: float | None = None
        self._current_regime: int | None = None
        self._pending_label: int | None = None
        self._pending_count = 0
        self._pending_outliers: list[tuple[np.ndarray, float]] = []
        self._episode_open = False
        self._known_streak = 0
        self._active_candidate: RegimeCandidate | None = None
        self._retired_candidates: list[RegimeCandidate] = []
        self._promoted_centroids: list[np.ndarray] = []
        self._promoted_radii: list[float] = []
        self._next_candidate_id = 0

    # ------------------------------------------------------------------
    # Fitting and assignment
    # ------------------------------------------------------------------

    @property
    def fitted(self) -> bool:
        return self._gmm is not None

    @property
    def current_regime(self) -> int | None:
        return self._current_regime

    @property
    def active_candidate(self) -> RegimeCandidate | None:
        return self._active_candidate

    @property
    def n_regimes(self) -> int:
        if self._gmm is None:
            return 0
        return int(self._gmm.n_components) + len(self._promoted_centroids)

    def fit(self, features) -> "RegimeLayer":
        X = np.asarray(features, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError(f"features must be 2-D, got shape {X.shape}")
        cfg = self.config
        self._gmm = GaussianMixture(
            n_components=cfg.n_components,
            covariance_type=cfg.covariance_type,
            random_state=cfg.random_state,
        ).fit(X)
        loglik = self._gmm.score_samples(X)
        self._novelty_threshold = float(
            np.quantile(loglik, cfg.novelty_quantile) - cfg.novelty_margin
        )
        self.bic_ = float(self._gmm.bic(X))
        logger.info(
            "RegimeLayer fit: n=%d K=%d BIC=%.1f (%s)",
            X.shape[0],
            cfg.n_components,
            self.bic_,
            "confirmation only" if X.shape[0] >= cfg.bic_n_min
            else f"n < {cfg.bic_n_min}: BIC logged, not a selector",
        )
        return self

    def _accepted_centroids(self) -> np.ndarray:
        assert self._gmm is not None
        parts = [np.asarray(self._gmm.means_, dtype=np.float64)]
        if self._promoted_centroids:
            parts.append(np.vstack(self._promoted_centroids))
        return np.vstack(parts)

    def _distance_to_accepted(self, x: np.ndarray) -> float:
        centroids = self._accepted_centroids()
        return float(np.min(np.linalg.norm(centroids - x[None, :], axis=1)))

    def _assign_known(self, x: np.ndarray) -> tuple[int | None, bool]:
        """(label, novelty): GMM component, promoted regime, or novel."""
        assert self._gmm is not None
        loglik = float(self._gmm.score_samples(x[None, :])[0])
        if loglik >= self._novelty_threshold:
            return int(self._gmm.predict(x[None, :])[0]), False
        for i, (centroid, radius) in enumerate(
            zip(self._promoted_centroids, self._promoted_radii)
        ):
            if float(np.linalg.norm(x - centroid)) <= radius:
                return int(self._gmm.n_components) + i, False
        return None, True

    # ------------------------------------------------------------------
    # Admission policy (pure decision, testable transition by transition)
    # ------------------------------------------------------------------

    def evaluate_candidate(self, candidate: RegimeCandidate) -> CandidateDecision:
        """Apply the admission guards to a candidate. Pure: no mutation."""
        cfg = self.config
        reasons: list[str] = []

        veto_reasons: list[str] = []
        if len(candidate.distance_trace) >= 10:
            p, _ = mann_kendall_test(candidate.distance_trace)
            slope = sen_slope(candidate.distance_trace)
            if p < cfg.mk_alpha and slope > 0.0:
                veto_reasons.append(f"monotonicity_veto:mk_p={p:.4f},slope={slope:.4f}")
        if self.host_lane is not None and self.host_lane.veto_active:
            veto_reasons.append("monotonicity_veto:host_lane")
        if veto_reasons:
            return CandidateDecision(RegimeStatus.QUARANTINED, True, veto_reasons)

        stable = candidate.n_windows >= cfg.min_stability
        recurrent = candidate.n_episodes >= cfg.min_recurrence
        node_fraction = (
            float(np.mean(candidate.node_fractions)) if candidate.node_fractions else 0.0
        )
        multi_node = node_fraction >= cfg.min_node_fraction

        if stable and recurrent and multi_node:
            return CandidateDecision(RegimeStatus.ACCEPTED, False, ["admitted"])

        if not stable:
            reasons.append(f"unstable:{candidate.n_windows}<{cfg.min_stability}")
        if not recurrent:
            reasons.append(f"not_recurrent:{candidate.n_episodes}<{cfg.min_recurrence}")
        if not multi_node:
            reasons.append(
                f"not_multi_node:{node_fraction:.2f}<{cfg.min_node_fraction:.2f}"
            )
        fail_loud = candidate.n_windows >= cfg.grace_windows
        return CandidateDecision(RegimeStatus.CANDIDATE, fail_loud, reasons)

    # ------------------------------------------------------------------
    # Online update
    # ------------------------------------------------------------------

    def update(self, features, node_change_fraction: float = 0.0) -> RegimeUpdate:
        if self._gmm is None:
            raise RuntimeError("RegimeLayer is not fitted")
        x = np.asarray(features, dtype=np.float64).ravel()
        label, novelty = self._assign_known(x)

        if label is not None:
            self._on_known_window(label)
        else:
            self._on_novel_window(x, float(node_change_fraction))

        cand = self._active_candidate
        if cand is not None:
            status = cand.status
            fail_loud = cand.fail_loud
            candidate_id: int | None = cand.candidate_id
        elif self._current_regime is not None and not novelty:
            status = RegimeStatus.ACCEPTED
            fail_loud = False
            candidate_id = None
        else:
            status = RegimeStatus.NO_REGIME
            fail_loud = False
            candidate_id = None
        return RegimeUpdate(
            regime=self._current_regime,
            status=status,
            fail_loud=fail_loud,
            candidate_id=candidate_id,
            novelty=novelty,
        )

    def _on_known_window(self, label: int) -> None:
        self._pending_outliers.clear()
        if self._current_regime is None:
            self._current_regime = label
        elif label != self._current_regime:
            if label == self._pending_label:
                self._pending_count += 1
            else:
                self._pending_label = label
                self._pending_count = 1
            if self._pending_count >= self.config.hysteresis:
                self._current_regime = label
                self._pending_label = None
                self._pending_count = 0
        else:
            self._pending_label = None
            self._pending_count = 0

        if self._episode_open:
            self._known_streak += 1
            if self._known_streak >= self.config.hysteresis:
                self._episode_open = False
                self._known_streak = 0

    def _on_novel_window(self, x: np.ndarray, node_fraction: float) -> None:
        self._known_streak = 0
        self._pending_label = None
        self._pending_count = 0
        if self._episode_open and self._active_candidate is not None:
            self._append_candidate_window(x, node_fraction)
            return
        self._pending_outliers.append((x, node_fraction))
        if len(self._pending_outliers) < self.config.hysteresis:
            return
        episode_centroid = np.mean(
            np.vstack([v for v, _ in self._pending_outliers]), axis=0
        )
        self._open_episode(episode_centroid)
        buffered = list(self._pending_outliers)
        self._pending_outliers.clear()
        for vec, frac in buffered:
            if self._active_candidate is None:
                break  # promoted mid-flush
            self._append_candidate_window(vec, frac)

    def _open_episode(self, episode_centroid: np.ndarray) -> None:
        cand = self._active_candidate
        if cand is not None and cand.centroid.size:
            d_candidate = float(np.linalg.norm(episode_centroid - cand.centroid))
            d_accepted = self._distance_to_accepted(episode_centroid)
            if d_candidate >= d_accepted:
                # The novel windows are nearer to nominal behaviour than to
                # the tracked candidate: a different phenomenon.
                self._retired_candidates.append(cand)
                cand = None
        if cand is None:
            cand = RegimeCandidate(
                candidate_id=self._next_candidate_id, dim=episode_centroid.size
            )
            cand.vectors = deque(maxlen=self.config.max_candidate_vectors)
            self._next_candidate_id += 1
            self._active_candidate = cand
        cand.n_episodes += 1
        self._episode_open = True
        self._known_streak = 0

    def _append_candidate_window(self, x: np.ndarray, node_fraction: float) -> None:
        cand = self._active_candidate
        assert cand is not None
        cand.add_window(x, self._distance_to_accepted(x), node_fraction)
        decision = self.evaluate_candidate(cand)
        cand.status = decision.status
        cand.fail_loud = decision.fail_loud
        if decision.status is RegimeStatus.ACCEPTED:
            self._promote(cand)

    def _promote(self, candidate: RegimeCandidate) -> None:
        own = np.vstack(list(candidate.vectors))
        distances = np.linalg.norm(own - candidate.centroid[None, :], axis=1)
        radius = float(np.percentile(distances, 95) * 1.5) if distances.size else 0.0
        self._promoted_centroids.append(candidate.centroid.copy())
        self._promoted_radii.append(max(radius, 1e-12))
        assert self._gmm is not None
        new_id = int(self._gmm.n_components) + len(self._promoted_centroids) - 1
        logger.info(
            "Regime candidate %d promoted to regime %d (windows=%d episodes=%d)",
            candidate.candidate_id,
            new_id,
            candidate.n_windows,
            candidate.n_episodes,
        )
        self._current_regime = new_id
        self._retired_candidates.append(candidate)
        self._active_candidate = None
        self._episode_open = False
        self._known_streak = 0
