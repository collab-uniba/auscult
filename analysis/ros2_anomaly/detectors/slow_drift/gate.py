"""Safe-update gate of the reference lifecycle.

The martingale here is a PRECONDITION OF SAFETY for fine-tuning, not a
trigger of adaptation (declared inversion of the Vovk/Eliades pattern): an alarm BLOCKS the update and protects the frozen
reference from absorbing sub-threshold creep.

Three necessary conditions to authorise a retraining:
(a) every registered martingale (per-node + host) below threshold;
(b) two-window test of the candidate against the CURRENT frozen
    reference AND against the EPOCH-0 golden anchor, both non-drifted,
    for every key metric;
(c) fraction of candidate windows with full-stack consensus (L1 clean,
    L2 p-value high, L3 charts quiet) above the config threshold.

The MetaMonitor watches the succession of frozen targets across
authorised retrainings: a significant monotone trend of the reference
ITSELF is an alarm and blocks further retraining (closes the
slice-absorption loop).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

from ros2_anomaly.stats.conformal import SimpleJumperMartingale, two_window_test  # noqa: E402

from .charts import mann_kendall_test  # noqa: E402


@dataclass(slots=True)
class GateDecision:
    """Outcome of one authorisation request. ``reasons`` lists every
    violated condition (empty iff ``authorized``)."""

    authorized: bool
    reasons: list[str] = field(default_factory=list)


class MetaMonitor:
    """Mann-Kendall on the succession of frozen targets mu0_1, mu0_2, ...

    Each authorised retraining freezes one target per key series; a
    significant monotone trend ACROSS targets means the reference is
    drifting through the cycles even though every single gate passed.

    Default alpha = 0.1: with the two-sided MK test, 4 strictly monotone
    targets give p ~= 0.089, so the design-required minimum of 4 targets
    is actually detectable (alpha = 0.05 would need 5).
    """

    def __init__(self, alpha: float = 0.1, min_targets: int = 4) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0,1), got {alpha}")
        if min_targets < 3:
            raise ValueError(f"min_targets must be >= 3, got {min_targets}")
        self.alpha = float(alpha)
        self.min_targets = int(min_targets)
        self._targets: dict[str, list[float]] = {}

    def add_target(self, series: str, value: float) -> None:
        if not np.isfinite(value):
            raise ValueError(f"target for {series!r} must be finite, got {value}")
        self._targets.setdefault(series, []).append(float(value))

    def targets(self, series: str) -> list[float]:
        return list(self._targets.get(series, []))

    def series_alarm(self, series: str) -> bool:
        targets = self._targets.get(series, [])
        if len(targets) < self.min_targets:
            return False
        p, _ = mann_kendall_test(targets)
        return p < self.alpha

    @property
    def alarms(self) -> list[str]:
        return sorted(s for s in self._targets if self.series_alarm(s))

    @property
    def meta_alarm(self) -> bool:
        return bool(self.alarms)

    def get_state(self) -> dict[str, list[float]]:
        return {k: list(v) for k, v in self._targets.items()}

    def set_state(self, state: dict[str, list[float]]) -> None:
        self._targets = {k: [float(x) for x in v] for k, v in state.items()}


class SafeUpdateGate:
    """Three-condition retraining gate + meta-monitor bookkeeping.

    Martingales (per-node and host) are registered once and fed by the
    caller with the conformal p-values of each closed window; the gate
    only reads their ``triggered`` flag. After an authorised retraining
    the caller MUST invoke ``commit_retrain``: it resets every martingale
    (alpha-spending is inside ``SimpleJumperMartingale``) and freezes the
    new targets into the MetaMonitor.
    """

    def __init__(
        self,
        consensus_threshold: float = 0.9,
        n_bootstrap: int = 200,
        n_sigma: float = 3.0,
        meta_monitor: MetaMonitor | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        if not 0.0 < consensus_threshold <= 1.0:
            raise ValueError(
                f"consensus_threshold must be in (0,1], got {consensus_threshold}"
            )
        self.consensus_threshold = float(consensus_threshold)
        self.n_bootstrap = int(n_bootstrap)
        self.n_sigma = float(n_sigma)
        self.meta_monitor = meta_monitor if meta_monitor is not None else MetaMonitor()
        self._rng = rng if rng is not None else np.random.default_rng()
        self._martingales: dict[str, SimpleJumperMartingale] = {}

    # ------------------------------------------------------------------
    # Martingale registry
    # ------------------------------------------------------------------

    def register_martingale(
        self, name: str, martingale: SimpleJumperMartingale | None = None
    ) -> SimpleJumperMartingale:
        """Register (or lazily create) the martingale watched under ``name``."""
        if name not in self._martingales:
            self._martingales[name] = (
                martingale if martingale is not None else SimpleJumperMartingale()
            )
        return self._martingales[name]

    @property
    def martingales(self) -> dict[str, SimpleJumperMartingale]:
        return dict(self._martingales)

    def update_martingale(self, name: str, pvalue: float) -> float:
        """Feed one conformal p-value to a registered martingale."""
        return self.register_martingale(name).update(pvalue)

    # ------------------------------------------------------------------
    # The gate
    # ------------------------------------------------------------------

    def authorize_retrain(
        self,
        candidate_values: Mapping[str, Sequence[float]],
        current_reference: Mapping[str, Sequence[float]],
        epoch0_reference: Mapping[str, Sequence[float]],
        consensus_flags: Sequence[bool],
    ) -> GateDecision:
        """Evaluate the three gate conditions; never mutates state.

        Args:
            candidate_values: per key metric, the values of the candidate
                windows proposed for retraining.
            current_reference: per key metric, the CURRENT frozen reference.
            epoch0_reference: per key metric, the epoch-0 golden anchor.
            consensus_flags: one boolean per candidate window, True iff the
                window has full-stack consensus (L1 clean, high L2 p-value,
                quiet L3 charts).
        """
        reasons: list[str] = []

        for name in sorted(self._martingales):
            if self._martingales[name].triggered:
                reasons.append(f"martingale_triggered:{name}")

        for metric in sorted(candidate_values):
            candidate = candidate_values[metric]
            for ref_name, reference in (
                ("current", current_reference),
                ("epoch0", epoch0_reference),
            ):
                if metric not in reference:
                    reasons.append(f"missing_reference:{ref_name}:{metric}")
                    continue
                try:
                    result = two_window_test(
                        reference[metric],
                        candidate,
                        n_bootstrap=self.n_bootstrap,
                        n_sigma=self.n_sigma,
                        rng=self._rng,
                    )
                except ValueError as exc:
                    reasons.append(f"two_window_invalid:{ref_name}:{metric}:{exc}")
                    continue
                if result.drifted:
                    reasons.append(f"drift_vs_{ref_name}:{metric}")

        flags = [bool(f) for f in consensus_flags]
        fraction = float(np.mean(flags)) if flags else 0.0
        if fraction < self.consensus_threshold:
            reasons.append(
                f"consensus_below_threshold:{fraction:.3f}<{self.consensus_threshold:.3f}"
            )

        if self.meta_monitor.meta_alarm:
            reasons.append("meta_monitor_alarm:" + ",".join(self.meta_monitor.alarms))

        return GateDecision(authorized=not reasons, reasons=reasons)

    def commit_retrain(self, new_targets: Mapping[str, float]) -> None:
        """Bookkeeping AFTER a successful authorisation + refit: reset all
        martingales (threshold doubles: alpha-spending) and freeze the new
        targets into the MetaMonitor."""
        for martingale in self._martingales.values():
            martingale.reset()
        for series in sorted(new_targets):
            self.meta_monitor.add_target(series, float(new_targets[series]))
