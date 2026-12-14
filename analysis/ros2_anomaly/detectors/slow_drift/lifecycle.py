"""Reference lifecycle: the system's answer to creep.

References are FROZEN between retrainings. The epoch-0 golden set is
immutable after ``bootstrap`` and every retraining candidate is tested
against it too, so slice-wise absorption across cycles cannot happen
silently. State classes:

* regenerable (models, thresholds): NOT serialized here, refit from
  data + config;
* accumulated asset: epoch-0 golden windows + versioned current
  reference;
* sequential: chart states, martingale states, meta-monitor targets , 
  checkpointed via ``snapshot``/``restore``.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence

import numpy as np

from .charts import SequentialChart  # noqa: E402
from .gate import GateDecision, SafeUpdateGate  # noqa: E402


@dataclass(slots=True)
class RetrainOutcome:
    """Result of one retraining request."""

    authorized: bool
    reasons: list[str] = field(default_factory=list)
    version: int = 0


class ReferenceLifecycle:
    """Golden anchor + frozen current reference + safe-update gate.

    Flow: ``bootstrap`` once with the certified-clean windows of the
    deploy (per key metric); then, whenever the periodic fine-tuning
    cycle proposes candidate windows, call ``request_retrain``. Only an
    authorised request advances the version, replaces the frozen
    reference, resets the martingales (alpha-spending) and freezes the
    new targets into the meta-monitor. The epoch-0 anchor never changes.
    """

    def __init__(
        self,
        gate: SafeUpdateGate | None = None,
        target_statistic: Callable[[np.ndarray], float] = np.median,
    ) -> None:
        self.gate = gate if gate is not None else SafeUpdateGate()
        self.target_statistic = target_statistic
        self._epoch0: dict[str, np.ndarray] | None = None
        self._current: dict[str, np.ndarray] | None = None
        self._version = 0
        self._charts: dict[str, SequentialChart] = {}

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def bootstrapped(self) -> bool:
        return self._epoch0 is not None

    @property
    def version(self) -> int:
        return self._version

    @property
    def epoch0(self) -> dict[str, np.ndarray]:
        if self._epoch0 is None:
            raise RuntimeError("lifecycle is not bootstrapped")
        return {k: v.copy() for k, v in self._epoch0.items()}

    @property
    def current_reference(self) -> dict[str, np.ndarray]:
        if self._current is None:
            raise RuntimeError("lifecycle is not bootstrapped")
        return {k: v.copy() for k, v in self._current.items()}

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    @staticmethod
    def _freeze(windows: Mapping[str, Sequence[float]]) -> dict[str, np.ndarray]:
        frozen: dict[str, np.ndarray] = {}
        for metric in sorted(windows):
            arr = np.asarray(windows[metric], dtype=np.float64)
            arr = arr[np.isfinite(arr)]
            if arr.size == 0:
                raise ValueError(f"metric {metric!r} has no finite values")
            arr = arr.copy()
            arr.setflags(write=False)
            frozen[metric] = arr
        return frozen

    def _targets(self, reference: Mapping[str, np.ndarray]) -> dict[str, float]:
        return {m: float(self.target_statistic(v)) for m, v in reference.items()}

    def bootstrap(self, clean_windows: Mapping[str, Sequence[float]]) -> None:
        """Freeze the epoch-0 golden anchor. Callable exactly once."""
        if self._epoch0 is not None:
            raise RuntimeError("epoch-0 anchor is immutable: bootstrap already done")
        self._epoch0 = self._freeze(clean_windows)
        self._current = {k: v for k, v in self._epoch0.items()}
        self._version = 0
        for series, target in self._targets(self._epoch0).items():
            self.gate.meta_monitor.add_target(series, target)

    def request_retrain(
        self,
        candidates: Mapping[str, Sequence[float]],
        consensus_flags: Sequence[bool],
    ) -> RetrainOutcome:
        """Run the safe-update gate; on authorisation swap the frozen
        reference, bump the version and commit (martingale resets +
        meta-monitor targets)."""
        if self._epoch0 is None or self._current is None:
            raise RuntimeError("lifecycle is not bootstrapped")
        decision: GateDecision = self.gate.authorize_retrain(
            candidate_values=candidates,
            current_reference=self._current,
            epoch0_reference=self._epoch0,
            consensus_flags=consensus_flags,
        )
        if not decision.authorized:
            return RetrainOutcome(False, list(decision.reasons), self._version)
        self._current = self._freeze(candidates)
        self._version += 1
        self.gate.commit_retrain(self._targets(self._current))
        return RetrainOutcome(True, [], self._version)

    # ------------------------------------------------------------------
    # Sequential-state checkpointing
    # ------------------------------------------------------------------

    def register_chart(self, name: str, chart: SequentialChart) -> None:
        """Track a chart so its state joins the snapshot/restore cycle."""
        self._charts[name] = chart

    def snapshot(self) -> dict:
        """Checkpoint: asset state (references) + sequential state (charts,
        martingales, meta-monitor). Regenerable models are NOT included:
        they are refit from data + config by contract."""
        return {
            "version": self._version,
            "epoch0": None
            if self._epoch0 is None
            else {k: v.tolist() for k, v in self._epoch0.items()},
            "current_reference": None
            if self._current is None
            else {k: v.tolist() for k, v in self._current.items()},
            "martingales": {
                name: m.get_state() for name, m in self.gate.martingales.items()
            },
            "charts": {
                name: copy.deepcopy(chart.get_state())
                for name, chart in self._charts.items()
            },
            "meta_targets": self.gate.meta_monitor.get_state(),
        }

    def restore(self, snapshot: Mapping) -> None:
        """Inverse of ``snapshot``. Charts and martingales must already be
        registered under the same names (they are regenerable objects whose
        sequential state is what the checkpoint carries)."""
        self._version = int(snapshot["version"])
        epoch0 = snapshot.get("epoch0")
        self._epoch0 = None if epoch0 is None else self._freeze(epoch0)
        current = snapshot.get("current_reference")
        self._current = None if current is None else self._freeze(current)
        for name, state in snapshot.get("martingales", {}).items():
            self.gate.register_martingale(name).set_state(state)
        for name, state in snapshot.get("charts", {}).items():
            if name not in self._charts:
                raise KeyError(f"chart {name!r} not registered before restore")
            self._charts[name].set_state(copy.deepcopy(state))
        self.gate.meta_monitor.set_state(dict(snapshot.get("meta_targets", {})))
