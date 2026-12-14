"""
Adaptation policy: per-window state machine over gate + pool outputs.

Decision semantics (three-way policy plus
the unknown-regime state):

  ANOMALY        score above the regime threshold, regime known, drift
                 trigger not persistent -> alert, NO adaptation.
  REGIME_CHANGE  the gate stably assigns (>= min_duration, enforced inside
                 RegimeGate) a different KNOWN regime -> pool routing
                 switches, drift state reset, grace period starts.
  DRIFT_SLOW     persistent drift trigger on the score margin, same regime,
                 score below threshold -> recalibrate scaler + threshold of
                 the current member using ONLY gated windows (score below
                 threshold AND L1-clean at the time they were observed):
                 anti self-poisoning, an update can never learn from a
                 window the detector itself found suspicious.
  UNKNOWN_REGIME gate stably UNKNOWN -> fusion alerts are SUSPENDED (an
                 informational `suppressed` flag is kept for windows that
                 would have alerted); L1-clean windows accumulate in a
                 candidate buffer; after `unknown_min_windows` clean windows
                 a CHALLENGER member is fitted on the buffer. Promotion to
                 champion is an explicit API (`promote_challenger`), never
                 automatic.
  NOMINAL        everything else.

Drift trigger: ADWIN, reused via import from ros2_anomaly/detectors/step/baselines/adwin.py
(no reimplementation), fed with the margin score - threshold so the
statistic stays comparable across pool members with different score scales.
"Persistent" = at least `drift_persistence` triggers within the last
`drift_horizon` windows: a point anomaly fires ADWIN at most once (the
window is truncated on detection), a sustained shift keeps re-firing.
A window that is above threshold with a PERSISTENT drift trigger is still
classified ANOMALY: drift evidence alone never silences an alert (only the
UNKNOWN state suspends alerts).

Regime-transition grace: alerts are also suppressed (decision NOMINAL,
suppressed=True) while the gate has a pending KNOWN-regime candidate
(hysteresis in progress) and for `grace_windows` windows after an accepted
switch: transition windows are routed to the wrong regime's model by
construction (the L1-style grace period). A pending UNKNOWN candidate does
NOT suppress: an unknown blip is as likely an anomaly, the score decides.
"""

from __future__ import annotations

import json
from collections import defaultdict, deque
from enum import Enum

import pandas as pd

from ros2_anomaly.detectors.step.baselines.adwin import ADWINDetector  # noqa: E402

from ros2_anomaly.detectors.slow_drift.adaptation.regime import UNKNOWN  # noqa: E402


class Decision(str, Enum):
    NOMINAL = "NOMINAL"
    ANOMALY = "ANOMALY"
    REGIME_CHANGE = "REGIME_CHANGE"
    DRIFT_SLOW = "DRIFT_SLOW"
    UNKNOWN_REGIME = "UNKNOWN_REGIME"


class AdaptationPolicy:
    """Per-window decision state machine (see module doc for the rules)."""

    def __init__(
        self,
        pool=None,
        drift_detector=None,
        drift_horizon: int = 10,
        drift_persistence: int = 2,
        grace_windows: int = 2,
        unknown_min_windows: int = 30,
        recal_min_windows: int = 20,
        recal_buffer_windows: int = 60,
        clean_threshold: float = 1.0,
    ) -> None:
        """
        Args:
            pool: RegimePool (or None: adaptation actions become no-ops that
                are still logged). Duck-typed: needs recalibrate() and
                fit_challenger().
            drift_detector: object with predict(value)->bool (and optional
                reset()). Default: ADWIN from ros2_anomaly.detectors.step.baselines.adwin.
            drift_horizon / drift_persistence: "persistent drift" = at least
                `drift_persistence` triggers in the last `drift_horizon`
                windows.
            grace_windows: alert-suppression windows after a regime switch.
            unknown_min_windows: clean windows buffered in UNKNOWN before a
                challenger is fitted (M of the spec, default 30).
            recal_min_windows / recal_buffer_windows: minimum gated windows
                needed to recalibrate on DRIFT_SLOW / retention per member.
            clean_threshold: minimum L1 clean_fraction for a window to count
                as clean. Windows with no L1 information (clean_fraction
                None) are treated as clean (L1 gating is optional input).
        """
        self.pool = pool
        self.drift_detector = drift_detector if drift_detector is not None else ADWINDetector()
        self.drift_horizon = int(drift_horizon)
        self.drift_persistence = int(drift_persistence)
        self.grace_windows = int(grace_windows)
        self.unknown_min_windows = int(unknown_min_windows)
        self.recal_min_windows = int(recal_min_windows)
        self.recal_buffer_windows = int(recal_buffer_windows)
        self.clean_threshold = float(clean_threshold)

        self._drift_history: deque[bool] = deque(maxlen=self.drift_horizon)
        self._gated: dict[int, deque] = defaultdict(
            lambda: deque(maxlen=self.recal_buffer_windows)
        )
        self._unknown_rows: list[pd.DataFrame] = []
        self._episode_challenger: int | None = None
        self._prev_known_regime: int | None = None
        self._last_regime: int | None = None
        self._grace_left = 0
        self.alerts_suspended = False
        self._records: list[dict] = []

    # -- helpers ---------------------------------------------------------------

    def _reset_drift(self) -> None:
        self._drift_history.clear()
        if hasattr(self.drift_detector, "reset"):
            self.drift_detector.reset()

    def _maybe_fit_challenger(self) -> str:
        if (
            self.pool is None
            or self._episode_challenger is not None
            or len(self._unknown_rows) < self.unknown_min_windows
        ):
            return ""
        rows = pd.concat(self._unknown_rows)
        self._episode_challenger = int(self.pool.fit_challenger(rows))
        return f"challenger_fitted:{self._episode_challenger}"

    def _maybe_recalibrate(self, member: int | None) -> str:
        if member is None:
            return "recalibration_deferred:no_member"
        buffered = self._gated.get(int(member), ())
        if self.pool is None or len(buffered) < self.recal_min_windows:
            return "recalibration_deferred:insufficient_gated_windows"
        rows = pd.concat(list(buffered))
        new_thr = float(self.pool.recalibrate(int(member), rows))
        self._gated[int(member)].clear()
        self._reset_drift()
        return f"recalibrated:member={member},threshold={new_thr:.6g}"

    # -- main step -------------------------------------------------------------

    def step(
        self,
        window_id: int,
        score: float,
        threshold: float,
        regime: int,
        member: int | None = None,
        nll: float = float("nan"),
        clean_fraction: float | None = None,
        pending_known_switch: bool = False,
        x_row: pd.DataFrame | None = None,
    ) -> dict:
        """
        Consume one window and return the decision record.

        Args:
            score / threshold: L2 score and its regime threshold (pool).
            regime: hysteresis-stable gate label (UNKNOWN = -1).
            member: pool member that produced the score.
            nll: gate NLL of the window (logged only).
            clean_fraction: fraction of L1-clean series in the window
                (None = no L1 info, treated as clean).
            pending_known_switch: gate hysteresis is accumulating a KNOWN
                candidate different from the current regime.
            x_row: 1-row raw (imputed, un-normalized) window DataFrame;
                needed for the adaptation actions (recalibration buffer,
                unknown-regime candidate buffer). None disables them.
        """
        score, threshold = float(score), float(threshold)
        clean = clean_fraction is None or float(clean_fraction) >= self.clean_threshold
        margin = score - threshold
        trigger = bool(self.drift_detector.predict(margin))
        self._drift_history.append(trigger)
        persistent = sum(self._drift_history) >= self.drift_persistence
        over = score > threshold

        alert = False
        suppressed = False
        action = ""

        if regime == UNKNOWN:
            decision = Decision.UNKNOWN_REGIME
            self.alerts_suspended = True
            suppressed = over  # informational: would have alerted
            if clean and x_row is not None:
                self._unknown_rows.append(x_row)
            action = self._maybe_fit_challenger()
        else:
            if self.alerts_suspended:  # back to a known regime
                self.alerts_suspended = False
                self._unknown_rows = []
                self._episode_challenger = None
            switched = (
                self._prev_known_regime is not None
                and regime != self._prev_known_regime
            )
            if switched:
                decision = Decision.REGIME_CHANGE
                action = f"switch:{self._prev_known_regime}->{regime}"
                self._grace_left = self.grace_windows
                self._reset_drift()
            elif over:
                if pending_known_switch or self._grace_left > 0:
                    decision = Decision.NOMINAL
                    suppressed = True
                    action = "alert_suppressed:" + (
                        "pending_switch" if pending_known_switch else "grace"
                    )
                else:
                    decision = Decision.ANOMALY
                    alert = True
            elif persistent:
                decision = Decision.DRIFT_SLOW
                action = self._maybe_recalibrate(member)
            else:
                decision = Decision.NOMINAL
            if not switched and self._grace_left > 0:
                self._grace_left -= 1
            self._prev_known_regime = int(regime)
            # Gated buffer (anti self-poisoning): only known-regime windows
            # below threshold AND clean at observation time may ever be used
            # for recalibration.
            if not over and clean and x_row is not None and member is not None:
                self._gated[int(member)].append(x_row)

        self._last_regime = int(regime)
        rec = {
            "window_id": int(window_id),
            "decision": decision.value,
            "alert": alert,
            "score": score,
            "threshold": threshold,
            "regime": int(regime),
            "member": None if member is None else int(member),
            "nll": float(nll),
            "clean_fraction": None if clean_fraction is None else float(clean_fraction),
            "clean": clean,
            "drift_trigger": trigger,
            "drift_persistent": persistent,
            "suppressed": suppressed,
            "action": action,
        }
        self._records.append(rec)
        return rec

    # -- explicit APIs ---------------------------------------------------------

    def promote_challenger(self, challenger_id: int, regime_label: int) -> None:
        """Explicit champion promotion (passthrough to the pool)."""
        if self.pool is None:
            raise RuntimeError("no pool attached")
        self.pool.promote_challenger(challenger_id, regime_label)

    # -- exports ---------------------------------------------------------------

    @property
    def decisions(self) -> pd.DataFrame:
        """All decision records as a DataFrame (exportable, l3_decisions.csv)."""
        return pd.DataFrame(self._records)

    def decision_counts(self) -> dict[str, int]:
        counts = {d.value: 0 for d in Decision}
        for r in self._records:
            counts[r["decision"]] += 1
        return counts

    def to_json(self, **json_kwargs) -> str:
        """Serialize the policy state snapshot (the policy.json contract)."""
        state = {
            "schema": "l3-policy-state-v1",
            "current_regime": self._last_regime,
            "alerts_suspended": self.alerts_suspended,
            "grace_left": self._grace_left,
            "unknown_buffer_windows": len(self._unknown_rows),
            "episode_challenger": self._episode_challenger,
            "gated_buffer_windows": {str(k): len(v) for k, v in self._gated.items()},
            "drift": {
                "detector": type(self.drift_detector).__name__,
                "horizon": self.drift_horizon,
                "persistence": self.drift_persistence,
                "recent_triggers": int(sum(self._drift_history)),
            },
            "params": {
                "grace_windows": self.grace_windows,
                "unknown_min_windows": self.unknown_min_windows,
                "recal_min_windows": self.recal_min_windows,
                "recal_buffer_windows": self.recal_buffer_windows,
                "clean_threshold": self.clean_threshold,
            },
            "decision_counts": self.decision_counts(),
            "n_windows": len(self._records),
            "pool": self.pool.summary() if self.pool is not None else None,
        }
        json_kwargs.setdefault("indent", 2)
        return json.dumps(state, **json_kwargs)
