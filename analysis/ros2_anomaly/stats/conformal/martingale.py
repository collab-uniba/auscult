"""Conformal test martingale: the drift monitor and safe-update gate.

Simple Jumper betting (Vovk et al. 2021): three betting
states eps in {-1, 0, +1} with f_eps(p) = 1 + eps*(p - 0.5); capital is
split across states, a fraction J "jumps" to the uniform mixture each
step. Under exchangeability of the p-value stream the total capital S_n
is a martingale, and Ville's inequality gives
P(exists n: S_n >= c) <= 1/c.

Two semantics are critical for the design:

* Alarm on the RUNNING MAXIMUM, not the current value: some conformity
  measures show capital decay after the changed distribution becomes
  the new normal (Vovk, fig. 3); the accumulated evidence must not be
  forgotten.
* Alpha-spending across resets: after r authorised resets the threshold
  is c_r = c * 2^r, so the lifetime false-alarm budget is
  sum_r 1/c_r <= 2/c and the guarantee survives repeated fine-tuning
  cycles (a flat reset would make the bound R/c, unbounded in R).

Caveat: the exchangeability protocol
requires the online conformal scheme (calibration grows only through
gated admissions); with a frozen shared calibration set the guarantee
is approximate and the false-block rate must be measured empirically.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class MartingaleState:
    """Snapshot of a martingale for checkpointing (state class:
    sequential)."""
    capital: float
    max_capital: float
    n_updates: int
    n_resets: int
    shares: tuple[float, float, float]


class SimpleJumperMartingale:
    """Simple Jumper conformal test martingale with alpha-spending resets.

    Usage: one instance per (node) or per (host lane). Feed the conformal
    p-value of each closed window via ``update``; read ``triggered`` to
    know whether the accumulated evidence crossed the current threshold.
    The reference lifecycle calls ``reset`` ONLY after an authorised
    fine-tuning.
    """

    _EPSILONS = (-1.0, 0.0, 1.0)

    def __init__(self, jump: float = 0.01, threshold: float = 100.0) -> None:
        if not 0.0 < jump < 1.0:
            raise ValueError(f"jump must be in (0,1), got {jump}")
        if threshold <= 1.0:
            raise ValueError(f"threshold must exceed 1, got {threshold}")
        self.jump = float(jump)
        self.base_threshold = float(threshold)
        self._shares = [1.0 / 3.0] * 3
        self._capital = 1.0
        self._max_capital = 1.0
        self._n_updates = 0
        self._n_resets = 0

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def capital(self) -> float:
        return self._capital

    @property
    def max_capital(self) -> float:
        """Running maximum: the alarm statistic."""
        return self._max_capital

    @property
    def n_resets(self) -> int:
        return self._n_resets

    @property
    def current_threshold(self) -> float:
        """Alpha-spending schedule: c_r = c * 2^r."""
        return self.base_threshold * (2.0 ** self._n_resets)

    @property
    def triggered(self) -> bool:
        return self._max_capital >= self.current_threshold

    # ------------------------------------------------------------------
    # Core
    # ------------------------------------------------------------------

    def update(self, pvalue: float) -> float:
        """Consume one conformal p-value; returns the new capital."""
        if not 0.0 <= pvalue <= 1.0:
            raise ValueError(f"pvalue must be in [0,1], got {pvalue}")
        total = sum(self._shares)
        jumped = [
            (1.0 - self.jump) * share + self.jump * total / 3.0
            for share in self._shares
        ]
        bets = [1.0 + eps * (pvalue - 0.5) for eps in self._EPSILONS]
        self._shares = [share * bet for share, bet in zip(jumped, bets)]
        self._capital = sum(self._shares)
        self._max_capital = max(self._max_capital, self._capital)
        self._n_updates += 1
        return self._capital

    def reset(self) -> None:
        """Authorised reset after gated fine-tuning: capital back to 1,
        threshold doubled (alpha-spending). Never call on an alarm that
        was not resolved by an authorised retraining."""
        self._shares = [1.0 / 3.0] * 3
        self._capital = 1.0
        self._max_capital = 1.0
        self._n_resets += 1

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def get_state(self) -> MartingaleState:
        return MartingaleState(
            capital=self._capital,
            max_capital=self._max_capital,
            n_updates=self._n_updates,
            n_resets=self._n_resets,
            shares=tuple(self._shares),
        )

    def set_state(self, state: MartingaleState) -> None:
        if len(state.shares) != 3:
            raise ValueError("state.shares must have 3 entries")
        self._shares = list(state.shares)
        self._capital = float(state.capital)
        self._max_capital = float(state.max_capital)
        self._n_updates = int(state.n_updates)
        self._n_resets = int(state.n_resets)
