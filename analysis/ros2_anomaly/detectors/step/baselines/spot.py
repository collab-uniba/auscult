"""
SPOT detector (Streaming Peaks Over Threshold), simplified.

Reference: Siffer, Fouque, Termier, Largouet, "Anomaly Detection in Streams
with Extreme Value Theory", KDD 2017.

The full SPOT algorithm fits a Generalized Pareto Distribution (GPD) to the
tail above an initial threshold u, then sets the alarm threshold z_q so that
P(X > z_q) = q (very small, e.g. 1e-3). When new points arrive that are
anomalies (above z_q), they're flagged but NOT used to update the model.
The drift-aware variant (DSPOT) detrends with a moving average first.

This is a SIMPLIFIED implementation:
  - No drift detrending (we use the static SPOT, suitable when baseline phase
    is short; the per-session baseline already controls drift).
  - GPD shape & scale fitted with method-of-moments instead of MLE
    (robust on small samples, used by some open-source SPOT implementations).
  - One-tailed (only positive deviations from u). Many ROS metrics are
    "high-is-bad" (cb_mean_us up = slow, cpu_pct up = stress) so this is
    appropriate. For two-tailed, instantiate two SPOTs.

The alarm probability `q` controls FPR: smaller q → fewer alarms. Default
q=1e-3 is the standard from the SPOT paper.
"""

from __future__ import annotations

import math
from typing import Iterable


def _gpd_pot_mom(excesses: list[float]) -> tuple[float, float]:
    """
    Method-of-moments estimator for GPD(shape, scale) on excesses (X - u, > 0).
    Returns (gamma, sigma).

    Closed form (Hosking-Wallis):
      mean = m1, var = m2
      gamma = 0.5 * (1 - m1**2 / m2)
      sigma = m1 * (1 - gamma)
    """
    n = len(excesses)
    if n < 5:
        # Too few samples: fall back to "no tail", treat as exponential
        m1 = sum(excesses) / max(1, n)
        return 0.0, max(m1, 1e-9)
    m1 = sum(excesses) / n
    m2 = sum((e - m1) ** 2 for e in excesses) / max(1, n - 1)
    if m2 < 1e-12:
        return 0.0, max(m1, 1e-9)
    gamma = 0.5 * (1.0 - m1 * m1 / m2)
    sigma = m1 * (1.0 - gamma)
    if sigma <= 0:
        sigma = max(m1, 1e-9)
    return gamma, sigma


class SPOTDetector:
    name = "spot"

    def __init__(
        self,
        q: float = 1e-3,
        initial_threshold_quantile: float = 0.98,
    ) -> None:
        """
        q: alarm probability (smaller → fewer alarms, more conservative).
        initial_threshold_quantile: u is the q-quantile of the baseline
            (default 0.98 = top 2% of baseline samples define the "tail").
        """
        self.q = q
        self.uq = initial_threshold_quantile
        self.u: float | None = None       # Initial threshold u
        self.zq: float | None = None      # Final alarm threshold
        self._n_baseline: int = 0          # Total baseline samples
        self._n_excesses: int = 0          # Number of baseline excesses (above u)
        self._gamma: float = 0.0
        self._sigma: float = 1.0

    def fit(self, baseline_values: Iterable[float]) -> None:
        vals = [float(v) for v in baseline_values
                if v is not None and not math.isnan(v)]
        n = len(vals)
        if n < 50:
            # Too few samples for tail estimation. Fallback: max + safety margin.
            self.u = None
            self.zq = max(vals) + 3.0 * (max(vals) - min(vals) + 1e-9) if vals else None
            return
        self._n_baseline = n
        sv = sorted(vals)
        idx = int(self.uq * n)
        idx = min(max(idx, 0), n - 1)
        self.u = sv[idx]
        excesses = [v - self.u for v in vals if v > self.u]
        self._n_excesses = len(excesses)
        if self._n_excesses < 5:
            # Tail too sparse: fall back to a simple max-based threshold.
            self.zq = max(vals) + 3.0 * (max(vals) - min(vals) + 1e-9)
            return
        gamma, sigma = _gpd_pot_mom(excesses)
        self._gamma = gamma
        self._sigma = sigma
        # Inverted GPD CDF: P(X > z) = (Nu/n) * (1 + gamma * (z-u)/sigma)^(-1/gamma)
        # Solve for z given P = q:
        #   (qn/Nu) = (1 + gamma * (z-u)/sigma)^(-1/gamma)
        ratio = (self.q * n) / max(1, self._n_excesses)
        if abs(gamma) < 1e-9:
            # Exponential limit (gamma → 0): z = u + sigma * ln(Nu / (qn))
            self.zq = self.u + sigma * math.log(1.0 / max(ratio, 1e-30))
        else:
            try:
                self.zq = self.u + (sigma / gamma) * (ratio ** (-gamma) - 1.0)
            except (ValueError, OverflowError):
                self.zq = self.u + 3.0 * sigma

    def predict(self, value: float) -> bool:
        if self.zq is None:
            return False
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return False
        return float(value) > self.zq

    def reset(self) -> None:
        self.u = None
        self.zq = None
        self._n_baseline = 0
        self._n_excesses = 0
        self._gamma = 0.0
        self._sigma = 1.0
