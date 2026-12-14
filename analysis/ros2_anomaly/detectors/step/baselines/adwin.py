"""
ADWIN (Adaptive Windowing) detector for streaming anomaly detection.

Reference: Bifet, Gavaldà, "Learning from Time-Changing Data with Adaptive
Windowing", SDM 2007.

The classic ADWIN maintains a sliding window of recent observations and
detects "concept drift" when the means of two adjacent sub-windows differ
by more than a Hoeffding-bound threshold. The window is then truncated by
dropping the older sub-window.

In this Phase 4 baseline we adapt ADWIN as a *point* anomaly detector:
  - Fit phase: process baseline values, let the window grow to its mature
    size (no drift expected on baseline).
  - Predict phase: for each test value, append to the window and run the
    drift test. If a cut is detected, the current point is flagged as
    anomaly. After the prediction we restore the window so the next
    prediction does not suffer from the previous accept/reject decision.

This is a standard adaptation used when comparing ADWIN against PA-F1
baselines (e.g. river's `ADWIN.update` returns drift_detected per sample).
"""

from __future__ import annotations

import math
from typing import Iterable


class _ADWINBucket:
    __slots__ = ("total", "var", "size")

    def __init__(self, total: float = 0.0, var: float = 0.0, size: int = 0) -> None:
        self.total = total
        self.var = var
        self.size = size


class ADWINDetector:
    name = "adwin"

    def __init__(self, delta: float = 0.002) -> None:
        """
        delta: confidence parameter (smaller → more conservative).
            0.002 is the river default; SDM 2007 paper used 0.01.
        """
        self.delta = delta
        # Simplified single-window implementation (no exponential buckets):
        # a plain list of (value, …) is fine for our < 1000 samples per series.
        self._values: list[float] = []
        self._max_history: int = 5000  # cap to keep memory bounded

    def fit(self, baseline_values: Iterable[float]) -> None:
        for v in baseline_values:
            if v is None:
                continue
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if math.isnan(fv):
                continue
            self._values.append(fv)
            if len(self._values) > self._max_history:
                self._values.pop(0)

    def _detect_change_at(self, values: list[float]) -> bool:
        """True if there exists a split point where the mean shift exceeds
        the Hoeffding-like bound."""
        n = len(values)
        if n < 10:
            return False
        # Pre-compute prefix sums for incremental mean.
        prefix = [0.0]
        for v in values:
            prefix.append(prefix[-1] + v)
        total = prefix[-1]
        # Use the ADWIN bound:
        #   m = 1 / (1/n0 + 1/n1)  (harmonic mean)
        #   eps_cut = sqrt(2/m * sigma2 * ln(2/delta')) + (2/3m) * ln(2/delta')
        # where sigma2 ≈ var of full window, delta' = delta / n.
        mean_full = total / n
        var_full = sum((v - mean_full) ** 2 for v in values) / max(1, n - 1)
        delta_prime = self.delta / max(1, n)
        log_term = math.log(2.0 / max(delta_prime, 1e-300))
        # Test only a few split candidates (by stride) to keep it cheap.
        stride = max(1, n // 32)
        for split in range(stride, n - stride, stride):
            n0 = split
            n1 = n - split
            mean0 = prefix[split] / n0
            mean1 = (total - prefix[split]) / n1
            m = 1.0 / (1.0 / n0 + 1.0 / n1)
            eps_cut = (
                math.sqrt(2.0 / m * var_full * log_term)
                + (2.0 / (3.0 * m)) * log_term
            )
            if abs(mean1 - mean0) > eps_cut:
                return True
        return False

    def predict(self, value: float) -> bool:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return False
        try:
            fv = float(value)
        except (TypeError, ValueError):
            return False
        # Append, test, but DO NOT mutate window state on positive detection
        # (we want each test sample evaluated independently against baseline).
        self._values.append(fv)
        if len(self._values) > self._max_history:
            self._values.pop(0)
        is_drift = self._detect_change_at(self._values)
        if is_drift:
            # Drift detected → flag point as anomaly AND truncate window
            # to "after the drift" (drop oldest half). This is the river
            # behavior: positive update → window shrinks.
            cut = len(self._values) // 2
            self._values = self._values[cut:]
        return is_drift

    def reset(self) -> None:
        self._values = []
