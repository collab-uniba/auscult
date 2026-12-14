"""
Plain Z-score detector: simplest possible SotA baseline.

For each value v, computes the Z = (v - mean) / std using statistics from
the BASELINE phase. Flags if |Z| > threshold (default 3.0).

Robust variant uses median/MAD (set k_threshold to a multiplier of MAD).
"""

from __future__ import annotations

import math
from typing import Iterable


class ZScoreDetector:
    name = "zscore"

    def __init__(self, k_threshold: float = 3.0, use_robust: bool = False) -> None:
        """
        k_threshold: number of standard deviations (or MAD units) for the alarm.
            3.0 ≈ 0.27% expected FPR under Gaussian. Standard textbook default.
        use_robust: if True, use median/MAD instead of mean/std.
            Default False (mean/std), matching most "vanilla Z-score" baselines.
        """
        self.k_threshold = k_threshold
        self.use_robust = use_robust
        self._center: float | None = None
        self._scale: float | None = None  # std or MAD

    def fit(self, baseline_values: Iterable[float]) -> None:
        vals = [float(v) for v in baseline_values
                if v is not None and not math.isnan(v)]
        if len(vals) < 2:
            self._center = None
            self._scale = None
            return
        if self.use_robust:
            sv = sorted(vals)
            n = len(sv)
            self._center = sv[n // 2] if n % 2 == 1 else 0.5 * (sv[n // 2 - 1] + sv[n // 2])
            devs = sorted(abs(v - self._center) for v in vals)
            mad = devs[n // 2] if n % 2 == 1 else 0.5 * (devs[n // 2 - 1] + devs[n // 2])
            # Scale MAD by 1.4826 to be consistent with Gaussian std
            self._scale = max(1.4826 * mad, 1e-9)
        else:
            mu = sum(vals) / len(vals)
            var = sum((v - mu) ** 2 for v in vals) / max(1, len(vals) - 1)
            self._center = mu
            self._scale = max(math.sqrt(var), 1e-9)

    def predict(self, value: float) -> bool:
        if self._center is None or self._scale is None:
            return False
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return False
        z = (float(value) - self._center) / self._scale
        return abs(z) > self.k_threshold

    def reset(self) -> None:
        self._center = None
        self._scale = None
