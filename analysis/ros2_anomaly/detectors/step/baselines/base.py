"""
Common interface for SotA baselines used in Phase 4.

Each detector implements the same protocol so the runner can iterate over
them uniformly. A "detector" is per-series: one instance per (node,metric)
key. The runner aggregates across series with a K threshold (same as L1).
"""

from __future__ import annotations

from typing import Iterable, Protocol, runtime_checkable


@runtime_checkable
class SeriesDetector(Protocol):
    """Per-series anomaly detector with fit-on-baseline / predict-on-test API."""

    name: str  # e.g. "zscore", "spot", "adwin"

    def fit(self, baseline_values: Iterable[float]) -> None:
        """Calibrate the detector on the baseline samples (no anomaly)."""
        ...

    def predict(self, value: float) -> bool:
        """Return True if `value` is an anomaly (one-shot, online)."""
        ...

    def reset(self) -> None:
        """Reset internal state to pre-fit. Optional for stateless detectors."""
        ...
