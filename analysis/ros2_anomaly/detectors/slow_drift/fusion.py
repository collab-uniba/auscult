"""L1 + L2 + L3 fusion in e-values.

Per node, per window: the L1 flag count becomes a binomial likelihood-
ratio e-value, the L2 conformal p-value goes through the declared p-to-e
calibrator (documented power loss), and the L3 martingale capital IS an
e-process and is used directly. The three merge by arithmetic mean
(valid under arbitrary dependence); the cross-node system verdict is
e-BH over the per-node e-values.

A missing level contributes nothing (mean over the available levels):
better than padding with e = 1, which would only dilute without adding
validity: the mean of any subset of e-values is still an e-value.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import numpy as np

from ros2_anomaly.stats.conformal import (binomial_evalue, e_benjamini_hochberg, mean_evalue, p_to_e_calibrator)


@dataclass(slots=True)
class NodeEvidence:
    """Evidence for one node in one window. Any level may be absent."""

    l1_flags: tuple[int, int] | None = None  # (n_flagged, n_cells)
    l2_pvalue: float | None = None
    l3_capital: float | None = None  # current martingale capital (e-process)


@dataclass(slots=True)
class FusionResult:
    """Per-window verdict: e-value per node + e-BH rejection set."""

    node_evalues: dict[str, float] = field(default_factory=dict)
    level_evalues: dict[str, dict[str, float]] = field(default_factory=dict)
    rejected: list[str] = field(default_factory=list)


class LevelFusion:
    """Merge per-level evidence into per-node e-values + system verdict.

    Args:
        alpha: e-BH FDR level for the cross-node verdict.
        l1_baseline_rate: nominal per-cell flag rate of L1, either one
            float for every node or a per-node mapping (estimated on the
            golden set).
        evalue_cap: numerical cap applied to every e-value.
    """

    def __init__(
        self,
        alpha: float = 0.1,
        l1_baseline_rate: float | Mapping[str, float] = 0.05,
        evalue_cap: float = 1e6,
    ) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0,1), got {alpha}")
        self.alpha = float(alpha)
        self.l1_baseline_rate = l1_baseline_rate
        self.evalue_cap = float(evalue_cap)

    def _baseline_rate(self, node: str) -> float:
        if isinstance(self.l1_baseline_rate, Mapping):
            return float(self.l1_baseline_rate[node])
        return float(self.l1_baseline_rate)

    def node_evalue(self, node: str, evidence: NodeEvidence) -> dict[str, float]:
        """Per-level e-values of one node. Empty dict if no evidence."""
        levels: dict[str, float] = {}
        if evidence.l1_flags is not None:
            n_flagged, n_cells = evidence.l1_flags
            levels["l1"] = binomial_evalue(
                n_flagged, n_cells, self._baseline_rate(node), cap=self.evalue_cap
            )
        if evidence.l2_pvalue is not None:
            levels["l2"] = p_to_e_calibrator(evidence.l2_pvalue, cap=self.evalue_cap)
        if evidence.l3_capital is not None:
            capital = float(evidence.l3_capital)
            if capital < 0.0 or not np.isfinite(capital):
                raise ValueError(f"l3_capital must be finite and >= 0, got {capital}")
            levels["l3"] = min(capital, self.evalue_cap)
        return levels

    def fuse_window(self, evidence: Mapping[str, NodeEvidence]) -> FusionResult:
        """Fuse one window of evidence across all nodes."""
        result = FusionResult()
        if not evidence:
            return result
        nodes = sorted(evidence)
        for node in nodes:
            levels = self.node_evalue(node, evidence[node])
            result.level_evalues[node] = levels
            result.node_evalues[node] = (
                mean_evalue(list(levels.values())) if levels else 1.0
            )
        mask = e_benjamini_hochberg(
            [result.node_evalues[n] for n in nodes], alpha=self.alpha
        )
        result.rejected = [n for n, r in zip(nodes, mask) if r]
        return result
