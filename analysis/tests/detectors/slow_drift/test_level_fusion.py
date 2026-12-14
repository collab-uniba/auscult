"""Tests for the L1+L2+L3 e-value fusion (fusion.py)."""

from __future__ import annotations

import numpy as np
import pytest

from ros2_anomaly.detectors.slow_drift.fusion import FusionResult, LevelFusion, NodeEvidence


class TestNodeEvalue:
    def test_all_three_levels_present(self):
        fusion = LevelFusion(l1_baseline_rate=0.05)
        levels = fusion.node_evalue(
            "n", NodeEvidence(l1_flags=(8, 16), l2_pvalue=0.01, l3_capital=250.0)
        )
        assert set(levels) == {"l1", "l2", "l3"}
        assert levels["l1"] > 1.0
        assert levels["l2"] == pytest.approx(5.0)  # 1 / (2 sqrt(0.01))
        assert levels["l3"] == 250.0

    def test_missing_levels_are_omitted_not_padded(self):
        fusion = LevelFusion()
        levels = fusion.node_evalue("n", NodeEvidence(l3_capital=40.0))
        assert set(levels) == {"l3"}
        result = fusion.fuse_window({"n": NodeEvidence(l3_capital=40.0)})
        assert result.node_evalues["n"] == pytest.approx(40.0)

    def test_no_evidence_gives_neutral_evalue(self):
        fusion = LevelFusion()
        result = fusion.fuse_window({"n": NodeEvidence()})
        assert result.node_evalues["n"] == 1.0
        assert result.rejected == []

    def test_per_node_baseline_rates(self):
        fusion = LevelFusion(l1_baseline_rate={"a": 0.05, "b": 0.2})
        ev_a = fusion.node_evalue("a", NodeEvidence(l1_flags=(6, 16)))
        ev_b = fusion.node_evalue("b", NodeEvidence(l1_flags=(6, 16)))
        assert ev_a["l1"] > ev_b["l1"]  # same count, rarer baseline: more surprise

    def test_invalid_capital_rejected(self):
        fusion = LevelFusion()
        with pytest.raises(ValueError):
            fusion.node_evalue("n", NodeEvidence(l3_capital=-1.0))

    def test_capital_is_capped(self):
        fusion = LevelFusion(evalue_cap=1e6)
        levels = fusion.node_evalue("n", NodeEvidence(l3_capital=1e9))
        assert levels["l3"] == 1e6


class TestFuseWindow:
    def nominal_evidence(self, rng, nodes):
        return {
            n: NodeEvidence(
                l1_flags=(0, 16),
                l2_pvalue=float(rng.uniform(0.2, 1.0)),
                l3_capital=float(rng.uniform(0.5, 1.5)),
            )
            for n in nodes
        }

    def test_nominal_window_no_rejection(self):
        rng = np.random.default_rng(0)
        fusion = LevelFusion(alpha=0.1)
        result = fusion.fuse_window(self.nominal_evidence(rng, ["a", "b", "c", "d"]))
        assert result.rejected == []
        assert all(e < 5.0 for e in result.node_evalues.values())

    def test_anomalous_node_rejected_others_spared(self):
        rng = np.random.default_rng(1)
        evidence = self.nominal_evidence(rng, ["a", "b", "c"])
        evidence["bad"] = NodeEvidence(
            l1_flags=(8, 16), l2_pvalue=0.002, l3_capital=800.0
        )
        result = LevelFusion(alpha=0.1).fuse_window(evidence)
        assert result.rejected == ["bad"]

    def test_empty_window(self):
        result = LevelFusion().fuse_window({})
        assert isinstance(result, FusionResult)
        assert result.node_evalues == {}
        assert result.rejected == []

    def test_legitimate_regime_change_does_not_alarm(self):
        """A workload change seen by every node: per-regime calibration
        keeps the p-values nominal and the capitals near 1; the fusion must
        stay silent even though ALL nodes moved together."""
        rng = np.random.default_rng(2)
        fusion = LevelFusion(alpha=0.1)
        for _ in range(30):  # 30 windows across the regime change
            result = fusion.fuse_window(self.nominal_evidence(rng, ["a", "b", "c", "d", "e"]))
            assert result.rejected == []
