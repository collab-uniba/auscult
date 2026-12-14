"""Unit tests for the scenario YAML parser."""

from __future__ import annotations

from pathlib import Path

import pytest

from baseline_orchestrator.scenario import (
    ControllerSwitch,
    LifecycleTransition,
    OneShotPublish,
    PeriodicPublish,
    Phase,
    Scenario,
    load_scenario,
)


class TestParser:
    def test_minimal_scenario(self, tmp_path: Path):
        p = tmp_path / "s.yaml"
        p.write_text(
            "name: test\n"
            "phases:\n"
            "  - name: wait\n"
            "    duration_seconds: 1.5\n",
            encoding="utf-8",
        )
        sc = load_scenario(p)
        assert sc.name == "test"
        assert len(sc.phases) == 1
        assert sc.phases[0].name == "wait"
        assert sc.phases[0].duration_seconds == 1.5
        assert not sc.loop

    def test_loop_flag(self, tmp_path: Path):
        p = tmp_path / "s.yaml"
        p.write_text(
            "name: loop_test\nloop: true\nphases:\n"
            "  - name: a\n    duration_seconds: 1\n",
            encoding="utf-8",
        )
        sc = load_scenario(p)
        assert sc.loop

    def test_controller_switch(self, tmp_path: Path):
        p = tmp_path / "s.yaml"
        p.write_text(
            """
name: cs
phases:
  - name: p
    duration_seconds: 1
    controller_switches:
      - activate: [a, b]
        deactivate: [c]
        strictness: STRICT
""",
            encoding="utf-8",
        )
        sc = load_scenario(p)
        cs = sc.phases[0].controller_switches[0]
        assert cs.activate == ["a", "b"]
        assert cs.deactivate == ["c"]
        assert cs.strictness == "STRICT"

    def test_lifecycle_transition(self, tmp_path: Path):
        p = tmp_path / "s.yaml"
        p.write_text(
            """
name: lc
phases:
  - name: p
    duration_seconds: 1
    lifecycle_transitions:
      - node: /some_node
        target: Activate
""",
            encoding="utf-8",
        )
        sc = load_scenario(p)
        lc = sc.phases[0].lifecycle_transitions[0]
        assert lc.node == "/some_node"
        # Normalised to lowercase.
        assert lc.target == "activate"

    def test_one_shot(self, tmp_path: Path):
        p = tmp_path / "s.yaml"
        p.write_text(
            """
name: os
phases:
  - name: p
    duration_seconds: 1
    one_shot_publishes:
      - topic: /cmd_vel
        message_type: geometry_msgs.msg.Twist
        fields:
          linear: {x: 0.2}
""",
            encoding="utf-8",
        )
        sc = load_scenario(p)
        os_ = sc.phases[0].one_shot_publishes[0]
        assert os_.topic == "/cmd_vel"
        assert os_.fields == {"linear": {"x": 0.2}}

    def test_periodic_with_list(self, tmp_path: Path):
        p = tmp_path / "s.yaml"
        p.write_text(
            """
name: per
phases:
  - name: p
    duration_seconds: 1
    periodic_publishes:
      - topic: /t
        message_type: std_msgs.msg.String
        period_seconds: 0.5
        fields:
          - {data: a}
          - {data: b}
""",
            encoding="utf-8",
        )
        sc = load_scenario(p)
        per = sc.phases[0].periodic_publishes[0]
        assert per.period_seconds == 0.5
        assert isinstance(per.fields, list)
        assert len(per.fields) == 2

    def test_missing_file_raises(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            load_scenario(tmp_path / "nope.yaml")

    def test_missing_phases_raises(self, tmp_path: Path):
        p = tmp_path / "s.yaml"
        p.write_text("name: empty\n", encoding="utf-8")
        with pytest.raises(ValueError, match="at least one phase"):
            load_scenario(p)

    def test_missing_phase_name_raises(self, tmp_path: Path):
        p = tmp_path / "s.yaml"
        p.write_text(
            "name: s\nphases:\n  - duration_seconds: 1\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="name"):
            load_scenario(p)

    def test_total_duration(self, tmp_path: Path):
        p = tmp_path / "s.yaml"
        p.write_text(
            """
name: d
phases:
  - name: a
    duration_seconds: 10
  - name: b
    duration_seconds: 20
""",
            encoding="utf-8",
        )
        sc = load_scenario(p)
        assert sc.total_duration_seconds() == 30

    def test_bundled_tiago_scenario_parses(self):
        """The bundled TIAGo Pro scenario must be valid YAML."""
        path = (
            Path(__file__).parent.parent
            / "scenarios"
            / "tiago_pro_varied_baseline.yaml"
        )
        sc = load_scenario(path)
        assert sc.name == "tiago_pro_varied_baseline"
        assert len(sc.phases) >= 5  # the real scenario has 7
        # Total duration should be on the order of 15-30 minutes.
        total = sc.total_duration_seconds()
        assert 600 <= total <= 3600

    def test_bundled_smoke_scenario_parses(self):
        path = Path(__file__).parent.parent / "scenarios" / "smoke_test.yaml"
        sc = load_scenario(path)
        assert len(sc.phases) == 3
