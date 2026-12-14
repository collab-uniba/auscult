"""Unit tests for ScenarioRunner in mock mode (no ROS needed)."""

from __future__ import annotations

from pathlib import Path

import pytest

from baseline_orchestrator.runner import ScenarioRunner, _assign_fields
from baseline_orchestrator.scenario import load_scenario


class TestRunnerMock:
    def test_mock_mode_executes_all_phases(self, tmp_path: Path):
        p = tmp_path / "s.yaml"
        p.write_text(
            """
name: mock
phases:
  - name: a
    duration_seconds: 0.05
  - name: b
    duration_seconds: 0.05
    controller_switches:
      - activate: [x]
        deactivate: [y]
    lifecycle_transitions:
      - node: /n
        target: activate
    one_shot_publishes:
      - topic: /t
        message_type: std_msgs.msg.String
        fields: {data: hi}
    periodic_publishes:
      - topic: /p
        message_type: std_msgs.msg.String
        period_seconds: 0.01
        fields: {data: x}
""",
            encoding="utf-8",
        )
        sc = load_scenario(p)
        runner = ScenarioRunner(mock_mode=True)
        runner.run(sc)
        assert runner.stats.phases_executed == 2
        assert runner.stats.controller_switches_called == 1
        assert runner.stats.lifecycle_transitions_called == 1
        assert runner.stats.one_shot_publishes == 1

    def test_stop_predicate_aborts_run(self, tmp_path: Path):
        p = tmp_path / "s.yaml"
        p.write_text(
            """
name: stop_test
phases:
  - name: a
    duration_seconds: 10
  - name: b
    duration_seconds: 10
""",
            encoding="utf-8",
        )
        sc = load_scenario(p)
        runner = ScenarioRunner(mock_mode=True)
        # Stop immediately.
        runner.set_stop_predicate(lambda: True)
        runner.run(sc)
        # With an always-true predicate, no phase completes.
        assert runner.stats.phases_executed == 0

    def test_non_mock_requires_node(self):
        with pytest.raises(ValueError):
            ScenarioRunner(node=None, mock_mode=False)


class _Dummy:
    """Minimal object mimicking a ROS message with nested structure."""
    def __init__(self):
        self.scalar = 0
        self.nested = type("N", (), {"value": 0.0, "name": ""})()
        self.items: list = []


class TestFieldAssignment:
    def test_scalar(self):
        m = _Dummy()
        _assign_fields(m, {"scalar": 42})
        assert m.scalar == 42

    def test_nested(self):
        m = _Dummy()
        _assign_fields(m, {"nested": {"value": 1.5, "name": "x"}})
        assert m.nested.value == 1.5
        assert m.nested.name == "x"

    def test_list_is_assigned_directly(self):
        m = _Dummy()
        _assign_fields(m, {"items": [1, 2, 3]})
        assert m.items == [1, 2, 3]

    def test_unknown_field_is_skipped(self):
        m = _Dummy()
        # No AttributeError raised; unknown keys are logged and ignored.
        _assign_fields(m, {"totally_new_field": 123})
