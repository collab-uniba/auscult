"""Scenario playbook: data classes and YAML parser.

A scenario is a sequence of phases. Each phase does some subset of:

* Activate or deactivate a set of ros2_control controllers
  (via ``controller_manager`` switch_controller).
* Transition nodes through lifecycle states (configure, activate,
  deactivate, cleanup), for nodes implementing ``lifecycle_msgs``.
* Send one-shot commands on topics (e.g. a JointTrajectory to move
  the torso, a Twist to drive the base).
* Send a periodic command for the duration of the phase (e.g. move
  the head back and forth every 2 seconds).
* Sleep for a declared duration, so the collector captures the
  resulting system state.

This module contains only pure Python: data classes and YAML parsing.
It has no ROS dependencies, which makes it unit-testable in isolation
and portable between Python environments.

The ROS-side execution happens in ``runner.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


# ---------------------------------------------------------------------------
# Action models
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ControllerSwitch:
    """Activate a set of controllers and/or deactivate another set.

    Implemented via the ``controller_manager/switch_controller`` service.
    An empty list means "no change" for that direction.
    """
    activate: list[str] = field(default_factory=list)
    deactivate: list[str] = field(default_factory=list)
    strictness: str = "BEST_EFFORT"  # or "STRICT"


@dataclass(slots=True)
class LifecycleTransition:
    """Transition a lifecycle node to the given state.

    ``target`` is one of "configure", "activate", "deactivate", "cleanup",
    "shutdown". The underlying service call uses the corresponding
    ``Transition.TRANSITION_*`` identifier.
    """
    node: str
    target: str


@dataclass(slots=True)
class OneShotPublish:
    """Publish a single message on a topic.

    ``message_type`` is the fully qualified type as imported by rclpy
    (e.g. ``"geometry_msgs.msg.Twist"``). ``fields`` is a nested dict
    that maps attribute paths of the message to values, following the
    pattern ``{"linear": {"x": 0.2}, "angular": {"z": 0.0}}``.
    """
    topic: str
    message_type: str
    fields: dict[str, Any] = field(default_factory=dict)
    qos_depth: int = 1


@dataclass(slots=True)
class PeriodicPublish:
    """Publish a message repeatedly at a fixed rate, for the phase duration.

    Same semantics as OneShotPublish plus a period. Two variants are
    supported in the ``fields`` dict:

    * A static dict is republished unchanged at every tick.
    * A list of dicts is cycled through (index modulo length), which
      makes it easy to write "A, B, A, B" patterns like moving the head
      left-right.
    """
    topic: str
    message_type: str
    fields: dict[str, Any] | list[dict[str, Any]] = field(default_factory=dict)
    period_seconds: float = 1.0
    qos_depth: int = 1


@dataclass(slots=True)
class Phase:
    """One phase of the scenario.

    Attributes:
        name: Human-readable label, used in logs and playback.
        duration_seconds: How long this phase lasts. The collector is
            expected to be running in parallel, so this directly controls
            how many aggregate windows will be tagged as belonging to
            this state.
        description: Optional long-form explanation, shown in logs.
        controller_switches: Controller activate/deactivate operations
            executed at phase start.
        lifecycle_transitions: Lifecycle transitions executed at phase
            start, in declared order.
        one_shot_publishes: Single-message publishes executed at phase
            start, in declared order.
        periodic_publishes: Background publishers active for the entire
            phase duration.
    """
    name: str
    duration_seconds: float
    description: str = ""
    controller_switches: list[ControllerSwitch] = field(default_factory=list)
    lifecycle_transitions: list[LifecycleTransition] = field(default_factory=list)
    one_shot_publishes: list[OneShotPublish] = field(default_factory=list)
    periodic_publishes: list[PeriodicPublish] = field(default_factory=list)


@dataclass(slots=True)
class Scenario:
    """Top-level scenario object.

    Attributes:
        name: Scenario identifier.
        description: Long-form description.
        phases: Ordered list of phases to execute.
        loop: If True, the orchestrator replays the whole phase list in
            a loop until interrupted. Useful to extend a short playbook
            into a long baseline session.
    """
    name: str
    description: str
    phases: list[Phase]
    loop: bool = False

    def total_duration_seconds(self) -> float:
        return sum(p.duration_seconds for p in self.phases)


# ---------------------------------------------------------------------------
# YAML parser
# ---------------------------------------------------------------------------


def _parse_controller_switch(payload: dict[str, Any]) -> ControllerSwitch:
    return ControllerSwitch(
        activate=list(payload.get("activate", []) or []),
        deactivate=list(payload.get("deactivate", []) or []),
        strictness=str(payload.get("strictness", "BEST_EFFORT")),
    )


def _parse_lifecycle(payload: dict[str, Any]) -> LifecycleTransition:
    return LifecycleTransition(
        node=str(payload["node"]),
        target=str(payload["target"]).strip().lower(),
    )


def _parse_one_shot(payload: dict[str, Any]) -> OneShotPublish:
    return OneShotPublish(
        topic=str(payload["topic"]),
        message_type=str(payload["message_type"]),
        fields=dict(payload.get("fields", {}) or {}),
        qos_depth=int(payload.get("qos_depth", 1)),
    )


def _parse_periodic(payload: dict[str, Any]) -> PeriodicPublish:
    fields_raw = payload.get("fields", {}) or {}
    # Accept either a single dict (constant payload) or a list of dicts
    # (cycled through).
    if isinstance(fields_raw, list):
        fields: dict[str, Any] | list[dict[str, Any]] = list(fields_raw)
    else:
        fields = dict(fields_raw)
    return PeriodicPublish(
        topic=str(payload["topic"]),
        message_type=str(payload["message_type"]),
        fields=fields,
        period_seconds=float(payload.get("period_seconds", 1.0)),
        qos_depth=int(payload.get("qos_depth", 1)),
    )


def _parse_phase(payload: dict[str, Any]) -> Phase:
    if "name" not in payload:
        raise ValueError("Phase is missing required field 'name'")
    if "duration_seconds" not in payload:
        raise ValueError(
            f"Phase {payload.get('name')!r} is missing 'duration_seconds'"
        )
    return Phase(
        name=str(payload["name"]),
        duration_seconds=float(payload["duration_seconds"]),
        description=str(payload.get("description", "")),
        controller_switches=[
            _parse_controller_switch(x) for x in payload.get("controller_switches", []) or []
        ],
        lifecycle_transitions=[
            _parse_lifecycle(x) for x in payload.get("lifecycle_transitions", []) or []
        ],
        one_shot_publishes=[
            _parse_one_shot(x) for x in payload.get("one_shot_publishes", []) or []
        ],
        periodic_publishes=[
            _parse_periodic(x) for x in payload.get("periodic_publishes", []) or []
        ],
    )


def load_scenario(path: Path | str) -> Scenario:
    """Parse a scenario YAML file into a Scenario object."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Scenario file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(
            f"Invalid scenario file {path}: top level must be a mapping"
        )
    phases_raw = data.get("phases", [])
    if not isinstance(phases_raw, list) or not phases_raw:
        raise ValueError(
            f"Scenario {path} must declare at least one phase under 'phases'"
        )
    return Scenario(
        name=str(data.get("name", path.stem)),
        description=str(data.get("description", "")),
        phases=[_parse_phase(p) for p in phases_raw],
        loop=bool(data.get("loop", False)),
    )
