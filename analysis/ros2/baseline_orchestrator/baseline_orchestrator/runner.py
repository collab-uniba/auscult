"""Scenario runner: executes a Scenario against a live ROS 2 system.

Each method talks to one subsystem:

* ``_switch_controllers`` calls ``controller_manager/switch_controller``
  service to activate/deactivate controllers atomically.
* ``_transition_lifecycle`` calls ``<node>/change_state`` to drive a
  lifecycle node between Unconfigured, Inactive and Active states.
* ``_publish_one_shot`` creates a short-lived publisher, sends one
  message, and discards it.
* ``_start_periodic_publishes`` sets up ROS timers that keep publishing
  at the configured rate, and returns a handle so they can be torn down
  at phase end.

The runner also supports a "mock mode" in which it does not touch the
ROS graph at all and just logs what it would have done. Useful for
local development and unit testing.
"""

from __future__ import annotations

import importlib
import logging
import time
from dataclasses import dataclass
from typing import Any, Callable

from .scenario import (
    ControllerSwitch,
    LifecycleTransition,
    OneShotPublish,
    PeriodicPublish,
    Phase,
    Scenario,
)


log = logging.getLogger(__name__)


# Lifecycle transition string -> Transition.TRANSITION_* enum id
_LIFECYCLE_TRANSITIONS = {
    "configure": 1,   # TRANSITION_CONFIGURE
    "cleanup": 2,     # TRANSITION_CLEANUP
    "activate": 3,    # TRANSITION_ACTIVATE
    "deactivate": 4,  # TRANSITION_DEACTIVATE
    "shutdown": 5,    # TRANSITION_UNCONFIGURED_SHUTDOWN
}


@dataclass(slots=True)
class RunnerStats:
    phases_executed: int = 0
    controller_switches_called: int = 0
    lifecycle_transitions_called: int = 0
    one_shot_publishes: int = 0
    periodic_ticks: int = 0


class ScenarioRunner:
    """Execute a Scenario against a rclpy node.

    Args:
        node: An rclpy Node used to create publishers, service clients
            and timers. Must be spinning on an executor in another
            thread, or the caller must spin_once periodically.
        service_timeout_seconds: How long to wait for a controller or
            lifecycle service to answer before giving up and logging.
        mock_mode: If True, no ROS actions are taken. Every operation
            is logged and the phase durations are honoured.
    """

    def __init__(
        self,
        node: Any = None,
        *,
        service_timeout_seconds: float = 5.0,
        mock_mode: bool = False,
    ) -> None:
        self.node = node
        self.service_timeout_seconds = service_timeout_seconds
        self.mock_mode = mock_mode
        self.stats = RunnerStats()
        self._should_stop: Callable[[], bool] = lambda: False
        if not mock_mode and node is None:
            raise ValueError(
                "ScenarioRunner requires a rclpy Node unless mock_mode=True"
            )

    def set_stop_predicate(self, predicate: Callable[[], bool]) -> None:
        """Register a callable that returns True when the runner should abort.

        Checked between phases and during long sleeps, so Ctrl+C feels
        responsive.
        """
        self._should_stop = predicate

    def run(self, scenario: Scenario) -> None:
        """Execute the scenario, looping if ``scenario.loop`` is True."""
        log.info(
            "Starting scenario %r  |  %d phases, total duration %.1fs "
            "(%.1f min)%s",
            scenario.name,
            len(scenario.phases),
            scenario.total_duration_seconds(),
            scenario.total_duration_seconds() / 60.0,
            "  |  looping" if scenario.loop else "",
        )
        if self.mock_mode:
            log.warning(
                "Mock mode enabled: no ROS actions will be performed."
            )
        iteration = 0
        try:
            while not self._should_stop():
                iteration += 1
                log.info("=== Iteration %d ===", iteration)
                for idx, phase in enumerate(scenario.phases):
                    if self._should_stop():
                        break
                    self._execute_phase(phase, idx + 1, len(scenario.phases))
                if not scenario.loop:
                    break
        finally:
            log.info(
                "Scenario done: %d phases executed, %d controller switches, "
                "%d lifecycle transitions, %d one-shot publishes, %d periodic ticks",
                self.stats.phases_executed,
                self.stats.controller_switches_called,
                self.stats.lifecycle_transitions_called,
                self.stats.one_shot_publishes,
                self.stats.periodic_ticks,
            )

    # ------------------------------------------------------------------
    # Phase execution
    # ------------------------------------------------------------------

    def _execute_phase(self, phase: Phase, idx: int, total: int) -> None:
        log.info(
            "Phase %d/%d: %s  |  duration=%.1fs",
            idx, total, phase.name, phase.duration_seconds,
        )
        if phase.description:
            log.info("    %s", phase.description)

        # Stateless actions first (fired once at phase start).
        for switch in phase.controller_switches:
            self._switch_controllers(switch)
        for lc in phase.lifecycle_transitions:
            self._transition_lifecycle(lc)
        for pub in phase.one_shot_publishes:
            self._publish_one_shot(pub)

        # Periodic publishers: spin them up for the phase duration.
        periodic_handles = self._start_periodic_publishes(phase.periodic_publishes)
        try:
            self._sleep(phase.duration_seconds)
        finally:
            for handle in periodic_handles:
                handle()

        self.stats.phases_executed += 1

    def _sleep(self, seconds: float) -> None:
        """Interruptible sleep that respects the stop predicate."""
        end = time.monotonic() + seconds
        while time.monotonic() < end and not self._should_stop():
            time.sleep(min(0.2, end - time.monotonic()))

    # ------------------------------------------------------------------
    # Controller manager
    # ------------------------------------------------------------------

    def _switch_controllers(self, switch: ControllerSwitch) -> None:
        label = f"activate={switch.activate} deactivate={switch.deactivate}"
        if self.mock_mode:
            log.info("    [mock] controller_manager/switch_controller: %s", label)
            self.stats.controller_switches_called += 1
            return

        try:
            from controller_manager_msgs.srv import SwitchController
        except ImportError:
            log.warning(
                "controller_manager_msgs not available; skipping switch: %s",
                label,
            )
            return

        client = self.node.create_client(
            SwitchController, "/controller_manager/switch_controller"
        )
        if not client.wait_for_service(timeout_sec=self.service_timeout_seconds):
            log.warning(
                "controller_manager/switch_controller not available; skipping: %s",
                label,
            )
            return

        req = SwitchController.Request()
        req.activate_controllers = list(switch.activate)
        req.deactivate_controllers = list(switch.deactivate)
        req.strictness = (
            SwitchController.Request.STRICT
            if switch.strictness.upper() == "STRICT"
            else SwitchController.Request.BEST_EFFORT
        )
        req.activate_asap = True

        future = client.call_async(req)
        self._spin_until_complete(future, self.service_timeout_seconds)
        resp = future.result()
        if resp is None or not resp.ok:
            log.warning("switch_controller call did not succeed for: %s", label)
        else:
            log.info("    -> switched controllers: %s", label)
        self.stats.controller_switches_called += 1

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _transition_lifecycle(self, lc: LifecycleTransition) -> None:
        label = f"{lc.node} -> {lc.target}"
        if self.mock_mode:
            log.info("    [mock] lifecycle transition: %s", label)
            self.stats.lifecycle_transitions_called += 1
            return

        try:
            from lifecycle_msgs.srv import ChangeState
            from lifecycle_msgs.msg import Transition
        except ImportError:
            log.warning("lifecycle_msgs not available; skipping: %s", label)
            return

        tid = _LIFECYCLE_TRANSITIONS.get(lc.target)
        if tid is None:
            log.warning(
                "Unknown lifecycle transition %r; skipping", lc.target,
            )
            return

        service = f"{lc.node.rstrip('/')}/change_state"
        client = self.node.create_client(ChangeState, service)
        if not client.wait_for_service(timeout_sec=self.service_timeout_seconds):
            log.warning("%s not available; skipping transition", service)
            return
        req = ChangeState.Request()
        req.transition = Transition(id=tid)
        future = client.call_async(req)
        self._spin_until_complete(future, self.service_timeout_seconds)
        resp = future.result()
        if resp is None or not resp.success:
            log.warning("lifecycle transition failed: %s", label)
        else:
            log.info("    -> lifecycle: %s", label)
        self.stats.lifecycle_transitions_called += 1

    # ------------------------------------------------------------------
    # Publishers
    # ------------------------------------------------------------------

    def _publish_one_shot(self, pub: OneShotPublish) -> None:
        if self.mock_mode:
            log.info(
                "    [mock] publish once  topic=%s  type=%s  fields=%s",
                pub.topic, pub.message_type, pub.fields,
            )
            self.stats.one_shot_publishes += 1
            return

        msg_cls = _import_message_class(pub.message_type)
        if msg_cls is None:
            log.warning(
                "Could not import %s; skipping publish on %s",
                pub.message_type, pub.topic,
            )
            return

        publisher = self.node.create_publisher(msg_cls, pub.topic, pub.qos_depth)
        # Give discovery a moment to settle, especially for DDS setups
        # where first-message delivery is unreliable without a delay.
        time.sleep(0.2)

        msg = msg_cls()
        _assign_fields(msg, pub.fields)
        publisher.publish(msg)
        log.info("    -> published one-shot on %s", pub.topic)
        self.node.destroy_publisher(publisher)
        self.stats.one_shot_publishes += 1

    def _start_periodic_publishes(
        self, periodics: list[PeriodicPublish]
    ) -> list[Callable[[], None]]:
        """Start periodic publishers for the current phase; return teardown handles."""
        if not periodics:
            return []
        if self.mock_mode:
            for pub in periodics:
                log.info(
                    "    [mock] periodic publish  topic=%s  period=%.2fs",
                    pub.topic, pub.period_seconds,
                )
            # No teardown needed; no timers were created.
            return []

        handles: list[Callable[[], None]] = []
        for pub in periodics:
            msg_cls = _import_message_class(pub.message_type)
            if msg_cls is None:
                log.warning(
                    "Could not import %s; skipping periodic on %s",
                    pub.message_type, pub.topic,
                )
                continue
            publisher = self.node.create_publisher(msg_cls, pub.topic, pub.qos_depth)
            state = {"tick": 0}

            def _tick(pub=pub, publisher=publisher, state=state, msg_cls=msg_cls):
                msg = msg_cls()
                if isinstance(pub.fields, list):
                    # Cycle through the list.
                    fields = pub.fields[state["tick"] % len(pub.fields)] if pub.fields else {}
                else:
                    fields = pub.fields
                _assign_fields(msg, fields)
                publisher.publish(msg)
                state["tick"] += 1
                self.stats.periodic_ticks += 1

            timer = self.node.create_timer(pub.period_seconds, _tick)

            def _teardown(publisher=publisher, timer=timer):
                self.node.destroy_timer(timer)
                self.node.destroy_publisher(publisher)

            handles.append(_teardown)
            log.info(
                "    -> periodic publisher on %s @ %.2fs",
                pub.topic, pub.period_seconds,
            )
        return handles

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def _spin_until_complete(self, future: Any, timeout: float) -> None:
        import rclpy
        rclpy.spin_until_future_complete(self.node, future, timeout_sec=timeout)


# ---------------------------------------------------------------------------
# Message helpers (used by the runner, pure Python)
# ---------------------------------------------------------------------------


def _import_message_class(fq_type: str) -> Any:
    """Import a ROS message class by its fully qualified name.

    Example: ``"geometry_msgs.msg.Twist"`` -> geometry_msgs.msg.Twist class.
    """
    parts = fq_type.split(".")
    if len(parts) < 2:
        raise ValueError(
            f"message_type must be a dotted path, got {fq_type!r}"
        )
    module_path = ".".join(parts[:-1])
    class_name = parts[-1]
    try:
        module = importlib.import_module(module_path)
    except ImportError as exc:
        log.warning("Could not import %s: %s", module_path, exc)
        return None
    return getattr(module, class_name, None)


def _assign_fields(msg: Any, fields: dict[str, Any]) -> None:
    """Recursively assign fields into a ROS message instance.

    Lists are passed through unchanged; nested dicts are traversed so
    that ``{"linear": {"x": 0.2}}`` correctly sets ``msg.linear.x = 0.2``.
    """
    for key, value in fields.items():
        if not hasattr(msg, key):
            log.warning(
                "Message %s has no field %r; skipping",
                type(msg).__name__, key,
            )
            continue
        attr = getattr(msg, key)
        if isinstance(value, dict) and not isinstance(attr, (int, float, str, bool)):
            # Recurse into the nested struct.
            _assign_fields(attr, value)
        else:
            setattr(msg, key, value)
