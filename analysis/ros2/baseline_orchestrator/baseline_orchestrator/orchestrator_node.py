"""Orchestrator ROS 2 node.

Brings up a rclpy node, loads the requested scenario, hands it to the
runner, and cleanly tears everything down on exit. Works either as an
executable (``ros2 run baseline_orchestrator baseline_orchestrator``)
or via the provided launch file.
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import threading
from pathlib import Path

from .runner import ScenarioRunner
from .scenario import load_scenario


log = logging.getLogger(__name__)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="baseline_orchestrator",
        description=(
            "Run a scripted scenario to produce a varied baseline trace "
            "while the collector (ros2_collector) records in parallel."
        ),
    )
    parser.add_argument(
        "-s", "--scenario",
        type=Path,
        required=True,
        help="Path to the scenario YAML file to execute.",
    )
    parser.add_argument(
        "--service-timeout",
        type=float,
        default=5.0,
        help="Timeout in seconds for controller/lifecycle service calls.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help=(
            "Do not actually call any ROS service or publish; just log what "
            "would happen. Useful for dry-runs and offline development."
        ),
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable DEBUG logging.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="[%(asctime)s] %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    try:
        scenario = load_scenario(args.scenario)
    except Exception as exc:
        log.error("Failed to load scenario: %s", exc)
        return 2

    log.info("Scenario loaded: %s", scenario.name)
    if scenario.description:
        log.info("    %s", scenario.description)

    stop_event = threading.Event()

    def _handle_sigint(signum, frame):  # noqa: ARG001
        log.info("Received signal %d, stopping...", signum)
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_sigint)
    signal.signal(signal.SIGTERM, _handle_sigint)

    node = None
    executor = None
    spin_thread = None

    if not args.mock:
        try:
            import rclpy
            from rclpy.executors import MultiThreadedExecutor
            from rclpy.node import Node
        except ImportError:
            log.error(
                "rclpy is not available. If you intended a dry-run without "
                "ROS, pass --mock."
            )
            return 3

        rclpy.init()
        node = Node("baseline_orchestrator")
        executor = MultiThreadedExecutor(num_threads=4)
        executor.add_node(node)

        def _spin():
            try:
                executor.spin()
            except Exception:  # noqa: BLE001
                log.exception("Executor crashed")

        spin_thread = threading.Thread(target=_spin, daemon=True)
        spin_thread.start()

    try:
        runner = ScenarioRunner(
            node=node,
            service_timeout_seconds=args.service_timeout,
            mock_mode=args.mock,
        )
        runner.set_stop_predicate(stop_event.is_set)
        runner.run(scenario)
        return 0
    except Exception:  # noqa: BLE001
        log.exception("Fatal error in scenario runner")
        return 1
    finally:
        if executor is not None:
            executor.shutdown()
        if node is not None:
            node.destroy_node()
        if not args.mock:
            try:
                import rclpy
                rclpy.shutdown()
            except Exception:  # noqa: BLE001
                pass


if __name__ == "__main__":
    sys.exit(main())
