# baseline_orchestrator

ROS 2 package that drives a robotic system through a scripted scenario while the collector (`ros2_collector`) records. The output is a "varied baseline" trace: a trace that exposes every on-demand node to both its active and inactive states, so the Step detector fed with this trace derives thresholds wide enough to tolerate legitimate lifecycle changes at inference time.

## Why this exists

Running the collector (`ros2_collector`) once with the robot in a single configuration produces a narrow baseline: nodes that are inactive during the recording will appear inactive in the reference buffer with `cb_count=0`, and when they legitimately activate at runtime the Step detector will flag them as anomalous. Same story in reverse for nodes that happen to be active during the baseline but inactive during a later session.

The fix is a wider baseline. Instead of hand-toggling things, this package automates the toggling so the produced trace covers every state of every lifecycle-dependent node. The output trace, consumed by the Step detector of `ros2_anomaly`, produces stable thresholds and far fewer false positives.

## Install (colcon workspace)

```bash
# Inside a ROS 2 workspace
cd <workspace>/src
ln -s <repository>/analysis/ros2/baseline_orchestrator .
cd ..
colcon build --packages-select baseline_orchestrator
source install/setup.bash
```

Or for development, pip-install it in editable mode:

```bash
cd <repository>/analysis/ros2/baseline_orchestrator
pip install -e .
```

## Usage

Typical workflow: start the collector first, then the orchestrator.

```bash
# Terminal 1: start the collector (records into traces/session_<ts>/)
ros2-collector --description "varied baseline"

# Terminal 2: run the scenario
ros2 run baseline_orchestrator baseline_orchestrator \
    --scenario $(ros2 pkg prefix baseline_orchestrator)/share/baseline_orchestrator/scenarios/tiago_pro_varied_baseline.yaml
```

When the scenario ends, stop the collector with Ctrl+C. The trace directory now contains a varied baseline suitable for the Step detector.

### Dry run (no robot, no ROS)

```bash
ros2 run baseline_orchestrator baseline_orchestrator \
    --scenario scenarios/smoke_test.yaml --mock
```

Every action is logged but nothing is sent to the ROS graph. Useful to sanity-check a new playbook before pointing it at a real robot.

## Writing a scenario

A scenario is a YAML file with an ordered list of phases. Each phase specifies its duration and the actions taken at its start:

```yaml
name: my_scenario
description: Optional long-form description.
loop: false    # if true, replay phases indefinitely

phases:
  - name: idle_with_everything_on
    duration_seconds: 120
    description: Nominal state at start.
    controller_switches:
      - activate: [joint_state_broadcaster, gripper_left_controller]

  - name: gripper_off
    duration_seconds: 120
    controller_switches:
      - deactivate: [gripper_left_controller]

  - name: moving_head
    duration_seconds: 180
    periodic_publishes:
      - topic: /head_controller/joint_trajectory
        message_type: trajectory_msgs.msg.JointTrajectory
        period_seconds: 4.0
        fields:
          - joint_names: [head_1_joint, head_2_joint]
            points:
              - positions: [-0.3, 0.0]
                time_from_start: {sec: 2, nanosec: 0}
          - joint_names: [head_1_joint, head_2_joint]
            points:
              - positions: [0.3, 0.0]
                time_from_start: {sec: 2, nanosec: 0}
```

### Supported actions

| Field | What it does |
|-------|--------------|
| `controller_switches` | Calls `/controller_manager/switch_controller` to activate/deactivate controllers atomically |
| `lifecycle_transitions` | Calls `<node>/change_state` to drive lifecycle nodes (configure, activate, deactivate, cleanup) |
| `one_shot_publishes` | Creates a temporary publisher, sends one message, destroys it |
| `periodic_publishes` | Creates a timer-driven publisher that fires at the configured rate for the phase duration |

Periodic publishes accept either a single `fields` dict (constant payload) or a list of dicts (cycled through tick-by-tick, useful for A/B patterns like head left-right scans).

Message types use the fully qualified Python dotted path, e.g. `geometry_msgs.msg.Twist`. Nested fields are expressed as nested dicts matching the message structure.

## Bundled scenarios

* `tiago_pro_varied_baseline.yaml`: 22-minute scenario calibrated for TIAGo Pro. Toggles each lifecycle-dependent subsystem (joint state broadcaster, both grippers, head controller, torso) through at least two states. This is the recommended scenario when the analysis of previous traces showed systematic lifecycle divergence between sessions.
* `smoke_test.yaml`: 8-second scenario with no robot-specific assumptions, for development and regression testing.

The bundled scenarios are templates: edit the controller names to match your robot's configuration (some TIAGo builds use different controller labels) before running on a real system.

## Architecture

```
scenario.yaml  -->  scenario.load_scenario()  -->  Scenario, [Phase, ...]
                                                          |
                                                          v
                                           ScenarioRunner.run(scenario)
                                                  /      |        \
                                                 v       v         v
                               controller_manager   lifecycle   publishers
                                     service        service      (one-shot
                                     client         client        + timers)
```

Three-file split:

* `scenario.py`: data classes + YAML parser. Pure Python, no ROS. Unit testable in isolation.
* `runner.py`: executes a parsed `Scenario` against a `rclpy` node. All ROS interactions live here. Supports a `mock_mode` for local development.
* `orchestrator_node.py`: CLI entry point. Sets up `rclpy`, spins an executor in a background thread, hands off to the runner, tears everything down on exit.

## Tests

```bash
cd <repository>/analysis/ros2/baseline_orchestrator
python -m pytest test/
```

Tests exercise the YAML parser and the runner in mock mode. No ROS is required.
