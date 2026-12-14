"""Launch file for the baseline orchestrator.

Usage:

    ros2 launch baseline_orchestrator baseline.launch.py \\
        scenario:=/path/to/scenario.yaml

Or with the bundled TIAGo Pro scenario:

    ros2 launch baseline_orchestrator baseline.launch.py \\
        scenario:=$(ros2 pkg prefix baseline_orchestrator)/share/baseline_orchestrator/scenarios/tiago_pro_varied_baseline.yaml
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    scenario_arg = DeclareLaunchArgument(
        "scenario",
        description="Absolute path to the scenario YAML file to execute.",
    )
    mock_arg = DeclareLaunchArgument(
        "mock",
        default_value="false",
        description="If true, run in mock mode without touching the ROS graph.",
    )

    orchestrator = Node(
        package="baseline_orchestrator",
        executable="baseline_orchestrator",
        name="baseline_orchestrator",
        output="screen",
        arguments=[
            "--scenario", LaunchConfiguration("scenario"),
        ],
        # If mock=true, append --mock to arguments.
        parameters=[],
    )

    return LaunchDescription([
        scenario_arg,
        mock_arg,
        orchestrator,
    ])
