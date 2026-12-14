"""Baseline orchestrator: scripted scenario runner.

Drives a ROS 2 system through a sequence of lifecycle states so that
the collector (ros2_collector) produces a "varied baseline" trace. The Step
detector fed with this trace derives statistical thresholds wide
enough to tolerate legitimate lifecycle changes at inference time,
reducing false positives from nodes that are on-demand by design.
"""

__version__ = "0.1.0"
