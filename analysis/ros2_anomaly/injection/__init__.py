"""
Fault injection: node-level faults (Phase 5) and the injectors of the campaigns.

Five realistic anomalies that simulate operational faults of specific ROS
packages, in contrast with the 10 synthetic anomalies of Phase 3 (stress-ng and
similar tools that hit the whole system):

| Anomaly                  | Strategy                 | Process visible as     |
|---------------------------|--------------------------|------------------------|
| hri_memory_leak           | Python shadow allocates RAM | hri_dialogue_node   |
| node_cpu_runaway          | Python shadow busy loop  | perception_logic       |
| callback_slowdown         | ROS shadow node + sleep  | slow_processor         |
| tf_publisher_drop         | kill -STOP / -CONT       | (existing target)      |
| topic_subscriber_storm    | ROS shadow node + subs   | hungry_subscriber      |

Key difference from the synthetic Phase 3 anomalies:
- Phase 3: stress-ng hits the WHOLE system (50+ series jump).
- Phase 5: node-level anomalies hit ONE specific node (5-10 series).
- The detector must LOCALIZE the faulty node, not just "see a system spike".

Programmatic use:

    from ros2_anomaly.injection import inject

    stats = inject("hri_memory_leak", duration_s=90, target_gb=2.0)
    stats = inject("node_cpu_runaway", duration_s=60, n_workers=1)
    stats = inject("callback_slowdown", duration_s=60, slowdown_ms=500)
    stats = inject("topic_subscriber_storm", duration_s=60, max_subs=200)

For `tf_publisher_drop` (a shell script), use subprocess:

    import subprocess
    subprocess.run([
        "robot/tf_publisher_drop.sh",
        "arm_left_kinematics_publisher",
        "30",
        "/tmp/anomaly.json",
    ])

See `docs/analysis/injection.md` for the full documentation, safety notes and the
execution protocol.
"""

from __future__ import annotations

# Re-export of the injection modules
from . import callback_slowdown
from . import hri_memory_leak
from . import node_cpu_runaway
from . import topic_subscriber_storm

# Registry: name -> inject function
_REGISTRY = {
    "hri_memory_leak": hri_memory_leak.inject,
    "node_cpu_runaway": node_cpu_runaway.inject,
    "callback_slowdown": callback_slowdown.inject,
    "topic_subscriber_storm": topic_subscriber_storm.inject,
    # tf_publisher_drop is a shell script, not Python: see robot/tf_publisher_drop.sh
}


def list_anomalies() -> list[str]:
    """Return the list of the implemented Python anomalies."""
    return sorted(_REGISTRY.keys()) + ["tf_publisher_drop (shell)"]


def inject(name: str, **kwargs) -> dict:
    """
    Factory: run the injection of the anomaly `name`.

    Args:
        name: name of the anomaly (see list_anomalies).
        **kwargs: specific parameters (duration_s, log_file, etc.).

    Returns:
        dict with the injection statistics (anomaly_type, start_ns, end_ns, ...).

    Raises:
        ValueError if name is not registered.
    """
    if name not in _REGISTRY:
        raise ValueError(
            f"Unknown realistic anomaly: {name!r}. "
            f"Available: {list_anomalies()}"
        )
    return _REGISTRY[name](**kwargs)


__all__ = [
    "inject",
    "list_anomalies",
    "hri_memory_leak",
    "node_cpu_runaway",
    "callback_slowdown",
    "topic_subscriber_storm",
]
