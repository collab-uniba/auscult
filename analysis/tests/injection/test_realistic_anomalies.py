"""
Basic tests for the realistic node-level anomalies.

The tests check:
1. Import and factory (__init__.py)
2. hri_memory_leak: short duration, no OOM, correct JSON log
3. node_cpu_runaway: short duration, n_workers cap, correct JSON log
4. tf_publisher_drop: refusal on critical publishers (safety check)

Tests left out (they need rclpy + a ROS 2 environment, not available on the CI host):
- callback_slowdown (needs an active ROS topic)
- topic_subscriber_storm (needs the ros2 daemon)
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from ros2_anomaly.config import REPO_ROOT


# ────────────────────────────────────────────────────────────────────────
# Factory
# ────────────────────────────────────────────────────────────────────────


def test_factory_lists_anomalies():
    from ros2_anomaly.injection import list_anomalies
    available = list_anomalies()
    assert "hri_memory_leak" in available
    assert "node_cpu_runaway" in available
    assert "callback_slowdown" in available
    assert "topic_subscriber_storm" in available
    assert any("tf_publisher_drop" in a for a in available)


def test_factory_rejects_unknown():
    from ros2_anomaly.injection import inject
    with pytest.raises(ValueError, match="Unknown realistic anomaly"):
        inject("nonexistent_anomaly")


# ────────────────────────────────────────────────────────────────────────
# hri_memory_leak
# ────────────────────────────────────────────────────────────────────────


def test_hri_memory_leak_short_duration(tmp_path: Path):
    """Minimal test: 2 s of injection, target 50 MB, check the JSON log."""
    from ros2_anomaly.injection import hri_memory_leak

    log_file = tmp_path / "hri_log.json"
    stats = hri_memory_leak.inject(
        duration_s=2,
        target_gb=0.05,        # 50 MB, no OOM risk
        growth_mb_per_s=20,
        process_name="test_hri",
        log_file=str(log_file),
    )
    assert stats["anomaly_type"] == "hri_memory_leak"
    assert stats["process_name"] == "test_hri"
    assert stats["start_ns"] > 0
    assert stats["end_ns"] > stats["start_ns"]
    assert stats["duration_s"] >= 1.5
    assert stats["peak_gb_allocated"] > 0
    assert stats["peak_gb_allocated"] <= 0.05  # hard cap
    assert log_file.exists()
    written = json.loads(log_file.read_text())
    assert written["anomaly_type"] == "hri_memory_leak"


def test_hri_memory_leak_aborts_low_ram(monkeypatch, tmp_path: Path):
    """If free RAM is < min_free_ram_mb, early abort."""
    from ros2_anomaly.injection import hri_memory_leak

    # Patch _get_free_ram_mb to simulate low RAM
    monkeypatch.setattr(
        hri_memory_leak, "_get_free_ram_mb", lambda: 50.0,
    )
    stats = hri_memory_leak.inject(
        duration_s=10,
        target_gb=0.05,
        growth_mb_per_s=20,
        min_free_ram_mb=100.0,  # > 50 → trigger abort
        process_name="test_hri_abort",
        log_file=str(tmp_path / "abort.json"),
    )
    assert stats["aborted_low_ram"] is True
    # The real duration should be < duration_s because it was aborted
    assert stats["duration_s"] < 5.0


# ────────────────────────────────────────────────────────────────────────
# node_cpu_runaway
# ────────────────────────────────────────────────────────────────────────


def test_node_cpu_runaway_short_duration(tmp_path: Path):
    """Minimal test: 2 s, 1 worker, check the stats."""
    from ros2_anomaly.injection import node_cpu_runaway

    log_file = tmp_path / "cpu_log.json"
    stats = node_cpu_runaway.inject(
        duration_s=2,
        n_workers=1,
        process_name="test_perception",
        log_file=str(log_file),
    )
    assert stats["anomaly_type"] == "node_cpu_runaway"
    assert stats["process_name"] == "test_perception"
    assert stats["n_workers"] == 1
    assert stats["duration_s"] >= 1.5
    assert log_file.exists()


def test_node_cpu_runaway_caps_workers_to_n_cores_minus_one():
    """If the user asks for more workers than available cores, the number is capped."""
    from ros2_anomaly.injection import node_cpu_runaway
    import multiprocessing

    n_cores = multiprocessing.cpu_count()
    # Asks for too many workers
    stats = node_cpu_runaway.inject(
        duration_s=1,
        n_workers=n_cores + 10,  # clearly too many
        process_name="test_cap",
    )
    assert stats["n_workers"] <= max(1, n_cores - 1)
    assert stats["n_cores_total"] == n_cores


# ────────────────────────────────────────────────────────────────────────
# tf_publisher_drop (shell script: safety check)
# ────────────────────────────────────────────────────────────────────────


def test_tf_publisher_drop_refuses_critical_publishers(tmp_path: Path):
    """The script MUST refuse to stop critical publishers."""
    script = REPO_ROOT / "robot" / "tf_publisher_drop.sh"
    assert script.exists()
    assert script.is_file()

    critical_targets = [
        "robot_state_publisher",
        "base_link_broadcaster",
        "controller_manager",
    ]
    for target in critical_targets:
        result = subprocess.run(
            ["bash", str(script), target, "5"],
            capture_output=True, text=True, timeout=10,
        )
        assert result.returncode == 2, (
            f"Expected refusal for critical {target}, got "
            f"returncode={result.returncode}, stderr={result.stderr}"
        )
        assert "REFUSING TO PROCEED" in result.stderr


def test_tf_publisher_drop_rejects_missing_target(tmp_path: Path):
    """If the target process does not exist, abort."""
    script = REPO_ROOT / "robot" / "tf_publisher_drop.sh"
    result = subprocess.run(
        ["bash", str(script), "this_process_does_not_exist_xxx", "1"],
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 1
    assert "not found" in result.stderr


# ────────────────────────────────────────────────────────────────────────
# Module imports (smoke)
# ────────────────────────────────────────────────────────────────────────


def test_all_modules_importable():
    """All the modules of ros2_anomaly.injection must be importable
    without side effects."""
    from ros2_anomaly.injection import (hri_memory_leak, node_cpu_runaway, callback_slowdown, topic_subscriber_storm)
    assert hri_memory_leak.inject
    assert node_cpu_runaway.inject
    assert callback_slowdown.inject
    assert topic_subscriber_storm.inject


def test_main_entry_points_exist():
    """Every script has a main() callable from the CLI."""
    from ros2_anomaly.injection import (hri_memory_leak, node_cpu_runaway, callback_slowdown, topic_subscriber_storm)
    assert callable(hri_memory_leak.main)
    assert callable(node_cpu_runaway.main)
    assert callable(callback_slowdown.main)
    assert callable(topic_subscriber_storm.main)
