"""
Tests for the MultiMethodRunner: the shallow ensemble entry point of L1.

The MultiMethodRunner orchestrates 4 detectors (L1 stat gate + Z-score +
SPOT + ADWIN) over the same baseline + test session and combines their
per-window decisions via a voting rule. These tests use synthetic
aggregated CSVs so they don't depend on real Phase 3 v2 sessions.
"""

from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from ros2_anomaly.detectors.step.config import DEFAULT_CONFIG_PATH
from ros2_anomaly.detectors.step.multi_method import MultiMethodRunner


# ────────────────────────────────────────────────────────────────────────
# fixtures
# ────────────────────────────────────────────────────────────────────────


_NUMERIC_HEADER = [
    "window_start", "window_end", "window_id", "node_name", "pid",
    "cb_count", "cb_mean_us", "cb_std_us", "cb_min_us", "cb_max_us",
    "cb_p95_us", "cb_p99_us", "pub_count", "cb_cpu_time_us", "cb_cpu_share",
    "cpu_pct_mean", "cpu_pct_max", "rss_mb_mean", "rss_mb_max", "vms_mb_mean",
    "num_threads_mean", "io_read_kbs", "io_write_kbs",
    "vol_ctx_per_s", "invol_ctx_per_s",
    "global_cpu_pct", "global_ram_pct", "global_ram_avail_mb",
    "load_avg_1m", "load_avg_5m", "cpu_freq_ghz",
    "gpu_util_pct", "gpu_mem_used_mb", "gpu_mem_total_mb", "gpu_temp_c",
]


def _write_aggregated(
    out_dir: Path,
    n_windows: int,
    n_nodes: int,
    cb_mean_us_fn,
    seed: int = 0,
) -> None:
    """Write a synthetic aggregated_000.csv with n_windows rows per node."""
    out_dir.mkdir(parents=True, exist_ok=True)
    f = out_dir / "aggregated_000.csv"
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    with f.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(_NUMERIC_HEADER)
        for wid in range(n_windows):
            ws = t0 + timedelta(seconds=wid * 10)
            we = ws + timedelta(seconds=10)
            for node_idx in range(n_nodes):
                node = f"node_{node_idx:02d}"
                cb_mean = cb_mean_us_fn(wid, node_idx, seed)
                row = [
                    ws.isoformat(), we.isoformat(), wid, node, 1000 + node_idx,
                    100, cb_mean, 5.0, cb_mean - 2, cb_mean + 5, cb_mean + 3, cb_mean + 4,
                    50, 100.0, 0.1,
                    2.0, 5.0, 50.0, 60.0, 100.0, 4.0, 0.1, 0.0, 10.0, 5.0,
                    20.0, 30.0, 4000.0, 0.5, 0.5, 2400.0,
                    0.0, 0.0, 4096.0, 40.0,
                ]
                w.writerow(row)
    # Also write a minimal session_info.json
    (out_dir / "session_info.json").write_text(
        '{"start_time": "2026-01-01T00:00:00+00:00"}'
    )


# ────────────────────────────────────────────────────────────────────────
# tests
# ────────────────────────────────────────────────────────────────────────


def test_multi_method_runs_end_to_end(tmp_path: Path) -> None:
    """
    Smoke test: a synthetic baseline + test with a clear anomaly should
    produce ensemble flags concentrated in the anomalous windows.
    """
    baseline_dir = tmp_path / "session_baseline"
    test_dir = tmp_path / "session_test"
    output_dir = tmp_path / "output"

    # Baseline: cb_mean_us oscillates around 100
    def baseline_signal(wid, node, seed):
        import random
        rng = random.Random(seed * 1000 + node * 100 + wid)
        return 100 + rng.gauss(0, 5)

    # Test: same as baseline for windows 0-30, large spike at windows 31-35
    def test_signal(wid, node, seed):
        import random
        rng = random.Random(seed * 1000 + node * 100 + wid)
        if 31 <= wid <= 35:
            return 5000 + rng.gauss(0, 200)
        return 100 + rng.gauss(0, 5)

    _write_aggregated(baseline_dir, n_windows=60, n_nodes=20,
                      cb_mean_us_fn=baseline_signal, seed=1)
    _write_aggregated(test_dir, n_windows=50, n_nodes=20,
                      cb_mean_us_fn=test_signal, seed=2)

    # Use the canonical L1 config from the repo
    repo_config = DEFAULT_CONFIG_PATH
    if not repo_config.exists():
        pytest.skip(f"L1 canonical config not at {repo_config}")

    runner = MultiMethodRunner(
        baseline_directory=baseline_dir,
        input_directory=test_dir,
        output_directory=output_dir,
        l1_config_path=repo_config,
        voting_rule="majority",
        k_threshold=2,
    )
    stats = runner.run()

    # Output files should exist
    assert (output_dir / "gating.csv").exists()
    assert (output_dir / "gating_ensemble.csv").exists()
    assert (output_dir / "multi_method_summary.txt").exists()

    # Stats should be reasonable
    assert stats.n_total_windows > 0
    assert stats.n_common_series > 0
    assert set(stats.per_method_n_dirty.keys()) == {"l1", "zscore", "spot", "adwin"}
    assert stats.voting_rule == "majority"
    assert stats.k_threshold == 2

    # Read ensemble output and check that anomaly windows 31-35 are detected
    detected_windows = []
    with (output_dir / "gating_ensemble.csv").open() as fh:
        for row in csv.DictReader(fh):
            if int(row["is_anomaly"]) == 1:
                detected_windows.append(int(row["window_id"]))

    # At least some of windows 31-35 should be flagged
    anomaly_range = set(range(31, 36))
    detected_in_anom = anomaly_range & set(detected_windows)
    assert len(detected_in_anom) >= 3, (
        f"Expected ≥3 anomaly windows detected, got {len(detected_in_anom)}: "
        f"{sorted(detected_in_anom)}"
    )


def test_multi_method_voting_rule_validation(tmp_path: Path) -> None:
    """An invalid voting rule should raise during run()."""
    baseline_dir = tmp_path / "baseline"
    test_dir = tmp_path / "test"
    _write_aggregated(baseline_dir, n_windows=60, n_nodes=5,
                      cb_mean_us_fn=lambda w, n, s: 100.0)
    _write_aggregated(test_dir, n_windows=50, n_nodes=5,
                      cb_mean_us_fn=lambda w, n, s: 100.0)
    repo_config = DEFAULT_CONFIG_PATH
    if not repo_config.exists():
        pytest.skip("step_detector.yaml missing")

    runner = MultiMethodRunner(
        baseline_directory=baseline_dir,
        input_directory=test_dir,
        output_directory=tmp_path / "out",
        l1_config_path=repo_config,
        voting_rule="invalid_rule",
        k_threshold=2,
    )
    with pytest.raises(ValueError, match="unknown voting rule"):
        runner.run()


def test_multi_method_per_method_aggregation_uses_k_threshold(
    tmp_path: Path,
) -> None:
    """
    With k_threshold=999 (impossible), each per-method mapping should have
    all zeros (no window has 999 dirty series).
    """
    baseline_dir = tmp_path / "baseline"
    test_dir = tmp_path / "test"
    _write_aggregated(baseline_dir, n_windows=60, n_nodes=5,
                      cb_mean_us_fn=lambda w, n, s: 100.0)
    _write_aggregated(test_dir, n_windows=50, n_nodes=5,
                      cb_mean_us_fn=lambda w, n, s: 5000.0)  # huge anomaly
    repo_config = DEFAULT_CONFIG_PATH
    if not repo_config.exists():
        pytest.skip("step_detector.yaml missing")

    runner = MultiMethodRunner(
        baseline_directory=baseline_dir,
        input_directory=test_dir,
        output_directory=tmp_path / "out",
        l1_config_path=repo_config,
        voting_rule="any",
        k_threshold=999,   # impossible threshold
    )
    stats = runner.run()
    # No window should have ≥999 dirty series → all per-method counts must be 0
    for method, n in stats.per_method_n_dirty.items():
        assert n == 0, f"{method} flagged {n} windows with K=999, expected 0"
