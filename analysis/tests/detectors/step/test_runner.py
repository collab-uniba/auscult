"""End-to-end tests for L1Runner.

These tests simulate a collector session by writing synthetic aggregated
CSV files and then driving the runner in batch mode. We verify that the
runner emits plausible alerts and gating entries.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path


from ros2_anomaly.detectors.step.config import Config, DetectorParams, InputParams, OutputParams
from ros2_anomaly.detectors.step.detector import MetricConfig, Transform
from ros2_anomaly.detectors.step.runner import L1Runner


# A minimal subset of the 35-column collector schema; only the columns
# the runner cares about need to be present.
_HEADERS = [
    "window_start",
    "window_end",
    "window_id",
    "node_name",
    "cb_mean_us",
    "cb_count",
    "cpu_pct_mean",
]


def _write_session(
    directory: Path,
    rows: list[dict[str, object]],
    filename: str = "aggregated_000.csv",
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_HEADERS)
        writer.writeheader()
        for r in rows:
            writer.writerow({c: r.get(c, "") for c in _HEADERS})
    return path


def _iso(t_s: int) -> str:
    # Build a deterministic ISO 8601 UTC timestamp from an integer offset.
    from datetime import datetime, timezone
    return datetime.fromtimestamp(t_s, tz=timezone.utc).isoformat().replace(
        "+00:00", "Z"
    )


def _build_minimal_config(
    traces_dir: Path, output_dir: Path, *, k_warmup: int = 2, n_min: int = 5
) -> Config:
    return Config(
        detector=DetectorParams(
            k_warmup_windows=k_warmup,
            n_min_samples=n_min,
            t_max_seconds=1e9,
            ring_buffer_capacity=500,
            exclude_flagged_from_buffer=True,
            max_violations_per_series=0,
        ),
        input=InputParams(
            directory=traces_dir,
            aggregated_prefix="aggregated",
            poll_interval_seconds=0.05,
            batch_mode=True,
        ),
        output=OutputParams(
            directory=output_dir,
            alerts_filename="alerts.csv",
            gating_filename="gating.csv",
        ),
        metrics={
            "cb_mean_us": MetricConfig(
                name="cb_mean_us",
                estimator_kind="mean_std",
                k_gating=3.0,
                transform=Transform.LOG,
            ),
            "cpu_pct_mean": MetricConfig(
                name="cpu_pct_mean",
                estimator_kind="mean_std",
                k_gating=3.0,
                transform=Transform.NONE,
            ),
        },
    )


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class TestRunnerEndToEnd:
    def test_batch_produces_gating_for_every_window(self, tmp_workdir: Path):
        traces = tmp_workdir / "traces"
        output = tmp_workdir / "out"

        rows: list[dict[str, object]] = []
        # Six windows, two nodes each. Stable values, no anomalies.
        for wid in range(6):
            for node in ["/a", "/b"]:
                rows.append({
                    "window_start": _iso(wid * 30),
                    "window_end": _iso((wid + 1) * 30),
                    "window_id": wid,
                    "node_name": node,
                    "cb_mean_us": 2.0,
                    "cb_count": 100,
                    "cpu_pct_mean": 15.0,
                })
        _write_session(traces, rows)

        config = _build_minimal_config(traces, output, k_warmup=2, n_min=2)
        runner = L1Runner(config)
        runner.run()

        gating = _read_csv(output / "gating.csv")
        alerts = _read_csv(output / "alerts.csv")

        # Two metrics x 2 nodes x 6 windows = 24 gating entries.
        assert len(gating) == 24
        # All clean, no anomalies were injected.
        assert all(g["is_clean"] == "1" for g in gating)
        # No alerts.
        assert alerts == []

    def test_injected_outlier_produces_alert_and_dirty_gating(
        self, tmp_workdir: Path
    ):
        traces = tmp_workdir / "traces"
        output = tmp_workdir / "out"

        rows: list[dict[str, object]] = []
        rng = random.Random(42)
        # 10 clean windows.
        for wid in range(10):
            rows.append({
                "window_start": _iso(wid * 30),
                "window_end": _iso((wid + 1) * 30),
                "window_id": wid,
                "node_name": "/nav",
                "cb_mean_us": 2.0 + rng.uniform(-0.1, 0.1),
                "cb_count": 100,
                "cpu_pct_mean": 15.0 + rng.uniform(-0.5, 0.5),
            })
        # One blatantly anomalous window.
        rows.append({
            "window_start": _iso(10 * 30),
            "window_end": _iso(11 * 30),
            "window_id": 10,
            "node_name": "/nav",
            "cb_mean_us": 200.0,  # ~100x normal
            "cb_count": 100,
            "cpu_pct_mean": 90.0,  # also anomalous
        })
        _write_session(traces, rows)

        config = _build_minimal_config(traces, output, k_warmup=2, n_min=3)
        runner = L1Runner(config)
        runner.run()

        alerts = _read_csv(output / "alerts.csv")
        gating = _read_csv(output / "gating.csv")

        # At least one alert for the injected outlier.
        assert len(alerts) >= 1
        flagged_metrics = {a["metric"] for a in alerts}
        # Both anomalous metrics should fire.
        assert "cb_mean_us" in flagged_metrics
        assert "cpu_pct_mean" in flagged_metrics

        # The last window's gating rows should be dirty.
        last_gating = [g for g in gating if int(g["window_id"]) == 10]
        assert len(last_gating) == 2  # cb_mean_us and cpu_pct_mean series
        assert all(g["is_clean"] == "0" for g in last_gating)

    def test_alert_bounds_are_in_original_units_for_log_transform(
        self, tmp_workdir: Path
    ):
        """When log transform is configured, bounds in the alert file
        must be in original units (ms), not log-space."""
        traces = tmp_workdir / "traces"
        output = tmp_workdir / "out"

        rows: list[dict[str, object]] = []
        for wid in range(15):
            rows.append({
                "window_start": _iso(wid * 30),
                "window_end": _iso((wid + 1) * 30),
                "window_id": wid,
                "node_name": "/nav",
                "cb_mean_us": 2.0,
                "cb_count": 100,
                "cpu_pct_mean": 15.0,
            })
        # Anomaly window.
        rows.append({
            "window_start": _iso(15 * 30),
            "window_end": _iso(16 * 30),
            "window_id": 15,
            "node_name": "/nav",
            "cb_mean_us": 500.0,
            "cb_count": 100,
            "cpu_pct_mean": 15.0,
        })
        _write_session(traces, rows)

        config = _build_minimal_config(traces, output, k_warmup=2, n_min=5)
        runner = L1Runner(config)
        runner.run()

        alerts = _read_csv(output / "alerts.csv")
        cb_alerts = [a for a in alerts if a["metric"] == "cb_mean_us"]
        assert len(cb_alerts) >= 1
        upper = float(cb_alerts[0]["upper_bound"])
        # In original units, the upper bound should be on the order of the
        # seeded samples (~2 ms), not log(2) ~ 0.69.
        assert 0.5 < upper < 100.0

    def test_unknown_column_in_collector_output_is_ignored(
        self, tmp_workdir: Path
    ):
        traces = tmp_workdir / "traces"
        output = tmp_workdir / "out"

        rows: list[dict[str, object]] = [
            {
                "window_start": _iso(0),
                "window_end": _iso(30),
                "window_id": 0,
                "node_name": "/a",
                "cb_mean_us": 2.0,
                "cb_count": 100,
                "cpu_pct_mean": 15.0,
            }
        ]
        _write_session(traces, rows)

        config = _build_minimal_config(traces, output)
        # Only subscribe to cb_mean_us; cpu_pct_mean should be ignored.
        config.metrics = {
            "cb_mean_us": MetricConfig(
                name="cb_mean_us",
                estimator_kind="mean_std",
                k_gating=3.0,
                transform=Transform.NONE,
            )
        }
        runner = L1Runner(config)
        runner.run()

        gating = _read_csv(output / "gating.csv")
        metrics_seen = {g["metric"] for g in gating}
        assert metrics_seen == {"cb_mean_us"}

    def test_file_rotation_during_batch(self, tmp_workdir: Path):
        traces = tmp_workdir / "traces"
        output = tmp_workdir / "out"

        # Only the latest file is consumed by design. We verify that a
        # session written across two files still produces output for the
        # latest file without error.
        rows_first: list[dict[str, object]] = [
            {
                "window_start": _iso(0),
                "window_end": _iso(30),
                "window_id": 0,
                "node_name": "/a",
                "cb_mean_us": 2.0,
                "cb_count": 100,
                "cpu_pct_mean": 15.0,
            },
        ]
        _write_session(traces, rows_first, filename="aggregated_000.csv")

        rows_second: list[dict[str, object]] = [
            {
                "window_start": _iso(30),
                "window_end": _iso(60),
                "window_id": 1,
                "node_name": "/a",
                "cb_mean_us": 2.1,
                "cb_count": 100,
                "cpu_pct_mean": 15.0,
            },
        ]
        _write_session(traces, rows_second, filename="aggregated_001.csv")

        config = _build_minimal_config(traces, output, k_warmup=1, n_min=2)
        runner = L1Runner(config)
        runner.run()

        # No crashes; gating emitted for at least the second file.
        gating = _read_csv(output / "gating.csv")
        assert len(gating) >= 1
