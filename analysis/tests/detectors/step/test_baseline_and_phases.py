"""Tests for the Mode A baseline ingestion and phase detection."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path


from ros2_anomaly.detectors.step.config import (BaselineParams, Config, DetectorParams, InputParams, OutputParams)
from ros2_anomaly.detectors.step.detector import L1Detector, MetricConfig, Phase, Transform
from ros2_anomaly.detectors.step.runner import L1Runner


_HEADERS = [
    "window_start",
    "window_end",
    "window_id",
    "node_name",
    "cb_mean_us",
    "cpu_pct_mean",
]


def _iso(t_s: int) -> str:
    return datetime.fromtimestamp(t_s, tz=timezone.utc).isoformat().replace(
        "+00:00", "Z"
    )


def _write_session(
    directory: Path, rows: list[dict[str, object]], filename: str = "aggregated_000.csv"
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_HEADERS)
        writer.writeheader()
        for r in rows:
            writer.writerow({c: r.get(c, "") for c in _HEADERS})
    return path


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _metric_configs() -> dict[str, MetricConfig]:
    return {
        "cb_mean_us": MetricConfig(
            name="cb_mean_us",
            estimator_kind="mean_std",
            k_gating=3.0,
            transform=Transform.NONE,
        ),
        "cpu_pct_mean": MetricConfig(
            name="cpu_pct_mean",
            estimator_kind="mean_std",
            k_gating=3.0,
            transform=Transform.NONE,
        ),
    }


def _base_config(
    traces_dir: Path,
    output_dir: Path,
    *,
    baseline_dir: Path | None = None,
    k_warmup: int = 5,
    n_min: int = 10,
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
        baseline=BaselineParams(
            directory=baseline_dir,
            aggregated_prefix="aggregated",
        ),
        output=OutputParams(
            directory=output_dir,
            alerts_filename="alerts.csv",
            gating_filename="gating.csv",
        ),
        metrics=_metric_configs(),
    )


class TestDetectorPhase:
    def test_phase_is_warmup_initially(self):
        det = L1Detector(
            metric_configs=_metric_configs(),
            k_warmup_windows=3,
            n_min_samples=5,
        )
        assert det.phase() == Phase.WARMUP

    def test_phase_transitions_to_accumulating_after_warmup(self):
        det = L1Detector(
            metric_configs=_metric_configs(),
            k_warmup_windows=2,
            n_min_samples=50,
        )
        for wid in range(2):
            det.process_sample(
                node_name="/a", metric="cb_mean_us", value=1.0,
                window_id=wid, window_start_ns=wid * 30_000_000_000,
            )
            det.close_window()
        # Warm-up over but only 2 samples per series; n_min is 50.
        assert det.phase() == Phase.ACCUMULATING

    def test_phase_transitions_to_detection_when_all_series_ready(self):
        det = L1Detector(
            metric_configs=_metric_configs(),
            k_warmup_windows=0,
            n_min_samples=3,
        )
        for wid in range(5):
            det.process_sample(
                node_name="/a", metric="cb_mean_us", value=1.0 + wid * 0.01,
                window_id=wid, window_start_ns=wid * 30_000_000_000,
            )
            det.close_window()
        # 5 samples, n_min=3, warm-up over.
        assert det.phase() == Phase.DETECTION


class TestReadinessStats:
    def test_stats_count_series(self):
        det = L1Detector(
            metric_configs=_metric_configs(),
            k_warmup_windows=0,
            n_min_samples=3,
        )
        # Two series with enough samples, one without.
        for _ in range(5):
            det.process_sample(
                node_name="/a", metric="cb_mean_us", value=1.0,
                window_id=0, window_start_ns=0,
            )
            det.process_sample(
                node_name="/b", metric="cb_mean_us", value=2.0,
                window_id=0, window_start_ns=0,
            )
        det.process_sample(
            node_name="/c", metric="cb_mean_us", value=3.0,
            window_id=0, window_start_ns=0,
        )
        det.close_window()

        stats = det.readiness_stats()
        assert stats.total_series == 3
        assert stats.active == 2  # /a and /b each have 5 samples
        assert stats.accumulating == 1  # /c has only 1


class TestBaselineIngestion:
    def test_ingest_baseline_sample_adds_to_buffer(self):
        det = L1Detector(metric_configs=_metric_configs())
        admitted = det.ingest_baseline_sample(
            node_name="/n", metric="cb_mean_us", value=5.0,
            window_start_ns=100,
        )
        assert admitted
        assert det.buffer.size("/n::cb_mean_us") == 1

    def test_ingest_baseline_ignores_unknown_metric(self):
        det = L1Detector(metric_configs=_metric_configs())
        admitted = det.ingest_baseline_sample(
            node_name="/n", metric="nonexistent", value=5.0,
            window_start_ns=100,
        )
        assert not admitted

    def test_ingest_baseline_does_not_advance_warmup_counter(self):
        det = L1Detector(
            metric_configs=_metric_configs(),
            k_warmup_windows=5,
        )
        for _ in range(100):
            det.ingest_baseline_sample(
                node_name="/n", metric="cb_mean_us", value=1.0,
                window_start_ns=0,
            )
        assert det.windows_closed == 0
        assert det.in_warmup

    def test_complete_baseline_forces_out_of_warmup(self):
        det = L1Detector(
            metric_configs=_metric_configs(),
            k_warmup_windows=5,
        )
        det.complete_baseline()
        assert not det.in_warmup

    def test_complete_baseline_does_not_rewind_warmup_counter(self):
        """If the detector has already closed more windows than k_warmup,
        complete_baseline() should NOT reduce the counter."""
        det = L1Detector(
            metric_configs=_metric_configs(),
            k_warmup_windows=5,
        )
        det._windows_closed = 20  # simulate progress
        det.complete_baseline()
        assert det.windows_closed == 20


class TestRunnerModeA:
    def test_baseline_mode_populates_buffer_before_live(self, tmp_workdir: Path):
        baseline_dir = tmp_workdir / "baseline"
        live_dir = tmp_workdir / "live"
        output_dir = tmp_workdir / "out"

        # Baseline: 30 windows of stable values around 2.0ms and 15% CPU.
        import random
        rng = random.Random(1)
        baseline_rows = []
        for wid in range(30):
            baseline_rows.append({
                "window_start": _iso(wid * 30),
                "window_end": _iso((wid + 1) * 30),
                "window_id": wid,
                "node_name": "/nav",
                "cb_mean_us": 2.0 + rng.uniform(-0.05, 0.05),
                "cpu_pct_mean": 15.0 + rng.uniform(-0.3, 0.3),
            })
        _write_session(baseline_dir, baseline_rows)

        # Live: 5 windows with an outlier in window 2.
        live_rows = []
        for wid in range(5):
            is_anomaly = (wid == 2)
            live_rows.append({
                "window_start": _iso((100 + wid) * 30),
                "window_end": _iso((101 + wid) * 30),
                "window_id": 100 + wid,
                "node_name": "/nav",
                "cb_mean_us": 2.0 if not is_anomaly else 50.0,
                "cpu_pct_mean": 15.0 if not is_anomaly else 90.0,
            })
        _write_session(live_dir, live_rows)

        config = _base_config(
            live_dir, output_dir,
            baseline_dir=baseline_dir,
            k_warmup=5, n_min=10,
        )
        runner = L1Runner(config)
        runner.run()

        # The anomaly in live window 102 should be flagged from the very
        # first live window, because the baseline already populated the
        # buffer well beyond n_min.
        alerts = _read_csv(output_dir / "alerts.csv")
        assert len(alerts) >= 1
        # All alerts must target the anomalous window 102.
        assert all(int(a["window_id"]) == 102 for a in alerts)

        # Runner stats should show baseline consumption.
        assert runner.stats.baseline_rows_consumed == 30
        assert runner.stats.baseline_samples_admitted == 60  # 30 * 2 metrics

    def test_mode_b_without_baseline_traverses_warmup(self, tmp_workdir: Path):
        live_dir = tmp_workdir / "live"
        output_dir = tmp_workdir / "out"

        # 10 windows, anomaly in window 8.
        rows = []
        for wid in range(10):
            is_anomaly = (wid == 8)
            rows.append({
                "window_start": _iso(wid * 30),
                "window_end": _iso((wid + 1) * 30),
                "window_id": wid,
                "node_name": "/nav",
                "cb_mean_us": 2.0 if not is_anomaly else 50.0,
                "cpu_pct_mean": 15.0 if not is_anomaly else 90.0,
            })
        _write_session(live_dir, rows)

        config = _base_config(
            live_dir, output_dir,
            baseline_dir=None,
            k_warmup=3, n_min=3,
        )
        runner = L1Runner(config)
        runner.run()

        # In Mode B, the anomaly at window 8 should still be flagged
        # because warm-up (k_gating=3) and accumulation (n_min=3) are both complete.
        alerts = _read_csv(output_dir / "alerts.csv")
        assert len(alerts) >= 1
        assert all(int(a["window_id"]) == 8 for a in alerts)
        # No baseline rows consumed in Mode B.
        assert runner.stats.baseline_rows_consumed == 0


class TestLogging:
    """Smoke tests for the logging output. We do not assert exact strings,
    only that the expected log messages appear at the expected points.
    """

    def test_mode_a_logs_baseline_phases(self, tmp_workdir: Path, caplog):
        import logging
        baseline_dir = tmp_workdir / "baseline"
        live_dir = tmp_workdir / "live"
        output_dir = tmp_workdir / "out"

        baseline_rows = [
            {
                "window_start": _iso(wid * 30),
                "window_end": _iso((wid + 1) * 30),
                "window_id": wid,
                "node_name": "/nav",
                "cb_mean_us": 2.0,
                "cpu_pct_mean": 15.0,
            }
            for wid in range(5)
        ]
        _write_session(baseline_dir, baseline_rows)

        live_rows = [
            {
                "window_start": _iso((100 + wid) * 30),
                "window_end": _iso((101 + wid) * 30),
                "window_id": 100 + wid,
                "node_name": "/nav",
                "cb_mean_us": 2.0,
                "cpu_pct_mean": 15.0,
            }
            for wid in range(3)
        ]
        _write_session(live_dir, live_rows)

        config = _base_config(
            live_dir, output_dir,
            baseline_dir=baseline_dir,
            k_warmup=2, n_min=3,
        )

        with caplog.at_level(logging.INFO, logger="ros2_anomaly.detectors.step.runner"):
            L1Runner(config).run()

        text = caplog.text
        assert "Mode A" in text
        assert "Baseline phase starting" in text
        assert "Baseline phase complete" in text
        assert "Switching to live detection" in text
        assert "shutdown summary" in text

    def test_mode_b_logs_cold_start(self, tmp_workdir: Path, caplog):
        import logging
        live_dir = tmp_workdir / "live"
        output_dir = tmp_workdir / "out"

        rows = [
            {
                "window_start": _iso(wid * 30),
                "window_end": _iso((wid + 1) * 30),
                "window_id": wid,
                "node_name": "/nav",
                "cb_mean_us": 2.0,
                "cpu_pct_mean": 15.0,
            }
            for wid in range(5)
        ]
        _write_session(live_dir, rows)

        config = _base_config(
            live_dir, output_dir,
            baseline_dir=None,
            k_warmup=2, n_min=3,
        )

        with caplog.at_level(logging.INFO, logger="ros2_anomaly.detectors.step.runner"):
            L1Runner(config).run()

        text = caplog.text
        assert "Mode B" in text
        assert "Baseline phase starting" not in text
        assert "WARMUP" in text or "warmup" in text.lower()
