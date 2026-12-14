"""Tests for configuration loading from YAML."""

from __future__ import annotations

from pathlib import Path

import pytest

from ros2_anomaly.detectors.step.config import DEFAULT_CONFIG_PATH, load_config
from ros2_anomaly.detectors.step.detector import Transform


class TestLoadConfig:
    def test_none_returns_defaults(self):
        cfg = load_config(None)
        assert cfg.detector.k_warmup_windows == 5
        assert cfg.detector.n_min_samples == 20
        assert cfg.input.aggregated_prefix == "aggregated"
        # Default metrics include the expected keys.
        assert "cb_mean_us" in cfg.metrics
        assert "cpu_pct_mean" in cfg.metrics

    def test_missing_file_raises(self, tmp_workdir: Path):
        import pytest
        with pytest.raises(FileNotFoundError):
            load_config(tmp_workdir / "nonexistent.yaml")

    def test_partial_override_keeps_other_defaults(self, tmp_workdir: Path):
        path = tmp_workdir / "config.yaml"
        path.write_text(
            """
detector:
  k_warmup_windows: 42
""",
            encoding="utf-8",
        )
        cfg = load_config(path)
        assert cfg.detector.k_warmup_windows == 42
        # Other detector defaults still present.
        assert cfg.detector.n_min_samples == 20
        # Metrics defaults still present.
        assert "cb_mean_us" in cfg.metrics

    def test_metrics_section_replaces_defaults(self, tmp_workdir: Path):
        path = tmp_workdir / "config.yaml"
        path.write_text(
            """
metrics:
  cb_mean_us:
    estimator: median_mad
    k: 5.0
    transform: log
""",
            encoding="utf-8",
        )
        cfg = load_config(path)
        # Only the explicitly listed metric survives.
        assert set(cfg.metrics.keys()) == {"cb_mean_us"}
        m = cfg.metrics["cb_mean_us"]
        assert m.estimator_kind == "median_mad"
        assert m.k_gating == 5.0
        assert m.k_alert == 5.0  # defaults to k_gating when not specified
        assert m.transform is Transform.LOG

    def test_invalid_transform_raises(self, tmp_workdir: Path):
        path = tmp_workdir / "config.yaml"
        path.write_text(
            """
metrics:
  cb_mean_us:
    transform: sqrt
""",
            encoding="utf-8",
        )
        with pytest.raises(ValueError):
            load_config(path)

    def test_full_config_parses_without_errors(self, tmp_workdir: Path):
        # Smoke test of the canonical config bundled with the project.
        path = DEFAULT_CONFIG_PATH
        cfg = load_config(path)
        assert cfg.detector.k_warmup_windows == 5
        assert "cb_mean_us" in cfg.metrics
