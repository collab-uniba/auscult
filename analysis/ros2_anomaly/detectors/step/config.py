"""Configuration loading and validation for the L1 detector.

The configuration is split into four sections:

* ``detector``: parameters that govern the detection logic itself
  (warm-up, buffer sizing, exclusion policy, gating threshold).
* ``input``: where to read collector CSVs from, and how often to poll.
* ``output``: where to write alert and gating CSVs.
* ``metrics``: per-metric configuration (estimator, k, transform). Only
  metrics listed here are analysed by L1; any other column in the
  collector CSV is ignored.

Defaults are applied when sections or individual keys are missing. CLI
arguments can override values after loading, so the CLI layer does not
need to know about the YAML schema.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from ros2_anomaly.config import CONFIGS_DIR

from .detector import MetricConfig, Transform

# Canonical configuration of the Step detector shipped with the repository
#. ``load_config(None)`` still
# returns the built-in defaults; pass this path to load the canonical file.
DEFAULT_CONFIG_PATH = CONFIGS_DIR / "step_detector.yaml"


# ------------------------------------------------------------------
# Default metric configurations
# ------------------------------------------------------------------
#
# Choice of transform and estimator for each metric is driven by the
# expected distribution shape on ROS 2 systems:
#
#   * Callback latency (cb_*_us) is typically log-normal with a heavy
#     right tail. Log transform + mean/std gives a reasonable baseline
#     for the paper; median/MAD is available as an alternative for the
#     ablation study.
#
#   * CPU percentage and memory are bounded or slowly varying; plain
#     mean/std without transform is adequate.
#
#   * Count-like metrics (cb_count, pub_count) can be zero and are not
#     log-normal. Median/MAD is more robust when a node occasionally
#     skips a window.
#
#   * Context switch rates can be bursty; median/MAD absorbs the bursts
#     without inflating sigma.
#
# These defaults are informed guesses and will be revisited once we
# see real distributions on TIAGo Pro traces.

_DEFAULT_METRICS: dict[str, MetricConfig] = {
    "cb_mean_us": MetricConfig(
        name="cb_mean_us",
        estimator_kind="mean_std",
        k_gating=3.0, k_alert=8.0,
        transform=Transform.LOG,
    ),
    "cb_p95_us": MetricConfig(
        name="cb_p95_us",
        estimator_kind="mean_std",
        k_gating=3.0, k_alert=8.0,
        transform=Transform.LOG,
    ),
    "cb_p99_us": MetricConfig(
        name="cb_p99_us",
        estimator_kind="median_mad",
        k_gating=4.4478, k_alert=10.0,
        transform=Transform.LOG,
    ),
    "cb_max_us": MetricConfig(
        name="cb_max_us",
        estimator_kind="median_mad",
        k_gating=4.4478, k_alert=10.0,
        transform=Transform.LOG,
    ),
    "cb_std_us": MetricConfig(
        name="cb_std_us",
        estimator_kind="median_mad",
        k_gating=4.4478, k_alert=10.0,
        transform=Transform.NONE,
    ),
    "cb_count": MetricConfig(
        name="cb_count",
        estimator_kind="median_mad",
        k_gating=4.4478, k_alert=10.0,
        transform=Transform.NONE,
    ),
    "pub_count": MetricConfig(
        name="pub_count",
        estimator_kind="median_mad",
        k_gating=4.4478, k_alert=10.0,
        transform=Transform.NONE,
    ),
    "cpu_pct_mean": MetricConfig(
        name="cpu_pct_mean",
        estimator_kind="mean_std",
        k_gating=3.0, k_alert=8.0,
        transform=Transform.NONE,
    ),
    "cpu_pct_max": MetricConfig(
        name="cpu_pct_max",
        estimator_kind="mean_std",
        k_gating=3.0, k_alert=8.0,
        transform=Transform.NONE,
    ),
    "rss_mb_mean": MetricConfig(
        name="rss_mb_mean",
        estimator_kind="mean_std",
        k_gating=3.0, k_alert=8.0,
        transform=Transform.NONE,
    ),
    "cb_cpu_share": MetricConfig(
        name="cb_cpu_share",
        estimator_kind="mean_std",
        k_gating=3.0, k_alert=8.0,
        transform=Transform.NONE,
    ),
    "vol_ctx_per_s": MetricConfig(
        name="vol_ctx_per_s",
        estimator_kind="median_mad",
        k_gating=4.4478, k_alert=10.0,
        transform=Transform.NONE,
    ),
    "invol_ctx_per_s": MetricConfig(
        name="invol_ctx_per_s",
        estimator_kind="median_mad",
        k_gating=4.4478, k_alert=10.0,
        transform=Transform.NONE,
    ),
}


@dataclass(slots=True)
class DetectorParams:
    """Top-level detector knobs.

    Default values are tuned for the collector's aggregated CSV input
    (one sample per (node, metric) per window). For raw-event input
    where hundreds of samples per window are expected, n_min_samples
    should be raised proportionally (e.g. 200 or more).
    """
    k_warmup_windows: int = 5
    n_min_samples: int = 20
    t_max_seconds: float = 600.0
    ring_buffer_capacity: int = 2000
    exclude_flagged_from_buffer: bool = True
    max_violations_per_series: int = 0
    # Number of windows after warm-up during which flagged samples are
    # STILL admitted into the reference buffer, regardless of
    # ``exclude_flagged_from_buffer``. Lets L1 adapt to a live regime
    # that differs from the baseline without locking into persistent
    # false positives. Default 0 = feature disabled (back-compat).
    grace_period_windows: int = 0


@dataclass(slots=True)
class InputParams:
    """Where to read collector CSVs."""
    directory: Path = Path("./traces")
    aggregated_prefix: str = "aggregated"
    poll_interval_seconds: float = 1.0
    # If True, the CLI reads the input file once to completion and exits.
    # Useful for offline analysis and unit/integration tests.
    batch_mode: bool = False


@dataclass(slots=True)
class BaselineParams:
    """Where to read the optional baseline session from.

    If ``directory`` is set, the runner consumes this baseline session
    first (without emitting alerts or gating) to pre-populate the
    reference buffer. Afterwards it switches to the regular input
    directory for live detection.

    If ``directory`` is None, no baseline phase runs and the detector
    starts cold (current default behaviour).
    """
    directory: Path | None = None
    aggregated_prefix: str = "aggregated"


@dataclass(slots=True)
class OutputParams:
    """Where to write L1 outputs."""
    directory: Path = Path("./l1_output")
    alerts_filename: str = "alerts.csv"
    gating_filename: str = "gating.csv"


@dataclass(slots=True)
class Config:
    """Full configuration bundle."""
    detector: DetectorParams = field(default_factory=DetectorParams)
    input: InputParams = field(default_factory=InputParams)
    baseline: BaselineParams = field(default_factory=BaselineParams)
    output: OutputParams = field(default_factory=OutputParams)
    metrics: dict[str, MetricConfig] = field(
        default_factory=lambda: dict(_DEFAULT_METRICS)
    )


def _parse_transform(value: str) -> Transform:
    normalized = value.strip().lower()
    try:
        return Transform(normalized)
    except ValueError as exc:
        valid = ", ".join(t.value for t in Transform)
        raise ValueError(
            f"Invalid transform {value!r}. Valid values: {valid}."
        ) from exc


def _parse_metric(name: str, payload: dict[str, Any]) -> MetricConfig:
    estimator_kind = str(payload.get("estimator", "mean_std"))

    # Support three styles of k specification:
    # 1. New style: explicit k_gating and optional k_alert (k_alert defaults
    #    to k_gating if omitted).
    # 2. Old style: a single "k" value, used for both thresholds (backward
    #    compatible single-threshold semantics).
    # 3. Nothing specified: fall back to estimator-appropriate default.
    k_gating_raw = payload.get("k_gating")
    k_alert_raw = payload.get("k_alert")
    k_legacy = payload.get("k")

    if k_gating_raw is not None:
        k_gating = float(k_gating_raw)
    elif k_legacy is not None:
        k_gating = float(k_legacy)
    else:
        k_gating = 4.4478 if estimator_kind == "median_mad" else 3.0

    if k_alert_raw is not None:
        k_alert: float | None = float(k_alert_raw)
    elif k_legacy is not None:
        # Old single-threshold style: alert = gating.
        k_alert = float(k_legacy)
    else:
        # No explicit alert; MetricConfig.__post_init__ will default it
        # to k_gating.
        k_alert = None

    transform_raw = str(payload.get("transform", "none"))
    transform = _parse_transform(transform_raw)

    def _opt_float(key: str) -> float | None:
        v = payload.get(key)
        return float(v) if v is not None else None

    absolute_floor = _opt_float("absolute_floor")
    absolute_floor_gating = _opt_float("absolute_floor_gating")
    absolute_floor_alert = _opt_float("absolute_floor_alert")

    return MetricConfig(
        name=name,
        estimator_kind=estimator_kind,
        k_gating=k_gating,
        k_alert=k_alert,
        transform=transform,
        absolute_floor=absolute_floor,
        absolute_floor_gating=absolute_floor_gating,
        absolute_floor_alert=absolute_floor_alert,
    )


def load_config(path: Path | str | None) -> Config:
    """Load the configuration from a YAML file, applying defaults.

    If ``path`` is None, returns a Config with the built-in defaults.
    If ``path`` is provided but the file does not exist, raises
    ``FileNotFoundError``: silently falling back to defaults when the
    user explicitly asked for a config file would mask configuration
    errors. Unknown keys are tolerated.
    """
    config = Config()
    if path is None:
        return config

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Config file not found: {path}. "
            f"Pass a valid path or omit --config to use the built-in defaults."
        )

    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    if not isinstance(data, dict):
        raise ValueError(
            f"Invalid configuration file {path}: top level must be a mapping."
        )

    det = data.get("detector", {}) or {}
    if det:
        config.detector = DetectorParams(
            k_warmup_windows=int(
                det.get("k_warmup_windows", config.detector.k_warmup_windows)
            ),
            n_min_samples=int(
                det.get("n_min_samples", config.detector.n_min_samples)
            ),
            t_max_seconds=float(
                det.get("t_max_seconds", config.detector.t_max_seconds)
            ),
            ring_buffer_capacity=int(
                det.get(
                    "ring_buffer_capacity", config.detector.ring_buffer_capacity
                )
            ),
            exclude_flagged_from_buffer=bool(
                det.get(
                    "exclude_flagged_from_buffer",
                    config.detector.exclude_flagged_from_buffer,
                )
            ),
            max_violations_per_series=int(
                det.get(
                    "max_violations_per_series",
                    config.detector.max_violations_per_series,
                )
            ),
            grace_period_windows=int(
                det.get(
                    "grace_period_windows",
                    config.detector.grace_period_windows,
                )
            ),
        )

    inp = data.get("input", {}) or {}
    if inp:
        config.input = InputParams(
            directory=Path(inp.get("directory", config.input.directory)),
            aggregated_prefix=str(
                inp.get("aggregated_prefix", config.input.aggregated_prefix)
            ),
            poll_interval_seconds=float(
                inp.get(
                    "poll_interval_seconds", config.input.poll_interval_seconds
                )
            ),
            batch_mode=bool(inp.get("batch_mode", config.input.batch_mode)),
        )

    base = data.get("baseline", {}) or {}
    if base:
        base_dir = base.get("directory")
        config.baseline = BaselineParams(
            directory=Path(base_dir) if base_dir else None,
            aggregated_prefix=str(
                base.get("aggregated_prefix", config.baseline.aggregated_prefix)
            ),
        )

    out = data.get("output", {}) or {}
    if out:
        config.output = OutputParams(
            directory=Path(out.get("directory", config.output.directory)),
            alerts_filename=str(
                out.get("alerts_filename", config.output.alerts_filename)
            ),
            gating_filename=str(
                out.get("gating_filename", config.output.gating_filename)
            ),
        )

    metrics = data.get("metrics")
    if isinstance(metrics, dict) and metrics:
        # Replace the defaults entirely if the user provided a metrics section,
        # so they can disable default metrics by omission.
        config.metrics = {
            name: _parse_metric(name, payload or {})
            for name, payload in metrics.items()
        }

    return config
