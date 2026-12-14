"""
Multi-method shallow ensemble: L1 stat gate + Z-score + SPOT + ADWIN.

This module is the "deployment-ready" entry point of the L1 detector. It runs
all four shallow detectors against the same baseline + test session and combines
their per-window predictions via a configurable voting rule, producing a single
consolidated `gating_ensemble.csv` and `alerts_ensemble.csv`.

Architecture:

    aggregated_*.csv (baseline)              aggregated_*.csv (test)
            │                                          │
            ▼                                          ▼
    ┌─────────────────────────────────────────────────────────┐
    │ MultiMethodRunner                                       │
    │                                                         │
    │   ┌──────────────┐  ┌─────────┐  ┌──────┐  ┌────────┐  │
    │   │ L1 stat gate │  │ Z-score │  │ SPOT │  │ ADWIN  │  │
    │   │ (existing)   │  │         │  │      │  │        │  │
    │   └──────┬───────┘  └────┬────┘  └──┬───┘  └────┬───┘  │
    │          │ flag          │ flag      │ flag      │ flag │
    │          └───────────────┴───────────┴───────────┘      │
    │                          │                              │
    │                          ▼                              │
    │   step.baselines.ensemble.ensemble_predictions          │
    │                          │                              │
    │                          ▼                              │
    │             gating_ensemble.csv                         │
    │             alerts_ensemble.csv                         │
    │             multi_method_summary.txt                    │
    └─────────────────────────────────────────────────────────┘

Usage (programmatic):

    from ros2_anomaly.detectors.step.config import DEFAULT_CONFIG_PATH
    from ros2_anomaly.detectors.step.multi_method import MultiMethodRunner
    runner = MultiMethodRunner(
        baseline_directory=Path("traces/session_baseline"),
        input_directory=Path("traces/session_test"),
        output_directory=Path("out/"),
        l1_config_path=DEFAULT_CONFIG_PATH,  # configs/step_detector.yaml
        voting_rule="majority",
        k_threshold=5,
    )
    runner.run()

Usage (CLI):

    python -m ros2_anomaly.detectors.step.cli_multi \\
        --baseline-directory traces/session_baseline \\
        --input-directory traces/session_test \\
        --output-directory out/ \\
        --voting-rule majority \\
        --k-threshold 5 \\
        --config configs/step_detector.yaml

Note on the L1 stat gate: this runner invokes the existing L1 batch pipeline
in-process via L1Runner. The L1 outputs (gating.csv, alerts.csv) are produced
as byproducts and live alongside the ensemble outputs in the same directory.
"""

from __future__ import annotations

import csv
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

logger = logging.getLogger(__name__)


# Numeric metrics consumed by the SotA detectors. Same list as
# experiments/run_baselines.py: mirrored here to keep the runner self-contained.
_NUMERIC_METRICS = [
    "cb_count", "cb_mean_us", "cb_std_us", "cb_min_us", "cb_max_us",
    "cb_p95_us", "cb_p99_us", "pub_count", "cb_cpu_time_us", "cb_cpu_share",
    "cpu_pct_mean", "cpu_pct_max", "rss_mb_mean", "rss_mb_max", "vms_mb_mean",
    "num_threads_mean", "io_read_kbs", "io_write_kbs",
    "vol_ctx_per_s", "invol_ctx_per_s",
    "global_cpu_pct", "global_ram_pct", "global_ram_avail_mb",
    "load_avg_1m", "load_avg_5m", "cpu_freq_ghz",
    "gpu_util_pct", "gpu_mem_used_mb", "gpu_temp_c",
]


@dataclass(slots=True)
class MultiMethodStats:
    """Summary stats produced by a MultiMethodRunner.run() call."""
    n_total_windows: int = 0
    n_anomaly_windows_pred: int = 0
    n_clean_windows_pred: int = 0
    per_method_n_dirty: dict[str, int] = field(default_factory=dict)
    n_common_series: int = 0
    voting_rule: str = ""
    k_threshold: int = 0


class MultiMethodRunner:
    """
    Run L1 stat gate + Z-score + SPOT + ADWIN against the same data and
    combine their per-window decisions via a voting rule.

    The L1 stat gate is invoked via the existing L1Runner. The three SotA
    detectors are invoked per-(node, metric) series via the unified
    `SeriesDetector` interface in `ros2_anomaly.detectors.step.baselines`.
    """

    METHODS = ("l1", "zscore", "spot", "adwin")

    def __init__(
        self,
        baseline_directory: Path,
        input_directory: Path,
        output_directory: Path,
        l1_config_path: Path,
        voting_rule: str = "majority",
        k_threshold: int = 5,
        sota_kwargs: dict[str, dict] | None = None,
    ) -> None:
        """
        Args:
            baseline_directory: traces/session_<ts> with aggregated_*.csv (no anomaly).
            input_directory: traces/session_<ts> with aggregated_*.csv (test phase).
            output_directory: where to write gating_ensemble.csv etc.
            l1_config_path: YAML config for the L1 stat gate.
            voting_rule: one of "any", "majority", "strict", "unanimous"
                (see ros2_anomaly.detectors.step.baselines.ensemble.VOTING_RULES).
            k_threshold: K for the cross-series aggregation rule (≥K dirty
                series → window dirty). Applied to all four detectors.
            sota_kwargs: optional per-method detector kwargs, e.g.
                {"zscore": {"k_threshold": 4.0}, "spot": {"q": 5e-4}}
        """
        self.baseline_directory = Path(baseline_directory)
        self.input_directory = Path(input_directory)
        self.output_directory = Path(output_directory)
        self.l1_config_path = Path(l1_config_path)
        self.voting_rule = voting_rule
        self.k_threshold = int(k_threshold)
        self.sota_kwargs = sota_kwargs or {}
        self.stats = MultiMethodStats(
            voting_rule=voting_rule, k_threshold=k_threshold
        )

    # ──────────────────────────────────────────────────────────────────
    # core orchestration
    # ──────────────────────────────────────────────────────────────────

    def run(self) -> MultiMethodStats:
        """
        Execute the full pipeline (UNIFORM version).

        Design:
          1. compute_raw_n_dirty() runs all 4 detectors via the unified
             SeriesDetector API, with the same fit/predict loop. L1 is no
             longer special-cased: it's just one of four detectors.
          2. Apply k_threshold per detector to get window-level dirty flags.
          3. Combine via voting rule.

        The classic L1Runner is still invoked as a byproduct to produce
        the rich gating.csv (per-series is_clean labels) consumed by L2.
        """
        # Step 1+2: read data, run all 4 detectors uniformly, get raw counts.
        # also_run_classic_l1=True writes the rich gating.csv as a side effect.
        raw = self.compute_raw_n_dirty(also_run_classic_l1=True)

        # Step 3: aggregate cross-series per method using k_threshold
        per_method_window_flag = self.aggregate_raw_with_k(raw, self.k_threshold)
        all_window_ids = set()
        for d in per_method_window_flag.values():
            all_window_ids.update(d.keys())
        window_ids_sorted = sorted(all_window_ids)

        # Step 4: combine via ensemble voting
        from ros2_anomaly.detectors.step.baselines.ensemble import ensemble_predictions
        votes_by_window = {
            w: [
                per_method_window_flag["l1"].get(w, 0),
                per_method_window_flag["zscore"].get(w, 0),
                per_method_window_flag["spot"].get(w, 0),
                per_method_window_flag["adwin"].get(w, 0),
            ]
            for w in window_ids_sorted
        }
        ensemble = ensemble_predictions(votes_by_window, rule=self.voting_rule)

        # Step 5: write outputs
        self._write_ensemble_csv(window_ids_sorted, ensemble, votes_by_window)
        self._write_summary(window_ids_sorted, per_method_window_flag, ensemble)

        # Stats
        self.stats.n_total_windows = len(window_ids_sorted)
        self.stats.n_anomaly_windows_pred = sum(ensemble.values())
        self.stats.n_clean_windows_pred = self.stats.n_total_windows - self.stats.n_anomaly_windows_pred
        for method, flags in per_method_window_flag.items():
            self.stats.per_method_n_dirty[method] = sum(flags.values())

        logger.info(
            "MultiMethod: %d/%d windows flagged as anomaly (rule=%s, K=%d)",
            self.stats.n_anomaly_windows_pred,
            self.stats.n_total_windows,
            self.voting_rule,
            self.k_threshold,
        )
        return self.stats

    # ──────────────────────────────────────────────────────────────────
    # public sweep API: compute raw counts once, apply many K + rules
    # ──────────────────────────────────────────────────────────────────

    def compute_raw_n_dirty(
        self, *, also_run_classic_l1: bool = True,
    ) -> dict[str, dict[int, int]]:
        """
        Run all 4 detectors with a UNIFORM per-series pipeline and return
        RAW per-window counts (NO K-threshold).

        Pipeline (same for all 4 methods):
          1. Read baseline & test aggregated_*.csv → per-(node, metric) values.
          2. For each common series:
             - Instantiate the detector via the unified `make_detector` factory.
             - For L1, the per-metric YAML config drives k_gating, transform,
               estimator and absolute_floor (each metric gets its own
               L1StatGateDetector instance with metric-specific parameters).
             - For Z/SPOT/ADWIN, fixed defaults apply (overridable via
               `sota_kwargs`).
          3. fit() on baseline values, predict() on each test value.
          4. Per detector, count #series flagged per window → raw count dict.

        Args:
            also_run_classic_l1: if True (default), additionally invoke the
                full L1Runner (subprocess-style in-process call) to produce
                the classic gating.csv + alerts.csv as a byproduct in the
                output directory. The classic gating.csv is needed by L2
                because it carries per-(series, window) is_clean labels with
                violation counts and other rich metadata. The uniform pipeline
                only produces window-level decisions.

        Returns:
            dict mapping method_name → {window_id: n_dirty_series_count}.
            Methods returned: "l1", "zscore", "spot", "adwin".
        """
        self.output_directory.mkdir(parents=True, exist_ok=True)

        # Load data once
        baseline_data = self._read_aggregated(self.baseline_directory)
        test_data = self._read_aggregated(self.input_directory)
        common_keys = set(baseline_data["series"].keys()) & set(test_data["series"].keys())
        self.stats.n_common_series = len(common_keys)

        # Optionally run classic L1 once for the rich gating.csv byproduct.
        # This output is consumed by L2/L3 (per-series is_clean labels),
        # which the uniform pipeline cannot produce on its own.
        if also_run_classic_l1:
            self._run_l1_classic_byproduct()

        # Uniform pipeline: same fit/predict loop for all 4 detectors.
        l1_metric_configs = self._load_l1_metric_configs()
        per_method_raw: dict[str, dict[int, int]] = {}
        for method in self.METHODS:
            per_method_raw[method] = self._run_uniform(
                method,
                baseline_data,
                test_data,
                l1_metric_configs=l1_metric_configs,
            )
        return per_method_raw

    def _run_uniform(
        self,
        method: str,
        baseline_data: dict,
        test_data: dict,
        l1_metric_configs: dict,
    ) -> dict[int, int]:
        """
        Run one detector via the uniform per-series API
        (fit on baseline, predict on test, aggregate counts per window).

        For method=="l1", series whose metric is NOT in the L1 YAML config
        are SKIPPED (never flagged). This matches the classic L1Detector
        behaviour, which returns Reason.UNKNOWN_METRIC for unknown metrics.
        """
        from ros2_anomaly.detectors.step.baselines import make_detector

        common_keys = (
            set(baseline_data["series"].keys()) & set(test_data["series"].keys())
        )
        n_dirty_per_window: dict[int, int] = {}
        for key in common_keys:
            node, metric = key
            # L1 silently ignores metrics not in its config: replicate that
            if method == "l1" and metric not in l1_metric_configs:
                # Still record the windows in the output map (with 0 contribution)
                for wid in test_data["windows"][key]:
                    n_dirty_per_window.setdefault(wid, 0)
                continue
            kwargs = self._detector_kwargs_for(method, metric, l1_metric_configs)
            det = make_detector(method, **kwargs)
            det.fit(baseline_data["series"][key])
            for v, wid in zip(test_data["series"][key], test_data["windows"][key]):
                if det.predict(v):
                    n_dirty_per_window[wid] = n_dirty_per_window.get(wid, 0) + 1
                else:
                    n_dirty_per_window.setdefault(wid, 0)
        return n_dirty_per_window

    def _detector_kwargs_for(
        self,
        method: str,
        metric: str,
        l1_metric_configs: dict,
    ) -> dict:
        """
        Resolve per-detector kwargs for a given metric.

        For L1, look up the per-metric MetricConfig (k_gating, transform,
        estimator, absolute_floor_gating) and translate it into the
        L1StatGateDetector init signature.

        For Z/SPOT/ADWIN, use the user-supplied sota_kwargs (or library
        defaults).
        """
        if method == "l1":
            cfg = l1_metric_configs.get(metric)
            if cfg is None:
                # Metric not in L1 config: fall back to safe defaults
                return {"k_gating": 3.0, "estimator": "median_mad",
                        "transform": "identity"}
            return {
                "k_gating": cfg["k_gating"],
                "estimator": cfg["estimator"],
                "transform": cfg["transform"],
                "absolute_floor_gating": cfg["absolute_floor_gating"],
                "n_min_samples": cfg["n_min_samples"],
                "exclude_flagged_from_buffer": cfg["exclude_flagged_from_buffer"],
                "ring_buffer_capacity": cfg["ring_buffer_capacity"],
            }
        return self.sota_kwargs.get(method, {})

    def _load_l1_metric_configs(self) -> dict:
        """
        Parse the L1 YAML config and produce a flat dict
        {metric_name: {k_gating, estimator, transform, absolute_floor_gating,
        n_min_samples, exclude_flagged_from_buffer, ring_buffer_capacity}}.

        These per-metric values drive the L1StatGateDetector instances.
        """
        from ros2_anomaly.detectors.step.config import load_config
        from ros2_anomaly.detectors.step.detector import Transform

        config = load_config(self.l1_config_path)
        # Map Transform enum → L1StatGateDetector kwarg
        transform_map = {Transform.NONE: "identity", Transform.LOG: "log"}
        out: dict[str, dict] = {}
        for metric_name, mc in config.metrics.items():
            out[metric_name] = {
                "k_gating": mc.k_gating,
                "estimator": mc.estimator_kind,
                "transform": transform_map.get(mc.transform, "identity"),
                "absolute_floor_gating": mc.effective_floor_gating,
                "n_min_samples": config.detector.n_min_samples,
                "exclude_flagged_from_buffer": config.detector.exclude_flagged_from_buffer,
                "ring_buffer_capacity": config.detector.ring_buffer_capacity,
            }
        return out

    def _run_l1_classic_byproduct(self) -> None:
        """
        Invoke the full L1Runner once to produce the classic gating.csv
        and alerts.csv (rich format for L2 consumption). This is independent
        of the uniform pipeline below: it's a byproduct for downstream tools.
        """
        from ros2_anomaly.detectors.step.config import load_config
        from ros2_anomaly.detectors.step.runner import L1Runner

        config = load_config(self.l1_config_path)
        config.input.directory = self.input_directory
        config.input.batch_mode = True
        config.baseline.directory = self.baseline_directory
        config.output.directory = self.output_directory
        runner = L1Runner(config=config, save_outputs=True, use_colors=False)
        runner.run()

    @staticmethod
    def aggregate_raw_with_k(
        raw_n_dirty: dict[str, dict[int, int]],
        k_threshold: int,
    ) -> dict[str, dict[int, int]]:
        """
        Apply K-rule: per-method, flag a window as dirty if at least K series
        are dirty in that window.

        Args:
            raw_n_dirty: output of `compute_raw_n_dirty()`.
            k_threshold: threshold to apply uniformly to all methods.

        Returns:
            dict mapping method_name → {window_id: 0/1}.
        """
        return {
            method: {w: (1 if c >= k_threshold else 0) for w, c in counts.items()}
            for method, counts in raw_n_dirty.items()
        }

    # ──────────────────────────────────────────────────────────────────
    # L1 stat gate (in-process via L1Runner)
    # ──────────────────────────────────────────────────────────────────

    def _run_l1_stat_gate_raw(self) -> dict[int, int]:
        """
        Run the L1 stat gate via L1Runner in batch mode.
        Returns the RAW per-window count: {window_id: n_dirty_series}.

        The K-threshold is NOT applied here: the caller is expected to
        apply it. This separation lets us run L1 once and apply many
        different K thresholds in postprocessing.

        Mutates a copy of the loaded Config so the runner reads/writes the
        directories specified to MultiMethodRunner instead of the static
        defaults baked into the YAML.
        """
        from ros2_anomaly.detectors.step.config import load_config
        from ros2_anomaly.detectors.step.runner import L1Runner

        config = load_config(self.l1_config_path)
        config.input.directory = self.input_directory
        config.input.batch_mode = True
        config.baseline.directory = self.baseline_directory
        config.output.directory = self.output_directory

        runner = L1Runner(config=config, save_outputs=True, use_colors=False)
        runner.run()

        gating = self.output_directory / "gating.csv"
        if not gating.exists():
            logger.warning("L1 did not produce gating.csv at %s", gating)
            return {}
        n_dirty: dict[int, int] = {}
        with gating.open() as fh:
            for row in csv.DictReader(fh):
                try:
                    w = int(row["window_id"])
                    ic = int(row["is_clean"])
                except (KeyError, ValueError):
                    continue
                if w not in n_dirty:
                    n_dirty[w] = 0
                if ic == 0:
                    n_dirty[w] += 1
        return n_dirty

    def _run_l1_stat_gate(self) -> dict[int, int]:
        """Backward-compatible wrapper: K-thresholded version."""
        n_dirty = self._run_l1_stat_gate_raw()
        return {w: (1 if c >= self.k_threshold else 0) for w, c in n_dirty.items()}

    # ──────────────────────────────────────────────────────────────────
    # SotA per-series detection
    # ──────────────────────────────────────────────────────────────────

    @staticmethod
    def _read_aggregated(session_dir: Path) -> dict:
        """Bucket aggregated CSV samples by (node, metric) → list[float]."""
        files = sorted(session_dir.glob("aggregated_*.csv"))
        if not files:
            raise FileNotFoundError(f"No aggregated_*.csv in {session_dir}")
        series: dict[tuple[str, str], list[float]] = {}
        windows: dict[tuple[str, str], list[int]] = {}
        for f in files:
            with f.open() as fh:
                for row in csv.DictReader(fh):
                    node = row.get("node_name", "")
                    if not node:
                        continue
                    try:
                        wid = int(row.get("window_id", "-1"))
                    except ValueError:
                        continue
                    for metric in _NUMERIC_METRICS:
                        if metric not in row:
                            continue
                        v = row[metric]
                        if v == "" or v is None:
                            continue
                        try:
                            fv = float(v)
                        except ValueError:
                            continue
                        if math.isnan(fv):
                            continue
                        key = (node, metric)
                        series.setdefault(key, []).append(fv)
                        windows.setdefault(key, []).append(wid)
        return {"series": series, "windows": windows}

    def _run_sota_detector_raw(
        self,
        method: str,
        baseline_data: dict,
        test_data: dict,
        detector_kwargs: dict,
    ) -> dict[int, int]:
        """
        Run one SotA detector per-series and return RAW counts (no K-threshold).
        Returns: {window_id: n_dirty_series_count}.
        """
        from ros2_anomaly.detectors.step.baselines import make_detector

        common_keys = set(baseline_data["series"].keys()) & set(test_data["series"].keys())
        n_dirty_per_window: dict[int, int] = {}
        for key in common_keys:
            det = make_detector(method, **detector_kwargs)
            det.fit(baseline_data["series"][key])
            for v, wid in zip(test_data["series"][key], test_data["windows"][key]):
                if det.predict(v):
                    n_dirty_per_window[wid] = n_dirty_per_window.get(wid, 0) + 1
                else:
                    n_dirty_per_window.setdefault(wid, 0)
        return n_dirty_per_window

    def _run_sota_detector(
        self,
        method: str,
        baseline_data: dict,
        test_data: dict,
        detector_kwargs: dict,
    ) -> dict[int, int]:
        """Backward-compatible wrapper: K-thresholded version."""
        n_dirty = self._run_sota_detector_raw(
            method, baseline_data, test_data, detector_kwargs
        )
        return {w: (1 if c >= self.k_threshold else 0)
                for w, c in n_dirty.items()}

    # ──────────────────────────────────────────────────────────────────
    # output writers
    # ──────────────────────────────────────────────────────────────────

    def _write_ensemble_csv(
        self,
        window_ids: Iterable[int],
        ensemble: dict[int, int],
        votes_by_window: dict[int, list[int]],
    ) -> None:
        out = self.output_directory / "gating_ensemble.csv"
        with out.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow([
                "window_id",
                "vote_l1", "vote_zscore", "vote_spot", "vote_adwin",
                "n_votes", "is_anomaly",
            ])
            for wid in window_ids:
                votes = votes_by_window[wid]
                w.writerow([
                    wid,
                    *votes,
                    sum(votes),
                    ensemble[wid],
                ])

        # alerts_ensemble.csv = subset of windows where is_anomaly=1
        alerts = self.output_directory / "alerts_ensemble.csv"
        with alerts.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow([
                "window_id", "vote_l1", "vote_zscore", "vote_spot", "vote_adwin",
                "n_votes",
            ])
            for wid in window_ids:
                if ensemble.get(wid, 0) == 1:
                    votes = votes_by_window[wid]
                    w.writerow([wid, *votes, sum(votes)])

    def _write_summary(
        self,
        window_ids: list[int],
        per_method: dict[str, dict[int, int]],
        ensemble: dict[int, int],
    ) -> None:
        out = self.output_directory / "multi_method_summary.txt"
        n_total = len(window_ids)
        n_anom = sum(ensemble.values())
        with out.open("w") as fh:
            fh.write("Multi-method shallow ensemble summary\n")
            fh.write("=" * 60 + "\n")
            fh.write(f"baseline_dir   : {self.baseline_directory}\n")
            fh.write(f"input_dir      : {self.input_directory}\n")
            fh.write(f"output_dir     : {self.output_directory}\n")
            fh.write(f"l1_config      : {self.l1_config_path}\n")
            fh.write(f"voting_rule    : {self.voting_rule}\n")
            fh.write(f"k_threshold    : {self.k_threshold}\n")
            fh.write(f"common_series  : {self.stats.n_common_series}\n")
            fh.write("\nPer-method windows flagged (≥K series dirty):\n")
            for method in self.METHODS:
                n = sum(per_method[method].values())
                pct = (n / n_total * 100) if n_total else 0
                fh.write(f"  {method:<10}: {n:5d} / {n_total} ({pct:5.1f}%)\n")
            fh.write(f"\nEnsemble  ({self.voting_rule}): {n_anom} / {n_total} "
                     f"({n_anom/max(1,n_total)*100:.1f}%)\n")
