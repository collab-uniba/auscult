"""
MultiMethodLiveRunner: streaming version of MultiMethodRunner.

Same 4-detector ensemble (L1 stat gate + Z-score + SPOT + ADWIN) and same
voting rules. Difference: instead of reading the entire test session in
batch mode, this runner POLLS the collector's rolling CSV and emits a
window-level decision the moment a window closes.

Pipeline:

  Phase A (calibration): read pre-existing baseline aggregated_*.csv,
                          fit one detector per (series, method).

  Phase B (live loop):    poll input directory's aggregated_*.csv,
                          for each new sample:
                            - dispatch to its 4 per-series detectors
                            - accumulate per-(method, window) dirty counts
                          when a window closes (next sample has a higher
                          window_id), apply K-rule + voting and emit
                          a per-window decision.

The live runner:
  - Does NOT invoke L1Runner (no classic gating.csv as byproduct here , 
    use the batch mode of `cli_multi` for that).
  - Prints (or yields, via callback) one decision per closed window.
  - Tracks streaming statistics (total windows, anomalies emitted, etc.).
"""

from __future__ import annotations

import logging
import math
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

from ros2_anomaly.detectors.step.multi_method import _NUMERIC_METRICS, MultiMethodRunner
from ros2_anomaly.detectors.step.reader import RollingCsvReader
from ros2_anomaly.detectors.step.baselines import make_detector
from ros2_anomaly.detectors.step.baselines.ensemble import VOTING_RULES, ensemble_predictions

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class WindowDecision:
    """Per-window decision emitted by the live runner."""
    window_id: int
    n_dirty_per_method: dict[str, int] = field(default_factory=dict)
    votes_per_method: dict[str, int] = field(default_factory=dict)
    is_anomaly: int = 0
    voting_rule: str = ""
    k_threshold: int = 0


@dataclass(slots=True)
class LiveStats:
    n_windows_emitted: int = 0
    n_anomaly_windows: int = 0
    n_clean_windows: int = 0
    n_samples_processed: int = 0
    n_common_series: int = 0
    voting_rule: str = ""
    k_threshold: int = 0
    started_at: float = 0.0


class MultiMethodLiveRunner:
    """
    Streaming version of MultiMethodRunner. Calibrate once on a baseline,
    then poll the input directory and emit per-window decisions.

    Use case: live anomaly detection during a Gazebo simulation. Term 1 runs
    Gazebo, Term 2 runs the collector, Term 3 runs this live runner against
    the collector's output directory.

    Note: streaming mode requires that the baseline session is FROZEN before
    the live phase starts (i.e. all baseline aggregated_*.csv have already
    been written to disk). The runner reads the baseline once at startup.
    """

    METHODS = MultiMethodRunner.METHODS

    def __init__(
        self,
        baseline_directory: Path,
        input_directory: Path,
        l1_config_path: Path,
        voting_rule: str = "majority",
        k_threshold: int = 5,
        poll_interval_seconds: float = 1.0,
        sota_kwargs: dict[str, dict] | None = None,
    ) -> None:
        if voting_rule not in VOTING_RULES:
            raise ValueError(
                f"unknown voting_rule {voting_rule!r}. "
                f"available: {sorted(VOTING_RULES.keys())}"
            )
        self.baseline_directory = Path(baseline_directory)
        self.input_directory = Path(input_directory)
        self.l1_config_path = Path(l1_config_path)
        self.voting_rule = voting_rule
        self.k_threshold = int(k_threshold)
        self.poll_interval_seconds = float(poll_interval_seconds)
        self.sota_kwargs = sota_kwargs or {}
        # State
        self.detectors: dict[tuple[str, str], dict[str, object]] = {}
        self.stats = LiveStats(voting_rule=voting_rule, k_threshold=k_threshold)
        # Per-window dirty counts being accumulated for the OPEN window.
        # Keyed by window_id so out-of-order rows are handled gracefully.
        self._n_dirty_per_method_per_window: dict[
            int, dict[str, int]
        ] = defaultdict(lambda: {m: 0 for m in self.METHODS})

    # ──────────────────────────────────────────────────────────────────
    # phase A: fit on baseline
    # ──────────────────────────────────────────────────────────────────

    def fit_baseline(self) -> None:
        """
        Read the entire baseline directory, fit one detector per
        (series, method) tuple. Must be called before run_live().
        """
        # Reuse MultiMethodRunner helpers (read_aggregated, metric configs)
        # via composition: instantiate a temporary runner.
        helper = MultiMethodRunner(
            baseline_directory=self.baseline_directory,
            input_directory=self.input_directory,
            output_directory=Path("/tmp/_unused"),
            l1_config_path=self.l1_config_path,
            voting_rule=self.voting_rule,
            k_threshold=self.k_threshold,
            sota_kwargs=self.sota_kwargs,
        )
        baseline_data = helper._read_aggregated(self.baseline_directory)
        l1_metric_configs = helper._load_l1_metric_configs()
        common_keys = set(baseline_data["series"].keys())
        self.stats.n_common_series = len(common_keys)
        logger.info(
            "[live] Fitting %d detectors per series × %d series = %d total",
            len(self.METHODS), len(common_keys),
            len(self.METHODS) * len(common_keys),
        )
        for key in common_keys:
            node, metric = key
            self.detectors[key] = {}
            for method in self.METHODS:
                if method == "l1" and metric not in l1_metric_configs:
                    continue
                kwargs = helper._detector_kwargs_for(
                    method, metric, l1_metric_configs
                )
                det = make_detector(method, **kwargs)
                det.fit(baseline_data["series"][key])
                self.detectors[key][method] = det
        logger.info("[live] Baseline calibration complete")

    # ──────────────────────────────────────────────────────────────────
    # phase B: live polling
    # ──────────────────────────────────────────────────────────────────

    def run_live(
        self,
        on_window: Callable[[WindowDecision], None] | None = None,
        max_windows: int | None = None,
    ) -> Iterable[WindowDecision]:
        """
        Start the live loop. Yields a WindowDecision for each closed window.

        Args:
            on_window: optional callback invoked with each WindowDecision
                (in addition to yielding it). Useful for printing without
                consuming the generator.
            max_windows: stop after emitting this many windows (test/safety).
        """
        if not self.detectors:
            raise RuntimeError(
                "Call fit_baseline() before run_live()."
            )
        self.stats.started_at = time.time()
        reader = RollingCsvReader(self.input_directory, "aggregated")
        # The window we're currently accumulating samples for. Set lazily on
        # the first row that has a valid window_id.
        current_window_id: int | None = None
        n_emitted = 0
        try:
            while True:
                rows_seen = 0
                for row in reader.poll():
                    rows_seen += 1
                    fields = row.fields
                    try:
                        wid = int(fields["window_id"])
                    except (KeyError, ValueError):
                        continue
                    node = fields.get("node_name", "")
                    if not node:
                        continue
                    self.stats.n_samples_processed += 1

                    # If a sample for a NEW window arrives, close all
                    # previous windows whose IDs are strictly less.
                    if current_window_id is None:
                        current_window_id = wid
                    elif wid > current_window_id:
                        # Close every pending window with id <= wid - 1.
                        for closed_wid in sorted(self._n_dirty_per_method_per_window.keys()):
                            if closed_wid >= wid:
                                continue
                            decision = self._close_window(closed_wid)
                            if on_window is not None:
                                on_window(decision)
                            yield decision
                            n_emitted += 1
                            if max_windows is not None and n_emitted >= max_windows:
                                return
                        current_window_id = wid

                    # Dispatch this row's metrics to the per-(series, method) detectors
                    self._dispatch_row(node, fields, wid)

                if rows_seen == 0:
                    # Idle: maybe the run is over. Sleep, then retry.
                    time.sleep(self.poll_interval_seconds)
        except KeyboardInterrupt:
            logger.info("[live] Interrupted by user")
            # Flush the open window if any
            if current_window_id is not None:
                if current_window_id in self._n_dirty_per_method_per_window:
                    decision = self._close_window(current_window_id)
                    if on_window is not None:
                        on_window(decision)
                    yield decision
            return

    def _dispatch_row(self, node: str, fields: dict, wid: int) -> None:
        """For each numeric metric in this row, predict via every detector
        and update the per-(method, window) count."""
        bucket = self._n_dirty_per_method_per_window[wid]
        for metric in _NUMERIC_METRICS:
            if metric not in fields:
                continue
            v = fields[metric]
            if v == "" or v is None:
                continue
            try:
                fv = float(v)
            except ValueError:
                continue
            if math.isnan(fv):
                continue
            key = (node, metric)
            dets = self.detectors.get(key)
            if not dets:
                continue
            for method, det in dets.items():
                if det.predict(fv):
                    bucket[method] += 1

    def _close_window(self, wid: int) -> WindowDecision:
        """Apply K-rule + voting to a window's accumulated counts and emit."""
        bucket = self._n_dirty_per_method_per_window.pop(wid)
        votes_per_method = {
            method: int(bucket.get(method, 0) >= self.k_threshold)
            for method in self.METHODS
        }
        votes_list = [
            votes_per_method["l1"],
            votes_per_method["zscore"],
            votes_per_method["spot"],
            votes_per_method["adwin"],
        ]
        is_anomaly = ensemble_predictions(
            {wid: votes_list}, rule=self.voting_rule
        )[wid]
        self.stats.n_windows_emitted += 1
        if is_anomaly:
            self.stats.n_anomaly_windows += 1
        else:
            self.stats.n_clean_windows += 1
        return WindowDecision(
            window_id=wid,
            n_dirty_per_method=dict(bucket),
            votes_per_method=votes_per_method,
            is_anomaly=is_anomaly,
            voting_rule=self.voting_rule,
            k_threshold=self.k_threshold,
        )
