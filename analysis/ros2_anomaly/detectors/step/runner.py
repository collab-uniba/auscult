"""Runner that orchestrates reader, detector and writers.

The runner is the main loop. It supports two operating modes:

**Mode A, with baseline (warm start).** If
``config.baseline.directory`` is set, the runner first consumes that
directory as a trusted baseline session: every row is replayed through
``detector.ingest_baseline_sample`` to pre-populate the reference buffer,
without producing alerts or gating. Then the runner switches to the
regular input directory and begins detection immediately (no warm-up
silence on live data).

**Mode B, without baseline (cold start).** Default behaviour. The runner
reads from the regular input directory from the start; L1 traverses its
warm-up phase on live data before beginning to flag.

Window closures are detected by a change in the ``window_id`` column:
when the first row of window N+1 arrives, window N is closed and its
gating entries are emitted.

Shutdown semantics:

* The live loop runs until ``stop`` is set (usually by a SIGINT handler).
* On shutdown, the currently-open window is closed so its partial results
  are not lost.
* In batch mode (``config.input.batch_mode = True``) the loop reads once
  to end-of-file, closes the final window, and returns.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

from .config import Config
from .detector import (
    L1Detector,
    Phase,
)
from .reader import RollingCsvReader, RollingCsvRow
from .writer import AlertWriter, GatingWriter


log = logging.getLogger(__name__)


# Summary logging cadence. A summary line is emitted every N closed
# windows to avoid drowning the operator in per-window chatter.
_WINDOW_SUMMARY_EVERY = 10


# ANSI color escape codes used in console output. Falls back to empty
# strings when use_colors is False (non-TTY or --no-color).
_ANSI = {
    "reset": "\033[0m",
    "bold": "\033[1m",
    "red": "\033[91m",
    "yellow": "\033[93m",
    "green": "\033[92m",
    "cyan": "\033[96m",
    "gray": "\033[90m",
}


class _NullAlertWriter:
    """Drop-in replacement for AlertWriter when --no-save is set."""
    def open(self) -> None: ...
    def close(self) -> None: ...
    def write(self, *_args, **_kwargs) -> None: ...


class _NullGatingWriter:
    """Drop-in replacement for GatingWriter when --no-save is set."""
    def open(self) -> None: ...
    def close(self) -> None: ...
    def write(self, *_args, **_kwargs) -> None: ...


@dataclass(slots=True)
class RunnerStats:
    """Lightweight counters for observability.

    Counters are exposed via the ``stats`` attribute of the runner,
    printed on shutdown, and written to ``summary.txt`` in the output
    directory. Breakdown dicts are kept in addition to the scalar
    totals so the shutdown report can give a per-metric / per-node
    view without having to re-scan the CSV files.
    """
    rows_consumed: int = 0
    samples_processed: int = 0
    samples_flagged: int = 0
    windows_closed: int = 0
    baseline_rows_consumed: int = 0
    baseline_samples_admitted: int = 0

    # Per-metric and per-node breakdowns of alerts (is_flagged=True).
    alerts_by_metric: dict[str, int] = field(default_factory=dict)
    alerts_by_node: dict[str, int] = field(default_factory=dict)

    # Gating breakdown (accumulated from GatingEntry objects written to
    # gating.csv). Every processed (series, window) pair lands here as
    # one of clean/dirty, so clean_gating_entries + dirty_gating_entries
    # equals the total number of gating rows.
    clean_gating_entries: int = 0
    dirty_gating_entries: int = 0
    dirty_by_series: dict[str, int] = field(default_factory=dict)

    # Window id bounds (for time coverage in the summary).
    first_window_id: int | None = None
    last_window_id: int | None = None


class L1Runner:
    """Main loop that wires together the reader, detector and writers."""

    def __init__(
        self,
        config: Config,
        *,
        save_outputs: bool = True,
        heartbeat_seconds: float = 30.0,
        use_colors: bool = True,
    ) -> None:
        self.config = config
        self.save_outputs = bool(save_outputs)
        self.heartbeat_seconds = float(heartbeat_seconds)
        # Colors are only emitted when stdout is a TTY and the caller
        # has not explicitly disabled them.
        self.use_colors = bool(use_colors) and self._stdout_is_tty()

        self.detector = self._build_detector(config)
        self.reader = RollingCsvReader(
            directory=config.input.directory,
            prefix=config.input.aggregated_prefix,
        )
        # Real writers when saving, no-ops when not. Keeps the rest of
        # the runner agnostic about the saving mode.
        if self.save_outputs:
            self.alert_writer = AlertWriter(
                path=config.output.directory / config.output.alerts_filename
            )
            self.gating_writer = GatingWriter(
                path=config.output.directory / config.output.gating_filename
            )
        else:
            self.alert_writer = _NullAlertWriter()
            self.gating_writer = _NullGatingWriter()

        self.stats = RunnerStats()
        self._stop_event = threading.Event()
        self._current_window_id: int | None = None
        self._last_logged_phase: Phase | None = None
        self._last_logged_grace: bool | None = None
        self._last_heartbeat_at: float = 0.0
        self._last_heartbeat_rows: int = 0
        self._last_heartbeat_alarms: int = 0

    @staticmethod
    def _stdout_is_tty() -> bool:
        try:
            import sys
            return sys.stdout.isatty()
        except Exception:
            return False

    @staticmethod
    def _build_detector(config: Config) -> L1Detector:
        return L1Detector(
            metric_configs=config.metrics,
            k_warmup_windows=config.detector.k_warmup_windows,
            n_min_samples=config.detector.n_min_samples,
            t_max_seconds=config.detector.t_max_seconds,
            ring_buffer_capacity=config.detector.ring_buffer_capacity,
            exclude_flagged_from_buffer=config.detector.exclude_flagged_from_buffer,
            max_violations_per_series=config.detector.max_violations_per_series,
            grace_period_windows=config.detector.grace_period_windows,
        )

    def stop(self) -> None:
        """Request a clean shutdown at the next poll boundary."""
        self._stop_event.set()

    # ------------------------------------------------------------------
    # Entry point
    # ------------------------------------------------------------------

    def run(self) -> None:
        """Enter the main loop. Returns on stop() or at end-of-input in batch mode."""
        self.alert_writer.open()
        self.gating_writer.open()
        self._log_startup_banner()
        try:
            # Mode A: consume baseline first if configured.
            if self.config.baseline.directory is not None:
                self._ingest_baseline()

            # Mode B (or continuation of A): consume live/batch input.
            initial_phase = self.detector.phase()
            self._log_phase_transition(initial_phase)
            self._last_logged_phase = initial_phase
            if self.config.input.batch_mode:
                self._run_batch()
            else:
                self._run_live()
        finally:
            # Always try to emit gating for the last open window.
            self._flush_current_window()
            self.alert_writer.close()
            self.gating_writer.close()
            self._log_shutdown_summary()

    # ------------------------------------------------------------------
    # Baseline ingestion (Mode A)
    # ------------------------------------------------------------------

    def _ingest_baseline(self) -> None:
        baseline_dir = self.config.baseline.directory
        assert baseline_dir is not None  # guarded by caller
        log.info(
            "=== Baseline phase starting ==============================="
        )
        log.info("Reading baseline session from: %s", baseline_dir)
        log.info(
            "This populates the reference buffer without emitting alerts; "
            "detection becomes active immediately after."
        )

        baseline_reader = RollingCsvReader(
            directory=baseline_dir,
            prefix=self.config.baseline.aggregated_prefix,
        )

        # Same idle-polls pattern as batch mode: read until no new rows
        # appear for a short grace period, then consider the baseline fully
        # consumed.
        idle_polls = 0
        idle_polls_needed = 3
        last_summary_rows = -50  # so first progress log fires promptly
        while idle_polls < idle_polls_needed and not self._stop_event.is_set():
            consumed_this_poll = 0
            for row in baseline_reader.poll():
                consumed_this_poll += 1
                self.stats.baseline_rows_consumed += 1
                self._ingest_baseline_row(row)

                # Progress summary every ~50 rows.
                if (
                    self.stats.baseline_rows_consumed - last_summary_rows
                    >= 50
                ):
                    last_summary_rows = self.stats.baseline_rows_consumed
                    stats = self.detector.readiness_stats()
                    log.info(
                        "Baseline progress: %d rows read, %d series, %d samples in buffer",
                        self.stats.baseline_rows_consumed,
                        stats.total_series,
                        stats.total_samples,
                    )

            if consumed_this_poll == 0:
                idle_polls += 1
                time.sleep(0.1)
            else:
                idle_polls = 0

        self.detector.complete_baseline()
        stats = self.detector.readiness_stats()
        log.info(
            "Baseline phase complete: %d rows consumed, %d series populated "
            "(%d active, %d accumulating), %d samples in buffer",
            self.stats.baseline_rows_consumed,
            stats.total_series,
            stats.active,
            stats.accumulating,
            stats.total_samples,
        )
        if stats.accumulating > 0:
            log.info(
                "Note: %d series do not yet have enough baseline history "
                "(n_min_samples=%d). They will continue accumulating on "
                "live data before becoming active.",
                stats.accumulating,
                self.config.detector.n_min_samples,
            )
        log.info(
            "=== Switching to live detection ==========================="
        )

    def _ingest_baseline_row(self, row: RollingCsvRow) -> None:
        fields = row.fields
        node_name = fields.get("node_name", "")
        if not node_name:
            return
        window_start_ns = self._parse_window_start_ns(fields)

        for metric_name in self.config.metrics:
            value = self._extract_value(fields, metric_name)
            if value is None:
                continue
            admitted = self.detector.ingest_baseline_sample(
                node_name=node_name,
                metric=metric_name,
                value=value,
                window_start_ns=window_start_ns,
            )
            if admitted:
                self.stats.baseline_samples_admitted += 1

    # ------------------------------------------------------------------
    # Live / batch loops
    # ------------------------------------------------------------------

    def _run_live(self) -> None:
        log.info(
            "Live mode: polling %s every %.2fs  (heartbeat=%.0fs, save=%s)",
            self.config.input.directory,
            self.config.input.poll_interval_seconds,
            self.heartbeat_seconds,
            self.save_outputs,
        )
        if not self.save_outputs:
            log.info(
                "[--no-save] alerts.csv / gating.csv / summary.txt will NOT be written."
            )
        self._last_heartbeat_at = time.monotonic()
        while not self._stop_event.is_set():
            any_progress = self._consume_available_rows()
            self._maybe_emit_heartbeat()
            if not any_progress:
                self._sleep(self.config.input.poll_interval_seconds)

    def _maybe_emit_heartbeat(self) -> None:
        """Print a periodic one-line status while in live mode."""
        if self.heartbeat_seconds <= 0:
            return
        now = time.monotonic()
        elapsed = now - self._last_heartbeat_at
        if elapsed < self.heartbeat_seconds:
            return
        delta_rows = self.stats.rows_consumed - self._last_heartbeat_rows
        delta_alarms = self.stats.samples_flagged - self._last_heartbeat_alarms
        rate_rows = delta_rows / elapsed if elapsed > 0 else 0.0
        phase = self.detector.phase()
        c_cyan = _ANSI["cyan"] if self.use_colors else ""
        c_bold = _ANSI["bold"] if self.use_colors else ""
        c_reset = _ANSI["reset"] if self.use_colors else ""
        log.info(
            "%s%s[heartbeat]%s phase=%s  rows=%d (+%d, %.1f/s)  alarms=%d (+%d)  windows=%d",
            c_cyan, c_bold, c_reset,
            phase.value if hasattr(phase, "value") else str(phase),
            self.stats.rows_consumed, delta_rows, rate_rows,
            self.stats.samples_flagged, delta_alarms,
            self.stats.windows_closed,
        )
        self._last_heartbeat_at = now
        self._last_heartbeat_rows = self.stats.rows_consumed
        self._last_heartbeat_alarms = self.stats.samples_flagged

    def _run_batch(self) -> None:
        log.info(
            "Batch mode: reading %s once to end-of-input",
            self.config.input.directory,
        )
        idle_polls = 0
        idle_polls_needed = 3
        while idle_polls < idle_polls_needed and not self._stop_event.is_set():
            any_progress = self._consume_available_rows()
            if any_progress:
                idle_polls = 0
            else:
                idle_polls += 1
                self._sleep(self.config.input.poll_interval_seconds)

    def _consume_available_rows(self) -> bool:
        """Process all rows currently available from the reader.

        Returns True if at least one row was consumed, False otherwise.
        """
        consumed = 0
        for row in self.reader.poll():
            consumed += 1
            self._process_row(row)
        self.stats.rows_consumed += consumed
        return consumed > 0

    def _sleep(self, seconds: float) -> None:
        """Interruptible sleep that honours the stop signal."""
        slice_size = 0.2
        remaining = seconds
        while remaining > 0 and not self._stop_event.is_set():
            step = min(slice_size, remaining)
            time.sleep(step)
            remaining -= step

    # ------------------------------------------------------------------
    # Per-row processing (live)
    # ------------------------------------------------------------------

    def _process_row(self, row: RollingCsvRow) -> None:
        fields = row.fields

        try:
            window_id = int(fields["window_id"])
        except (KeyError, ValueError):
            log.warning("Row missing window_id; skipping")
            return

        node_name = fields.get("node_name", "")
        if not node_name:
            log.warning("Row missing node_name in window %d; skipping", window_id)
            return

        window_start_ns = self._parse_window_start_ns(fields)

        if self._current_window_id is None:
            self._current_window_id = window_id
        elif window_id != self._current_window_id:
            self._flush_current_window()
            self._current_window_id = window_id

        for metric_name in self.config.metrics:
            value = self._extract_value(fields, metric_name)
            if value is None:
                continue
            result = self.detector.process_sample(
                node_name=node_name,
                metric=metric_name,
                value=value,
                window_id=window_id,
                window_start_ns=window_start_ns,
            )
            self.stats.samples_processed += 1
            if result.is_flagged:
                self.stats.samples_flagged += 1
                self.stats.alerts_by_metric[result.metric] = (
                    self.stats.alerts_by_metric.get(result.metric, 0) + 1
                )
                self.stats.alerts_by_node[result.node_name] = (
                    self.stats.alerts_by_node.get(result.node_name, 0) + 1
                )
                self.alert_writer.write(result, window_start_ns=window_start_ns)
                self._log_flag(result)

    def _log_flag(self, result) -> None:
        """Emit a single-line FLAG message, optionally colored.

        Layout (without colors):
            FLAG  win=N  /node::metric  value=X  bounds=[L, U]  reason=R

        Colors are applied when use_colors is True so that operators
        watching a console see alarms standing out from the heartbeat
        and other log lines.
        """
        c_red = _ANSI["red"] if self.use_colors else ""
        c_bold = _ANSI["bold"] if self.use_colors else ""
        c_reset = _ANSI["reset"] if self.use_colors else ""
        c_gray = _ANSI["gray"] if self.use_colors else ""
        lower = (
            result.lower_bound if result.lower_bound is not None else float("nan")
        )
        upper = (
            result.upper_bound if result.upper_bound is not None else float("nan")
        )
        log.info(
            "%s%sFLAG%s  win=%d  %s%s::%s%s  value=%.4g  %sbounds=[%.4g, %.4g]  reason=%s%s",
            c_red, c_bold, c_reset,
            result.window_id,
            c_bold, result.node_name, result.metric, c_reset,
            result.value,
            c_gray, lower, upper, result.reason.value, c_reset,
        )

    def _flush_current_window(self) -> None:
        """Close the detector's current window, write gating, and log a summary."""
        entries = self.detector.close_window()
        if not entries:
            return
        for entry in entries:
            self.gating_writer.write(entry)
            if entry.is_clean:
                self.stats.clean_gating_entries += 1
            else:
                self.stats.dirty_gating_entries += 1
                self.stats.dirty_by_series[entry.series_key] = (
                    self.stats.dirty_by_series.get(entry.series_key, 0) + 1
                )
        self.stats.windows_closed += 1

        # Track the window range for the final summary.
        wid = entries[0].window_id
        if self.stats.first_window_id is None:
            self.stats.first_window_id = wid
        self.stats.last_window_id = wid

        # Detect phase transitions and log them at phase boundaries.
        current_phase = self.detector.phase()
        if self._last_logged_phase != current_phase:
            self._log_phase_transition(current_phase)
            self._last_logged_phase = current_phase

        # Detect the grace-period end (exit of the adaptation window).
        current_grace = self.detector.in_grace_period
        if self._last_logged_grace is True and current_grace is False:
            log.info(
                "Grace period ended after %d live windows: flagged "
                "samples will now be EXCLUDED from the reference buffer "
                "(strict detection mode).",
                self.config.detector.grace_period_windows,
            )
        self._last_logged_grace = current_grace

        # Periodic per-window summary line.
        flagged_this_window = sum(1 for e in entries if not e.is_clean)
        should_log_summary = (
            self.stats.windows_closed == 1
            or self.stats.windows_closed % _WINDOW_SUMMARY_EVERY == 0
            or flagged_this_window > 0
        )
        if should_log_summary:
            stats = self.detector.readiness_stats()
            dirty_series = [e.series_key for e in entries if not e.is_clean]
            dirty_suffix = ""
            if dirty_series:
                preview = ", ".join(dirty_series[:3])
                more = f" +{len(dirty_series) - 3}" if len(dirty_series) > 3 else ""
                dirty_suffix = f"  dirty=[{preview}{more}]"
            log.info(
                "Window %d closed  |  phase=%s  |  series total=%d active=%d accumulating=%d  "
                "|  flagged_this_window=%d%s",
                entries[0].window_id,
                current_phase.value,
                stats.total_series,
                stats.active,
                stats.accumulating,
                flagged_this_window,
                dirty_suffix,
            )

    # ------------------------------------------------------------------
    # Logging helpers
    # ------------------------------------------------------------------

    def _log_startup_banner(self) -> None:
        metrics_by_estimator: dict[str, int] = {}
        for cfg in self.config.metrics.values():
            metrics_by_estimator[cfg.estimator_kind] = (
                metrics_by_estimator.get(cfg.estimator_kind, 0) + 1
            )
        estimator_summary = ", ".join(
            f"{kind}={count}" for kind, count in sorted(metrics_by_estimator.items())
        )
        mode = "Mode A (baseline + live)" if self.config.baseline.directory else (
            "Mode B (cold start)"
        )
        log.info("===========================================================")
        log.info("Step detector starting  |  %s", mode)
        log.info("===========================================================")
        log.info(
            "Detector params: k_warmup=%d  n_min_samples=%d  t_max_seconds=%.1f  "
            "ring_buffer_capacity=%d  exclude_flagged=%s  max_violations_per_series=%d  "
            "grace_period_windows=%d",
            self.config.detector.k_warmup_windows,
            self.config.detector.n_min_samples,
            self.config.detector.t_max_seconds,
            self.config.detector.ring_buffer_capacity,
            self.config.detector.exclude_flagged_from_buffer,
            self.config.detector.max_violations_per_series,
            self.config.detector.grace_period_windows,
        )
        log.info(
            "Metrics: %d configured  |  estimators: %s",
            len(self.config.metrics),
            estimator_summary,
        )
        log.info("Input:  %s  (prefix=%s)",
                 self.config.input.directory,
                 self.config.input.aggregated_prefix)
        log.info("Output: %s  (%s, %s)",
                 self.config.output.directory,
                 self.config.output.alerts_filename,
                 self.config.output.gating_filename)
        if self.config.baseline.directory is not None:
            log.info("Baseline: %s  (prefix=%s)",
                     self.config.baseline.directory,
                     self.config.baseline.aggregated_prefix)

    def _log_phase_transition(self, phase: Phase) -> None:
        if phase == Phase.WARMUP:
            log.info(
                "Phase: WARMUP  (first %d windows silent, buffer filling)",
                self.config.detector.k_warmup_windows,
            )
        elif phase == Phase.ACCUMULATING:
            log.info(
                "Phase: ACCUMULATING  (warm-up over; per-series readiness "
                "at >= %d samples or >= %.0fs history)",
                self.config.detector.n_min_samples,
                self.config.detector.t_max_seconds,
            )
        else:
            log.info("Phase: DETECTION  (all series active, fully operational)")

    def _log_shutdown_summary(self) -> None:
        report = self._build_shutdown_report()
        for line in report:
            log.info(line)
        # Also persist the same report to summary.txt in the output
        # directory so the operator can consult it after the process
        # has exited.
        summary_path = self.config.output.directory / "summary.txt"
        try:
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            summary_path.write_text("\n".join(report) + "\n", encoding="utf-8")
        except OSError as exc:
            log.warning("Could not write summary.txt: %s", exc)

    def _build_shutdown_report(self) -> list[str]:
        """Construct the list of lines printed on shutdown.

        Kept as a pure list builder so the same content can be logged
        and persisted to ``summary.txt`` without diverging formatting.
        """
        stats = self.stats
        final = self.detector.readiness_stats()

        # Rates. Divisions guarded against empty runs.
        if stats.samples_processed > 0:
            flag_rate_pct = 100.0 * stats.samples_flagged / stats.samples_processed
        else:
            flag_rate_pct = 0.0

        total_gating = stats.clean_gating_entries + stats.dirty_gating_entries
        if total_gating > 0:
            clean_pct = 100.0 * stats.clean_gating_entries / total_gating
            dirty_pct = 100.0 * stats.dirty_gating_entries / total_gating
        else:
            clean_pct = dirty_pct = 0.0

        # Alert severity decomposition:
        # * "alarm" = sample written to alerts.csv (violates k_alert).
        # * "flag_only" = dirty in gating.csv but NOT alerted
        #   (violates k_gating but not k_alert).
        # By construction alarm <= dirty, so flag_only is the difference.
        flag_only = max(0, stats.dirty_gating_entries - stats.samples_flagged)

        lines: list[str] = []
        lines.append("===========================================================")
        lines.append("Step detector shutdown summary")
        lines.append("===========================================================")
        if self.config.baseline.directory is not None:
            lines.append(
                f"Mode: A (warm start)  |  baseline={self.config.baseline.directory}"
            )
        else:
            lines.append("Mode: B (cold start)")
        lines.append(f"Input: {self.config.input.directory}")
        lines.append(f"Output: {self.config.output.directory}")
        lines.append("")
        lines.append("--- Volume -----------------------------------------------")
        if stats.baseline_rows_consumed > 0:
            lines.append(
                f"Baseline: rows_consumed={stats.baseline_rows_consumed}  "
                f"samples_admitted={stats.baseline_samples_admitted}"
            )
        lines.append(
            f"Live/batch: rows_consumed={stats.rows_consumed}  "
            f"samples_processed={stats.samples_processed}  "
            f"windows_closed={stats.windows_closed}"
        )
        if stats.first_window_id is not None and stats.last_window_id is not None:
            lines.append(
                f"Window range: [{stats.first_window_id}, {stats.last_window_id}]  "
                f"(span={stats.last_window_id - stats.first_window_id + 1} windows)"
            )
        lines.append("")
        lines.append("--- Detection summary ------------------------------------")
        lines.append(
            f"Alarms     (alerts.csv)  : {stats.samples_flagged}  "
            f"({flag_rate_pct:.3f}% of processed samples)"
        )
        lines.append(
            f"Flag-only  (gating-only) : {flag_only}  "
            f"(dirty in gating but below alert threshold)"
        )
        lines.append(
            f"Clean      (is_clean=1)  : {stats.clean_gating_entries}  "
            f"({clean_pct:.2f}% of gating rows) -> usable by L2/L3"
        )
        lines.append(
            f"Dirty      (is_clean=0)  : {stats.dirty_gating_entries}  "
            f"({dirty_pct:.2f}% of gating rows) -> excluded from L2/L3"
        )
        lines.append(f"Total gating rows        : {total_gating}")
        lines.append("")

        # Alarm breakdowns (only when there is something to break down).
        if stats.alerts_by_metric:
            lines.append("--- Alarms per metric (top 10) ---------------------------")
            top = sorted(
                stats.alerts_by_metric.items(), key=lambda kv: kv[1], reverse=True
            )[:10]
            total_alarms = sum(stats.alerts_by_metric.values()) or 1
            for metric, count in top:
                pct = 100.0 * count / total_alarms
                lines.append(f"  {metric:<30} {count:>6}  ({pct:5.1f}%)")
            lines.append("")

        if stats.alerts_by_node:
            lines.append("--- Alarms per node (top 10) -----------------------------")
            top = sorted(
                stats.alerts_by_node.items(), key=lambda kv: kv[1], reverse=True
            )[:10]
            total_alarms = sum(stats.alerts_by_node.values()) or 1
            for node, count in top:
                pct = 100.0 * count / total_alarms
                lines.append(f"  {node:<50} {count:>6}  ({pct:5.1f}%)")
            lines.append("")

        if stats.dirty_by_series:
            lines.append("--- Dirty series (top 10 by number of dirty windows) -----")
            top = sorted(
                stats.dirty_by_series.items(), key=lambda kv: kv[1], reverse=True
            )[:10]
            for series, count in top:
                pct = 100.0 * count / stats.windows_closed if stats.windows_closed else 0.0
                lines.append(f"  {series:<55} {count:>5} win  ({pct:5.1f}%)")
            lines.append("")

        lines.append("--- Buffer state at shutdown -----------------------------")
        lines.append(
            f"Reference buffer: {final.total_series} series, "
            f"{final.total_samples} samples  "
            f"(active={final.active}, accumulating={final.accumulating})"
        )
        lines.append("===========================================================")
        return lines

    # ------------------------------------------------------------------
    # Parsing helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_value(fields: dict[str, str], metric_name: str) -> float | None:
        raw = fields.get(metric_name)
        if raw is None or raw == "":
            return None
        try:
            return float(raw)
        except ValueError:
            return None

    @staticmethod
    def _parse_window_start_ns(fields: dict[str, str]) -> int:
        """Recover a nanosecond timestamp for the window start."""
        raw = fields.get("window_start", "")
        if not raw:
            return 0
        try:
            normalized = raw.replace("Z", "+00:00")
            dt = datetime.fromisoformat(normalized)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return int(dt.timestamp() * 1e9)
        except (ValueError, TypeError):
            return 0
