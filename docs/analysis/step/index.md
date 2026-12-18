# Step detector

> **Earlier design, not used in the paper.** This page describes the stand-alone Step detector of the package `ros2_anomaly.detectors.step` (formerly L1), an earlier design kept for its command-line tools and its output files. No number of the paper comes from it: the Step numbers of the paper come from the candidates of the launch judged with the moving reference and the alarm method of the Step, described in [Alarm methods](../alarm_methods.md) and computed by `ros2_anomaly/alarms/` and `ros2_anomaly/reproduce/step.py` ([REPRODUCE.md](https://github.com/collab-uniba/auscult/blob/v1.0.4/REPRODUCE.md)). Where this page says "the paper" or names phases, it means the work that preceded the paper (a workshop abstract and its experiments), whose result folders were never part of this repository.

The stand-alone Step detector asks of the rows of one session whether a quantity has left its band. It reads the rolling CSV produced by [the collector](../../collector/DOCUMENTATION.md), runs **shallow detectors** one series at a time, and writes per-series gating labels (`gating.csv`). The code lives in the package `ros2_anomaly.detectors.step` (`ros2_anomaly/detectors/step/`).

In this earlier design the Step detector was a gate in front of the other two detectors, which read its gating labels to choose the windows clean enough to train on. The paper does not use that cascade: each class has its own candidates, judged on the development sessions, and the Step entries of Table V are candidates of the launch judged with the moving reference and the gate and scale of [Alarm methods](../alarm_methods.md).

## Two detection modes

The detector has two entry points:

| Command | Detector | Use case |
|---------|----------|----------|
| `step-detector` | **Classic Step detector** (formerly L1): statistical gate (median/MAD + dual-threshold + grace period + per-window state machine) | Lightweight, deterministic, paper-comparable |
| `python -m ros2_anomaly.detectors.step.cli_multi` | **Shallow ensemble** (uniform pipeline): 4 detectors treated identically (Step stat gate + Z-score + SPOT + ADWIN) combined via a configurable voting rule | The entry point of the earlier design for deployment |

Both produce a `gating.csv` consumable by the other two detectors. The multi-method runner additionally produces `gating_ensemble.csv` and `alerts_ensemble.csv` with the voting-aggregated decision per window.

In the earlier design the multi-method runner was the entry point for deployment and the single-method runner the one compared with other detectors. Neither enters the paper.

### Architecture

```
ros2_anomaly/detectors/step/
├── runner.py             ← L1Runner (classic): full state machine,
│                            dual-threshold gating, grace period,
│                            per-window decisions, writes rich gating.csv.
│                            Used by `step-detector`.
│
├── series_detector.py    ← L1StatGateDetector: per-series adapter
│                            implementing SeriesDetector Protocol.
│                            Replicates the math of L1Runner (median/MAD,
│                            transform log, dual-floor, ring buffer,
│                            exclude_flagged_from_buffer) with a uniform
│                            fit/predict API. Used by MultiMethodRunner.
│
├── multi_method.py       ← MultiMethodRunner: orchestrates 4 detectors
│                            via the SeriesDetector Protocol, applies
│                            K-rule + voting, writes gating_ensemble.csv.
│                            Used by `python -m ros2_anomaly.detectors.step.cli_multi`.
│
├── cli.py                ← entry point: step-detector
└── cli_multi.py          ← entry point: python -m ros2_anomaly.detectors.step.cli_multi
```

Two implementations of the Step detector coexist:
1. **Classic Step detector** (`L1Runner` in `runner.py`): the original full state machine, used as a standalone detector and as the producer of `gating.csv`.
2. **Step stat gate** (`L1StatGateDetector` in `series_detector.py`): per-series adapter that implements the unified `SeriesDetector` protocol, used in the multi-method ensemble.

Both produce identical detection decisions when configured equivalently (verified via regression test on real Phase 3 v2 data).

## Install

The Step detector is part of the `ros2_anomaly` package, in `analysis/` of this repository, and is installed with it: follow [Install in `analysis/README.md`](https://github.com/collab-uniba/auscult/blob/v1.0.4/analysis/README.md#install), which installs the lock file with `--no-deps`. The command `step-detector` is then in the environment.

Run the Step detector test suite:

```bash
pytest tests/detectors/step
```

## Quick start

The Step detector supports two operating modes:

### Mode A: baseline + live (warm start)

Provide a trusted baseline session (a previous collector run in normal conditions). The Step detector consumes it first to pre-populate the reference buffer, then switches to the live input with detection already active from the first window.

```bash
step-detector \
    --baseline-directory ./traces/session_baseline_normal \
    --input-directory ./traces/session_<current> \
    --output-directory ./l1_output
```

This is the recommended mode for production: the robot is immediately monitored on startup, without a silent warm-up phase.

### Mode B: cold start (no baseline)

If no baseline is provided, the Step detector goes through its warm-up phases on the live data itself. Useful for the first session or development work.

```bash
step-detector \
    --input-directory ./traces/session_<current> \
    --output-directory ./l1_output
```

### Offline analysis

Add `--batch` to either mode to read once to end-of-input and exit:

```bash
step-detector \
    --baseline-directory ./traces/baseline \
    --input-directory ./traces/to_analyze \
    --output-directory ./out \
    --batch
```

### Mode C: shallow ensemble

The module `ros2_anomaly.detectors.step.cli_multi` runs all four shallow detectors (Step stat gate + Z-score + SPOT + ADWIN) and combines their per-window decisions with majority voting. This is the recommended deployment mode.

```bash
python -m ros2_anomaly.detectors.step.cli_multi \
    --baseline-directory ./traces/session_baseline \
    --input-directory   ./traces/session_test \
    --output-directory  ./out \
    --config            configs/step_detector.yaml \
    --voting-rule       majority \
    --k-threshold       5
```

Voting rules: `any` (≥1 detector flags), `majority` (≥2), `strict` (≥3), `unanimous` (4/4). The K threshold is applied per detector before voting (≥K series dirty → window flagged for that detector).

Output: same files as `step-detector` (gating.csv, alerts.csv, summary.txt) **plus** `gating_ensemble.csv`, `alerts_ensemble.csv`, `multi_method_summary.txt` with the voting-aggregated decision.

In the experiments of the earlier design the ensemble caught two fault types that no single detector caught; those experiments used another protocol and other data, and their results are not part of this repository.

```python
# Programmatic use (e.g. inside a Broken Correlation pipeline):
from ros2_anomaly.detectors.step.multi_method import MultiMethodRunner

runner = MultiMethodRunner(
    baseline_directory=Path("./baseline"),
    input_directory=Path("./test"),
    output_directory=Path("./out"),
    l1_config_path=Path("configs/step_detector.yaml"),
    voting_rule="majority",
    k_threshold=5,
)
stats = runner.run()
print(f"Anomaly windows: {stats.n_anomaly_windows_pred}/{stats.n_total_windows}")
```

## (continued, Mode A example below)

```bash
step-detector \
    --baseline-directory ./traces/baseline \
    --input-directory ./traces/to_analyze \
    --output-directory ./out \
    --batch
```

The output directory will contain:

- `alerts.csv`: one row per flagged sample (alarm), with node, metric, value, threshold bounds and reason.
- `gating.csv`: one row per (series, window), with an `is_clean` flag consumed by the Broken Correlation and Slow Drift detectors.
- `summary.txt`: human-readable report written at shutdown, with per-metric and per-node alarm breakdowns plus clean/dirty percentages. Same content as the end-of-run log.

## Terminal output

The Step detector logs its progress informatively. A typical Mode A session looks like:

```
[14:57:49] INFO  ===========================================================
[14:57:49] INFO  ros2_l1_detector starting  |  Mode A (baseline + live)
[14:57:49] INFO  ===========================================================
[14:57:49] INFO  Detector params: k_warmup=5  n_min_samples=20  ...
[14:57:49] INFO  Metrics: 13 configured  |  estimators: mean_std=6, median_mad=7
[14:57:49] INFO  Input:  live  (prefix=aggregated)
[14:57:49] INFO  Output: out_modeA  (alerts.csv, gating.csv)
[14:57:49] INFO  Baseline: baseline  (prefix=aggregated)
[14:57:49] INFO  === Baseline phase starting ===============================
[14:57:49] INFO  Reading baseline session from: baseline
[14:57:49] INFO  Baseline progress: 51 rows read, 39 series, 663 samples in buffer
[14:57:49] INFO  Baseline progress: 151 rows read, 39 series, 1963 samples in buffer
[14:57:49] INFO  Baseline phase complete: 180 rows consumed, 39 series populated
                 (39 active, 0 accumulating), 2340 samples in buffer
[14:57:49] INFO  === Switching to live detection ===========================
[14:57:49] INFO  Phase: DETECTION  (all series active, fully operational)
[14:57:49] INFO  Window 100 closed  |  phase=detection  |  series total=39
                 active=39 accumulating=0  |  flagged_this_window=0
[14:57:49] INFO  FLAG  window=103  /nav::cb_mean_us  value=1.5e+04
                 bounds=[1912, 2082]  reason=above_bound
[14:57:49] INFO  FLAG  window=103  /nav::cpu_pct_mean  value=85
                 bounds=[8.244, 11.71]  reason=above_bound
[14:57:49] INFO  Window 103 closed  |  phase=detection  |  ...
                 |  flagged_this_window=2  dirty=[/nav::cb_mean_us, /nav::cpu_pct_mean]
[14:57:52] INFO  ===========================================================
[14:57:52] INFO  ros2_l1_detector shutdown summary
[14:57:52] INFO  ===========================================================
[14:57:52] INFO  Baseline: rows_consumed=180  samples_admitted=2340
[14:57:52] INFO  Live/batch: rows_consumed=24  samples_processed=312
                 flagged=2  windows_closed=8
[14:57:52] INFO  Flag rate: 0.641% of processed samples
```

In Mode B (cold start) the startup banner reports ``Mode B (cold start)`` and three distinct phase transitions are logged as the Step detector progresses: ``WARMUP`` → ``ACCUMULATING`` → ``DETECTION``. Window summaries are emitted every 10 windows (or whenever a sample is flagged, to give immediate context for each alert).

Use ``--verbose`` for DEBUG-level logs during development.

## Configuration

All knobs can be provided via a YAML file and overridden from the CLI. See `configs/step_detector.yaml` for the full default configuration with inline documentation, and [configuration](configuration.md) for the per-parameter tuning guide.

```bash
step-detector --config configs/step_detector.yaml --input-directory ./traces
```

Key parameters (detector section):

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `k_warmup_windows` | 5 | Initial windows during which no flagging occurs (cold start only) |
| `n_min_samples` | 20 | Minimum samples in reference buffer before a series becomes active |
| `t_max_seconds` | 600 | Cap: if a series can't reach `n_min_samples` within this time, fire anyway |
| `ring_buffer_capacity` | 2000 | Max samples retained per series; FIFO eviction beyond this |
| `exclude_flagged_from_buffer` | true | Flagged samples are NOT admitted into the reference buffer, preventing drift attacks |
| `grace_period_windows` | 0 | After warm-up, keep admitting flagged samples for this many windows. Hybrid policy: drift following during grace, strict afterwards. See [grace period](grace_period.md) |
| `max_violations_per_series` | 0 | Tolerance for violations before a series is marked dirty in a window |

The defaults above are the ones in the code. The configuration used in the campaign, `configs/step_detector.yaml`, sets `n_min_samples` to 150, `ring_buffer_capacity` to 500 and `grace_period_windows` to 240.

Per-metric configuration selects the estimator (mean/std or median/MAD), the `k` multiplier, an optional `log` transform for heavy-tailed metrics like callback latencies, and the absolute-floor parameters for tight baselines (see below).

### Dual threshold: gating vs alert

Each metric has **two** `k` multipliers and **two** optional floors:

- `k_gating` / `absolute_floor_gating` → narrow band used for gating (exclusion from the training data of the other two detectors).
- `k_alert` / `absolute_floor_alert` → wider band used for alert emission (entries in `alerts.csv`).

The two floors become important when a metric has a near-constant baseline (MAD=0 or sigma=0). In that case both `k*MAD` values collapse to zero and a single `absolute_floor` would apply to gating and alert identically, erasing the severity distinction. With separate floors the gating path stays tight (for aggressive data exclusion) while the alert path stays wide (so only large deviations raise alarms).

Example:

```yaml
pub_count:
  estimator: median_mad
  k_gating: 3.0
  k_alert: 15.0
  transform: none
  absolute_floor_gating: 10       # tight: 498 ± 10 = [488, 508]
  absolute_floor_alert: 200       # wide:  498 ± 200 = [298, 698]
```

The legacy single-key `absolute_floor: N` is still accepted and applies the same value to both paths (backward compatible).

An invariant is enforced at configuration load: `k_alert >= k_gating` and, when both specialised floors are set, `absolute_floor_alert >= absolute_floor_gating`. Otherwise an alarm could fire on a sample that gating reports as clean, breaking the "alert implies gating violation" guarantee.

## Design

Full design document: [design decisions](design_decisions.md). A short summary follows.

For a complete decision-making walkthrough (clean vs dirty vs alert vs anomaly, the K-rule, voting, with worked examples), see [detection logic](detection_logic.md). This is the reference document if you are implementing the Broken Correlation or Slow Drift detector or interpreting the output files in detail.

**Reference buffer vs current window.** The detector maintains a per-series ring buffer with timestamped samples. When a new sample arrives for a given (node, metric), the detector fits the configured estimator on the current buffer contents and compares the new sample against the resulting bounds. Samples that pass are admitted to the buffer; samples that fail (by default) are not, to prevent persistent anomalies from slowly poisoning the reference statistics.

**Three operating phases.** The Step detector progresses through three phases internally, visible from the terminal output:

1. *WARMUP*: first `k_warmup_windows` windows are silent. The buffer fills with incoming samples but no alert is produced.
2. *ACCUMULATING*: warm-up is over, but some series have not yet reached `n_min_samples` (or `t_max_seconds` of history). Those series remain silent while series that are ready can already flag.
3. *DETECTION*: every series seen so far is ready. Fully operational.

**Mode A vs Mode B.** The warm-up phase can be skipped by providing a trusted baseline session via `--baseline-directory`. In **Mode A** (recommended for production) the baseline is consumed first, the reference buffer is pre-populated, and the Step detector enters the DETECTION phase immediately when live data arrives. In **Mode B** (cold start, default) the Step detector traverses WARMUP and ACCUMULATING on the live data itself before starting to flag.

**Cold start vs warm start.** Mode A corresponds to the "warm start" case in the design document; Mode B to the "cold start". A production robot should always run in Mode A, with a fresh baseline collected periodically (e.g. monthly) or after significant software/hardware changes.

**Two pluggable estimators.** `MeanStdEstimator` implements the classic mu +/- k*sigma threshold (default k=3, matching the ICRA paper semantics). `MedianMadEstimator` implements the robust median +/- k*MAD alternative (default k=4.45, asymptotically equivalent to 3*sigma under the Gaussian assumption). Both are exposed via the same `EstimatorProtocol` interface so the rest of the pipeline is agnostic to the choice. Both are kept to support the ablation study reported in the paper.

**Gating output for the other two detectors.** Each (series, window) pair produces a gating entry tagged `is_clean` if the series had at most `max_violations_per_series` violations in that window. The Broken Correlation and Slow Drift detectors consume only the clean entries for their fine-tuning.

**Shutdown summary.** At end-of-run the Step detector logs a structured summary (also written to `summary.txt` in the output directory) with:

- mode (A/B), input/output paths, window range covered
- alarm count + flag rate (% of processed samples)
- flag-only count (dirty in gating but below alert threshold)
- clean / dirty rows (% of gating.csv) → fraction usable by the Broken Correlation and Slow Drift detectors
- top 10 metrics by number of alarms (with %)
- top 10 nodes by number of alarms (with %)
- top 10 dirty series by number of dirty windows
- final reference-buffer state

Useful to glance at results without parsing the CSVs, and to cite numbers in the paper.

## Data flow

```
Collector CSV (rolling, tail-followed)
            |
            v
     RollingCsvReader  -->  (window_id, node_name, metric, value)
            |
            v
        L1Detector
       /     |      \
      v      v       v
 estimators  ReferenceBuffer  GatingState
      \      |       /
       \     v      /
     +--------------+
     | AlertWriter  |   flagged samples --> alerts.csv
     | GatingWriter |   every (series, window) --> gating.csv
     +--------------+
```

## Input format

The collector's `aggregated_<nnn>.csv` files are the canonical input. The Step detector expects at least the columns `window_start`, `window_id`, `node_name`, plus the columns of any metric listed in the configuration. Unknown columns are ignored. The file may be rotated (e.g. `aggregated_000.csv`, `aggregated_001.csv`) while the Step detector is running; the reader follows the latest file.

One row per (node, window) is the default granularity with aggregated input. For raw-event input (many samples per window per callback), the default `n_min_samples` should be raised proportionally.

## Output format

### alerts.csv

Columns: `window_id`, `window_start_ns`, `node_name`, `metric`, `series_key`, `value`, `lower_bound`, `upper_bound`, `reason`.

`reason` is one of `above_bound`, `below_bound`. Bounds are reported in the original units of the metric, even when a log transform was applied internally.

### gating.csv

Columns: `window_id`, `series_key`, `node_name`, `metric`, `value`, `is_clean`, `violations_count`.

`is_clean` is `1` if `violations_count <= max_violations_per_series`, `0` otherwise.

**Note on aggregation per window.** The Step detector always emits per-(series, window) granularity, never aggregating. To compute window-level metrics (PA-F1, range-F1, FPR), use `ros2_anomaly.evaluation.labeller` with the `--min-dirty-series K` parameter to choose the aggregation policy. K=1 (default) means strict ("any series dirty → window dirty"), matching the gating semantics of this detector; K>1 is more lenient and reduces FPR on clean multivariate data. See [design decisions](design_decisions.md) section 18 and `ros2_anomaly/evaluation/README.md` section 6 for the full discussion.

## Project layout

Paths relative to `analysis/`, except the pages of this documentation, under `docs/analysis/step/` at the root of the repository.

```
ros2_anomaly/detectors/step/
├── __init__.py            Package exports
├── estimators.py          MeanStdEstimator, MedianMadEstimator, factory
├── buffer.py              SeriesBuffer, ReferenceBuffer
├── detector.py            L1Detector core logic, MetricConfig, Transform
├── config.py              YAML loading with defaults
├── reader.py              RollingCsvReader (tail-follow)
├── writer.py              AlertWriter, GatingWriter
├── runner.py              Live/batch main loop
└── cli.py                 Entry point (step-detector)
tests/detectors/step/      122 unit and integration tests
ros2/baseline_orchestrator/
                           ROS 2 package that drives a robot through a
                           scripted scenario to produce a varied baseline
                           trace. See ros2/baseline_orchestrator/README.md.
docs/analysis/step/        (at the root of the repository)
├── design_decisions.md    Full design rationale (architectural decisions)
├── configuration.md       Per-parameter tuning guide
├── grace_period.md        Hybrid adaptation policy in depth
└── live_mode.md           Streaming inference operational guide
configs/step_detector.yaml Default configuration
pyproject.toml             The package metadata of the analysis
```

The experimental plan (5 experiments), the results report for 4 experiments and the state of the art literature survey were `packages/l1_detector/doc/PIANO_ESPERIMENTI.md`, `packages/l1_detector/doc/REPORT_ESPERIMENTI.md` and `packages/l1_detector/doc/SOTA_L1.md`; they are not published, and the authors keep them.

## Status and next steps

Implemented in this iteration:

- Pluggable estimators with full unit coverage including the robustness-under-contamination scenario.
- Reference buffer with per-series ring storage, sample-count and time-span gates, conditional admission.
- Step detector core with warm-up, insufficient-history, threshold firing, gating output.
- Dual threshold (gating + alert) with per-path absolute floors for tight baselines.
- Hybrid grace period: initial adaptation window + strict detection afterwards (`grace_period_windows`). See [grace period](grace_period.md).
- Log and identity transforms.
- YAML configuration with defaults.
- End-of-run structured summary with per-metric/per-node alarm breakdowns (``summary.txt``).
- Rolling CSV reader with tail-follow and rotation.
- Alert and gating writers.
- Live and batch runner with graceful shutdown.
- CLI entry point.
- the tests in `tests/detectors/step/`, all passing.
- End-to-end smoke verified on a simulated collector session with injected anomaly.

Deferred to later iterations:

- Baseline persistence (serialise/deserialise the reference buffer between runs) to support warm starts on production robots.
- MLflow integration for experiment tracking.
- ROS 2 topic output (publish alerts on `/diagnostics` directly) as an alternative to file-based alerting.
- Raw-event input mode for per-callback (rather than per-node-per-window) granularity.
