# Complete configuration guide for the Step detector

> **Earlier design, not used in the paper.** This page describes the stand-alone Step detector of the package `ros2_anomaly.detectors.step` (formerly L1), an earlier design kept for its command-line tools and its output files. No number of the paper comes from it: the Step numbers of the paper come from the candidates of the launch judged with the moving reference and the alarm method of the Step, described in [Alarm methods](../alarm_methods.md) and computed by `ros2_anomaly/alarms/` and `ros2_anomaly/reproduce/step.py` ([REPRODUCE.md](https://github.com/collab-uniba/auscult/blob/v1.0.4/REPRODUCE.md)). Where this page says "the paper" or names phases, it means the work that preceded the paper (a workshop abstract and its experiments), whose result folders were never part of this repository.

Reference document for what each parameter of the Step detector (`ros2_anomaly.detectors.step`) is for, what changing it does, and in which situations to choose it. Section 5 compares the three strategies for adapting to the operating regime (strict, drift, hybrid) and names the preferred one. For more on the hybrid mechanism based on the grace period, see [grace period](grace_period.md).


## 1. How the Step detector works in two minutes

The Step detector is a **point-outlier** anomaly detector on system metrics (CPU, RAM, callback latency, publication rate, context switches). For each time series `(node, metric)`:

1. It keeps a **reference buffer** (ring buffer) of the last N observed values.
2. On every new sample, it fits a statistical **estimator** on the buffer and obtains a *normality threshold* `[lower, upper]`.
3. It compares the new sample with the threshold: **inside → clean**, **outside → flag/alarm**.
4. It produces two outputs:
   * `alerts.csv`: one row per sample flagged as **alarm** (important anomaly).
   * `gating.csv`: one row per `(series, window)` with `is_clean=1/0` (filter for the Broken Correlation and Slow Drift detectors).

The rest of the file describes how to control this behaviour.


## 2. Global detector parameters

They are under the `detector:` key in the configuration file (default `configs/step_detector.yaml`). They apply to all metrics together.

### 2.1 `k_warmup_windows`

**Default**: `5`.

Number of initial windows during which the Step detector emits **no** alert, whatever arrives. The buffer is filled silently. It is only used in **Mode B** (cold start). In **Mode A** (with baseline) the warm-up is skipped because the buffer is already pre-filled from the baseline.

**If you raise it**: the detector stays silent longer at startup → good initial statistics, but anomalies in the first minutes may go unnoticed.

**If you lower it**: the detector starts flagging earlier, risking "running-in" alerts with unstable statistics.

**Advice**: 5-10 is fine for most cases. If you see many alerts in the first minute of a cold start, increase it.

### 2.2 `n_min_samples`

**Default**: `20` in the code; `150` in the shipped `configs/step_detector.yaml`.

Minimum number of samples a series must have accumulated before it becomes **active** (comparable against a threshold). Series with fewer samples stay silent (`INSUFFICIENT_HISTORY`).

**If you raise it**: more stable thresholds (less statistical noise) but more time before a series starts being used. With aggregated input (1 sample per window per series), 20 = 20 windows = 100 seconds if window_seconds=5.

**If you lower it**: faster detection but very noisy estimates → false positives.

**Advice**: with aggregated CSV keep 20. With raw-event input (many samples per window) raise it to 200+.

### 2.3 `t_max_seconds`

**Default**: `600` seconds (10 minutes).

Safety cap: if a series does not reach `n_min_samples` within this time, the detector starts flagging it anyway, using the statistics available. It prevents a low-rate metric from staying silent for ever.

**If you raise it**: rare metrics stay "immature" longer, with more reliable statistics when they activate.

**If you lower it**: detection also on rare metrics, but with less solid statistics.

**Advice**: 600 is sensible. Lower it to 120-180 only if you need detection on metrics that appear very few times per session.

### 2.4 `ring_buffer_capacity`

**Default**: `2000` in the code; `500` in the shipped `configs/step_detector.yaml`.

Maximum per-series capacity of the ring buffer. When the buffer is full, inserting a new sample **evicts** the oldest one (FIFO). It is the mechanism that lets the Step detector follow legitimate **drift** of the workload over time.

**If you raise it**: more stable baseline (hard to move), but slow adaptation to a change of regime. A persistent anomaly is less likely to "normalise" (the attacker has to pollute many samples before moving the median).

**If you lower it**: fast adaptation to the current regime. With capacity=500 and aggregated input, about 500 windows (~42 min with window=5s) are needed to replace the baseline completely. Less stability, but the detector becomes **context-adaptive** without an external classifier.

**Advice**:
- `2000` for conservative use, where the baseline is reliable and you want maximum resistance to drift attacks.
- `500` if you want the detector to adapt to the current operating regime in a reasonable time (see Section 5 on drift following).
- `200` if you run short experiments and want to see full adaptation in a few minutes.

### 2.5 `exclude_flagged_from_buffer`

**Default**: `true`.

If `true`, samples the detector flags as anomalous **do not enter** the reference buffer. The buffer stays "clean" and anomalous samples do not contaminate future thresholds. It prevents the so-called **drift attack**: a persistent anomaly that, gradually admitted into the buffer, becomes "normal" and stops being detected.

**If `true`**:
- Safe against persistent drift attacks.
- **Problem**: if the operating regime changes (from the baseline to a different regime) the detector flags the whole new regime as anomalous, the flagged samples do NOT enter the buffer, the buffer never updates, and the detector keeps flagging for ever. **This is what was seen in the IdleGazebo test against a broad baseline**.

**If `false`**:
- The detector **adapts** to the current regime: flagged samples also enter the buffer, after `ring_buffer_capacity` samples the buffer reflects the new regime and the flag rate drops naturally.
- **Risk**: a long, persistent anomaly is progressively admitted and after ~capacity samples becomes the new normal → undetectable.

**Advice**:
- `true` in production with a reliable baseline and short expected anomalies.
- `false` during system calibration or in tests in a regime different from the baseline.
- **Preferred solution**: `true` + `grace_period_windows > 0` (see section 2.6). The grace does the initial adaptation and then strictness returns: it avoids both the permanent false positives of pure `true` and the drift attack of pure `false`.

### 2.6 `grace_period_windows`

**Default**: `0` (feature disabled, backward compatible).

Number of windows after the warm-up during which the detector also admits flagged samples into the reference buffer, **temporarily ignoring** the value of `exclude_flagged_from_buffer`. It is an automatic adaptation to the current operating regime. When it expires the detector returns to its nominal behaviour (strict, if `exclude_flagged_from_buffer: true`).

**If you raise it**: more adaptation time → fewer false positives from baseline mismatch → but any anomaly that falls inside the grace is admitted and moves the thresholds.

**If you leave it at 0**: behaviour from before the feature was introduced (controlled only by `exclude_flagged_from_buffer`).

**Advice**:
- `0` for backward compatibility or when the baseline matches the live regime perfectly.
- `60-120` (5-10 minutes with window=5s) for typical paper or lab scenarios.
- `240+` only for robots with a long bringup or an operating regime very different from the baseline.

Dedicated document: **[grace period](grace_period.md)**: complete state machine, tests, trade-offs, numerical examples, interaction with other parameters, FAQ, future developments.

### 2.7 `max_violations_per_series`

**Default**: `0`.

To classify a series as `is_clean=1` (usable by the Broken Correlation and Slow Drift detectors) in a window, it tolerates at most this number of violations. With `0`, a single violation marks the series as dirty for the whole window.

**If you raise it**: more series end up clean (tolerance to noise) but some real deviations go unnoticed.

**If you lower it (=0)**: every violation marks the series dirty (default).

**Advice**: leave it at 0 with aggregated input (one sample per series per window: the question does not arise). With raw input (many samples per series per window) raise it to 2-5 to absorb jitter.


## 3. Per-metric parameters

They are under the `metrics:` key in the configuration file. Each metric has its own sub-key (e.g. `pub_count:`, `cb_mean_us:`) with the parameters listed below.

### 3.1 `estimator`

**Values**: `mean_std` or `median_mad`.

- **mean_std**: threshold `[μ - k·σ, μ + k·σ]` (mean and standard deviation). The classic of the ICRA paper. Fragile when outliers arrive: a single one can inflate σ and make the detector blind for a while.
- **median_mad**: threshold `[median - k·MAD, median + k·MAD]` where MAD is the *Median Absolute Deviation*. Robust to contamination: a single outlier does not move the median.

**Advice**: use `median_mad` for heavy-tailed metrics or metrics that can spike (cb_*_us, pub_count, context switches). Use `mean_std` only if you want to replicate exactly the formulation of the paper.

### 3.2 `k_gating` and `k_alert` (double threshold)

Every metric has **two** multipliers:

- **`k_gating`**: multiplier applied to the MAD/σ to build the **narrow** *gating* threshold (filter for the Broken Correlation and Slow Drift detectors).
- **`k_alert`**: multiplier for the **wide** *alert* threshold (entry in `alerts.csv`).

Constraint: `k_alert >= k_gating` (the detector checks it at load time).

The two-level logic:

| Where the sample falls | Dirty in gating? | Alarm in alerts.csv? |
|---|---|---|
| inside `k_gating` | no (clean) | no |
| between `k_gating` and `k_alert` | yes (dirty) | no (flag-only) |
| beyond `k_alert` | yes (dirty) | **yes (alarm)** |

**If you raise `k_gating`**: more samples end up clean → more data for the Broken Correlation and Slow Drift detectors but less selectivity.

**If you raise `k_alert`**: fewer alarms → the operator is disturbed less, but medium anomalies do not surface.

**Typical advice**:
- `k_gating: 3.0` and `k_alert: 10.0` for stable metrics (CPU, RAM).
- `k_gating: 4.45` (median_mad default equivalent to Gaussian 3σ) for log-normal metrics (cb_*_us with `transform: log`).
- For count-like metrics that are almost constant (pub_count): lower `k_gating` and much higher `k_alert`, using the dual floor (see 3.5).

### 3.3 `transform`

**Values**: `none` or `log`.

- **`none`**: the sample enters the statistics as it is.
- **`log`**: the sample is transformed into `log(x)` before estimation. Useful for log-normal metrics (e.g. callback latency): the distribution becomes Gaussian, mean/std works better, and the thresholds are cleaner.

**Advice**:
- `log` for all `cb_*_us` metrics.
- `none` for everything else.

### 3.4 `absolute_floor` (legacy, single)

Minimum floor of the threshold **half-width**, in transformed space. If `k·MAD` is smaller than the floor, the threshold is widened to `[center - floor, center + floor]`.

**Why it exists**: when MAD (or σ) is ≈ 0 (a hyper-stable metric such as `pub_count` always = 498), the threshold would collapse to `[498, 498]` and any deviation of 1 unit would become an alarm. The floor prevents this.

**Legacy behaviour**: if you use ONLY `absolute_floor` (without the specialised versions below), the same value is applied to gating and alert.

### 3.5 `absolute_floor_gating` and `absolute_floor_alert` (dual floor)

Specialised version: two separate floors, one for the gating threshold and one for the alert threshold. It solves the **threshold collapse** when MAD=0: without separate floors, gating and alert collapse onto the same interval and the flag/alarm distinction disappears.

Example:

```yaml
pub_count:
  estimator: median_mad
  k_gating: 3.0
  k_alert: 15.0
  transform: none
  absolute_floor_gating: 10       # narrow gating
  absolute_floor_alert: 200       # wide alert
```

With MAD=0:
- Gating threshold: `[498 - 10, 498 + 10] = [488, 508]`. A deviation of 5 = dirty for the Broken Correlation and Slow Drift detectors.
- Alert threshold: `[498 - 200, 498 + 200] = [298, 698]`. Alarm only if the value has really collapsed.

**Constraint**: `absolute_floor_alert >= absolute_floor_gating` (the detector checks it).

**Backward compatibility**: if a metric has only `absolute_floor`, the two specialised floors inherit that value (no change in behaviour).

**Advice**:
- Use the dual floor for hyper-stable count-like metrics (pub_count, cb_count, context switches, rss_mb_mean).
- For the `cb_*_us` latencies a single `absolute_floor` is often enough (they have a non-negligible MAD).


## 4. The two operating modes

### 4.1 Mode A: warm start (with baseline)

```bash
step-detector --config configs/step_detector.yaml \
  --baseline-directory /path/session_baseline \
  --input-directory /path/session_live \
  --output-directory ./out --batch
```

The detector FIRST reads `baseline-directory` to pre-fill the reference buffer, then moves on to `input-directory`, where it starts emitting alerts immediately. No warm-up phase on the live data.

**Ideal for**: production, when you have a reliable and known baseline.

### 4.2 Mode B: cold start

```bash
step-detector --config configs/step_detector.yaml \
  --input-directory /path/session_live \
  --output-directory ./out --batch
```

The detector goes through warm-up + accumulating on the live data itself. The first `k_warmup_windows` windows are silent.

**Ideal for**: calibration, first development session, debugging.


## 5. Strategies for adapting to the current regime

A "broad" baseline (one that includes several regimes: idle, navigation, manipulation) produces many false positives when the test is in a narrow regime (e.g. idle only). The Step detector has three possible policies for this problem: pure strict, pure drift, hybrid (grace period). This section compares them.

### 5.1 The underlying problem

A complete baseline with N regimes has very wide thresholds: they must cover all the variance. A test in a narrow regime ends up in the lower part of the baseline distribution and violates the bounds → high flag rate for the whole session, even without real anomalies.

### 5.2 Strategy A: pure strict

Configuration:

```yaml
detector:
  exclude_flagged_from_buffer: true
  grace_period_windows: 0
```

Behaviour: flagged samples never enter the buffer, and the thresholds do not move. Zero drift attack. But if the live regime differs from the baseline, the detector keeps flagging for ever.

Measured on the `IdleGazebo` test (6-7 min of pure idle) against a broad 40 min baseline: **permanent flag rate 23.6%**.

### 5.3 Strategy B: pure drift

Configuration:

```yaml
detector:
  exclude_flagged_from_buffer: false
  grace_period_windows: 0    # irrelevant with exclude=false
  ring_buffer_capacity: 500  # adaptation in ~42 min
```

Behaviour: flagged samples enter the buffer anyway. The detector adapts to the current regime in a time that depends on `ring_buffer_capacity`.

Measured on the same test: **flag rate 11.8%, falling from 66 to 34 alarms/window over 79 windows**: adaptation visible but incomplete (run too short).

Risk: a persistent anomaly longer than `ring_buffer_capacity` samples is absorbed and becomes "normal".

### 5.4 Hybrid strategy: grace period (preferred)

Configuration:

```yaml
detector:
  exclude_flagged_from_buffer: true
  grace_period_windows: 120    # 10 min of adaptation (window=5s)
  ring_buffer_capacity: 500
```

Behaviour: for the first 120 windows after the warm-up, the detector behaves like Strategy B (drift). At window 121 it switches automatically to Strategy A (strict). The log reports it:

```
Grace period ended after 120 live windows: flagged samples will now be EXCLUDED from the reference buffer (strict detection mode).
```

Advantages:
- During the grace, the detector absorbs the change of regime → the final thresholds reflect the live regime.
- After the grace, the detector is strict → later anomalies are flagged and not absorbed.
- The only time window in which it is exposed to a drift attack is the grace itself; choosing it short (60-120 windows) keeps the risk contained.

Cost: an anomaly that shows up inside the grace is admitted into the buffer and can "poison" the thresholds for the rest of the run. Dedicated document: **[grace period](grace_period.md)**.

### 5.5 Comparison table

| Strategy | `exclude_flagged` | `grace` | Drift attack | Regime adaptation | Flag rate at steady state |
|---|---|---:|---|---|---|
| **A** pure strict | `true` | `0` | Zero | Never | High if baseline mismatch |
| **B** pure drift | `false` | n/a | High | Permanent | Low at steady state, long anomalies absorbed |
| **Hybrid** (preferred) | `true` | `>0` | Only during the grace | Once at the start | Low at steady state, strict afterwards |

### 5.6 How to read the results

The `summary.txt` generated by the detector contains:
1. **Global flag rate**: if it falls towards zero during the run, the detector has adapted.
2. **Alarms per metric**: in "idle without anomaly" tests they must be sparse. If one metric dominates, either it is a real anomaly or its bound is badly configured.
3. **Alarms per window over time**: extractable with awk on the CSVs.

Example of trend extraction (still valid for all strategies):

```bash
awk -F',' 'NR>1 {cnt[$1]++} END {for (w in cnt) print w, cnt[w]}' alerts.csv \
  | sort -n \
  | awk '{bucket=int($1/10)*10; tot[bucket]+=$2} END {for (b in tot) printf "win %3d-%-3d: %d alerts\n", b, b+9, tot[b]}' \
  | sort -n
```

### 5.7 When to use which strategy

| Use case | Recommended strategy |
|---|---|
| Baseline matching the live regime perfectly, short anomalies | Strategy A (strict) |
| Robot that changes regime often, exploratory tests, paper-oriented | **Hybrid strategy, grace=120** |
| Permanent adaptation required, short expected anomalies (<5 min) | Strategy B |
| Critical production, long or persistent expected anomalies | Strategy A, with a baseline ideally matching the operating regime |
| Backward compatibility with the historical behaviour of the detector | Strategy A (`grace=0` is the default) |


## 6. FAQ

### Why is the cold-start flag rate of the baseline > 0?

The baseline contains several regimes. Until the ring buffer has stabilised on the "overall" statistics, the thresholds of the first minutes are unstable and generate settling alerts. It is typically < 2% on `cold start`. If it is very high, a single spike has distorted the initial estimates of a series: consider `k_warmup_windows: 10` to give it more room.

### How much adaptation time is ring_buffer_capacity = 500 in minutes?

With `window_seconds: 5` in the collector and aggregated CSV (1 sample per series per window):
* `500 samples / 1 per window = 500 windows = 2500 seconds ≈ 42 minutes`.
After 42 minutes of run, the initial baseline is completely replaced by the current regime.

### If I change `absolute_floor_alert` on pub_count from 200 to 50, what happens?

The alert threshold for `pub_count` goes from `±200` to `±50`. On a hyper-stable metric at 498: before, you flagged as alarm only drops below 298; now also drops below 448. More alarms, many of them due to micro-variations of the Gazebo real-time factor. Useful only if you want to be *very* sensitive to the publication rate.

### Where do I see the number of samples in the buffer of a specific series?

There is no dedicated CSV today. The `summary.txt` at the end of the run shows only aggregate totals (`Reference buffer: 614 series, 95227 samples`). If needed, a `buffer_state.csv` dump with one row per series could be added as a future improvement.

### What happens to a metric that does not appear in the config?

It is silently **ignored**. The detector analyses ONLY the metrics listed in the `metrics:` section of the YAML. Columns of the collector CSV that are not listed are discarded without error.

### When does the grace period end?

The grace ends when `_windows_closed >= k_warmup_windows + grace_period_windows`. At that point the detector emits the log `Grace period ended after N live windows: ...` and returns to the behaviour configured by `exclude_flagged_from_buffer` (typically strict). For details see [grace period](grace_period.md).

### Does the grace also apply in Mode B (cold start)?

Yes. In Mode B you go through WARMUP (k_warmup_windows silent), then GRACE (grace_period_windows with drift following), then STRICT. In Mode A (warm start with baseline) WARMUP is skipped automatically and you enter GRACE directly at the first live sample.

### Can the Step detector run with the collector in LIVE mode (not batch)?

Yes: remove `--batch` from the command. The detector polls the input directory every `poll_interval_seconds` (default 1.0) and processes the new rows. Useful for running the detector as a daemon attached to the collector.


## 7. Operational cheat sheet

| Goal | Key parameters |
|---|---|
| Stable baseline, few false positives | `exclude_flagged: true`, `grace_period_windows: 0`, `ring_buffer_capacity: 2000` |
| Initial adaptation + strict at steady state (**recommended**) | `exclude_flagged: true`, `grace_period_windows: 120`, `ring_buffer_capacity: 500` |
| Permanent adaptation to the current regime | `exclude_flagged: false`, `ring_buffer_capacity: 500` |
| Maximum sensitivity | low `k_gating`, low `absolute_floor_gating` |
| Critical alarms only | high `k_alert`, high `absolute_floor_alert` |
| Hyper-stable count-like (pub_count, cb_count) | dual floor: small `absolute_floor_gating`, large `absolute_floor_alert` |
| Long-tailed callback latency | `transform: log` + `median_mad` |
| Bounded metrics (CPU, RAM) | `mean_std` (or `median_mad` for robustness) without log |
| Detection on rare metrics | low `t_max_seconds` (120-180s) |
| Longer initial silence (cold start) | `k_warmup_windows: 10` |
