# Detection logic: how the Step detector decides what is clean, dirty, alert, anomaly

> **Earlier design, not used in the paper.** This page describes the stand-alone Step detector of the package `ros2_anomaly.detectors.step` (formerly L1), an earlier design kept for its command-line tools and its output files. No number of the paper comes from it: the Step numbers of the paper come from the candidates of the launch judged with the moving reference and the alarm method of the Step, described in [Alarm methods](../alarm_methods.md) and computed by `ros2_anomaly/alarms/` and `ros2_anomaly/reproduce/step.py` ([REPRODUCE.md](https://github.com/collab-uniba/auscult/blob/v1.0.0/REPRODUCE.md)). Where this page says "the paper" or names phases, it means the work that preceded the paper (a workshop abstract and its experiments), whose result folders were never part of this repository.

Reference document for understanding **how every decision is made** by the Step detector (`ros2_anomaly/detectors/step/`). It is essential for reading the outputs correctly (`gating.csv`, `alerts.csv`, `gating_ensemble.csv`) and for understanding how to implement the Broken Correlation and Slow Drift detectors.

**Audience**: anyone who has to read or extend the Step detector code, write the Broken Correlation or Slow Drift detector, or understand the outputs of this detector.

---

## Contents

1. [The glossary: clean, dirty, alert, anomaly](#1-the-glossary-clean-dirty-alert-anomaly)
2. [Two-mode architecture](#2-two-mode-architecture)
3. [Mode A: L1 stat gate (classic)](#3-mode-a-l1-stat-gate-classic)
4. [Mode B: shallow ensemble (multimethod)](#4-mode-b-shallow-ensemble-multimethod-uniform-pipeline)
5. [The 4 ensemble detectors in detail](#5-the-4-ensemble-detectors-in-detail)
6. [The K-rule: cross-series aggregation](#6-the-k-rule-cross-series-aggregation)
7. [The multimethod voting rules](#7-the-multimethod-voting-rules)
8. [Complete decision table](#8-complete-decision-table)
9. [Concrete examples](#9-concrete-examples)
10. [What this means for the Broken Correlation and Slow Drift detectors](#10-what-this-means-for-the-broken-correlation-and-slow-drift-detectors)

---

## 1. The glossary: clean, dirty, alert, anomaly

Four terms that are often confused. Precise definitions:

| Term | Granularity | File | Semantics |
|---------|-------------|------|-----------|
| **clean** | per (series, window) | `gating.csv` column `is_clean=1` | A sample is inside the narrow band of the baseline. Certainly normal. |
| **dirty** | per (series, window) | `gating.csv` column `is_clean=0` | A sample is outside the narrow band of the baseline. Suspect, do NOT use it to train the Broken Correlation detector. |
| **alert** | per (series, window) | `alerts.csv` row | A sample is outside the WIDE band of the baseline. Severe violation, escalation. |
| **anomaly** | per window | `gating_ensemble.csv` column `is_anomaly=1` | **Final** decision at window level: combines several series and/or several detectors via K-rule + voting. |

Relations between the levels:

```
More severe →  alert ⊂ dirty                    (for each series)
                  │
                  ▼
              [cross-series aggregation with K]
                  │
                  ▼
              dirty at window level
                  │
                  ▼
              [voting among 4 detectors, multimethod only]
                  │
                  ▼
              anomaly (final decision)
```

**Golden rule**:
- "clean / dirty" is the language of the **L1 gate** (for training the Broken Correlation detector).
- "alert" is the language of **escalation** (notification to the operator).
- "anomaly" is the language of the **final decision** (for evaluation, papers, alarm system).

---

## 2. Two-mode architecture

The Step detector exposes two CLIs:

```
step-detector                      python -m ros2_anomaly.detectors.step.cli_multi
       │                                  │
       ▼                                  ▼
  L1Runner                          MultiMethodRunner
       │                                  │ (uniform pipeline post-2026-05-05)
       │                                  ▼
       │                          ┌──────────────────────────────┐
       │                          │ Same fit/predict loop for 4: │
       │                          │  • L1StatGateDetector        │
       │                          │  • ZScoreDetector            │
       │                          │  • SPOTDetector              │
       │                          │  • ADWINDetector             │
       │                          └────────────┬─────────────────┘
       │                                       │
       ▼                                       ▼
  gating.csv                         gating_ensemble.csv (+ voting)
  alerts.csv                         alerts_ensemble.csv
  summary.txt                        multi_method_summary.txt
                                     gating.csv  ← byproduct (L1Runner)
                                     alerts.csv  ← byproduct (L1Runner)
```

**Mode A (classic)**: L1 stat gate only. Output: clean/dirty per series, alert per series.

**Mode B (multimethod, uniform)**: 4 independent detectors combined with voting. Output: anomaly per window (ensemble decision) **plus** the classic gating.csv as a byproduct (for training the Broken Correlation detector).

### 2.1 The key difference after the refactor

In the original design, the L1 stat gate was **treated specially** (run through a separate L1Runner, the other 3 through a SeriesDetector loop). Now the L1 stat gate is **one of the 4 detectors** that share the same execution loop. The classic gating.csv consumed by the Broken Correlation detector is a byproduct kept through a separate L1Runner, but it is no longer part of the ensemble decision flow.

Advantages:
1. **Uniform code**: no asymmetry. The loop is identical for all 4 methods.
2. **Extensibility**: adding a fifth detector only requires implementing the `SeriesDetector` Protocol and registering it in the factory.
3. **Efficient sweep**: fit+predict is the dominant cost. It is paid once, then the (K, rule) sweep is free (see `compute_raw_n_dirty()`).

---

## 3. Mode A: L1 stat gate (classic)

### 3.1 For each series independently

A "series" is the pair `(node, metric)` observed over time. Examples:

```
(/move_group, cb_mean_us)
(/joint_state_broadcaster, cpu_pct_mean)
(/tf, cb_count)
```

On TIAGo Pro there are about 261 active series. Each one is handled **independently** of the others (cross-series aggregation comes later).

### 3.2 Calibration phase (baseline → reference buffer)

When the Step detector is launched with `--baseline-directory`, it reads the baseline windows (10 minutes = 60 samples per series) and fills a **reference buffer** for each series:

```python
# For each series, keep up to ring_buffer_capacity samples (default 500)
buffer["/move_group::cb_mean_us"] = [850, 920, 880, 910, ...]   # 60 values
buffer["/joint_state_broadcaster::cpu_pct_mean"] = [3.2, 3.5, 4.0, ...]
```

When the buffer reaches **`n_min_samples`** (default config-per-session = 20), the series moves from the ACCUMULATING phase to the DETECTION phase.

### 3.3 Band computation (per series, at every window)

For every new sample, the Step detector computes the buffer statistics and produces **two tolerance bands**:

```python
# Example for cb_mean_us with estimator=median_mad, transform=log
log_buffer = [log(v) for v in buffer["/move_group::cb_mean_us"]]
center = median(log_buffer)         # 6.78  (corresponds to 880 on the linear scale)
scale  = MAD(log_buffer) * 1.4826   # 0.05  (≈ 50 on the linear scale)

# Narrow band (gating)
gating_lower = center - k_gating × scale       # k_gating=1.5 → exp(6.705) ≈ 815
gating_upper = center + k_gating × scale       # exp(6.855) ≈ 947

# Wide band (alert)
alert_lower = center - k_alert × scale         # k_alert=4.45 → exp(6.557) ≈ 706
alert_upper = center + k_alert × scale         # exp(7.003) ≈ 1098
```

In addition, the absolute **floors** can override the bands:

```yaml
absolute_floor_gating: 50      # the gating band never rises above ±50us of tolerance
absolute_floor_alert: 500      # the alert band never rises above ±500us
```

The floors prevent the variance on the log scale from becoming so small that every bit of noise is flagged.

### 3.4 Decision for the sample

For the value `v` observed in this window:

```python
if v < gating_lower or v > gating_upper:
    is_clean = 0   # DIRTY: the sample is suspect
else:
    is_clean = 1   # CLEAN: the sample is consistent with the baseline

# Regardless of the gating decision:
if v < alert_lower or v > alert_upper:
    write_to_alerts_csv(...)   # ALERT: severe violation, notify
```

**Invariant**: `alert ⊆ dirty`. If a sample is an alert, it is automatically also dirty (by construction `k_alert ≥ k_gating`).

### 3.5 Buffer update

After every decision:

```python
if exclude_flagged_from_buffer and is_clean == 0:
    # A dirty sample does NOT enter the buffer (anti drift attack)
    pass
elif in_grace_period:
    # During grace, dirty samples enter too (for adaptability)
    buffer.append(v)
else:
    # A clean sample enters normally
    if is_clean == 1:
        buffer.append(v)
```

`grace_period_windows` is a mechanism to "adapt" at the start of the live run (for example nodes that start late). For Phase 3 v2 it is set to 0 (the per-session baseline already handles startup).

`exclude_flagged_from_buffer` is an anti drift attack mechanism: if flagged samples are not excluded, a slow anomaly progressively normalises itself in the buffer.

### 3.6 L1 stat gate output

#### `gating.csv`: one row per (series, window)

```csv
window_id,series_key,node_name,metric,value,is_clean,violations_count
30,/move_group::cb_mean_us,/move_group,cb_mean_us,4500,0,1
30,/tf::cb_mean_us,/tf,cb_mean_us,890,1,0
30,/joint_state_broadcaster::cb_mean_us,/joint_state_broadcaster,cb_mean_us,820,1,0
```

In this window: 1 dirty series (`/move_group`), 2 clean series.

#### `alerts.csv`: one row per (series, window) with a severe violation

```csv
window_id,series_key,node_name,metric,value,severity
30,/move_group::cb_mean_us,/move_group,cb_mean_us,4500,major
```

Subset of `gating.csv` (only the `alert`-level rows).

#### `summary.txt`: human-readable report

Aggregate statistics for the whole run.

---

## 4. Mode B: shallow ensemble (multimethod, uniform pipeline)

The `MultiMethodRunner` treats **all 4 detectors identically**: the only difference between the L1 stat gate and Z-score/SPOT/ADWIN is the **Python class instantiated**, and there is a single execution loop.

### 4.1 The 4 detectors: common interface

All 4 implement the `SeriesDetector` Protocol (`ros2_anomaly/detectors/step/baselines/base.py`):

```python
class SeriesDetector(Protocol):
    name: str
    def fit(self, baseline_values: Iterable[float]) -> None: ...
    def predict(self, value: float) -> bool: ...
    def reset(self) -> None: ...
```

| Detector | File | Core logic |
|----------|------|-------------|
| `L1StatGateDetector` | `ros2_anomaly/detectors/step/series_detector.py` | median/MAD (or mean/std) + log transform + dual floor + ring buffer + exclude_flagged |
| `ZScoreDetector` | `ros2_anomaly/detectors/step/baselines/zscore.py` | μ ± k·σ (vanilla 3σ) |
| `SPOTDetector` | `ros2_anomaly/detectors/step/baselines/spot.py` | Tail-fitted GPD (Siffer KDD'17) |
| `ADWINDetector` | `ros2_anomaly/detectors/step/baselines/adwin.py` | Single-window Hoeffding bound (Bifet SDM'07) |

All instantiated through the same factory:

```python
from ros2_anomaly.detectors.step.baselines import make_detector

det = make_detector("l1_stat_gate", k_gating=1.5, transform="log", ...)
det = make_detector("zscore", k_threshold=3.0)
det = make_detector("spot", q=1e-3)
det = make_detector("adwin", delta=0.002)
```

### 4.2 Pipeline architecture (unified)

```
                    aggregated_*.csv (baseline + test)
                                  │
                                  ▼
                  ┌───────────────────────────────────┐
                  │ For each (node, metric) series:   │
                  │   For each method in 4-tuple:     │
                  │     detector = make_detector(m)   │
                  │     detector.fit(baseline)        │
                  │     for v in test:                │
                  │       flag = detector.predict(v)  │
                  │     record per-window count       │
                  └────────────────┬──────────────────┘
                                   │
                                   ▼
                    ┌──────────────────────────────────┐
                    │ raw_n_dirty[method][window]      │
                    │   n_dirty_per_method per window  │
                    └────────────────┬─────────────────┘
                                     │
                       (apply K-threshold per detector)
                                     │
                                     ▼
                    ┌──────────────────────────────────┐
                    │ method_per_window[method][w]     │
                    │   ∈ {0, 1}  (≥K dirty series?)   │
                    └────────────────┬─────────────────┘
                                     │
                            (voting across 4)
                                     │
                                     ▼
                          is_anomaly per window
```

**No asymmetry**: the L1 stat gate is just one of the 4 detectors inside the loop. Same pipeline step.

### 4.3 Per-detector configuration

Each detector has its own parameters. For the L1 stat gate, the parameters are **per metric** (read from the YAML config):

| Metric | k_gating | transform | estimator | absolute_floor_gating |
|---------|----------|-----------|-----------|----------------------|
| `cb_mean_us` | 1.5 | log | median_mad | None |
| `cb_count` | 2.0 | identity | median_mad | None |
| `cpu_pct_mean` | 3.0 | identity | mean_std | None |
| ... | ... | ... | ... | ... |

`MultiMethodRunner._load_l1_metric_configs()` reads the YAML and produces the dict that instantiates a different `L1StatGateDetector` for each series according to its metric.

For Z-score/SPOT/ADWIN, the parameters are fixed (overridable via `sota_kwargs`):

```python
runner = MultiMethodRunner(
    ...,
    sota_kwargs={
        "zscore": {"k_threshold": 4.0},
        "spot": {"q": 5e-4},
        "adwin": {"delta": 0.001},
    },
)
```

### 4.4 Classic gating.csv: optional byproduct

The current `gating.csv` (per series with `is_clean` + `violations_count`) is produced by `L1Runner` as an **optional byproduct** of the uniform pipeline. Reason: the Broken Correlation detector wants a rich `gating.csv` with metadata that the uniform pipeline does not produce natively (the SotA methods have no metric-specific log transforms, and so on).

So in `MultiMethodRunner.compute_raw_n_dirty(also_run_classic_l1=True)` (default) L1Runner is also called to write the classic gating.csv into the output dir.

Disable it with `also_run_classic_l1=False` if you do not need that file (about 1 s faster).

### 4.5 `MultiMethodRunner.run()` pipeline (step by step)

```
Step 1: Read aggregated_*.csv (baseline + test) ONCE
        → ~261 series

Step 2: [optional] Run classic L1Runner once
        → produce gating.csv + alerts.csv (rich format for L2)

Step 3: Loop uniform (the new heart of the pipeline):
        for method in [l1, zscore, spot, adwin]:
          for series in 261 series:
            kwargs = resolve_kwargs(method, series.metric)
            detector = make_detector(method, **kwargs)
            detector.fit(baseline_values)
            for v in test_values:
              flag = detector.predict(v)
              update n_dirty_per_window

Step 4: Apply K-rule:
        for method in 4 detectors:
          method_per_window[w] = (n_dirty[method][w] ≥ K)

Step 5: Combine via voting:
        for w in all windows:
          votes = [method_per_window[m][w] for m in 4]
          is_anomaly[w] = voting_rule(votes)

Step 6: Write outputs:
        - gating.csv, alerts.csv (L1 byproduct, from Step 2)
        - gating_ensemble.csv (from Step 5)
        - alerts_ensemble.csv (subset where is_anomaly=1)
        - multi_method_summary.txt
```

### 4.6 Sweep API: efficient

To explore multiple `(K, voting_rule)` combinations without paying for fit+predict again (about 4 s per run):

```python
runner = MultiMethodRunner(...)
raw = runner.compute_raw_n_dirty()    # runs fit+predict ONCE

# Then iterate over the parameters WITHOUT running the fit again
for k in [1, 2, 5, 8, 20]:
    method_flags = MultiMethodRunner.aggregate_raw_with_k(raw, k)
    for rule in ["any", "majority", "strict", "unanimous"]:
        votes_by_window = {...}
        ensemble = ensemble_predictions(votes_by_window, rule=rule)
        # → metrics specific to (K, rule)
```

This is exactly the API used by `experiments/run_phase3_v3.py` (not published; the authors keep it) to generate 400 combinations in 85 seconds.

---

## 5. The 4 ensemble detectors in detail

### 5.1 L1 stat gate (reused from mode A)

See [§3](#3-mode-a-l1-stat-gate-classic). It produces `is_clean ∈ {0,1}` for every (series, window). For the multimethod, we count `n_dirty_series_l1` per window.

### 5.2 Z-score

```python
center = mean(baseline)
scale  = std(baseline)
flag = abs((v - center) / scale) > k_threshold     # default k=3.0
```

Calibrated once on the baseline. Static threshold.

**When it flags**: values that deviate from the mean by more than 3 σ. Under a Gaussian, about 0.27% expected FPR.

### 5.3 SPOT (Streaming Peaks Over Threshold)

```python
# Step 1: define the initial threshold
u = quantile(baseline, 0.98)               # top 2% of the baseline

# Step 2: fit a GPD on the excesses (X - u, > 0)
excesses = [v - u for v in baseline if v > u]
γ, σ = method_of_moments(excesses)

# Step 3: compute the alarm threshold
ratio = q*n / N_excesses                   # q=1e-3 by default
z_q = u + (σ/γ) * (ratio^(-γ) - 1)

# Step 4: flag
flag = (v > z_q)
```

**When it flags**: values in the extreme tail (beyond the theoretical 99.9th percentile). Conservative.

### 5.4 ADWIN (Adaptive Windowing)

```python
window = baseline + ...   # grows dynamically
for v in test:
    window.append(v)
    if mean_shift_test(window, δ=0.002):    # Hoeffding bound
        flag = True
        window = drop_old_half(window)       # truncate
    else:
        flag = False
```

**When it flags**: drift detected (sustained mean shift). Adaptive.

### 5.5 Key differences

| Detector | State | Threshold | Best for |
|----------|-------|--------|----------|
| L1 stat gate | per metric + grace | per-metric config | Balanced, paper-comparable |
| Z-score | per series, static | global 3σ | Gaussian distributions |
| SPOT | per series, static | tail-fitted | Heavy tails, strong bursts |
| ADWIN | per series, adaptive | Hoeffding bound | Slow drifts, mean shift |

---

## 6. The K-rule: cross-series aggregation

On TIAGo Pro there are about 261 series. Each detector decides independently for each series. To obtain a decision **per window**, we apply the K-rule:

> A window is declared "dirty for detector D" if **at least K series** were flagged by D in that window.

K is a tunable parameter. In Phase 3 v2 we tested K∈{1, 2, 5, 8, 20}.

### 6.1 Meaning of K

| K | Meaning | Trade-off |
|---|-------------|-----------|
| 1 | 1 dirty series is enough → dirty window | Max recall, high FPR (saturated at 1.0) |
| 2 | At least 2 series agree | Balanced |
| 5 | At least 5 series | High confidence for burst anomalies |
| 8 | At least 8 series | Conservative |
| 20 | At least 20 series | Only very systemic anomalies |

### 6.2 Which K to choose?

Empirically from Phase 3 v2:

- **Long drifts** (for example cpu_drift_5min): K=2 is the sweet spot
- **Systemic bursts** (for example io_disk, ram_exhaust): K=5-8
- **Subtle / short anomalies** (for example cpu_pulse_5s): K=1 (maximum sensitivity)

Phase 4b shows that combining **several K values** (one per detector) gives even better results, but for simplicity the `MultiMethodRunner` uses the same K for all 4.

---

## 7. The multimethod voting rules

After each detector has its own decision per window (after the K-rule), the decisions are combined with a **vote**:

```python
votes = [l1[w], zscore[w], spot[w], adwin[w]]   # 4 binary values
```

Four rules are available:

| Rule | Trigger | When to use it |
|------|---------|----------------|
| **any** | `sum(votes) >= 1` | Maximum sensitivity, high FPR |
| **majority** | `sum(votes) >= 2` | Balanced, default |
| **strict** | `sum(votes) >= 3` | High precision |
| **unanimous** | `sum(votes) == 4` | Maximum precision, low recall |

### 7.1 Voting example

```
window 30:
  votes = [l1=1, zscore=1, spot=1, adwin=0]
  any:       1 (≥1)         → is_anomaly=1
  majority:  1 (≥2)         → is_anomaly=1
  strict:    1 (≥3)         → is_anomaly=1
  unanimous: 0 (3 < 4)      → is_anomaly=0
```

### 7.2 Which rule to choose?

Empirically from Phase 4b:

- **Systemic burst anomalies**: `unanimous` or `strict` → perfect detection (PA-F1=1.000 on io_disk, ram_exhaust)
- **Subtle anomalies**: `majority` or `any`
- **Recommended default**: `majority` (balanced)

---

## 8. Complete decision table

Summary of **how** each decision is made, in order of precedence:

| Decision | Granularity | Logic | File |
|-----------|-------------|--------|------|
| `is_clean` | (series, window) | sample inside `[median ± k_gating·MAD]` | `gating.csv` |
| `is_alert` | (series, window) | sample outside `[median ± k_alert·MAD]` (wide band) | `alerts.csv` |
| `n_dirty_series_l1[w]` | window | `count(is_clean=0 in window w)` (L1) | computed at runtime |
| `n_dirty_series_zscore[w]` | window | `count(zscore.predict()=True in w)` | computed at runtime |
| `dirty_window_l1[w]` | window | `n_dirty_series_l1[w] >= K` | computed at runtime |
| `is_anomaly[w]` | window | `voting_rule([dirty_window_l1, dirty_window_zscore, ...])` | `gating_ensemble.csv` |

### 8.1 Causal chain

```
For each sample (v, window w, series s):
  ├─ band_gating[s] = [median - k_gating·MAD, median + k_gating·MAD]
  ├─ band_alert[s]  = [median - k_alert·MAD,  median + k_alert·MAD]
  ├─ is_clean[w,s]  = (band_gating[s][0] <= v <= band_gating[s][1])
  └─ is_alert[w,s]  = NOT (band_alert[s][0]  <= v <= band_alert[s][1])

For each window w (for each detector D):
  └─ n_dirty[D,w] = #{s : not is_clean_or_predict(D, s, w)}
     dirty_window[D,w] = (n_dirty[D,w] >= K)

For each window w (multimethod):
  └─ is_anomaly[w] = voting_rule([dirty_window[L1,w], dirty_window[Zscore,w],
                                   dirty_window[SPOT,w], dirty_window[ADWIN,w]])
```

---

## 9. Concrete examples

### 9.1 Example: cpu_burst_60s at window 30

1 minute of CPU stress injected. Scenario: `cb_mean_us` of several nodes shoots up.

```
Window 30 (during the anomaly):
  /move_group::cb_mean_us = 4500us  (baseline ≈ 880)
  /play_motion2::cb_mean_us = 6200us (baseline ≈ 1200)
  /joint_states::cb_count = 1200 (baseline ≈ 250)
  /tf::cb_mean_us = 920us (baseline ≈ 850)            ← stable
  /head_controller::cpu_pct = 95% (baseline ≈ 30%)
  ... (other 256 series)

L1 stat gate with k_gating=1.5 (median/MAD):
  /move_group: dirty
  /play_motion2: dirty
  /joint_states: dirty
  /tf: clean
  /head_controller: dirty
  → n_dirty_l1[30] = 47

Z-score with k=3.0:
  /move_group: dirty
  /play_motion2: dirty
  ... → n_dirty_zscore[30] = 89  (Z-score more aggressive, flags more)

SPOT with q=1e-3:
  /move_group: dirty (above tail threshold)
  /tf: clean
  ... → n_dirty_spot[30] = 32  (more conservative)

ADWIN with δ=0.002:
  /move_group: drift detected
  ... → n_dirty_adwin[30] = 18

With K=5:
  dirty_window[L1, 30] = 47 >= 5 → 1 ✓
  dirty_window[Zscore, 30] = 89 >= 5 → 1 ✓
  dirty_window[SPOT, 30] = 32 >= 5 → 1 ✓
  dirty_window[ADWIN, 30] = 18 >= 5 → 1 ✓
  
votes = [1, 1, 1, 1]

Voting rule = "majority" (≥2):
  is_anomaly[30] = 1   ← anomaly detected
```

### 9.2 Example: window 5 (clean)

```
Window 5 (no anomaly):
  /move_group::cb_mean_us = 890us         (clean)
  /play_motion2::cb_mean_us = 1180us      (clean)
  /tf::cb_mean_us = 30000us               (RARE legitimate spike, heavy tail)

L1 stat gate (log band + MAD):
  /tf::cb_mean_us = 30000us → dirty (even with k_gating=1.5)
  All the others: clean
  → n_dirty_l1[5] = 1

Z-score with k=3.0 (sensitive to outliers):
  /tf::cb_mean_us = 30000us → dirty (obviously)
  12 other nodes with small spikes: dirty (Z-score is sensitive)
  → n_dirty_zscore[5] = 13

SPOT with q=1e-3 (tail-fitted, robust):
  /tf::cb_mean_us = 30000us → CLEAN (below z_q because it saw similar spikes in the baseline)
  → n_dirty_spot[5] = 0

ADWIN:
  No sustained mean shift → 0 dirty

With K=5:
  dirty_window[L1, 5] = 1 >= 5 → 0 ✗
  dirty_window[Zscore, 5] = 13 >= 5 → 1 ✓
  dirty_window[SPOT, 5] = 0 >= 5 → 0 ✗
  dirty_window[ADWIN, 5] = 0 >= 5 → 0 ✗

votes = [0, 1, 0, 0]

Voting rule = "majority" (≥2):
  is_anomaly[5] = 0   ← NOT an anomaly (correctly)

Voting rule = "any" (≥1):
  is_anomaly[5] = 1   ← FALSE POSITIVE (Z-score too sensitive)
```

This simulation shows why `majority` is balanced and `any` is prone to false positives.

---

## 10. What this means for the Broken Correlation and Slow Drift detectors

### 10.1 Broken Correlation detector (autoencoder)

The Broken Correlation detector trains **only on the clean samples** of the Step detector. It does not care about the final `is_anomaly`; it cares about `is_clean` per (series, window):

```python
# Broken Correlation (L2) training data:
training_set = [
    (window_features[w], series_features[w, s])
    for w in all_windows
    for s in all_series
    if gating_csv["is_clean"][w, s] == 1
]
```

If the Broken Correlation detector sees dirty data during training, it learns to reconstruct it and becomes blind to anomalies.

### 10.2 Slow Drift detector (fine-tuning)

The Slow Drift detector can consume two pieces of information:
- `gating.csv` from the L1 stat gate (to keep the same list of clean rows used to train the Broken Correlation detector)
- `gating_ensemble.csv` from the multimethod (to know which windows are "anomaly" and therefore candidates for drift detection or adaptation)

### 10.3 Practical difference

```
gating.csv          → input for Broken Correlation (L2) training (filter out the dirty rows)
alerts.csv          → input for the notification system / ops dashboard
gating_ensemble.csv → input for Slow Drift (L3) / paper evaluation / metrics
```

The three coexist. They do not exclude each other. They are **severity levels** plus **aggregation levels**.

---

## Cross references

- [design_decisions.md](design_decisions.md): design rationale of the L1 stat gate
- [configuration.md](configuration.md): parameters `k_gating`, `k_alert`, `n_min_samples`, and so on
- [grace_period.md](grace_period.md): adaptability mechanism
- `ros2_anomaly/detectors/step/baselines/ensemble.py`: code of the voting logic
