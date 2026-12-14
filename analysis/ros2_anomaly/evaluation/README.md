# Shared evaluation utilities

Canonical evaluation metrics for anomaly detection in time series, shared by L1, L2 and L3. The goal is to produce numbers that are **comparable** across levels and with the state-of-the-art literature, for the ICRA workshop paper.

All the functions work on binary arrays of equal length, where each position is a **time window** (usually 10 s, set by the collector):

```
y_true: [0, 0, 1, 1, 1, 1, 0, 0, ...]   # ground truth: 1 = anomaly
y_pred: [0, 0, 0, 1, 1, 0, 0, 0, ...]   # model prediction: 1 = flagged
```


## Contents

1. [Why these specific metrics are needed](#1-why-these-specific-metrics-are-needed)
2. [PA-F1 (Point-Adjusted F1)](#2-pa-f1-point-adjusted-f1)
3. [Range-F1](#3-range-f1)
4. [Detection latency](#4-detection-latency)
5. [VUS-PR (Volume Under PR Surface)](#5-vus-pr-volume-under-pr-surface)
6. [Labeller (ground truth and all the metrics in one go)](#6-labeller-ground-truth-and-all-the-metrics-in-one-go)
7. [Which metric to use when](#7-which-metric-to-use-when)
8. [Quick start](#8-quick-start)
9. [References](#9-references)


## 1. Why these specific metrics are needed

The standard F1 (precision, recall and F1 computed sample by sample) **does not work** for anomaly detection in time series, for two reasons:

1. **It unfairly penalises the partial detection of a segment.** If the anomaly lasts 30 windows and the detector flags 5 of them, it gets precision=1.0 but recall=5/30=0.17, so F1≈0.29. In practice, though, that detector has **detected** the anomaly: a single window is enough to make the operator react. Standard F1 underrates the detector.

2. **It ignores the response time.** A detector that flags at the first point and one that flags at the last get the same F1, but the first is far more useful in production.

The literature has developed 4 complementary metrics to cover the different aspects:

| Metric | What it measures |
|---------|-------------|
| **PA-F1** | Detection-or-miss per segment (binary). De-facto standard. |
| **Range-F1** | How much of a segment is covered, with a penalty for fragmented detection. |
| **Detection latency** | How quickly the detector reacts from the onset. |
| **VUS-PR** | Ranking of the continuous output (anomaly score), tolerant to small misalignments. |

Reporting **all 4** in the paper is the practice followed by the reference papers (Audibert 2020, Xu 2018, Liu VLDB 2025).


## 2. PA-F1 (Point-Adjusted F1)

**Reference:** Xu et al., WWW 2018.
**Implementation:** `ros2_anomaly/evaluation/pa_f1.py`, function `pa_f1(y_true, y_pred)`.

### 2.1 Idea

Standard F1: every point of the series counts as an independent sample. A flagged point inside an anomaly segment is a TP, a point not flagged is an FN.

PA-F1: applies an **adjustment** before computing F1. For each contiguous segment of 1s in `y_true`: if at least one point in that range is flagged in `y_pred`, **all** the points of the segment are considered flagged.

### 2.2 Example

```
                 0 1 2 3 4 5 6 7 8 9
y_true:         [0,0,1,1,1,1,1,0,0,0]      # anomaly from i=2 to i=6
y_pred:         [0,0,0,0,1,0,0,0,0,0]      # the detector flags only i=4

Standard F1:
  TP = 1 (only i=4)
  FN = 4 (i=2,3,5,6)
  FP = 0
  precision = 1.0, recall = 1/5 = 0.20, F1 = 0.33

PA-F1:
  point adjustment: in segment [2..6] there is at least one 1 in y_pred (i=4),
                    so the whole segment becomes "predicted" as 1.
  y_pred_adjusted = [0,0,1,1,1,1,1,0,0,0]
  TP = 5, FN = 0, FP = 0
  precision = 1.0, recall = 1.0, F1 = 1.0
```

PA-F1 = 1.0 because the detector has **detected** the anomaly (one point in the middle is enough), even though it did not cover the whole segment. It reflects the operational semantics: one alarm is enough to trigger the action.

### 2.3 Edge cases

- **False positives outside segments** stay regular FPs (they are not "punished" by the point adjustment).
- **A segment never detected** stays entirely FN.
- **y_true all 0** returns 0.0 (precision and recall undefined, conservative).
- **Several contiguous segments:** each is treated independently.

### 2.4 When to use it

Always in the paper. It is the number everybody compares. It is also called "Adjusted F1", "PA-F", or "Best F1" in some papers.

### 2.5 When NOT to trust PA-F1 alone

PA-F1 is **optimistic**: even a detector that flags 10% of the time gets PA-F1=1 if its false negatives are "lucky". In the example above, if `y_pred = [1,1,1,1,1,1,1,1,1,1]` (flags everything), PA-F1 gives recall 1, precision 0.5, F1 = 0.66, but it is a terrible detector. This is why it must always be **reported next to Range-F1 and FPR**.


## 3. Range-F1

**Reference:** Tatbul et al., NeurIPS 2018.
**Implementation:** `ros2_anomaly/evaluation/range_f1.py`, function `range_f1(y_true, y_pred, alpha=0.0, cardinality_penalty=True)`.

### 3.1 Idea

PA-F1 is binary per segment (detected or not). Range-F1 instead **measures how much** of each segment was covered and penalises fragmented detection. It is stricter than PA-F1.

For each anomaly segment in `y_true`:

```
recall_segment = (total overlap with predicted segments) / (segment length)
                 / (number of predicted segments intersecting it)   <- cardinality penalty
```

The same symmetric logic applies to the precision over the predicted segments. F1 = harmonic mean.

### 3.2 Example

```
                 0 1 2 3 4 5 6 7 8 9
y_true:         [0,0,1,1,1,1,1,0,0,0]       # anomaly [2..6], length 5
y_pred A:       [0,0,1,1,1,1,1,0,0,0]       # perfect detection
y_pred B:       [0,0,0,1,1,0,0,0,0,0]       # partial detection (2 out of 5)
y_pred C:       [0,0,1,0,1,0,1,0,0,0]       # fragmented detection (3 segments)

PA-F1:    A = 1.0,  B = 1.0,  C = 1.0     <- they all detect "enough"
Range-F1: A = 1.0,  B = 0.4,  C = 0.6/3 = 0.2
                              ^^^             ^^^^^
                              covers 2/5      covers 3/5 but in 3 separate segments
```

Range-F1 tells apart who covers the anomaly better. It captures what PA-F1 does not.

### 3.3 Parameters

| Param | Default | Meaning |
|-------|---------|-------------|
| `alpha` | 0.0 | Weight of the "existence reward" (1 if the segment is detected regardless of the overlap). 0 = overlap only. |
| `cardinality_penalty` | True | If True, divides the overlap by the number of predicted segments that intersect a given real segment. Penalises fragmentation. |

The defaults follow the original paper. Change them only for ablation studies.

### 3.4 Edge cases

- **No anomaly in y_true nor in y_pred** returns 1.0 (perfect agreement).
- **Anomaly but no prediction** returns 0.0.
- **Prediction but no real anomaly** returns 0.0.

### 3.5 When to use it

Always, next to PA-F1. It answers the question "HOW WELL is the anomaly covered?" that PA-F1 ignores.


## 4. Detection latency

**Reference:** operational convention, no specific paper (cited in Audibert 2020 section 4.2).
**Implementation:** `ros2_anomaly/evaluation/detection_latency.py`, function `detection_latency(y_true, y_pred, window_size_s)`.

### 4.1 Idea

For each anomaly segment in `y_true`: find the **first** position where `y_pred=1` inside the segment. The latency is `(first_position - segment_start) * window_size_s`.

If no point of the segment is flagged, the segment is "missed" (latency None).

Aggregates: mean, median and p95 over the latencies of the detected segments, plus the **miss rate** (segments never detected / total segments).

### 4.2 Example

```
window_size_s = 10  (collector default)

                 0 1 2 3 4 5 6 7 8 9
y_true:         [0,0,1,1,1,1,1,0,0,0]       # the anomaly starts at i=2 (t=20s)
y_pred:         [0,0,0,0,1,0,0,0,0,0]       # first flag at i=4 (t=40s)
                                              latency = (4-2) * 10 = 20s

                 0 1 2 3 4 5 6 7 8 9
y_true:         [0,0,1,1,1,1,1,0,0,0]
y_pred:         [0,0,0,0,0,0,0,0,0,0]       # never flagged
                                              latency = None, miss
```

### 4.3 Output

`LatencyResult` dataclass with:

```python
LatencyResult(
    per_anomaly_seconds: list[float | None],   # one per segment
    n_anomalies: int,
    n_detected: int,
    n_missed: int,
    miss_rate: float,                          # n_missed / n_anomalies
    mean_seconds: float | None,
    median_seconds: float | None,
    p95_seconds: float | None,
)
```

`mean/median/p95` are `None` if no segment was detected.

### 4.4 When to use it

Always, it is the most direct number for the paper. "L1 detects anomalies with a median of 47 s after onset" is a strong claim.

Caveat: the latency depends on the `window_size_s` of the collector (default 10 s). A latency of 47 s is not 47 real seconds but 4-5 windows. Always state the window in the paper.


## 5. VUS-PR (Volume Under PR Surface)

**Reference:** Liu et al., VLDB 2025 (TSB-AD benchmark).
**Implementation:** `ros2_anomaly/evaluation/vus_pr.py`, functions `vus_pr(scores, y_true, window=None)` and `dilated_ap(scores, y_true, l_max=None)`. The module docstring explains the difference between the two and how the default tolerance is derived from the data.

### 5.1 Idea

The three metrics above (PA-F1, Range-F1, latency) work on **binary** predictions (`y_pred ∈ {0, 1}`). But many detectors produce a **continuous score** (for example distance from the bound, severity, log-likelihood) and apply a threshold to get the binary output.

VUS-PR evaluates the **quality of the ranking**, not of a single threshold. It is like AUC-PR but with two dimensions:

1. **Threshold axis:** sweep from 0 to max(scores), as in classic AUC-PR.
2. **Tolerance axis L:** dilates the anomaly points in `y_true` by ±L positions. Predictions "close" to the anomaly count as TP.

For each `L ∈ {0, l_step, 2*l_step, ..., l_max}` it computes AUC-PR. VUS-PR is the **mean** of all these AUC-PR values.

### 5.2 Example

```
y_true: [0,0,1,1,1,0,0,0,0,0]
scores: [0.1, 0.2, 0.3, 0.9, 0.8, 0.5, 0.1, 0.1, 0.1, 0.1]
```

With `L = 0`: classic AUC-PR, computed by sweeping the threshold.

With `L = 1`: first `y_true` is dilated to `[0,1,1,1,1,1,0,0,0,0]` (adding ±1 around the anomalous points), then AUC-PR is recomputed. Now a prediction at i=1 counts as TP.

With `L = 2`: it is dilated to `[1,1,1,1,1,1,1,0,0,0]`, and so on.

VUS-PR = `mean(AUC-PR(L=0), AUC-PR(L=1), ..., AUC-PR(L=l_max))`.

### 5.3 When to use it

- When the detector produces a continuous score (for example the 0-100 severity of our visualiser).
- To compare detectors with different threshold calibrations without fixing the threshold arbitrarily.
- When the paper requires a "threshold-free" metric.

### 5.4 When NOT to use it

- If you only have binary predictions without a score, it cannot be computed.
- If the model output is a hard decision (for example the L1 dual threshold without a continuous score). In that case use only PA-F1 + Range-F1 + latency.

### 5.5 Implementation notes

The implementation here is a self-contained **reference implementation**. On large datasets (>10⁵ points) it is slow. The official [TSB-AD](https://github.com/TheDatumOrg/TSB-AD) library is more optimised; use it for the final runs if needed.


## 6. Labeller (ground truth and all the metrics in one go)

**Implementation:** `ros2_anomaly/evaluation/labeller.py`, function `label_windows(...)` plus the CLI `python -m ros2_anomaly.evaluation.labeller`.

### 6.1 Idea

One-stop function: given an L1 `gating.csv` and a list of anomalous intervals in window_id, it produces:

1. `labels.csv`: one row per window, columns `(window_id, label, predicted_dirty)`.
2. `metrics.json`: PA-F1, Range-F1, aggregated latency, FPR, raw counts.

### 6.2 Gating aggregation per window (parameter K)

The L1 `gating.csv` has one row per **(series, window)**. Computing per-window metrics needs an aggregation. The policy is parametrised by **K = `min_dirty_series`**:

> A window is "predicted dirty" if AT LEAST `K` series are dirty (`is_clean=0`) in that window.

| K | Policy | When to use it |
|---|----------|---------------|
| 1 (default) | **Strict** (ANY series dirty) | Consistent with the gating semantics: L2 excludes the window from training if even a single series is dirty. |
| 2..5 | **Soft lenient** | Lowers the FPR on clean data by filtering isolated single flags (noise). Useful when the detector has a non-zero noise floor. |
| 5+ | **Strict lenient** | Detects only "systemic" anomalies that hit many series together. Use a high K if the normal workload produces sparse micro-flags. |

#### Why K is needed

L1 monitors **many independent series** (hundreds, one per (node, metric) pair). Even with a tiny per-series flag rate, the "any" aggregation saturates the per-window rate. Example:

```
- 467 active series per window
- flag rate per (series, window) = 1.7%
- P(no series fires) = (1 - 0.017)^467 ≈ 0.0003
- so 99.97% of the windows have at least one suspicious series
```

With K=1, the per-window FPR of a well-calibrated detector is inevitably high. **It is not a bug**, it is the arithmetic of the Bernoulli distribution over many independent trials.

Measured on `exp1_clean` (clean run, no injected anomalies):

| K | Per-window FPR |
|---|------------------|
| 1 | 92.25% |
| 2 | 81.55% |
| 5 | 52.77% |
| 10 | 38.38% |
| 20 | 36.16% |

#### How to choose K in the paper

Three approaches:

1. **Report both granularities.** Per (series, window) (for example 1.7%) AND per window (for example 38% with K=10). Explain that the first is the "physical" rate of the detector, the second the consequence of the conservative aggregation.

2. **Choose K by grid search** in Phase 2. Treat K as an evaluation parameter, not a system parameter. Recommended default after the grid: ~K=5-10 for the TIAGo Pro setup.

3. **Define K as a function of the number of series.** For example K = ceil(0.05 · N_series), i.e. "at least 5% of the series must agree". More stable across different configurations.

**Operational recommendation:** K=1 in Phase 2/3 for the grid search and for consistency with the gating semantics. K=5 for the state-of-the-art table in Phase 4 and for the final paper (presentable and robust to single-series noise).

#### Implementation

```python
n_dirty_per_window = (
    gating_df.assign(_dirty=(gating_df["is_clean"] == 0).astype(int))
    .groupby("window_id")["_dirty"].sum()
)
predicted_dirty = (n_dirty_per_window >= min_dirty_series).astype(int)
```

The output of `label_windows` now includes a column **`n_dirty_series`** in `labels.csv` with the per-window count: useful for debugging and to choose K post hoc without rerunning.

### 6.3 CLI

```bash
python -m ros2_anomaly.evaluation.labeller \
  --gating experiments/results/phase3/cpu_60s_run1/gating.csv \
  --anomaly-windows "150-180" \
  --min-dirty-series 5 \
  --output experiments/results/phase3/cpu_60s_run1/
```

`--min-dirty-series 5` means "a window is considered dirty only if 5+ series fire together". Default = 1 (strict).

`--anomaly-windows` syntax:

| String | Meaning |
|---------|-------------|
| `""` (empty) | No anomaly ("clean" run) |
| `"150-180"` | One anomaly, windows 150 to 180 inclusive |
| `"150-180,250-260"` | Two distinct anomalies |

Window IDs are those produced by the collector. To know which window_id corresponds to which real time: `window_id = floor((wall_time - start_time) / window_size_s)`.

### 6.4 `metrics.json` output

Example:

```json
{
  "n_windows": 600,
  "n_anomaly_windows": 31,
  "n_predicted_anomaly_windows": 28,
  "pa_f1": 0.9355,
  "range_f1": 0.7826,
  "fpr": 0.0035,
  "n_anomaly_segments": 1,
  "n_detected_segments": 1,
  "n_missed_segments": 0,
  "detection_miss_rate": 0.0,
  "latency_mean_seconds": 47.0,
  "latency_median_seconds": 47.0,
  "latency_p95_seconds": 47.0,
  "per_segment_latency_seconds": [47.0]
}
```

`metrics.json` is **canonical**: all the later phases (sweep_params, run_baselines, generate_report) read this file to aggregate.

### 6.5 `labels.csv` output

```csv
window_id,label,predicted_dirty,n_dirty_series
0,0,0,0
1,0,1,2
...
150,1,0,1
151,1,1,7
152,1,1,12
...
180,1,1,9
181,0,0,3
```

Four columns:

- `window_id`: collector window id.
- `label`: 1 if the window falls inside an `--anomaly-windows` interval, 0 otherwise (ground truth).
- `predicted_dirty`: 1 if `n_dirty_series >= min_dirty_series`, 0 otherwise.
- `n_dirty_series`: number of series with `is_clean=0` in that window. It allows redoing the analysis with another K without rerunning the labeller (just filter the CSV).


## 7. Which metric to use when

Operational reference table:

| Situation | Metrics to report |
|------------|----------------------|
| **State-of-the-art comparison table** of the paper | PA-F1, Range-F1, latency (median), FPR. VUS-PR if applicable. |
| **Per-anomaly breakdown** in Phase 3 | PA-F1 and latency for each anomaly type. |
| **Parameter sweep** (Phase 2) | PA-F1 (optimisation target), FPR (constraint), latency (secondary). |
| **Sanity check on a clean run** (FPR baseline) | FPR only. PA-F1 and Range-F1 are ill-defined on an all-0 `y_true`. |
| **Sweep of continuous thresholds** | VUS-PR (the only threshold-free one). |
| **Sim vs real comparison** (Phase 5) | PA-F1, latency, FPR. |
| **Ablation studies** | All 4. |

General logic: PA-F1 + Range-F1 + latency + FPR are the "minimal core". VUS-PR is optional, useful when continuous scores are available.


## 8. Quick start

### From Python

```python
import numpy as np
from ros2_anomaly.evaluation import pa_f1, range_f1, detection_latency

y_true = np.array([0, 0, 1, 1, 1, 1, 1, 0, 0, 0])
y_pred = np.array([0, 0, 0, 0, 1, 0, 0, 0, 0, 0])

print(f"PA-F1     = {pa_f1(y_true, y_pred):.3f}")
print(f"Range-F1  = {range_f1(y_true, y_pred):.3f}")

lat = detection_latency(y_true, y_pred, window_size_s=10.0)
print(f"Latency   = {lat.median_seconds}s (median)")
print(f"Detected  = {lat.n_detected}/{lat.n_anomalies}")
```

### From the CLI on the L1 gating.csv

```bash
python -m ros2_anomaly.evaluation.labeller \
  --gating experiments/results/exp2_anomaly/gating.csv \
  --anomaly-windows "140-169" \
  --output /tmp/test_metrics/

cat /tmp/test_metrics/metrics.json
```

### Sanity check on a clean run

If the run is clean (no anomalies), pass an empty string:

```bash
python -m ros2_anomaly.evaluation.labeller \
  --gating experiments/results/exp1_clean/gating.csv \
  --anomaly-windows "" \
  --output /tmp/clean_metrics/
```

In `metrics.json` PA-F1 and Range-F1 will be 0.0 (precision and recall undefined without real anomalies); the only meaningful number is `fpr`, which should be low (~1-2%).


## 9. References

Implementations based on these papers:

1. **Xu, H. et al.** "Unsupervised Anomaly Detection via Variational Auto-Encoder for Seasonal KPIs in Web Applications". *WWW 2018*. (PA-F1)

2. **Tatbul, N. et al.** "Precision and Recall for Time Series". *NeurIPS 2018*. (Range-F1)

3. **Liu, Q. et al.** "TSB-AD: Towards a Comprehensive Time-series Anomaly Detection Benchmark". *VLDB 2025*. (VUS-PR and general benchmark)

4. **Audibert, J. et al.** "USAD: UnSupervised Anomaly Detection on Multivariate Time Series". *KDD 2020*. (Convention on latency reporting; example of combined use of the metrics.)

5. **Siffer, A. et al.** "Anomaly Detection in Streams with Extreme Value Theory". *KDD 2017*. (SPOT/DSPOT, state-of-the-art method implemented in Phase 4.)

For a broader survey of the methods (not only metrics), see `packages/l1_detector/doc/SOTA_L1.md`.
