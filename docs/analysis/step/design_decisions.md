# Step detector: design decisions

> **Earlier design, not used in the paper.** This page describes the stand-alone Step detector of the package `ros2_anomaly.detectors.step` (formerly L1), an earlier design kept for its command-line tools and its output files. No number of the paper comes from it: the Step numbers of the paper come from the candidates of the launch judged with the moving reference and the alarm method of the Step, described in [Alarm methods](../alarm_methods.md) and computed by `ros2_anomaly/alarms/` and `ros2_anomaly/reproduce/step.py` ([REPRODUCE.md](https://github.com/collab-uniba/auscult/blob/v1.0.2/REPRODUCE.md)). Where this page says "the paper" or names phases, it means the work that preceded the paper (a workshop abstract and its experiments), whose result folders were never part of this repository.

This is the design document of the Step detector (formerly L1), the package `ros2_anomaly.detectors.step`. For each relevant architectural choice it gives: **context** (why a decision is needed), **options considered**, **decision adopted**, **rationale**, **trade-off**, **observed consequences** and, where applicable, **open questions** left to future iterations.

The document is written to be self-contained for anyone who reviews or extends the code without having been in the sessions where each decision was made. It works as an after-the-fact Architecture Decision Record (ADR).

> **Reading note.** The runtime parameters (k_gating, k_alert, ring_buffer_capacity, etc.) are explained in detail in [configuration](configuration.md). This page is about *why* the detector is built this way, not *how to tune it*.


## 0. Scope and goals

The Step detector is one of the three detectors of the anomaly detection framework for ROS 2 described in the ICRA workshop paper (*Towards Online Anomaly Monitoring in ROS 2*).

**What the Step detector must do:**

1. Take a continuous stream of runtime metrics (callback latency, publish rate, CPU%, memory, context switches) produced by the collector (`collector/` of this repository).
2. For each time series `(node, metric)`, keep an online estimate of the "normal" distribution.
3. Identify samples that fall outside normality, with two severity levels:
   - **Gating** (narrow): marks the sample as "not clean", to be *excluded* from the training data of the Broken Correlation and Slow Drift detectors.
   - **Alert** (wide): reports the anomaly to the operator (a row in `alerts.csv`).
4. Work in **streaming mode** (live tail-follow on the collector CSV) and in **batch mode** (replay of a complete session for offline analysis).
5. Be **lightweight**: no GPU, modest RAM, detection latency ≤ 1-2 collector windows (≤ 10 s).
6. Be **interpretable**: every alarm must state clearly the node, metric, observed value, normality band and reason.

**What the Step detector must NOT do:**

- Catch multivariate anomalies or correlation anomalies between metrics (left to the Broken Correlation detector).
- Perform advanced root-cause analysis (left to the Slow Drift detector).
- Replace an RT/safety system: the value of the Step detector is statistical, not hard real-time.

The whole design is aimed at the role of **gate**: filter the clean data to pass downstream and report the most serious anomalies to the operator. Everything that departs from this role was deliberately left out.


## 1. Input format: aggregated CSV vs raw events

### Context

The collector can write two kinds of output:

- `aggregated_NNN.csv`: one row per `(node, window)` with pre-aggregated statistics (cb_count, cb_mean_us, cb_p95_us, etc.). Frequency: one row per node every `window_seconds` (5 s by default).
- `raw_events_NNN.csv`: one row per LTTng event. Hundreds or thousands of rows per second.

The Step detector has to choose which of the two to work on.

### Options considered

1. **Aggregated only**. Very low cost, but minimum latency ≥ window_seconds + grace_period_seconds (≈ 7 s).
2. **Raw events only**. Maximum sensitivity (it can detect a single anomalous event), but significant parsing cost and the need to duplicate the aggregation logic of the collector.
3. **Hybrid**. Raw for fast detection plus aggregated for the gating buffer.

### Decision

**Aggregated only.** The Step detector consumes `aggregated_NNN.csv`.

### Rationale

- The collector already has a robust per-window aggregation infrastructure. Duplicating that logic in the Step detector would be *not invented here* in poor taste.
- The minimum latency of 7 s is acceptable for the target kind of anomaly (degradation, sustained stress). Sub-window anomalies (100 ms microspikes) are not in the target of the paper.
- The anomaly types the paper studies (CPU stress, controller kill, memory leak) unfold over tens of seconds, well beyond the collector window.
- The aggregated format is **dimensionally tractable** (one row every 5 s × ~50 nodes = 10 rows/s) even on an embedded robot.

### Trade-off

- **Given up**: anomalies at a granularity finer than the window cannot be detected.
- **Gained**: O(rows) instead of O(events) for the Step detector; minimal dependency on the collector; CSV that can be inspected by hand.

### Consequences

- The Step detector and the collector are coupled only through the CSV format. Every schema change in the collector requires an upgrade of the Step detector reader, and nothing more.
- The experimentally measured *detection latency* is 1-2 windows (see `packages/l1_detector/doc/REPORT_ESPERIMENTI.md`, not published (the authors keep it), esp4): consistent with the choice.

### Open questions

- Add in the future a second path that consumes raw events for specific metrics (for example callback chain anomalies). It would be an "L1.5", outside the current scope.


## 2. Statistical detector vs deep learning

### Context

All recent literature on time series anomaly detection is dominated by deep methods: autoencoders, VAEs, LSTMs, Transformers. We could have built the Step detector with an ultra-light autoencoder such as KITSUNE.

### Options considered

1. **Classical statistics** (mean/std, median/MAD, EWMA, CUSUM, EVT).
2. **Ultra-light deep** (shallow autoencoder, KITSUNE-like).
3. **Tree-based streaming** (Online iForest, Half-Space Trees).
4. **Hybrid** (statistics plus a deep ensemble).

### Decision

**Classical statistics**, with pluggable estimators (mean/std and median/MAD).

### Rationale

- **Consistency with the three-detector design of the paper**: the Step detector is the statistical *gate*; the Broken Correlation detector is already the autoencoder. If the Step detector were deep, the Broken Correlation detector would lose its distinctive contribution.
- **Interpretability**: every alarm can be explained with three numbers (value, lower bound, upper bound). This is crucial for the operator in production and for the defence in peer review.
- **Computational cost**: no training overhead, O(N) per fit, O(1) per evaluate. Suitable for embedded and 24/7 deployment.
- **Robustness to the number of samples**: 20 samples are enough to fit median/MAD; an autoencoder needs orders of magnitude more.
- **Fail-safe**: a statistical detector behaves predictably in degenerate cases (zero variance, all samples equal). An autoencoder can diverge or produce meaningless scores.

### Trade-off

- **Given up**: the ability to capture complex inter-metric correlations.
- **Gained**: transparency, reproducibility, cost, zero training time.

### Consequences

- Each series is treated independently. There is no notion of correlation between `cpu_pct_mean` and `cb_p99_us` of the same node. Multi-metric anomalies are caught only as anomalies of each metric separately.
- The paper can call the Step detector an *interpretable lightweight statistical gate* and set it explicitly against the deep learning of the Broken Correlation detector.

### Open questions

- As future work: add SPOT/DSPOT as an optional third estimator (see `packages/l1_detector/doc/SOTA_L1.md`, not published (the authors keep it), sections 4.2 and 9.2.1). It keeps statistical consistency and removes the distributional assumption.


## 3. Univariate per series vs multivariate

### Context

The collector emits ~13 metrics per node per window. They could be combined into a 13-dimensional vector per node for multivariate detection.

### Options considered

1. **Univariate per series** (1 detector per `(node, metric)`).
2. **Multivariate per node** (1 detector per node, 13-dim).
3. **Global multivariate** (1 detector for the whole system, 13×N dim).

### Decision

**Univariate per series.**

### Rationale

- **Interpretability**: an alarm from a univariate detector says "this specific metric is out of band", which is very clear. A multivariate detector says "the node as a whole is strange", useful but less actionable.
- **Composition with the Broken Correlation detector**: the Broken Correlation detector runs a multivariate autoencoder on the clean data of the Step detector. If the Step detector were already multivariate, the Broken Correlation detector would be redundant.
- **More stable estimators**: with 20 samples and 13 dimensions the estimate of the covariance matrix is unstable. With 20 samples and 1 dimension it is already robust.
- **Implementation**: a `series_key → estimator` map is a simple pattern; handling 13-D estimators with sparse missing values would be complex.

### Trade-off

- **Given up**: pure correlation anomalies (for example normal CPU plus anomalous cb_p99 only when simultaneous).
- **Gained**: simplicity, interpretability, statistical stability.

### Consequences

- A node can be flagged on several metrics at once, so the event is counted N times. This is handled by the `severity score` used for ranking (see section 14).
- The paper can place the Step detector as a "first-pass per-metric filter" and the Broken Correlation detector as a "multivariate correlation detector": a clean division of responsibilities.


## 4. Pluggable estimators: mean/std and median/MAD

### Context

Each metric needs an estimator that produces a normality band `[lower, upper]`.

### Options considered

1. Only `μ ± k·σ` (mean/std, classical).
2. Only `median ± k·MAD` (robust).
3. Both, pluggable per metric.

### Decision

**Both pluggable.** `MeanStdEstimator` and `MedianMadEstimator`. Each metric in the configuration file (default `configs/step_detector.yaml`) chooses its own.

### Rationale

- The original ICRA paper ("Towards Online Anomaly Monitoring") uses μ ± 3σ. We keep compatibility to reproduce that result.
- `median/MAD` is more robust to outliers, which is indispensable for heavy-tail metrics (cb_p99_us is log-normal).
- The `EstimatorProtocol` pattern (a Python `Protocol`) is light and allows future extensions (SPOT, EWMA) without touching the detector.
- The per-metric defaults are chosen deliberately: mean/std for CPU/RAM, median/MAD for count-like metrics and callback latency.

### Trade-off

- **Given up**: two implementations to maintain (extra tests and ablation).
- **Gained**: the paper can run an **ablation study** of mean/std vs median/MAD. The ICRA baseline is reproducible.

### Consequences

- All detector tests are parametric over the estimator. Adding SPOT will need only a new class plus an entry in the `build_estimator` factory.

### Open questions

- Add SPOT/DSPOT as a third plug-in.
- Add a meta-detector that automatically picks the best estimator by cross-validation on the baseline part. Future work, out of scope.


## 5. Dual threshold (gating vs alert)

### Context

An anomaly has two distinct audiences:

- **The Broken Correlation and Slow Drift detectors** (training data): they want data that is *guaranteed clean*. Zero tolerance for minor outliers. They must exclude every suspicious sample.
- **The human operator** (visible alert): does not want to be woken up for samples slightly out of band. Wants to know only about *serious* anomalies.

A single threshold cannot serve both.

### Options considered

1. **Single narrow threshold** (low recall for the operator, excellent for the Broken Correlation detector).
2. **Single wide threshold** (high recall for the operator, but the Broken Correlation detector gets contaminated).
3. **Dual threshold**: gating (narrow) plus alert (wide).

### Decision

**Dual threshold.** For each metric, two distinct multipliers: `k_gating` and `k_alert ≥ k_gating`. Same estimator, two bands:

- Gating band: `center ± k_gating × scale`. A sample outside it is marked *dirty* in `gating.csv` (`is_clean=0`).
- Alert band: `center ± k_alert × scale`. A sample outside it emits a row in `alerts.csv` (visible alarm).

Invariant: `k_alert ≥ k_gating` (validated at config-load time). Consequence: every alarm implies a gating violation, but not the other way round.

### Rationale

- It cleanly separates the two uses of the Step detector (gate and detector).
- The paper can discuss precision/recall *per audience* instead of mixing them into a single F1.
- It allows tuning gating and alert aggressiveness independently: sensitive gating with conservative alerts, or the reverse.

### Trade-off

- **Given up**: one more parameter to explain in the papers and in the docs.
- **Gained**: a design consistent with the multi-detector use, two distinct evaluation metrics (clean rate for the Broken Correlation detector, alert precision for the operator).

### Consequences

- An intermediate "flag-only" category (sample dirty in gating but below k_alert) exists in the summary report. It is counted explicitly in `summary.txt`.
- The output `alerts.csv` stays compact (serious alarms only). `gating.csv` grows in step with the size of the input CSV.


## 6. Dual floor against MAD collapse (Decision 6)

### Context

For hyper-stable metrics (for example `pub_count` of a 100 Hz controller, always = 498 in Gazebo simulation), `MAD = 0`. The band `median ± k·MAD` collapses to a point. Any deviation (even of 1 unit) falls out of band, giving continuous spurious alarms.

Literature: Rousseeuw 1984 points out the MAD-collapse problem. The classical fix is `absolute_floor`, a minimum half-width of the band.

But a single `absolute_floor` applied to both the gating band and the alert band **collapses both onto the same interval** (because both start from `MAD = 0` and both end at half-width = floor). Result: the dual threshold no longer works, gating and alert coincide.

### Options considered

1. A single floor `absolute_floor` (legacy, has the collapse problem).
2. Specialised floors: `absolute_floor_gating` + `absolute_floor_alert`.
3. Adaptive floor (for example a percentile of the global marginal distribution).

### Decision

**Specialised floors with fallback to the single one.** Scheme:

- `absolute_floor_gating: G` (optional).
- `absolute_floor_alert: A` (optional).
- `absolute_floor: F` (legacy; fallback for those who do not set the two specialised ones).

If both specialised floors are set, they apply. If only one is set, the other inherits from the legacy one. Constraint enforced at config load: `A ≥ G` (otherwise the rule "alert implies gating violation" breaks).

### Rationale

- The gating vs alert distinction is preserved even with `MAD = 0`.
- Full backward compatibility: those who have only `absolute_floor` see no change.
- The operator can choose very narrow gating floors (10 units) and very wide alert floors (200 units) for metrics where micro-variations are a nuisance for gating but not for alarms.

### Trade-off

- **Given up**: two more parameters to tune per metric.
- **Gained**: experimental flag rate reduced from 3.1% to 0.1% on clean runs (see `packages/l1_detector/doc/REPORT_ESPERIMENTI.md`, not published (the authors keep it), esp1) without losing sensitivity to real anomalies.

### Consequences

- For every count-like metric the config states two floors explicitly. The other metrics (CPU, log-transformed latency) still use the single `absolute_floor`.
- Documented in detail in [configuration](configuration.md), section 3.5.

### Open questions

- Automatic floor from a percentile of the baseline distribution. It would remove the manual tuning but introduces assumptions about the shape of the baseline distribution.


## 7. FIFO ring buffer with finite capacity

### Context

The detector fits the estimator on a subset of the history of the series. How many samples to keep?

### Options considered

1. **The whole history** (infinite memory). Thresholds stable over time, never forgets.
2. **Sliding window of fixed duration** (for example the last 30 min). Adapts to drift.
3. **FIFO ring buffer with capacity in number of samples** (for example 500 samples).
4. **EWMA** (Exponentially Weighted Moving Average): exponentially decreasing weight.

### Decision

**FIFO ring buffer with capacity in samples.** Default `ring_buffer_capacity: 500`.

### Rationale

- Memory is proportional to the number of active series (~600 series × 500 samples × 16 bytes ≈ 5 MB). Negligible.
- A sliding window by duration would need handling of metrics at different rates (a fixed duration does not suit slow series). The sample count is invariant to the rate.
- EWMA has continuously decreasing weights, "softer" than FIFO but less interpretable (no clear "what goes in and what goes out").
- 500 samples with `window_seconds=5` and aggregated CSV means: after 500 windows = 42 minutes, the initial baseline is completely replaced by the live regime. Compatible with experiments of average length.

### Trade-off

- **Given up**: after capacity samples, the "old" baseline is completely lost. A 12-hour session remembers nothing of the first minute.
- **Gained**: legitimate drift (workload growing over time) is followed automatically by the detector.

### Consequences

- Experiment esp1 shows that with grace=120 and capacity=500 the flag rate drops to 0.03% in steady state. Consistent with the choice.
- New minimal class `SeriesBuffer` in `ros2_anomaly/detectors/step/buffer.py` (~60 lines). Dedicated test in `tests/detectors/step/test_buffer.py`.

### Open questions

- EWMA as a second way of managing history (config-driven). Future work if a different trade-off between reactivity and stability is needed.


## 8. exclude_flagged_from_buffer defaults to true

### Context

When a flagged sample arrives, should it be admitted into the ring buffer (and so influence future thresholds) or not?

### Options considered

1. **Always admitted** (`false`): a drift attack is possible (an anomaly lasting more than capacity samples becomes the "new normal").
2. **Never admitted** (`true`): the buffer stays "pure", but if the regime changes the buffer never updates and the Step detector flags forever.
3. **Time-conditioned policy** (see section 9, grace period).

### Decision

**Default `true` (strict).** A CLI/YAML parameter allows flipping it to `false` for scenarios that require pure drift.

### Rationale

- Safe default against drift attacks: a persistent anomaly is not normalised.
- An advanced user who needs active drift can flip the flag explicitly.
- The hybrid mode (section 9) solves the case of a baseline-regime mismatch without requiring a permanent `false`.

### Trade-off

- **Given up**: in scenarios where the live regime differs from the baseline, the Step detector flags forever (see esp1, emerging Gazebo regime).
- **Gained**: robustness by default, conservative design, principle of least surprise.

### Consequences

- Esp3 shows empirically the difference between the three policies. The strict default has more false positives on the baseline mismatch but always catches the injected anomaly. The hybrid policy (section 9) dominates both.


## 9. Hybrid grace period

### Context

The two extreme policies of `exclude_flagged_from_buffer` have complementary defects. Strict does not adapt to the live regime; drift absorbs persistent anomalies.

The key observation is that **the need for adaptation is temporary**: it holds at the start of the run, when the buffer is dominated by the historical baseline. After a few minutes the buffer has settled on the live regime and further adaptation is not needed.

### Options considered

1. **Strict only** (risk of permanent false positives).
2. **Drift only** (risk of drift attacks).
3. **Automatic strict→drift switch based on a trigger** (stabilisation criterion). Complex.
4. **Automatic drift→strict switch after N windows** (simple and quantitative).

### Decision

**Automatic drift→strict switch** after a grace period of configurable length (`grace_period_windows`, default **240** from the Phase 2 sweep v2 = 20 minutes with `window_seconds=5`. The old default of 120 minimised drift attacks, but on the varied TIAGo Pro workload the sweep showed +71% useless alarms compared with 240).

For the first N windows after warm-up, flagged samples enter the buffer anyway (drift). When the period expires, the flag `effective_exclude_flagged` switches to `True` (strict). A log line marks the transition explicitly for the operator.

### Rationale

- **Single-parameter design**: the operator tunes a single number to control the length of the adaptive period.
- **Balanced trade-off**: exposure to drift attacks is limited to the grace period (not unlimited as in pure drift). Sensitivity to regime mismatch is high at the start (when it is needed) and zero afterwards.
- **Backward compatible**: `grace_period_windows: 0` reproduces exactly the behaviour from before the parameter was introduced.
- **Extends the literature**: no equivalent policy was found in the state of the art (see `packages/l1_detector/doc/SOTA_L1.md`, not published (the authors keep it)). A potential methodological contribution.

### Trade-off

- **Given up**: an anomaly that falls inside the grace period can be partly absorbed by the buffer and alter the post-grace thresholds. Mitigated by choosing short grace periods (60-120 windows) and representative baselines.
- **Gained**: false positive rate similar to pure drift during the grace period (low); robustness to drift attacks similar to pure strict after the grace period.

### Consequences

- Esp3 shows the double metric: CPU signature precision 85% (same as pure drift), zero false positives in the stable regime after the grace period (same as strict).
- Documented in detail in [grace period](grace_period.md).

### Open questions

- **Adaptive grace**: end the grace period when the thresholds converge (MAD/σ delta between consecutive windows < ε for K windows). It would remove the manual tuning of N. Future work.
- **Per-series grace**: each series has its own grace period anchored to the moment it became active. Fairer to series that become active late. Future work.


## 10. Three phases: warmup, accumulating, detection

### Context

At the start of a live run, the detector cannot flag:

- The series have too few samples for reliable estimates.
- The first windows of the CSV may be partial (collector not yet at steady state).

Initial "no-flag" rules are needed.

### Options considered

1. **Softened thresholds** at the start (same detector, k·N×scale for the first N samples).
2. **Hard silence** for the first N windows.
3. **Per-series readiness** (each series starts flagging when it has N_min samples).
4. A combination of global silence and per-series readiness.

### Decision

**Combination**:

1. **WARMUP**: first `k_warmup_windows` windows (default 5 = 25 s). Hard silence: no alert for any series. The buffer fills.
2. **ACCUMULATING**: warmup is over but some series do not yet have `n_min_samples` (default **150** from the Phase 2 sweep v2; old default 20). Those series stay silent; the ready series emit alerts.
3. **DETECTION**: all series have reached `n_min_samples` or their accumulation time has exceeded `t_max_seconds` (default 600 s = 10 min). The system is fully operational.

The three phases are derived (a property of the detector), not explicit state. The logger emits transition messages.

### Rationale

- **WARMUP is a global protection** against the first incomplete or run-in windows.
- **ACCUMULATING is a per-series protection**: low-rate series (for example a 0.1 Hz timer) need time to accumulate samples.
- **t_max_seconds is a safety net**: if a series is too rare to accumulate samples, after 10 min the Step detector starts flagging it anyway with what it has. A noisy estimate is better than infinite silence.

### Trade-off

- **Given up**: detection latency at startup is ~25 s plus the time for the first series to become ready. With a baseline (Mode A) it is zero.
- **Gained**: zero false positives during the run-in. The operator is not flooded with alerts from startup noise.

### Consequences

- The heartbeat in live mode shows the current phase explicitly.
- The DETECTION transition is logged as "all series active, fully operational".


## 11. Mode A (warm start with baseline) vs Mode B (cold start)

### Context

On a production robot, every start would go through the WARMUP+ACCUMULATING phase (~2 min of initial silence). Unacceptable if we want detection from T0.

### Options considered

1. **Cold start only** (every start goes through warmup).
2. **Pre-loading**: load a buffer saved from the previous run.
3. **Mode A**: replay of a trusted baseline session.

### Decision

**Mode A is available as an optional mode.** If the user passes `--baseline-directory`, the Step detector first consumes that session (replaying all samples directly into the buffer), then switches to the live CSV with detection already active.

### Rationale

- The baseline is a trusted **collector run** session (for example 20 min idle). Same format as live, no custom serialisation.
- The operator can refresh the baseline periodically (for example monthly) by recollecting a reference session.
- Mode B (cold start) remains available for the first session of a new robot, before a baseline exists.

### Trade-off

- **Given up**: Mode A requires care over the quality of the baseline. A baseline with residual anomalies is worse than a cold start.
- **Gained**: detection from T0, no silent warmup, recommended for production.

### Consequences

- `complete_baseline()` is a detector method that, after ingesting the baseline, raises `_windows_closed` to `k_warmup_windows` (skipping warmup).
- The grace period (section 9) still starts after this point, because the live data still has to adapt.


## 12. Log transform for heavy-tail metrics

### Context

Callback latencies are log-normally distributed in ROS 2 (mass concentrated on low values, long tail). Direct mean/std would overestimate σ because of the tail outliers.

### Options considered

1. **Identity transform** (no transform).
2. Optional **log transform** (per metric).
3. **Automatic Box-Cox** (more sophisticated).

### Decision

**Identity plus optional log per metric.** The config declares for each metric `transform: none` or `transform: log`.

### Rationale

- A log transform applied on input plus an exponential on output produces **multiplicative** bands (for example `[0.5×, 2×]`), which are natural for latencies.
- Box-Cox is more powerful but needs tuning of one parameter per metric. Disproportionate for our use case.
- The user can choose log for the `cb_*_us` metrics and identity for the others.

### Trade-off

- **Given up**: the transform must be chosen a priori (no auto-detection).
- **Gained**: significantly narrower bands for heavy-tail metrics, fewer false positives.

### Consequences

- Minimal `Transform` enum (`NONE`, `LOG`). Extensible if needed.
- Non-positive samples are handled by the pipeline as `Reason.INVALID_FOR_TRANSFORM` (no flag).


## 13. n_min_samples + t_max_seconds ("ready" gate)

### Context

When does a series become "active" (= able to receive alerts)?

### Options considered

1. `n_min_samples` only (sample count).
2. `t_max_seconds` only (time-based).
3. Disjunction: ready when `n ≥ N_min OR t ≥ T_max`.

### Decision

**Disjunction.**

### Rationale

- `n_min_samples` guarantees robust statistics: with < 20 samples, MAD and σ are too noisy.
- `t_max_seconds` is a safety cap: some metrics are very rare (for example an event-driven timer of controller_manager). Without a cap they stay silent forever. With the cap, after 10 min the Step detector starts flagging anyway with what it has.

### Trade-off

- **Given up**: series activated through the cap have worse statistics.
- **Gained**: no series is "forgotten" by the system.


## 14. Severity score for ranking nodes

### Context

In the visualizer and in the Step detector summary, the operator wants to see "which node is most anomalous". There is no single metric in the state of the art.

### Options considered

1. **Number of alarms** (simple, but ignores duration and severity).
2. **Fraction of dirty windows** (interpretable, but ignores the deviation from the bound).
3. **Mean distance from the bound** (severity but not frequency).
4. **Composite score** combining several dimensions.

### Decision

**Composite score normalised to [0, 100]**:

```
score = 0.30 · dirty_ratio
      + 0.30 · alarm_density
      + 0.20 · metric_spread        (# metrics hit / 13)
      + 0.20 · saturating(mean_severity)
```

where `mean_severity = mean( max(0, |value - center|/half_width - 1) )` saturated through `1 - exp(-x)`.

### Rationale

- It combines **frequency** (dirty_ratio + alarm_density), **extent** (metric_spread) and **severity** (mean_severity). No single axis dominates.
- A [0, 100] scale reads like a percentile.
- The 30/30/20/20 weights are empirical, chosen to give similar weight to frequency and severity.

### Trade-off

- **Given up**: the score does not map to a formal statistical metric (PA-F1, AUC).
- **Gained**: a ranking usable at a glance in the visualizer; a clear trend table for the paper.

### Consequences

- The score is exposed through the visualizer API `/api/load` and through `summary.txt`.
- In the paper report it can be cited as an "operational severity score" if accompanied by formal statistical metrics (PA-F1).

### Open questions

- The weights are empirical. A formal validation through correlation with known anomaly labels would be useful. Future work.


## 15. Separate visualizer: Flask + Plotly

### Context

A tool is needed to inspect the results visually. A CLI with `awk` is not enough for multi-node, multi-metric scenarios.

### Options considered

1. **Jupyter notebook** (simple but not interactive for the operator).
2. **Streamlit** (Python, interactive, but a heavy stack and slow re-execution).
3. **Flask + Plotly via CDN** (Python on the server, JS on the client, no build step).
4. **Custom React app** (powerful but overkill).

### Decision

**Flask + Plotly + Bootstrap, no build step.**

### Rationale

- Minimal stack: two Python dependencies (flask, pandas) plus two CDNs (Plotly, Bootstrap).
- Plotly provides native PNG/SVG export for the paper.
- Reproducibility: pip install + python app.py, no npm.
- The operator can use the dashboard as a triage tool in production (drill-down per node, severity ranking).

### Trade-off

- **Given up**: the UI is less polished than a custom React app.
- **Gained**: no infrastructure, no build pipeline, simple code review.

### Consequences

- 5 JSON API endpoints (load, compare, node_detail, metric_detail, series_detail) reusable by scripts and notebooks.
- Dashboard documented in `packages/l1_detector/visualizer/README.md` (the visualizer is not published; the authors keep it).


## 16. File-based communication between collector and Step detector

### Context

How do the collector and the Step detector talk to each other?

### Options considered

1. **Tail-follow on a CSV file** (producer-consumer over the filesystem).
2. **ROS 2 topic** (native publish/subscribe).
3. **TCP/Unix domain socket**.
4. **Redis stream or similar**.

### Decision

**Tail-follow on CSV.**

### Rationale

- No extra dependencies (no broker, no socket, no additional daemon).
- Robust to restarts: the collector can crash and restart, and the Step detector re-attaches to the new file through `--auto-latest`.
- Debuggable: the operator can run `tail -f aggregated_000.csv` to check what the Step detector is seeing.
- Compatible with CSVs saved in batch mode too.

### Trade-off

- **Given up**: synchronisation latency tied to `poll_interval_seconds` (default 1 s). Adds ~1 s to the detection latency.
- **Gained**: architectural simplicity, robustness, no protocol to define.

### Consequences

- `RollingCsvReader` handles byte-position tracking, partial rows and file rotation. Tests in `tests/detectors/step/test_reader.py`.
- Live mode documented in [live mode](live_mode.md).


## 17. Topics explicitly discarded

### 17.1 Deep learning for the Step detector

Already discussed in section 2. Moved to the Broken Correlation detector (autoencoder).

### 17.2 BOCPD for change-point detection in the Step detector

[BOCPD](https://arxiv.org/abs/0710.3742) would be useful to end the grace period adaptively (open question of section 9). Non-trivial implementation (~250 lines), low priority for the workshop paper.

### 17.3 Multi-baseline with a state classifier (Strategy C)

Discussed in `packages/l1_detector/doc/SOTA_L1.md` (not published; the authors keep it), section 9.3.2. It would solve the baseline-regime mismatch problem more elegantly than the grace period. But it requires:

- Generation of N distinct baselines (kill, idle, navigation, manipulation).
- A state classifier (heuristic or ML).
- Dynamic routing logic in the Step detector.

Estimated at 1-2 weeks of work. Out of scope for the workshop paper.

### 17.4 Multivariate anomaly detection in the Step detector

Discussed in section 3. Moved to the Broken Correlation detector for consistency with the three-detector design.

### 17.5 Streaming output via ROS 2 topic

Considered for publishing alerts on `/diagnostics`. Not implemented. It would have required rclpy as a direct dependency. Kept as future work through a TODO in the README.

### 17.6 Baseline persistence between runs

Serialise the `ReferenceBuffer` at the end of a run and reload it at the next start. Useful for 24/7 production but not needed for the workshop paper (runs last < 1 hour). Future work documented in the README.


## 18. Per-window aggregation at evaluation time (parameter K)

### Context

The Step detector produces `gating.csv` with **per (series, window)** granularity: one row for each pair (node×metric, window) with `is_clean ∈ {0, 1}`. On a robot like TIAGo Pro with ~40 nodes and ~13 metrics, there are ~500 active series per window.

Computing standard anomaly detection metrics (PA-F1, range-F1, detection latency, FPR) needs a **binary per-window** input: each window is labelled 0 (clean) or 1 (anomaly). So `gating.csv` has to be aggregated.

### Problem

The naive aggregation "a window is dirty if AT LEAST ONE series is dirty" looks obvious (it matches the gating semantics: the Broken Correlation detector excludes the window if even one series is suspicious). But with N independent series and per-series flag rate p, the probability that AT LEAST ONE fires in a window is `1 - (1-p)^N`. For N=500 and p=1.7%, this gives **99.97%**.

Measured on `exp1_clean` (clean run, no injected anomalies, per-(series, window) flag rate = 1.7%):

| K (min dirty series for a dirty window) | Per-window FPR |
|---|------------------|
| 1 | 92.25% |
| 2 | 81.55% |
| 5 | 52.77% |
| 10 | 38.38% |
| 20 | 36.16% |

The "1.7% flag rate" figure that appears in `packages/l1_detector/doc/REPORT_ESPERIMENTI.md` v1 (not published; the authors keep it) is **per (series, window)**, not per window. The two metrics measure different things:

| Metric | Question | Value on exp1_clean |
|---------|---------|--------------------|
| Per (series, window) | How often is a single signal flagged? | 1.7% |
| Per window (K=1, "any") | How many windows have *at least one* suspicious series? | 92% |
| Per window (K=10) | How many windows have *at least 10* suspicious series together? | 38% |

### Decision

**The Step detector does NOT aggregate.** It always produces a per-(series, window) `gating.csv`. Aggregation is an **evaluation methodology** decision, left to `ros2_anomaly.evaluation.labeller`, which exposes the parameter `min_dirty_series` (alias K).

The labeller output includes an `n_dirty_series` column for every window, so the analysis can be redone post hoc with another K without rerunning anything.

### Rationale

1. **Separation of concerns.** The Step detector produces evidence per (series, window). How that evidence is reduced to a per-window decision depends on the consumer: the Broken Correlation detector wants it strict (it excludes as soon as it sees noise), a paper report wants it lenient (numbers that are presentable and robust to single-series noise).

2. **Avoids false paradoxes.** Without the K parameter, it would be natural to conclude that the Step detector is very poor because "FPR=92% on clean data". In reality the number reflects the aggregation, not the detector. With K exposed, the comparison is honest.

3. **Allows multi-level analysis in the paper.** One can report:
   - Flag rate per (series, window): the "physical" metric of the detector.
   - PA-F1/range-F1/latency computed with K=1: consistent with the gating semantics.
   - The same metrics with a calibrated K (for example K=5): presentable numbers, comparable with the state of the art.

### Trade-off

- **Pro:** full flexibility, K is chosen per evaluation scenario.
- **Con:** the paper has to discuss the parameter. A reviewer could raise cherry-picking of K. Mitigated by: (a) reporting at least two values of K, (b) justifying the chosen K through a grid search in Phase 2 of the experimental plan.

### Operating conventions

- **Phase 2 (parameter tuning) and Phase 3 (anomaly typology):** K=1 (default), for consistency with the gating semantics.
- **The comparison with other detectors in the earlier work:** K=5 (recommended after grid search). Balances robustness and fidelity to gating.
- **For every experiment:** save `n_dirty_series` in `labels.csv`. This allows redoing the analysis with a different K at zero cost.

### Consequences

- `ros2_anomaly/evaluation/labeller.py` exposes `--min-dirty-series K` (CLI) and `min_dirty_series=K` (API).
- `metrics.json` includes the field `min_dirty_series` with the value used.
- `labels.csv` includes the column `n_dirty_series` (raw count).

### Open questions

- **Data-driven choice of K.** One could set K = ceil(0.05 · N_active_series), meaning "at least 5% of the series must agree". More stable across different hardware configurations. To be validated in Phase 2.
- **Weighted aggregation** instead of binary. Each series weighs 1/N, giving a continuous score per window, which allows computing VUS-PR. Discussed in `ros2_anomaly/evaluation/README.md` but not implemented (out of scope for the workshop paper).


## 19. Consolidated open questions

| Topic | Estimated effort | Priority for the workshop | Priority for production |
|---|---|---|---|
| SPOT/DSPOT as a third estimator | 1-2 days | Medium (retrofit in the Results) | High (zero tuning on heavy tails) |
| Adaptive grace period via BOCPD | 3-4 days | Low | Medium |
| Strategy C level 1 (multi-baseline) | 1-2 weeks | Low (future work) | High |
| Multivariate detector in the Step detector | 1 week | None (it is the Broken Correlation detector) | Low |
| Baseline persistence | 1 day | None | High |
| ROS 2 topic output | 1 day | Low | Medium |
| Validated severity score | 2-3 days | Medium | Low |
| Evaluation suite (PA-F1 + range-based F1) | 1 day | **High** | Medium |


## 20. References

- [configuration](configuration.md): operational guide to parameter tuning.
- [grace period](grace_period.md): detailed treatment of section 9.
- [live mode](live_mode.md): operational guide to streaming inference.
- `packages/l1_detector/doc/PIANO_ESPERIMENTI.md` (not published; the authors keep it): plan of the 5 experiments of the paper.
- `packages/l1_detector/doc/REPORT_ESPERIMENTI.md` (not published; the authors keep it): results and interpretation of esp1-esp4.
- `packages/l1_detector/doc/SOTA_L1.md` (not published; the authors keep it): survey of the state of the art for streaming anomaly detection.
- Source code:
  - `ros2_anomaly/detectors/step/detector.py`: implements decisions 4-13.
  - `ros2_anomaly/detectors/step/buffer.py`: implements decision 7.
  - `ros2_anomaly/detectors/step/estimators.py`: implements decision 4.
  - `ros2_anomaly/detectors/step/runner.py`: implements decisions 1, 11, 16.
  - `ros2_anomaly/detectors/step/config.py`: implements decisions 5, 6.
  - `ros2_anomaly/detectors/step/cli.py`: implements decision 16.
  - `tests/detectors/step/`: coverage for all decisions with observable effects.
