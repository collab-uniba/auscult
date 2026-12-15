# Grace period: the hybrid adaptation mechanism of the Step detector

> **Earlier design, not used in the paper.** This page describes the stand-alone Step detector of the package `ros2_anomaly.detectors.step` (formerly L1), an earlier design kept for its command-line tools and its output files. No number of the paper comes from it: the Step numbers of the paper come from the candidates of the launch judged with the moving reference and the alarm method of the Step, described in [Alarm methods](../alarm_methods.md) and computed by `ros2_anomaly/alarms/` and `ros2_anomaly/reproduce/step.py` ([REPRODUCE.md](https://github.com/collab-uniba/auscult/blob/v1.0.1/REPRODUCE.md)). Where this page says "the paper" or names phases, it means the work that preceded the paper (a workshop abstract and its experiments), whose result folders were never part of this repository.

Detailed technical document on the `grace_period_windows` parameter introduced in the Step detector. It describes motivation, design, implementation, trade-offs, parameters, numerical examples, covered tests, interaction with the other detector parameters, limits and possible evolutions.

Intended for those who use the Step detector in production, for those writing the ICRA workshop paper, and for those who will have to modify the code in the future.


## 1. Executive summary

The parameter `grace_period_windows: N` sets up a **hybrid** behaviour for the first `N` windows after the end of the warm-up:

- During the grace period, the Step detector regularly emits **alerts** and writes `alerts.csv` / `gating.csv`, **but it does not exclude the flagged samples from the reference buffer**. The buffer fills freely with everything that arrives, letting the thresholds adapt to the current operating regime.
- When the grace period expires, the Step detector returns to the nominal behaviour: **it honours `exclude_flagged_from_buffer`** (which is `true` in production). From that moment the thresholds are frozen with respect to the post-grace buffer content, and outliers no longer corrupt them.

In one sentence: *the grace period is a supervised adaptation window that ends by itself, without trading sensitivity to persistent anomalies for adaptability to regime changes*.


## 2. The problem it solves

### 2.1 Operating context

A real robot operates in **multiple regimes** (idle, navigation, manipulation, charging, teleop). System metrics change by orders of magnitude from one state to another. A Step baseline that covers all regimes necessarily has wide thresholds, and therefore loses sensitivity to subtle anomalies. A baseline restricted to one regime is useless when the robot operates in another.

### 2.2 The two known extreme solutions

Before the grace period was introduced, the Step detector offered only two polar behaviours controlled by `exclude_flagged_from_buffer`:

#### Strategy A: strict detection (`exclude_flagged=True`, historical default)

Flagged samples never enter the buffer. Once formed, the thresholds do not move because of anomalous values or regime changes. Resistant to the *drift attack*. But if the robot enters a regime not present in the baseline, the Step detector keeps flagging **forever** (in our benchmark: a permanent 23% flag rate on the IdleGazebo test against a broad baseline).

#### Strategy B: drift following (`exclude_flagged=False`)

Flagged samples enter the buffer anyway. The thresholds follow the regime drift. The Step detector adapts to any regime in a time that depends on `ring_buffer_capacity`. But a persistent anomaly (for example a 60 s CPU stress) is **absorbed** after a few tens of samples and stops being detected (we saw this empirically: the signature of the CPU stress is visible as a transition peak at entry and at exit, but disappears in the central plateau).

### 2.3 The common sore point

Both strategies mix **two distinct temporal needs** into a single flag:

1. **At the start of the live run**, the user wants the Step detector to acclimatise to the current regime, even if it differs from the baseline.
2. **During the stable live regime**, the user wants the Step detector to stay rigorous: no persistent anomaly must be admitted into the buffer.

The boolean `exclude_flagged_from_buffer` cannot tell "we are at the start" from "we are in steady state", so you either choose rigour or choose adaptability: you cannot have both.

### 2.4 The idea behind the grace period

Adapting to the regime is **a temporary activity**. It lasts just as long as it takes the reference buffer to fill with samples of the current regime. After that it is no longer needed, and keeping drift following active becomes counterproductive because it absorbs real anomalies.

The grace period crystallises this idea:

```
  +-- warm-up (silent, k_warmup_windows windows) -----+
  |                                                   |
  v                                                   v
  +-- grace period (flag yes, drift yes) --+
  |   (grace_period_windows windows)       |
  v                                        v
  +-- strict detection (flag yes, drift no) --...
```

Each phase has a clear end criterion, based on `self._windows_closed`.


## 3. Design and state machine

### 3.1 The three phases in the detector

Now represented explicitly through properties in `L1Detector`:

| Phase | Condition | `emit alert?` | `add sample to buffer?` |
|---|---|---|---|
| **WARMUP** | `_windows_closed < k_warmup_windows` | no (always silent) | always (direct entry via `buffer.add`) |
| **GRACE** | `k_warmup ≤ _windows_closed < k_warmup + grace_period_windows` (and `grace_period_windows > 0`) | yes (detection active) | **always yes**, even if flagged (local drift following) |
| **STRICT** | `_windows_closed ≥ k_warmup + grace_period_windows` | yes | `yes if clean, NO if flagged` (honours `exclude_flagged_from_buffer`) |

In Mode A (warm start with baseline), `complete_baseline()` raises `_windows_closed` to `k_warmup_windows`, physically skipping the WARMUP phase. The first live window falls directly into GRACE.

In Mode B (cold start), WARMUP and GRACE follow one another on the live stream.

### 3.2 State properties

Implemented in `L1Detector`:

- `in_warmup`: True during WARMUP, False otherwise.
- `in_grace_period`: True only during GRACE. Returns False when `grace_period_windows == 0` (feature disabled) or when we are still in WARMUP.
- `effective_exclude_flagged`: derived property: returns `False` during GRACE (regardless of the configuration), `exclude_flagged_from_buffer` otherwise. It is the value actually consulted in `process_sample` to decide whether to admit a flagged sample.

### 3.3 Change point in `process_sample`

The buffer admission logic, originally:

```python
if not (is_violation_gating and self.exclude_flagged):
    self.buffer.add(series_key, transformed, window_start_ns)
```

becomes:

```python
if not (is_violation_gating and self.effective_exclude_flagged):
    self.buffer.add(series_key, transformed, window_start_ns)
```

A single substitution, zero impact on the other paths of the detector. The behaviour of `close_window`, of the bounds and of the gating output does not change.

### 3.4 Key invariant

> During the grace period, `effective_exclude_flagged = False` **always**, regardless of `exclude_flagged_from_buffer`.

Consequence: if the user leaves `exclude_flagged_from_buffer=False` **and** `grace_period_windows=N>0`, the grace period is redundant (the main flag already does the same thing) but **not harmful**: the Step detector stays in drift following forever, and the "grace period ended" log line becomes merely informative. A dedicated test covers it (`test_grace_with_exclude_false_is_idempotent`).

### 3.5 Backward compatibility

Default: `grace_period_windows=0`. With this value the property `in_grace_period` always returns `False` and `effective_exclude_flagged` coincides with `exclude_flagged_from_buffer`. **All existing configurations** keep working exactly as before the parameter was introduced.


## 4. Implementation: list of the files touched

| File | What changes |
|---|---|
| `ros2_anomaly/detectors/step/detector.py` | New parameter `grace_period_windows` in the `__init__` of `L1Detector` with validation (non-negative). New properties `in_grace_period` and `effective_exclude_flagged`. Substitution `self.exclude_flagged → self.effective_exclude_flagged` at the buffer admission point. |
| `ros2_anomaly/detectors/step/config.py` | New field `grace_period_windows: int = 0` in `DetectorParams`. New key `grace_period_windows` parsed from the YAML under `detector:`. |
| `ros2_anomaly/detectors/step/runner.py` | The parameter is passed to the constructor via `_build_detector`. New slot `_last_logged_grace` to detect the GRACE→STRICT transition and log it with an informative message at the end of grace. Startup banner updated to print the configured value. |
| `configs/step_detector.yaml` | New key `grace_period_windows: 120` with a comment listing the recommended values for typical cases. |
| `tests/detectors/step/test_grace_period.py` | New file with 12 tests covering the state machine, buffer admission, input validation, YAML parsing. |


## 5. Parameters and how to choose them

### 5.1 `grace_period_windows`

**Type**: non-negative integer.

**Default**: `0` (feature disabled, backward compatible).

**Unit**: collector windows. With `window_seconds=5` in the collector, one window corresponds to 5 seconds of wall-clock time.

**Recommended values**:

| `grace_period_windows` | Grace time (if window=5s) | When to use it |
|---:|---|---|
| `0` | 0 (feature off) | stable production with a perfect baseline; lab test without regime mismatch; backward compatibility |
| `12` | 1 minute | quick check, smoke test, 2-5 min demo |
| `60` | 5 minutes | short lab runs (5-10 min) where you want fast adaptation and strict detection at the end |
| `120` | 10 minutes | typical "paper" setting with 15-40 min orchestrator scenarios |
| `240` | 20 minutes | the robot goes through a complex operating regime change (for example a long boot, hardware warm-up) |
| `500` | ~42 minutes | equivalent to saturating a 500 ring buffer in pure drift: not recommended, prefer `exclude_flagged_from_buffer: false` directly |

**Key trade-off**: the longer the grace, the more time the Step detector has to adapt, but the longer an anomaly falling inside the grace window risks being admitted into the buffer and becoming part of the "new normal".

### 5.2 Interaction with `exclude_flagged_from_buffer`

| `exclude_flagged_from_buffer` | `grace_period_windows` | Effective behaviour |
|---|---|---|
| `True` | `0` | Pure strategy A. Always strict. |
| `True` | `> 0` | **Hybrid**. Drift for N windows, then strict. |
| `False` | any | Pure strategy B. Always drift. The grace is harmless (already drift). |

The combination recommended for production and for the paper is **`exclude_flagged_from_buffer=True` + `grace_period_windows=240`** (updated after the Phase 2 sweep v2, 2026-05-04): no drift attack in steady state, adaptation to the late-starting nodes of TIAGo Pro that come up as late as minute 15-18. The old default of 120 was empirically underestimated (-71% alarms with 240 instead of 120, recall unchanged).

### 5.3 Interaction with `ring_buffer_capacity`

The grace period speeds up the **admission** of live samples into the buffer, but does not change its **capacity**. If the capacity is very large compared with the number of live samples, the original baseline keeps weighing even after the grace (it has only been "diluted", not replaced).

Numerical example: the baseline loads 100 samples per series (N series × 100 = partially full buffer, capacity 500). Grace=120 admits another 120 samples per series. After the grace, the buffer contains 100+120=220 samples per series, of which about 55% are live. The thresholds largely reflect the live regime, but the baseline still weighs 45%.

To have the baseline fully replaced after the grace, you need `grace_period_windows ≥ ring_buffer_capacity` and a run with at least as many samples per series. In practice it is not needed: 50-60% live samples is more than enough for the median/MAD to shift towards the live regime.

### 5.4 Interaction with `k_warmup_windows`

The grace starts after the warm-up. In Mode A (warm start), the warm-up is skipped automatically by `complete_baseline()`, so the grace starts at the first live sample. In Mode B (cold start), the silent warm-up is crossed first and then the grace.

In both modes, the grace lasts the same. The warm-up does not consume grace time.


## 6. End-to-end numerical examples

### 6.1 Mode A with a broad baseline, idle test, grace=120

Configuration (excerpt):

```yaml
detector:
  k_warmup_windows: 5
  grace_period_windows: 120
  exclude_flagged_from_buffer: true
  ring_buffer_capacity: 500
```

Conceptual timeline:

- Time 0: `complete_baseline()` → `_windows_closed=5`.
- Time 0-600 s (live windows 0-119): **GRACE** phase. Each window flags the samples that exceed the bounds and writes to `alerts.csv`, BUT it also admits them to the buffer. The buffer is progressively polluted with idle data, the median falls towards the idle regime, the thresholds move.
- Time 600 s: informative log line `Grace period ended after 120 live windows: flagged samples will now be EXCLUDED from the reference buffer (strict detection mode).`
- From 600 s on: **STRICT** phase. The thresholds are now consistent with the idle regime. Low expected flag rate (a few % caused by local jitter, not by baseline mismatch). An anomaly that appears now is flagged correctly and its sample does not enter the buffer (no drift attack).

Expected for the test `session_072113_IdleGazebo` (79 windows ≈ 6.6 min): the whole run is inside the grace. No transition observed. Flag rate similar to pure strategy B (~12%). A longer run is needed to see the transition.

### 6.2 Mode A with a broad baseline, test with an injected anomaly, grace=40

Configuration:

```yaml
detector:
  grace_period_windows: 40   # ~3 min, meant for short tests
  exclude_flagged_from_buffer: true
```

Test IdleConAnomaliaCPU (~89 windows, CPU stress injected around windows 40-50):

- Windows 0-39 (**GRACE**): adaptation to the idle regime. The initial CPU stress sample that falls in the last part of the grace is admitted into the buffer, temporarily raising the thresholds.
- Windows 40+ (**STRICT**): thresholds locked. The subsequent CPU stress is flagged and **not** admitted. The peak of `cpu_pct_mean`/`cpu_pct_max` alerts shows up clearly in the ~12 windows of the stress, then drops back when the stress ends.

Expected: total flag rate < 5%, with a **clear concentration** of CPU alerts in the windows where the stress was active. The signature of the anomaly is not absorbed by the drift.

### 6.3 Mode B cold start, grace=0 (historical default)

Configuration:

```yaml
detector:
  k_warmup_windows: 5
  grace_period_windows: 0
  exclude_flagged_from_buffer: true
```

No GRACE phase. Behaviour identical to the Step detector before the grace was introduced. The flag rate of a test in a regime different from the baseline stays high for the whole session (the "IdleGazebo 23%" case of our benchmark).


## 7. Interaction with the drift attack

The drift attack is the problem whereby an adversary (or a persistent, non-catastrophic malfunction) progressively pollutes the reference buffer until its behaviour becomes "normal" from the Step detector's point of view.

### 7.1 Exposure in the three modes

| Mode | Exposure to the drift attack |
|---|---|
| Pure strict (`grace=0`, `exclude=True`) | zero |
| Pure drift (`exclude=False`) | total: any long anomaly is absorbed |
| Hybrid (`grace=N`, `exclude=True`) | limited: an anomaly that enters during the grace can alter the thresholds for the rest of the run; an anomaly that enters after the grace is rejected normally |

### 7.2 The pitfall of the grace

An anomaly that shows up inside the grace period is **worse** than in pure strict mode, because:

1. Its samples are admitted into the buffer.
2. They shift the thresholds towards the anomalous value.
3. After the grace, the Step detector has "polluted" thresholds and may fail to flag a repetition of that anomaly.

This is the cost of adaptability. Two possible mitigations:

- **Short grace**: fewer windows available to be attacked.
- **Baseline that already includes known anomalies**: if the baseline has already seen the anomaly and the thresholds classify it as a normal outlier, the problem is more contained (but then you have to know how to inject them deliberately, which is a data collection cost).

In practice, for an ICRA workshop paper, the grace period is a sensible compromise. For a 24/7 production deployment, the grace period should be used **only after a clean, verified boot**: not after a crash, not after a suspicious state transition.


## 8. Logging and observability

### 8.1 Startup banner

Example:

```
Detector params: k_warmup=5  n_min_samples=20  t_max_seconds=600.0  ring_buffer_capacity=500
exclude_flagged=True  max_violations_per_series=0  grace_period_windows=120
```

The new field `grace_period_windows=N` always appears, even when it is 0. It makes it obvious in the log which policy is active for this run.

### 8.2 GRACE → STRICT transition

At the end of the grace period, the Step detector prints:

```
Grace period ended after 120 live windows: flagged samples will now be EXCLUDED from the reference buffer (strict detection mode).
```

It is emitted only once (handled via `self._last_logged_grace`). Useful for marking on the timeline the point where detection becomes rigorous.

### 8.3 `summary.txt` at the end of the run

The Step detector summary already includes the field `grace_period_windows` in the `Detector params` paragraph at the top of the log and in `summary.txt`. There are no new fields: the summary focuses on outcomes (alarms, dirty, breakdown), not on configuration.


## 9. Tests

The file `tests/detectors/step/test_grace_period.py` covers 12 scenarios, split into four classes:

### 9.1 State machine

- `test_in_warmup_during_first_k_windows`: confirms that the property `in_warmup` is True for k_warmup_windows windows and False afterwards.
- `test_enters_grace_after_warmup`: the WARMUP → GRACE transition happens exactly at the closing of the k-th window.
- `test_leaves_grace_after_grace_windows`: the GRACE → STRICT transition happens exactly at the closing of the (k + grace)-th window.
- `test_zero_grace_disables_feature`: with `grace_period_windows=0` the GRACE phase does not exist: direct WARMUP → STRICT transition.
- `test_effective_exclude_flagged_inverts_during_grace`: checks that the property `effective_exclude_flagged` returns False during GRACE even if `exclude_flagged_from_buffer=True`, and goes back to the configured value afterwards.

### 9.2 Buffer admission

- `test_flagged_sample_admitted_during_grace`: a severe outlier during the grace enters the buffer (the buffer size grows by one).
- `test_flagged_sample_excluded_after_grace`: the same outlier outside the grace does not enter (the buffer size does not change).
- `test_grace_with_exclude_false_is_idempotent`: two detectors with parameters `(grace=5, exclude=False)` and `(grace=0, exclude=False)` give identical results on the same sample stream. The grace has "no effect" when the main flag is already False.

### 9.3 Validation

- `test_negative_grace_rejected`: a negative grace raises `ValueError` in `__init__`.
- `test_zero_grace_accepted`: grace=0 is valid.

### 9.4 YAML loading

- `test_yaml_reads_grace_period`: the parser correctly reads `detector.grace_period_windows: N` from the YAML.
- `test_yaml_defaults_to_zero_when_missing`: a missing key gives the default 0.

**Running them** (from `analysis/`):

```bash
python3 -m pytest tests/detectors/step/test_grace_period.py -v
```

**Coverage of the whole suite**: 122 tests passed (110 pre-existing + 12 new) when the feature was introduced.


## 10. When to use the grace period

### 10.1 Recommended use cases

- **A robot that often changes operating regime** and whose baseline cannot cover them all with narrow thresholds.
- **Paper-oriented experiments** where you want to show that the Step detector adapts to regimes without an external state classifier.
- **Robot boot-up phase**: for the first minutes after start-up, many metrics are transient (MoveIt init, map loading) and flagging every transient would be noise. A grace of 60-120 s lets the initial phase pass, then detection stabilises.

### 10.2 Cases where it should not be used

- **Critical production** with expected anomalies lasting longer than grace_period_windows (for example a memory leak that grows for 20 min; a DoS attack that persists until it is stopped). The grace could swallow the anomaly.
- **Adversarial scenarios** where an attacker is aware of the policy and knows they can act inside the grace.
- **Very narrow baseline that matches the live regime closely** (for example a cleanroom test): the grace is useless, the baseline is already the ground truth.

### 10.3 Safe combinations

| Profile | Recommended config |
|---|---|
| **Lab / paper** | `grace_period_windows: 120`, `exclude_flagged_from_buffer: true` |
| **Conservative production** | `grace_period_windows: 60`, `exclude_flagged_from_buffer: true` |
| **Pure backward compatibility** | `grace_period_windows: 0` (or field omitted) |
| **Pure drift (experimental)** | `grace_period_windows: 0`, `exclude_flagged_from_buffer: false` |


## 11. Known limitations

1. **Global grace, not per series**. All series enter and leave the grace at the same moment. If a series activates late (because it reaches `n_min_samples` only after 5-10 minutes of live run), it sees a shorter grace as far as it is concerned, or does not see it at all if activation happens after the grace. Possible extension: per-series grace anchored to the moment the series activates.
2. **Fixed grace, not adaptive**. The user chooses `N` a priori. Ideally, the grace would end when the thresholds are "stable" (MAD delta between two successive windows < threshold). Possible extension: dynamic stop criterion based on threshold convergence.
3. **No memory between different runs**. Every live run starts again from the baseline and crosses the grace again. If the robot has just been idle for an hour and the Step detector is restarted, it starts from scratch. Possible extension: serialise the buffer at the end of the run and reload it at the next run (feature mentioned in the [Step detector overview](index.md) as "Baseline persistence").
4. **The grace is silent in the CSV**. Alerts during the grace go to `alerts.csv` as usual, **without** a column that distinguishes "flagged in grace" from "flagged in strict". For post-mortem analysis you have to correlate the window_id manually with the configured grace duration (which is in `summary.txt`). Possible extension: a `phase` column in `alerts.csv` with values `warmup | grace | strict`.


## 12. Possible evolutions

### 12.1 Per-series grace (currently global)

Idea: a series that activates at window W has its own grace from W to W+N. Fairer for mixed streams (some series mature from the baseline, others never seen before).

Cost: about 50 lines of code in `process_sample`. Requires a dict `per_series_grace_start` in L1Detector.

### 12.2 Adaptive grace on threshold convergence

Idea: measure the delta between the MAD/σ of the current window and of the previous one. Declare the grace over when the delta falls below a threshold ε for K consecutive windows.

Cost: about 100 lines + new parameters (`ε`, `K`, `max_grace_windows` as a safety cap). Significantly harder to explain and calibrate.

### 12.3 `phase` column in `alerts.csv`

Idea: every alert row knows in which detector phase it was emitted.

Cost: about 10 lines. Adds an analysis dimension useful for the paper ("how many anomalies were detected in grace vs strict?").

### 12.4 Multi-baseline with routing (Strategy C)

It is not an evolution of the grace but an orthogonal alternative. The grace is a "single-baseline adaptive" solution; Strategy C is a "multi-baseline context-aware" solution. They can be combined: each baseline has its own grace.


## 13. FAQ

### Does the grace period apply to every run or is it persistent?

It applies to every run. Every time you start the Step detector, it starts over: warm-up (if cold), then grace, then strict. There is no memory between runs. If you want memory, you need the "baseline persistence" feature, listed as "deferred" in the [Step detector overview](index.md).

### If the run is shorter than the grace period, what happens?

Nothing different: the whole run is in grace, and the flag rate reflects pure strategy B. The GRACE→STRICT transition is never reached. Useful for understanding pure adaptation behaviour.

### If the run is longer than grace + capacity, is the baseline completely forgotten?

Only if `exclude_flagged_from_buffer=false`, or if during strict all samples are clean (which is the common case in a stable regime). In strict mode the buffer grows only with clean samples, which tend to concentrate in the regime that the Step detector considers "normal". The drift continues, but in a more controlled way than during the grace.

### Does the grace interact with the detector phase transition?

The property `phase()` of L1Detector returns WARMUP/ACCUMULATING/DETECTION based on `_windows_closed` and on series readiness. The grace is orthogonal: during WARMUP the grace is never active (the property `in_grace_period` returns False even if `_windows_closed < k_warmup + grace`). This is consistent with the code logic.

### If I set `grace_period_windows` but omit `exclude_flagged_from_buffer`, what happens?

`exclude_flagged_from_buffer` defaults to `True`. So you get the hybrid behaviour: grace for N windows, then strict.

### Can I have a grace during the warm-up?

No, the two phases are mutually exclusive. The warm-up is silent (no alerts) and all samples enter the buffer anyway (without going through the conditional path). The grace assumes that detection is already active: it makes no sense before the warm-up.

### Does the grace work in Mode B (cold start)?

Yes. `complete_baseline()` is not called, so `_windows_closed` starts from 0. WARMUP consumes the first `k_warmup_windows` windows, then GRACE consumes the next `grace_period_windows`, then STRICT. The GRACE→STRICT transition log line is emitted all the same.

### If two different runs use different graces, are their `summary.txt` files directly comparable?

Yes as far as the numbers are concerned (flag rate, alarm breakdown, and so on), which are in any case the outcome of the configuration used. But remember that runs with a different grace have different thresholds in the last part of the observation window, so the absolute numbers are not immediately comparable. Good practice: report the grace period next to the flag rate when you quote numbers in a paper.


## 14. References

- Implementation: `ros2_anomaly/detectors/step/detector.py` (properties `in_grace_period`, `effective_exclude_flagged`; change in `process_sample`).
- Parsing: `ros2_anomaly/detectors/step/config.py` (`DetectorParams.grace_period_windows`).
- Integration: `ros2_anomaly/detectors/step/runner.py` (passing to the constructor, transition log).
- Configuration: `configs/step_detector.yaml` (default value 120 when the feature was introduced; the file now sets 240, see section 5.2).
- Tests: `tests/detectors/step/test_grace_period.py` (12 tests).
- Theoretical context: section 2 of this document and [configuration.md](configuration.md) for the overall picture of the Step detector parameters.
- Empirical benchmark that motivated the feature: a comparison of a broad baseline against a test in a narrow regime, in the earlier work; its results are not part of this repository.
