# Common setup of the detectors

This page gives the details of the setup that the detectors of the paper share: which candidates each fault class judges, how the reference of a detector is built, which columns the detectors read and why, how the per-node scale and the gate of the Step work, and how the betting of the Slow Drift raises its alarm. The code of the alarm methods is described in [Alarm methods](alarm_methods.md), and the measurements behind the choice of the columns in [The columns](columns.md).

## Candidates per class

The benchmark holds 117 candidate detectors, 18 of them node-agnostic: they see rows without node names. A candidate is a published method with a declared configuration. A method that scores nodes gives two candidates, which score a window by its highest node (max) or by the mean of its five highest nodes (top-5). The public name and the role of every candidate are in `configs/schema/public_names.tsv`, where 117 models carry the note `candidate`.

Most candidates are judged on all three classes, but not all of them:

- the two detectors built for the Broken Correlation, the topic-graph relations (`topic_graph_relations`) and the learned column pairs (`learned_column_pairs`), are judged on that class only;
- the two candidates of the small transformer, a univariate probabilistic forecaster (`transformer_small_forecaster_max` and `transformer_small_forecaster_top5`), are judged on the Step and the Broken Correlation, not on the Slow Drift.

So the Broken Correlation has 117 candidates, the Step 115 and the Slow Drift 113. Of the 115 candidates of the Step, 60 are fitted on the run, 46 on the training sessions and 9 on labels.

## The reference

Every detector learns normal behavior from a reference R, a set of windows that the recording protocol declares clean. No detector labels R, and R shares no window with the windows judged.

### The sliding reference window

A Step or Broken Correlation detector fitted on the run uses a sliding reference window. The judged windows of a recording are cut into blocks of 12 windows (two minutes), and the model is fitted again for every block on the 24 windows (four minutes) that end 12 windows before the block begins. The first 24 windows of the recording, its first four minutes, are never judged: they are the reference of the first judged block, windows 24 to 35, for which the rule would reach before the start of the recording, and by the rule they are also the reference of the second block, windows 36 to 47. From window 36 on, R is a four-minute stretch that closed two to four minutes before the window judged; for windows 24 to 35 it closed zero to two minutes before.

The sliding reference removes the distance from the start of the recording as a cue. It reads no label, so it also slides over a fault: a fault window enters R in the block that begins more than 12 windows after it, that is, two to four minutes after the onset. The model itself is not changed: the code that fits it on the fixed reference runs unchanged and only receives another reference for every block (`ros2_anomaly/alarms/moving_reference.py`, constants `REFERENCE_ROWS = 24` and `REFIT_ROWS = 12`).

The two relation detectors of the Broken Correlation, the topic-graph relations and the learned column pairs, are fitted on the clean windows of the training sessions, not on the run, but they are judged on the same windows as the detectors with the sliding reference, from window 24 on. Each takes the level of its residuals from the recent past of the same recording: the topic-graph relations from windows w - 36 to w - 13 for window w, the learned column pairs from windows t - 48 to t - 25 ([Alarm methods](alarm_methods.md)).

### The fixed reference window

The other detectors use a fixed reference window, the first 60% of the clean stretch before the fault: of the n windows before the onset, the first `ceil(0.6 n)`. They fall into three groups:

- the Slow Drift detectors;
- the detectors with weights or statistics fitted on other sessions, that is, fitted on the training sessions or on labels;
- the few detectors fitted on the run that cannot be refitted block by block. Of the 68 models of the Step table fitted on the recording they judge, 52 are refitted with the sliding reference and 16 are not, and `configs/alarms/step_moving_reference.yaml` gives the reason for each: the six detectors on name-free rows (isolation forest, LOF, one-class SVM, Mahalanobis distance, PCA and the robust z-score), whose representation is also fitted on the head of the reference; five variants of the scan statistic, which take a parameter from the training pool of each fold; and five configurations of a rank-based detector, whose window score depends on how many windows the recording has.

We assume that a healthy node behaves in the windows judged as in R, and that at most one injected degradation is active at a time, as the injections guarantee. We do not assume that consecutive windows are independent.

## The columns the detectors read

A row has 26 per-node and per-process columns, 14 from the trace and 12 from the operating system ([The columns](columns.md); the collector documentation gives the meaning of each). The detectors read those columns, and the machine columns only where the question concerns the machine.

The Step and Broken Correlation detectors read thirteen columns: `cb_count`, `cb_mean_us`, `cb_std_us`, `cb_max_us`, `cb_p95_us`, `cb_p99_us`, `pub_count`, `cpu_pct_mean`, `cpu_pct_max`, `rss_mb_mean`, `num_threads_mean`, `vol_ctx_per_s` and `invol_ctx_per_s`. Next to them they read six ratios, computed row by row when the datasets are built (`RATIOS` in `ros2_anomaly/data/build_dataset.py`):

| ratio | numerator | denominator |
|---|---|---|
| `r_p95_mean` | `cb_p95_us`, 95th percentile of callback duration | `cb_mean_us`, mean callback duration |
| `r_std_mean` | `cb_std_us`, standard deviation of callback duration | `cb_mean_us` |
| `r_max_p95` | `cb_max_us`, longest callback | `cb_p95_us` |
| `r_pub_cb` | `pub_count`, publications | `cb_count`, callbacks |
| `r_cpu_cb` | `cpu_pct_mean`, processor use | `cb_count` |
| `r_ictx_vctx` | `invol_ctx_per_s`, involuntary context switches | `vol_ctx_per_s`, voluntary context switches |

A zero denominator leaves the ratio empty, not zero. The column set of each detector, and the wider sets compared with it, are in `ros2_anomaly/detectors/broken_correlation/column_sets.py`; the thirteen columns are the set `v1_launch`, S0.

Other detectors read other columns:

- The node-agnostic detectors and the learned column pairs read twenty-three columns: every per-node and per-process column except the two disk rates (`io_read_kbs`, `io_write_kbs`) and the callback share (`cb_cpu_share`). The name-free representation of the node-agnostic detectors also carries the six ratios, which are computed from those columns.
- The learned column pairs also pair node columns with five machine totals: `global_cpu_pct`, `global_ram_pct`, `global_ram_avail_mb`, `load_avg_1m` and `load_avg_5m`. The saturation detectors read the machine columns as well.
- The topic-graph relations read the eight columns their relations need: `take_count`, `pub_count`, `cb_count`, `cpu_pct_mean`, `num_threads_mean`, `cb_mean_us`, `cb_p95_us` and `take_lat_p95_us`.

`io_read_kbs` and `cb_cpu_share` are dropped when the datasets are built, as are the processor frequency and the four GPU columns of the machine, so no detector can read them. A process column is the same for every node of a process; the datasets keep it only on the row of the node that owns the process. A detector that reads a process column cannot name an entity smaller than the process.

## Why thirteen columns

### When a series shows a fault

A series shows a fault when three conditions hold together. They were fixed before any series was examined, and they are computed on every development fault run for the faulty node and the other nodes of its process (`response` in `ros2_anomaly/reproduce/columns.py`):

- the median of the fault windows lies at least three reference scales from the median of R, in either direction; the scale is 1.4826 times the median absolute deviation of R, or 1.2533 times the mean absolute deviation when the median absolute deviation is zero;
- the area under the ROC curve between the fault windows and the judged clean windows is at least 0.9 or at most 0.1, that is, Cliff's delta between them is at least 0.8 in absolute value, since Cliff's delta is twice the area minus one;
- at least half of the fault windows lie strictly outside a band of 1.5 median absolute deviations around the median of R, the band of the Step detector.

R is the fixed reference of the run, and the judged clean windows are the clean windows after it. The series needs at least one fault window and five windows in R and in the judged clean windows.

By this criterion, on the development sessions, no fault shows only in a column outside the thirteen, and eleven of the 28 broken-correlation runs show only in the six ratios, which is why the ratios are added ([The columns](columns.md) gives the counts and the command).

### The columns left out

Of the twenty-six columns, thirteen are read and thirteen are left out. Two of those, the disk read rate and the callback share, are dropped when the datasets are built. The other eleven are measured, on the development sessions only:

- the disk write rate, `io_write_kbs`, is zero on the planted nodes in every clean window of a run, in R and in the judged clean windows, and nonzero inside the fault in all 64 runs that target a planted node. A detector reading it would read the instrument of the injection, not the node, so no column set holds it;
- four columns repeat a column of the set: the largest resident memory `rss_mb_max` repeats the mean `rss_mb_mean` (median Spearman correlation within a node 0.96 to 1.00 over the three machines), the take count `take_count` repeats the callback count `cb_count` (0.98 to 1.00), the virtual memory `vms_mb_mean` repeats the thread count `num_threads_mean` (1.00), and the callback busy time `cb_cpu_time_us` is the callback count times the mean callback duration within 1% in 99.95 to 100% of the rows;
- one is almost always zero: the major page faults, `majflt_per_s`, are zero in 99.98 to 100% of the rows of 25 clean prologues per machine, the clean stretches before the fault of 25 runs;
- the other five, the shortest callback `cb_min_us`, the minor page faults `minflt_per_s` and the three take latencies, are covered by the criterion above: no development fault shows only in them.

### False alarms of a wider set

A wider set also costs false alarms. On every fault run the band of the Step detector is fitted on R for every series with at least 20 values there, and the series outside the band are counted in every judged clean window. Against the thirteen columns with the six ratios, the number of series outside the band per judged clean window, median over the runs, grows by 31, 27 and 24% with twenty columns and by 51, 45 and 41% with all twenty-three (simulation, TIAGo, TIAGo Pro). The twenty columns add to the thirteen the two page faults, virtual memory, the take count and the three take latencies; the twenty-three add the shortest callback, the callback busy time and the largest resident memory.

Nor does a wider set find more faults. The detectors of the shortlists whose column set is a free choice, the Mahalanobis distance per node in the Step, the gradient-boosted trees, the dense autoencoder and the PCA of the window vector in the Broken Correlation, and the Mahalanobis baseline in both classes, are judged again with each of the four wider sets, of 15, 16, 20 and 23 columns. Of the 24 comparisons of the nested area with the thirteen columns, 22 have an interval that contains zero and 2 lie below it; none lies above. The interval resamples the sessions with replacement inside every machine, 20,000 times with seed 20261126. The table is `tab:columnsets-k1` of the supplementary material, and `REPRODUCE.md` (The comparison of the column sets) gives the commands.

## Gated thresholds

A Step detector fitted on the run can pass its node scores through two filters before the alarm, a scale for each node and a gate; thresholds set with them are called gated. The code is `ros2_anomaly/alarms/gate_and_scale.py`, with its values in `configs/alarms/step_method.yaml`.

### The per-node scale

A busy node swings more than a quiet one even when healthy, so the highest raw score would often belong to the same noisy node. On the clean windows of the training sessions of the same machine, every node gets a centre, the median of its scores, and a scale, the 0.99 quantile of its scores minus that median, and its score is read as `(score - centre) / scale`. A node seen on fewer than 120 clean windows, never seen, or constant there, takes the centre and the scale of the typical node, the medians over the nodes seen enough; every scale is at least a tenth of the scale of the typical node. A trailing random identifier in a node name is replaced by `#`, so that nodes that change name at every start share their statistics. The window then takes the highest scaled node score, or the mean of the five highest, as the detector aggregates its nodes. In training, the clean windows of each fold are scaled with the statistics of the other training folds.

### The gate

A fault on one node does not move ten nodes, while a change of the whole stack, such as a component that restarts, does. A node jumps at a window when its score is above `median + 4 * max(max - median, |median| / 2)` of its own last 24 finite scores in the recording (at least six of them): more than four times the distance from that median to their maximum, or to half the median when that is larger. When ten or more nodes jump at the same window, the window is a change of regime and not a fault: the channel is suspended and its value does not count.

The suspension ends when at least six windows have passed since the last such window and the last six values are back below their level before the change (the median of the last 24 values that were not high, plus five robust deviations). If after 36 windows the value has not come back, the new level is accepted and subtracted from then on. A recording opens at most two suspensions.

While the channel is suspended, the gate raises a warning of a change of regime wherever the alarm rule on the value that is not suspended would raise an alarm. A warning on a clean window counts as a false alarm unless the re-baselining rule confirms the change: unless its suspension opens within six windows, before or after, of the change of regime that the rule finds in the recording. The rule (`ros2_anomaly/alarms/regime_change.py`) marks the first window from which, for 30 windows in a row, the callback count or the publication count of a node stays outside a third to three times its median on the first 24 windows of the recording, for the counts whose median is at least 10. So the gate cannot hide errors for free. The tables also give the readings in which a warning never counts and in which it always counts.

### Where gated thresholds apply

The thresholds at the four rates are calibrated on the clean windows of the training sessions passed through the same chain, under the alarm rule of the entry. Gated thresholds apply to the Step entries fitted on the run with the sliding reference. They replace the calibrated thresholds of an entry only if, on the development sessions, they lose no step fault that the calibrated thresholds detect with the right node at one false alarm per hour. For a detector that reads no node names the gate works on the detector score, without the scale; with the Page cumulative sum and the scale, the method falls back to the calibrated thresholds.

## Betting

The time to exhaustion raises its alarm by testing by betting, a form of sequential testing, instead of a threshold on each window. The code is `ros2_anomaly/alarms/betting.py`, with its values in `configs/alarms/drift_betting.yaml`.

### Blocks and capitals

The score of the time to exhaustion at a window comes from slopes over the 18 windows that end there, three minutes (`L_TS = 18` in `ros2_anomaly/bench/s_S4_machine.py`). A block is those 18 windows. Each window score becomes a conformal p-value against the n clean scores of the training sessions of the same machine, `p = (1 + #{clean scores >= s}) / (n + 1)`, ties counted against the window.

A capital bets once every 18 windows, so that its successive bets share no data. A block can start at any of its 18 windows, so the series is split into 18 phases, the index of the window modulo 18, and every phase keeps its own capitals. Every phase holds one capital for each of six boldnesses k, 0.15, 0.25, 0.40, 0.50, 0.70 and 0.80, and the bet of k on a p-value p multiplies the capital by `k * p^(k - 1)`, after a capital below one is brought back to one. That makes 18 times 6, 108 capitals. Since some block closes at every window, their mean moves at every window.

The alarm rings when the mean capital reaches `360 / (r L)`, where 360 is the number of windows in an hour, r the false alarms allowed per hour and L = 18 the block length: 120, 60, 20 and 3.3 at a sixth, a third, one and six false alarms per hour. After an alarm every capital of that threshold starts again from one. A machine bets only when its clean training windows come from at least three sessions and number at least 32.

Every Slow Drift candidate with a score per window also tries the betting as one more alarm rule, with the same constants, L = 18 included. The Step and Broken Correlation candidates do not: the betting accumulates evidence over three minutes, for a growth too slow to show in a window, not for a short jump.

### The starting capital

A recording that started with every capital at one would look quieter in its first minutes than a monitor that has been running. Each recording therefore starts from capitals reached on the clean windows of other sessions, a head start in control-chart terms. On the clean training windows of the machine the betting runs as one stream: the recordings in an order drawn with a fixed seed per machine, each with p-values against the clean scores of the other sessions. It runs twice over the stream and, in the second pass, saves its capitals every 25 windows and at the end of every recording. A judged recording starts from one of those states, chosen with the CRC-32 of its first finite score and of a seed; the seeds 0, 1, 2 and 3 count as four repetitions, averaged before the area.

### The bound and the realised false alarms

Each capital is an e-CUSUM. If the p-values of clean blocks were independent and uniform, the threshold `c = 360 / (r L)` would keep the mean time between two false alarms at least `L (c - 1)` windows, so the expected false alarms per clean hour at most `360 / (L (c - 1))`: 0.17, 0.34, 1.05 and 8.57 at the four rates. The starting capital adds to that bound its mean `A0` divided by `c - 1` expected false alarms per recording; at the rate of one, the starting states that the development runs actually take add 0.59 per clean hour.

The p-values are neither independent nor uniform: blocks that close at consecutive windows share 17 of their 18 windows, and the p-values come from a fixed set of other sessions. The threshold is therefore a choice checked on the data. On the 21.9 clean development hours, the betting of the time to exhaustion raises 0.05, 0.08, 0.18 and 1.22 false alarms per hour at a sixth, a third, one and six, below the rate set at every point and on every machine. These hours are too few to check the two strictest rates. `rate_table`, `theoretical_bound_table` and `start_term_table` in `ros2_anomaly/reproduce/drift_betting.py` compute these numbers ([Alarm methods](alarm_methods.md), Bounds of the betting).
