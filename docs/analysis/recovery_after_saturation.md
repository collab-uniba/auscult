# Recovery after a saturation

A saturation run drives the processor or the memory of the machine to a set limit, holds it for 60 s and releases it. In a saturation block a second saturation follows the first in the same session, after a pause of about 60 s, so the second run could begin with the machine still in the state the first one left. Two checks read whether it does. Both read only descriptive columns of the published aggregates, never a detector score.

## At the start of the run: criterion 8 of the gate

Criterion 8 of the block gate (`robot/admission_gate.py`, see [Admission criteria and guards](admission_and_guards.md)) compares the first six windows of every run with the first six windows of the baseline of its block:

- per window, the sum of `cb_count` over the named nodes (rows whose node name does not start with `unknown_`), and the median of that sum over the six windows;
- the stable nodes, those with `cb_count > 0` in at least half of the six windows.

A run passes when its median is within 30% of the baseline's (`TOLL_CB`) and it holds at least 90% of the stable nodes of the baseline (`QUOTA_NODI`). On a saturation block the first six windows of the second run are the first minute after the first saturation was released.

Recomputed on the deposit, on the 22 saturation sessions (development and held-out, 44 runs), the median falls between 96% and 112% of the baseline and every stable node of the baseline is present in every run. The highest value, 112%, is a run of the TIAGo after a memory saturation, and it comes entirely from six person-perception nodes (`/hri_person_manager`, `/hri_face_identification`, `/hri_face_body_matcher`, `/hri_engagement_listener`, `/hri_listener`, `/emotion_hri_listener`), whose callbacks move together: without them the same run is at 100%. On the other 171 runs of the deposit the criterion gives 98% to 125%; the top is a correlation run of the TIAGo, where the same nodes account for most of the excess and the run is at 107% without them.

## Before the onset

The second check reads the minute that matters for the label, the one just before the onset, against the first fifteen minutes of the baseline.

- **Windows before the onset**: with `k = (start_ns - t0_ns) // 10 s`, where `start_ns` comes from `anomaly_log.json` and `t0_ns` from `session_info.json`, the windows `k-6` to `k-1`, never the first window of the recording.
- **Reference**: the `00_baseline` of the same block, its first fifteen minutes without the first and the last window of the recording, that is the windows from the first plus one to the first plus 89.
- **Quantities**: callbacks per window per named node (`cb_count`, summed over the rows of a node in a window); processor (`cpu_pct_mean`) and resident memory (`rss_mb_mean`) per process, keyed by `pid`, since they are process columns; for the machine, `global_cpu_pct` and `global_ram_avail_mb`, as the median over the rows of a window.
- **Ratio**: per node or process, the mean over the six windows before the onset divided by the mean over the reference, empty cells left out. A node or process enters when it has values in at least four of the six windows and in at least half of the reference windows, and when its reference mean is at least 10 callbacks per window (callbacks) or 1.0 (processor); resident memory always enters.
- **Per run**: the ratio of the totals (the sum over the nodes or processes that enter), the median, the 5th and 95th percentiles and the extremes of the per-node ratios, with the names.
- **Flags**: a node or process with a callback or processor ratio below 0.5 or above 2, or a memory ratio below 0.9 or above 1.1; a run with a ratio of the totals outside 0.9 to 1.1.
- **After a saturation**: a run whose previous recording in the same block is of type `saturate_*`, kept or not. In the deposit these are the second runs of the 22 saturation blocks, all of them saturations themselves.

## What it finds

On the 21 kept runs that follow a saturation, the totals before the onset are 98% to 112% of the baseline for callbacks, 97% to 106% for the processor and 98% to 101% for resident memory. On the 180 other kept runs with an onset they are 98% to 121%, 97% to 110% and 100% to 104%. Callbacks and processor after a saturation stay within the spread of the other runs.

- **Callbacks**: the excess again comes from the six person-perception nodes of the TIAGo, at 2.2 and 3.5 times their baseline in two runs after a memory saturation, and at up to 6.0 times in seven runs that follow no saturation, one of them a run before any saturation in its block. Without those nodes, the callbacks after a saturation total 98% to 100%, and every other node lies between 93% and 102% of its baseline.
- **Memory in simulation**: in the three kept runs of the simulation that follow a memory saturation, the process of the arm controllers holds 6% less resident memory than in the baseline and the process of `/move_group` 3% less, with no change in their callbacks or processor. Every process of the other simulation runs stays at 99.8% of its baseline or above. This is the one trace of a saturation the check finds: memory reclaimed from the processes during the saturation and not yet touched again.
- **Memory on the TIAGo**: available memory before the onset is 92% to 97% of the baseline after a saturation, and 89% to 98% in the second run of the TIAGo sessions that hold no saturation, so it follows the time spent in the session rather than the saturation. The same holds for the process that hosts `/controller_server`: its resident memory before the onset is 11% to 16% above the baseline after a saturation, and a median 13% above it (up to 22%) in the second run of the TIAGo sessions without one.

The runs that the analysis does not keep are listed with the others. One of them, a busy loop on the TIAGo Pro, has 35% of its baseline callbacks and 40% of its baseline processor in the minute before the onset; it follows no saturation.

## Running it

    python scripts/recovery_after_saturation.py <unpacked deposit> <output folder>

The deposit needs only the three `_data` archives; `aggregated_000.csv`, `session_info.json`, `anomaly_log.json` and `index.tsv` of each run, with `runs.tsv` and `blocks.tsv` at the root, are enough. The script writes `gate_recount.csv` (criterion 8 for every run), `per_run.csv` (one line per run with an onset) and `per_node.csv` (one line per node or process and run that enters a ratio).
