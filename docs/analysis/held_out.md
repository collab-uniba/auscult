# The held-out side

The code on this page judges the held-out sessions: the sealed sessions, the division test and the sessions with randomly drawn targets. It was checked on development folds standing in for the held-out sessions. The held-out numbers of the paper come from the original code, run on those sessions with everything frozen, and were not computed again with this code ([The archive and the reproduction](archive_and_reproduction.md), and REPRODUCE.md at the root of the repository).

## The held-out sessions (`ros2_anomaly/reproduce/test_boots.py`)

The frozen choices are applied, without anything chosen on them, to the recordings of the sealed sessions and of the division test. Every class enters with its judge; the Step calibrates every entry of the frozen shortlist on all the development sessions with both procedures, checks that the thresholds and the fingerprint of the centres and scales are those of `configs/alarms/step_shortlist.yaml` (it stops otherwise), and judges every recording of the road one window at a time, in the three readings, with the regime changes declared in the recording; the random check is judged in the same way. The outputs are the judgement per recording, the warnings one by one, the per-machine table, the counts per machine and point with the exact Clopper-Pearson interval of the faults caught with the right node and the exact Garwood interval of the false alarms per clean hour, and the areas. The same code runs on a development fold as the road (`--fold K`, calibration on the other four folds), which is how it is checked without any sealed data. The recordings of the road are judged in the order of the run names of the launch (`configs/schema/order_runs.tsv`) when all of them are in that table, so that the sums of the summary are taken in the same order as the published ones; otherwise in the order of the names, and `summary.json` says which. The summary is a separate step that reads the tables back (`summarise`), so its numbers are those of the files; its intervals use the arithmetic of the published summary (`arithmetic="from_level"` in `ros2_anomaly/evaluation/intervals.py`), which differs from the default of the core only in the last digits (at most 2.2e-16 for Clopper-Pearson and 2.8e-14 false alarms per hour for Garwood).

The random check draws standard normal window and node scores on the alive nodes of the first entry, four seeds as four repetitions, with a generator seeded by the root seed 20261126, the seed of the repetition and a seed of the run. For the runs of the work the seed of the run comes from the public table `configs/schema/run_seeds.tsv`, so that the draws are those that gave the numbers of the paper; a run that the table does not have takes the CRC-32 of its name.

```bash
python -m ros2_anomaly.reproduce.test_boots --road ROAD --runs RUNS.json --development BENCH --out OUT [--fold K]
```

## The launch shortlist judged on the held-out sessions (`ros2_anomaly/reproduce/launch_shortlist.py`)

The shortlist of the launch (`configs/alarms/launch_shortlist.yaml`) has eighteen entries, six per fault class: in every class the five detectors with node names with the highest harmonic mean over the machines of the area on the development sessions, and the best detector without node names. Every entry names a configuration of a detector (its model, the hash of its hyperparameters and, for a detector trained on several machines, the pool), an alarm rule and how it was trained: one detector per machine, one on the three machines together, or one on the two robots.

The held-out sessions are the sealed sessions (group S) and the sessions of the division test (group D); no model was fitted and no threshold calibrated on them. The judgement of the shortlist on them is the meter of the launch (`ros2_anomaly/orchestration/launch/meter.py`) with one change: the held-out sessions take the place of the judged fold, and the five development folds take the place of the four calibration folds. The thresholds of every operating point are calibrated on the development sessions only; for a detector trained per fold the file that judges is the one trained on all the folds, for a supervised detector the calibration rows of every fold come from the file trained on all the other folds. Everything else (the four operating points, the rules, the false equivalent episodes, the catch, the delay, the lead of the Slow Drift, the attribution of the culprit) is the meter of the launch as it is.

Two rounds: the official round judges the eighteen entries on the scores of the detectors; the round G2 judges the entries of Step and Broken Correlation on the scores rebased after a regime change (`ros2_anomaly/orchestration/launch/rebased_meter.py`). A run can be left out by name for a sensitivity check (`--exclude`).

Before the judgement the code checks that every entry of the round is in the listing in one form, with all its repetitions, and that the score file that judges every entry, machine and group is trained on all the folds and holds every held-out run that the manifest, the session table and the perimeter expect; after it, that every expected run has its row at every operating point. On the held-out sessions a run row without the attribution of the culprit stops the judgement.

To try the code without any held-out session, `--trial-fold K` judges the development fold K as the held-out group and calibrates on the other four folds: the result must be the outer loop of the meter for that fold, number by number, and the judgement checks it.

```bash
python -m ros2_anomaly.reproduce.launch_shortlist entries --downstream <launch>/downstream/<plan> --out entries.json
python -m ros2_anomaly.reproduce.launch_shortlist listing --entries entries.json --round official --out listing.json
python -m ros2_anomaly.reproduce.launch_shortlist judge --round official --entries entries.json --listing listing.json \
    --assignment configs/launch/fold_assignment.json --attribution --trial-fold 0 --out trial_0
```

## Held-out tables and randomly drawn targets

The tables of the held-out sessions are computed from per-recording judgements already written with the culprit criterion of the paper (`configs/alarms/culprit_rank.yaml`). Those of the paper were written by the original code, which differs on one point of that criterion: for a Slow Drift detector that ranks no node it counted an in-graph saturation as localized by the saturation attributor when the culprit node was among the first five of its ranking, not when the culprit process was ranked first, the criterion of this code since version 1.2.1 of the analysis ([How a detector is judged](judging.md)). `ros2_anomaly/evaluation/held_out_tables.py` gives, per unit and group (the sealed sessions S, the division test D and the two together), the faults caught with the right node at one false episode per hour with the exact Clopper-Pearson interval, the false episodes per clean hour with the exact Garwood interval, the area of the work per machine and its harmonic mean, and the 95% interval of the harmonic mean from 20,000 resamples of the sessions inside every machine (seed 20261126); every entry is compared with the simple detector of its class on the same resamples.

`python -m ros2_anomaly.reproduce.held_out_union tables --runs RUNS --units UNITS --out DIR` writes those tables from the runs of the test road and a list of per-recording judgements; `python -m ros2_anomaly.reproduce.held_out_union compose --inputs DIR --tables DIR --out DIR` writes the table of the held-out sessions as one set, its macros, the held-out sessions per machine, the held-out row of the table of which node and the closed counts of the first-node criterion.

`python -m ros2_anomaly.reproduce.pilot --judgement per_run.csv --out DIR` reads the judgement of the sessions with randomly drawn targets: counts, the preregistered criterion and its verdict, the table of the runs and the macros; `--table pilot_target.tex` counts the which-node row of the randomly drawn targets from the rows of the table.

## The test road

`python -m ros2_anomaly.reproduce.simple_rows --road ROAD --development DEV --out DIR` judges the simple detector of every class (the Mahalanobis distance per node with the plain covariance: moving reference of 24 windows and rule K36 for the Step and the Broken Correlation, the protocol of the launch and rule S for the Slow Drift) on the recordings of the road, with the fixed thresholds learned on every development recording of the row; `--fold k` lets a development fold play the road. The node is right when the culprit process is within the limit of `configs/alarms/culprit_rank.yaml`.

`python -m ros2_anomaly.reproduce.held_out_union catches ...` reads, for the first Step and Broken Correlation entries, the window of every alarm that catches a fault on the road and the place of the culprit process and of the injected node there (the protocol of which node without the session rows), and writes the catches that the held-out row of the table of which node counts. `python -m ros2_anomaly.reproduce.held_out_union inputs ...` writes the inputs of the `tables` and `compose` stages from the outputs of the road: the units of the tables, the measures at k of every unit with a bench file, the catches and false episodes of the entries of the extended opening.

`python -m ros2_anomaly.reproduce.held_out_drift ...` writes the cells of the Theil-Sen slope with the betting outside the development sessions: the tables of the held-out sessions for the betting and the cumulative sum, the measures at k of the betting statistic, the macros and the row of Table VI.

