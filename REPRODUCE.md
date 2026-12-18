# Reproducing the paper

This file maps every number, table and figure of the paper "Runtime Monitoring of Gray Failures in ROS 2-Based Robotic Systems" to where it comes from: for a number that this release computes, the code, the command, its input and the expected output; for one that it does not compute, its provenance ([What can be computed again, and from what](#what-can-be-computed-again-and-from-what)). The numbers of the paper are written in its sources as LaTeX macros: this file lists the 154 that the paper prints, each with its provenance, and the numbers written directly in the text are in [Numbers of the text that are not macros](#numbers-of-the-text-that-are-not-macros). [`supplement/README.md`](supplement/README.md) says which tables and numbers of the supplementary material the code writes. The comparison of the column sets writes 368 `\kcc` macros and the table `tab:columnsets-k1` of the supplementary material, which prints some of those macros ([The comparison of the column sets](#the-comparison-of-the-column-sets)).

All commands run in the environment of the analysis ([`analysis/README.md`](analysis/README.md#install)), from any working folder. `DEPOSIT`, `OUT` and the other names in capitals are folders you choose. Paths of code and configuration written in code font, such as `configs/alarms/` or `reproduce/step.py`, are relative to `analysis/`, and `reproduce/...` stands for `analysis/ros2_anomaly/reproduce/...`.

## Words used below

The paper and this file use the same words; where the code uses another identifier, it is given in parentheses. The Italian identifiers that the code keeps from the recordings are listed, with their meaning, in [Identifiers kept from the recordings](docs/identifiers.md).

- **Session** (`boot` in the code and in the tables of the deposit): the period from the startup of the operating system of a machine to its shutdown, the unit of the folds. Its recording is a **block**: a 15-minute clean baseline followed by its **runs**, each with one injected fault, a **fault-free run** (`sham`), timed like a fault run with nothing injected, or none (a two-hour clean recording, `long_clean`).
- **Planted node** (`dummy node` or `degrading_node` in the code): the C++ node of ours added to the ROS 2 application, which carries the faults that need code inside a node.
- **Development sessions**: the sessions on which the models were fitted, the thresholds calibrated and the shortlists ranked, split into five folds by session. **Held-out sessions**: the 20 sessions whose telemetry was kept out of every fit and calibration (the schedule of their runs entered only the median wait that sets the end of the fixed reference window of the two-hour clean recordings, `configs/launch/long_clean_prologue.json`); the paper reports their judgement made with everything frozen; in the code they are the sealed sessions and the sessions of the division test, which checks the split (`test_boots`, `closed`, `sealed`). **Randomly drawn targets** (`pilot`): the seven sessions of the TIAGo whose fault targets were drawn at random among nodes never injected before. Held-out sessions and randomly drawn targets together are the sessions **outside development**.
- **Launch**: the run of every candidate on every fold of the development sessions that wrote the scores, about twelve days on two GPUs; its plan, datasets and registries are described in `configs/launch/`. A **lane** is a family of candidates that the worker of the launch runs together; the **bench** is the set of scripts that score a candidate on a dataset, and the **bench file** of a configuration holds its scores in the form the judge reads.
- **Fixed reference window** (the first reference protocol, `P0`): the reference of the launch, the first 60% of the clean wait of a run. **Sliding reference window** (the moving reference, `moving24`): the model fitted again every two minutes on the four minutes that end two minutes before the windows it scores ([Alarm methods](docs/analysis/alarm_methods.md)).
- **Calibrated thresholds** (`fixed_thresholds`): the thresholds set on the clean windows of the training sessions for a wanted rate of false alarms; **gated thresholds** (`gate_and_scale`): the per-node scale and the gate of the Step.
- **Unit**: a configuration with an alarm rule (`S` one of one, `K23` two of three, `K36` three of six, `CU` Page's cumulative sum); an **entry** is a unit in a shortlist.
- **Test road** (`test_road`): the runs of the held-out sessions in the format of the bench files (`reproduce/test_road.py`); the **opening** and the **extended opening** are names the code gives to runs of frozen choices on them. The **rebased round** is the judgement of the scores of the launch again after the rebasing that follows a regime change (`orchestration/launch/rebased_meter.py`).
- **Roles of the perimeter** (`configs/launch/boot_perimeter.json`, printed by `python -m ros2_anomaly.orchestration.launch.perimeter state`): `development`; `sealed` and `division_test`, the two groups of the held-out sessions; `pilot`, the randomly drawn targets; `reserved`, three sessions of the TIAGo (blocks 173 to 175) kept out of the launch and of every number of the paper; `outside_launch`, blocks recorded before the second pass of the campaign or otherwise left out of the launch datasets; `never_in_paper`, two blocks of the TIAGo Pro never used in training, validation or the paper. `L1`, `L2` and `L3`, in older modules and command names, are the Step, the Broken Correlation and the Slow Drift.
- **Ported code**: the code of this repository, a port of the code that ran the launch, checked bit for bit against it on the development data. **Original code**: the code that ran the launch and the held-out runs, of which `analysis/frozen/` holds the parts that only the held-out runs used.

## Where each number comes from

There are four provenances, and every row below says which one applies.

- **Ported code.** The numbers on the development sessions (57 macros, Table V, the development row of Table VII and the numbers of the text listed below) are computed by the code of this repository. This code is a port of the code that produced the published numbers. Every ported piece was checked on the development data against the original code, both run on the same inputs, from the launch datasets built from the deposit to the tables and macros: the outputs are the same bit for bit (on the GPU: the same bits wherever two runs of the original code agree with each other, otherwise the same shapes and missing values with a deviation at most four times the one between those two runs). Four macros are counts of the configuration, and five are counted from the deposit ([Table III and the dataset counts](#table-iii-and-the-dataset-counts-from-the-deposit), [Counts of runs from the deposit](#counts-of-runs-from-the-deposit)).
- **Original code (held-out).** The numbers on the held-out sessions and on the randomly drawn targets (84 macros, Table VI, the held-out and random-target rows of Table VII) come from the original code, run on those sessions with everything frozen. The two pieces of that code that only these runs used are in [`analysis/frozen/`](analysis/frozen/README.md), with private locations replaced by placeholders and the logic unchanged, to be read and not run. The rest is the code this repository ports. **The held-out numbers were not computed again with the code of this repository.** Its held-out side (the judges of the test road, the held-out tables, the union of the held-out sessions, the Theil-Sen cells, the reader of the randomly drawn targets) was checked on development folds standing in for the held-out sessions, never on the held-out sessions themselves. A control run on the held-out sessions was planned and not done. Since version 1.0.3 the judgement of this repository differs from that of the original code in the criterion of the saturation attributor, whose answer the original code counted right with the culprit node among the first five ([Notes on the paper](#notes-on-the-paper)).
- **Analyses of the authors (development).** Four macros of the development sessions come from analyses that the authors ran on development outputs with scripts that this release does not hold: `\kpaaTreTailCorrFourInTailOne` and `\kpaaTreTailCorrFiveInTailOne`, `\aseiLeadCpuTiago` and `\sdoDevBetDelayOnsetRho`. [Notes on the paper](#notes-on-the-paper) defines each of them on outputs of this repository; they were not computed again with its code. So is one number of the supplementary material that the code does not write, the nested area of the Mahalanobis baseline of the Broken Correlation with nothing from the judged fold (`\kpaaFiveNestCorrFloor`, 44.8), defined in the same notes. So are the numbers of Section VIII on the process columns of two nodes of the TIAGo, which are not macros ([Numbers of the text that are not macros](#numbers-of-the-text-that-are-not-macros)).
- **Paper source.** Tables I, II, III and IV are written in the paper; the files they are checked against, and for Table III the command that computes it from the deposit, are named below.

### Bit for bit, and on which machine

Every check bit for bit in this file, from the port against the original code to the parity of this release and the path from the deposit, was run on the machine that computed the published numbers: an AMD EPYC 9555, Linux, the environment of `requirements-lock.txt`. There numpy 1.26.4 dispatches its AVX-512 code paths (up to `AVX512_ICL`) and its OpenBLAS selects the AVX-512 kernels `Cooperlake` (`SkylakeX` gives the same bits). Both depend on the processor: on most x86 processors without AVX-512, such as many runners of GitHub, numpy dispatches its AVX2 code (the partial sums of its reductions in another order, another sort behind `argsort`) and OpenBLAS its `Haswell` or `Zen` kernels, and floating-point results can differ in their last units. The regression tests of the suite are therefore bit for bit on a machine with the reference dispatch and kernels and within a stated tolerance elsewhere (`analysis/tests/README.md`); the arrays of the learned column pairs, for example, then differ by at most about 3e-6 of the largest value of each array. Whether such differences change a cell the paper prints, on the path from the deposit or in the stages, was not checked on other processors: there, compare the printed values, not the bytes of the intermediate files. `python -c "import numpy; numpy.show_runtime()"` says which SIMD targets numpy dispatches and `python -c "import threadpoolctl; print(threadpoolctl.threadpool_info())"` which OpenBLAS kernels are in use; `pytest` prints whether the suite takes this machine for a reference one.

## What you need

- This repository at the tag `v1.0.4`, with the analysis installed as in [`analysis/README.md`](analysis/README.md#install); PyTorch for the processor is enough for everything below that does not name a GPU.
- The data deposit on Zenodo, DOI [10.5281/zenodo.25203650](https://doi.org/10.5281/zenodo.25203650), version 2.0.0: `README.md`, `blocks.tsv`, `runs.tsv`, `MANIFEST.sha256`, `attribution_source_map.json`, `remapping.json`, `nodes_without_rows.tsv`, the three `auscult_<machine>_data.zip`, `auscult_graphs.zip`, `auscult_instrument_cost.zip` and `auscult_tiago_pro_long_sessions.zip`. The traces of the startup sessions (`auscult_<machine>_creation_session_traces.zip`; the paper calls the creation session the startup trace) are not needed. The raw CTF traces of the runs are not in the deposit; they are available from the authors on request. The files of the deposit are restricted until the paper is accepted, while the record and its metadata are public: reviewers obtain access through the access link provided with the submission, or on request to the corresponding author. Until then every command of this file that reads the deposit needs that access ([What can be computed again, and from what](#what-can-be-computed-again-and-from-what)). The files needed here take about 280 MB to download and about 1.3 GB once the development sessions are unpacked; all the archives of the deposit take 5.1 GB, and unpacking all of them takes about 27 GB, 25 GB of which are the traces of the startup sessions.
- Only the development sessions: the launch datasets are those of the development sessions, and the integrity check of the datasets accepts nothing else. From the folder with the downloaded files, written `DOWNLOAD`, this unpacks their blocks into a new folder `DEPOSIT` and checks every file against the manifest (2,768 files; `sha256sum` prints nothing when none differs). It never unpacks a held-out session or a session with randomly drawn targets.

```bash
mkdir DEPOSIT && cd DEPOSIT
cp DOWNLOAD/{README.md,blocks.tsv,runs.tsv,MANIFEST.sha256,attribution_source_map.json,remapping.json,nodes_without_rows.tsv} .
for m in tiago tiago_pro simulation; do
    unzip -q DOWNLOAD/auscult_${m}_data.zip $(awk -F'\t' -v m=$m 'NR > 1 && $1 == m && $6 == "development" {print $4 "/*"}' blocks.tsv)
done
unzip -q DOWNLOAD/auscult_graphs.zip $(awk -F'\t' 'NR > 1 && $6 == "development" {print "graphs/" $4 "/*"}' blocks.tsv)
unzip -q DOWNLOAD/auscult_instrument_cost.zip
unzip -q DOWNLOAD/auscult_tiago_pro_long_sessions.zip
sha256sum -c --quiet --ignore-missing MANIFEST.sha256
cd ..
```

- For the bench stage, two GPUs and about twelve days. The model scores of the launch are not published: the deposit holds the data and `configs/` holds the frozen choices (shortlists, alarm rules, thresholds, seeds), so the scores are computed again from the data.

## What can be computed again, and from what

| from | what | how long |
|---|---|---|
| this repository alone, without the deposit | the four counts of the configuration (family `config_count`, the held-out sessions per machine), the 117 candidate detectors of the model catalogue, and the settings of the paper that the configuration holds ([Numbers of the text that are not macros](#numbers-of-the-text-that-are-not-macros)) | seconds |
| the deposit alone, on the processor | Table III and the dataset counts of the text, with the counts of runs of [Counts of runs from the deposit](#counts-of-runs-from-the-deposit); the launch datasets of the development sessions and their check against those of the launch; the cost of the instrument, the held-out sessions per machine; the rows of Table V of the Mahalanobis baseline of the three classes, of the first Step entry and of the first Slow Drift entry, every cell, with the means over the seeds unrounded ([From the deposit to the rows of Table V](#from-the-deposit-to-the-rows-of-table-v)); from the same bench files, the threshold stability of that Step entry and of the Mahalanobis baseline ([Threshold stability on the development sessions](#threshold-stability-on-the-development-sessions)) | about 40 minutes with the commands as written, about 15 minutes with the four score commands of a machine in parallel, on the 64-core reference machine; not measured on a smaller machine |
| the deposit and the launch, on two GPUs | every other number of the development sessions: the scores of every candidate on every fold (the bench stage), then the stages below, whose commands read those scores and the outputs of the earlier stages | about twelve days for the launch; the stages after it take hours on the processor |
| not computed again | the numbers outside development (held-out sessions, randomly drawn targets): they come from the original code, run with everything frozen, and its two pieces in `analysis/frozen/` are to be read, not run; on the held-out sessions that code counted the saturations localized by the saturation attributor with an earlier criterion ([Notes on the paper](#notes-on-the-paper)) | |
| not computed by this release | four macros of the development sessions and one number of the supplementary material, from analyses of the authors whose scripts this release does not hold ([Where each number comes from](#where-each-number-comes-from)); what the corrected process columns of two nodes of the TIAGo change, another analysis of the authors; the shares of callback occurrences that the binding resolves, 83%, 95% and 99%, measured by the authors on the decoded sessions, whose per-session record the deposit does not hold ([Numbers of the text that are not macros](#numbers-of-the-text-that-are-not-macros)) | |

Until the paper is accepted, the files of the deposit are restricted ([What you need](#what-you-need)): from public material alone only the first row of this table can be checked, and every other row that reads the deposit needs the access given to reviewers.

The commands of the stages after the bench read outputs that only the launch writes: per-recording judgements of every candidate, the bench files of every configuration, the shortlists of the stages and their checks. The functions that build them from the scores are named in each row of the stages table.

### The path on two GPUs: what this release gives and what it does not

The launch was run by the original code, not by this repository, and the GPU path below has not been run from this repository: what was checked is the port, stage by stage, against outputs of the original code on the development data ([Where each number comes from](#where-each-number-comes-from)). A reader with two GPUs and the deposit can follow it as far as this list says, and no further without writing code.

- **The launch datasets** are built as in [From the deposit to the rows of Table V](#from-the-deposit-to-the-rows-of-table-v), step 1, for the three machines; the launch also used `two_robots` (`--machines tiago,tiago_pro`) and `all_three` (`--machines tiago,tiago_pro,simulation --with-simulation-blocks`). Only the three per machine have a published fingerprint (`configs/launch/deposit_datasets.json`); the two pooled ones were not rebuilt from the deposit and checked.
- **The launch program** is `python -m ros2_anomaly.orchestration.launch.plan`, with the subcommands `check`, `plan`, `run`, `downstream`, `state`, `wave`, `gate` and `thin` and the GPU flags that `--help` lists (`--gpu0-max`, `--gpu1-max`, `--network-a-max`, `--network-b-gpu0`, `--network-b-gpu1`); its folders are the keys `launch_dir`, `runs_dir`, `bench_dir`, `bench_cache` and `launch_registry_file` of the paths file (`configs/paths.example.toml`). Its docstring cites decisions of the authors (numbered points, routes of the bench) that are not published; the code is what they decided.
- **MLflow.** The launch records every cell in an MLflow server at `http://127.0.0.1:5000`, which `ros2_anomaly.tracking.mlflow_server` starts (the `tracking` extra of `pyproject.toml`). The MLflow store of the launch is not published: it holds the scores of the launch.
- **The old checkout.** Not needed. The key `old_checkout_dir` named the folder of the code in the layout used up to the launch; without it the cells run with the interpreter of the current process (`launch_python` in `ros2_anomaly/config.py`). Only modules of `ros2_anomaly/pipeline/`, which compute no number of the paper, take default folders from it.
- **The Toto environment.** One candidate of the bench, Toto (`bench/s_A_A6_toto.py`), ran in a separate environment with torch 2.7.0 and toto-ts 0.2.0 (`toto_python` of the paths file), which no requirements file describes, and its export step (`bench/s_A_A6_export.py`) is not in this repository. That candidate cannot be scored again from this release; it is not a detector of Tables V and VI.
- **Stages without a command line.** The judge stage (`ros2_anomaly/evaluation/`), parts of the alarms stage, the families `betting_bounds`, `betting_list` and `fourth`, and the bench files of the two relation detectors of the Broken Correlation are Python functions only; the columns stage needs an index of its sessions (`INDEX.json`) that no command writes. The rows of [The stages](#the-stages) and of [Families of macros](#families-of-macros) name the function for each.
- **The scores of the launch** are not published. With them every stage after the bench would run on a processor; whether to deposit them is a decision of the authors that this release does not take.

## Table III and the dataset counts, from the deposit

`python -m ros2_anomaly.data.dataset_table` reads `blocks.tsv` and `runs.tsv` and prints Table III and the counts of the abstract and the introduction; it needs only the standard library. With `--two-nodes` it also counts, in the unpacked development sessions of the TIAGo, the rows of the two nodes of the threat to validity on the process columns (`\dcpRowShare`).

```bash
python -m ros2_anomaly.data.dataset_table DEPOSIT --two-nodes
```

Expected, in under a minute (the first part in under a second):

```
                                   TIAGo   TIAGo Pro  Simulation
Sessions                              25          25          27
Held-out sessions                      8           6           6
Abrupt runs                           19          11          20
Creep runs                            14           6          12
Correlation runs                      17           7          16
Saturation runs                       12          10          19
Fault-free runs                        7           5           6
Two-hour clean recordings              2           2           2
Usable hours                        49.8        31.2        52.8

sessions 77, usable hours 133.8, injected faults 163, held-out sessions 20
rows of /controller_manager and /laser in the development sessions of the TIAGo: 25392 of 1908134, 1.3%
```

The paper rounds the 133.8 usable hours to 134; the hours recorded (`hours_recorded`) sum to 140.7.

### Counts of runs from the deposit

Some counts of the paper are counts of runs of `runs.tsv` (columns `role`, `type`, `catalogue_name`, `family` and `kept_by_analysis`), with the targets of the fault types from the fault catalogues (`configs/faults/`). They need only `awk`, on the `runs.tsv` copied into `DEPOSIT` as [What you need](#what-you-need) says.

```bash
# the step faults: the abrupt runs and the CPU steps of the creep sessions; the creeps (Section VII-A)
awk -F'\t' 'NR > 1 && $12 == "yes" && ($4 == "development" || $4 == "held_out") {
    if ($8 == "abrupt") a[$4]++; if ($7 == "CPU step") c[$4]++; if ($7 ~ /^Creep,/) k[$4]++ }
    END {for (r in a) print r, "abrupt", a[r], "CPU step", c[r], "creep", k[r]}' DEPOSIT/runs.tsv | sort
# the fault-free runs of the development sessions (\aTreCountDevelopmentShams)
awk -F'\t' 'NR > 1 && $4 == "development" && $8 == "sham" && $12 == "yes"' DEPOSIT/runs.tsv | wc -l
# the broken correlations on the planted node, and all of them: every type of the class targets the planted node
# except the message delay (corr_link_stack_node), which targets an application node (\rrqCorrDevPlanted,
# \numCorrFaults, \rrqCorrHeldPlanted, \rrqCorrHeldFaults)
awk -F'\t' 'NR > 1 && $12 == "yes" && $8 == "correlation" {n[$4]++; if ($6 != "corr_link_stack_node") p[$4]++}
    END {for (r in n) print r, p[r] + 0, n[r]}' DEPOSIT/runs.tsv | sort
```

Expected:

```
development abrupt 31 CPU step 8 creep 17
held_out abrupt 19 CPU step 2 creep 5
14
development 24 28
held_out 10 12
pilot 4 8
```

So the 60 step faults of Section VII are the 50 abrupt runs of Table III and the 10 CPU steps that Table III counts among the creep runs, 39 in development and 21 held out, and the 22 creeps are 17 and 5; the 14 fault-free runs are five on the TIAGo, five on the TIAGo Pro and four in simulation; 24 of the 28 broken correlations of the development sessions and 10 of the 12 held-out ones strike the planted node. `runs.tsv` lists every run of the deposit, held-out sessions included, and these commands read only that table.

## From the deposit to the rows of Table V

On the processor, from the unpacked blocks of the development sessions (`DEPOSIT`) to the cells of Table V of five rows: the Mahalanobis baseline of the three classes, the first entry of the Step (ridge regression of the cost given the work, top-5 nodes, 3 of 6, gated) and the first entry of the Slow Drift (time to exhaustion with the betting). `OUT` is a new folder; the four commands of a machine in step 2 can run in parallel.

```bash
# 1. the launch datasets, checked against those of the launch (configs/launch/deposit_datasets.json)
for m in tiago tiago_pro simulation; do
    extra=""; if [ $m = simulation ]; then extra=--with-simulation-blocks; fi
    python -m ros2_anomaly.data.build_launch_dataset --data DEPOSIT --machines $m --with-minimum-support \
        --min-column-support 45 --min-pre-windows 1 $extra --out OUT/datasets/$m
done
python -m ros2_anomaly.orchestration.launch.perimeter dataset OUT/datasets/tiago OUT/datasets/tiago_pro OUT/datasets/simulation
# 2. the scores: the moving reference of 24 windows (Step, Broken Correlation), the first reference protocol (Slow Drift)
for m in tiago tiago_pro simulation; do
    python -m ros2_anomaly.alarms.moving_reference --datasets OUT/datasets --dataset $m --model mahalanobis_node_plain --out OUT/scores/moving24/mahalanobis_node_plain__$m
    python -m ros2_anomaly.alarms.moving_reference --datasets OUT/datasets --dataset $m --model ridge_cost_on_work_top5 --out OUT/scores/moving24/ridge_cost_on_work_top5__$m
    python -m ros2_anomaly.alarms.moving_reference --datasets OUT/datasets --dataset $m --model mahalanobis_node_plain --fixed-reference --out OUT/scores/P0/mahalanobis_node_plain__$m
    python -m ros2_anomaly.alarms.moving_reference --datasets OUT/datasets --dataset $m --model time_to_exhaustion --fixed-reference --out OUT/scores/P0/time_to_exhaustion__$m
done
# 3. the bench files of the development sessions: truth, regime changes, the recordings of every fold
python -m ros2_anomaly.reproduce.development_bench --datasets OUT/datasets --scores OUT/scores/moving24 --reference moving24 --out OUT/bench
python -m ros2_anomaly.reproduce.development_bench --datasets OUT/datasets --scores OUT/scores/P0 --reference P0 --out OUT/bench
# 4. the judgements: every rule with the fixed thresholds and with gate and scale (Step), the faults of the Broken
#    Correlation with the fixed thresholds, the Slow Drift with the fixed thresholds and with the betting
python -m ros2_anomaly.reproduce.step judge --data OUT/bench --models OUT/bench/models.json --out OUT/judgements/step
python -m ros2_anomaly.reproduce.correlation units --data OUT/bench --entries mahalanobis_node_plain@K36 --out OUT/judgements/correlation
python -m ros2_anomaly.reproduce.drift judge --data OUT/bench --model mahalanobis_node_plain --rule S --procedure fixed_thresholds --out OUT/judgements/drift
python -m ros2_anomaly.reproduce.drift judge --data OUT/bench --model time_to_exhaustion --rule K36 --procedure betting --out OUT/judgements/drift
# 5. the rows: Detected and False per h of the baseline (comparison-rows), and every cell of a row (table_row)
J=OUT/judgements
python -m ros2_anomaly.reproduce.supplementary comparison-rows --out OUT/rows \
    --step $J/step/mahalanobis_node_plain@moving24.K36__fixed_thresholds/not_counted.csv.gz \
    --correlation $J/correlation/mahalanobis_node_plain@moving24.K36.broken_correlation/per_recording.csv.gz \
    --drift $J/drift/fixed_thresholds/mahalanobis_node_plain/per_recording.csv.gz
python -m ros2_anomaly.reproduce.table_row --out OUT/rows/table_v.csv --name step_baseline --class step --rule K36 \
    --judgement $J/step/mahalanobis_node_plain@moving24.K36__fixed_thresholds/not_counted.csv.gz --bench OUT/bench/scores/mahalanobis_node_plain__moving24.pkl
python -m ros2_anomaly.reproduce.table_row --out OUT/rows/table_v.csv --name step_1 --class step --rule K36 \
    --judgement $J/step/ridge_cost_on_work_top5@moving24.K36__gate_and_scale/only_if_wrong.csv.gz --bench OUT/bench/scores/ridge_cost_on_work_top5__moving24.pkl
python -m ros2_anomaly.reproduce.table_row --out OUT/rows/table_v.csv --name correlation_baseline --class broken_correlation --rule K36 \
    --judgement $J/correlation/mahalanobis_node_plain@moving24.K36.broken_correlation/per_recording.csv.gz --bench OUT/bench/scores/mahalanobis_node_plain__moving24.pkl
python -m ros2_anomaly.reproduce.table_row --out OUT/rows/table_v.csv --name drift_baseline --class slow_drift \
    --judgement $J/drift/fixed_thresholds/mahalanobis_node_plain/per_recording.csv.gz
python -m ros2_anomaly.reproduce.table_row --out OUT/rows/table_v.csv --name drift_1 --class slow_drift \
    --judgement $J/drift/betting/time_to_exhaustion/per_recording.csv.gz
```

`build_launch_dataset` refuses a `DEPOSIT` that holds blocks outside the development sessions, as the whole deposit unpacked does, and names them; `perimeter dataset` refuses a dataset that holds them in the same way. Step 2 runs the twelve scores one after the other, about 35 minutes; the four commands of a machine are independent, and run in parallel (an `&` after each command and a `wait` after the loop) they bring the whole path to about 15 minutes on the reference machine. Step 2 also prints about 4,000 identical `ConstantInputWarning` lines of scipy (`bench/j_relations.py`, a correlation of a column that is constant in a window), which are expected, and `comparison-rows` prints `0 macros written`: on this path it writes the rows to `comparison_rows.csv` and no macro.

Expected: `perimeter dataset` says `launch` for the three datasets (283, 216 and 347 files) and `table_row` prints the cells of Table V, Detected, Localized, False per h, Harmonic, T / P / S and, for the Step and the Broken Correlation, AUF1@k, AUP@k and AUR@k:

| row | cells |
|---|---|
| Step, Mahalanobis baseline, 3 of 6 | 38/39, 36/39, 1.23, 72, 65 / 60 / 100, 83 ± 15, 81 ± 16, 90 ± 8 |
| Step, entry 1, 3 of 6 gated | 39/39, 39/39, 1.14, 95, 100 / 85 / 100, 87 ± 15, 83 ± 19, 96 ± 6 |
| Broken Correlation, Mahalanobis baseline, 3 of 6 | 19/28, 16/28, 1.23, 46, 38 / 43 / 63, 0*, 0*, 0* |
| Slow Drift, Mahalanobis baseline, 1 of 1 | 13/29, 13/29, 4.93, 0, 0 / 18 / 60 |
| Slow Drift, entry 1, betting | 25.75/29, 23.25/29, 0.18, 82, 66 / 96 / 92 |

The Detected and Localized cells of the Slow Drift entry are means over four repetitions of the seeds, written unrounded; the paper may print them rounded to the unit.

`comparison_rows.csv` holds the Detected and False per h of the baseline as the earlier versions wrote them, with the catches counted with the right node: 36/39 and 1.23, 16/28 and 1.23, 13/29 and 4.93. The measures at k of the Slow Drift rows are not computed on this path: for the betting they rank the logarithm of the mean capital (`reproduce/drift_betting.py`), for the baseline they come from the judge of the launch. Every intermediate output of this path, from the bench files to the per-recording judgements, is the same as the one of the checks of the ported code against the original code: the bench files field by field and bit for bit, the judgements cell by cell.

What the five rows need besides the deposit is in `analysis/configs/`: the fold assignment of the launch (`configs/launch/fold_assignment.json`), the fingerprints of the datasets rebuilt from the deposit (`configs/launch/deposit_datasets.json`), the prologue of the long clean runs of the launch (`configs/launch/long_clean_prologue.json`: the launch datasets held the runs of the held-out sessions too, and the two-hour clean recordings took the end of their fixed reference window from the median wait of every run of the machine, a choice the paper discusses among the threats to validity), the adapted models (`configs/alarms/step_moving_reference.yaml`) and the gate and scale and the betting (`configs/alarms/`). The other entries of Table V need the scores of the launch: the lanes of the scheduler (the PCA, the dense autoencoder and the other lane candidates) need its plan and, for some, a GPU; the trees and the networks trained on the folds need a GPU; the two relation detectors of the Broken Correlation are trained by `python -m ros2_anomaly.reproduce.correlation topic-graph` and `learned-pairs` (about seven and twenty-seven minutes on four processes), and their bench files are written by functions of `reproduce/correlation.py` (`topic_graph_bench_file`, `learned_pairs_bench_file`) on the bench file of a lane candidate as the template of the rows, with no command line yet.

## The stages

`python -m ros2_anomaly.reproduce list` prints the stages in their order, and `python -m ros2_anomaly.reproduce STAGE` runs the stages that have one command. Each stage reads the outputs of the earlier ones from one folder, written `OUT` below; the outputs carry a `run_index.json` with the fingerprints of their files, and the reports stage checks them before it writes anything.

| stage | what it does | command or code | needs |
|---|---|---|---|
| fetch | the deposit | download it from Zenodo by hand and unpack the blocks of the development sessions as [What you need](#what-you-need) says, checked with `sha256sum -c --ignore-missing MANIFEST.sha256`; `ros2_anomaly/data/deposit.py` reads it and checks the block and run tables | |
| datasets | the five launch datasets (`tiago`, `tiago_pro`, `simulation`, `two_robots`, `all_three`) and the folds by session | `python -m ros2_anomaly.data.build_launch_dataset --data DEPOSIT --machines tiago --with-minimum-support --min-column-support 45 --min-pre-windows 1 --out OUT/datasets/tiago` (add `--with-simulation-blocks` for the datasets with the simulation; `--help` for the options); `python -m ros2_anomaly.orchestration.launch.perimeter dataset OUT/datasets/tiago` checks a dataset against the launch (the md5 of the launch registry, or the fingerprint of `configs/launch/deposit_datasets.json` for the three datasets per machine rebuilt from the deposit); the datasets of the fault-free runs: `python -m ros2_anomaly.data.build_sham_datasets build --data DEPOSIT --out OUT/shams` | the development blocks of the deposit; minutes on one core |
| bench | the cells of the launch plan: every candidate on every fold, scored on the development sessions, then the downstream steps, the selection checks and the rebased round | `python -m ros2_anomaly.orchestration.launch.plan` (plan, run), then `orchestration/launch/downstream_steps.py`, `selection_checks.py`, `rebased_meter.py`; a candidate fitted on the run alone: `python -m ros2_anomaly.alarms.moving_reference --datasets OUT/datasets` (with `--fixed-reference`, the reference of the launch), and its bench files with `python -m ros2_anomaly.reproduce.development_bench` | the datasets; about twelve days on two GPUs for every candidate |
| judge | judgements on the first reference protocol, measures at k, areas per machine, harmonic mean, shortlist rule | functions of `ros2_anomaly/evaluation/` (no command line) | the bench outputs |
| alarms | moving reference, gate and scale, betting, the two new Broken Correlation detectors and their variants, the shortlists | `python -m ros2_anomaly.alarms.moving_reference`, `python -m ros2_anomaly.reproduce.step` (`judge`, then `shortlist`), `python -m ros2_anomaly.reproduce.correlation` (`units` judges the adapted models on the faults of the class), `python -m ros2_anomaly.reproduce.variant_choice`, `python -m ros2_anomaly.reproduce.drift judge` (one model with one procedure); the rest of the Slow Drift stage (`reproduce/drift.py`, `run_stage`), the betting for every candidate (`reproduce/drift_betting.py`) and the judgement from the fourth minute (`reproduce/drift_from_fourth_minute.py`) are Python functions (no command line) | the bench outputs and the datasets |
| test-boots | the frozen choices applied to a test road (the held-out sessions; the name of the stage is the identifier of the code) | `python -m ros2_anomaly.reproduce.test_road`, `python -m ros2_anomaly.reproduce.test_boots`, `python -m ros2_anomaly.reproduce.launch_shortlist`, `python -m ros2_anomaly.reproduce.simple_rows`, `python -m ros2_anomaly.reproduce.held_out_union`, `python -m ros2_anomaly.reproduce.held_out_drift`; each takes `--fold K` or `--trial-fold K` to let a development fold play the road | a road: on the held-out sessions this is the run that was not done again |
| columns | the columns left out of the metric set | `python -m ros2_anomaly.reproduce.columns --index INDEX --out OUT/columns` | the launch datasets and an index of their sessions (`INDEX.json`, described in `reproduce/columns.py`), which no command writes yet |
| column-sets | the free entries of Table V judged again with every wider column set: table `tab:columnsets-k1` of the supplement and the `\kcc` macros | `python -m ros2_anomaly.reproduce.column_sets score` (the scores with a set), then `rebuild --sets SETS --out OUT/column_sets`; see [The comparison of the column sets](#the-comparison-of-the-column-sets) | the launch datasets (scores), the per-recording judgements and unit choices of every set (rebuild) |
| reports | tables, macros, the source of every macro and the data of every table | `python -m ros2_anomaly.reproduce reports --stage-outputs OUT --out REPORTS`; with `--all-measures-at-k`, also the tables of every detector with AUF1@k, AUP@k and AUR@k, under `REPORTS/supplementary/tables/` (the other files do not change) | the outputs above |

## Threshold stability on the development sessions

`python -m ros2_anomaly.reproduce.threshold_stability` shows how far the calibrated thresholds of an entry move with the sessions that calibrate them ([`reproduce/threshold_stability.py`](analysis/ros2_anomaly/reproduce/threshold_stability.py)). For every machine it calibrates the thresholds as Table V does, in the view of each fold on the clean windows of the training recordings of the four other folds, and as the nested choice of the shortlists does, on three folds, without the recordings of one more fold; it writes every threshold (`thresholds.csv`) and, over the five or the twenty calibrations of a kind, the smallest, the median and the largest one and their ratio (`stability.csv`). With `--leave-out`, it also calibrates the four-fold thresholds without the runs named, judges the same recordings with both calibrations (`detected.csv`) and writes the largest decision score of the rule on the clean windows of every recording (`clean_peaks.csv`); `--table` writes the two tables of the supplementary material. It reads bench files of the development sessions only: those of the ridge regression of the cost given the work (top-5 nodes) and of the Mahalanobis baseline are written by step 3 of [From the deposit to the rows of Table V](#from-the-deposit-to-the-rows-of-table-v) (`OUT/bench`); those of the other entries by the bench stage, from the scores of the launch.

```bash
python -m ros2_anomaly.reproduce.threshold_stability --data BENCH --table --out STABILITY \
    --entry ridge_cost_on_work_top5:step:K36 --entry ridge_cost_on_work_max:step:K36 \
    --entry topic_graph_relations:broken_correlation:K36 --entry learned_column_pairs:broken_correlation:S
python -m ros2_anomaly.reproduce.threshold_stability --data BENCH --table --out STRICTEST \
    --entry ridge_cost_on_work_top5:step:K36 --entry mahalanobis_node_plain:step:K36 \
    --leave-out 2026-09-23_block141__long_clean 2026-10-07_block167__01_callback_correlation 2026-10-20_block181__01_creep_stack_node
```

Expected, at one false alarm per hour, the smallest and the largest threshold over the calibrations and their ratio (TIAGo, TIAGo Pro, simulation):

| entry | four folds (Table V) | three folds (nested) |
|---|---|---|
| ridge regression, top-5 nodes, 3 of 6 | 9.91 to 12.14 (1.23); 10.42 to 13.67 (1.31); 7.70 to 8.15 (1.06) | 9.65 to 13.05 (1.35); 9.55 to 15.73 (1.65); 7.04 to 8.15 (1.16) |
| ridge regression, max node, 3 of 6 | 28.84 to 37.50 (1.30); 26.44 to 28.02 (1.06); 16.79 to 17.94 (1.07) | 24.68 to 41.23 (1.67); 26.44 to 37.50 (1.42); 15.76 to 19.01 (1.21) |
| topic-graph relations, 3 of 6 | 8.70 to 13.05 (1.50); 6.45 to 28.77 (4.46); 1.37 to 1.43 (1.04) | 8.70 to 77.72 (8.93); 2.07 to 231.16 (111.79); 1.31 to 1.53 (1.17) |
| learned column pairs, 1 of 1 | 4.15 to 4.79 (1.15); 4.26 to 4.97 (1.17); 3.43 to 4.00 (1.17) | 4.10 to 5.69 (1.39); 4.06 to 5.77 (1.42); 2.48 to 4.01 (1.62) |

The three runs left out in the second command have the largest clean decision scores of the ridge regression on the two robots (133.5 and 108.0 on the TIAGo, 87.0 on the TIAGo Pro; the next are 17.3 and 16.6), and each has a regime change in the bench file. With them, the thresholds for one false alarm every six hours of the ridge regression go from 38.6 to 108.0 on the TIAGo and from 15.7 to 87.0 on the TIAGo Pro over the five folds, and it detects 3 of the 14 and 2 of the 10 step faults there (15 of 15 in simulation); calibrated without them, the same thresholds go from 12.1 to 16.6 and from 10.5 to 16.6, and the same recordings give 14 of 14 and 10 of 10 detected, with 0.72 and 0.84 false alarms per clean hour instead of 0.24 and 0.28, because the left-out runs are still judged. The Mahalanobis baseline detects 4 of 14 and 4 of 10 with them, 12 of 14 and 7 of 10 without them. These numbers were checked on the bench files of the development sessions used in the checks of the port, against the computation of the authors that the paper reports, every threshold to the last digit printed.

## Numbers of the text that are not macros

| number in the paper | where it comes from | command or file |
|---|---|---|
| 77 sessions, 134 usable hours of recordings, 163 injected faults (introduction); every cell of Table III; 20 held-out sessions | the deposit | `python -m ros2_anomaly.data.dataset_table DEPOSIT` ([Table III and the dataset counts](#table-iii-and-the-dataset-counts-from-the-deposit)); the held-out sessions per machine also with `python -m ros2_anomaly.orchestration.launch.perimeter state` |
| the collector costs 6.4% of the processor time of the TIAGo, about one of its 16 logical CPUs, and about 760 MiB of memory | the deposit (`auscult_instrument_cost.zip`), median of 6.42, 6.02 and 6.45 points over three sessions | `python -m ros2_anomaly.instrument.cost DEPOSIT/instrument_cost/tiago/2026-10-06_boot1 DEPOSIT/instrument_cost/tiago/2026-10-06_boot2 DEPOSIT/instrument_cost/tiago/2026-10-07_boot3 --json cost.json`; design and expected values in [the cost of the instrument](docs/analysis/instrument.md) |
| 117 candidate detectors | the model catalogue `configs/models/catalogue.yaml`, counted in [Common setup of the detectors](docs/analysis/detectors_setup.md) | |
| of the candidates judged on each class, 115, 117 and 113 (Section VII, opening) | the candidates judged on the step, the broken correlation and the slow drift. 115 on the step: the catalogue without the two relation detectors, which belong to the broken correlation (supplementary material, Section III-A); `\numStepCand`, which the paper does not print, the rows with role `candidate` of `per_model_step.csv`. 117 on the broken correlation: the whole catalogue, as in the row above. 113 on the slow drift: `\sdbNumDriftCand` | ported code: `\numStepCand` from the family `common` (`reports/macros.py`, reports stage); `\sdbNumDriftCand` from the family `betting_list`; the catalogue |
| the 60 step faults, 39 in development and 21 held out, the 50 abrupt runs of Table III and 10 CPU steps; the 22 creeps (Section VII-A) | the deposit | [Counts of runs from the deposit](#counts-of-runs-from-the-deposit) |
| on the TIAGo Pro the threshold of the topic-graph relations varies more than fourfold from one fold to another, against less than twofold for the ridge regression on every machine (Section VII-A) | the calibrated thresholds for one false alarm per hour of the four-fold calibration of Table V: 6.45 to 28.77 on the TIAGo Pro (4.46 times); at most 1.31 times for the two ridge regressions | ported code: [Threshold stability on the development sessions](#threshold-stability-on-the-development-sessions) |
| three recordings with a regime change are enough to push the strictest calibrated thresholds of the two robots above the scores of most faults (Section VIII, RQ1) | the three runs left out in [Threshold stability](#threshold-stability-on-the-development-sessions): with them the ridge regression detects 3 of 14 and 2 of 10 step faults at one false alarm every six hours on the TIAGo and the TIAGo Pro, without them 14 of 14 and 10 of 10 | ported code: the same section |
| of the 18 faults that the autoencoder and the PCA each localize on the development sessions (Section VII-A) | the Localized cells of the two rows of Table V, 18/28 | `python -m ros2_anomaly.reproduce.table_row` ([Families of macros](#families-of-macros), `detected`) |
| a node drawn at random would come first about 2% of the time, on the clean windows before the fault of the runs that target the planted node (Section VII-B) | the random-node expectation of the three detectors named: 2.3% (ridge regression), 2.0% (topic-graph relations), 1.9% (gradient-boosted trees); column `random_node_share_injected_node_first` of the ranking before the onset, which also writes `\qnStepOnePreInjFirstRandomNode`, `\qnCorrOnePreInjFirstRandomNode` and `\qnCorrFourPreInjFirstRandomNode` | ported code: `python -m ros2_anomaly.reproduce.which_node` |
| four localized broken correlations on a node that shares its process, over all the sessions, and the injected node first in none of them (Section VII-B) | Table VII: `\kpfWnCorrDevSharedCaught`, `\wnCorrClosedSharedCaught` and `\wnCorrPilotSharedCaught` (1, 1 and 2), each with its node-first macro at 0 | `which_node`, `held_node`, `random_targets` |
| the other entries of Table VI predict between 3 and 10 held-out saturations, and the baseline 7 (Section VII-C) | the Detected cells of the slow-drift rows of Table VI | original code (held-out) |
| about one saturation detected with the right process by alarms placed at random (Section VII-C) | `\sdoHeldChanceCaught`, 1.0, the expectation of Poisson alarms at the realized false-alarm rate of the time to exhaustion, with the right process counted as for the time to exhaustion on the held-out sessions ([Notes on the paper](#notes-on-the-paper)) | original code (held-out), family `held_sdo` |
| the learned column pairs detect none of the three failures on the TIAGo Pro, which they detect only at the threshold for six false alarms per hour (Section VII-A) | the union of the held-out sessions, learned column pairs on the TIAGo Pro: 0 of the 3 failures detected and 0 localized at the thresholds for 1/6, 1/3 and 1 false alarm per hour, with no false alarm there; 3 of 3 detected and localized at the threshold for 6, with 11 false alarms in 1.85 clean hours (5.95 per hour). On the other two machines they detect 6 of 6 and 3 of 3 at one false alarm per hour (`\hpuCorrTwoCaught`, 9 of 12) | original code (held-out): the counts per machine and threshold of the union of the held-out sessions (`held_union`), the counts from which the areas per machine of Table VI come; the supplementary material gives the same union at the four thresholds for the first entry and the baseline of each class (`tab:rv-held-out-thresholds`) |
| on the TIAGo Pro the false alarms of the topic-graph relations are about twice the rate set (Section VIII, RQ1) | `\hpuCorrOnePro`: 2.17 per clean hour at the threshold set for one | original code (held-out) |
| fourteen fault types, their targets and fault lengths (Table II) | the fault catalogues `configs/faults/*.yaml` | [The fault catalogue](docs/analysis/fault_catalogue.md) |
| about 175 nodes on the physical robots and 30 in simulation; up to 23 nodes of the robots without rows | the graph snapshots and `nodes_without_rows.tsv` of the deposit | [Recording and ground truth](docs/analysis/recording_and_ground_truth.md), section on the nodes the trace does not reach |
| the binding resolves 83%, 95% and 99% of callback occurrences | measured by the authors on the decoded sessions | not recomputed here: the deposit does not hold the per-session record of the route by which the trace columns were attributed (its README lists what it leaves out); the route is described in [the collector documentation](docs/collector/DOCUMENTATION.md), section 8 |
| with the right process columns of two nodes of the TIAGo, the dense autoencoder of the broken correlation loses one fault and two points of area on the development sessions, and no other entry of Table V that was recomputed changes (Section VIII) | an analysis of the authors on the development sessions: the rows of `/controller_manager` and `/laser` of the TIAGo given the process columns of the process that runs each node, as the creation session of each block names it ([Known issues of the collector](collector/README.md#known-issues)), and the entries of Table V that read per-node process columns scored and judged again with the ported code of version 1.0.2. The dense autoencoder goes from 20 to 19 of 28 detected, from 18 to 17 localized and from 44.46 to 42.52 of area; the other entries recomputed keep every printed cell; the detectors fitted on labels, the untrained network and the held-out sessions were not recomputed | analysis of the authors (development), with scripts that this release does not hold; the deposit holds the aggregates as recorded |
| on the six two-hour clean recordings of the development sessions the reference prefix was set from the median wait before the fault over all the runs of each machine, held-out sessions included, which moves the prefix by one to three windows (Section VIII) | `configs/launch/long_clean_prologue.json`: the prologue of the two-hour clean recordings in the launch datasets, 86, 77 and 81 windows on the TIAGo, the TIAGo Pro and the simulation, whose first 60% gives the fixed reference window, 52, 47 and 49 windows; from the runs of the development sessions alone the reference would be 53, 44 and 47 windows | configuration; the values from the development runs alone were computed by the authors |
| the fault-length ranges, ten-second windows, 15-minute baseline, two-hour clean sessions, 4-minute first reference, thresholds at 1/6, 1/3, 1 and 6 false alarms per hour, 10-node gate, 3-minute betting blocks, ten-minute prediction margin, an alarm counting as a detection up to 30 s after the fault ends | the configuration | `configs/faults/`, `configs/alarms/` (the moving reference, gate and scale, betting) and [Alarm methods](docs/analysis/alarm_methods.md) |

## Checked from a fresh clone

For version 1.0.0 every command of [What you need](#what-you-need), [Table III and the dataset counts](#table-iii-and-the-dataset-counts-from-the-deposit) and [From the deposit to the rows of Table V](#from-the-deposit-to-the-rows-of-table-v) was run as written, one after the other, from a new clone of the repository, in a new virtual environment made as [`analysis/README.md`](analysis/README.md#install) says, with `requirements-cpu.txt` and `requirements-lock.txt` (the packages already in the cache of pip), without a paths file or any `AUSCULT_*` variable, on the files of version 2.0.0 of the deposit, on one AMD EPYC 9555 with 64 cores. Every number listed was equal to the value written in this file.

| step | time | outcome |
|---|---|---|
| clone, virtual environment, install | about one minute with the packages already in the pip cache; about four minutes from an empty cache (237 s measured by an evaluator), with about 0.45 GB of downloads and two packages built from their git repositories, for a 2.0 GB environment | `pip check` lists the declarations of [`analysis/README.md`](analysis/README.md#install) and nothing else |
| unpack the development sessions, the graphs, the cost of the instrument and the long sessions, and check them against `MANIFEST.sha256` | 5 s | 2,768 files, none different; no held-out session and no session with randomly drawn targets unpacked |
| `dataset_table --two-nodes` | 6 s | Table III and the counts above, every cell; 25,392 of the 1,908,134 rows of the development sessions of the TIAGo, 1.3% (`\dcpRowShare`) |
| `build_launch_dataset` for `tiago`, `tiago_pro`, `simulation` and `perimeter dataset` | 145 s | 283, 216 and 347 files; `perimeter dataset` says `launch` for the three |
| the twelve scores, one after the other | 2,091 s | the four commands of a machine can run in parallel; four at a time, the whole path took 896 s in the check of the previous version of the code |
| `development_bench`, sliding reference window and fixed reference window | 96 s | |
| `step judge`, `correlation units`, the two `drift judge` | 36 s | |
| `supplementary comparison-rows` and the five `table_row` | 4 s | the five rows of [From the deposit to the rows of Table V](#from-the-deposit-to-the-rows-of-table-v), every cell; `comparison_rows.csv` with 36/39 and 1.23, 16/28 and 1.23, 13/29 and 4.93 |
| the whole path, from the unpacking to the rows | 2,378 s | |
| `instrument.cost` | under 1 s | 6.42% median, range 0.43 points, 759.27 and 765.08 MB (the sampler divides bytes by 2^20, so these are MiB, as the paper writes them) |
| `orchestration.launch.perimeter state` | under 1 s | sealed sessions 6, 6 and 4 and division test 2, 0 and 2 (TIAGo, TIAGo Pro, simulation): the held-out sessions are the two together, 8, 6 and 6, 20 in all |

Versions 1.0.1 and 1.0.2 do not change the code that computes the scores, the bench files, the judgements and the rows of that path ([`CHANGELOG.md`](CHANGELOG.md)). For version 1.0.2, Table III, the counts of runs and step 1 of the path (the three launch datasets and their check) were run again from a new clone, with the same results. Version 1.0.3 changes the answer of the saturation attributor, which the bench files of the Slow Drift hold for every window of a saturation: on this path it changes in three windows of two saturations in simulation, none of them the window of a judged alarm. For version 1.0.3 the same steps were run again from a new clone, and also, for the Slow Drift, steps 3 to 5 on the P0 scores of step 2: the bench files differ from those of version 1.0.2 only in those three windows, the two judgements are the same cell by cell, and the two rows are the ones above. Version 1.0.4 changes only the documentation. From a new clone of it, the test suite of the analysis gave 1,948 passed and 101 skipped, as for version 1.0.3, and the commands of the next paragraph wrote the same files as for version 1.0.3: 436 byte for byte, the 46 tables of `which_node` once decompressed, and the logs, the manifest of the dataset and the fingerprint of the code up to paths and times; the reports stage wrote the same 19 files, byte for byte.

The other commands of the stages (`which_node`, `supplementary intervals`, the macros of the development generator and of `reports.macros`, the measures at k of the Step and the generator of the development tables) read stage outputs of the development sessions computed by the ported code during the checks, because the model scores of the launch are not published. Run from the new clone on the same inputs, they write the same 436 files, byte for byte, as the version of the ported code checked before this repository (the same code, before the material of a second study, which this repository does not hold, was taken out), 46 more once decompressed (the tables of `which_node`, whose gzip header carries the time of writing); only the logs, the manifest of the dataset and the fingerprint of the code differ, by paths and times. Since version 1.0.3 three of the 436 differ as well, by intent: `first_node_counts.csv`, `first_node_areas.csv` and `which_node_macros.tex` of `which_node`, where the Slow Drift counts the culprit process first like the other classes ([`CHANGELOG.md`](CHANGELOG.md)); they change in two rows that the paper does not print, and no macro that it prints changes.

## Tables

| table | label | from | cells and where they come from |
|---|---|---|---|
| I | `tab:columns` | paper source | the 43 columns of a row and those the detectors read: [the collector documentation](docs/collector/DOCUMENTATION.md), section 2, and [the columns](docs/analysis/columns.md); the set the detectors read is the one of the launch datasets |
| II | `tab:catalogue` | paper source | the fourteen fault types, the fault-free run and the two-hour recording, with their targets and fault lengths: `configs/faults/tiago.yaml`, `tiago_pro.yaml`, `simulation.yaml`, the catalogues the injector and `robot/run_block.sh` read, with their keys as written ([the keys of the catalogues](docs/analysis/tables.md#the-keys-of-the-catalogues)) |
| III | `tab:dataset-stats` | paper source, computed from the deposit | sessions, held-out sessions, runs and usable hours per machine: `python -m ros2_anomaly.data.dataset_table DEPOSIT`, from `blocks.tsv` and `runs.tsv` without the sessions with randomly drawn targets; the usable hours of the blocks (`hours_usable`) |
| IV | `tab:detectors` | paper source | the detectors of the three shortlists, with what each is fitted on: the shortlists in `configs/alarms/` and the names and fits of `ros2_anomaly/reports/paper_names.py` |
| V | `tab:dev` | ported code | entries, controls and oracle of the three classes: every cell of a row with `python -m ros2_anomaly.reproduce.table_row` from the judgement of the row; areas and nested areas: family `development_first_node` (reports stage); Slow Drift entries with the betting: `reproduce/drift_betting.py` (`development_rows`); Detected and False per h of the Mahalanobis baseline of the three classes: `python -m ros2_anomaly.reproduce.supplementary comparison-rows --step S --correlation C --drift D --out ROWS`, from the per-recording judgements of the baseline with the fixed thresholds and the rule frozen for the rows of comparison (`reproduce/simple_rows.py`: 3 of 6 for the Step and the Broken Correlation, 1 of 1 for the Slow Drift; for the Step, S is `OUT/alarms/step/judgements/mahalanobis_node_plain@moving24.K36__fixed_thresholds/not_counted.csv.gz`, and the command stops on the judgement of another rule). In the shortlist table the Step baseline keeps this rule instead of the one with the largest area (1 of 1, in the table of every detector); its nested area chooses the rule again inside each fold. The Slow Drift entries are the list of the paper, `paper_list` in `configs/alarms/drift_betting.yaml`; the `shortlist` of that file is the launch list, used for the held-out judgement of the extended opening |
| VI | `tab:closed` | original code (held-out) | the held-out sessions as one set: family `held_union`; measures at k of the time to exhaustion and the Theil-Sen row: family `held_sdf` |
| VII | `tab:node` | development row: ported code; held-out and random-target rows: original code (held-out) | development row: family `which_node`; held-out row: `held_node`; randomly drawn targets: `random_targets` |

The reports stage writes the tables in the form of the supplementary material (every candidate of a class, the six entries of each shortlist with every measure); the tables of the paper print a selection of their columns, and [`supplement/`](supplement/README.md) says which tables of the supplement the code writes.

## Figures

| figure | what it shows | from |
|---|---|---|
| 1 | the two sources of a row over one window | a drawing of the collector ([the collector documentation](docs/collector/DOCUMENTATION.md), sections 3 and 8) |
| 2 | a run and its labels | a drawing of the ground truth ([Recording and ground truth](docs/analysis/recording_and_ground_truth.md)) |
| 3 | the three classes of degradation | a drawing |
| 4 | one fault session of the robot for each family, to scale | a figure of four fault sessions; the schedule of every run it shows (wait, fault interval, tail) is in `anomaly_log.json` of the run in the deposit; no code of this repository draws it |
| 5 | three step detectors | a drawing of the detectors of Section V of the paper |
| 6 | the betting | a drawing of the betting ([Alarm methods](docs/analysis/alarm_methods.md)) |

No figure of the paper is generated by this repository.

## Families of macros

Each macro belongs to one family: the code that computes it, the command, its input and its provenance. `OUT` is the folder of the stage outputs, `REPORTS` the output folder of the reports stage.

| family | computed by | command | input | from |
|---|---|---|---|---|
| `development` | `reports/tables/development.py` | `python -m ros2_anomaly.reproduce reports --stage-outputs OUT --out REPORTS` | `OUT/judge/`, `OUT/alarms/`, `OUT/measures_at_k/development/`, `OUT/drift/` | ported code |
| `common` | `reports/macros.py` | `python -m ros2_anomaly.reproduce reports --stage-outputs OUT --out REPORTS` | `OUT/judge/` | ported code |
| `development_first_node` | `reports/tables/development.py` with the culprit limit of `configs/alarms/culprit_rank.yaml`; it writes `\hX`, which the paper prints as `\kpfX` | `python -m ros2_anomaly.reproduce reports --stage-outputs OUT --out REPORTS` | `OUT/judge/`, `OUT/alarms/` | ported code |
| `nest_variants` | `reproduce/variant_choice.py` (nested choice among the variants of the two detectors), read by `reports/tables/development.py`, which writes `\hNestCorrOne` and `\hNestCorrTwo` | `python -m ros2_anomaly.reproduce.variant_choice --data BENCH --model topic_graph_relations --out VC` (and `--model learned_column_pairs`) | bench files of the variants (`reproduce/correlation.py --variants all`) | ported code |
| `which_node` | `reproduce/which_node.py` | `python -m ros2_anomaly.reproduce.which_node --rows ROWS.tsv --truth TRUTH.json --datasets DATASETS --out WN` | per-recording judgements and bench files of the rows, truth of the development fault runs, launch datasets | ported code |
| `creeps` | `reproduce/supplementary.py creeps` | `python -m ros2_anomaly.reproduce.supplementary creeps --data STEP_BENCH --entry 1=ridge_cost_on_work_top5@moving24.K36 --out CR` | bench data of the Step (scores, sessions, models) | ported code |
| `band` | `reproduce/supplementary.py band` | `python -m ros2_anomaly.reproduce.supplementary band --per-run RUNS.csv --effects EFFECTS.csv --out BAND` | per-run effects of the culprit columns (`reproduce/columns.py`) | ported code |
| `intervals` | `reproduce/supplementary.py intervals` | `python -m ros2_anomaly.reproduce.supplementary intervals --step-stage OUT/alarms/step --out IV` | `OUT/alarms/step/` (judgements, complete table, shortlist) | ported code |
| `betting_bounds` | `reproduce/drift_betting.py`: `rate_table`, `theoretical_bound_table`, `ramp_table`, `bound_numbers` | Python functions (no command line) | Slow Drift judgements of `OUT/alarms/drift/`, bench file of the time to exhaustion, launch datasets | ported code |
| `betting_list` | `reproduce/drift_betting.py`: `betting_among_rules`, `shortlist_numbers_for_the_paper` | Python functions (no command line) | Slow Drift judgements of every candidate with both rules | ported code |
| `fourth` | `reproduce/drift_from_fourth_minute.py`: `fourth_minute_scores`, `from_fourth_minute`, `judge_entry`, `judge_clocks`, `summary_row` | Python functions (no command line) | launch datasets, bench file of the time to exhaustion | ported code |
| `column_sets` | `reproduce/column_sets.py` | `python -m ros2_anomaly.reproduce.column_sets rebuild --sets SETS --out OUT/column_sets` | per set, the per-recording judgements of the free entries and their unit choices (`SETS/<set>/choices.csv`) | ported code |
| `config_count` | `orchestration/launch/perimeter.py` | `python -m ros2_anomaly.orchestration.launch.perimeter state` | `configs/launch/boot_perimeter.json` | configuration |
| `held_union` | original code; port: `reproduce/held_out_union.py` (checked on development folds) | none (not run again) | held-out sessions | original code (held-out) |
| `held_sdo` | original code; port: `reproduce/drift_from_fourth_minute.py` (`judge_road`) (checked on development folds) | none (not run again) | held-out sessions | original code (held-out) |
| `held_sdf` | original code; port: `reproduce/held_out_drift.py` (checked on development folds) | none (not run again) | outputs of `frozen/extended_opening/` | original code (held-out) |
| `held_node` | original code; port: `reproduce/held_out_union.py catches` (checked on development folds) | none (not run again) | held-out sessions | original code (held-out) |
| `random_targets` | original code; port: `reproduce/pilot.py` (checked on development folds) | none (not run again) | the seven sessions with randomly drawn targets | original code (held-out) |
| `detected` | the Detected cell of a row of Tables V and VII: the faults of the class with an alarm, whatever node is ranked first (column `caught` of the per-recording judgement, next to `right_node`, which gives Localized); `reproduce/table_row.py` (`detected`), `reproduce/which_node.py` (`caught_any_node`) and, for the creeps, `reproduce/supplementary.py creeps` (`caught`) | `python -m ros2_anomaly.reproduce.table_row --out ROW.csv --name NAME --class CLASS --rule RULE --judgement J --bench B`, or the commands of `which_node` and `creeps` above | the per-recording judgement of the row | ported code |
| `held_detected` | the same count on the held-out sessions and on the randomly drawn targets, from the judgements of the original code (the column `caught` next to the one that gives the Localized macro of the same row) | none (not run again) | held-out sessions, randomly drawn targets | original code (held-out) |
| `deposit_runs` | `runs.tsv` of the deposit, with the targets of the fault catalogues `configs/faults/` | the `awk` commands of [Counts of runs from the deposit](#counts-of-runs-from-the-deposit) | `DEPOSIT/runs.tsv` | the deposit |
| `development_analysis` | analyses of the authors on development outputs, with scripts that this release does not hold; each macro is defined in [Notes on the paper](#notes-on-the-paper) | none (not run again) | the development outputs named in the note | analyses of the authors (development) |
| `deposit_count` | `ros2_anomaly/data/dataset_table.py` (`--two-nodes`) | `python -m ros2_anomaly.data.dataset_table DEPOSIT --two-nodes` | the aggregates of the development sessions of the TIAGo | the deposit |

## Every macro

The value is the one the code writes into the macro file; where the paper prints it rounded, [Notes on the paper](#notes-on-the-paper) says so. The macros of the Detected counts and of the share of the rows of two nodes are at the end of the table.

| macro | value | family | from |
|---|---|---|---|
| `\aseiLeadRtwoMemPro` | 0.87 | `betting_bounds` | ported code |
| `\aseiLeadRtwoMemSim` | 0.99 | `betting_bounds` | ported code |
| `\aseiNMem` | 16 | `betting_bounds` | ported code |
| `\aseiNCpuOthers` | 9 | `betting_bounds` | ported code |
| `\aseiWarnedCpuTiago` | 0.75 | `betting_bounds` | ported code |
| `\aseiNCpuTiago` | 4 | `betting_bounds` | ported code |
| `\numCorrFaults` | 28 | `common` | ported code |
| `\numStepFaults` | 39 | `common` | ported code |
| `\fncStepOneDevProcFirstRandom` | 2.63 | `which_node` | ported code |
| `\hpuStepFaults` | 21 | `held_union` | original code (held-out) |
| `\hpuStepCaughtOneLow` | 84 | `held_union` | original code (held-out) |
| `\hpuStepHours` | 9.5 | `held_union` | original code (held-out) |
| `\hpuStepFalseOne` | 6 | `held_union` | original code (held-out) |
| `\hpuStepFalseRateLow` | 0.2 | `held_union` | original code (held-out) |
| `\hpuStepFalseRateHigh` | 1.4 | `held_union` | original code (held-out) |
| `\hpuStepOne` | 89 | `held_union` | original code (held-out) |
| `\hpuRowStepSimpleArea` | 74 | `held_union` | original code (held-out) |
| `\hpuCorrOneCaught` | 11 of 12 | `held_union` | original code (held-out) |
| `\hpuCorrOnePro` | 2 of 3 at 2.17 | `held_union` | original code (held-out) |
| `\hpuCorrOne` | 40.8 | `held_union` | original code (held-out) |
| `\hpuCorrTwoCaught` | 9 of 12 | `held_union` | original code (held-out) |
| `\hpuDriftOne` | 98 | `held_union` | original code (held-out) |
| `\hpuDriftOneAlt` | 50 | `held_union` | original code (held-out) |
| `\hpuDriftLeadBetTen` | 12 | `held_union` | original code (held-out) |
| `\hpuDriftLeadBetSat` | 12 | `held_union` | original code (held-out) |
| `\hpuDriftLeadBetMedTiago` | 14.8 | `held_union` | original code (held-out) |
| `\hpuDriftLeadBetMedSim` | 27.7 | `held_union` | original code (held-out) |
| `\hpuDriftBetCaught` | 11 | `held_union` | original code (held-out) |
| `\hpuDriftBetRateOne` | 0.36 | `held_union` | original code (held-out) |
| `\hpuDriftBetProSix` | 8.55 | `held_union` | original code (held-out) |
| `\hpuSessionsPro` | 6 | `config_count` | configuration |
| `\hpuSessionsTiago` | 8 | `config_count` | configuration |
| `\hpuSessionsSim` | 6 | `config_count` | configuration |
| `\hpuSessions` | 20 | `config_count` | configuration |
| `\aTreCreepStepOneStackCaughtOne` | 8 | `creeps` | ported code |
| `\anoveStepRuns` | 9 | `random_targets` | original code (held-out) |
| `\anoveStepSuccess` | 8 | `random_targets` | original code (held-out) |
| `\anoveStepInjFirst` | 9 | `random_targets` | original code (held-out) |
| `\anoveCorrRuns` | 4 | `random_targets` | original code (held-out) |
| `\anoveCorrSuccess` | 3 | `random_targets` | original code (held-out) |
| `\kpfNumStepAboveRows` | 9 | `development_first_node` | ported code |
| `\kpfCorrOne` | 59 | `development_first_node` | ported code |
| `\kpfNestCorrOne` | 35 | `nest_variants` | ported code |
| `\kpfNumCorrAboveRows` | 3 | `development_first_node` | ported code |
| `\kpfCorrFirstFaults` | 28 | `development_first_node` | ported code |
| `\kpfStepDevCaught` | 39 | `which_node` | ported code |
| `\kpfStepClosedCaught` | 21 | `held_node` | original code (held-out) |
| `\kpfStepPilotCaught` | 9 | `random_targets` | original code (held-out) |
| `\kpfCorrDevCaught` | 23 | `which_node` | ported code |
| `\kpfCorrClosedCaught` | 11 | `held_node` | original code (held-out) |
| `\kpfCorrPilotCaught` | 4 | `random_targets` | original code (held-out) |
| `\kpfWnCorrDevAloneCaught` | 22 | `which_node` | ported code |
| `\kpfWnCorrDevSharedCaught` | 1 | `which_node` | ported code |
| `\wnCorrClosedSharedCaught` | 1 | `held_node` | original code (held-out) |
| `\wnCorrClosedSharedFirst` | 0 | `held_node` | original code (held-out) |
| `\wnCorrClosedFaults` | 12 | `held_node` | original code (held-out) |
| `\wnCorrClosedFirst` | 10 | `held_node` | original code (held-out) |
| `\wnCorrClosedAloneCaught` | 10 | `held_node` | original code (held-out) |
| `\wnCorrClosedAloneFirst` | 10 | `held_node` | original code (held-out) |
| `\wnCorrDevSharedFirst` | 0 | `which_node` | ported code |
| `\wnCorrDevFaults` | 28 | `which_node` | ported code |
| `\wnCorrDevFirst` | 22 | `which_node` | ported code |
| `\wnCorrDevAloneFirst` | 22 | `which_node` | ported code |
| `\wnCorrPilotSharedCaught` | 2 | `random_targets` | original code (held-out) |
| `\wnCorrPilotSharedFirst` | 0 | `random_targets` | original code (held-out) |
| `\wnCorrPilotFaults` | 4 | `random_targets` | original code (held-out) |
| `\wnCorrPilotFirst` | 2 | `random_targets` | original code (held-out) |
| `\wnCorrPilotAloneCaught` | 2 | `random_targets` | original code (held-out) |
| `\wnCorrPilotAloneFirst` | 2 | `random_targets` | original code (held-out) |
| `\wnStepClosedSharedCaught` | 12 | `held_node` | original code (held-out) |
| `\wnStepClosedSharedFirst` | 5 | `held_node` | original code (held-out) |
| `\wnStepClosedFaults` | 21 | `held_node` | original code (held-out) |
| `\wnStepClosedFirst` | 14 | `held_node` | original code (held-out) |
| `\wnStepClosedAloneCaught` | 9 | `held_node` | original code (held-out) |
| `\wnStepClosedAloneFirst` | 9 | `held_node` | original code (held-out) |
| `\wnStepDevSharedCaught` | 22 | `which_node` | ported code |
| `\wnStepDevSharedFirst` | 11 | `which_node` | ported code |
| `\wnStepDevFaults` | 39 | `which_node` | ported code |
| `\wnStepDevFirst` | 28 | `which_node` | ported code |
| `\wnStepDevAloneCaught` | 17 | `which_node` | ported code |
| `\wnStepDevAloneFirst` | 17 | `which_node` | ported code |
| `\wnStepPilotSharedCaught` | 2 | `random_targets` | original code (held-out) |
| `\wnStepPilotSharedFirst` | 2 | `random_targets` | original code (held-out) |
| `\wnStepPilotFaults` | 9 | `random_targets` | original code (held-out) |
| `\wnStepPilotFirst` | 9 | `random_targets` | original code (held-out) |
| `\wnStepPilotAloneCaught` | 7 | `random_targets` | original code (held-out) |
| `\wnStepPilotAloneFirst` | 7 | `random_targets` | original code (held-out) |
| `\sdbNumDriftAboveRows` | 6 | `betting_list` | ported code |
| `\sdbNumDriftBetBest` | 14 | `betting_list` | ported code |
| `\sdbNumDriftCand` | 113 | `betting_list` | ported code |
| `\sdfDriftFiveFaults` | 12 | `held_sdf` | original code (held-out) |
| `\sdfDriftFiveFalseRate` | 0.15 | `held_sdf` | original code (held-out) |
| `\sdfDriftFiveCuFalseRate` | 0.98 | `held_sdf` | original code (held-out) |
| `\sdoDevBetArea` | 82 | `fourth` | ported code |
| `\sdoDevClockArea` | 66 | `fourth` | ported code |
| `\sdoHeldBetArea` | 86 | `held_sdo` | original code (held-out) |
| `\sdoHeldClockArea` | 44 | `held_sdo` | original code (held-out) |
| `\sdoDevBetDelayMed` | 2.3 | `fourth` | ported code |
| `\sdoHeldBetDelayOnsetRho` | -0.02 | `held_sdo` | original code (held-out) |
| `\sdoClockDelayOnsetRho` | -1.00 | `held_sdo` | original code (held-out) |
| `\sdoDevOnsetMinMin` | 9.9 | `fourth` | ported code |
| `\sdoDevOnsetMaxMin` | 15.1 | `fourth` | ported code |
| `\kpaaTreDelayStepOneMedianOne` | 26 | `creeps` | ported code |
| `\hStepOne` | 95 | `development` | ported code |
| `\hNestStepOne` | 91 | `development` | ported code |
| `\hNestDriftOne` | 82 | `development` | ported code |
| `\hBaseMedSixth` | 5 | `development` | ported code |
| `\hDriftLeadBetTen` | 25.75 | `development` | ported code |
| `\hDriftLeadBetSat` | 29 | `development` | ported code |
| `\qnStepOnePreInjFirst` | 3.3 | `which_node` | ported code |
| `\qnCorrOneDummyInjFirst` | 21 | `which_node` | ported code |
| `\qnCorrOneDummyCleanInjFirst` | 12 | `which_node` | ported code |
| `\qnCorrOnePreInjFirst` | 7.9 | `which_node` | ported code |
| `\qnDriftOneCaught` | 23.25 | `which_node` | ported code |
| `\rrqStepOneStrict` | 21 | `held_union` | original code (held-out) |
| `\rrqStepOneStrictCalib` | 9 | `held_union` | original code (held-out) |
| `\rrqStepSimpleStrict` | 13 | `held_union` | original code (held-out) |
| `\rrqCorrOneStrict` | 3 | `held_union` | original code (held-out) |
| `\rrqDriftOneStrict` | 11 | `held_union` | original code (held-out) |
| `\rrqStepTopVsSimpleLo` | 0.02 | `held_union` | original code (held-out) |
| `\hpuStepTopVsSimpleHi` | 29.4 | `held_union` | original code (held-out) |
| `\rrqDriftBetFalseRatePro` | 0.50 | `held_union` | original code (held-out) |
| `\rrqDriftFixedFalseRatePro` | 8.04 | `held_union` | original code (held-out) |
| `\houStepFiveArea` | 92 | `held_union` | original code (held-out) |
| `\houCorrOneAreaTiago` | 92 | `held_union` | original code (held-out) |
| `\houCorrOneAreaTiagoPro` | 19 | `held_union` | original code (held-out) |
| `\houCorrOneAreaSim` | 100 | `held_union` | original code (held-out) |
| `\sdoHeldBetCaught` | 11 | `held_sdo` | original code (held-out) |
| `\qnCorrFourPreInjFirst` | 49.8 | `which_node` | ported code |
| `\rrqCorrDevPlanted` | 24 | `deposit_runs` | the deposit |
| `\rrqCorrHeldPlanted` | 10 | `deposit_runs` | the deposit |
| `\rrqCorrHeldFaults` | 12 | `deposit_runs` | the deposit |
| `\aTreCountDevelopmentShams` | 14 | `deposit_runs` | the deposit |
| `\kpaaTreTailCorrFourInTailOne` | 12 | `development_analysis` | analyses of the authors (development) |
| `\kpaaTreTailCorrFiveInTailOne` | 13 | `development_analysis` | analyses of the authors (development) |
| `\aseiLeadCpuTiago` | 6.2 | `development_analysis` | analyses of the authors (development) |
| `\sdoDevBetDelayOnsetRho` | -0.34 | `development_analysis` | analyses of the authors (development) |
| `\dcpRowShare` | 1.3 | `deposit_count` | the deposit |
| `\dlcCreepStepDummyDetectedMax` | 4 | `creeps` | ported code |
| `\dlcCreepStepDummyDetectedMin` | 1 | `creeps` | ported code |
| `\dlcCreepStepDummyRuns` | 9 | `creeps` | ported code |
| `\dlcDevCorrOneDetected` | 25 | `detected` | ported code |
| `\dlcDevStepFirstStrictDetected` | 39 | `detected` | ported code |
| `\dlcHeldCorrOtherMaxDetected` | 6 of 12 | `held_detected` | original code (held-out) |
| `\dlcHeldCorrSimpleDetected` | 5 | `held_detected` | original code (held-out) |
| `\dlcHeldDriftBetDetected` | 12 | `held_detected` | original code (held-out) |
| `\dlcHeldDriftFiveDetected` | 3 | `held_detected` | original code (held-out) |
| `\dlcSdoHeldBetDetected` | 12 | `held_detected` | original code (held-out) |
| `\dlcWnCorrClosedDetected` | 11 | `held_detected` | original code (held-out) |
| `\dlcWnCorrDevDetected` | 25 | `detected` | ported code |
| `\dlcWnCorrPilotDetected` | 4 | `held_detected` | original code (held-out) |
| `\dlcWnStepClosedDetected` | 21 | `held_detected` | original code (held-out) |
| `\dlcWnStepDevDetected` | 39 | `detected` | ported code |
| `\dlcWnStepPilotDetected` | 9 | `held_detected` | original code (held-out) |

The code also writes macros that are not in the table above, among them these 28: `\AtwoBandAll`, `\AtwoBandAllTot`, `\AtwoBandCorr`, `\AtwoBandCorrTot`, `\aseiBetHours`, `\aseiBetRateAllSix`, `\aseiBetRateAllSixth`, `\aseiBetRateAllThird`, `\aseiBoundOne`, `\aseiOnePhaseRateAllOne`, `\aseiOnePhaseRateAllSixth`, `\aseiStartTermOne`, `\hCleanHoursMax`, `\hCleanHoursMin`, `\hNumFitBoots`, `\hNumFitLabels`, `\hNumFitRun`, `\hStepFirstStrictCaught`, `\hpuStepOneNotCounted`, `\kccNumBelow`, `\kccNumLevel`, `\kccNumPairs`, `\numCorrFaultsDummy`, `\numRealNodeFaults`, `\numRealNodeMoveGroup`, `\numStepNameFree`, `\sdfDriftFiveCaught`, `\sdfDriftFiveCuCaught`.

## The comparison of the column sets

The detectors of Table V whose column set is a free choice are judged again with every wider set of per-node and per-process columns: the Mahalanobis distance per node in the Step, the gradient-boosted trees, the dense autoencoder and the PCA of the window vector in the Broken Correlation, and the Mahalanobis baseline without scaling in both classes. The sets are fixed in `ros2_anomaly/detectors/broken_correlation/column_sets.py`: S0 the 13 columns of the paper, S4 15, S3 16, S1 20, S2 23; in the lanes of the scheduler the six ratios come with every set. The other detectors read columns fixed by the model. The configurations stay those chosen with 13 columns.

The column switch. `BENCH_SET` chooses the set (`v1_launch` is S0, the default, and with it every number of the paper stays the same); `python -m ros2_anomaly.alarms.moving_reference --model NAME --dataset NAME --column-set S1 --out DIR` (or `python -m ros2_anomaly.reproduce.column_sets score ...`) scores one model with a set, a lane model with `--plan PLAN`. The judgement and the unit choices of every set are those of the Step and Broken Correlation stages run on the scores of that set: for the Step the complete table of `reproduce/step.py` (unit, procedure, units in the folds) and the reading of the procedure, except the reported unit of the Mahalanobis baseline with 13 columns, which is the one of Table V, `K36 (fixed_thresholds)` (the command stops on another), so that its row with 13 columns is the row of Table V, while the wider sets choose the unit in the set; for the Broken Correlation the nested choice with strict inner judgements of `reproduce/correlation.py` (`nested_strict_per_model.csv`), and for the Mahalanobis baseline the nested choice of its model without strict inner judgements, as in the supplement. The trees, a bench family trained fold by fold, are scored with every set by their bench script under `BENCH_SET`, for the configurations trained on the three machines and on each machine; the configuration trained on the two robots was scored with 13 columns only, so their nested area with the definition of Table V, where a fold chooses it, is given in `table_iv_nested.csv` and printed without an interval, and the table uses the nested choice among the configurations scored with every set.

`rebuild` takes one folder per set, `SETS/<set>/choices.csv` (fault_class, entry, value reported or nested, fold, unit, judgement: the per-recording judgement of the unit, relative to the folder), and writes `numbers/numbers_per_set.csv`, `numbers/differences_from_s0.csv`, `report/numbers_column_sets.tex` (the `\kcc` macros), `report/macro_sources.csv` and `report/tab_columnsets_k1.tex`. The interval of a difference from S0 is the one of the rest of the paper: the sessions resampled with replacement inside every machine, 20,000 resamples, seed 20261126, the same weights for the set and for S0.

| macro or table | value | where |
|---|---|---|
| `\kccNumPairs`, `\kccNumLevel`, `\kccNumBelow` | 24, 22, 2 | the paper: pairs (entry, wider set), those whose interval of the nested difference holds zero, those below zero |
| `\kccCorrTreesThirteenNestTabIV` | 4 | the supplement: the nested area of the trees with the definition of Table V |
| `tab:columnsets-k1` | | the supplement: detected and false alarms at one false alarm per hour, harmonic and per-machine area, nested area and its difference from 13 columns with the interval, per entry and set |

Checked for this version, on the development data and the processor only: with the switch at S0, the scores of the Mahalanobis baseline on the simulation dataset are the same bit for bit as the scores of the comparison (51 runs, 10,590 rows, 323,128 node cells), and with S1 the same bit for bit as its S1 scores; from the saved per-recording judgements and unit choices of S0 to S4, `rebuild` gives back the 368 `\kcc` macros of the comparison, value by value, and the table byte for byte.

## Notes on the paper

- `\hTgtCorrFourA` and `\hTgtCorrFourB`, which the code writes and neither the paper nor the supplementary material prints, are still counted with the culprit among the first five nodes, and so is the pre-registered success of the randomly drawn targets (`\anoveStepSuccess`, `\anoveCorrSuccess`), as the paper defines it: a run succeeds when a node of the culprit process enters the first five and none was there before the fault (`pilot_success` and `rise` of `evaluation/attribution.py`). Every other number of the paper on the development sessions that depends on the culprit uses the culprit ranked first (`configs/alarms/culprit_rank.yaml`). For the held-out numbers of the Slow Drift entries that read the saturation attributor, see the note on the attributor below. `\aTreCreepStepOneStackCaughtOne` is the number of creeps on /move_group (column `creep` of the creeps table), not the catches with the right node that a macro of the same family counts; the two values coincide.
- For a detector that depends on a seed, and for the betting, the counts are means over four repetitions. The code writes them unrounded, and the paper may print them rounded to the unit: `\hDriftLeadBetTen` 25.75, `\qnDriftOneCaught` 23.25, `\aseiWarnedCpuTiago` 0.75 and the Detected and Localized cells of such entries in Tables V and VI. The paper may also print an area rounded to the unit, such as `\hpuCorrOne`, which the code writes as 40.8.
- Table III prints the usable hours of the blocks (`hours_usable` in `blocks.tsv`); the hours recorded, `hours_recorded`, sum to 52.3, 33.5 and 54.9.
- In Table VI the T / P / S cell of the learned column pairs prints the area of the TIAGo Pro, 0.21, as `<1`, and the harmonic mean of the row, 0.63, as 1: rounded to the unit the cell would print 0, from which the harmonic mean would not follow. The area is 0.21 because the three failures of the TIAGo Pro are detected and localized only at the threshold for six false alarms per hour, which realizes 5.95 per hour there ([Numbers of the text that are not macros](#numbers-of-the-text-that-are-not-macros)): the staircase has height one only from 5.95 to 6 false alarms per hour, on the logarithmic axis from 1/6 to 6.
- The `\rrq` macros of the held-out sessions are counts and rates of the union of the held-out sessions written by the original code for each machine, summed over the three machines: the faults detected at one false alarm every six hours by the first entry of each class (for the Step with its gated thresholds, `\rrqStepOneStrict`, and with calibrated thresholds on the same runs, `\rrqStepOneStrictCalib`), by the Mahalanobis baseline of the Step, and the false alarms per clean hour of the time to exhaustion on the TIAGo Pro at the threshold for one per hour, with the betting and with calibrated thresholds, written with two decimals (0.503 and 8.045). `\rrqStepTopVsSimpleLo` (0.0197) is the lower end of the interval by session of the difference of held-out area between the first Step entry and the Mahalanobis baseline, whose upper end is `\hpuStepTopVsSimpleHi`. The supplementary material gives these counts at the four thresholds ([`supplement/README.md`](supplement/README.md)).
- `\kpaaTreTailCorrFourInTailOne` and `\kpaaTreTailCorrFiveInTailOne` are the broken correlations that the fourth and the fifth entry of the class (the dense autoencoder and the PCA of the window vector) localize at one false alarm per hour on the development sessions only with an alarm that begins in the 30 s after the fault ends, the recovery tail that the detection rule allows; computed by the authors from the per-recording judgements of the two entries and their alarm windows.
- `\aseiLeadCpuTiago` is the median, over the four processor ramps of the TIAGo, of the lead of the betting at one false alarm per hour (the mean over the seeds of each ramp), in minutes; the authors computed it in the summary of the ramps whose port is `ramp_table` of `reproduce/drift_betting.py` (row TIAGo and processor, median of the mean lead), a cell that the checks of the port did not compare.
- The original code judged the held-out sessions with the answer of the saturation attributor counted right when the culprit node was among the first five nodes of its ranking, in which every node takes the share of its process (`sat_att_node_K5`); since version 1.0.3 this repository counts it right only when the culprit process is ranked first (`sat_att_proc_K1`), as the paper defines it ([`CHANGELOG.md`](CHANGELOG.md)). The answer of the attributor is the one judged for a detector that ranks no node, and for every detector on a saturation outside the graph, where the only right answer is a process outside the graph under both criteria. On the development sessions the two criteria give the same judgements for every entry of the paper. The held-out sessions were not judged again: their Slow Drift numbers that read the attributor count an in-graph saturation as localized when the culprit node was among the first five. They are those of the entries and controls that rank no node: the time to exhaustion with the betting and with calibrated thresholds, also judged from the fourth minute, the robust z-score, the Theil-Sen slope with the betting and with the cumulative sum, the clock control, and the alarms placed at random (`\sdoHeldChanceCaught`). In the paper they are the Localized cells and the areas of those rows of Table VI, the held-out macros of the families `held_union`, `held_sdo` and `held_sdf` that count localized saturations or are areas built from them, and the sentences that quote them. The planted node of an in-graph saturation is alone in its process, so a culprit process ranked first also puts the culprit node first: with the first place these counts and areas could only stay the same or fall, by an amount that was not measured.
- `\kpaaFiveNestCorrFloor`, 44.8 in the supplementary material, is the nested area of the Mahalanobis baseline of the Broken Correlation (the unit `mahalanobis_node_plain@moving24`) with nothing from the judged fold, as the nested areas of the entries of the class: in each fold k the alarm rule (cumulative sum, 2 of 3, 3 of 6 or 1 of 1) is chosen by the harmonic mean of the areas on the other four folds, computed from the inner judgements without fold k, whose thresholds are calibrated without the judged fold; the rule chosen is judged out of sample on fold k, and the areas of the machines are combined by their harmonic mean. The rules chosen in the five folds are 1 of 1, 2 of 3, 2 of 3, 1 of 1 and 1 of 1, and the value is 44.77. The authors computed it with a script that this release does not hold. `python -m ros2_anomaly.reproduce.correlation shortlist` writes the inner judgements of this unit with the four rules, but computes the nested area with nothing from the judged fold only for the entries of the shortlist (`nested_strict`); the reports stage writes for the baseline the nested area with the inner-fold thresholds also set on the judged fold, 41.37, marked ‖ (`nested_area_loose` of `data/all_models_broken_correlation.csv`).
- `\sdoDevBetDelayOnsetRho` is the Spearman rank correlation, over the saturations of the development sessions warned by the time to exhaustion with the betting judged from the fourth minute, between the delay of its alarm from the start of the ramp and the time of the start of the ramp from the start of the recording; a descriptive measure, computed by the authors on the judgement of `reproduce/drift_from_fourth_minute.py`.
