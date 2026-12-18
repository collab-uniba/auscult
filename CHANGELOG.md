# Changelog

The repository has one version, given by its tags. Each of its two components keeps the version of its Python package, written below for every version of the repository.

## 1.0.4 (2026-12-18)

Documentation only: no code, configuration or test changes (the two `pyproject.toml` change only their documentation link), and the two components keep the versions of 1.0.3. The entry of 1.0.3 says that no number of the paper changes. That holds for the development sessions, where the two criteria of the saturation attributor give the same judgements for every entry of the paper. The held-out sessions were judged by the original code, which counted an in-graph saturation as localized by the attributor when the culprit node was among the first five of its ranking (`sat_att_node_K5`), and they were not judged again: their Slow Drift numbers that read the attributor follow that criterion, not the culprit process ranked first. The documentation now says so wherever it speaks of the criterion, of the held-out side or of every number of the paper, and `supplement/` follows the source of the supplementary material corrected on 18 December.

| component | folder | Python package | version |
|---|---|---|---|
| collector | `collector/` | `ros2-runtime-collector` (import `ros2_collector`) | 2.2.0 |
| analysis | `analysis/` | `ros2-anomaly` (import `ros2_anomaly`) | 1.2.1 |

### The criterion of the saturations and the held-out side

- `REPRODUCE.md`, notes on the paper. The first note said that every number of the paper except `\hTgtCorrFourA` and `\hTgtCorrFourB` uses the culprit ranked first. It now says that the paper no longer prints those two macros, that the pre-registered success of the randomly drawn targets keeps its own top-five criterion, as the paper defines it, and that every other number of the paper on the development sessions that depends on the culprit uses the first place; for the held-out sessions it points to the note on the attributor. That note names the held-out entries and controls that follow the top-five criterion (every Slow Drift detector that ranks no node, also judged from the fourth minute, and the alarms placed at random) and the numbers of the paper that come from them, and says that the first place could only keep them or lower them.
- `REPRODUCE.md`: the provenance of the original code, the table of what can be computed again and the row of the alarms placed at random point to that note.
- `README.md` (the research questions, What can be reproduced, Versions), `docs/analysis/archive_and_reproduction.md`, `docs/analysis/held_out.md`, `docs/analysis/judging.md`, `docs/analysis/alarm_methods.md` and `supplement/README.md` say which criterion the held-out sessions were judged with. `archive_and_reproduction.md` said that the tag gives the numbers of the paper as the earlier versions did, and that the path from the deposit gives every number the paper prints: the first holds for the development sessions, the second for the cells of the five rows of Table V.
- The held-out sessions are the sessions whose telemetry was kept out of every fit and calibration: the schedule of their runs entered the median wait that sets the end of the fixed reference window of the two-hour clean recordings (`REPRODUCE.md`, `docs/index.md`).

### The supplementary material

- `supplement/supplement.tex` has the three sentences corrected in the source of the authors: the localizer reports a process outside the graph when no process explains half of the growth and at least half of it is left unexplained, as `evaluation/attribution.py` decides; the take delay instead of the take latency; and, at the end of the paragraph on the judgement without the cue of the position, the judgement of the time to exhaustion from minute 4 that the paper reports, with its areas on the development and the held-out sessions.
- That sentence prints two macros that the supplement did not print before, in a new file, `numbers/fourth_minute.tex`: `\sdoDevBetArea`, 82 on the development sessions (family `fourth`), and `\sdoHeldBetArea`, 86 on the held-out sessions (family `held_sdo`), counted with the culprit node among the first five of the attributor. The 51 tables and the other 328 macros are the same, byte for byte, and the supplement builds to 36 pages with no undefined reference.
- `supplement/README.md`: 330 macros in eight files, and the sources of the new file.

### Data access and what this release does not compute

- `README.md` and `REPRODUCE.md` say that the files of the deposit are restricted until the paper is accepted, how reviewers obtain access, that without them only the numbers that come from the configuration can be checked, and which numbers this release does not compute: those of the held-out sessions and of the randomly drawn targets, four development macros and one number of the supplementary material from analyses of the authors, and the shares of callback occurrences that the binding of the trace resolves, 83%, 95% and 99%.
- `README.md`, `REPRODUCE.md`, `docs/index.md`, `docs/analysis/index.md`, `docs/analysis/archive_and_reproduction.md` and `analysis/README.md` say that `REPRODUCE.md` maps every number to its provenance, and to a command where this release computes it. `docs/analysis/archive_and_reproduction.md` no longer says that every result of the paper is computed from the aggregates: the binding shares were measured when the sessions were decoded.

### Other corrections

- `REPRODUCE.md`, numbers of the text that are not macros: the candidates judged on each class at the opening of Section VII, 115, 117 and 113 (`\numStepCand`, which the paper does not print, the model catalogue and `\sdbNumDriftCand`).
- `REPRODUCE.md`, checked from a fresh clone: what version 1.0.4 ran again, with the same results as 1.0.3.
- `REPRODUCE.md`, numbers of the text that are not macros: two rows more, for two sentences of Section VIII of the paper. What the corrected process columns of two nodes of the TIAGo change in Table V comes from an analysis of the authors on the development sessions, which this release does not compute; the reference prefix of the two-hour clean recordings moves by one to three windows when the median wait includes the held-out sessions (`configs/launch/long_clean_prologue.json`).
- The context-switch columns `vol_ctx_per_s` and `invol_ctx_per_s` count the main thread of the process only, because psutil reads them from `/proc/<pid>/status`: the limits of the collector (`collector/README.md`) and the table of the columns (`docs/collector/DOCUMENTATION.md`) say so. The collector does not change.
- The archives of the deposit take 5.1 GB, not 4.8, and the files that `REPRODUCE.md` downloads about 280 MB (`REPRODUCE.md`, `docs/analysis/deposit.md`).
- Version 1.0.4 in `README.md`, `CITATION.cff`, the documentation links of the two `pyproject.toml` and the links of the site to the tag `v1.0.4`. `tools/check_links.py` still resolves against the working tree only the links at the tag `v1.0.3`; the links at `v1.0.4` were checked for this version with a copy of it that reads that tag.

## 1.0.3 (2026-12-17)

The saturation attributor answers with the first place of the process, as the paper defines it; the supplementary material enters the repository as LaTeX source; `REPRODUCE.md` follows the paper as it cites version 1.0.2. No number of the paper changes: on the development sessions the two criteria of the attributor give the same judgements for every entry of the paper, the reports stage gives the same files as 1.0.2, byte for byte, and so does the development chain except three outputs of `which_node`, which change in two rows that the paper does not print; the Slow Drift rows of the path from the deposit are the same.

| component | folder | Python package | version |
|---|---|---|---|
| collector | `collector/` | `ros2-runtime-collector` (import `ros2_collector`) | 2.2.0 |
| analysis | `analysis/` | `ros2-anomaly` (import `ros2_anomaly`) | 1.2.1 |

### Analysis 1.2.1

- The saturation attributor (`evaluation/attribution.py`) counts its answer right (`sat_correct`) when the process it ranks first, the one whose growth explains the largest share of the growth of the machine, is the culprit process (`sat_att_proc_K1`), as the paper says. Up to 1.2.0 it was right with the culprit node among the first five (`sat_att_node_K5`), which the attributor still writes beside it. The pre-registered test of the randomly drawn targets keeps its own criterion, the culprit process among the first five (`pilot_success` and `rise`). The answer reaches the judgements of the Slow Drift through the bench files (`reproduce/test_road.py`, `reproduce/development_bench.py`): for the detectors that rank no node, and for the saturations outside the graph, whose answer does not change. On the 29 saturations of the development sessions it changes in 3 of 7,954 windows, in two saturations of the planted node in simulation where its process is second; the judgements of the paper do not change, and of the 196 judgements of the 32 candidates that read the attributor (every fixed rule, the betting and the betting with calibrated thresholds) two change, both of the score ensemble of the masked network with the learned cumulative sum and the cost, which the paper does not print: its areas do not change, and its nested area changes only in simulation, from 5.3 to 5.2, with the harmonic mean at 0 before and after. Tests pin both criteria (`tests/evaluation/test_saturation_attributor.py`).
- `reproduce/which_node.py` counts the culprit process first for the Slow Drift as for the other classes: a catch with the right node whose culprit process is ranked first in the window of the alarm, by the detector or, for a detector that ranks no node, by the attributor; a saturation outside the graph keeps the answer of the attributor. Up to 1.2.0 it took the right node of the judgement it reads, which on the judgements of the launch counted the culprit among the first five. Two rows change: the voting ensemble, now 14 faults with the process first and area 20.1 at one false alarm per hour, as the supplementary material prints (`\fncDriftFiveDevProcFirst`, `\fncDriftFiveDevAreaProcFirst`; 16 and 20.6 before), and the masked autoencoder with one network for all the nodes, the entry without names of the launch list, now 15 and 25.6 (`\fncDriftFreeDevProcFirst`, `\fncDriftFreeDevAreaProcFirst`; 16.25 and 31.9 before), which neither the paper nor the supplement prints. No other output of `which_node` and no macro of the paper changes. Tests pin the first place (`tests/reproduce/which_node/test_which_node.py`).

### REPRODUCE.md

- The note on Table VI says that the T / P / S cell of the learned column pairs prints the area of the TIAGo Pro, 0.21, as `<1`, and the harmonic mean of the row, 0.63, as 1, and why the area is 0.21.
- The table of the numbers of the text that are not macros gives the sentence of Section VII-A on the learned column pairs, which detect the three failures of the TIAGo Pro only at the threshold for six false alarms per hour, with its counts per threshold.
- The check from a fresh clone says what version 1.0.3 ran again, and which three outputs of `which_node` change.
- The notes on the paper define the nested area of the Mahalanobis baseline of the Broken Correlation with nothing from the judged fold, 44.8 in the supplementary material, which the authors computed and the code does not write.

### The repository

- `supplement/` holds the LaTeX source of the supplementary material, with the 51 tables it inputs and the 328 macros it prints; the PDF is built from it and is not kept in git. `supplement/README.md` gives every table by its label with the command or the provenance of its cells, the three labels merged into others, the new key `tab:key`, the cells that the supplement prints differently from the tables of the code, and the source of every macro.
- `docs/analysis/judging.md` says that the rates of the betting against its bound use 10,000 resamples.
- `tools/check_private_locations.py` also reads the `.tex` files.
- Version 1.0.3 in `README.md`, `CITATION.cff` and the links of the site to the tag `v1.0.3`.

## 1.0.2 (2026-12-16)

`REPRODUCE.md` follows the revised Sections VII and VIII of the paper, and the code writes the new tables of the supplementary material that come from the development sessions. No number of the paper changes: the development chain and the reports stage of `REPRODUCE.md` give the same files as 1.0.1, byte for byte, and no module that computes the scores, the bench files, the judgements or the rows changes.

| component | folder | Python package | version |
|---|---|---|---|
| collector | `collector/` | `ros2-runtime-collector` (import `ros2_collector`) | 2.2.0 |
| analysis | `analysis/` | `ros2-anomaly` (import `ros2_anomaly`) | 1.2.0 |

### REPRODUCE.md

- The table of every macro lists the 154 macros that the paper prints: 23 more (the counts at the strictest threshold, held-out areas and rates quoted in the text, the counts of the broken correlations on the planted node and of the fault-free runs, and numbers of the supplementary material that the text quotes), and 61 fewer, which the paper no longer prints.
- A fourth provenance, the analyses of the authors on development outputs, for the four development macros that the code of this repository does not write; each is defined in the notes on the paper.
- New sections: the counts of runs from `runs.tsv` of the deposit (the step faults, the creeps, the fault-free runs, the broken correlations on the planted node), and the threshold stability on the development sessions. The table of the numbers of the text that are not macros gives those of the revised Sections VII and VIII.
- The notes on the paper say why the T / P / S cell of the learned column pairs in Table VI prints 0.2, and what the new held-out macros sum.
- The check from a fresh clone says which version ran which commands.

### Analysis 1.2.0

- `python -m ros2_anomaly.reproduce.threshold_stability` (new): for an entry, on the bench files of the development sessions, the calibrated thresholds of every machine with the calibration of Table V (four folds) and with the nested one (three folds), their smallest, median and largest value over the folds and their ratio; with `--leave-out`, the four-fold calibration without the named runs, the faults detected and the false alarms with both, and the largest clean decision score of every recording; with `--table`, the two tables of the supplementary material. Eight tests on the synthetic bench of the Step tests; the four-fold thresholds are those of the judgement of the Step on that bench.
- The reports stage and `reports/tables/development.py` take `--all-measures-at-k`: the tables of every detector are written again, with AUP@k and AUR@k after AUF1@k, under `supplementary/tables/`. Without the option every file is the one of 1.1.1, byte for byte.

### The repository

- `supplement/README.md` says what the tables of every detector print, which command writes the new tables of the supplementary material, and where the interval of the gain of the gated thresholds comes from.
- Version 1.0.2 in `README.md`, `CITATION.cff` and the links of the site to the tag `v1.0.2`.

## 1.0.1 (2026-12-15)

Corrections after three independent evaluations of the artifact at 1.0.0. No number of the paper changes: the development chain and the reports stage of `REPRODUCE.md` give the same files as 1.0.0, and the five rows of Table V from the deposit are computed by the same code.

| component | folder | Python package | version |
|---|---|---|---|
| collector | `collector/` | `ros2-runtime-collector` (import `ros2_collector`) | 2.2.0 |
| analysis | `analysis/` | `ros2-anomaly` (import `ros2_anomaly`) | 1.1.1 |

### Statements about the held-out sessions

- `README.md`, `REPRODUCE.md`, `docs/index.md`, `docs/analysis/held_out.md`, `docs/analysis/archive_and_reproduction.md`, `supplement/README.md`, the first line of the four frozen configurations of `configs/alarms/` and the docstrings of the held-out side said that the held-out sessions were judged once, that no choice had seen them, or that the choices were fixed before they were judged. They now say what holds: no model was fitted and no threshold calibrated on the held-out sessions, and the paper reports their judgement made with everything frozen.
- `REPRODUCE.md` lists the macros with the value the code writes, and says where the paper prints a value rounded; it no longer states how many macros, tables and figures the paper prints.

### Data access

- The files of the data deposit are restricted until the paper is accepted. `README.md`, `REPRODUCE.md`, the READMEs of the two components and the pages on the deposit say so, and how reviewers obtain access: through the access link provided with the submission, or on request to the corresponding author. `REPRODUCE.md` gives the size of the downloads and of the unpacked data.

### Collector 2.2.0

- The packaged defaults are the configuration of the recorded sessions, the values of the shipped `config.yaml` (ten-second windows, disk mode, output schema 2, the twelve tracepoints with `rmw_take`); a test checks that the two agree. Live mode and schema 1 stay available through the configuration file.
- New sessions write a generic English statement of their clock under `clock_sorgente`, instead of the Italian sentence about the robots of the study; the key is unchanged and no reader parses the value. The postprocess decodes a recorded session byte for byte as 2.1.2 does.
- The reasons of a session without trace are shown in English on the screen and in the log, while `session_info.json` keeps the values of the recorded sessions; `--version` prints `ros2-collector`; `AGG_COLUMNS_V2`, the 43 columns of schema 2, is exported.
- The README gives one place for the two ways of running the collector (installed as a tool, or from the source folder with the robot scripts), how to check that `tracetools` emits events, and commands that use the environment they install.

### Analysis 1.1.1

- `ros2_anomaly/config.py` imports `tomllib` from the `tomli` package on Python 3.10, so the injectors that `robot/run_block.sh` starts with the `python3` of Ubuntu 22.04 import again; without either, only reading a paths file fails, with the reason. `robot/requirements-robot.txt` names the packages of the robot side, and `scripts/check_robot_python.py` checks it on Python 3.10.
- `data/build_launch_dataset.py` refuses a deposit folder that holds blocks outside the development sessions, naming them, instead of putting held-out sessions into the folds of the development sessions; `perimeter dataset` refuses such a dataset with the blocks outside development instead of ending in a traceback, and refuses a dataset outside the registry with a reason when the campaign datasets are not configured. On the development blocks the build is the same, byte for byte.
- The aggregate of a session recorded by the collector is read without the private table of legacy names: `configs/schema/collector_names.tsv` maps the two columns and the tokens of `attribution_source` that the collector writes to the public names, and every other name maps to itself. The aggregates of the deposit are read unchanged. A new page, `docs/analysis/own_system.md`, shows how to score sessions of one's own system, with a tested example, and lists what the pipeline of the paper needs for a new machine.
- The command line of the name-free mechanism M8 (`main`) named its local dict like the function that builds it and stopped with `UnboundLocalError` before reading a run; the launch ran M8 through `evaluate_run`, which does not change. The sequential forecaster of the Slow Drift stops with the reason, instead of a `NameError`, on a training set smaller than one batch with two or more epochs.
- The notes of the model catalogue are in English, without references to unpublished documents or to people; the fields that the plans of the launch copy or split stay as they ran, and every plan function that reads an entry gives the same result.
- `python -m ros2_anomaly.data.dataset_table` says what is missing when the folder is not a deposit. `slow-drift-adapter --help` names itself.
- `make lint` runs ruff, pinned in `requirements-dev.txt`, with the rules that are enforced (syntax errors and the pyflakes errors that stop a module), and CI runs it. The pre-commit hooks no longer rewrite the two modules that other modules check by md5, and `.gitattributes` keeps their bytes, and those of `frozen/`, on every checkout.
- `frozen/SANITIZATION.tsv` no longer gives the SHA256 of each original line, and `frozen/SHA256SUMS.original` is no longer published: both let a reader confirm a guess of a private location. The authors keep them. `frozen/SHA256SUMS` and the logic digests are unchanged.
- The manifests of the ROS 2 packages declare `python3-yaml`, `python3-pytest` and `python3-dev`; `scripts/setup_env.sh` is executable.

### The repository

- CI builds the three ROS 2 packages with colcon and runs the 19 tests of the background scenario, builds the C++ aggregator of the collector with its test, and runs the collector tests on the `python3` of the `ros:humble` image (`tools/ci_ros2_humble.sh`); it checks the robot side on Python 3.10 and lints the analysis.
- The regression tests of the analysis are bit for bit on a machine that computes like the reference one (numpy 1.26.4 with its AVX-512 dispatch, OpenBLAS on `Cooperlake` or `SkylakeX` kernels) and, elsewhere, compare with the values and arrays of the reference machine within a stated tolerance (`analysis/tests/README.md`); the test of the historical `l_max=16` defect breaks the ties of the perfect detector by position. The suite passes with numpy limited to AVX2 and to `AVX512_SKX` and OpenBLAS on `Haswell`, `Zen` and `SkylakeX` kernels. CI prints the processor, the dispatch of numpy and the BLAS before the tests. No module of the package changes.
- `tools/check_private_locations.py` and the privacy tests hold only generic forms of a private location; the exact names are read, before a release, from a file outside the repository (`AUSCULT_PRIVATE_PATTERNS`).
- `CITATION.cff` cites the paper as submitted, without a venue. `THIRD_PARTY_NOTICES` gives the license of the functions of `vus_pr.py` ported from TSB-AD (Apache License 2.0).
- `REPRODUCE.md` says what the path on two GPUs needs that this release does not give, the times of the path from the deposit with the commands as written and in parallel, the installation time from an empty pip cache, and the expected warnings; `README.md` names the stages that are library functions only.

## 1.0.0 (2026-12-14)

The version of the paper "Runtime Monitoring of Gray Failures in ROS 2-Based Robotic Systems". It brings the collector and the code of the analysis, which were released before in two repositories of their own, into one repository with a new history.

| component | folder | Python package | version |
|---|---|---|---|
| collector | `collector/` | `ros2-runtime-collector` (import `ros2_collector`) | 2.1.2 |
| analysis | `analysis/` | `ros2-anomaly` (import `ros2_anomaly`) | 1.1.0 |

The data are version 2.0.0 of the deposit on Zenodo, DOI 10.5281/zenodo.25203650.

### Collector 2.1.2

- The code of 2.1.1. The documentation moved to `docs/collector/` of the repository, and the two messages that name it (the start without a configuration file, a session with the names of the deposit) and the test that reads the table of the 43 columns follow it.
- The README gives the tests without ROS 2 and the place of the collector in the repository; the metadata of `pyproject.toml` point to this repository.

### Analysis 1.1.0

- The code of 1.0.3 without the material of a second study that the paper does not report: its scoring, its tables, its frozen code, its tests and its pages. The stage dispatcher (`reproduce/stages.py`) lists the stages that remain; `reproduce/held_out_drift.py` and `reports/five_best.py` no longer carry the branches and the tables of that material.
- The role of the blocks of the perimeter of the launch that belong to that study is called `reserved`; the anchors of `configs/launch/` (the sha256 of the perimeter and of the fold assignment) are computed again with the functions of the package. No number of the paper changes: from the same inputs, the development chain and the reports stage give the same files, byte for byte, as version 1.0.3.
- `python -m ros2_anomaly.data.dataset_table DEPOSIT` prints Table III and the dataset counts of the text from `blocks.tsv` and `runs.tsv` of the deposit, and with `--two-nodes` the share of the rows of the two nodes of the TIAGo whose process columns belong to another process.
- The robot scripts find the collector in `collector/`, next to `analysis/`, unless `COLLECTOR_DIR` says otherwise.
- The tables are numbered as in the paper: I the columns, II the fault catalogue, III the dataset, IV the detectors of the shortlists, V the development sessions, VI the held-out sessions, VII which node.

### Tests on clean machines

- The tests put the folder of the interpreter that runs them first on `PATH` (`analysis/tests/conftest.py`): the robot scripts they start call `python3`, which must find PyYAML.
- The digest tests of the learned column pairs are bit for bit on the OpenBLAS kernels of the reference machine and, on other kernels, compare the arrays with those of the reference machine (`analysis/tests/alarms/correlation/data/learned_pairs_reference.npz`) within 1e-5 of the largest value of each array.
- The tests that run the executor of the launch set the guard of the local MLflow store to zero, as they already did for the guard of the campaign disk.
- No module of the analysis or of the collector changes.

### The repository

- `README.md` maps the research questions, the tables and the figures of the paper to the code and the commands; `REPRODUCE.md` maps every number, table and figure, with the Detected counts of the paper and the numbers written in its text.
- One documentation site for both components (`mkdocs.yml`, `docs/`), one `CITATION.cff`, one license, one set of contribution rules and one configuration of pre-commit, which never rewrites `analysis/frozen/` or `collector/tools/rclpy_tracing/rclpy_tracing.py`.
- `.github/workflows/ci.yml` runs the tests of both components on the processor, builds the site and runs the checks of `tools/` (relative links and anchors of the Markdown files, private locations).
- `supplement/` receives the supplementary material of the paper at release.
- The prose uses the words of the paper: session, planted node, fault-free run, held-out sessions, randomly drawn targets.
- [Identifiers kept from the recordings](docs/identifiers.md): every Italian identifier that the code keeps, because the recorded data, the deposit, the catalogues and the output schema of the collector carry it, with its meaning and where it appears, and the Italian text that stays as data. The free text of the model catalogue that no code reads is translated into English.

## Earlier history of the components

These versions were released in the two earlier repositories, which the authors keep; their tags are not in this repository.

### Analysis

- **1.0.3.** Install from `requirements-lock.txt` with PyTorch in its own file (`requirements-cuda126.txt`, the build of the paper, or `requirements-cpu.txt`), every file with `--no-deps`. The launch datasets rebuilt from the deposit are recognised by their fingerprint (`configs/launch/deposit_datasets.json`), and the two-hour clean recordings take the end of their fixed reference window from `configs/launch/long_clean_prologue.json`. The path from the deposit to the rows of Table V on the processor: `reproduce.development_bench`, `reproduce.correlation units`, `reproduce.drift judge` and `reproduce.table_row`. The generators of the held-out tables read the shortlists those runs judged from `configs/alarms/shortlist_outside_development.csv`. Documentation of the earlier Step detector, the recovery after a saturation, the admission gate and the keys of the catalogues.
- **1.0.2.** In Table V the Mahalanobis baseline of the Step keeps the rule frozen for the rows of comparison, 3 of 6 with the calibrated thresholds; `supplementary comparison-rows` stops on the judgement of another rule. The Slow Drift list of the paper (`paper_list`) next to the launch list in `configs/alarms/drift_betting.yaml`.
- **1.0.1.** The column switch for the comparison of the wider column sets (S1 to S4 next to the 13 columns of the launch, S0), and `python -m ros2_anomaly.reproduce.column_sets` for the scores of a set and the rebuild of the comparison. The default is S0: every number of 1.0.0 stays the same.
- **1.0.0.** The version that reproduces the paper: detectors, alarm methods, evaluation and the stages from the data deposit to the tables and macros of the development sessions, with `REPRODUCE.md`; the original code of the held-out runs in `frozen/`.

### Collector

- **2.1.1.** The postprocess keeps the process of the discovery against the creation session only when the process of the last `rcl_node_init` of the node has no sampled row in that window: on the TIAGo this moves `/controller_manager` and `/laser` to their processes (README, "Known issues"), and on the reference session of the TIAGo only the 182 rows of those two nodes change. Warnings when a session has the names of the deposit or the collector starts without its configuration file. Documentation of `sys=psutil_diretto`, of the creation session as a procedure, of rebuilding rows from a trace.
- **2.1.0.** The code that decoded the deposit, translated into English, with the names written to disk unchanged: on a reference session of the TIAGo, with its creation session, the postprocess gives byte for byte the output of the code that ran on the machines. `tools/rclpy_tracing` 2.0.0, the same module in English.
