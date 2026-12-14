# Changelog

The repository has one version, given by its tags. Each of its two components keeps the version of its Python package, written below for every version of the repository.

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
