# Auscult analysis: detectors, alarm methods and evaluation

This folder holds the detectors of Auscult, the alarm methods, the evaluation and the code that computes the numbers of the paper on the development sessions from the published data, in the Python package `ros2_anomaly`. It also holds the scripts and the fault injectors with which the sessions of the dataset were recorded on the robots (`robot/`, `ros2/`), because they import the injectors of the package and read its configuration. The collector that records the rows is in [`../collector/`](../collector/README.md); where every number of the paper comes from, and how it is computed when this release computes it, is in [`../REPRODUCE.md`](../REPRODUCE.md).

The detectors ask three questions of the rows, one per class of degradation:

| class | the question | what it needs to see |
|---|---|---|
| Step | has a quantity left its band? | one series, one window at a time |
| Broken Correlation | do two quantities still move together, each normal on its own? | the metric vector of a node in one window |
| Slow Drift | is a resource running out? | the succession of windows, tens of minutes of it |

This folder was a repository of its own before this one: in the comments and docstrings of the code, "the repository root" is this folder, `analysis/`, and `ros2_anomaly/config.py` finds `configs/`, `robot/` and `ros2/` from it.

## Data

The data of the paper is the Zenodo deposit [10.5281/zenodo.25203650](https://doi.org/10.5281/zenodo.25203650) (version 2.0.0, CC BY 4.0): the aggregated rows of the 77 sessions of a TIAGo Pro, a TIAGo and the TIAGo Pro in simulation, the ground truth of every run, the topic graph of every run, the block and run tables, the samples of the cost of the collector, the long clean recordings of the TIAGo Pro and the seven sessions of the TIAGo with randomly drawn targets. The raw CTF traces are not in the deposit; they are available from the authors on request. The files of the deposit are restricted until the paper is accepted, while the record and its metadata are public: reviewers obtain access through the access link provided with the submission, or on request to the corresponding author. [`data/README.md`](data/README.md) says where the deposit goes on disk.

The technical details that the paper leaves out are in the documentation, under [`../docs/analysis/`](../docs/analysis/index.md):

- [details of the collector](../docs/analysis/collector_details.md): how the collector fills a row (empty cells and zeros, the alignment of windows, events the trace can lose, the offset of resident memory, Python nodes, the take delay);
- [the cost of the collector](../docs/analysis/instrument.md) and how it is measured;
- [the archive and the reproduction](../docs/analysis/archive_and_reproduction.md): what the deposit holds for each run and block, which versions of the collector recorded and decoded the data, what can be computed again and from what, and the raw traces;
- [the fault catalogue](../docs/analysis/fault_catalogue.md): every fault type with its parameters, the ranges of its draws, its target and its seeds;
- [recording and ground truth](../docs/analysis/recording_and_ground_truth.md): how the sessions were recorded and their runs labeled;
- [common setup of the detectors](../docs/analysis/detectors_setup.md): the candidates of each class, the sliding and the fixed reference window, the columns and ratios they read and why, the per-node scale and the gate, and the betting with its bound.

## Install

Python 3.12 on Linux. In a new virtual environment, from this folder (about a minute when the packages are in the pip cache, about four minutes from an empty cache, with about 0.45 GB of downloads, two packages built from their git repositories, so `git` and access to github.com are needed; the environment takes 2.0 GB):

```bash
python3.12 -m venv .venv
.venv/bin/pip install --no-deps -r requirements-cpu.txt       # or requirements-cuda126.txt for the GPU
.venv/bin/pip install --no-deps -r requirements-lock.txt
.venv/bin/pip install --no-deps -e .
```

`./scripts/setup_env.sh` runs the same commands (`--cuda126` for the GPU build, `--docs` to add MkDocs from `requirements-docs.txt`). `requirements-lock.txt` is the environment the numbers were computed with, frozen with every dependency, and it is installed with `--no-deps`: some of its packages declare pins older than the versions they ran with (momentfm 0.1.4 asks for huggingface-hub 0.24.0, transformers 4.33.3 and numpy 1.25.2; toto-ts, installed from its repository, asks for torch 2.7.0 among others), so the resolver of pip refuses the set. `pip check` then lists those declarations, and that einx misses frozendict, which nothing here imports: the same list as in the environment of the paper.

PyTorch comes from its own file and needs the PyTorch package index, which the file names. `requirements-cuda126.txt` is the build the numbers were computed with, torch 2.13.0 for CUDA 12.6 with its CUDA libraries, triton and xformers: the detectors with neural networks and the pretrained forecasting models need it and a GPU. `requirements-cpu.txt` is torch 2.13.0 for the processor, enough for every step that trains no network and runs no pretrained model, the path from the deposit to the rows of Table V in [`../REPRODUCE.md`](../REPRODUCE.md#from-the-deposit-to-the-rows-of-table-v) included. GPU runs set `TORCH_DISABLE_NATIVE_JIT=1` and `CUBLAS_WORKSPACE_CONFIG=:4096:8`, so that the same kernels run on every machine.

## Locations

The commands of `REPRODUCE.md` take the deposit and their folders as options (`--data`, `--datasets`, `--out`). The other locations belong to the launch (its working folders, registries and interpreters): they are set in a local paths file or with `AUSCULT_*` environment variables, `configs/paths.example.toml` lists them, and `python -m ros2_anomaly.config` prints them as resolved; a location nobody set reads `/unconfigured/<key>`. Someone who starts from the deposit sets none of them.

## Layout

```
configs/            the frozen choices: launch (sessions, folds, perimeter), models (the catalogue of candidates),
                    alarms (shortlists, sliding reference, gate and scale, betting, culprit rank), faults (catalogues
                    per machine), schema (public names and their order), paths.example.toml
ros2_anomaly/
  data/             deposit reader, launch datasets, datasets of the fault-free runs, names, Table III
  detectors/        step, broken_correlation (topic graph and learned pairs), slow_drift, name_free (node-agnostic)
  bench/            the bench scripts of the candidates
  orchestration/    the launch: plan, scheduler, worker, meter, selection, perimeter, fold assignment
  evaluation/       episodes, operating points, areas, measures at k, nested choice, intervals, attribution
  alarms/           sliding reference, regime changes, gate and scale, betting
  reproduce/        the stages from the deposit to the numbers (python -m ros2_anomaly.reproduce list)
  reports/          tables and macros of the paper
  instrument/       cost of the collector, length cap of a session
  injection/  pipeline/  stats/  tracking/
robot/              session scripts, run verification, the planted node (degrading_node_cpp), motion witness
ros2/               the ROS 2 package of the background scenario (baseline_orchestrator)
frozen/             the original code of the held-out runs, to be read, not run
scripts/            environment setup, the logic digests of frozen/, the recovery after a saturation
tests/              pytest suite, mirroring the package
data/               where the deposit and the outputs go (ignored by git)
```

`frozen/` is read-only: it is the original code of the held-out runs, published as it ran, with only private locations replaced by placeholders; its comments and messages are in Italian, as in the original. `sha256sum -c SHA256SUMS` from that folder and `python scripts/check_frozen_digests.py` check it ([`frozen/README.md`](frozen/README.md)).

## Tests

```bash
.venv/bin/python -m pytest
```

The suite uses synthetic data and the configuration files only; no test reads the deposit or a held-out session. From a new clone, in the environment of [Install](#install) with PyTorch for the processor and without any of the data below, every test passes or is skipped with its reason: 1,948 passed and 101 skipped in about six minutes. The skipped tests need data that is not published: a copy of the datasets of the campaign before the launch (`AUSCULT_TEST_HISTORICAL_DATA`, 57 tests), simulation blocks recorded in August 2026, before the dataset (`AUSCULT_SENTINEL_BLOCKS`, 17), long creep recordings of the same period (the key `creep_dataset` of the paths file, or `AUSCULT_CREEP_DATASET`; 10), the private table of the names of the recording schema (`AUSCULT_LEGACY_NAMES`, 9), the frozen state of the perimeter of the launch (`AUSCULT_TEST_PERIMETER_DATA`, 3), the datasets of the screening of the candidates in October 2026 (the key `screening_datasets`, or `AUSCULT_SCREENING_DATASETS`; 2), the file of the exact private names that the release check looks for (`AUSCULT_PRIVATE_PATTERNS`, 1), a writable cgroup v2 or a local file of the machines of the authors (`AUSCULT_ROBOT_ENV`, one each). Some tests start `bash` (the robot scripts), the C compiler or the linker (through `ctypes.util.find_library`) or `chrt`; a process guard that refuses those programs makes exactly those eleven tests fail. The robot scripts call `python3`: the tests put the folder of the interpreter that runs them first on `PATH`, so that those scripts find PyYAML and the other packages of the environment. The regression tests are bit for bit on a machine that computes like the one that computed the published numbers (the same SIMD dispatch of numpy and the same OpenBLAS kernels) and within a stated tolerance on other processors: [`tests/README.md`](tests/README.md) says which tests, how the machine is recognised and the tolerances ([REPRODUCE.md](../REPRODUCE.md#bit-for-bit-and-on-which-machine)); no test depends on the free disk of the machine.

`make test`, `make lint` and `make stages` run the suite, the linter and the list of the stages; `make help` lists every target. `make lint` needs ruff, pinned in `requirements-dev.txt` (`.venv/bin/pip install --no-deps -r requirements-dev.txt`); it enforces the rules of `pyproject.toml`, syntax errors and the pyflakes errors that stop a module, not a style, and CI runs it.

## The robot side

`robot/` holds the scripts that recorded the sessions (`run_block.sh` records a block, `block_tiago.sh` and `block_sim.sh` prepare a machine, `verify_run.py` checks a run, `archive_block.sh` archives a block), the injectors' helpers and two ROS 2 packages: the planted node (`robot/degrading_node_cpp`, ament_cmake), a C++ node of ours that carries the faults that need code inside a node, and the node of the HRI inference (`robot/hri_inference_cpp`). `ros2/baseline_orchestrator` is the ROS 2 package (ament_python) of the background scenario that moves the head and a gripper during the recordings. The three packages are built with colcon in a ROS 2 Humble workspace of their own: copy or link the three folders into `WS/src/` and run `colcon build` there (a build from the root of the repository would also pick up `collector/native`). `tools/ci_ros2_humble.sh` does exactly this in the `ros:humble` image, runs the 19 tests of the background scenario with `colcon test`, and builds the C++ aggregator of the collector with its test; CI runs it. The tests of this folder need no ROS 2. The robot side runs with the `python3` of the robot (Python 3.10 on Ubuntu 22.04), with the packages of `robot/requirements-robot.txt`; `scripts/check_robot_python.py`, run by CI on Python 3.10, checks that every robot-side file compiles there and that the two injectors start as `run_block.sh` starts them. The scripts find the collector in `../collector/` unless `COLLECTOR_DIR` says otherwise. The procedures are in the documentation: [recording a block](../docs/analysis/recording_a_block.md), [the recording procedure](../docs/analysis/robot_procedure.md) and [fault injection](../docs/analysis/injection.md).

Some identifiers of the robot side are Italian words: keys of the fault catalogues (`configs/faults/`, explained in [the keys of the catalogues](../docs/analysis/tables.md#the-keys-of-the-catalogues)), options and messages of the injectors and environment variables of the scripts. They are the names the recorded sessions and their manifests carry, so they are kept as they ran.
