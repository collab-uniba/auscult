# Auscult: runtime monitoring of gray failures in ROS 2-based robotic systems

This repository is the replication package of the paper "Runtime Monitoring of Gray Failures in ROS 2-Based Robotic Systems" by Michele De Carolis and Filippo Lanubile. It holds the two components of Auscult, the code that computes the numbers of the development sessions from the published data, and the original code that judged the held-out sessions, archived to be read.

A ROS 2 node can slow down while it keeps publishing, and the operating system measures resources per process, not per node: such a gray failure goes unsignaled, and nothing says which node caused it. Auscult has two components. The **collector** observes a running ROS 2 system and writes one row per node every ten seconds, joining the tracing events of each node with the resource counters of the process that hosts it, with no access to the source code of the nodes. The **detectors** learn normal behavior from these rows and raise an alarm, with a ranking of the nodes, when they depart from it. The paper evaluates candidate detectors on 77 sessions recorded on two physical robots, a TIAGo and a TIAGo Pro, and on the TIAGo Pro in simulation, with faults injected into their nodes, and asks three research questions:

- **RQ1, failure detection**: can the gray failures of ROS 2 nodes be detected at runtime, with few false alarms, from the telemetry the system already emits?
- **RQ2, fault localization**: when a failure is detected, does the monitor rank first the faulty node, or at least a node of the same process?
- **RQ3, failure prediction**: can a failure caused by resource exhaustion be predicted early enough to act on it?

The degradations fall into three classes, by the shape they leave in the telemetry: a **step**, a **broken correlation** and a **slow drift**.

## What is here

| folder | what it holds | language and environment |
|---|---|---|
| [`collector/`](collector/README.md) | the collector: the Python package that records the rows (`ros2_collector`), the configuration of every recorded session (`config.yaml`), the callback tracepoints for Python nodes (`tools/rclpy_tracing/`), an experimental C++ aggregator (`native/`) and unit tests that need no ROS 2 | Python 3.10 on Ubuntu 22.04 with ROS 2 Humble and LTTng, on the robot |
| [`analysis/`](analysis/README.md) | the detectors, the alarm methods, the evaluation and the code that computes the numbers of the paper (the Python package `ros2_anomaly`), the frozen choices of the study (`configs/`), the original code of the held-out runs (`frozen/`, read-only), the session scripts and fault injectors of the robots (`robot/`, `ros2/`) and the tests | Python 3.12 on Linux; a processor is enough for the tests and for the path from the deposit to Table V |
| [`docs/`](docs/index.md) | the documentation of both components, one MkDocs site (`mkdocs.yml`) | |
| [`supplement/`](supplement/README.md) | the LaTeX source of the supplementary material of the paper, and which of its tables the code writes | pdfLaTeX with the class IEEEtran |
| [`REPRODUCE.md`](REPRODUCE.md) | every number, table and figure of the paper mapped to its provenance and, where this release computes it, to its command, input, expected output and time | |
| [`tools/`](tools/) | checks of the repository: relative links and anchors of the Markdown files, private locations | Python 3, standard library |

The data are not in this repository. They are the Zenodo deposit [10.5281/zenodo.25203650](https://doi.org/10.5281/zenodo.25203650), version 2.0.0, under CC BY 4.0: the rows of the 77 sessions and of the seven sessions with randomly drawn targets, the ground truth of every run, the topic graph of every run, the block and run tables, the samples of the cost of the collector and the long clean recordings of the TIAGo Pro. The raw CTF traces of the runs are not deposited; they are available from the authors on request. The files of the deposit are restricted until the paper is accepted, while the record and its metadata are public: reviewers obtain access through the access link provided with the submission, or on request to the corresponding author.

## Layout

```
auscult/
├── README.md  REPRODUCE.md  CHANGELOG.md  CITATION.cff  CONTRIBUTING.md  LICENSE
├── mkdocs.yml                       the documentation site
├── collector/                       the collector (Python package ros2-runtime-collector, import ros2_collector)
│   ├── src/ros2_collector/          recording, decoding of the trace, the rows
│   ├── config.yaml                  the configuration of every recorded session
│   ├── tools/rclpy_tracing/         callback tracepoints for Python nodes
│   ├── native/                      experimental C++ aggregator for the live mode
│   └── tests/                       unit tests, no ROS 2 needed
├── analysis/                        the analysis (Python package ros2-anomaly, import ros2_anomaly)
│   ├── ros2_anomaly/                detectors, alarms, evaluation, reproduce (the stages), reports (tables and macros)
│   ├── configs/                     the frozen choices: launch, models, alarms, faults, schema
│   ├── frozen/                      the original code of the held-out runs, to be read, not run
│   ├── robot/  ros2/                session scripts, injectors and the ROS 2 packages of the recordings (colcon)
│   ├── scripts/                     environment setup and two checks
│   ├── data/                        where the deposit goes on disk (ignored by git)
│   └── tests/                       pytest suite, mirroring the package
├── docs/                            pages of the site: index.md, collector/, analysis/
├── supplement/                      the LaTeX source of the supplementary material of the paper
├── tools/                           checks of the repository
└── .github/workflows/ci.yml         tests of both components on the processor, the site, the checks
```

## Requirements

- **Analysis**: Linux and Python 3.12. A processor is enough for the tests, for Table III, for the cost of the collector and for the path from the deposit to five rows of Table V (about 40 minutes as written, about 15 with four commands in parallel, on the 64-core machine of the checks; it needs about 6.5 GB of disk, the environment included). The analysis and the recording run on different machines: the analysis on Python 3.12, the recording on Ubuntu 22.04, whose Python is 3.10. Running the launch again, the scores of every candidate on every fold, takes about twelve days on two GPUs with CUDA 12.6.
- **Collector**: its unit tests need only Python 3.10 or later. Recording needs Ubuntu 22.04, ROS 2 Humble with `tracetools` built with tracing enabled, LTTng and babeltrace2 ([`collector/README.md`](collector/README.md#requirements), which also says how to install it as a tool or run it with the robot scripts); the robot procedures are in [the documentation](docs/analysis/recording_a_block.md).
- **Robot side of the analysis**: the injectors and helpers that the robot scripts start run with the `python3` of the robot, Python 3.10 on Ubuntu 22.04, with the packages of `analysis/robot/requirements-robot.txt`; CI checks them on Python 3.10. The robot scripts of this layout of the code have been checked by their tests and by CI, not on a robot: the recordings ran an earlier layout of the same code ([Recording a block](docs/analysis/recording_a_block.md)).
- **ROS 2 packages of the recordings**: the planted node (`analysis/robot/degrading_node_cpp`), the node of the HRI inference (`analysis/robot/hri_inference_cpp`) and the background scenario (`analysis/ros2/baseline_orchestrator`) are built with colcon in a ROS 2 Humble workspace of their own, with the three folders copied or linked into its `src/` ([`analysis/README.md`](analysis/README.md#the-robot-side)); they are needed only to record new sessions. CI builds them in the `ros:humble` image (`tools/ci_ros2_humble.sh`).

## Quick start

Clone the repository and install the analysis in a new virtual environment; the lock file is the environment the numbers were computed with, and it is installed with `--no-deps` ([`analysis/README.md`](analysis/README.md#install) says why).

```bash
git clone --branch v1.0.4 https://github.com/collab-uniba/auscult.git
cd auscult/analysis
python3.12 -m venv .venv
.venv/bin/pip install --no-deps -r requirements-cpu.txt
.venv/bin/pip install --no-deps -r requirements-lock.txt
.venv/bin/pip install --no-deps -e .
.venv/bin/python -m pytest
```

The suite uses synthetic data and the configuration only: from a new clone, 1,948 tests pass and 101 are skipped with their reason, in about six minutes ([`analysis/README.md`](analysis/README.md#tests) lists the data the skipped ones need). Then the collector, whose tests need no ROS 2:

```bash
cd ../collector
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest
```

The 195 tests of the collector pass in under a second, on Python 3.10 and 3.12. To compute numbers of the paper, download the deposit and follow [`REPRODUCE.md`](REPRODUCE.md) in the environment of the analysis (`source analysis/.venv/bin/activate`): Table III comes from `python -m ros2_anomaly.data.dataset_table DEPOSIT`, and [From the deposit to the rows of Table V](REPRODUCE.md#from-the-deposit-to-the-rows-of-table-v) computes five rows of Table V cell by cell.

## From the paper to the code

### Research questions

| question | what answers it | code | command |
|---|---|---|---|
| RQ1, failure detection | the Detected and False per h columns and the areas of Tables V and VI; the delays in the text | the alarm rules (`analysis/ros2_anomaly/alarms/`: sliding reference, gate and scale, betting) and the judgement of the alarms (`analysis/ros2_anomaly/evaluation/`, with the stages `analysis/ros2_anomaly/reproduce/step.py`, `correlation.py` and `drift.py`) | the cells of one row of Table V: `python -m ros2_anomaly.reproduce.table_row`, step 5 of [the path from the deposit](REPRODUCE.md#from-the-deposit-to-the-rows-of-table-v); every table: `python -m ros2_anomaly.reproduce reports --stage-outputs OUT --out REPORTS` ([the stages](REPRODUCE.md#the-stages)) |
| RQ2, fault localization | the Localized column of Tables V and VI; Table VII, which node is ranked first | the culprit ranked first at each alarm (`analysis/ros2_anomaly/evaluation/attribution.py`, limit in `analysis/configs/alarms/culprit_rank.yaml`), the localizer of the saturations (`saturation_attributor` in the same module; for the Slow Drift rows of Table VI that read it, the original code accepted its answer with the culprit node among the first five, [REPRODUCE.md](REPRODUCE.md#notes-on-the-paper)) and the which-node tables (`analysis/ros2_anomaly/reproduce/which_node.py`) | `python -m ros2_anomaly.reproduce.which_node --rows ROWS.tsv --truth TRUTH.json --datasets DATASETS --out WN` ([families of macros](REPRODUCE.md#families-of-macros)) |
| RQ3, failure prediction | the Slow Drift rows of Tables V and VI; the lead times in the text | the time to exhaustion (`analysis/ros2_anomaly/bench/s_S4_machine.py`) and the betting (`analysis/ros2_anomaly/alarms/betting.py`, `analysis/ros2_anomaly/reproduce/drift_betting.py`) | `python -m ros2_anomaly.reproduce.drift judge --data OUT/bench --model time_to_exhaustion --rule K36 --procedure betting --out OUT/judgements/drift`, step 4 of [the path from the deposit](REPRODUCE.md#from-the-deposit-to-the-rows-of-table-v) |

### Tables

| table | content | from | where |
|---|---|---|---|
| I | the 43 columns of a row | the collector | [collector documentation](docs/collector/DOCUMENTATION.md), section 2; `collector/src/ros2_collector/config.py` |
| II | the injection catalogue | the fault catalogues | `analysis/configs/faults/`; [the fault catalogue](docs/analysis/fault_catalogue.md) |
| III | the dataset, per system | the deposit | `python -m ros2_anomaly.data.dataset_table DEPOSIT` |
| IV | the detectors of the shortlists | the shortlists | `analysis/configs/alarms/`; `analysis/ros2_anomaly/reports/paper_names.py` |
| V | shortlists on the development sessions | ported code | [REPRODUCE.md, Tables](REPRODUCE.md#tables); five rows from the deposit alone |
| VI | the same detectors on the held-out sessions | original code, with everything frozen | `analysis/frozen/`; [REPRODUCE.md](REPRODUCE.md#where-each-number-comes-from) |
| VII | which node the two top detectors rank first | development: ported code; held-out and randomly drawn targets: original code | `python -m ros2_anomaly.reproduce.which_node` |

### Figures

Figures 1, 2, 3, 5 and 6 are drawings; Figure 4 shows four fault sessions to scale, and the schedule of each of their runs is in the deposit. No figure is generated by this repository ([REPRODUCE.md, Figures](REPRODUCE.md#figures)).

## What can be reproduced

Every path below starts from the files of the deposit. They are restricted until the paper is accepted: reviewers open them through the access link provided with the submission, or on request to the corresponding author ([the data](#what-is-here)). Without them only the numbers that come from the configuration can be checked: the held-out sessions per machine, the candidate detectors of the model catalogue and the settings of the paper ([REPRODUCE.md](REPRODUCE.md#what-can-be-computed-again-and-from-what)). Some stages after the bench are library functions without a command line: the judge stage (`analysis/ros2_anomaly/evaluation/`), parts of the alarms stage, three families of macros and the bench files of the two relation detectors; the columns stage needs an index that no command writes. [REPRODUCE.md](REPRODUCE.md#the-path-on-two-gpus-what-this-release-gives-and-what-it-does-not) names the function for each and says what the GPU path needs that is not public.

- **From the deposit alone, on a processor:** Table III and the dataset counts of the text, the cost of the collector, the held-out sessions per machine, the launch datasets of the development sessions (checked against the fingerprints of the launch) and five rows of Table V, every cell, with the means over the seeds unrounded.
- **From the deposit and the launch, on two GPUs:** every other number on the development sessions, except the four of the analyses of the authors below. The scores of the launch are not published; the code computes them again from the data, and the frozen choices (shortlists, alarm rules, thresholds, seeds) are in `analysis/configs/`.
- **Bit for bit where it was checked:** the checks bit for bit ran on the machine that computed the published numbers. On a processor where OpenBLAS selects other kernels, results that go through its linear algebra can differ in the last digits; [REPRODUCE.md](REPRODUCE.md#bit-for-bit-and-on-which-machine) says what this changes.
- **Not computed again:** the numbers on the held-out sessions and on the randomly drawn targets (Table VI and the held-out rows of the others). They come from the original code, run on those sessions with everything frozen; the two pieces of it that only those runs used are in `analysis/frozen/`, to be read. The code of this repository is a port checked bit for bit against the original on the development data, and its held-out side was checked on development folds standing in for the held-out sessions. On the held-out sessions the original code counted a saturation as localized by the saturation attributor when the culprit node was among the first five of its ranking; since version 1.0.3 this repository asks for the culprit process ranked first, as the paper defines it. On the development sessions the two criteria give the same judgements for every entry of the paper; the held-out sessions were not judged again ([REPRODUCE.md](REPRODUCE.md#notes-on-the-paper)).
- **Not computed by this release:** four numbers of the development sessions and one of the supplementary material, which the authors computed with scripts that this release does not hold, each defined in [REPRODUCE.md](REPRODUCE.md#notes-on-the-paper); what the corrected process columns of two nodes of the TIAGo change in Table V, another analysis of the authors ([REPRODUCE.md](REPRODUCE.md#numbers-of-the-text-that-are-not-macros)); and the shares of callback occurrences that the binding of the trace resolves, 83%, 95% and 99%, which the authors measured on the decoded sessions and whose per-session record the deposit does not hold.

The terms of the paper are used throughout: a **session** is the period from the startup of the operating system to its shutdown (`boot` in the code), a **planted node** is our C++ node added to the application (`dummy node`), a **fault-free run** is a run timed like a fault run with nothing injected (`sham`), and the **randomly drawn targets** are the seven sessions whose targets were drawn at random (`pilot`). The Italian identifiers that the code keeps from the recordings, such as the keys of the fault catalogues and the names of the output schema of the collector, are listed with their meaning in [Identifiers kept from the recordings](docs/identifiers.md).

## Documentation

The documentation of both components is one MkDocs site, built from [`docs/`](docs/index.md). From the root of the repository, in the environment of the analysis:

```bash
analysis/.venv/bin/pip install --no-deps -r analysis/requirements-docs.txt
analysis/.venv/bin/python -m mkdocs serve
```

`mkdocs build --strict` builds the site into `site/`. The site is not hosted anywhere: build it, or read the pages as plain Markdown on GitHub. To score a system of your own with the collector and the detectors, start from [Using Auscult on your own system](docs/analysis/own_system.md).

## Versions

This is version 1.0.4 of the repository, which changes only its documentation. It contains the collector 2.2.0 and the analysis 1.2.1, unchanged from version 1.0.3. On the development sessions they compute the numbers of the paper as version 1.0.0 did; the held-out numbers come from the original code and were not computed again ([What can be reproduced](#what-can-be-reproduced)). [`CHANGELOG.md`](CHANGELOG.md) says what each contains and how they relate to the code that recorded and analysed the data.

## Citation

Cite the paper and the data deposit; [`CITATION.cff`](CITATION.cff) gives both, and GitHub shows them under "Cite this repository". For this code, cite this repository at the tag `v1.0.4`. The repository has no archived copy with a DOI of its own.

## License

The code is released under the MIT license ([`LICENSE`](LICENSE)). The data deposit is under CC BY 4.0.
