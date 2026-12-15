# Using Auscult on your own system

This page is for a reader who records a ROS 2 system of their own with the collector and wants to score the rows with the detectors of this repository. It says what works on new data as it is, with commands and a tested example, and exactly what the pipeline of the paper needs before it accepts a machine that is not one of the three of the study.

## 1. Record

Record sessions with the collector as [`collector/README.md`](https://github.com/collab-uniba/auscult/blob/v1.0.1/collector/README.md#record) says: at least one clean session, the reference, and the sessions to judge. Since collector 2.2.0 the packaged defaults are the configuration of the recorded data (ten-second windows, output schema 2, disk mode with the postprocess afterwards), so a session of yours has the format of the sessions of the deposit. Each session folder holds `aggregated_000.csv`, one row per node and window with 43 columns.

## 2. Read the rows with the names of the analysis

The deposit renames two columns and the tokens of `attribution_source` that the collector writes in Italian. The analysis reads both forms without any private file: `configs/schema/collector_names.tsv` maps the names the collector writes to the public names, and every other name maps to itself.

```python
from ros2_anomaly.data import deposit

rows = deposit.read_aggregate("traces/session_20270101_120000/aggregated_000.csv")
# majflt_al_s -> majflt_per_s, minflt_al_s -> minflt_per_s, cb=assente|sys=psutil_diretto -> cb=absent|sys=psutil_exclusive
```

The private table of `AUSCULT_LEGACY_NAMES` (see [Reading the deposit](deposit.md#the-name-table)) is needed only to read the raw recordings and the outputs of the launch of the study. The three-field form of `attribution_source` that the experimental publication observer writes (`cb=...|pub=...|sys=...`) is not a public form, and the reader refuses it.

## 3. Score a session with a detector of the paper's baseline

The offline harness of the Broken Correlation package fits a window model on a clean session and scores another session, both read straight from the collector's folders, and ranks the nodes behind the windows it flags. With the per-node Mahalanobis model with Ledoit-Wolf shrinkage, the model of the Mahalanobis baseline of the paper:

```bash
mkdir -p runs/my_fault
cat > runs/my_fault/meta.json <<'JSON'
{"baseline_session": "traces/session_clean", "input_session": "traces/session_fault", "window_size_s": 10,
 "anomaly": {"time_range_seconds": "600-890"}}
JSON
broken-correlation-detector eval --runs-dir runs --model mahalanobis_node_ledoit_wolf --threshold quantile \
    --repo-root . --out results
```

The paths of `meta.json` are relative to `--repo-root`. `anomaly.time_range_seconds` is optional: with it the harness also computes range F1, VUS-PR and the delay; without it, it still scores, flags and ranks. `results/` gets one row per run with the threshold, the flagged windows and `top_node_overall`, the node ranked first. `--model` takes any model of `ros2_anomaly.detectors.broken_correlation.models` (`--help` lists them). The test `analysis/tests/data/test_collector_output.py::test_example_of_the_documentation` runs this example on two synthetic sessions in the format of the collector, with a fault on one node, and checks that the node is ranked first.

The earlier Step detector reads collector sessions directly too, in batch or live (`step-detector`, [its overview](step/index.md)); the paper does not use it.

This is not the pipeline of the paper. The paper judges every detector with a sliding reference window refitted every two minutes, persistence rules, thresholds calibrated on the training folds of the development sessions, and the culprit ranked first at each alarm ([Alarm methods](alarm_methods.md), [How a detector is judged](judging.md)). The harness above uses one clean session as the reference and one threshold, which is the quickest way to see whether the telemetry of a new system shows a fault.

## 4. What the pipeline of the paper needs for a new machine

The commands of [`REPRODUCE.md`](https://github.com/collab-uniba/auscult/blob/v1.0.1/REPRODUCE.md) run on the three machines of the study and refuse any other. To run them on a machine of yours, all of the following is needed; none of it is done for you.

1. **The machine in the closed vocabulary.** A row of kind `machine` in `configs/schema/public_names.tsv`, with its class (`robot` or `simulation`) as the note: `deposit.machines()` and `deposit.machine_class()` read them, and every reader stops on a machine that is not listed.
2. **The recordings in the layout of the deposit.** A folder `<machine>/<date>_block<N>/` per session, holding `00_baseline/` and one `NN_<run type>/` per run, each with `traces/session_*/aggregated_000.csv` with public names and, for a fault run, `anomaly_log.json` with the onset and the target; `blocks.tsv` and `runs.tsv` at the root with the role (`development`), stratum and session of every block and the type and family of every run; the graph snapshots in `graphs/`. [Reading the deposit](deposit.md) and [The archive and the reproduction](archive_and_reproduction.md) describe each file. The run types must be those of `configs/faults/`, whose catalogue maps each to a fault class.
3. **A launch dataset.** `python -m ros2_anomaly.data.build_launch_dataset --data DEPOSIT --machines <machine> ...` builds it; the declared exclusions of the study and the long clean recordings it expects belong to the three machines of the study and do not apply to yours, so it reports them as check errors (exit status 3), and `perimeter dataset` accepts only the fingerprints of the three datasets of the study.
4. **The folds.** A fold assignment of the sessions of the machine, in the form of `configs/launch/fold_assignment.json`, passed with `--fold-assignment`.
5. **The scores.** `python -m ros2_anomaly.alarms.moving_reference` accepts `--dataset` only among `tiago`, `tiago_pro` and `simulation` (`LAUNCH_DATASETS` in `ros2_anomaly/alarms/moving_reference.py`): the choice must be extended.

After that, the stages of [`REPRODUCE.md`](https://github.com/collab-uniba/auscult/blob/v1.0.1/REPRODUCE.md#the-stages) apply as they are written. This has not been tried on a machine outside the study.
