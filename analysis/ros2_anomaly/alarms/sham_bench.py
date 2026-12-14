"""The bench files of the sham runs, from the moving-reference scores of the sham datasets.

The sham runs of the development boots (ros2_anomaly/data/build_sham_datasets.py) are judged by the alarm methods of
the Step like runs with a fault: bench.judge_shams counts the alarms inside the sham interval. The bench file of the
shams of one configuration holds one recording per sham of the three sham datasets, in the format of the bench
recordings (bench.recordings_from_scores), with the label of the sham, the repetition and n_pre_windows:

  rows       the rows from the end of the moving reference on (the reference rows are never judged)
  interval   start and end of the sham from the manifest of its dataset: the clean rows end before it, the fault rows
             cover at least half of their window
  fold       the launch fold of the development boot of the sham (the fold assignment of the launch), so that the sham
             is judged by a method fitted on the training recordings of that fold, which never hold it
  boot       the opaque label of that boot in the bench data folder (boots.json)
  culprit    the culprit set of evaluation.attribution.culprits on the sham dataset (the declared target of the sham
             and the nodes of its process); none when it cannot be found
  changes    the regime changes of the runs of the sham datasets with the rule of the Step method
             (regime_change.first_change on the counts of the __test session, REFERENCE_WINDOWS windows); a sham with a
             change is rebased as the bench rebases its recordings
With the moving reference of 48 rows a sham enters only if it has at least MIN_CLEAN_ROWS clean judged rows, the rule
under which the development runs enter that reference.

Usage:
    python -m ros2_anomaly.alarms.sham_bench --scores <outcome folder> [<outcome folder> ...] \\
        --datasets <folder of the sham datasets> --data <bench data folder> [--reference moving24]
It writes <bench data folder>/shams/<entry key>.pkl for every configuration with a score file on the three sham
datasets, and <bench data folder>/shams/index.csv.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.alarms import bench as B
from ros2_anomaly.alarms import moving_reference as MR
from ros2_anomaly.alarms import regime_change as RC

SHAM_TYPE = "sham_stack_node"
SHAM_DATASETS = ("shams_tiago", "shams_tiago_pro", "shams_simulation")   # in the order of the machines
MACHINE_OF = {"shams_tiago": "tiago", "shams_tiago_pro": "tiago_pro", "shams_simulation": "simulation"}
MIN_CLEAN_ROWS = 12
LAUNCH_FOLD_ASSIGNMENT = Path(__file__).resolve().parents[2] / "configs" / "launch" / "fold_assignment.json"


def dataset_folder(datasets_root: Path, name: str) -> Path:
    """The dataset folder of a sham dataset written by build_sham_datasets: <root>/<name>/root/<name>."""
    return Path(datasets_root) / name / "root" / name


def regime_changes(folder: Path, reference_windows: int = RC.REFERENCE_WINDOWS) -> pd.DataFrame:
    """The regime changes of every run of a sham dataset, one row per run (the shams and the other runs, which serve
    as a check of the rule): run, sham, change_window and the fields of regime_change.change_row."""
    man = json.loads((Path(folder) / "manifest.json").read_text())["runs"]
    rows = []
    for run in sorted(man):
        entry = man[run]
        session = Path(folder) / "sessions" / (entry.get("test_session") or f"{run}__test")
        row = RC.change_row(RC.read_counts(session), run, entry, reference_windows)
        rows.append(dict(run=run, sham=entry.get("anomaly_type") == SHAM_TYPE, **row))
    return pd.DataFrame(rows)


def launch_folds(path: Path = LAUNCH_FOLD_ASSIGNMENT) -> dict:
    """{(machine, boot): launch fold} from the fold assignment of the launch."""
    doc = json.loads(Path(path).read_text())
    return {(m, b): int(f) for m, d in doc["machines"].items() for b, f in d["fold"].items()}


def _culprit_process(run: str, folder: Path) -> tuple | None:
    from ros2_anomaly.evaluation import attribution  # noqa: PLC0415
    try:
        c = attribution.culprits(run, folder)
    except Exception:  # noqa: BLE001  (a sham without a culprit set is kept, with no culprit node)
        return None
    return tuple(sorted(c["process"])) if isinstance(c, dict) else None


def sham_recordings(score_file: Path, folder: Path, machine: str, reference_rows: int, boots: dict, folds: dict,
                    changes: dict, note: dict) -> list[dict]:
    """The recordings of the shams of one sham dataset in one score file (bench recordings with label, repetition and
    n_pre_windows), in the order of the runs of the launch code."""
    man = json.loads((Path(folder) / "manifest.json").read_text())
    runs, boot_of = man["runs"], man["fold_of_run"]
    with np.load(score_file, allow_pickle=False) as z:
        info = json.loads(str(z[MR.SCORE_FILE_KEYS["info"]]))
    scores = MR.read_scores(score_file)
    out = []
    # by run name: the shams sort as the names that the launch code wrote (date and block first)
    for run, x in sorted(scores.items()):
        entry = runs.get(run)
        if entry is None or entry.get("anomaly_type") != SHAM_TYPE:
            continue
        culprit = _culprit_process(run, folder)
        if culprit is None:
            note["without_culprit"] += 1
        boot = boot_of[run]
        truth = B.RunTruth(run=run, machine=machine, fold=folds[(machine, boot)], fault_class="step",
                           run_type=SHAM_TYPE, long_clean=False, n_pre_windows=int(entry["n_pre_windows"]),
                           start_s=float(entry["start_seconds"]), end_s=float(entry["end_seconds"]), near_death_s=np.nan,
                           arm="sham", culprit_process=culprit or ())
        got, _, _ = B.recordings_from_scores([x], info, {run: truth}, changes, {run: (str(x.role),)},
                                             B.moving_first_row(reference_rows), {run: boots[boot]})
        if run not in got:
            continue
        r = got[run]
        if reference_rows == 48 and int(r["clean"].sum()) < MIN_CLEAN_ROWS:
            note["left_out_with_48"] += 1
            continue
        note["with_regime_change"] += changes.get(run) is not None
        r.update(label=f"sham_{machine}_block{run.split('__', 1)[0].rsplit('block', 1)[1]}", repetition=0,
                 n_pre_windows=int(entry["n_pre_windows"]))
        out.append(r)
    return out


def sham_file(configuration: str, reference: str, score_files: dict, datasets_root: Path, boots: dict, folds: dict,
              changes: dict) -> tuple[dict, dict]:
    """The bench file of the shams of a configuration: score_files {sham dataset: score file}, one per sham dataset;
    changes {run: window of the regime change}. Returns (document, a row of the index)."""
    reference_rows = B.MOVING_REFERENCES[reference]
    note = dict(configuration=configuration, reference=reference, files=0, shams=0, rows=0, not_finite=0,
                without_culprit=0, left_out_with_48=0, with_regime_change=0)
    shams = []
    for ds in SHAM_DATASETS:
        note["files"] += 1
        shams += sham_recordings(score_files[ds], dataset_folder(datasets_root, ds), MACHINE_OF[ds], reference_rows,
                                 boots, folds, changes, note)
    note["shams"] = len(shams)
    note["per_machine"] = " ".join(f"{m}:{sum(x['machine'] == m for x in shams)}" for m in MACHINE_OF.values())
    note["rows"] = int(sum(len(x["window"]) for x in shams))
    note["not_finite"] = int(sum((~np.isfinite(x["score_raw"])).sum() for x in shams))
    note["clean_windows"] = int(sum(x["clean"].sum() for x in shams))
    return dict(configuration=configuration, reference=reference, shams=shams), note


def score_files_of(outcome_folders) -> dict:
    """{configuration: {dataset: score file}} from the outcome.json of the moving-reference runs (moving_reference.py)."""
    out = {}
    for folder in outcome_folders:
        for f in sorted(Path(folder).glob("*/outcome.json")):
            doc = json.loads(f.read_text())
            ds = Path(str(doc.get("dataset", ""))).name
            for m in doc.get("models", {}).values():
                out.setdefault(m["configuration"], {})[ds] = Path(m["file"])
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="the bench files of the sham runs")
    ap.add_argument("--scores", nargs="+", required=True, help="folders of moving-reference runs (*/outcome.json)")
    ap.add_argument("--datasets", required=True, type=Path, help="the folder of the sham datasets")
    ap.add_argument("--data", required=True, type=Path, help="the bench data folder (boots.json; shams/ is written)")
    ap.add_argument("--reference", default="moving24", choices=sorted(B.MOVING_REFERENCES))
    ap.add_argument("--fold-assignment", type=Path, default=LAUNCH_FOLD_ASSIGNMENT)
    a = ap.parse_args(argv)
    # absolute folders: the attribution reads a relative dataset folder under the datasets root of the machine
    a.datasets, a.data = a.datasets.resolve(), a.data.resolve()
    boots = json.loads((a.data / "boots.json").read_text())
    folds = launch_folds(a.fold_assignment)
    changes = {}
    for ds in SHAM_DATASETS:
        T = regime_changes(dataset_folder(a.datasets, ds), B.MOVING_REFERENCES[a.reference])
        changes.update(B.regime_changes(T, T["run"]))
    files = score_files_of(a.scores)
    out = a.data / "shams"
    out.mkdir(parents=True, exist_ok=True)
    rows, skipped = [], 0
    for spec in MR.redone_specs():
        f = files.get(spec.configuration, {})
        if any(ds not in f for ds in SHAM_DATASETS):
            skipped += 1
            continue
        key = B.Entry(name="", fault_class="step", configuration=spec.configuration, rule="S", reference=a.reference).key
        if (out / f"{key}.pkl").exists():
            skipped += 1
            continue
        doc, note = sham_file(spec.configuration, a.reference, f, a.datasets, boots, folds, changes)
        B.write_bench_file(doc, out / f"{key}.pkl")
        rows.append(note)
        print({k: note[k] for k in ("configuration", "reference", "shams", "per_machine", "rows", "without_culprit")},
              flush=True)
    if rows:
        index = out / "index.csv"
        D = pd.DataFrame(rows)
        if index.exists():
            V = pd.read_csv(index)
            D = pd.concat([V[~V.configuration.isin(D.configuration)], D])
        tmp = index.with_name(index.name + ".tmp")
        D.to_csv(tmp, index=False)
        os.replace(tmp, index)
    print(f"done: {len(rows)} written, {skipped} skipped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
