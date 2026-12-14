"""The development bench data from the published deposit: the bench files that the stages of the alarms judge
(reproduce/step.py, reproduce/correlation.py, reproduce/drift.py), built from score files on the per-machine launch
datasets rebuilt from the deposit.

For every development run of the three datasets (the rule of the launch with the published fold assignment, as
reproduce/test_road.development_runs) the builder writes what the judge needs and never shows to a method, as the test
road does: the truth from the manifest of the dataset and the shared attributor (test_road.truth_and_targets), the
regime changes with the two rules of alarms/regime_change.py (test_road.change_rows), and, for every configuration with
a score file on the three machines, the bench file of alarms/bench.build_bench_file: in the view of fold k the judged
recordings are the runs of fold k and the training recordings those of the other folds, one repetition.

  moving24  score files of the moving reference of 24 windows (python -m ros2_anomaly.alarms.moving_reference); the rows
            from the end of the reference, the regime changes of the rule of the Step method (24 windows), which rebase
            the scores; one file scores/<configuration>__moving24.pkl serves the Step and the Broken Correlation
  P0        score files of the first reference protocol, the protocol of the launch (the same command with
            --fixed-reference), for the Slow Drift: the first rows in sample of the launch meter, the regime changes of
            the launch rule (ceil(0.6 n_pre_windows) windows), and the node scores dropped (the rank of the culprit at
            every row stays); scores/<configuration>__P0.pkl

Outputs, in the folder given (created if missing; a bench file is never overwritten): scores/<entry key>.pkl,
boots.json (the boots of the development runs in name order, labelled boot_00, boot_01, ...), models.json (name,
configuration and rule of every configuration, as reproduce/step.py judge reads it), truth.json, changes.csv, runs.json
and outcome.json (the score files with their sha256, the recordings per configuration).

    python -m ros2_anomaly.reproduce.development_bench --datasets DATASETS --scores SCORES [SCORES ...] \\
        --reference moving24 --out BENCH
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

from ros2_anomaly.alarms import bench as B
from ros2_anomaly.reproduce import test_road as TR

MACHINES = B.MACHINES
REFERENCES = ("moving24", "P0")
CHANGE_COLUMN = {"moving24": TR.CHANGE_COLUMNS["moving24"], "P0": TR.CHANGE_COLUMNS["launch"]}
FIRST_ROW = {"moving24": B.moving_first_row(B.MOVING_REFERENCES["moving24"]), "P0": TR.p0_first_row}
PUBLISHED_FOLD_ASSIGNMENT = Path(__file__).resolve().parents[2] / "configs" / "launch" / "fold_assignment.json"
# the persistence rule written in models.json: the rule of the launch unit, which no judgement reads (the Step stage
# judges every rule of a model; see configs/alarms/step_moving_reference.yaml)
LAUNCH_RULE_DEFAULT = "S"


def development_runs(datasets: Path, assignment: dict) -> dict:
    """{run: (boot, machine, fold)} of the development runs of the per-machine datasets under `datasets`, machine by
    machine in the order of MACHINES and, inside a machine, in the order of the runs of its manifest (the order of the
    recordings of the bench files of the launch: the long clean runs, which the builder adds last, come after the
    others)."""
    out = {}
    for m in MACHINES:
        folder = Path(datasets) / m
        if folder.is_dir():
            dev = TR.development_runs(folder, m, assignment)
            order = json.loads((folder / "manifest.json").read_text())["runs"]
            out.update({r: dev[r] for r in order if r in dev})
    return out


def score_groups(path: Path) -> tuple[list, dict]:
    """test_road.score_groups with the run and the role as text, as the bench files hold them."""
    from dataclasses import replace  # noqa: PLC0415
    groups, info = TR.score_groups(path)
    return [replace(g, run=str(g.run), role=str(g.role)) for g in groups], info


def boot_labels(runs: dict) -> dict:
    """boots.json: the boots of the runs in name order, each with its opaque label boot_NN."""
    return {b: f"boot_{i:02d}" for i, b in enumerate(sorted({v[0] for v in runs.values()}))}


def drop_node_scores(doc: dict) -> dict:
    """The bench file of the first reference protocol keeps the nodes and the rank of the culprit at every row, not the
    node scores."""
    for d in doc["recordings"].values():
        d.update(node_scores=None, node_scores_rebased=None)
    return doc


def _sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build(datasets: Path, score_folders, reference: str, out: Path, assignment_file: Path = PUBLISHED_FOLD_ASSIGNMENT,
          launch_rules: dict | None = None) -> dict:
    """The development bench data of every configuration with score files on the three machines among the outcome
    folders (score_folders, searched for **/outcome.json), under one reference (moving24 or P0)."""
    if reference not in REFERENCES:
        raise ValueError(f"reference {reference!r}: one of {REFERENCES}")
    datasets, out = Path(datasets).resolve(), Path(out)
    (out / "scores").mkdir(parents=True, exist_ok=True)
    runs = development_runs(datasets, json.loads(Path(assignment_file).read_text()))
    if not runs:
        raise FileNotFoundError(f"{datasets}: no development run in the per-machine datasets {MACHINES}")
    truth, targets = {}, {}
    for run, (boot, machine, fold) in runs.items():
        truth[run], targets[run] = TR.truth_and_targets(run, datasets / machine, machine, fold)
    machines = [m for m in MACHINES if any(v[1] == m for v in runs.values())]
    C = pd.concat([TR.change_rows(datasets / m, [r for r, v in runs.items() if v[1] == m]) for m in machines],
                  ignore_index=True)
    changes = B.regime_changes(C, C["run"], CHANGE_COLUMN[reference])
    boots = {r: v[0] for r, v in runs.items()}
    files = TR.score_files_of(score_folders)
    written, models = {}, []
    for conf, f in sorted(files.items()):
        if any(m not in f for m in machines):
            written[conf] = dict(skipped=f"no score file for {[m for m in machines if m not in f]}")
            continue
        key = B.Entry(name="", fault_class="step", configuration=conf, rule="S", reference=reference).key
        target = out / "scores" / f"{key}.pkl"
        doc = B.build_bench_file(conf, reference, lambda m, f=f: f.get(m), score_groups, truth, changes, boots,
                                 first_row=FIRST_ROW[reference])
        if reference == "P0":
            doc = drop_node_scores(doc)
        B.write_bench_file(doc, target)
        written[conf] = dict(file=target.name, recordings=len(doc["recordings"]),
                             score_files={m: dict(file=str(p), sha256=_sha256(p)) for m, p in sorted(f.items())})
        models.append(dict(name=conf, configuration=conf, rule=(launch_rules or {}).get(conf, LAUNCH_RULE_DEFAULT)))
    labels = boot_labels(runs)
    _write_same(out / "boots.json", json.dumps(labels, indent=1) + "\n")
    _merge_models(out / "models.json", models)
    _write_same(out / "runs.json", json.dumps({r: list(v) for r, v in runs.items()}, indent=1) + "\n")
    _write_same(out / "truth.json", json.dumps({r: TR._truth_doc(t, targets[r]) for r, t in truth.items()},
                                               indent=1) + "\n")
    C.to_csv(out / f"changes_{reference}.csv", index=False)
    outcome = dict(reference=reference, datasets=str(datasets), assignment=str(assignment_file),
                   assignment_sha256=_sha256(assignment_file), runs=len(runs),
                   per_machine={m: sum(1 for v in runs.values() if v[1] == m) for m in machines},
                   boots=len(labels), changes=len(changes), configurations=written)
    (out / f"outcome_{reference}.json").write_text(json.dumps(outcome, indent=1, default=str) + "\n")
    return outcome


def _write_same(path: Path, text: str) -> None:
    """Writes a file of the folder, or checks that the one there is the same (the moving24 and P0 builds share it)."""
    if path.exists():
        if path.read_text() != text:
            raise ValueError(f"{path}: differs from the one of this build (other datasets or another fold assignment)")
        return
    path.write_text(text)


def _merge_models(path: Path, models: list) -> None:
    have = json.loads(path.read_text()) if path.exists() else []
    names = {m["name"] for m in have}
    path.write_text(json.dumps(have + [m for m in models if m["name"] not in names], indent=1) + "\n")


def launch_rules_of_specs() -> dict:
    """{configuration: the rule of its launch unit} from configs/alarms/step_moving_reference.yaml."""
    from ros2_anomaly.alarms import moving_reference as MR  # noqa: PLC0415
    return {s.configuration: s.rule for s in MR.load_specs().values()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ros2_anomaly.reproduce.development_bench",
                                 description=__doc__.split("\n\n")[0])
    ap.add_argument("--datasets", required=True, type=Path, help="the folder of the per-machine launch datasets")
    ap.add_argument("--scores", required=True, nargs="+", type=Path,
                    help="folders of score runs of alarms/moving_reference.py (searched for **/outcome.json)")
    ap.add_argument("--reference", required=True, choices=REFERENCES,
                    help="moving24 (scores with the moving reference) or P0 (scores with --fixed-reference)")
    ap.add_argument("--fold-assignment", type=Path, default=PUBLISHED_FOLD_ASSIGNMENT)
    ap.add_argument("--out", required=True, type=Path, help="the bench data folder")
    a = ap.parse_args(argv)
    o = build(a.datasets, a.scores, a.reference, a.out, a.fold_assignment, launch_rules_of_specs())
    print(json.dumps({k: v for k, v in o.items() if k != "configurations"}, indent=1))
    for conf, v in o["configurations"].items():
        print(f"{conf}: {v.get('recordings', v.get('skipped'))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
