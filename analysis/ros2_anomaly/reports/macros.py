"""The numbers of the paper that do not depend on the rule that orders the detectors, as LaTeX macros.

Input, under the stage outputs: judge/ with run_index.json and the fingerprints of runs.json (every development run with
machine, fold, fault class, run type, long_clean and n_prologue, the windows of its prologue), culprits.json (whether the
target of a fault run is a node of the stack, and the target), the per-model and per-unit tables of the judgements
(per_model_<class>.csv: model, role, without_names, faults_k; units_<class>.csv.gz: role) and one per-recording table of
the first reference protocol (per_recording.csv.gz: entry, repetition, machine, boot, run, long_clean, clean_rows,
clean_hours).

How far from the reference the long clean recordings are judged: the first reference protocol holds out the first
ceil(0.6 n_prologue) windows of a run as its reference and judges the rest, so a long clean recording is judged up to
(reference + judged windows) / reference times the length of its reference. A long clean recording has no fault rows,
so its judged windows do not depend on the entry: the generator stops when two entries of the table disagree.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

from ros2_anomaly.evaluation.event_metrics import P0_REFERENCE_SHARE
from ros2_anomaly.reports.common import MacroSheet, sha256_of

CLASSES = (("step", "Step"), ("broken_correlation", "Corr"), ("slow_drift", "Drift"))
FILES = ("runs.json", "culprits.json", "per_recording.csv.gz") + tuple(f"per_model_{c}.csv" for c, _ in CLASSES) + tuple(f"units_{c}.csv.gz" for c, _ in CLASSES)


def reference_windows(n_prologue: int) -> int:
    """The reference of a run on the first reference protocol: the first ceil(0.6 n) windows of its prologue."""
    return int(math.ceil(P0_REFERENCE_SHARE * n_prologue - 1e-9))


def long_clean_distance(runs: dict, per_recording: pd.DataFrame) -> pd.DataFrame:
    """For every long clean recording: its reference, (reference + judged windows) / reference and the clean hours judged."""
    long = per_recording[per_recording.long_clean.astype(bool)]
    agree = long.groupby("run")[["clean_rows", "clean_hours"]].nunique()
    assert (agree == 1).all().all(), "the judged windows of a long clean recording differ between entries"
    first = long.drop_duplicates("run").set_index("run")
    assert sorted(first.index) == sorted(r for r, v in runs.items() if v["long_clean"]), "long clean runs of the table and of the runs"
    rows = []
    for run in sorted(first.index):
        reference = reference_windows(runs[run]["n_prologue"])
        rows.append(dict(run=run, machine=runs[run]["machine"], reference=reference, times=(reference + int(first.loc[run, "clean_rows"])) / reference,
                         clean_hours=float(first.loc[run, "clean_hours"])))
    return pd.DataFrame(rows)


def common_numbers(stage_outputs: Path) -> tuple[MacroSheet, pd.DataFrame]:
    judge = Path(stage_outputs) / "judge"
    fingerprints = json.loads((judge / "run_index.json").read_text())["fingerprints"]
    for name in FILES:
        assert fingerprints[name] == sha256_of(judge / name), name
    runs = json.loads((judge / "runs.json").read_text())
    culprits = json.loads((judge / "culprits.json").read_text())
    per_recording = pd.read_csv(judge / "per_recording.csv.gz")
    boot = per_recording.drop_duplicates("run").set_index("run").boot
    assert set(boot.index) == set(runs), "the per-recording table judges every run"
    S = MacroSheet()
    for cls, sig in CLASSES:
        d = pd.read_csv(judge / f"per_model_{cls}.csv")
        candidates = d[d.role == "candidate"]
        if cls != "broken_correlation":
            S.put(f"num{sig}Cand", len(candidates), f"per_model_{cls}.csv, rows with role candidate")
            units = pd.read_csv(judge / f"units_{cls}.csv.gz")
            S.put(f"num{sig}Units", f"{int((units.role == 'candidate').sum()):,}".replace(",", "\\,"), f"units_{cls}.csv.gz, rows with role candidate")
        if cls == "step":
            S.put(f"num{sig}NameFree", int(candidates.without_names.sum()), f"per_model_{cls}.csv, candidates that read no node names")
        S.put(f"num{sig}Faults", int(candidates.faults_k.max()), f"per_model_{cls}.csv, faults of the class judged (largest faults_k)")
        faulty = [r for r, v in runs.items() if v["fault_class"] == cls and not v["long_clean"] and (cls != "slow_drift" or "saturate" in v["run_type"])]
        S.put(f"num{sig}Boots", len({boot[r] for r in faulty}), "boots with at least one fault of the class" + (" (saturations only)" if cls == "slow_drift" else ""))
    fault_runs = [r for r, v in runs.items() if not v["long_clean"]]
    stack = [r for r in fault_runs if culprits[r].get("stack_node")]
    S.put("numRealNodeFaults", len(stack), "development fault runs whose target is a node of the stack (culprits.json)")
    S.put("numRealNodeMoveGroup", sum("move_group" in str(culprits[r].get("target")) for r in stack), "of them, with the target /move_group")
    correlation = [r for r, v in runs.items() if v["fault_class"] == "broken_correlation"]
    S.put("numCorrFaultsDummy", sum(1 for r in correlation if not culprits[r].get("stack_node")), "broken correlation runs on the dummy node")
    S.put("numCorrFaultsAll", len(correlation), "broken correlation runs")
    distance = long_clean_distance(runs, per_recording)
    S.put("numLongTimesLow", f"{float(distance.times.min()):.1f}", "long clean recordings: smallest (reference + judged windows) / reference")
    S.put("numLongTimesHigh", f"{float(distance.times.max()):.1f}", "the largest")
    order = sorted(range(len(S.macros)), key=lambda k: S.macros[k][len("\\newcommand{\\"):].split("}")[0])     # by the name of the macro
    S.macros, S.sources = [S.macros[k] for k in order], [S.sources[k] for k in order]
    return S, distance


def build(stage_outputs: Path, out_dir: Path) -> dict:
    S, distance = common_numbers(stage_outputs)
    out_dir = Path(out_dir)
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)
    (out_dir / "data").mkdir(parents=True, exist_ok=True)
    (out_dir / "tables/numbers_common.tex").write_text(S.tex())
    (out_dir / "tables/numbers_common_sources.md").write_text(S.sources_markdown(
        "Sources of the macros of numbers_common.tex", "Written from the judge stage of development (judge/, bound by the fingerprints of its run index), in the order of the names."))
    distance.to_csv(out_dir / "data/long_clean_distance_from_reference.csv", index=False)
    return dict(rows=len(distance), macros=len(S.macros))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ros2_anomaly.reports.macros", description="the macros that do not depend on the ordering of the detectors")
    ap.add_argument("--stage-outputs", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    account = build(a.stage_outputs, a.out)
    print(f"common: {account['macros']} macros, {account['rows']} long clean recordings")
    return 0


if __name__ == "__main__":
    sys.exit(main())
