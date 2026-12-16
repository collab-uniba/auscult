"""The stages of the reproduction, from the data deposit to the tables of the paper, in the order they run.

Each stage is a module with a `main(argv) -> int`; `python -m ros2_anomaly.reproduce STAGE [options]` runs one, and
`python -m ros2_anomaly.reproduce list` prints them. A stage whose module is not in this checkout says so and stops.

The reports stage reads the outputs of the earlier stages from one root folder laid out as follows, and writes the
tables, macros, sources, data and captions of the paper under an output folder:

    <stage outputs>/shortlists/shortlist.csv      optional: the shortlist of every class judged outside development (class,
                                                  place, model, config, rule, threshold); without it the generators of the
                                                  held-out sessions read configs/alarms/shortlist_outside_development.csv,
                                                  the lists the frozen runs judged
    <stage outputs>/test_boots/launch_judge/      areas.csv, measures_at_k.csv: the shortlist judged with the judge of the launch
    <stage outputs>/test_boots/step_and_drift/    summary/: counts.csv, areas.csv, drift_counts.csv, drift_areas.csv, drift_lead.csv
    <stage outputs>/test_boots/correlation/       summary/: counts.csv, areas.csv, area_intervals.csv, trees_areas.csv
    <stage outputs>/test_boots/measures_at_k/     measures_at_k.csv, checks.json
    <stage outputs>/drift/lead_per_model.csv      the lead of the slow drift detectors on the development boots
    <stage outputs>/judge/                        runs.json, culprits.json, per_model_<class>.csv, units_<class>.csv.gz, per_recording.csv.gz
    <stage outputs>/judge/harmonic/ and checks/   the per-model tables of the launch with the harmonic mean, and the checks around the shortlists
    <stage outputs>/alarms/step/, drift/, correlation/   the complete tables, shortlists, nested numbers and per-recording judgements of
                                                  the alarm methods
    <stage outputs>/measures_at_k/development/    the measures at k with the moving reference
    <stage outputs>/bench/scores/ and alarms/correlation_first_reference/   the bench files and the judgements on the first
                                                  protocol from which the measures at k of the broken correlation are computed
(each folder with its run_index.json). The tables of the closed boots also read data/development_two_procedures.csv,
which the tables of development write under the output folder first.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Stage:
    name: str
    does: str
    module: str


STAGES = (
    Stage("fetch", "the data deposit, downloaded by hand from Zenodo and checked with MANIFEST.sha256 (REPRODUCE.md)",
          "ros2_anomaly.data.deposit"),
    Stage("datasets", "build the launch datasets, the folds by boot and the sets of the closed boots", "ros2_anomaly.data.build_launch_dataset"),
    Stage("bench", "run the cells of the plan (the shortlists and their controls, or every cell)", "ros2_anomaly.orchestration.launch"),
    Stage("judge", "judgements on the first reference protocol, measures at k, areas per machine, harmonic mean, shortlist rule", "ros2_anomaly.evaluation"),
    Stage("alarms", "moving reference, gate and scale, betting, the two new broken-correlation models, shortlists", "ros2_anomaly.reproduce.step"),
    Stage("test-boots", "the frozen choices applied to the closed boots and to the division test", "ros2_anomaly.reproduce.test_boots"),
    Stage("columns", "the columns left out of the metric set", "ros2_anomaly.reproduce.columns"),
    Stage("column-sets", "the comparison of the column sets: table tab:columnsets-k1 and the kcc macros", "ros2_anomaly.reproduce.column_sets"),
    Stage("reports", "tables, macros, sources and data of the paper", "ros2_anomaly.reproduce.stages"),
)


def by_name(name: str) -> Stage:
    for s in STAGES:
        if s.name == name:
            return s
    raise KeyError(name)


def available(stage: Stage) -> bool:
    try:
        return importlib.util.find_spec(stage.module) is not None
    except ModuleNotFoundError:
        return False


def run(name: str, argv: list[str]) -> int:
    stage = by_name(name)
    if not available(stage):
        print(f"stage {name}: module {stage.module} is not in this checkout")
        return 2
    module = importlib.import_module(stage.module)
    entry = reports_main if name == "reports" else getattr(module, "main", None)
    if entry is None:
        print(f"stage {name}: module {stage.module} has no main(argv)")
        return 2
    return int(entry(argv) or 0)


def reports(stage_outputs: Path, out: Path, model_order: list | None = None, all_measures_at_k: bool = False) -> dict:
    """Every generator whose inputs are present under the stage outputs. model_order: the order in which the launch
    sorted the detectors, for the check of the measures at k on the first protocol. all_measures_at_k: the tables of every
    detector also with AUP@k and AUR@k, under supplementary/tables/ (reports/tables/development.py)."""
    from ros2_anomaly.reports import macros, measures_moving
    from ros2_anomaly.reports.tables import content, development, sealed
    done = {}
    if (stage_outputs / "bench/run_index.json").is_file() and (stage_outputs / "alarms/correlation_first_reference/run_index.json").is_file():
        done["measures_moving"] = measures_moving.build(stage_outputs, out, model_order)
    if all((stage_outputs / folder / "run_index.json").is_file() for folder in development.FILES):
        done["development"] = development.build(stage_outputs, out, all_measures_at_k)
    if (stage_outputs / "judge/run_index.json").is_file():
        done["common"] = macros.build(stage_outputs, out)
    from ros2_anomaly.reports import five_best
    shortlist = stage_outputs / "shortlists/shortlist.csv"
    if not shortlist.is_file():
        shortlist = five_best.OUTSIDE_DEVELOPMENT_SHORTLIST
    development = out / "data/development_two_procedures.csv"
    if all((stage_outputs / folder / "run_index.json").is_file() for folder in sealed.FILES) and development.is_file():
        done["sealed"] = sealed.build(stage_outputs, shortlist, development, out)
        content.write(out)
    if done:
        supplementary_text(out)
    return done


def supplementary_text(out: Path) -> None:
    """The supplementary material: every full table that has a main table, written last."""
    from ros2_anomaly.reports import five_best
    written = {t for t in five_best.SUPPLEMENTARY_TABLES if (out / "supplementary" / f"{t}.tex").is_file() and (out / f"{t}.tex").is_file()}
    (out / "supplementary").mkdir(parents=True, exist_ok=True)
    (out / "supplementary/content_supplementary.tex").write_text(five_best.supplementary_text(written))


def reports_main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ros2_anomaly.reproduce reports", description="tables, macros, sources and data of the paper")
    ap.add_argument("--stage-outputs", required=True, type=Path, help="root folder of the outputs of the earlier stages")
    ap.add_argument("--out", required=True, type=Path, help="output folder of the reports")
    ap.add_argument("--model-order", type=Path, help="one model per line: the order of the launch for the check of the measures at k")
    ap.add_argument("--all-measures-at-k", action="store_true",
                    help="also write the tables of every detector with AUF1@k, AUP@k and AUR@k under supplementary/tables/")
    a = ap.parse_args(argv)
    done = reports(a.stage_outputs, a.out, a.model_order.read_text().split() if a.model_order else None, a.all_measures_at_k)
    for name, account in done.items():
        print(f"{name}: {account['rows']} rows, {account['macros']} macros")
    if not done:
        print("no generator had its inputs")
    return 0 if done else 1
