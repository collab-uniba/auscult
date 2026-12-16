"""The tables of development: every detector of each class (three parts per class), the shortlist of each class with its
controls, the data of both, the development areas of the entries judged with two procedures, and the macros of the
development numbers with their sources.

Inputs, under the stage outputs; every folder has run_index.json with the fingerprints of its files:

    judge/harmonic/       per_model_<class>.csv: the units chosen for every detector of the launch with the harmonic mean over
                          the machines (area per machine and per training, mean and deviation over the folds, counts at the four
                          operating points, measures at k corrected for chance of the slow drift); measures_at_k.csv: the
                          measures at k of the units (rebased scores); nested.csv: the nested area of every detector
    judge/checks/         the checks around the shortlists: intervals.csv (95% interval of the harmonic mean),
                          positional_control.csv (AUF1@k from the order alone, against the positional control),
                          control_tests.csv (the area without rebasing, with the tail counted, without the recording with a
                          regime change, under the second reference protocol), catches_by_target.csv, column_sets.csv,
                          name_free_slow_drift_unscored.json
    alarms/step/          complete_table.csv, shortlist.csv, nested_summary.csv, against_fixed.csv, adapted_models.csv,
                          moving_inventory.csv, frozen_shortlist.json, and judgements/: index.csv and, for every unit judged
                          with the moving reference, <entry>__<procedure>/<reading>.csv.gz (procedure gate_and_scale or
                          fixed_thresholds; reading only_if_wrong, not_counted or always_counted)
    alarms/drift/         tables/full_table.csv, tables/adopted/areas.csv, tables/adopted/shortlist.json and the judgement of
                          the time to exhaustion with betting, judgements/betting/time_to_exhaustion/
    alarms/correlation/   shortlist.json, complete_table.csv, nested_per_model.csv, new_units.csv, nested_loose.json,
                          nested_strict.json, nested_strict_per_model.csv, judgements/<entry>/ (per_recording.csv.gz and
                          summary.json, moving reference), new_models/<model>/per_recording.csv.gz and nested_check/<model>.csv
    measures_at_k/development/  step.csv and correlation.csv (the measures at k with the moving reference) and checks.json
    drift/lead_per_model.csv    the lead of every slow drift detector on the development boots
    bench/scores/               the bench file of the Mahalanobis baseline with the moving reference, for its measures at k
                                with the frozen rule

Every detector keeps the numbers of the launch, except the detectors fitted on the reference of the run that the moving
reference judged again (their areas, folds and counts are computed here from the per-recording judgements, and checked
against the complete tables of their stage), the betting of the time to exhaustion, and the two models of the broken
correlation fitted on the boots. The order of each class is by area, with the place of its stage for ties, and gives the
shortlist again: the generator stops when it does not, or when a recomputed number does not match its stage.

In the shortlist table the Mahalanobis baseline of the step keeps the rule frozen for the rows of comparison
(reproduce/simple_rows.py, 3 of 6 with the fixed thresholds), as in the held-out tables, instead of the rule with the
largest area; the table of every detector shows the rule with the largest area, and the nested area chooses the rule again
inside each fold.

The tables of every detector (tables/tab_all_<class>_<part>.tex) give, of the measures at k over the folds, AUF1@k; with
all_measures_at_k (the option --all-measures-at-k) the same tables with AUF1@k, AUP@k and AUR@k are written as well, under
supplementary/tables/, with the same rows; the files written without the option do not change.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.evaluation.area import MACHINES, fold_harmonic_mean_and_std, harmonic_mean, log_area
from ros2_anomaly.evaluation.episodes import read_recording_table
from ros2_anomaly.reports import five_best, paper_names
from ros2_anomaly.reports.common import MacroSheet, sha256_of, tex_escape
from ros2_anomaly.reproduce import simple_rows

# (part of the file names, class code, name in the paper, part of the macro names, mark of the tables)
CLASSES = (("Step", "step", "Step", "Step", r"\clstep"), ("Broken_Correlation", "broken_correlation", "Broken Correlation", "Corr", r"\clcorr"),
           ("Slow_Drift", "slow_drift", "Slow Drift", "Drift", r"\cldrift"))
POINTS = ("p1over6", "p1over3", "p1", "p6")
TRAININGS = (("single_machine", MACHINES), ("two_robots", MACHINES[:2]), ("all_three", MACHINES))
RULE = {"S": "1 of 1", "K23": "2 of 3", "K36": "3 of 6", "CU": "cum. sum", "G": "grid"}
ROLE_TEXT = {"candidate": "candidate", "floor": "floor", "check": "control", "null": "null"}
PLACES = ("One", "Two", "Three", "Four", "Five", "N")
MACHINE_WORD = {"tiago": "Tiago", "tiago_pro": "Pro", "simulation": "Sim"}
NUMBER_WORDS = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}
MOVING, FIRST, NOT_JUDGED_AGAIN_MARK, ONE_REPETITION_MARK, LOOSE_MARK = "mov.", "first", r"$^{\ddagger}$", r"$^{\S}$", r"$^{\|}$"
# the two models of the broken correlation fitted on the development boots
NEW_MODELS = {"topic_graph_relations": dict(configuration="topic_graph_relations", rule="K36"),
              "learned_column_pairs": dict(configuration="learned_column_pairs", rule="S")}
# the Mahalanobis baseline and the rule frozen for its rows of comparison, per class (reproduce/simple_rows.py)
BASELINE = simple_rows.CONFIGURATION
FROZEN_BASELINE_RULE = {r.fault_class: r.rule for r in simple_rows.ROWS}
NEW_PREFIX = "not judged again with the moving reference: "
ONE_OF_FOUR = "one repetition of four"
SINGLE_UNIT_BETTING = "time_to_exhaustion|betting (phases 18, seeds 0-3)"
# the column sets of the checks: the larger sets of the columns read for a node, in the order of the paper
COLUMN_SETS = (("S0", 13), ("S4", 15), ("S3", 16), ("S1", 20), ("S2", 23))
COLUMN_SET_UNITS = (("step", "gradient_boosted_trees@all_three", "S", "TreesStep"), ("step", "tcn_forecaster_node_max@all_three", "K36", "TcnStep"),
                    ("step", "zscore#ce2e4a3058", "K23", "ZStep"), ("broken_correlation", "gradient_boosted_trees@all_three", "K36", "TreesCorr"),
                    ("broken_correlation", "tcn_forecaster_node_max@all_three", "K36", "TcnCorr"))
FILES = {"judge/harmonic": tuple(f"per_model_{c}.csv" for _, c, _, _, _ in CLASSES) + ("measures_at_k.csv", "nested.csv"),
         "judge/checks": ("intervals.csv", "positional_control.csv", "control_tests.csv", "catches_by_target.csv", "column_sets.csv",
                          "name_free_slow_drift_unscored.json"),
         "alarms/step": ("complete_table.csv", "shortlist.csv", "nested_summary.csv", "against_fixed.csv", "adapted_models.csv", "moving_inventory.csv",
                         "frozen_shortlist.json", "judgements/index.csv"),
         "alarms/drift": ("tables/full_table.csv", "tables/adopted/areas.csv", "tables/adopted/shortlist.json",
                          "judgements/betting/time_to_exhaustion/per_recording.csv.gz", "judgements/betting/time_to_exhaustion/done.json"),
         "alarms/correlation": ("shortlist.json", "complete_table.csv", "nested_per_model.csv", "new_units.csv", "nested_loose.json", "nested_strict.json",
                                "nested_strict_per_model.csv"),
         "measures_at_k/development": ("step.csv", "correlation.csv", "checks.json"),
         "drift": ("lead_per_model.csv",)}
HEAD_ALL = {3: r"""\begin{tabularx}{\textwidth}{@{}r l >{\raggedright\arraybackslash}X l r c c c c c l l r@{}}
\toprule
 & & & & & \multicolumn{3}{c}{Area by training (TIAGo / TIAGo Pro / Sim.)} & \multicolumn{2}{c}{Mean $\pm$ s.d. over the folds} & & & \\
\cmidrule(lr){6-8}\cmidrule(lr){9-10}
\# & Model & Config & Fit & Area & Each machine & TIAGo + Pro & All three & Area & AUF1@$k$ & Ref. & Thr. & Fixed \\
\midrule
""", 2: r"""\begin{tabularx}{\textwidth}{@{}r l >{\raggedright\arraybackslash}X l r c c c c c l r@{}}
\toprule
 & & & & & \multicolumn{3}{c}{Area by training (TIAGo / TIAGo Pro / Sim.)} & \multicolumn{2}{c}{Mean $\pm$ s.d. over the folds} & & \\
\cmidrule(lr){6-8}\cmidrule(lr){9-10}
\# & Model & Config & Fit & Area & Each machine & TIAGo + Pro & All three & Area & AUF1@$k$ & Thr. & Fixed \\
\midrule
"""}
HEAD_ALL_MEASURES = {3: r"""\begin{tabularx}{\textwidth}{@{}r l >{\raggedright\arraybackslash}X l r c c c c c c c l l r@{}}
\toprule
 & & & & & \multicolumn{3}{c}{Area by training (TIAGo / TIAGo Pro / Sim.)} & \multicolumn{4}{c}{Mean $\pm$ s.d. over the folds} & & & \\
\cmidrule(lr){6-8}\cmidrule(lr){9-12}
\# & Model & Config & Fit & Area & Each machine & TIAGo + Pro & All three & Area & AUF1@$k$ & AUP@$k$ & AUR@$k$ & Ref. & Thr. & Fixed \\
\midrule
""", 2: r"""\begin{tabularx}{\textwidth}{@{}r l >{\raggedright\arraybackslash}X l r c c c c c c c l r@{}}
\toprule
 & & & & & \multicolumn{3}{c}{Area by training (TIAGo / TIAGo Pro / Sim.)} & \multicolumn{4}{c}{Mean $\pm$ s.d. over the folds} & & \\
\cmidrule(lr){6-8}\cmidrule(lr){9-12}
\# & Model & Config & Fit & Area & Each machine & TIAGo + Pro & All three & Area & AUF1@$k$ & AUP@$k$ & AUR@$k$ & Thr. & Fixed \\
\midrule
"""}
EXTRA_COLUMNS = {"step": 3, "broken_correlation": 3, "slow_drift": 2}
HEAD_SHORTLIST = r"""\begin{tabularx}{\textwidth}{@{}l l >{\raggedright\arraybackslash}X l l r c c c c c c c r@{}}
\toprule
 & & & & & & \multicolumn{3}{c}{Area by training (TIAGo / TIAGo Pro / Sim.)} & \multicolumn{4}{c}{Mean $\pm$ s.d. over the folds} & \\
\cmidrule(lr){7-9}\cmidrule(lr){10-13}
 & Model & Config & Fit & Alarm rule & Area & Each machine & TIAGo + Pro & All three & Area & AUF1@$k$ & AUP@$k$ & AUR@$k$ & Nested \\
\midrule
"""
TAIL = "\n\\bottomrule\n\\end{tabularx}\n"
STATUS = {"judged_again": "judged again with the moving reference", "not_judged_again": "fitted on the run, not judged again with the moving reference: launch numbers",
          "launch": "launch numbers", "betting": "betting", "new": "new model of the class, moving reference and fixed thresholds"}
THRESHOLD = {"gated": "gate_and_scale_warning_counted_only_if_wrong", "fixed": "fixed_thresholds", "betting": "betting_theoretical_threshold"}
REFERENCE = {True: "moving_reference_24_windows", False: "first_reference_protocol"}
NESTED_AS = {"strict": "strict: nothing from the judged fold",
             "checker": "strict: nothing from the judged fold; variant choice redone by the checker of the two models (harmonic mean)",
             "loose": "loose: inner-fold thresholds also set on the judged fold"}


def percent(x) -> int:
    return int(math.floor(100 * float(x) + 0.5))


def nearest(x) -> int:
    return int(math.floor(float(x) + 0.5))


def bold(text) -> str:
    return r"\textbf{" + str(text) + "}"


def fold_cell(mean, sd) -> str:
    """Mean and standard deviation over the folds, in points: zero below chance, 100 when every fold is perfect."""
    if mean != mean:
        return "n.a."
    if mean < 0:
        return r"0$^{\ast}$"
    m, d = float(mean), (float(sd) if sd == sd else float("nan"))
    if m >= 99.95 and (d != d or d < 0.05):
        return r"100$^{\dagger}$"
    if d != d:
        return str(nearest(m))
    if m >= 99.5:
        return f"{m:.1f} $\\pm$ {d:.1f}"
    a, b = nearest(m), nearest(d)
    return "0" if a == 0 and b == 0 else f"{a} $\\pm$ {b}"


def training_cell(r, training, machines, highlighted) -> str:
    v = [r.get(f"{training}__area_{m}") for m in machines]
    if all(x != x for x in v):
        return "--"
    text = " / ".join("--" if x != x else str(percent(x)) for x in v)
    return bold(text) if highlighted else text


def recording_tensors(R: pd.DataFrame):
    """P (machine, fold, point) catches with the right node, G (machine, fold) faults, E false episodes and O clean hours of
    one unit, from its per-recording table, averaged over the repetitions."""
    nrep = int(R.repetition.nunique())
    P, G, E, O = np.zeros((3, 5, 4)), np.zeros((3, 5)), np.zeros((3, 5, 4)), np.zeros((3, 5, 4))
    for (m, f), g in R.groupby(["machine", "fold"]):
        i, k = MACHINES.index(str(m)), int(f)
        ev = g[g.event.astype(bool)]
        G[i, k] = len(ev) / nrep
        hours = float(g.clean_hours.sum()) / nrep
        for j, p in enumerate(POINTS):
            P[i, k, j] = float(ev[f"right_node_{p}"].astype(float).sum()) / nrep
            E[i, k, j] = float(g[f"false_episodes_{p}"].sum()) / nrep
            O[i, k, j] = hours
    return P, G, E, O


def unit_areas(P, G, E, O) -> np.ndarray:
    """The area of every machine on the union of the folds, from the tensors of one unit."""
    with np.errstate(all="ignore"):
        y = P.sum(1) / G.sum(1)[:, None]
        x = E.sum(1) / O.sum(1)
    a = log_area(x, y)
    a[G.sum(1) <= 0] = np.nan
    return a


def machine_counts(P, G, E, O) -> dict:
    """Faults, catches with the right node and false alarms per hour per machine and point, all the folds together."""
    out = {}
    for i, m in enumerate(MACHINES):
        out[f"faults_{m}"] = float(G[i].sum())
        for j, p in enumerate(POINTS):
            out[f"caught_right_node_{p}_{m}"] = float(P[i, :, j].sum())
            with np.errstate(all="ignore"):
                out[f"false_alarms_per_hour_{p}_{m}"] = float(E[i, :, j].sum() / O[i, :, j].sum())
    return out


def fitted_on(model: str) -> str:
    return paper_names.fitted_on(model)


def read_inputs(root: Path) -> None:
    """Every file against the fingerprints of the run index of its folder."""
    for folder, names in FILES.items():
        fingerprints = json.loads((root / folder / "run_index.json").read_text())["fingerprints"]
        for name in names:
            assert fingerprints[name] == sha256_of(root / folder / name), (folder, name)


def _checked(root: Path, folder: str, name: str) -> Path:
    fingerprints = json.loads((root / folder / "run_index.json").read_text())["fingerprints"]
    assert fingerprints[name] == sha256_of(root / folder / name), (folder, name)
    return root / folder / name


class _Development:
    """The development judgements, read once, with the recomputations that check them."""

    def __init__(self, root: Path) -> None:
        read_inputs(root)
        h, c, st, dr, co, mk = (root / f for f in ("judge/harmonic", "judge/checks", "alarms/step", "alarms/drift", "alarms/correlation",
                                                    "measures_at_k/development"))
        self.root = root
        # the role «null» is a value, not a missing cell
        self.per_model = {code: pd.read_csv(h / f"per_model_{code}.csv", keep_default_na=False, na_values=[""]) for _, code, _, _, _ in CLASSES}
        self.launch_k = pd.read_csv(h / "measures_at_k.csv")
        nested = pd.read_csv(h / "nested.csv")
        self.nested = nested[nested.machine_rule == "harmonic"].set_index(["fault_class", "model"])
        self.intervals, self.positional = pd.read_csv(c / "intervals.csv"), pd.read_csv(c / "positional_control.csv")
        self.control_tests, self.by_target = pd.read_csv(c / "control_tests.csv"), pd.read_csv(c / "catches_by_target.csv")
        self.column_sets = pd.read_csv(c / "column_sets.csv")
        self.unscored = json.loads((c / "name_free_slow_drift_unscored.json").read_text())
        self.step_table = pd.read_csv(st / "complete_table.csv")
        self.step_shortlist = pd.read_csv(st / "shortlist.csv", dtype={"place": str})
        self.step_nested = pd.read_csv(st / "nested_summary.csv").iloc[0]
        self.against_fixed = pd.read_csv(st / "against_fixed.csv", keep_default_na=False, na_values=[""])
        self.adapted = pd.read_csv(st / "adapted_models.csv", keep_default_na=False)
        self.inventory = pd.read_csv(st / "moving_inventory.csv").set_index("model")
        self.step_frozen = json.loads((st / "frozen_shortlist.json").read_text())
        self.step_index = pd.read_csv(st / "judgements/index.csv")
        self.drift_table = pd.read_csv(dr / "tables/full_table.csv").set_index("model")
        self.drift_adopted = json.loads((dr / "tables/adopted/shortlist.json").read_text())
        self.drift_areas = pd.read_csv(dr / "tables/adopted/areas.csv", dtype={"place": str})
        self.betting_done = json.loads((dr / "judgements/betting/time_to_exhaustion/done.json").read_text())
        self.betting = read_recording_table(dr / "judgements/betting/time_to_exhaustion/per_recording.csv.gz")
        self.corr_shortlist = json.loads((co / "shortlist.json").read_text())
        self.corr_table = pd.read_csv(co / "complete_table.csv", dtype={"place": str}, keep_default_na=False, na_values=[""]).set_index("model")
        self.corr_nested = pd.read_csv(co / "nested_per_model.csv").set_index("model")
        self.corr_new_units = pd.read_csv(co / "new_units.csv")
        self.corr_loose = json.loads((co / "nested_loose.json").read_text())
        self.corr_strict = json.loads((co / "nested_strict.json").read_text())
        self.corr_strict_per_model = pd.read_csv(co / "nested_strict_per_model.csv").set_index("model")
        self.k_step = pd.read_csv(mk / "step.csv").set_index("entry")
        self.k_corr = pd.read_csv(mk / "correlation.csv").set_index("model_id")
        self.k_checks = json.loads((mk / "checks.json").read_text())
        assert all(v["passed"] for v in self.k_checks.values()), self.k_checks
        assert self.k_checks["correlation_launch_units_recomputed"]["output_sha256"] == sha256_of(mk / "correlation.csv")
        self.lead = pd.read_csv(root / "drift/lead_per_model.csv")
        self.checker = {}
        for m in NEW_MODELS:
            d = pd.read_csv(_checked(root, "alarms/correlation", f"nested_check/{m}.csv")).set_index("criterion")
            self.checker[m] = dict(bench=float(d.loc["area", "area"]) / 100, mean=float(d.loc["arithmetic_mean", "area"]) / 100)

    def step_judgement(self, model: str, rule: str, procedure: str, reading: str) -> pd.DataFrame:
        g = self.step_index[(self.step_index.model == model) & (self.step_index.rule == rule) & (self.step_index.procedure == procedure)]
        assert len(g) == 1, (model, rule, procedure, len(g))
        return read_recording_table(_checked(self.root, "alarms/step", f"judgements/{g.folder.iloc[0]}/{reading}.csv.gz"))

    def step_configuration(self, model: str, rule: str, procedure: str) -> str:
        g = self.step_index[(self.step_index.model == model) & (self.step_index.rule == rule) & (self.step_index.procedure == procedure)]
        return str(g.configuration.iloc[0])

    def corr_judgement(self, model: str, rule: str):
        entry = f"{model}@moving24.{rule}.broken_correlation"
        summary = json.loads(_checked(self.root, "alarms/correlation", f"judgements/{entry}/summary.json").read_text())
        return summary, read_recording_table(_checked(self.root, "alarms/correlation", f"judgements/{entry}/per_recording.csv.gz"))

    def new_model_judgement(self, model: str) -> pd.DataFrame:
        R = read_recording_table(_checked(self.root, "alarms/correlation", f"new_models/{model}/per_recording.csv.gz"))
        return R[R.entry == f"{model}@moving24"]

    def launch_k_fold(self, cls: str, r) -> list:
        """The measures at k of a launch unit over the folds: [(mean, deviation)] for AUF1, AUP and AUR, in points."""
        if cls == "slow_drift":
            return [(100 * float(r[f"{a}_at_k_corrected_fold_mean"]), 100 * float(r[f"{a}_at_k_corrected_fold_std"])) for a in ("auf1", "aup", "aur")]
        K = self.launch_k
        g = K[(K.fault_class == cls) & (K.configuration == r.configuration) & (K.rule == r.rule)]
        assert len(g) == 1, (cls, r.model, len(g))
        g = g.iloc[0]
        return [(float(g[f"{a}_at_k_fold_mean_rebased"]), float(g[f"{a}_at_k_fold_std_rebased"])) for a in ("auf1", "aup", "aur")]


def launch_rows(J: _Development, cls: str) -> list:
    """The detectors of a class with the numbers of the launch, in the order of the per-model table."""
    out = []
    for i, (_, r) in enumerate(J.per_model[cls].iterrows()):
        candidate = r.role == "candidate"
        model, config = paper_names.paper_name(r.model)
        kf = J.launch_k_fold(cls, r)
        adapted = fitted_on(r.model) in ("run", "--") and bool(r.same_detector)
        training_cells = []
        for training, machines in TRAININGS:
            chosen = r.training == training
            if adapted and training != "single_machine":
                training_cells.append("=")
            else:
                training_cells.append(training_cell(r, training, machines, chosen or (adapted and training == "single_machine")))
        folds = [fold_cell(100 * r.area_fold_harmonic_mean, 100 * r.area_fold_harmonic_std)] + [fold_cell(a, b) for a, b in kf]
        model_text = tex_escape(model) + (r"$^{\circ}$" if bool(r.without_names) else "")
        config_text = tex_escape(config) + ("" if candidate else " (" + ROLE_TEXT[r.role] + ")")
        row = dict(model=model, config=config, model_id=r.model, role=ROLE_TEXT[r.role], without_names=bool(r.without_names), fitted_on=fitted_on(r.model),
                   unit=f"{r.configuration}|{r.rule}", training=r.training, alarm_rule=RULE[r.rule],
                   area_harmonic=round(100 * r.area_harmonic, 2), area_tiago=round(100 * r.area_tiago, 2), area_tiago_pro=round(100 * r.area_tiago_pro, 2),
                   area_simulation=None if r.area_simulation != r.area_simulation else round(100 * r.area_simulation, 2),
                   area_worst_machine=round(100 * np.nanmin([r.area_tiago, r.area_tiago_pro, r.area_simulation]), 2),
                   area_fold_mean=round(100 * r.area_fold_harmonic_mean, 2),
                   area_fold_std=round(100 * r.area_fold_harmonic_std, 2) if r.area_fold_harmonic_std == r.area_fold_harmonic_std else None)
        for a, (m_, s_) in zip(("auf1", "aup", "aur"), kf):
            row[f"{a}_at_k_fold_mean"] = round(m_, 2)
            row[f"{a}_at_k_fold_std"] = round(s_, 2) if s_ == s_ else None
        for training, machines in TRAININGS:
            for m in machines:
                v = r.get(f"{training}__area_{m}")
                row[f"area__{training}__{m}"] = None if v != v else round(100 * float(v), 2)
            row[f"unit__{training}"] = None if r.get(f"{training}__configuration") != r.get(f"{training}__configuration") else \
                f"{r.get(training + '__configuration')}|{r.get(training + '__rule')}"
        for p in POINTS:
            for m in MACHINES:
                if r.get(f"faults_{m}") == r.get(f"faults_{m}"):
                    row[f"caught_right_node_{p}_{m}"] = r.get(f"caught_right_node_{p}_{m}")
                    row[f"false_alarms_per_hour_{p}_{m}"] = r.get(f"false_alarms_per_hour_{p}_{m}")
        for m in MACHINES:
            row[f"faults_{m}"] = r.get(f"faults_{m}")
        out.append(dict(model=r.model, role=r.role, candidate=candidate, without_names=bool(r.without_names), order=i,
                        area=float(r.area_harmonic), mean=float(r.area_mean), configuration=str(r.configuration), rule=str(r.rule), training=r.training,
                        cells=[model_text, config_text, fitted_on(r.model), bold(percent(r.area_harmonic))] + training_cells + folds[:2],
                        fold_k=folds[2:], csv=row, r=r, ref=FIRST, thr="fixed", plain="--", status="launch",
                        machine_areas=[float(r.area_tiago), float(r.area_tiago_pro), float(r.area_simulation)]))
    return out


def moving_csv(cv: dict, configuration, rule, a, fm, fd, kf, P, G, E, O) -> None:
    cv.update(unit=f"{configuration}|{rule}", training="single_machine", alarm_rule=RULE[rule],
              area_harmonic=round(100 * harmonic_mean(a), 2), area_tiago=round(100 * a[0], 2), area_tiago_pro=round(100 * a[1], 2),
              area_simulation=round(100 * a[2], 2), area_worst_machine=round(100 * float(np.min(a)), 2), area_fold_mean=round(100 * fm, 2),
              area_fold_std=round(100 * fd, 2) if fd == fd else None)
    for k, (m_, d_) in zip(("auf1", "aup", "aur"), kf):
        cv[f"{k}_at_k_fold_mean"] = round(m_, 2) if m_ == m_ else None
        cv[f"{k}_at_k_fold_std"] = round(d_, 2) if d_ == d_ else None
    for training, machines in TRAININGS:
        for m in machines:
            cv[f"area__{training}__{m}"] = round(100 * a[MACHINES.index(m)], 2) if training == "single_machine" else None
        cv[f"unit__{training}"] = f"{configuration}|{rule}" if training == "single_machine" else None
    cv.update(machine_counts(P, G, E, O))


class Development:
    """The rows of the three classes, their order, the shortlists and the numbers."""

    def __init__(self, root: Path) -> None:
        J = self.J = _Development(root)
        self.all = {code: launch_rows(J, code) for _, code, _, _, _ in CLASSES}
        self.tensors = {}
        self.one_of_four = {"step": set(), "broken_correlation": set()}
        self._shortlists()
        self._step()
        self._frozen_baseline()
        self._drift()
        self._correlation()
        self.order = {code: self._order(code) for _, code, _, _, _ in CLASSES}
        self._check_order()

    # ---- the shortlists of the alarm stages
    def _shortlists(self) -> None:
        J = self.J
        step = [(str(x.model), str(x.rule)) for x in J.step_shortlist.itertuples()]
        assert [(v["model"], v["rule"]) for v in J.step_frozen["entries"]] == step, "the frozen step shortlist is the development shortlist"
        corr = [(v["model"], v["rule"]) for v in J.corr_shortlist["entries"]]
        assert [v["without_names"] for v in J.corr_shortlist["entries"]] == [False] * 5 + [True]
        drift = [(v["model"], v["rule"]) for v in J.drift_adopted["shortlist"]]
        assert [v["place"] for v in J.drift_adopted["shortlist"]] == ["1", "2", "3", "4", "5", "N"]
        self.shortlists = {"step": step, "broken_correlation": corr, "slow_drift": drift}

    # ---- the step: the detectors fitted on the run, judged again with the moving reference
    def _step(self) -> None:
        J, T = self.J, self.J.step_table.set_index("model")
        place = dict(zip(J.step_table.model, J.step_table.candidate_place))
        for x in self.all["step"]:
            x["chain_place"] = float(place[x["model"]]) if place[x["model"]] == place[x["model"]] else 1e9
        counts = {p: len(J.step_table[J.step_table.protocol == p]) for p in ("moving24", "not_judged_again", "launch")}
        assert sum(counts.values()) == len(J.step_table) and counts["moving24"] == J.step_index.model.nunique(), counts
        assert set(J.step_table[J.step_table.protocol == "moving24"].fitted_on) == {"run"} and set(J.step_table[J.step_table.protocol == "not_judged_again"].fitted_on) == {"run"}
        worst = {"areas": 0.0, "fixed": 0.0}
        for x in self.all["step"]:
            t = T.loc[x["model"]]
            if t.protocol == "launch":
                assert abs(100 * x["area"] - t.area) < 5.1e-5, x["model"]          # the detectors fitted on the boots keep the launch numbers
                continue
            if t.protocol == "not_judged_again":
                x.update(ref=FIRST + NOT_JUDGED_AGAIN_MARK, status="not_judged_again", reason=str(t.reason))
                continue
            m, rule = x["model"], str(t.rule)
            configuration = str(t.unit).split("|")[0]
            gated = t.procedure == "gate_and_scale"
            c_gated, c_fixed = J.step_configuration(m, rule, "gate_and_scale"), J.step_configuration(m, rule, "fixed_thresholds")
            assert c_gated == c_fixed and c_fixed.split("@")[0] == configuration.split("@")[0], (m, configuration, c_fixed)
            R = J.step_judgement(m, rule, "gate_and_scale", "only_if_wrong") if gated else J.step_judgement(m, rule, "fixed_thresholds", "not_counted")
            P, G, E, O = recording_tensors(R)
            a = unit_areas(P, G, E, O)
            h = harmonic_mean(a)
            a_fixed = unit_areas(*recording_tensors(J.step_judgement(m, rule, "fixed_thresholds", "not_counted")))
            h_fixed = harmonic_mean(a_fixed)
            worst["areas"] = max(worst["areas"], abs(100 * h - t.area), *[abs(100 * a[i] - t[f"area_{mm}"]) for i, mm in enumerate(MACHINES)])
            worst["fixed"] = max(worst["fixed"], abs(100 * h_fixed - t.area_fixed_thresholds))
            if gated:
                assert abs(100 * harmonic_mean(unit_areas(*recording_tensors(J.step_judgement(m, rule, "gate_and_scale", "only_if_wrong")))) - t.area_method_only_if_wrong) < 5.1e-5
            fm, fd, _ = fold_harmonic_mean_and_std(P, G, E, O)
            if int(J.inventory.loc[m, "repetitions"]) > 1 and int(R.repetition.nunique()) == 1:
                self.one_of_four["step"].add(m)
            self.tensors[("step", m)] = dict(P=P, G=G, E=E, O=O)
            model, config = paper_names.paper_name(m)
            model_text = tex_escape(model) + (r"$^{\circ}$" if x["without_names"] else "")
            config_text = tex_escape(config) + ("" if x["candidate"] else " (" + ROLE_TEXT[x["role"]] + ")")
            assert x["cells"][5] == "=" and x["cells"][6] == "=", (m, x["cells"])
            each = bold(" / ".join(str(percent(v)) for v in a))
            k = J.k_step.loc[m]
            assert k.rule == rule and k.procedure == ("gated" if gated else "fixed"), (m, k.rule, k.procedure)
            kf = [(float(k[f"{q}_at_k_fold_mean"]), float(k[f"{q}_at_k_fold_std"])) for q in ("auf1", "aup", "aur")]
            x["cells"] = [model_text, config_text, "run", bold(percent(h)), each, "=", "=", fold_cell(100 * fm, 100 * fd), fold_cell(*kf[0])]
            x["fold_k"] = [fold_cell(*kf[1]), fold_cell(*kf[2])]
            x.update(area=h, mean=float(np.nanmean(a)), configuration=configuration, rule=rule, status="judged_again", machine_areas=[float(v) for v in a], kf=kf,
                     ref=MOVING + (ONE_REPETITION_MARK if m in self.one_of_four["step"] else ""), thr="gated" if gated else "fixed",
                     plain=str(percent(h_fixed)) if gated else "=", area_fixed=h_fixed, machine_areas_fixed=[float(v) for v in a_fixed],
                     nested=float(t.nested_area) / 100)
            cv = x["csv"]
            cv.update(unit=f"{configuration}|{rule}", training="single_machine", alarm_rule=RULE[rule], area_harmonic=round(100 * h, 2),
                      area_tiago=round(100 * a[0], 2), area_tiago_pro=round(100 * a[1], 2), area_simulation=round(100 * a[2], 2),
                      area_worst_machine=round(100 * float(np.min(a)), 2), area_fold_mean=round(100 * fm, 2), area_fold_std=round(100 * fd, 2) if fd == fd else None)
            for q, (m_k, d_k) in zip(("auf1", "aup", "aur"), kf):
                cv[f"{q}_at_k_fold_mean"] = round(m_k, 2)
                cv[f"{q}_at_k_fold_std"] = round(d_k, 2) if d_k == d_k else None
            for training, machines in TRAININGS:
                for mm in machines:
                    cv[f"area__{training}__{mm}"] = round(100 * a[MACHINES.index(mm)], 2) if training == "single_machine" else None
                cv[f"unit__{training}"] = f"{configuration}|{rule}" if training == "single_machine" else None
            cv.update(machine_counts(P, G, E, O))
        assert worst["areas"] < 5.1e-5 and worst["fixed"] < 5.1e-5, worst
        noted = set(J.adapted[J.adapted.note.astype(str).str.contains(ONE_OF_FOUR)].model)
        assert self.one_of_four["step"] == noted, (self.one_of_four["step"], noted)
        for x in self.all["step"]:
            t = T.loc[x["model"]]
            if x["status"] == "launch":
                assert abs(100 * float(J.nested.loc[("step", x["model"]), "nested"]) - t.nested_area) < 5.1e-5, x["model"]
            if x["status"] != "judged_again":
                x["nested"] = float(J.nested.loc[("step", x["model"]), "nested"])

    # ---- the row of comparison of the Mahalanobis baseline of the step, with its frozen rule
    def _frozen_baseline(self) -> None:
        """The Mahalanobis baseline of the step in the shortlist table keeps the rule frozen for the rows of comparison
        (reproduce/simple_rows.py, the rule of the held-out tables), with the fixed thresholds: its areas, folds and
        measures at k come from the judgement of the step stage at that rule and from its bench file. The table of every
        detector keeps the rule with the largest area; the nested area chooses the rule again inside each fold, as for
        every other row, and stays the one of the complete table."""
        from ros2_anomaly.reports import measures_moving
        J, self.frozen = self.J, {}
        x = next((y for y in self.all["step"] if y["model"] == BASELINE), None)
        rule = FROZEN_BASELINE_RULE["step"]
        if x is None or x.get("status") != "judged_again" or (x["rule"] == rule and x["thr"] == "fixed"):
            return
        configuration = J.step_configuration(BASELINE, rule, "fixed_thresholds")
        R = J.step_judgement(BASELINE, rule, "fixed_thresholds", "not_counted")
        P, G, E, O = recording_tensors(R)
        a = unit_areas(P, G, E, O)
        h = harmonic_mean(a)
        fm, fd, _ = fold_harmonic_mean_and_std(P, G, E, O)
        name = f"scores/{measures_moving.bench_key(configuration, 'moving24')}.pkl"
        k = measures_moving.unit(BASELINE, _checked(J.root, "bench", name), R, rule, None,
                                 dict(configuration=configuration, procedure="fixed"), fault_class="step")
        kf = [(round(float(k[f"{q}_at_k_fold_mean"]), 6), round(float(k[f"{q}_at_k_fold_std"]), 6)) for q in ("auf1", "aup", "aur")]
        each = bold(" / ".join(str(percent(v)) for v in a))
        self.frozen[("step", BASELINE)] = dict(
            x, rule=rule, thr="fixed", plain="=", area=h, mean=float(np.nanmean(a)), configuration=configuration,
            machine_areas=[float(v) for v in a], area_fixed=h, machine_areas_fixed=[float(v) for v in a], kf=kf,
            cells=x["cells"][:3] + [bold(percent(h)), each, "=", "=", fold_cell(100 * fm, 100 * fd), fold_cell(*kf[0])],
            fold_k=[fold_cell(*kf[1]), fold_cell(*kf[2])])

    def comparison_row(self, cls: str, model: str) -> dict:
        """A row of comparison of the shortlist table: the frozen rule for the Mahalanobis baseline of the step, the row of
        the table of every detector otherwise."""
        return self.frozen.get((cls, model)) or self.row_of(cls, model)

    # ---- the slow drift: betting for the time to exhaustion
    def _drift(self) -> None:
        J = self.J
        first = J.drift_areas[J.drift_areas.model == "time_to_exhaustion"].iloc[0]
        assert first.procedure == "betting" and first.rule == "K36" and first.configuration == "time_to_exhaustion"
        done = J.betting_done
        assert done["procedure"] == "betting" and done["parameters"] == {"threshold_kind": "theoretical", "phases": 18} and sorted(done["seeds"]) == [0, 1, 2, 3]
        P, G, E, O = recording_tensors(J.betting)
        a = unit_areas(P, G, E, O)
        assert np.allclose(a, [first.area_tiago, first.area_tiago_pro, first.area_simulation], atol=1e-12) and abs(harmonic_mean(a) - first.area) < 1e-12
        assert abs(100 * first.area - J.drift_table.loc["time_to_exhaustion", "area_betting"]) < 1e-9
        fm, fd, _ = fold_harmonic_mean_and_std(P, G, E, O)
        self.tensors[("slow_drift", "time_to_exhaustion")] = dict(P=P, G=G, E=E, O=O)
        self.drift_other_unit = []
        for x in self.all["slow_drift"]:
            m = x["model"]
            st = J.drift_table.loc[m]
            # the full table of the stage speaks of the unit it chose for the model; where it carries that unit and the unit
            # is not the one of the per-model table (a table written under another culprit rank limit), there is nothing to compare
            if "launch_unit" in st.index and str(st.launch_unit) != f"{x['configuration']}|{x['rule']}":
                self.drift_other_unit.append(m)
            else:
                if st.status == "judged again":       # the fixed thresholds judged again give the launch
                    assert abs(100 * x["area"] - st.area_fixed_thresholds) < 5.1e-3, m
                assert abs(100 * x["area"] - st.launch_area) < 5.1e-3, m
            x["plain"] = "="
            x["nested"] = float(J.nested.loc[("slow_drift", m), "nested"])
            if m != "time_to_exhaustion":
                continue
            fixed_area = x["area"]
            model, config = paper_names.paper_name(m)
            assert x["cells"][5] == "=" and x["cells"][6] == "="
            x["cells"] = [tex_escape(model), tex_escape(config), "run", bold(percent(first.area)), bold(" / ".join(str(percent(v)) for v in a)), "=", "=",
                          fold_cell(100 * fm, 100 * fd), "n.a."]
            x["fold_k"] = ["n.a.", "n.a."]
            x.update(area=float(first.area), mean=float(np.nanmean(a)), status="betting", thr="betting", plain=str(percent(fixed_area)), area_plain=fixed_area,
                     machine_areas=[float(v) for v in a], nested=float(first.nested_area_fixed_model))
            cv = x["csv"]
            cv.update(alarm_rule="betting", area_harmonic=round(100 * first.area, 2), area_tiago=round(100 * a[0], 2), area_tiago_pro=round(100 * a[1], 2),
                      area_simulation=round(100 * a[2], 2), area_worst_machine=round(100 * float(np.min(a)), 2), area_fold_mean=round(100 * fm, 2),
                      area_fold_std=round(100 * fd, 2))
            for q in ("auf1", "aup", "aur"):
                cv[f"{q}_at_k_fold_mean"] = None
                cv[f"{q}_at_k_fold_std"] = None
            for training, machines in TRAININGS:
                for mm in machines:
                    cv[f"area__{training}__{mm}"] = round(100 * a[MACHINES.index(mm)], 2) if training == "single_machine" else None
                cv[f"unit__{training}"] = SINGLE_UNIT_BETTING if training == "single_machine" else None
            cv.update(machine_counts(P, G, E, O))
        for w in J.drift_areas.itertuples():                 # the other entries of the adopted shortlist keep the nested area of the launch
            if w.model != "time_to_exhaustion":
                assert abs(float(w.nested_area_fixed_model) - float(J.nested.loc[("slow_drift", w.model), "nested"])) < 1e-6, w.model

    # ---- the broken correlation: the detectors fitted on the run judged again, and the two new models
    def _correlation(self) -> None:
        J, T, N = self.J, self.J.corr_table, self.J.corr_nested
        worst = {"areas": 0.0, "new_units": 0.0}
        self.one_of_four["broken_correlation"] = set(T.index[T.note.astype(str).str.contains(ONE_OF_FOUR)])
        for x in self.all["broken_correlation"]:
            m = x["model"]
            t = T.loc[m]
            x["launch_area"] = x["area"]
            if not bool(t.adapted_on_run):                      # fitted on the boots: the numbers of the launch
                assert x["status"] == "launch" and abs(100 * x["area"] - 100 * float(t.area)) < 5.1e-3, m
                x["nested"] = float(N.loc[m, "nested"])
                assert abs(x["nested"] - float(J.nested.loc[("broken_correlation", m), "nested"])) < 1e-6, m
                continue
            if not bool(t.judged_again):                        # fitted on the run, not judged again
                x.update(ref=FIRST + NOT_JUDGED_AGAIN_MARK, status="not_judged_again", reason=str(t.note).replace(NEW_PREFIX, ""))
                x["nested"] = float(J.nested.loc[("broken_correlation", m), "nested"])
                continue
            configuration, rule = str(N.loc[m, "configuration"]), str(N.loc[m, "rule"])
            assert str(N.loc[m, "protocol"]).startswith("moving24") and str(t.unit) == f"{configuration}, {rule}", (m, t.unit)
            summary, R = J.corr_judgement(m, rule)
            assert summary["configuration"] == configuration and summary["rule"] == rule and summary["reference"] == "moving24" and summary["fault_class"] == "broken_correlation", m
            P, G, E, O = recording_tensors(R)
            a = unit_areas(P, G, E, O)
            h = harmonic_mean(a)
            u = J.corr_new_units[(J.corr_new_units.model == m) & (J.corr_new_units.rule == rule)]
            assert len(u) == 1, m
            worst["areas"] = max(worst["areas"], abs(100 * h - 100 * float(t.area)), *[abs(100 * a[i] - 100 * float(t[f"area_{mm}"])) for i, mm in enumerate(MACHINES)])
            worst["new_units"] = max(worst["new_units"], abs(h - float(u.area.iloc[0])), abs(h - float(N.loc[m, "reported"])))
            fm, fd, _ = fold_harmonic_mean_and_std(P, G, E, O)
            kf = self._moving_k(m, configuration, rule)
            self.tensors[("broken_correlation", m)] = dict(P=P, G=G, E=E, O=O)
            model, config = paper_names.paper_name(m)
            model_text = tex_escape(model) + (r"$^{\circ}$" if x["without_names"] else "")
            config_text = tex_escape(config) + ("" if x["candidate"] else " (" + ROLE_TEXT[x["role"]] + ")")
            assert x["cells"][5] == "=" and x["cells"][6] == "=", (m, x["cells"])
            x["cells"] = [model_text, config_text, "run", bold(percent(h)), bold(" / ".join(str(percent(v)) for v in a)), "=", "=", fold_cell(100 * fm, 100 * fd), fold_cell(*kf[0])]
            x["fold_k"] = [fold_cell(*kf[1]), fold_cell(*kf[2])]
            x.update(area=h, mean=float(np.nanmean(a)), configuration=configuration, rule=rule, status="judged_again", machine_areas=[float(v) for v in a],
                     ref=MOVING + (ONE_REPETITION_MARK if m in self.one_of_four["broken_correlation"] else ""), thr="fixed", plain="=", area_fixed=h,
                     machine_areas_fixed=[float(v) for v in a], nested=float(N.loc[m, "nested"]), kf=kf)
            moving_csv(x["csv"], configuration, rule, a, fm, fd, kf, P, G, E, O)
        for i, (m, n) in enumerate(NEW_MODELS.items()):
            R = J.new_model_judgement(m)
            assert set(R.fault_class) == {"broken_correlation"} and set(R.reference) == {"moving24"}, m
            P, G, E, O = recording_tensors(R)
            a = unit_areas(P, G, E, O)
            h = harmonic_mean(a)
            t = T.loc[m]
            worst["areas"] = max(worst["areas"], abs(100 * h - 100 * float(t.area)))
            worst["new_units"] = max(worst["new_units"], abs(h - float(N.loc[m, "reported"])))
            assert (str(N.loc[m, "configuration"]), str(N.loc[m, "rule"])) == (n["configuration"], n["rule"])
            fm, fd, _ = fold_harmonic_mean_and_std(P, G, E, O)
            kf = self._moving_k(m, n["configuration"], n["rule"])
            self.tensors[("broken_correlation", m)] = dict(P=P, G=G, E=E, O=O)
            model, config = paper_names.paper_name(m)
            cv = dict(model=model, config=config, model_id=m, role="candidate", without_names=False, fitted_on="boots")
            moving_csv(cv, n["configuration"], n["rule"], a, fm, fd, kf, P, G, E, O)
            self.all["broken_correlation"].append(dict(
                model=m, role="candidate", candidate=True, without_names=False, order=10_000 + i, area=h, mean=float(np.nanmean(a)),
                configuration=n["configuration"], rule=n["rule"], training="single_machine",
                cells=[tex_escape(model), tex_escape(config), "boots", bold(percent(h)), bold(" / ".join(str(percent(v)) for v in a)), "--", "--",
                       fold_cell(100 * fm, 100 * fd), fold_cell(*kf[0])],
                fold_k=[fold_cell(*kf[1]), fold_cell(*kf[2])], csv=cv, r=None, ref=MOVING, thr="fixed", plain="=", status="new",
                machine_areas=[float(v) for v in a], area_fixed=h, machine_areas_fixed=[float(v) for v in a], nested=J.checker[m]["bench"], kf=kf,
                launch_area=np.nan))
        assert worst["areas"] < 5.1e-3 and worst["new_units"] < 1e-6, worst
        S = J.corr_strict_per_model
        for x in self.all["broken_correlation"]:
            m = x["model"]
            x["nested_loose"] = float(N.loc[m, "nested"]) if m in N.index else float(J.nested.loc[("broken_correlation", m), "nested"])
            if m in NEW_MODELS:
                x["nested_shortlist"] = J.checker[m]["bench"]
                x["nested_checker_mean"] = J.checker[m]["mean"]
            elif m in S.index:
                x["nested_shortlist"] = float(S.loc[m, "nested"])
        assert sum(1 for x in self.all["broken_correlation"] if x["status"] == "judged_again") == 52
        for x in self.all["broken_correlation"]:
            p = T.loc[x["model"], "place"]
            x["chain_place"] = float(p) if isinstance(p, str) and p.isdigit() else 1e9

    def _moving_k(self, m: str, configuration: str, rule: str) -> list:
        k = self.J.k_corr.loc[m]
        assert str(k.configuration) == configuration and str(k.rule) == rule and k.reference == "moving24", (m, k.configuration, k.rule)
        return [(float(k[f"{a}_at_k_fold_mean"]), float(k[f"{a}_at_k_fold_std"])) for a in ("auf1", "aup", "aur")]

    # ---- order, places, rows of comparison
    def _order(self, cls: str):
        rows = self.all[cls]
        if cls in ("step", "broken_correlation"):
            rows.sort(key=lambda x: (-x["area"], -(x["mean"] if x["mean"] == x["mean"] else -1), x["chain_place"], x["order"]))
        place, shortlist = 0, self.shortlists[cls]
        in_list = {m: str(i) for i, (m, _) in enumerate(shortlist[:5], 1)}
        in_list[shortlist[5][0]] = "N"
        for x in rows:
            if x["candidate"]:
                place += 1
                x["place"] = place
            x["in_list"] = in_list.get(x["model"], "")
        candidates = [x for x in rows if x["candidate"]]
        mine = [x["model"] for x in candidates if not x["without_names"]][:5] + [x["model"] for x in candidates if x["without_names"]][:1]
        assert mine == [m for m, _ in shortlist], (cls, mine)
        for m, rule in shortlist:
            assert next(y for y in rows if y["model"] == m)["rule"] == rule, (cls, m)
        comparison = []
        for role in ("floor", "check"):
            g = sorted([x for x in rows if x["role"] == role], key=lambda x: (-x["area"], -x["mean"], x["order"]))
            comparison.append(g[0]["model"])
        if "positional_oracle" not in comparison:
            comparison.append("positional_oracle")
        return rows, comparison

    def _check_order(self) -> None:
        J = self.J
        chain = {m: p for m, p in zip(J.step_table.model, J.step_table.candidate_place) if p == p}
        mine = [x["model"] for x in self.order["step"][0] if x["candidate"] and x["model"] in chain]
        assert mine == sorted(chain, key=lambda m: chain[m]), "the order of the step is the order of its stage"
        T = J.corr_table
        named = {m: float(p) for m, p in zip(T.index, T.place) if isinstance(p, str) and p.isdigit()}
        assert [x["model"] for x in self.order["broken_correlation"][0] if x["candidate"] and x["model"] in named] == sorted(named, key=lambda m: named[m])
        free = {m: int(p.split()[1]) for m, p in zip(T.index, T.place) if isinstance(p, str) and p.startswith("without_names ")}
        assert [x["model"] for x in self.order["broken_correlation"][0] if x["model"] in free] == sorted(free, key=lambda m: free[m])
        assert [x["model"] for x in self.order["slow_drift"][0]] == [x["model"] for x in sorted(self.order["slow_drift"][0], key=lambda y: y["order"])]

    def row_of(self, cls: str, model: str) -> dict:
        return next(y for y in self.order[cls][0] if y["model"] == model)


def all_tables(D: Development, out: Path, all_measures_at_k: bool = False) -> None:
    """The tables of every detector, three parts per class, and their data. With all_measures_at_k: only the tables,
    with AUP@k and AUR@k after AUF1@k, under supplementary/tables/."""
    for part, code, name, _, _ in CLASSES:
        rows, comparison = D.order[code]
        extra = EXTRA_COLUMNS[code]

        def tex_row(x):
            number = "" if not x["candidate"] else (bold(x["place"]) if x["in_list"] else str(x["place"]))
            tail = [x["ref"], x["thr"], x["plain"]] if extra == 3 else [x["thr"], x["plain"]]
            measures = x["fold_k"] if all_measures_at_k else []
            return " & ".join([number] + x["cells"] + measures + tail) + r" \\"
        lines = [tex_row(x) for x in rows if x["candidate"]]
        lines_c = [tex_row(next(y for y in rows if y["model"] == m)) for m in comparison]
        step = -(-(len(lines) + len(comparison)) // 3)
        cuts = [0, step - 8, 2 * step - 4, len(lines)]            # the first part carries the key, longer: eight rows fewer
        parts = [lines[cuts[i]:cuts[i + 1]] for i in range(3)]
        for i, p in enumerate(parts, 1):
            end = ("\n\\midrule\n" + "\n".join(lines_c)) if i == 3 else ""
            if all_measures_at_k:
                (out / "supplementary" / "tables" / f"tab_all_{part}_{i}.tex").write_text(HEAD_ALL_MEASURES[extra] + "\n".join(p) + end + TAIL)
            else:
                (out / "tables" / f"tab_all_{part}_{i}.tex").write_text(HEAD_ALL[extra] + "\n".join(p) + end + TAIL)
        assert sum(len(p) for p in parts) == len(lines)
        if all_measures_at_k:
            continue
        data = []
        for x in rows:
            cv = dict(candidate_place=x.get("place") if x["candidate"] else None, shortlist_place=x["in_list"], **x["csv"])
            cv["reference"] = REFERENCE[x["status"] in ("judged_again", "new")]
            cv["threshold"] = THRESHOLD[x["thr"]]
            cv["status"] = STATUS[x["status"]]
            cv["reason_not_judged_again"] = x.get("reason")
            cv["one_repetition_of_four"] = x["model"] in D.one_of_four.get(code, set())
            if code == "step":
                cv["area_fixed_thresholds_moving_reference_same_rule"] = round(100 * x["area_fixed"], 2) if "area_fixed" in x else None
                for i, m in enumerate(MACHINES):
                    cv[f"area_fixed_thresholds_moving_reference_{m}"] = round(100 * x["machine_areas_fixed"][i], 2) if "machine_areas_fixed" in x else None
                t = D.J.step_table.set_index("model").loc[x["model"]]
                cv["launch_area_first_reference_protocol"] = round(float(t.launch_area), 2)
                cv["missed_p1_by_the_method_per_rule"] = t.missed_p1_per_rule if x["status"] == "judged_again" else None
            if code == "slow_drift":
                cv["area_fixed_thresholds"] = round(100 * x.get("area_plain", x["area"]), 2)
            if code == "broken_correlation":
                cv["area_fixed_thresholds_moving_reference_same_rule"] = round(100 * x["area_fixed"], 2) if "area_fixed" in x else None
                cv["launch_area_first_reference_protocol"] = round(100 * x["launch_area"], 2) if x["launch_area"] == x["launch_area"] else None
                cv["nested_area_loose"] = round(100 * x["nested_loose"], 2)
                cv["nested_area_strict"] = round(100 * x["nested_shortlist"], 2) if "nested_shortlist" in x else None
                cv["nested_area_checker_arithmetic_mean"] = round(100 * x["nested_checker_mean"], 2) if "nested_checker_mean" in x else None
                cv["measures_at_k_from"] = "moving_reference" if x["status"] in ("judged_again", "new") else "launch"
            cv["nested_area"] = round(100 * x["nested"], 2) if x.get("nested") == x.get("nested") else None
            data.append(cv)
        pd.DataFrame(data).to_csv(out / "data" / f"all_models_{code}.csv", index=False)


def shortlist_table(D: Development, out: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The shortlist of each class with its rows of comparison (six entries in the supplementary material, five in the
    main table), the shortlist data and the development areas of the entries judged with two procedures."""
    lines, data = [], []
    for k, (_, code, name, _, mark) in enumerate(CLASSES):
        rows, comparison = D.order[code]
        per = {x["model"]: x for x in rows}
        if k:
            lines.append(r"\midrule")

        def row(x, in_list):
            rule = {"betting": "betting", "gated": RULE[x["rule"]] + ", gated", "fixed": RULE[x["rule"]]}[x["thr"]]
            # the reference is the moving one for the rows judged again and the new models, the first protocol for the others
            assert x["ref"].startswith(MOVING) == (x["status"] in ("judged_again", "new")), (code, x["model"])
            assert (x["status"] in ("judged_again", "new")) == ((code == "step" and fitted_on(x["model"]) == "run")
                                                               or (code == "broken_correlation" and (fitted_on(x["model"]) == "run" or x["model"] in NEW_MODELS))), (code, x["model"])
            if code == "broken_correlation":            # nested: nothing from the judged fold for the entries, loose (marked) for the comparison
                nested = str(percent(x["nested_shortlist"])) if in_list else str(percent(x["nested_loose"])) + LOOSE_MARK
            else:
                nested = str(percent(x["nested"]))
            return [x["cells"][0], x["cells"][1], x["cells"][2], rule] + [x["cells"][3]] + x["cells"][4:7] + [x["cells"][7], x["cells"][8]] + x["fold_k"] + [nested]
        for i, (m, rule) in enumerate(D.shortlists[code]):
            x = per[m]
            place = (mark + "~" if i == 0 else r"\phantom{" + mark + "}~") + x["in_list"]
            lines.append(" & ".join([place] + row(x, True)) + r" \\")
            model, config = paper_names.paper_name(m)
            moving = x["status"] in ("judged_again", "new")
            data.append(dict(**{"class": name}, place=x["in_list"], model=model, config=config, model_id=m, fitted_on=fitted_on(m), configuration=x["configuration"],
                             rule=x["rule"], reference=REFERENCE[moving], threshold=x["thr"], training=x["training"],
                             area_harmonic=round(100 * x["area"], 2), area_tiago=round(100 * x["machine_areas"][0], 2), area_tiago_pro=round(100 * x["machine_areas"][1], 2),
                             area_simulation=round(100 * x["machine_areas"][2], 2),
                             nested_area=round(100 * (x["nested_shortlist"] if code == "broken_correlation" else x["nested"]), 2),
                             nested_area_as=(NESTED_AS["checker"] if m in NEW_MODELS else NESTED_AS["strict"]) if code == "broken_correlation" else NESTED_AS["loose"],
                             area_fixed_thresholds_same_reference=round(100 * x["area_fixed"], 2) if "area_fixed" in x else
                             (round(100 * x["area_plain"], 2) if "area_plain" in x else round(100 * x["area"], 2))))
        lines.append(r"\addlinespace[2pt]")
        for m in comparison:
            lines.append(" & ".join([""] + row(D.comparison_row(code, m), False)) + r" \\")
    six = HEAD_SHORTLIST + "\n".join(lines) + "\n\\bottomrule\n\\end{tabularx}\n"
    shortlist = pd.DataFrame(data)
    coded = shortlist.assign(**{"class": shortlist["class"].map({n: c for _, c, n, _, _ in CLASSES})})
    where = five_best.placement(coded)
    (out / "supplementary/tables").mkdir(parents=True, exist_ok=True)
    (out / "supplementary/tables/tab_shortlist_dev.tex").write_text(six)
    main = five_best.main_table(six, where)
    (out / "tables/tab_shortlist_dev.tex").write_text(main)
    shortlist.to_csv(out / "data/shortlist.csv", index=False)
    two = []
    for i, (m, rule) in enumerate(D.shortlists["step"]):
        x = D.row_of("step", m)
        for procedure, R in (("gated", D.J.step_judgement(m, rule, "gate_and_scale", "only_if_wrong")), ("fixed", D.J.step_judgement(m, rule, "fixed_thresholds", "not_counted"))):
            a = unit_areas(*recording_tensors(R))
            two.append(dict(**{"class": "Step"}, entry=f"{i + 1:02d}@moving24", model_id=m, rule=rule, procedure=procedure, main=(procedure == x["thr"]),
                            area_harmonic=harmonic_mean(a), area_tiago=a[0], area_tiago_pro=a[1], area_simulation=a[2]))
            if procedure == x["thr"]:
                assert abs(harmonic_mean(a) - x["area"]) < 1e-12
    x = D.row_of("slow_drift", "time_to_exhaustion")
    two.append(dict(**{"class": "Slow Drift"}, entry="13", model_id="time_to_exhaustion", rule="K36", procedure="betting", main=True, area_harmonic=x["area"],
                    area_tiago=x["machine_areas"][0], area_tiago_pro=x["machine_areas"][1], area_simulation=x["machine_areas"][2]))
    r0 = x["r"]
    two.append(dict(**{"class": "Slow Drift"}, entry="13", model_id="time_to_exhaustion", rule="K36", procedure="fixed", main=False, area_harmonic=float(r0.area_harmonic),
                    area_tiago=float(r0.area_tiago), area_tiago_pro=float(r0.area_tiago_pro), area_simulation=float(r0.area_simulation)))
    two = pd.DataFrame(two)
    two.to_csv(out / "data/development_two_procedures.csv", index=False)
    return shortlist, two


def _count_text(x) -> str:
    return ("%.0f" % x) if abs(x - round(x)) < 1e-9 else ("%.1f" % x)


def _signed(v) -> str:
    return ("$-$" if v < 0 else "") + "%.1f" % abs(v)


def numbers(D: Development) -> MacroSheet:
    """The macros of the development numbers, in the order of the text that uses them; the Slow Drift macros carry the
    places of the main tables."""
    J = D.J
    S = MacroSheet()

    def put(name, value, source):
        S.put(five_best.drift_macro_name(name), value, source)
    first_counts = {}
    for part, code, name, sig, _ in CLASSES:
        rows, comparison = D.order[code]
        per = {x["model"]: x for x in rows}
        candidates = [x for x in rows if x["candidate"]]
        for i, (m, _) in enumerate(D.shortlists[code]):
            x = per[m]
            put(f"h{sig}{PLACES[i]}", percent(x["area"]), f"harmonic mean of the area, entry {x['in_list']} of the shortlist ({m}, {x['thr']}); data/all_models_{code}.csv")
            if x["status"] == "launch":
                kf = J.launch_k_fold(code, x["r"])
                put(f"hAUF{sig}{PLACES[i]}", fold_cell(*kf[0]).replace(r" $\pm$ ", r"\,$\pm$\,"), f"AUF1@k mean and deviation over the folds, entry {x['in_list']} ({m}); measures at k of the launch")
            elif code in ("broken_correlation", "step"):
                put(f"hAUF{sig}{PLACES[i]}", fold_cell(*x["kf"][0]).replace(r" $\pm$ ", r"\,$\pm$\,"), f"AUF1@k mean and deviation over the folds, entry {x['in_list']} ({m}), moving reference; measures_at_k/development")
            if code == "broken_correlation":
                put(f"hNest{sig}{PLACES[i]}", percent(x["nested_shortlist"]), f"nested area of the detector, entry {x['in_list']} ({m}): " +
                    ("variant choice redone without the judged fold by the checker of the two models" if m in NEW_MODELS else "unit chosen with nothing from the judged fold"))
            else:
                put(f"hNest{sig}{PLACES[i]}", percent(x["nested"]), f"nested area of the detector (unit and procedure chosen without the judged fold), entry {x['in_list']} ({m})")
        put(f"hNum{sig}Zero", sum(1 for x in candidates if x["area"] <= 0), f"candidates with harmonic mean zero, {name}")
        put(f"hNum{sig}Ten", sum(1 for x in candidates if x["area"] >= 0.10), f"candidates with harmonic mean at least 10, {name}")
        best = max(D.comparison_row(code, m)["area"] for m in comparison)
        put(f"hNum{sig}AboveRows", sum(1 for x in candidates if x["area"] > best), f"candidates above the best row of comparison, {name}")
        put(f"h{sig}BestRow", percent(best), f"harmonic mean of the best row of comparison, {name}")
        for role, word in (("floor", "Floor"), ("check", "Control")):
            g = D.comparison_row(code, comparison[0] if role == "floor" else comparison[1])
            put(f"h{sig}Best{word}", percent(g["area"]), f"best {ROLE_TEXT[role]} by harmonic mean ({g['model']}), {name}")
        first = per[D.shortlists[code][0][0]]
        if (code, first["model"]) in D.tensors:
            T = D.tensors[(code, first["model"])]
            counts = {m: dict(faults=float(T["G"][i].sum()), **{f"caught_{p}": float(T["P"][i, :, j].sum()) for j, p in enumerate(POINTS)},
                              **{f"false_{p}": float(T["E"][i, :, j].sum() / T["O"][i, :, j].sum()) for j, p in enumerate(POINTS)}) for i, m in enumerate(MACHINES)}
            source = "tensors from the per-recording judgements of the first entry"
        else:
            r = first["r"]
            counts = {m: dict(faults=float(r[f"faults_{m}"]), **{f"caught_{p}": float(r[f"caught_right_node_{p}_{m}"]) for p in POINTS},
                              **{f"false_{p}": float(r[f"false_alarms_per_hour_{p}_{m}"]) for p in POINTS}) for m in MACHINES}
            source = f"per_model_{code}.csv of the launch"
        first_counts[code] = counts
        caught = sum(counts[m]["caught_p1"] for m in MACHINES)
        put(f"h{sig}FirstCaughtOne", _count_text(caught), f"faults caught with the right node by the first entry at the threshold set for one false episode per hour, three machines ({first['model']}); {source}")
        put(f"h{sig}FirstFaults", int(sum(counts[m]["faults"] for m in MACHINES)), f"faults of the class on the three machines; {source}")
        put(f"h{sig}FirstFalseMax", "%.1f" % max(counts[m]["false_p1"] for m in MACHINES), f"false alarms per hour of the first entry at that threshold, the highest of the three machines; {source}")
        for m in MACHINES:
            caught_m, n_faults, rate = counts[m]["caught_p1"], int(counts[m]["faults"]), counts[m]["false_p1"]
            put(f"h{sig}FirstOne{MACHINE_WORD[m]}", _count_text(caught_m) + f" of {n_faults} at {rate:.1f}", f"first entry ({first['model']}), {m}: caught with the right node out of the faults and false alarms per hour, threshold of one; {source}")
            every = [counts[m][f"false_{p}"] for p in POINTS if abs(counts[m][f"caught_{p}"] - n_faults) < 1e-9]
            if every:
                put(f"h{sig}FirstAll{MACHINE_WORD[m]}", "%.1f" % min(every), f"first entry ({first['model']}), {m}: the lowest rate of false alarms per hour, of the four points, at which it catches all the {n_faults} faults; {source}")
    # the first entry of the step: areas per machine, counts at the strictest threshold, clean hours judged
    x1 = D.row_of("step", D.shortlists["step"][0][0])
    T1, c1 = D.tensors[("step", x1["model"])], first_counts["step"]
    for i, m in enumerate(MACHINES):
        put(f"hStepOneArea{MACHINE_WORD[m]}", percent(x1["machine_areas"][i]), f"area of the first step entry ({x1['model']}, moving reference) on {m}; tensors from the judgements")
    n6 = sum(c1[m]["caught_p1over6"] for m in MACHINES)
    assert abs(n6 - round(n6)) < 1e-9
    put("hStepFirstStrictCaught", int(round(n6)), "faults caught with the right node by the first step entry at the strictest threshold (one sixth of a false episode per hour), three machines")
    put("hStepFirstStrictFalseMax", "%.1f" % max(c1[m]["false_p1over6"] for m in MACHINES), "false alarms per hour at that threshold, the highest of the three machines")
    put("hStepFirstStrictTiago", "%.0f" % c1["tiago"]["caught_p1over6"], "faults caught by the first step entry on the TIAGo at the strictest threshold")
    put("hStepFaultsTiago", int(c1["tiago"]["faults"]), "step faults on the TIAGo, development")
    put("hStepFirstThirdTiago", "%.0f" % c1["tiago"]["caught_p1over3"], "first step entry on the TIAGo at the threshold set for one third")
    put("hStepFirstOneFalsePro", "%.1f" % c1["tiago_pro"]["false_p1"], "false alarms per hour of the first step entry on the TIAGo Pro at the threshold set for one false episode per hour")
    hours = [float(T1["O"][i, :, 0].sum()) for i in range(3)]
    put("hCleanHoursMin", "%.1f" % min(hours), f"clean hours judged for the first step entry on the machine with the fewest, moving reference: {[round(o, 2) for o in hours]}")
    put("hCleanHoursMax", "%.1f" % max(hours), "the same on the machine with the most")
    # base rate: false episodes per day of clean time at the two strictest thresholds, on the entries of the shortlists
    base = {"p1over6": [], "p1over3": []}
    where = {"p1over6": [], "p1over3": []}
    for _, code, name, _, _ in CLASSES:
        for m, _ in D.shortlists[code]:
            x = D.row_of(code, m)
            if (code, m) in D.tensors:
                T = D.tensors[(code, m)]
                for i in range(3):
                    if T["G"][i].sum() > 0:
                        for j, p in ((0, "p1over6"), (1, "p1over3")):
                            base[p].append(24 * float(T["E"][i, :, j].sum() / T["O"][i, :, j].sum()))
                            where[p].append((name, m, MACHINES[i]))
            else:
                r = x["r"]
                for mm in MACHINES:
                    if r[f"area_{mm}"] == r[f"area_{mm}"]:
                        for p in base:
                            base[p].append(24 * float(r[f"false_alarms_per_hour_{p}_{mm}"]))
                            where[p].append((name, m, mm))
    put("hNumBaseCells", len(base["p1over6"]), "cells entry by machine of the base rate, the eighteen entries of the shortlists")
    for p, word in (("p1over6", "Sixth"), ("p1over3", "Third")):
        put(f"hBaseMed{word}", int(math.floor(float(np.median(base[p])) + 0.5 + 1e-9)), f"false episodes per day of clean time, median at {p} on the same cells")
        k = int(np.argmax(base[p]))
        put(f"hBaseMax{word}", int(math.floor(max(base[p]) + 0.5 + 1e-9)), f"false episodes per day of clean time, largest at {p}: {where[p][k][1]} ({where[p][k][0]}) on {where[p][k][2]}")
    put("hStepNamedMin", min(percent(D.row_of("step", m)["area"]) for m, _ in D.shortlists["step"][:5]), "smallest harmonic mean of the five step entries that read node names")
    N = J.step_nested
    put("hFiveStepRep", percent(N.mean_of_five_reported), "mean of the five areas reported, step; nested summary of the step shortlist")
    put("hFiveStepFixed", percent(N.mean_of_five_nested_fixed_models), "the same with the five models fixed and only the unit (and the choice between the method and the fixed thresholds) chosen without the judged fold")
    put("hFiveStepNest", percent(N.mean_of_five_nested_choice_of_five), "the same with the choice of the five also redone place by place")
    put("hStepNNestPlace", percent(N.without_names_nested_choice), "nested area of the step place without names with the choice redone inside the folds")
    na = J.drift_adopted["nested_numbers"]
    put("hFiveDriftRep", percent(na["mean_of_five_reported"]), "mean of the five areas reported, slow drift (betting for the first entry); adopted shortlist")
    put("hFiveDriftFixed", percent(na["five_fixed"]), "the same with the five models fixed and only the unit chosen without the judged fold")
    put("hFiveDriftNest", percent(na["place_by_place"]), "the same with the choice redone place by place")
    assert N.mean_of_five_reported >= N.mean_of_five_nested_fixed_models >= N.mean_of_five_nested_choice_of_five
    assert abs(np.mean([D.row_of("step", m)["area"] for m, _ in D.shortlists["step"][:5]]) - N.mean_of_five_reported) < 1e-6
    assert abs(np.mean([D.row_of("slow_drift", m)["area"] for m, _ in D.shortlists["slow_drift"][:5]]) - na["mean_of_five_reported"]) < 1e-9
    assert abs(np.mean([D.row_of("step", m)["nested"] for m, _ in D.shortlists["step"][:5]]) - N.mean_of_five_nested_fixed_models) < 1e-6
    # broken correlation: the nested numbers of the shortlist (nothing from the judged fold), with the numbers of the checker
    # for the two new models in place of their fixed model (that with a single unit is the whole number)
    st, lo = J.corr_strict, J.corr_loose
    five = [D.row_of("broken_correlation", m) for m, _ in D.shortlists["broken_correlation"][:5]]
    assert abs(np.mean([y["area"] for y in five]) - st["mean_of_five_reported"]) < 1e-6
    assert abs(np.mean([float(J.corr_strict_per_model.loc[y["model"], "nested"]) for y in five]) - st["mean_of_five_nested_fixed_models"]) < 1e-6
    fixed = float(np.mean([y["nested_shortlist"] for y in five]))
    fixed_mean = float(np.mean([J.checker[y["model"]]["mean"] if y["model"] in NEW_MODELS else y["nested_shortlist"] for y in five]))
    put("hFiveCorrRep", percent(st["mean_of_five_reported"]), "mean of the five areas reported, broken correlation; strict nested summary")
    put("hFiveCorrFixed", percent(fixed), "the same with the five models fixed and only the unit chosen with nothing from the judged fold, the two new models at the number of the choice among their variants redone without the judged fold (checker, criterion of the bench)")
    put("hFiveCorrFixedArith", percent(fixed_mean), "the same with the two new models at the number of the checker with the arithmetic mean of the machines")
    put("hFiveCorrFixedOwn", percent(st["mean_of_five_nested_fixed_models"]), "the same with the two new models at their fixed model, which with a single unit is the whole number")
    put("hFiveCorrNest", percent(st["mean_of_five_nested_choice_of_five"]), "the same with the choice of the five also redone place by place with nothing from the judged fold")
    put("hCorrNNestPlace", percent(st["without_names_nested_choice"]), "nested area of the broken correlation place without names with the choice redone without the judged fold")
    put("hFiveCorrFixedLoose", percent(lo["mean_of_five_nested_fixed_models"]), "the mean of the five fixed models with the inner-fold thresholds also set on the judged fold, as for the step")
    put("hFiveCorrNestLoose", percent(lo["mean_of_five_nested_choice_of_five"]), "the choice of the five place by place, the same way")
    put("hNumCorrRefit", sum(1 for y in D.all["broken_correlation"] if y["status"] == "judged_again"), "broken correlation detectors fitted on the run judged again with the moving reference")
    put("hNumCorrNotRefit", sum(1 for y in D.all["broken_correlation"] if y["status"] == "not_judged_again"), "broken correlation detectors fitted on the run not judged again (launch numbers)")
    put("hNumCorrNew", sum(1 for y in D.all["broken_correlation"] if y["status"] == "new"), "new models of the broken correlation, moving reference and fixed thresholds")
    A = J.against_fixed
    for scenario, sc in (("all recordings", ""), ("without the three with regime changes", "NoRec")):
        for reading, word in (("only_if_wrong", "Main"), ("not_counted", "NotCounted"), ("always_counted", "Always")):
            g = A[(A.scenario == scenario) & (A["set"] == "all the adapted entries of the shortlist") & (A.reading == reading)]
            assert len(g) == 1 and int(g.entries.iloc[0]) == 6
            g = g.iloc[0]
            put(f"hStepGain{sc}{word}", _signed(g.difference_harmonic), f"method minus fixed thresholds on the six step entries, harmonic mean, reading {reading}, {scenario}")
            put(f"hStepGain{sc}{word}Low", _signed(g.low_harmonic), "low end of the 95% interval of the same difference (resampling of the bench)")
            put(f"hStepGain{sc}{word}High", _signed(g.high_harmonic), "high end of the same interval")
    T = J.step_table
    put("hNumStepRefit", int((T.protocol == "moving24").sum()), "step detectors fitted on the run judged again with the moving reference")
    put("hNumStepNotRefit", int((T.protocol == "not_judged_again").sum()), "detectors fitted on the run not judged again (launch numbers)")
    put("hNumStepGated", int(((T.protocol == "moving24") & (T.procedure == "gate_and_scale")).sum()), "detectors judged again with gate and scale (it loses no fault that the fixed thresholds catch at the point of one)")
    put("hNumStepFixedRefit", int(((T.protocol == "moving24") & (T.procedure != "gate_and_scale")).sum()), "detectors judged again with the fixed thresholds")
    put("hNumStepTrained", int((T.protocol == "launch").sum()), "step detectors with the weights estimated on the boots (launch numbers)")
    put("hDriftOneFixed", percent(J.drift_table.loc["time_to_exhaustion", "area_fixed_thresholds"] / 100), "harmonic mean of the area of the time to exhaustion with the fixed thresholds; full table of the slow drift")
    put("hDriftOneNestFixed", percent(J.nested.loc[("slow_drift", "time_to_exhaustion"), "nested"]), "nested area of the same detector with the fixed thresholds")
    L = J.lead
    for procedure, word in (("betting", "Bet"), ("fixed", "Fixed")):
        g = L[(L.model == "time_to_exhaustion") & (L.procedure == procedure) & (L.point == "p1")].set_index("machine")
        put(f"hDriftLead{word}Ten", ("%.2f" % g.warned_10min.sum()).rstrip("0").rstrip("."), f"saturations warned at least ten minutes before the near saturation, three machines, entry 13 ({procedure}), point of one")
        put(f"hDriftLead{word}Sat", int(g.saturations.sum()), "saturations of development (same source)")
        for m in MACHINES:
            put(f"hDriftLead{word}Med{MACHINE_WORD[m]}", "%.0f" % g.loc[m, "median_lead_min"], f"median lead in minutes, {m}, entry 13 ({procedure}), point of one")
    check_numbers(D, put)
    candidates = {r.model for r in J.per_model["step"].itertuples() if r.role == "candidate"}
    fits = Counter(fitted_on(m) for m in candidates)
    assert set(fits) <= {"run", "boots", "labels"} and sum(fits.values()) == len(candidates), dict(fits)
    for k, word in (("run", "Run"), ("boots", "Boots"), ("labels", "Labels")):
        put(f"hNumFit{word}", fits[k], "candidates by what they are fitted on (paper names of the detectors)")
    return S


def _launch_entries(D: Development, code: str) -> list:
    """(place index, row) of the entries of a shortlist that keep the numbers of the launch."""
    return [(i, D.row_of(code, m)) for i, (m, _) in enumerate(D.shortlists[code]) if D.row_of(code, m)["status"] == "launch"]


def check_numbers(D: Development, put) -> None:
    """The numbers of the checks around the shortlists for the entries that keep the numbers of the launch: the 95%
    interval of the harmonic mean, AUF1@k from the order alone against the positional control, the control tests, the
    catches by target and the column sets; then the positional control, the random scores and the slow drift entry
    without names."""
    J = D.J
    C = J.intervals
    for _, code, name, sig, _ in CLASSES:
        entries = _launch_entries(D, code)
        if not entries:
            continue
        for i, x in entries:
            b = C[(C.fault_class == code) & (C.configuration == x["configuration"]) & (C.rule == x["rule"])]
            assert len(b) == 1, (code, x["model"], len(b))
            b = b.iloc[0]
            assert abs(float(b.area_harmonic) - x["area"]) < 1e-5, (x["model"], b.area_harmonic)
            put(f"hLow{sig}{PLACES[i]}", percent(b.ci95_low), f"low end of the 95% interval of the harmonic mean, entry {x['in_list']} ({x['model']}); judge/checks/intervals.csv")
            put(f"hHigh{sig}{PLACES[i]}", percent(b.ci95_high), f"high end of the 95% interval, entry {x['in_list']} ({x['model']})")
            o = J.positional[(J.positional.fault_class == code) & (J.positional.configuration == x["configuration"]) & (J.positional.rule == x["rule"])]
            if len(o) == 1:
                o = o.iloc[0]
                put(f"hOrd{sig}{PLACES[i]}", ("$-$" if o.order_only_minus_positional_control < 0 else "") + str(abs(nearest(o.order_only_minus_positional_control))),
                    f"AUF1@k from the order alone minus the positional control, entry {x['in_list']} ({x['model']}); judge/checks/positional_control.csv")
        o = J.positional[(J.positional.fault_class == code) & J.positional.configuration.astype(str).str.startswith("positional_oracle")]
        assert len(o) == 1, (code, len(o))
        put(f"hOracle{sig}", nearest(o.iloc[0].auf1_at_k_order_only), f"AUF1@k from the order alone of the positional control, all the folds together, {name}")
    for _, code, name, sig, _ in CLASSES:
        for i, x in _launch_entries(D, code):
            r = J.control_tests[(J.control_tests.fault_class == code) & (J.control_tests.configuration == x["configuration"]) & (J.control_tests.rule == x["rule"])]
            assert len(r) == 1, (code, x["model"], len(r))
            r = r.iloc[0]
            assert abs(float(r.harmonic_reference) - x["area"]) < 1e-5, (x["model"], r.harmonic_reference)
            for word, column in (("NoReb", "harmonic_without_rebasing"), ("Tail", "harmonic_tail_counted"),
                                 ("NoRec", "harmonic_without_the_recording_with_a_regime_change"), ("POne", "harmonic_second_reference_protocol")):
                v = r[column]
                if v == v:
                    put(f"h{word}{sig}{PLACES[i]}", percent(v), f"harmonic mean of the area, control test {word}, entry {x['in_list']} ({x['model']}); judge/checks/control_tests.csv")
            for group, letter in (("first", "A"), ("second", "B")):
                b = J.by_target[(J.by_target.fault_class == code) & (J.by_target.configuration == x["configuration"]) & (J.by_target.rule == x["rule"]) & (J.by_target.group == group)]
                if len(b) == 1:
                    b = b.iloc[0]
                    caught = float(b.caught_right_node_p1)
                    put(f"hTgt{sig}{PLACES[i]}{letter}", (("%.0f" % caught) if abs(caught - round(caught)) < 1e-9 else str(nearest(caught))) + f" of {int(b.faults)}",
                        f"caught with the right node at the threshold set for one false episode per hour, {b.target}, entry {x['in_list']} ({x['model']}); judge/checks/catches_by_target.csv")
    launch_units = {(code, x["configuration"], x["rule"]) for _, code, _, _, _ in CLASSES for _, x in _launch_entries(D, code)}
    for code, configuration, rule, key in COLUMN_SET_UNITS:
        if (code, configuration, rule) not in launch_units:
            continue
        g = J.column_sets[(J.column_sets.fault_class == code) & (J.column_sets.configuration == configuration) & (J.column_sets.rule == rule)].set_index("column_set")
        v = [float(g.loc[s, "area_harmonic"]) for s, _ in COLUMN_SETS]
        assert [int(g.loc[s, "columns"]) for s, _ in COLUMN_SETS] == [n for _, n in COLUMN_SETS]
        put(f"hCol{key}Base", percent(v[0]), f"harmonic mean with the 13 columns, {configuration} {rule}, {code}; judge/checks/column_sets.csv")
        put(f"hCol{key}Min", percent(min(v[1:])), f"the lowest of the four larger sets, {configuration}, {code}")
        put(f"hCol{key}Max", percent(max(v[1:])), f"the highest of the four larger sets, {configuration}, {code}")
    drift = J.per_model["slow_drift"].set_index("model")
    assert drift.loc["positional_oracle", "role"] == "check"
    named = [D.row_of("slow_drift", m) for m, _ in D.shortlists["slow_drift"][:5]]
    oracle = float(drift.loc["positional_oracle", "area_harmonic"])
    assert named[3]["area"] > oracle > named[4]["area"], (oracle, named[3]["area"], named[4]["area"])      # between the fourth and the fifth entry with names
    put("hDriftOracleArea", percent(oracle), "harmonic mean of the area of the positional control in the slow drift; per_model_slow_drift.csv")
    random = {code: float(J.per_model[code].set_index("model").loc["name_free_random", "area_harmonic"]) for _, code, _, _, _ in CLASSES}
    assert 0 < random["step"] < 0.005 and 0 < random["broken_correlation"] < 0.005 and 0.05 < random["slow_drift"] < 0.10, random
    for _, code, name, sig, _ in CLASSES:
        put(f"hRandom{sig}", "%.1f" % (100 * random[code]), f"harmonic mean of the area of the control with random scores, {name}, percent with one decimal")
    u = J.unscored
    a0, a1 = float(u["all_hours"]["area_harmonic"]), float(u["without_the_hours_of_the_unscored_runs"]["area_harmonic"])
    free = D.row_of("slow_drift", D.shortlists["slow_drift"][5][0])
    assert abs(a0 - free["area"]) < 1e-5 and abs(100 * (a0 - a1)) < 0.5
    put("hDriftNBlindRuns", NUMBER_WORDS.get(int(u["unscored_runs"]), str(u["unscored_runs"])), "development runs that the slow drift entry without names leaves with no score")
    put("hDriftNNoBlind", "%.1f" % (100 * a1), "harmonic mean of the same entry without the clean hours of the runs with no score")
    put("hDriftNExact", "%.1f" % (100 * a0), "harmonic mean of the entry with one decimal")


def build(stage_outputs: Path, out: Path, all_measures_at_k: bool = False) -> dict:
    """Every development table, the shortlist data, the two procedures and the macros, under the output folder; with
    all_measures_at_k, also the tables of every detector with AUF1@k, AUP@k and AUR@k under supplementary/tables/."""
    out = Path(out)
    for folder in ("tables", "data", "supplementary/tables"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    D = Development(Path(stage_outputs))
    all_tables(D, out)
    if all_measures_at_k:
        all_tables(D, out, all_measures_at_k=True)
    shortlist, _ = shortlist_table(D, out)
    S = numbers(D)
    (out / "tables/numbers_development.tex").write_text(S.tex())
    (out / "tables/numbers_development_sources.md").write_text(S.sources_markdown(
        "Sources of the macros of numbers_development.tex", "Written from the development outputs of the judge and alarm stages (judge/, alarms/, "
        "measures_at_k/development, drift/), every file bound by the fingerprints of its run index. The Slow Drift macros carry the places of the main tables."))
    (out / "data/measures_at_k_step_moving.csv").write_bytes((Path(stage_outputs) / "measures_at_k/development/step.csv").read_bytes())
    return dict(rows=len(shortlist), macros=len(S.macros))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ros2_anomaly.reports.tables.development", description="the tables and macros of development")
    ap.add_argument("--stage-outputs", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--all-measures-at-k", action="store_true",
                    help="also write the tables of every detector with AUF1@k, AUP@k and AUR@k under supplementary/tables/")
    a = ap.parse_args(argv)
    account = build(a.stage_outputs, a.out, a.all_measures_at_k)
    print(f"development: {account['rows']} shortlist rows, {account['macros']} macros")
    return 0


if __name__ == "__main__":
    sys.exit(main())
