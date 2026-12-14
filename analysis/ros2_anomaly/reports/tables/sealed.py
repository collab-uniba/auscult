"""The tables of the closed boots: the shortlist of every class on the sealed boots and on the division test, the same by
machine, and the lead of the slow drift, with their macros, sources and data.

Inputs, under the stage outputs; every folder has run_index.json with the fingerprints of its files:

    test_boots/launch_judge/      areas.csv and measures_at_k.csv: the shortlist judged with the judge of the launch on the
                                  first reference protocol (the trees of the broken correlation and the slow drift entries)
    test_boots/step_and_drift/    the step entries with the moving reference, judged with gate and scale and with fixed
                                  thresholds, and the first slow drift entry, judged with betting and with fixed thresholds:
                                  summary/counts.csv, areas.csv, drift_counts.csv, drift_areas.csv, drift_lead.csv
    test_boots/correlation/       the broken correlation entries with the moving reference and fixed thresholds:
                                  summary/counts.csv, areas.csv, area_intervals.csv, trees_areas.csv; its run index maps
                                  the key of every entry of the run to the configuration it judges
    test_boots/measures_at_k/     measures_at_k.csv (moving reference, step and broken correlation) and checks.json
    drift/lead_per_model.csv      the lead of every slow drift detector on the development boots

and two tables of the development reports: the shortlist and the development areas of the entries judged with two
procedures. Each entry is judged with the procedure of its shortlist (in bold) and, where the paper reports one, with
the other procedure next to it.

Checks (the generator stops when one fails): every file against the fingerprints of its run index; every area per
machine recomputed from the counts at the four operating points with the area of the launch equals the area of the run,
and so do the exact Clopper-Pearson and Garwood intervals and the harmonic mean over the machines; with fixed
thresholds the three readings of the warning give the same counts; with fixed thresholds the first slow drift entry of
the step-and-drift run is the judgement of the launch judge; the trees of the correlation run are the rows of the
launch judge; the saturations of the lead table are those of the sealed boots.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.evaluation.area import MACHINES, harmonic_rows, log_area
from ros2_anomaly.reports import five_best, paper_names
from ros2_anomaly.reports.common import MacroSheet, clopper_pearson, garwood, number, sha256_of, tex_escape

POINTS = ("p1over6", "p1over3", "p1", "p6")
MACHINE_LETTER = {"tiago": "T", "tiago_pro": "P", "simulation": "S"}
MACHINE_LABEL = {"tiago": "TIAGo", "tiago_pro": "TIAGo Pro", "simulation": "Sim."}
MACHINE_MACRO = {"tiago": "Tiago", "tiago_pro": "Pro", "simulation": "Sim"}
RULE = {"S": "1 of 1", "K23": "2 of 3", "K36": "3 of 6", "CU": "cum. sum"}
# class code, name in the paper, part of the macro names, mark of the tables
CLASSES = (("step", "Step", "Step", r"\clstep"), ("broken_correlation", "Broken Correlation", "Corr", r"\clcorr"),
           ("slow_drift", "Slow Drift", "Drift", r"\cldrift"))
PLACE_WORDS = ("One", "Two", "Three", "Four", "Five", "N")
NUMBER_WORDS = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}
MEAN = "mean_over_machines"
GROUPS = (("S", "sealed"), ("D", "division"))
TREES_SECTION = r"\emph{launch judge, first reference protocol}"
CONTROLS = (("random__broken_correlation@moving24", "Random"), ("clock__broken_correlation@moving24", "Clock"))
SOURCE = {"step_and_drift": "test_boots/step_and_drift", "correlation": "test_boots/correlation", "launch_judge": "test_boots/launch_judge"}
FILES = {"test_boots/launch_judge": ("areas.csv", "measures_at_k.csv"),
         "test_boots/step_and_drift": ("summary/counts.csv", "summary/areas.csv", "summary/drift_counts.csv", "summary/drift_areas.csv", "summary/drift_lead.csv"),
         "test_boots/correlation": ("summary/counts.csv", "summary/areas.csv", "summary/area_intervals.csv", "summary/trees_areas.csv"),
         "test_boots/measures_at_k": ("measures_at_k.csv", "checks.json"),
         "drift": ("lead_per_model.csv",)}
HEAD_ALL = r"""\begin{tabularx}{\textwidth}{@{}l l >{\raggedright\arraybackslash}X l l l r c c c r c c c r@{}}
\toprule
 & Model & Config & Fit & Alarm rule & Boots & Area & By machine & Caught & 95\% int. & False & AUF1@$k$ & AUP@$k$ & AUR@$k$ & Dev. area \\
\midrule
"""
HEAD_MACHINE = r"""\begin{tabularx}{\textwidth}{@{}l l >{\raggedright\arraybackslash}X l l l l r c c r r c c c c r@{}}
\toprule
 & Model & Config & Fit & Alarm rule & Boots & Machine & Area & Caught & 95\% int. & False & Hours & Per h & AUF1@$k$ & AUP@$k$ & AUR@$k$ & Dev. area \\
\midrule
"""
HEAD_LEAD = r"""\begin{tabular}{@{}l l l c c c c c c@{}}
\toprule
 & & & \multicolumn{3}{c}{Development} & \multicolumn{3}{c}{Sealed} \\
\cmidrule(lr){4-6}\cmidrule(l){7-9}
 & Model & Thr. & Warned & Saturations & Median lead & Warned & Saturations & Median lead \\
\midrule
"""
TAIL = "\n\\bottomrule\n\\end{tabularx}\n"


def percent(x) -> int:
    return int(math.floor(100 * float(x) + 0.5))


def config_cell(text: str) -> str:
    return r"\smash{\parbox[t]{\hsize}{\raggedright " + tex_escape(text) + "}}"


def cp_text(x, n) -> str:
    if not n:
        return "--"
    low, high = clopper_pearson(x, n)
    return f"{int(math.floor(100 * low + 0.5))}--{int(math.floor(100 * high + 0.5))}"


def garwood_text(events, hours) -> str:
    low, high = garwood(events, hours)
    return f"{low:.1f}--{high:.1f}"


def area_text(x) -> str:
    return "--" if x is None else str(percent(x))


def k_text(v) -> list[str]:
    if v is None:
        return ["--"] * 3
    return [r"0$^{\ast}$" if x < 0 else str(int(math.floor(x + 0.5))) for x in v]


def k_cells(v) -> list[str]:
    return ["n.a."] * 3 if isinstance(v, str) else k_text(v)


def read_inputs(stage_outputs: Path) -> dict:
    """The files of the five folders, each checked against the fingerprints of its run index."""
    out = {}
    for folder, names in FILES.items():
        index = json.loads((stage_outputs / folder / "run_index.json").read_text())
        for name in names:
            assert index["fingerprints"][name] == sha256_of(stage_outputs / folder / name), (folder, name)
        out[folder] = index
    return out


class _Judgements:
    """The judgements of the closed boots, read once, with the recomputations that check them."""

    def __init__(self, root: Path, development: Path) -> None:
        self.index = read_inputs(root)
        lj, sd, bc = root / "test_boots/launch_judge", root / "test_boots/step_and_drift/summary", root / "test_boots/correlation/summary"
        self.launch = pd.read_csv(lj / "areas.csv")
        self.launch_k_table = pd.read_csv(lj / "measures_at_k.csv")
        self.step_counts = pd.read_csv(sd / "counts.csv")
        self.step_areas = pd.read_csv(sd / "areas.csv")
        self.drift_counts = pd.read_csv(sd / "drift_counts.csv")
        self.drift_areas = pd.read_csv(sd / "drift_areas.csv")
        self.drift_lead = pd.read_csv(sd / "drift_lead.csv")
        self.bc_counts = pd.read_csv(bc / "counts.csv")
        self.bc_areas = pd.read_csv(bc / "areas.csv")
        self.bc_intervals = pd.read_csv(bc / "area_intervals.csv")
        self.bc_trees = pd.read_csv(bc / "trees_areas.csv")
        self.bc_entries = self.index["test_boots/correlation"]["entries"]
        self.moving_k_table = pd.read_csv(root / "test_boots/measures_at_k/measures_at_k.csv")
        checks = json.loads((root / "test_boots/measures_at_k/checks.json").read_text())
        assert checks["launch_folds_recomputed"]["passed"] and checks["development_fold_run"]["passed"]
        self.lead_dev = pd.read_csv(root / "drift/lead_per_model.csv")
        self.development = pd.read_csv(development)

    # ---- the judge of the launch
    def launch_rows(self, entry: int, group: str) -> pd.DataFrame:
        L = self.launch
        return L[(L.entry_number == entry) & (L.group == group) & (L.judgement_adopted == True) & (L.variant == "with")].set_index("machine")  # noqa: E712

    def launch_entry(self, cls: str, configuration: str, rule: str) -> int:
        L = self.launch
        g = L[(L["fault_class"] == cls) & (L.configuration == configuration) & (L.rule == rule)]
        assert g.entry_number.nunique() == 1, (cls, configuration, rule)
        return int(g.entry_number.iloc[0])

    def launch_block(self, entry: int, group: str):
        """One entry on one group: per machine faults, catches and false episodes at the four points, hours, area."""
        g = self.launch_rows(entry, group)
        out = {}
        for m in MACHINES:
            if m in g.index:
                r = g.loc[m]
                out[m] = dict(faults=int(r.faults), hours=float(r.hours), area=None if r.area != r.area else float(r.area),
                              **{f"caught_{p}": float(r[f"caught_right_node_{p}"]) for p in POINTS},
                              **{f"false_{p}": float(r[f"false_episodes_{p}"]) for p in POINTS},
                              **{f"rate_{p}": float(r[f"false_alarms_per_hour_{p}"]) for p in POINTS},
                              development=None if r.area_development != r.area_development else float(r.area_development))
        harmonic = g.area_harmonic.iloc[0] if len(g) else float("nan")
        return out, (None if harmonic != harmonic else float(harmonic))

    def launch_groups(self, entry: int) -> dict:
        groups = {}
        for g in ("S", "D"):
            b, harmonic = self.launch_block(entry, g)
            groups[g] = ({m: d for m, d in b.items() if d["faults"] > 0}, harmonic, {m: d for m, d in b.items() if d["faults"] == 0})
        return groups

    def launch_k(self, entry: int, group: str, machine: str):
        K = self.launch_k_table
        g = K[(K.entry == entry) & (K.group == group) & (K.machine == machine)]
        assert len(g) == 1, (entry, group, machine, len(g))
        v = [float(g.iloc[0][f"{m}_at_k_node"]) for m in ("auf1", "aup", "aur")]
        return None if any(x != x for x in v) else v

    # ---- the counts of a run at the four points
    @staticmethod
    def _machine_counts(g: pd.DataFrame, faults: int) -> dict:
        return dict(faults=faults, hours=float(g.clean_hours.iloc[0]), **{f"caught_{p}": float(g.loc[p, "caught_right_node"]) for p in POINTS},
                    **{f"false_{p}": float(g.loc[p, "false_episodes"]) for p in POINTS}, **{f"rate_{p}": float(g.loc[p, "false_alarms_per_hour"]) for p in POINTS})

    @staticmethod
    def _area(d: dict) -> float:
        return float(log_area(np.array([d[f"rate_{p}"] for p in POINTS]), np.array([d[f"caught_{p}"] / d["faults"] for p in POINTS])))

    @staticmethod
    def _check_intervals(g: pd.DataFrame, d: dict, what, faults: bool = True) -> None:
        if faults:
            low, high = clopper_pearson(d["caught_p1"], d["faults"])
            assert abs(low - g.loc["p1", "cp_low"]) < 1e-6 and abs(high - g.loc["p1", "cp_high"]) < 1e-6, what
        low, high = garwood(d["false_p1"], d["hours"])
        assert abs(low - g.loc["p1", "garwood_low"]) < 1e-6 and abs(high - g.loc["p1", "garwood_high"]) < 1e-6, what

    def step_block(self, key: str, procedure: str, group: str):
        """One step entry of the step-and-drift run: gated in the main reading (a warning counted only when it is wrong),
        fixed thresholds (where the three readings coincide)."""
        C, A = self.step_counts, self.step_areas
        reading = "counted_only_if_wrong" if procedure == "gated" else "not_counted"
        cols = ["faults", "caught_right_node", "false_episodes", "clean_hours"]
        if procedure == "fixed":
            q = C[(C.entry == key) & C["shape"].isna() & (C.procedure == "fixed") & (C.data_set == group)]
            for other in ("counted", "counted_only_if_wrong"):
                assert (q[q.reading == other][cols].to_numpy() == q[q.reading == "not_counted"][cols].to_numpy()).all(), (key, group, other)
        c = C[(C.entry == key) & C["shape"].isna() & (C.procedure == procedure) & (C.reading == reading) & (C.data_set == group)]
        a = A[(A.entry == key) & A["shape"].isna() & (A.procedure == procedure) & (A.reading == reading) & (A.data_set == group)]
        assert len(a) == 1, (key, procedure, group, len(a))
        a = a.iloc[0]
        out, extra = {}, {}
        for m in MACHINES:
            g = c[c.machine == m].set_index("point")
            if not len(g):
                continue
            assert set(g.index) == set(POINTS) and int(g.repetitions.iloc[0]) == 1
            faults = int(g.faults.iloc[0])
            if faults == 0:
                continue
            d = self._machine_counts(g, faults)
            d["area"] = float(a[f"area_{m}"])
            assert abs(self._area(d) - d["area"]) < 1e-12, ("area from the counts", key, procedure, group, m)
            self._check_intervals(g, d, (key, m))
            out[m] = d
        harmonic = float(a.area_harmonic)
        assert abs(harmonic - harmonic_rows(np.array([[d["area"] for d in out.values()]]))[0]) < 1e-12
        # the false episodes of a machine without faults of the class in the group stay in the clean hours, with no area
        for m in MACHINES:
            g = c[c.machine == m].set_index("point")
            if len(g) and int(g.faults.iloc[0]) == 0:
                extra[m] = dict(faults=0, hours=float(g.clean_hours.iloc[0]), **{f"false_{p}": float(g.loc[p, "false_episodes"]) for p in POINTS})
        return out, harmonic, extra

    def correlation_block(self, key: str, group: str):
        """One broken correlation entry of the correlation run; a group with a machine judged but without faults of the
        class has no harmonic mean in the tables (the run gives it over the machines with faults)."""
        C, A = self.bc_counts, self.bc_areas
        c = C[(C.entry == key) & (C.data_set == group)]
        a = A[(A.entry == key) & (A.data_set == group)]
        assert len(a) == 1, (key, group, len(a))
        a = a.iloc[0]
        out, extra = {}, {}
        for m in MACHINES:
            g = c[c.machine == m].set_index("point")
            if not len(g):
                continue
            assert set(g.index) == set(POINTS) and int(g.repetitions.iloc[0]) == 1, (key, group, m)
            faults = int(g.faults.iloc[0])
            d = self._machine_counts(g, faults)
            d["without_node_p1"] = float(g.loc["p1", "caught_without_node"])
            self._check_intervals(g, d, (key, group, m), faults=False)
            if faults == 0:
                extra[m] = d
                continue
            d["area"] = self._area(d)
            assert abs(d["area"] - float(a[f"area_{m}"])) < 1e-12 and int(a[f"faults_{m}"]) == faults, ("area from the counts", key, group, m)
            self._check_intervals(g, d, (key, group, m))
            out[m] = d
        harmonic = float(a.area_harmonic)
        assert abs(harmonic - harmonic_rows(np.array([[d["area"] for d in out.values()]]))[0]) < 1e-12, (key, group)
        return out, (None if extra else harmonic), extra

    def drift_block(self, procedure: str, group: str):
        """The first slow drift entry of the step-and-drift run; area per machine from the counts (the saturations are only in
        the sealed boots: in the division test the area is not defined)."""
        c = self.drift_counts[(self.drift_counts.procedure == procedure) & (self.drift_counts.data_set == group)]
        out, extra = {}, {}
        for m in MACHINES:
            g = c[c.machine == m].set_index("point")
            if not len(g):
                continue
            faults = float(g.faults.iloc[0])
            d = self._machine_counts(g, int(faults))
            d["repetitions"] = int(g.repetitions.iloc[0])
            if faults <= 0:
                extra[m] = d
                continue
            d["area"] = self._area(d)
            out[m] = d
        harmonic = float(harmonic_rows(np.array([[d["area"] for d in out.values()]]))[0]) if out else None
        return out, harmonic, extra

    def moving_k(self, key: str, threshold: str, group: str, machine: str):
        K = self.moving_k_table
        g = K[(K.entry == key) & (K.procedure == threshold) & (K.group == group) & (K.machine == machine)]
        if not len(g):
            return None
        assert len(g) == 1, (key, threshold, group, machine)
        v = [float(g.iloc[0][f"{q}_at_k_node"]) for q in ("auf1", "aup", "aur")]
        return None if any(x != x for x in v) else v


def _entries(J: _Judgements, shortlist: pd.DataFrame) -> list[dict]:
    """The eighteen entries in the order of the tables: the five broken correlation entries of the correlation run first,
    then the trees in their own section."""
    entries, n = [], 0
    for cls, cls_name, sig, mark in CLASSES:
        rows = shortlist[shortlist["class"] == cls]
        assert len(rows) == 6, cls
        for i, x in enumerate(rows.itertuples()):
            n += 1
            e = dict(n=n, cls=cls, cls_name=cls_name, sig=sig, mark=mark, i=i, model_id=x.model_id, rule=x.rule, configuration=x.configuration,
                     name_free=x.place == "N", threshold=x.threshold, area_harmonic=x.area_harmonic / 100, key=None, launch_entry=None, dev=None)
            if cls == "step":
                e.update(procedure="gated" if x.threshold == "gated" else "fixed", key=f"{i + 1:02d}@moving24")
            elif cls == "broken_correlation":
                e.update(model=x.model, config=x.config, fit=x.fitted_on,
                         dev=pd.Series(dict(area_harmonic=x.area_harmonic / 100, area_tiago=x.area_tiago / 100,
                                            area_tiago_pro=x.area_tiago_pro / 100, area_simulation=x.area_simulation / 100)))
                keys = [k for k, conf in J.bc_entries.items() if conf == x.configuration]
                if keys:
                    assert len(keys) == 1 and x.reference == "moving_reference_24_windows", (x.configuration, keys)
                    e["key"] = keys[0]
                else:                          # judged with the judge of the launch, first reference protocol
                    assert x.reference == "first_reference_protocol", x.configuration
                    e["launch_entry"] = J.launch_entry(cls, x.configuration, x.rule)
            else:
                e["launch_entry"] = J.launch_entry(cls, x.configuration, x.rule)
                assert e["launch_entry"] == n, (x.configuration, e["launch_entry"], n)
            entries.append(e)
    assert n == 18
    bc = entries[6:12]
    return entries[:6] + [e for e in bc if e["key"] is not None] + [e for e in bc if e["key"] is None] + entries[12:]


def _names(e: dict):
    """Model, configuration and Fit: from the shortlist for the broken correlation, from the names of the paper otherwise."""
    if "model" in e:
        return e["model"], e["config"], e["fit"]
    model, config = paper_names.paper_name(e["model_id"])
    return model, config, paper_names.fitted_on(e["model_id"])


def _procedures(J: _Judgements, e: dict) -> list[tuple]:
    """The procedures with which the entry is judged on the closed boots: (threshold, main, groups {S, D: (block, harmonic
    mean, false episodes of the machines without faults)}, development areas, reference)."""
    D = J.development
    if e["cls"] == "step":
        main = e["procedure"]
        out = []
        for procedure in (main, "fixed" if main == "gated" else "gated"):
            dev = D[(D.entry == e["key"]) & (D.procedure == procedure)].iloc[0]
            out.append((procedure, procedure == main, {g: J.step_block(e["key"], procedure, g) for g in ("S", "D")}, dev, "mov."))
        return out
    if e["cls"] == "broken_correlation":
        if e["key"] is None:
            return [("fixed", True, J.launch_groups(e["launch_entry"]), None, "first")]
        return [("fixed", True, {g: J.correlation_block(e["key"], g) for g in ("S", "D")}, e["dev"], "mov.")]
    if e["threshold"] == "betting":
        out = []
        for procedure in ("betting", "fixed"):
            dev = D[(D.entry.astype(str) == str(e["n"])) & (D.procedure == procedure)].iloc[0]
            out.append((procedure, procedure == "betting", {g: J.drift_block(procedure, g) for g in ("S", "D")}, dev, "first"))
        return out
    return [("fixed", True, J.launch_groups(e["launch_entry"]), None, "first")]


def _check_runs(J: _Judgements, entries: list[dict]) -> None:
    """The drift areas from the counts give those of the run on the two groups together; with fixed thresholds the first
    slow drift entry of the step-and-drift run is the judgement of the launch judge; the trees of the correlation run are
    the rows of the launch judge."""
    for procedure in ("betting", "fixed"):
        o, _, _ = J.drift_block(procedure, "S+D")
        for m in MACHINES:
            ref = J.drift_areas[(J.drift_areas.procedure == procedure) & (J.drift_areas.machine == m)].area.iloc[0]
            assert abs(o[m]["area"] - float(ref)) < 1e-12, (procedure, m)
    first = next(e for e in entries if e["cls"] == "slow_drift" and e["threshold"] == "betting")
    for group in ("S", "D"):
        o, _, extra = J.drift_block("fixed", group)
        rows = J.launch_rows(first["launch_entry"], group)
        for m in rows.index:
            r = rows.loc[m]
            if m in o:
                d = o[m]
                for p in POINTS:
                    assert abs(d[f"caught_{p}"] - float(r[f"caught_right_node_{p}"])) < 1e-9 and abs(d[f"false_{p}"] - float(r[f"false_episodes_{p}"])) < 1e-9, (group, m, p)
                assert abs(d["hours"] - float(r.hours)) < 1e-6 and abs(d["area"] - float(r.area)) < 1e-12 and d["faults"] == int(r.faults)
            else:
                assert int(r.faults) == 0 and abs(extra[m]["false_p1"] - float(r.false_episodes_p1)) < 1e-9 and abs(extra[m]["hours"] - float(r.hours)) < 1e-6, (group, m)
    trees = next(e for e in entries if e["cls"] == "broken_correlation" and e["key"] is None)
    T = J.bc_trees
    for group in ("S", "D"):
        t = T[(T.group == group) & T.judgement_adopted & (T.variant == "with")].set_index("machine")
        r = J.launch_rows(trees["launch_entry"], group)
        assert sorted(t.index) == sorted(r.index), group
        for m in r.index:
            for c in ("area", "faults", "hours", "caught_right_node_p1", "false_episodes_p1"):
                a, b = t.loc[m, c], r.loc[m, c]
                assert (a != a and b != b) or abs(float(a) - float(b)) < 1e-9, (group, m, c, a, b)


def build(stage_outputs: Path, shortlist_csv: Path, development_csv: Path, out_dir: Path) -> dict:
    """Write the tables with every entry of the shortlist (supplementary material) and the main tables with five entries
    per class, the macros, sources and data; return a short account."""
    root, out_dir = Path(stage_outputs), Path(out_dir)
    J = _Judgements(root, Path(development_csv))
    shortlist = five_best.read_shortlist(shortlist_csv)
    where = five_best.placement(shortlist)
    entries = _entries(J, shortlist)
    _check_runs(J, entries)
    trees = next(e["n"] for e in entries if e["cls"] == "broken_correlation" and e["key"] is None)
    by_n = {e["n"]: e for e in entries}

    def k_for(e, threshold, group, machine):
        """Measures at k: the moving reference for the step and the broken correlation entries of the correlation run, the
        judge of the launch for the trees and the slow drift with fixed thresholds; not defined for betting."""
        if threshold == "betting":
            return "na"
        if e["cls"] == "step":
            return J.moving_k(e["key"], threshold, group, machine)
        if e["cls"] == "broken_correlation":
            return J.launch_k(e["launch_entry"], group, machine) if e["n"] == trees else J.moving_k(e["key"], "fixed", group, machine)
        return J.launch_k(e["n"], group, machine)

    # ---- the table of all classes
    rows, data, procedures = [], [], {}
    for k, e in enumerate(entries):
        n, i, mark = e["n"], e["i"], e["mark"]
        if i == 0 and k:
            rows.append(r"\midrule")
        elif i:
            rows.append(r"\addlinespace[1.5pt]")
        if n == trees:
            rows.append(r" & \multicolumn{14}{@{}l}{" + TREES_SECTION + r"} \\")
        model, config, fit = _names(e)
        place = "N" if e["name_free"] else str(i + 1)
        p = (mark + "~" if i == 0 else r"\phantom{" + mark + "}~") + place
        model_cell = tex_escape(model) + (r"$^{\circ}$" if e["name_free"] else "")
        procs = _procedures(J, e)
        assert all((ref == "mov.") == (e["cls"] == "step" or (e["cls"] == "broken_correlation" and n != trees)) for *_, ref in procs)
        procedures[n] = procs
        first = True
        for threshold, main, groups, dev, ref in procs:
            rule_text = "betting" if threshold == "betting" else RULE[e["rule"]]
            below = threshold if (len(procs) > 1 and threshold != "betting") else ""
            for group, label in GROUPS:
                block, harmonic, extra = groups[group]
                faults = sum(d["faults"] for d in block.values())
                caught = sum(d["caught_p1"] for d in block.values())
                false = sum(d["false_p1"] for d in list(block.values()) + list(extra.values()))
                hours = sum(d["hours"] for d in list(block.values()) + list(extra.values()))
                head = [p, model_cell, config_cell(config), fit, rule_text] if first else ["", "", "", "", rule_text if group == "S" else below]
                area = area_text(harmonic)
                if group == "S" and main:
                    area = r"\textbf{" + area + "}"
                dev_area = (str(percent(dev.area_harmonic)) if dev is not None else str(percent(e["area_harmonic"]))) if group == "S" else ""
                kv = k_for(e, threshold, group, MEAN)
                rows.append(" & ".join(head + [label, area, " / ".join(area_text(block[m]["area"]) if m in block else "--" for m in MACHINES),
                                               f"{number(caught)}/{faults}" if faults else "--", cp_text(caught, faults), number(false)] + k_cells(kv) + [dev_area]) + r" \\")
                first = False
                row = dict(entry=n, cls=e["cls_name"], place=place, model=model, config=config, model_id=e["model_id"], fit=fit, alarm_rule=rule_text,
                           threshold=threshold, main_procedure=main, reference="moving 24" if ref == "mov." else "first protocol",
                           source=SOURCE["step_and_drift"] if (e["cls"] == "step" or e["threshold"] == "betting") else
                           (SOURCE["correlation"] if e["cls"] == "broken_correlation" and n != trees else SOURCE["launch_judge"]),
                           group="sealed" if group == "S" else "division test", faults=faults, clean_hours=round(hours, 3),
                           area_harmonic=None if harmonic is None else round(100 * harmonic, 1),
                           area_harmonic_over_machines_with_faults=(round(100 * float(J.bc_areas[(J.bc_areas.entry == e["key"]) & (J.bc_areas.data_set == group)].area_harmonic.iloc[0]), 1)
                                                                    if (e["cls"] == "broken_correlation" and e["key"] is not None) else None),
                           **{f"area_{MACHINE_LETTER[m]}": (round(100 * block[m]["area"], 1) if m in block else None) for m in MACHINES},
                           **{f"caught_right_node_{q}": sum(d[f"caught_{q}"] for d in block.values()) for q in POINTS},
                           **{f"false_episodes_{q}": sum(d[f"false_{q}"] for d in list(block.values()) + list(extra.values())) for q in POINTS},
                           area_harmonic_development=round(100 * (dev.area_harmonic if dev is not None else e["area_harmonic"]), 1))
                if not isinstance(kv, str) and kv is not None:
                    row.update(AUF1_at_k=round(kv[0], 2), AUP_at_k=round(kv[1], 2), AUR_at_k=round(kv[2], 2))
                data.append(row)
    six_all = HEAD_ALL + "\n".join(rows) + TAIL

    # ---- the tables by machine
    rows_m, data_m = {c[0]: [] for c in CLASSES}, []
    for e in entries:
        n, i, mark, cls = e["n"], e["i"], e["mark"], e["cls"]
        model, config, fit = _names(e)
        place = "N" if e["name_free"] else str(i + 1)
        if i:
            rows_m[cls].append(r"\addlinespace[2pt]")
        if n == trees:
            rows_m[cls].append(r" & \multicolumn{16}{@{}l}{" + TREES_SECTION + r"} \\")
        first = True
        for j, (threshold, main, groups, dev, ref) in enumerate(procedures[n]):
            rule_text = "betting" if threshold == "betting" else RULE[e["rule"]]
            below = threshold if (len(procedures[n]) > 1 and threshold != "betting") else ""
            row_of_procedure = 0
            if j:
                rows_m[cls].append(r"\addlinespace[0.5pt]")
            first_of_procedure = True
            for group, label in GROUPS:
                block, harmonic, extra = groups[group]
                for m in MACHINES:
                    if m in block:
                        d = block[m]
                    elif m in extra:
                        d = dict(extra[m], faults=0, area=None, caught_p1=0.0)
                    else:
                        continue
                    faults = int(d["faults"])
                    if dev is not None:
                        dev_area = str(percent(dev[f"area_{m}"]))
                    else:
                        r = J.launch_rows(e["launch_entry"], group).loc[m]
                        dev_area = "--" if r.area_development != r.area_development else str(percent(r.area_development))
                    if dev is not None and cls == "slow_drift" and threshold == "fixed":    # the launch judge gives the same development area
                        r = J.launch_rows(e["launch_entry"], group).loc[m]
                        assert abs(float(r.area_development) - float(dev[f"area_{m}"])) < 1e-6, m
                    head = ([(mark + "~" if i == 0 else r"\phantom{" + mark + "}~") + place, tex_escape(model) + (r"$^{\circ}$" if e["name_free"] else ""), config_cell(config), fit, rule_text]
                            if first else ["", "", "", "", rule_text if first_of_procedure else (below if row_of_procedure == 1 else "")])
                    row_of_procedure += 1
                    kv = k_for(e, threshold, group, m)
                    rows_m[cls].append(" & ".join(head + [label, MACHINE_LABEL[m], area_text(d["area"]), f"{number(d['caught_p1'])}/{faults}" if faults else "--",
                                                          cp_text(d["caught_p1"], faults), number(d["false_p1"]), "%.1f" % float(d["hours"]),
                                                          garwood_text(d["false_p1"], d["hours"])] + k_cells(kv) + [dev_area]) + r" \\")
                    first = first_of_procedure = False
                    data_m.append(dict(entry=n, cls=e["cls_name"], place=place, model=model, config=config, model_id=e["model_id"], fit=fit, alarm_rule=rule_text,
                                       threshold=threshold, main_procedure=main, reference="moving 24" if ref == "mov." else "first protocol", group=label,
                                       machine=MACHINE_LABEL[m], faults=faults, clean_hours=round(float(d["hours"]), 3),
                                       **({f"caught_right_node_{q}": float(d[f"caught_{q}"]) for q in POINTS} if faults else {}),
                                       **({f"false_episodes_{q}": float(d[f"false_{q}"]) for q in POINTS} if faults else {"false_episodes_p1": float(d["false_p1"])}),
                                       **({f"false_per_hour_{q}": round(float(d[f"rate_{q}"]), 3) for q in POINTS} if faults else {}),
                                       area=None if d["area"] is None else round(100 * float(d["area"]), 1),
                                       caught_p1_exact_95_low=None if not faults else round(100 * clopper_pearson(d["caught_p1"], faults)[0], 1),
                                       caught_p1_exact_95_high=None if not faults else round(100 * clopper_pearson(d["caught_p1"], faults)[1], 1),
                                       false_per_hour_p1_exact_95_low=round(garwood(d["false_p1"], d["hours"])[0], 2),
                                       false_per_hour_p1_exact_95_high=round(garwood(d["false_p1"], d["hours"])[1], 2),
                                       **({} if isinstance(kv, str) or kv is None else dict(AUF1_at_k=round(kv[0], 2), AUP_at_k=round(kv[1], 2), AUR_at_k=round(kv[2], 2))),
                                       area_development_same_machine=None if dev_area == "--" else
                                       (round(100 * float(dev[f"area_{m}"]), 1) if dev is not None else round(100 * float(J.launch_rows(e["launch_entry"], group).loc[m].area_development), 1))))
    six_machine = {cls: HEAD_MACHINE + "\n".join(rows_m[cls]) + TAIL for cls, *_ in CLASSES}
    six_machine["all"] = HEAD_MACHINE + "\n\\midrule\n".join("\n".join(rows_m[c[0]]) for c in CLASSES) + TAIL

    # ---- the lead of the slow drift
    rows_l, data_l = [], []
    for e in (x for x in entries if x["cls"] == "slow_drift"):
        n, i, mark = e["n"], e["i"], e["mark"]
        model, config = paper_names.paper_name(e["model_id"])
        place = "N" if e["name_free"] else str(i + 1)
        betting = e["threshold"] == "betting"
        for threshold, sealed_procedure in ((("betting", "betting"), ("fixed", "fixed")) if betting else (("fixed", None),)):
            g = J.lead_dev[(J.lead_dev.model == e["model_id"]) & (J.lead_dev.procedure == threshold) & (J.lead_dev.point == "p1")].set_index("machine")
            assert len(g) == 3, (e["model_id"], threshold, len(g))
            dev_w = " / ".join(number(g.loc[m, "warned_10min"]) for m in MACHINES)
            dev_s = " / ".join(number(g.loc[m, "saturations"]) for m in MACHINES)
            dev_l = " / ".join("--" if g.loc[m, "median_lead_min"] != g.loc[m, "median_lead_min"] else "%.0f" % g.loc[m, "median_lead_min"] for m in MACHINES)
            if sealed_procedure:
                h = J.drift_lead[(J.drift_lead.procedure == sealed_procedure) & (J.drift_lead.point == "p1")].set_index("machine")
                sealed_w = " / ".join(number(h.loc[m, "warned_10min"]) for m in MACHINES)
                sealed_s = " / ".join(number(h.loc[m, "saturations"]) for m in MACHINES)
                sealed_l = " / ".join("%.0f" % h.loc[m, "median_lead_min"] for m in MACHINES)
                for m in MACHINES:            # the saturations of the lead are those of the sealed boots
                    assert int(h.loc[m, "saturations"]) == J.drift_block(sealed_procedure, "S")[0][m]["faults"]
            else:
                sealed_w = sealed_s = sealed_l = "n.a."
            p = (mark + "~" if i == 0 else r"\phantom{" + mark + "}~") + place if threshold != "fixed" or not betting else ""
            rows_l.append(" & ".join([p, (tex_escape(model) + (r"$^{\circ}$" if e["name_free"] else "")) if p else "", threshold, dev_w, dev_s, dev_l, sealed_w, sealed_s, sealed_l]) + r" \\")
            for m in MACHINES:
                data_l.append(dict(entry=n, place=place, model=model, config=config, model_id=e["model_id"], threshold=threshold, machine=MACHINE_LABEL[m],
                                   point="calibrated for one false episode per hour", dev_saturations=float(g.loc[m, "saturations"]),
                                   dev_warned_10min=float(g.loc[m, "warned_10min"]), dev_warned_5min=float(g.loc[m, "warned_5min"]),
                                   dev_warned_15min=float(g.loc[m, "warned_15min"]),
                                   dev_median_lead_min=None if g.loc[m, "median_lead_min"] != g.loc[m, "median_lead_min"] else round(float(g.loc[m, "median_lead_min"]), 2),
                                   dev_alarms_before_rise=float(g.loc[m, "alarms_before_rise"]), dev_false_per_hour=round(float(g.loc[m, "false_alarms_per_hour"]), 3),
                                   sealed_saturations=None if not sealed_procedure else float(h.loc[m, "saturations"]),
                                   sealed_warned_10min=None if not sealed_procedure else float(h.loc[m, "warned_10min"]),
                                   sealed_median_lead_min=None if not sealed_procedure else round(float(h.loc[m, "median_lead_min"]), 2),
                                   sealed_alarms_before_rise=None if not sealed_procedure else float(h.loc[m, "alarms_before_rise"]),
                                   sealed_false_per_hour_sealed_and_division=None if not sealed_procedure else round(float(h.loc[m, "false_alarms_per_hour"]), 3)))
    six_lead = HEAD_LEAD + "\n".join(rows_l) + "\n\\bottomrule\n\\end{tabular}\n"

    sheet = _macros(J, entries, procedures, trees, by_n, k_for)

    tables = {"tab_shortlist_sealed": six_all, "tab_sealed_by_machine": six_machine["all"], "tab_sealed_by_machine_step": six_machine["step"],
              "tab_sealed_by_machine_corr": six_machine["broken_correlation"], "tab_sealed_by_machine_drift": six_machine["slow_drift"],
              "tab_sealed_lead_drift": six_lead}
    paths = {}
    for name, six in tables.items():
        for rel, text in ((f"supplementary/tables/{name}.tex", six), (f"tables/{name}.tex", five_best.main_table(six, where))):
            (out_dir / rel).parent.mkdir(parents=True, exist_ok=True)
            (out_dir / rel).write_text(text)
            paths[rel] = str(out_dir / rel)
    (out_dir / "data").mkdir(parents=True, exist_ok=True)
    (out_dir / "tables/numbers_sealed.tex").write_text(sheet.tex())
    (out_dir / "tables/numbers_sealed_sources.md").write_text(sheet.sources_markdown(
        "Sources of the macros of numbers_sealed.tex",
        "Written from the runs on the closed boots: the step entries and the first slow drift entry from test_boots/step_and_drift, the broken "
        "correlation entries judged with the moving reference from test_boots/correlation, the trees and the other slow drift entries from "
        "test_boots/launch_judge; every file bound by the fingerprints of its run index. The cCorr macros of the first entry are those of the "
        "topic-graph relations. The suffix Alt marks the other procedure, next to the main one; the places of the slow drift macros are those "
        "of the main tables."))
    for rel, frame in (("data/sealed_shortlist.csv", data), ("data/sealed_by_machine.csv", data_m), ("data/sealed_lead_drift.csv", data_l)):
        pd.DataFrame(frame).to_csv(out_dir / rel, index=False)
        paths[rel] = str(out_dir / rel)
    shutil.copyfile(root / "test_boots/measures_at_k/measures_at_k.csv", out_dir / "data/measures_at_k_sealed.csv")
    return dict(rows=sum(1 for r in rows if r.count(" & ") >= 5), macros=len(sheet.macros), outputs=paths)


def _macros(J: _Judgements, entries, procedures, trees, by_n, k_for) -> MacroSheet:
    S = MacroSheet()

    def put(name, value, source):
        S.put(five_best.drift_macro_name(name), value, source)

    for e in entries:
        for threshold, main, groups, dev, ref in procedures[e["n"]]:
            for group in ("S", "D"):
                put(f"c{e['sig']}{PLACE_WORDS[e['i']]}{group}{'' if main else 'Alt'}", area_text(groups[group][1]),
                    f"harmonic mean of the area, entry {e['n']} ({e['model_id']}), {threshold}{'' if main else ' (next to the main procedure)'}, "
                    + ("sealed" if group == "S" else "division test") + "; -- where the group has no faults of the class; data/sealed_shortlist.csv")
    for e in entries:          # measures at k on the closed boots, mean over the machines with faults of the class
        if e["cls"] not in ("step", "broken_correlation"):
            continue
        threshold = procedures[e["n"]][0][0]
        for group in ("S", "D"):
            kv = k_for(e, threshold, group, MEAN)
            if isinstance(kv, list):
                for q, v in zip(("AUF", "AUP", "AUR"), kv):
                    put(f"c{e['sig']}{PLACE_WORDS[e['i']]}{group}{q}", k_text([v])[0],
                        f"{q}1@k corrected for chance, entry {e['n']} ({e['model_id']}), {threshold}, " + ("sealed" if group == "S" else "division test")
                        + ", mean over the machines with faults of the class; " + ("test_boots/measures_at_k" if e["key"] is not None else "test_boots/launch_judge"))
    firsts = {e["cls"]: e for e in entries if e["i"] == 0}
    for cls, sig in (("step", "Step"), ("broken_correlation", "Corr"), ("slow_drift", "Drift")):
        e = firsts[cls]
        threshold, main, groups, dev, ref = procedures[e["n"]][0]
        Sg, Dg = groups["S"], groups["D"]

        def total(b, c):
            return sum(d[c] for d in b[0].values())

        def false(b, q="p1"):
            return sum(d[f"false_{q}"] for d in list(b[0].values()) + list(b[2].values()))

        def hours(b):
            return sum(d["hours"] for d in list(b[0].values()) + list(b[2].values()))

        put(f"c{sig}Faults", int(total(Sg, "faults") + total(Dg, "faults")), f"faults of the class on the closed boots, sealed and division test (entry {e['n']}, {e['model_id']})")
        put(f"c{sig}FaultsS", int(total(Sg, "faults")), "of which on the sealed boots")
        put(f"c{sig}FaultsD", int(total(Dg, "faults")), "of which in the division test")
        put(f"c{sig}CaughtOne", number(total(Sg, "caught_p1") + total(Dg, "caught_p1")),
            f"caught with the right node by the first entry at the threshold set for one false episode per hour, {threshold}, sealed and division test")
        put(f"c{sig}CaughtOneS", number(total(Sg, "caught_p1")), "of which on the sealed boots")
        put(f"c{sig}CaughtOneD", number(total(Dg, "caught_p1")), "of which in the division test")
        put(f"c{sig}FalseOne", number(false(Sg) + false(Dg)), "false episodes of the first entry at that threshold, sealed and division test")
        put(f"c{sig}FalseOneS", number(false(Sg)), "of which on the sealed boots")
        put(f"c{sig}CaughtStrict", number(total(Sg, "caught_p1over6") + total(Dg, "caught_p1over6")), "caught with the right node at the strictest threshold, sealed and division test")
        put(f"c{sig}FalseStrict", number(false(Sg, "p1over6") + false(Dg, "p1over6")), "false episodes at the strictest threshold, sealed and division test")
        put(f"c{sig}Hours", "%.1f" % (hours(Sg) + hours(Dg)), "clean hours judged for the first entry, sealed and division test")
        put(f"c{sig}HoursS", "%.1f" % hours(Sg), "clean hours judged on the sealed boots")
        for m in MACHINES:
            put(f"c{sig}OneS{MACHINE_MACRO[m]}", area_text(Sg[0][m]["area"]) if m in Sg[0] else "--", f"area of the first entry on the sealed boots, {MACHINE_LABEL[m]}")
        for m in ("tiago", "simulation"):
            put(f"c{sig}OneD{MACHINE_MACRO[m]}", area_text(Dg[0][m]["area"]) if m in Dg[0] else "--", f"area of the first entry in the division test, {MACHINE_LABEL[m]}")
        x = total(Sg, "caught_p1") + total(Dg, "caught_p1")
        n = total(Sg, "faults") + total(Dg, "faults")
        put(f"c{sig}CaughtOneLow", int(math.floor(100 * clopper_pearson(x, n)[0] + 0.5)),
            "low end of the exact 95% interval (Clopper and Pearson) of the share of faults caught at the threshold for one, sealed and division test, percent")
        low, high = garwood(false(Sg) + false(Dg), hours(Sg) + hours(Dg))
        put(f"c{sig}FalseRateLow", "%.1f" % low, "low end of the exact 95% Poisson interval (Garwood) of the false episodes per hour at the threshold for one, sealed and division test")
        put(f"c{sig}FalseRateHigh", "%.1f" % high, "high end of the same interval")
    for sig, e in (("Step", firsts["step"]), ("Corr", firsts["broken_correlation"]), ("First", by_n[trees])):
        groups = procedures[e["n"]][0][2]
        for group in ("S", "D"):
            b = groups[group]
            for m in MACHINES:
                h = b[0][m]["hours"] if m in b[0] else (b[2][m]["hours"] if m in b[2] else None)
                if h is not None:
                    put(f"cHours{sig}{group}{MACHINE_MACRO[m]}", "%.1f" % h, f"clean hours judged, {'sealed' if group == 'S' else 'division test'}, {MACHINE_LABEL[m]}, entry {e['n']} "
                        + ("(first reference protocol: the trees of the broken correlation, as the slow drift)" if sig == "First" else "(moving reference)"))
    put("cStepFaultsProS", NUMBER_WORDS[int(procedures[firsts["step"]["n"]][0][2]["S"][0]["tiago_pro"]["faults"])], "step faults on the sealed TIAGo Pro")
    put("cCorrFaultsProS", int(procedures[firsts["broken_correlation"]["n"]][0][2]["S"][0]["tiago_pro"]["faults"]), "broken correlation faults on the sealed TIAGo Pro")
    A, I, C = J.bc_areas, J.bc_intervals, J.bc_counts
    for e in entries:          # the broken correlation entries of the correlation run: sealed and division test together
        if e["cls"] != "broken_correlation" or e["key"] is None:
            continue
        place = "N" if e["name_free"] else PLACE_WORDS[e["i"]]
        a = A[(A.entry == e["key"]) & (A.data_set == "S+D")].iloc[0]
        iv = I[(I.entry == e["key"]) & (I.data_set == "S+D")].iloc[0]
        c = C[(C.entry == e["key"]) & (C.data_set == "S+D") & (C.point == "p1")]
        put(f"cCorr{place}SD", "%.1f" % (100 * a.area_harmonic), f"area (harmonic mean over the machines) of {e['model_id']} on the closed boots, sealed and division test together; areas.csv, S+D")
        put(f"cCorr{place}SDLow", "%.1f" % (100 * iv.harmonic_low), "low end of the 95% interval resampling the boots within every machine; area_intervals.csv")
        put(f"cCorr{place}SDHigh", "%.1f" % (100 * iv.harmonic_high), "high end of the same interval")
        put(f"cCorr{place}SDNoNode", "%.1f" % (100 * a.area_without_node_harmonic), "the same area without looking at the node; areas.csv, S+D")
        put(f"cCorr{place}CaughtSD", f"{number(c.caught_right_node.sum())} of {int(c.faults.sum())}",
            "faults caught with the right node on the closed boots at the point of one false episode per hour, three machines; counts.csv, S+D")
        for m in MACHINES:
            q = c[c.machine == m].iloc[0]
            put(f"cCorr{place}SD{MACHINE_MACRO[m]}", f"{number(q.caught_right_node)} of {int(q.faults)} at {q.false_alarms_per_hour:.2f}",
                f"{e['model_id']}, {MACHINE_LABEL[m]}: caught with the right node over the faults and false episodes per hour at the point of one, sealed and division test together; counts.csv")
    for key, word in CONTROLS:
        a = A[(A.entry == key) & (A.data_set == "S+D")].iloc[0]
        put(f"cCorr{word}SD", "%.1f" % (100 * a.area_harmonic), f"control {key} on the closed boots, area with the right node, sealed and division test together; areas.csv")
        put(f"cCorr{word}SDNoNode", "%.1f" % (100 * a.area_without_node_harmonic), f"control {key}, area without the node; areas.csv")
    put("cDriftFaultsProS", NUMBER_WORDS[int(procedures[firsts["slow_drift"]["n"]][0][2]["S"][0]["tiago_pro"]["faults"])], "saturations on the sealed TIAGo Pro")
    PA = J.step_areas
    steps = [e for e in entries if e["cls"] == "step"]

    def step_area(key, procedure, reading):
        return float(PA[(PA.entry == key) & PA["shape"].isna() & (PA.procedure == procedure) & (PA.reading == reading) & (PA.data_set == "S+D")].area_harmonic.iloc[0])

    named = [e for e in steps if not e["name_free"]]
    of_list = [step_area(e["key"], e["procedure"], "counted_only_if_wrong" if e["procedure"] == "gated" else "not_counted") for e in named]
    of_fixed = [step_area(e["key"], "fixed", "not_counted") for e in named]
    put("cStepFiveSD", "%.1f" % (100 * np.mean(of_list)), "mean of the areas (harmonic mean over the machines) of the five step entries that read node names, procedure of the shortlist, sealed and division test together; areas.csv, S+D")
    put("cStepFiveSDFixed", "%.1f" % (100 * np.mean(of_fixed)), "the same with fixed thresholds for all five")
    for e, word in zip(steps[:2], ("One", "Two")):
        put(f"cStep{word}SDNotCounted", percent(step_area(e["key"], "gated", "not_counted")), f"entry {e['key']} gated with the warning not counted, sealed and division test together; areas.csv")
    for procedure, word in (("betting", "Bet"), ("fixed", "Fixed")):
        h = J.drift_lead[(J.drift_lead.procedure == procedure) & (J.drift_lead.point == "p1")].set_index("machine")
        put(f"cDriftLead{word}TenS", number(h.warned_10min.sum()), f"sealed saturations warned at least ten minutes before the near saturation, first slow drift entry ({procedure}), point of one; drift_lead.csv")
        put(f"cDriftLead{word}SatS", number(h.saturations.sum()), "sealed saturations (same source)")
        for m in MACHINES:
            put(f"cDriftLead{word}MedS{MACHINE_MACRO[m]}", "%.1f" % h.loc[m, "median_lead_min"], f"median lead in minutes on the sealed boots, {MACHINE_LABEL[m]}, first slow drift entry ({procedure}) (same source)")
        block = J.drift_block(procedure, "S")[0]
        for m in MACHINES:
            put(f"cDriftOne{word}FalseS{MACHINE_MACRO[m]}", number(block[m]["false_p1"]), f"false episodes of the first slow drift entry ({procedure}) on the sealed boots, {MACHINE_LABEL[m]}, point of one; drift_counts.csv")
    K = J.launch_k_table
    per_machine = K[K.machine != MEAN]
    with_positives = per_machine[per_machine.positives > 0]
    put("cKPosMin", NUMBER_WORDS[int(with_positives.positives.min())], "the fewest faults of a class on a machine in a group of closed boots, where there are some (positives of the measures at k)")
    put("cKPosMax", NUMBER_WORDS[int(with_positives.positives.max())], "the most")
    put("cKPosDevMin", NUMBER_WORDS[int(per_machine.development_positives.min())], "the same on development, per machine, all folds together")
    put("cKPosDevMax", int(per_machine.development_positives.max()), "the most on development")
    return S


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ros2_anomaly.reports.tables.sealed", description="tables of the closed boots")
    ap.add_argument("--stage-outputs", required=True, type=Path, help="root folder of the outputs of the stages (test_boots/, drift/)")
    ap.add_argument("--shortlist", type=Path, default=five_best.OUTSIDE_DEVELOPMENT_SHORTLIST,
                    help="the shortlists judged outside development (default: configs/alarms/shortlist_outside_development.csv, the lists the frozen runs judged); class codes or the class names of data/shortlist.csv of the development generator")
    ap.add_argument("--development", required=True, type=Path, help="development areas of the entries judged with two procedures")
    ap.add_argument("--out", required=True, type=Path, help="output folder of the reports")
    a = ap.parse_args(argv)
    account = build(a.stage_outputs, a.shortlist, a.development, a.out)
    print(f"sealed: {account['rows']} rows, {account['macros']} macros")
    return 0


if __name__ == "__main__":
    sys.exit(main())
