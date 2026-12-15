"""The held-out sessions as one set: the table of the closed boots, its macros, the held-out row of the table of which
node and the closed rows of the first-node criterion, from judgements already written with the culprit criterion of
the paper (nothing is scored or judged here).

Two stages. `tables` takes the per-recording judgements of the units of the set (the entries of the shortlists judged on
the road, with the procedure of their shortlist and, where the paper reports it, the other one; and the simple detector
of every class) and writes, with evaluation/held_out_tables.py, the rows of every unit by group and on the union, the
counts per machine (kept at six significant digits, as published), the paired comparisons with the simple detector and
the number of boots per group. `compose` reads those files back with the measures at k of the units, the counts of the
entries judged by the extended opening (the trees of the Broken Correlation and three Slow Drift entries: catches with
the culprit criterion per group, machine and point, false episodes and clean hours per group, machine, point and
repetition), the per-recording judgement of the first Step entry, the slow drift judgement and the lead of its
saturations, and the catches of the first entries row by row; it writes the table of the held-out sessions as one set
(tab_closed_union.tex and its data), the macros (numbers_held_out_union.tex and their sources), and the counts of which
node and of the first-node criterion on the closed boots.

The union counts every boot of the sealed boots and of the division test once: per machine the sums of the two groups
are added point by point before the area, and the resampled interval draws the boots of a machine from one urn.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from ros2_anomaly.evaluation import held_out_tables as H
from ros2_anomaly.evaluation.area import MACHINES, harmonic_rows, log_area
from ros2_anomaly.evaluation.operating_points import POINT_LABELS as POINTS

STEP, CORRELATION, DRIFT = "step", "broken_correlation", "slow_drift"
GROUP_OF_TABLE = {"S": "S", "D": "D", "U": "union"}          # the groups of the table and of the measures at k -> rows
GROUPS_OF = {"S": ("S",), "D": ("D",), "U": ("S", "D")}
MEAN = "mean over machines"
MACHINE_WORD = {"tiago": "Tiago", "tiago_pro": "Pro", "simulation": "Sim"}
SIMPLE = {STEP: "simple_step", CORRELATION: "simple_correlation", DRIFT: "simple_drift"}
CLASS_MARK = {STEP: "\\clstep", CORRELATION: "\\clcorr", DRIFT: "\\cldrift"}
CLASS_TEXT = {STEP: "Step", CORRELATION: "Broken Correlation", DRIFT: "Slow Drift"}
# the rows of the table: (class, source, measures at k); a source is ("unit", id) for a unit of the tables stage or
# ("extended", entry number) for an entry judged by the extended opening; measures at k: "unit" (of the unit),
# "extended" (of the extended entry), "extended13" (those of extended entry 13), "na" (not applicable), "nc" (not computed)
ROWS = [(STEP, ("unit", "step_1"), "unit"), (STEP, ("unit", "step_2"), "unit"), (STEP, ("unit", "step_3"), "unit"),
        (STEP, ("unit", "step_4"), "unit"), (STEP, ("unit", "step_5"), "unit"),
        (CORRELATION, ("unit", "correlation_1"), "unit"), (CORRELATION, ("unit", "correlation_2"), "unit"),
        (CORRELATION, ("extended", 7), "extended"), (CORRELATION, ("unit", "correlation_4"), "unit"),
        (CORRELATION, ("unit", "correlation_5"), "unit"),
        (DRIFT, ("unit", "drift_1"), "na"), (DRIFT, ("unit", "drift_1_fixed"), "extended13"), (DRIFT, ("extended", 14), "extended"),
        (DRIFT, None, "nc"), (DRIFT, ("extended", 15), "extended"), (DRIFT, ("extended", 16), "extended")]
NAMES = {"step_1": ("Ridge regression", "cost given work; top-5 nodes"), "step_2": ("Ridge regression", "cost given work; max node"),
         "step_3": ("Peer comparison", "shrunk regression on peer median, narrow"), "step_4": ("Mahalanobis distance", "per node, Ledoit-Wolf"),
         "step_5": ("Peer comparison", "series minus peer median, narrow"), "correlation_1": ("Topic-graph relations", "flow and in-node pairs, moving level"),
         "correlation_2": ("Learned column pairs", "recent-past residual, tail evidence"), 7: ("Gradient-boosted trees", "supervised, rows of (node, window)"),
         "correlation_4": ("Autoencoder", "dense, fitted on the reference of the run"), "correlation_5": ("PCA", "whole-window vector, SPE and Hotelling T2"),
         "drift_1": ("Time to exhaustion", "Theil-Sen extrapolation, machine CPU and memory"), "drift_1_fixed": ("\\emph{fixed thresholds}", ""),
         14: ("Gradient-boosted trees", "supervised, rows of (node, window)"), None: ("Masked autoencoder\\,\\mdnamefree", "two-phase scheme in its latent space"),
         15: ("Robust z-score", "machine CPU and free memory (margin)"), 16: ("Theil-Sen slope", "30 windows, CPU")}
HEAD = r"""\begin{tabularx}{\textwidth}{@{}c l >{\raggedright\arraybackslash}X r r r c c c c@{}}
\toprule
 & & & \multicolumn{2}{c}{At one false per hour} & \multicolumn{2}{c}{Area} & & & \\
\cmidrule(lr){4-5}\cmidrule(lr){6-7}
 & Model & Config & Detected & False per h & Harmonic & T / P / S & AUF1@$k$ & AUP@$k$ & AUR@$k$ \\
\midrule
"""


# ------------------------------------------------------------------ number formats of the paper
def r0(x) -> int:
    return int(math.floor(float(x) + 0.5))


def mk(x) -> str:
    if x != x:
        return "--"
    return "0$^{\\ast}$" if x < 0 else str(r0(x))


def count_text(x) -> str:
    return str(int(x)) if abs(x - round(x)) < 1e-9 else f"{x:g}"


def num(x) -> str:
    x = float(x)
    return "%d" % round(x) if abs(x - round(x)) < 1e-9 else ("%.2f" % x).rstrip("0").rstrip(".")


def as_bool(s: pd.Series) -> pd.Series:
    return H.as_bool(s)


# ------------------------------------------------------------------ stage 1: the tables of the units
def tables(units: list, group_of: dict, out: Path, resamples: int = H.RESAMPLES, seed: int = H.SEED) -> dict:
    """Writes rows.csv, per_machine.csv (six significant digits), comparisons.csv and boots.json under out."""
    T, PM, CF, boots, problems = H.tables(units, group_of, resamples, seed)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    T.drop(columns=["delay_median_s", "delay_caught"]).to_csv(out / "rows.csv", index=False)
    PM.to_csv(out / "per_machine.csv", index=False, float_format="%.6g")
    CF.to_csv(out / "comparisons.csv", index=False)
    (out / "boots.json").write_text(json.dumps(dict(boots=boots, problems=problems), indent=1) + "\n")
    return dict(boots=boots, problems=problems)


# ------------------------------------------------------------------ stage 2: the table on the union
class Inputs:
    """The files of compose(), read once. rows, per_machine, comparisons, boots: the tables stage; k_units: measures at k
    of the units (id, group S/D/U, machine, AUF1_node, AUP_node, AUR_node); extended_catches: entry_number, group,
    machine, faults, right_<point> (catches with the culprit criterion); extended_false: entry_number, group, machine,
    repetition, point, episodes, hours; k_extended: measures at k of the extended entries by group S and D
    (entry_number, group, machine, AUF1_node, ...) and k_extended_union the same on the union (group U)."""

    def __init__(self, folder: Path, tables_folder: Path | None = None):
        f = Path(folder)
        t = Path(tables_folder) if tables_folder is not None else f / "tables"
        self.rows = pd.read_csv(t / "rows.csv")
        self.per_machine = pd.read_csv(t / "per_machine.csv")
        self.comparisons = pd.read_csv(t / "comparisons.csv")
        self.boots = json.loads((t / "boots.json").read_text())["boots"]
        self.k_units = pd.read_csv(f / "k_units.csv")
        self.extended_catches = pd.read_csv(f / "extended_catches.csv")
        self.extended_false = pd.read_csv(f / "extended_false.csv")
        self.k_extended = pd.read_csv(f / "k_extended.csv")
        ku = f / "k_extended_union.csv"
        self.k_extended_union = pd.read_csv(ku) if ku.is_file() else None


def unit_cells(I: Inputs, uid: str, g: str):
    """The numbers of a unit in group g (S, D or U) for the table."""
    t = I.rows[(I.rows.id == uid) & (I.rows.group == GROUP_OF_TABLE[g])]
    if not len(t):
        return None
    t = t.iloc[0]
    k = I.k_units[(I.k_units.id == uid) & (I.k_units.group == g) & (I.k_units.machine == MEAN)]
    with_boots = [m for m in MACHINES if I.boots[f"{GROUP_OF_TABLE[g]}_{m}"] > 0]
    every = all(t[f"area_{m}"] == t[f"area_{m}"] for m in with_boots)        # "--" if a machine with boots has no fault
    return dict(right=t.right_p1, faults=t.faults, false=t.false_p1, hours=t.clean_hours, area=t.area_machines_with_faults,
                area_every=t.area_machines_with_faults if every else math.nan, areas={m: t[f"area_{m}"] for m in MACHINES},
                AUF1=k.AUF1_node.iloc[0] if len(k) else math.nan, AUP=k.AUP_node.iloc[0] if len(k) else math.nan,
                AUR=k.AUR_node.iloc[0] if len(k) else math.nan, source=f"tables ({uid}, {g})")


def extended_cells(I: Inputs, v: int, g: str):
    """An entry of the extended opening: catches and false episodes of the groups added point by point per machine."""
    e = I.extended_catches[(I.extended_catches.entry_number == v) & I.extended_catches.group.isin(GROUPS_OF[g])]
    c = I.extended_false[(I.extended_false.entry_number == v) & I.extended_false.group.isin(GROUPS_OF[g])]
    areas, right, faults, false, hours = {}, 0.0, 0.0, 0.0, 0.0
    for m in MACHINES:
        cm = c[c.machine == m]
        if not len(cm):
            areas[m] = math.nan
            continue
        if cm.duplicated(["group", "repetition", "point"]).any():
            raise ValueError(f"entry {v}, {g}, {m}: a count is written twice")
        em = e[e.machine == m]
        fm = float(em.faults.sum())
        x, q = [], []
        for p in POINTS:
            s = cm[cm.point == p].groupby("repetition")[["episodes", "hours"]].sum()
            x.append(float((s.episodes / s.hours).mean()))
            q.append(float(em[f"right_{p}"].sum()) / fm if fm else 0.0)
        s1 = cm[cm.point == "p1"].groupby("repetition")[["episodes", "hours"]].sum()
        false += float(s1.episodes.mean())
        hours += float(s1.hours.mean())
        right += float(em.right_p1.sum())
        faults += fm
        areas[m] = 100 * float(log_area(np.asarray(x, float), np.asarray(q, float))) if fm else math.nan
    have = [a for a in areas.values() if a == a]
    every = all(a == a for m, a in areas.items() if (c.machine == m).any())
    h = float(harmonic_rows(np.array([have]))[0]) if have else math.nan
    k = I.k_extended[(I.k_extended.entry_number == v) & (I.k_extended.group == g) & (I.k_extended.machine == MEAN)] if g != "U" else I.k_extended.iloc[0:0]
    return dict(right=right, faults=faults, false=false, hours=hours, area=h, area_every=h if (have and every) else math.nan, areas=areas,
                AUF1=float(k.AUF1_node.iloc[0]) if len(k) else math.nan, AUP=float(k.AUP_node.iloc[0]) if len(k) else math.nan,
                AUR=float(k.AUR_node.iloc[0]) if len(k) else math.nan, source=f"extended opening, entry {v}, {g}")


def extended_k(I: Inputs, v: int, g: str) -> tuple:
    K = I.k_extended_union if g == "U" else I.k_extended
    k = K[(K.entry_number == v) & (K.group == g) & (K.machine == MEAN)]
    return tuple(float(k[q].iloc[0]) for q in ("AUF1_node", "AUP_node", "AUR_node"))


def cells_of(I: Inputs, source, g: str):
    return unit_cells(I, source[1], g) if source[0] == "unit" else extended_cells(I, source[1], g)


def cells(I: Inputs, d, k_mode: str, g: str, source, harmonic_over_every: bool) -> list[str]:
    """Detected, False per h, Harmonic, T / P / S, AUF1@k, AUP@k, AUR@k."""
    if d is None or d["faults"] == 0:
        det, harm, tps, ks = "--", "--", "-- / -- / --", ["--"] * 3
    else:
        det = f"{count_text(d['right'])}/{count_text(d['faults'])}"
        a = d["area_every"] if harmonic_over_every else d["area"]
        harm = "--" if a != a else mk(a)
        tps = " / ".join("--" if d["areas"][m] != d["areas"][m] else str(r0(d["areas"][m])) for m in MACHINES)
        if k_mode == "na":
            ks = ["n.a."] * 3
        elif k_mode in ("extended", "extended13"):
            v = source[1] if k_mode == "extended" else 13
            ks = [mk(x) for x in extended_k(I, v, g)] if (g != "U" or I.k_extended_union is not None) else ["n.c."] * 3
        else:
            ks = [mk(d["AUF1"]), mk(d["AUP"]), mk(d["AUR"])]
    return [det, f"{d['false'] / d['hours']:.2f}", harm, tps] + ks


def table_union(I: Inputs) -> tuple[str, pd.DataFrame]:
    """The table of the held-out sessions as one set and its data."""
    lines, data = [], []
    for cl in (STEP, CORRELATION, DRIFT):
        block = [r for r in ROWS if r[0] == cl]
        if lines:
            lines.append("\\midrule")
        for i, (_c, source, k_mode) in enumerate(block):
            model, config = NAMES[source[1] if source else None]
            first = CLASS_MARK[cl] if i == 0 else ""
            if i and k_mode != "extended13":
                lines.append("\\addlinespace[1.5pt]")
            if source is None:
                lines.append(f"{first} & {model} & {config} & \\multicolumn{{7}}{{l}}{{not computed}} \\\\")
                data.append(dict(fault_class=cl, model=model, config=config, detected="not computed"))
                continue
            d = cells_of(I, source, "U")
            c = cells(I, d, k_mode, "U", source, harmonic_over_every=False)
            lines.append(" & ".join([first, model, config] + c) + " \\\\")
            data.append(dict(fault_class=cl, model=model, config=config, right=d["right"], faults=d["faults"], false_p1=d["false"],
                             clean_hours=d["hours"], false_per_hour=d["false"] / d["hours"], area_harmonic=d["area"],
                             **{f"area_{m}": d["areas"][m] for m in MACHINES}, AUF1=d["AUF1"], AUP=d["AUP"], AUR=d["AUR"],
                             k=k_mode, cells=" | ".join(c), source=d["source"]))
        uid = SIMPLE[cl]
        d = unit_cells(I, uid, "U")
        c = cells(I, d, "unit", "U", ("unit", uid), harmonic_over_every=False)
        lines.append("\\addlinespace[1.5pt]")
        lines.append(" & ".join(["\\cmpsimple", "Mahalanobis distance", "per node, plain covariance"] + c) + " \\\\")
        data.append(dict(fault_class=cl, model="Mahalanobis distance (simple)", config="per node, plain covariance", right=d["right"],
                         faults=d["faults"], false_p1=d["false"], clean_hours=d["hours"], false_per_hour=d["false"] / d["hours"],
                         area_harmonic=d["area"], **{f"area_{m}": d["areas"][m] for m in MACHINES}, AUF1=d["AUF1"], AUP=d["AUP"],
                         AUR=d["AUR"], k="unit", cells=" | ".join(c), source=d["source"]))
    return HEAD + "\n".join(lines) + "\n\\bottomrule\n\\end{tabularx}\n", pd.DataFrame(data)


# ------------------------------------------------------------------ the macros of the union
def _cp(x, n):
    x, n = float(x), float(n)
    return (0.0 if x <= 0 else float(stats.beta.ppf(0.025, x, n - x + 1))), (1.0 if x >= n else float(stats.beta.ppf(0.975, x + 1, n - x)))


def _gw(e, hours):
    e, hours = float(e), float(hours)
    return (0.0 if e <= 0 else float(stats.chi2.ppf(0.025, 2 * e)) / (2 * hours)), float(stats.chi2.ppf(0.975, 2 * e + 2)) / (2 * hours)


def macros(I: Inputs, table_data: pd.DataFrame, first_step: pd.DataFrame, drift: pd.DataFrame, lead: pd.DataFrame) -> list[tuple]:
    """(name, value, meaning) of the \\hpu macros. first_step: the per-recording judgement of the first Step entry with
    its shortlist procedure (gate and scale, warning counted only when wrong); drift: the per-recording judgement of the
    first slow drift entry with betting (columns machine, repetition, episodes_p6, clean_hours); lead: the lead of the
    saturations of that entry (procedure, point, machine, saturations, warned_10min, median_lead_min)."""
    out = []

    def put(name, value, meaning):
        if name in {o[0] for o in out}:
            raise ValueError(f"{name} written twice")
        out.append((name, str(value), meaning))

    def t(uid):
        return I.rows[(I.rows.id == uid) & (I.rows.group == "union")].iloc[0]

    def pm(uid, m):
        x = I.per_machine[(I.per_machine.id == uid) & (I.per_machine.group == "union") & (I.per_machine.machine == m)]
        return x.iloc[0] if len(x) else None

    def area(x):
        return r0(x)
    # Step, first entry
    a = t("step_1")
    ev = first_step[as_bool(first_step.event)]
    strict_right, strict_false = float(as_bool(ev.right_node_p1over6).sum()), float(first_step.episodes_p1over6.sum())
    lo, _hi = _cp(a.right_p1, a.faults)
    glo, ghi = _gw(a.false_p1, a.clean_hours)
    put("hpuStepFaults", int(a.faults), "step faults on the held-out sessions")
    put("hpuStepCaughtOneLow", area(100 * lo), "lower end of the 95% Clopper-Pearson interval of the share of step faults caught by the first entry at one false episode per hour, percent")
    put("hpuStepCaughtStrict", num(strict_right), "step faults caught with the culprit criterion by the first entry at the strictest threshold")
    put("hpuStepFalseStrict", num(strict_false), "false episodes of the first step entry at the strictest threshold")
    put("hpuStepHours", "%.1f" % a.clean_hours, "clean hours judged for the first step entry")
    put("hpuStepFalseOne", num(a.false_p1), "false episodes of the first step entry at one false episode per hour")
    put("hpuStepFalseRateLow", "%.1f" % glo, "lower end of the 95% Garwood interval of its false episodes per hour")
    put("hpuStepFalseRateHigh", "%.1f" % ghi, "upper end of the same interval")
    put("hpuStepOne", area(a.area_machines_with_faults), "area (harmonic mean over the three machines) of the first step entry")
    for m in MACHINES:
        put(f"hpuStepOne{MACHINE_WORD[m]}", area(pm("step_1", m).area), f"area of the first step entry on {m}")
    five = [t(f"step_{i}").area_machines_with_faults for i in range(1, 6)]
    fixed = [t(f"step_{i}_fixed" if i != 4 else "step_4").area_machines_with_faults for i in range(1, 6)]
    put("hpuStepFive", "%.1f" % (sum(five) / 5), "mean area of the five step entries with the procedure of the shortlist")
    put("hpuStepFiveFixed", "%.1f" % (sum(fixed) / 5), "the same mean with fixed thresholds for all five")
    nc = [t(f"step_{i}_not_counted").area_machines_with_faults for i in (1, 2)]
    if area(nc[0]) != area(nc[1]):
        raise ValueError("the first two step entries with the warning never counted have different areas")
    put("hpuStepOneNotCounted", area(nc[0]), "area of the first two step entries with the method and the warning never counted")
    for i, word in ((2, "Two"), (5, "Five")):
        x = t(f"step_{i}")
        put(f"hpuStep{word}FalseRate", "%.2f" % (x.false_p1 / x.clean_hours), f"false episodes per hour of step entry {i} at the threshold for one")
    rates = {i: t(f"step_{i}").false_p1 / t(f"step_{i}").clean_hours for i in range(1, 6)}
    if max(rates, key=rates.get) != 2 or min(rates, key=rates.get) != 5:
        raise ValueError(f"the highest and lowest false rates are not entries 2 and 5: {rates}")
    s = t("simple_step")
    put("hpuRowStepSimpleArea", area(s.area_machines_with_faults), "area of the simple step detector")
    put("hpuRowStepSimpleCaught", num(s.right_p1), "step faults caught with the culprit criterion by the simple detector")
    for v, word in (("step_1", ""), ("step_2", "Two")):
        c = I.comparisons[(I.comparisons.entry == v) & (I.comparisons.row == "simple_step") & (I.comparisons.group == "union")].iloc[0]
        put(f"hpuStepTopVsSimple{word}", "%.1f" % c.difference, f"area of {v} minus the simple detector, held-out sessions as one set")
        put(f"hpuStepTopVsSimple{word}Lo", "%.1f" % c.ci_2_5, "lower end of the 95% interval of the difference (boots resampled)")
        put(f"hpuStepTopVsSimple{word}Hi", "%.1f" % c.ci_97_5, "upper end of the same interval")
        put(f"hpuStepTopVsSimple{word}Above", "%.1f" % (100 * c.share_entry_above), "share of the resamples with the entry above the simple detector, percent")
    # Broken Correlation
    a = t("correlation_1")
    put("hpuCorrOneCaught", f"{num(a.right_p1)} of {int(a.faults)}", "broken correlation faults caught with the culprit criterion by the topic-graph relations")
    for m in MACHINES:
        x = pm("correlation_1", m)
        put(f"hpuCorrOne{MACHINE_WORD[m]}", f"{num(x.right_p1)} of {int(x.faults)} at {x.false_per_hour_p1:.2f}", f"topic-graph relations on {m}: caught, faults and false episodes per hour")
    put("hpuCorrOne", "%.1f" % a.area_machines_with_faults, "area of the topic-graph relations")
    b = t("correlation_2")
    put("hpuCorrTwoCaught", f"{num(b.right_p1)} of {int(b.faults)}", "broken correlation faults caught by the learned column pairs")
    x = pm("correlation_2", "tiago_pro")
    put("hpuCorrTwoPro", f"{num(x.right_p1)} of {int(x.faults)}", "learned column pairs on the TIAGo Pro: caught of faults")
    ae, pca = t("correlation_4"), t("correlation_5")
    put("hpuCorrFiveCaught", f"{num(max(ae.right_p1, pca.right_p1))} of {int(pca.faults)}", "the most faults caught by the other two entries (autoencoder, PCA on the whole-window vector)")
    put("hpuCorrFourCaught", num(ae.right_p1), "broken correlation faults caught by the autoencoder")
    r = t("simple_correlation")
    put("hpuRowCorrSimpleCaught", num(r.right_p1), "broken correlation faults caught by the simple detector")
    put("hpuCorrFaults", int(r.faults), "broken correlation faults on the held-out sessions")
    for v, word in (("correlation_1", "One"), ("correlation_2", "Two")):
        c = I.comparisons[(I.comparisons.entry == v) & (I.comparisons.row == "simple_correlation") & (I.comparisons.group == "union")].iloc[0]
        put(f"hpuCorr{word}VsSimple", "%.1f" % c.difference, f"area of {v} minus the simple detector")
        put(f"hpuCorr{word}VsSimpleLo", "%.1f" % c.ci_2_5, "lower end of the 95% interval of the difference")
        put(f"hpuCorr{word}VsSimpleHi", "%.1f" % c.ci_97_5, "upper end of the same interval")
        put(f"hpuCorr{word}VsSimpleAbove", "%.1f" % (100 * c.share_entry_above), "share of the resamples with the entry above, percent")
    tr = table_data[(table_data.fault_class == CORRELATION) & (table_data.model == "Gradient-boosted trees")].iloc[0]
    put("hpuCorrThreeCaught", f"{num(tr.right)} of {int(tr.faults)}", "broken correlation faults caught by the trees")
    # Slow Drift
    d = t("drift_1")
    if t("drift_1_fixed").faults != t("drift_1").faults:
        raise ValueError("the slow drift entry has different faults with the two procedures")
    put("hpuDriftFaults", int(d.faults), "saturations on the held-out sessions")
    put("hpuDriftCaughtOne", num(d.right_p1), "saturations caught by the time to exhaustion with betting")
    put("hpuDriftFalseOne", num(d.false_p1), "false episodes of the time to exhaustion with betting at one (mean over the repetitions)")
    put("hpuDriftHours", "%.1f" % d.clean_hours, "clean hours judged for the first slow drift entry")
    put("hpuDriftOne", area(d.area_machines_with_faults), "area of the time to exhaustion with betting")
    put("hpuDriftOneAlt", area(t("drift_1_fixed").area_machines_with_faults), "the same area with fixed thresholds")
    for uid, word in (("drift_1", "Bet"), ("drift_1_fixed", "Fixed")):
        put(f"hpuDriftOne{word}FalsePro", num(pm(uid, "tiago_pro").false_p1), f"false episodes on the TIAGo Pro, time to exhaustion, {word.lower()}")
    for model, word in (("Gradient-boosted trees", "Two"), ("Robust z-score", "Four"), ("Theil-Sen slope", "Five")):
        x = table_data[(table_data.fault_class == DRIFT) & (table_data.model == model)].iloc[0]
        put(f"hpuDrift{word}", r0(x.area_harmonic), f"area of the slow drift entry {model}")
    put("hpuRowDriftSimpleArea", area(t("simple_drift").area_machines_with_faults), "area of the simple slow drift detector")
    h = lead[(lead.procedure == "betting") & (lead.point == "p1")].set_index("machine")
    for m in MACHINES:
        if int(h.loc[m, "saturations"]) != int(pm("drift_1", m).faults):
            raise ValueError(f"{m}: the saturations of the lead are not the faults of the table")
    put("hpuDriftLeadBetTen", num(h.warned_10min.sum()), "saturations warned at least ten minutes before the near saturation by betting")
    put("hpuDriftLeadBetSat", num(h.saturations.sum()), "saturations on the held-out sessions (same source)")
    for m in MACHINES:
        put(f"hpuDriftLeadBetMed{MACHINE_WORD[m]}", "%.1f" % h.loc[m, "median_lead_min"], f"median lead in minutes on {m}, betting")
    put("hpuDriftBetCaught", num(d.right_p1), "saturations warned with the right process (equal to hpuDriftCaughtOne)")
    put("hpuDriftBetRateOne", "%.2f" % (d.false_p1 / d.clean_hours), "false episodes per hour of betting at the threshold for one")
    gp = drift[drift.machine == "tiago_pro"]
    six = float(gp.groupby("repetition").apply(lambda q: q.episodes_p6.sum() / q.clean_hours.sum(), include_groups=False).mean())
    put("hpuDriftBetProSix", "%.2f" % six, "false episodes per hour of betting on the TIAGo Pro at the threshold for six")
    return out


def sessions(boots: dict) -> list[tuple]:
    """The held-out sessions (boots) per machine and in all: the row Held-out sessions of the table of the dataset."""
    out = [(f"hpuSessions{MACHINE_WORD[m]}", str(boots[f"union_{m}"]), f"held-out sessions of {m}") for m in ("tiago_pro", "tiago", "simulation")]
    out.append(("hpuSessions", str(sum(boots[f"union_{m}"] for m in MACHINES)), "held-out sessions on the three machines"))
    return out


def per_machine_faults(I: Inputs, uid: str, m: str) -> list[tuple]:
    x = I.per_machine[(I.per_machine.id == uid) & (I.per_machine.group == "union") & (I.per_machine.machine == m)].iloc[0]
    return [(f"hpuFaultsCorr{MACHINE_WORD[m]}", "%d" % round(x.faults), f"broken correlation faults on {m}")]


# ------------------------------------------------------------------ which node and the first-node criterion on the closed boots
def which_node_row(catches: pd.DataFrame, faults: float) -> dict:
    """The held-out row of the table of which node for the first entry of a class: catches at one false episode per
    hour (one repetition), with the culprit process first and with the injected node first, split by a target alone in
    its process or sharing it. catches: the catches row by row (point, caught, culprit_rank, injected_node_rank,
    nodes_in_process)."""
    q = catches[(catches.point == "p1") & as_bool(catches.caught)]
    k1 = q.culprit_rank == 1.0
    first = q.injected_node_rank == 1.0
    shared = q.nodes_in_process > 1
    return dict(Faults=num(faults), Caught=num(int(k1.sum())), First=num(int(first.sum())), AloneCaught=num(int((k1 & ~shared).sum())),
                AloneFirst=num(int((first & ~shared).sum())), SharedCaught=num(int((k1 & shared).sum())), SharedFirst=num(int((first & shared).sum())))


def first_node_counts(catches: pd.DataFrame) -> pd.DataFrame:
    """Per set (S, D, both) and point, over all machines: faults caught with the culprit within five (the launch
    criterion), caught with any node, with the culprit process first, with the injected node first and caught with the
    culprit within five and the injected node first (means over the repetitions); the chance values next to them."""
    P = catches.copy()
    for c in ("caught", "right_within_five", "injected_node_first"):
        P[c] = as_bool(P[c])
    nrep = P.repetition.nunique()
    P["k1_process"] = P.caught & P.right_within_five & (pd.to_numeric(P.culprit_rank) <= 1)
    P["k1_node"] = P.caught & P.right_within_five & P.injected_node_first
    n, q = pd.to_numeric(P.live_nodes), pd.to_numeric(P.live_culprits)
    P["random_k1_process"] = np.where(n > 0, q / n.where(n > 0, 1), 0.0)
    P.loc[~P.caught, ["random_within_five", "random_node_first", "random_k1_process"]] = 0.0
    rows = []
    for g in ("S", "D", "both"):
        Pg = P if g == "both" else P[P.group == g]
        for p in POINTS:
            Q = Pg[Pg.point == p]
            rows.append(dict(set=g, point=p, caught=Q.right_within_five.sum() / nrep, caught_any_node=Q.caught.sum() / nrep,
                             k1_process=Q.k1_process.sum() / nrep, k1_node=Q.k1_node.sum() / nrep,
                             random_caught=Q.random_within_five.sum() / nrep, random_k1_process=Q.random_k1_process.sum() / nrep,
                             random_k1_node=Q.random_node_first.sum() / nrep))
    return pd.DataFrame(rows)


def node_macros(catches_step: pd.DataFrame, catches_corr: pd.DataFrame, I: Inputs) -> list[tuple]:
    """\\wn*Closed* (the held-out row of the table of which node) and \\kpf*ClosedCaught (faults caught with the culprit
    process first, both groups, one false episode per hour)."""
    out = []
    for word, cat, uid in (("Step", catches_step, "step_1"), ("Corr", catches_corr, "correlation_1")):
        f = I.rows[(I.rows.id == uid) & (I.rows.group == "union")].iloc[0].faults
        for k, v in which_node_row(cat, f).items():
            out.append((f"wn{word}Closed{k}", v, f"which node, held-out sessions, first entry of {word}: {k}"))
        c = first_node_counts(cat)
        out.append((f"kpf{word}ClosedCaught", num(c[(c.set == "both") & (c.point == "p1")].k1_process.iloc[0]),
                    f"faults caught with the culprit process first, held-out sessions, first entry of {word}"))
    return out


# ------------------------------------------------------------------ which node on the road: the catches of a first entry
# the columns of the catches row by row that node_macros and first_node_counts read, from those of which_node.catches
CATCH_COLUMNS = {"caught": "caught", "process_rank": "culprit_rank", "node_rank": "injected_node_rank",
                 "injected_node_first": "injected_node_first", "move_group_process_nodes": "nodes_in_process",
                 "alive_nodes": "live_nodes", "process_alive": "live_culprits", "injected_node_first_random_node": "random_node_first"}
LAUNCH_LIMIT = 5         # the culprit within five of the launch criterion, next to the criterion of the paper


def road_views(doc: dict) -> dict:
    """A bench file of the road as which_node.catches reads it: every recording appears once, in the repetition of its key
    ((seed, run) keys, as for a random check) or in repetition 0."""
    views, reps = {}, set()
    for key, rec in doc["recordings"].items():
        rep = int(key[0]) if isinstance(key, tuple) else 0
        views.setdefault((rep, 0), {"judged": [], "training": []})["judged"].append(key)
        reps.add(rep)
    meta = dict(doc.get("meta") or {})
    meta.setdefault("attribution", "node")
    return dict(doc, views=views, repetitions=sorted(reps), meta=meta)


def _no_session(run, machine) -> pd.DataFrame:
    from ros2_anomaly.reproduce import which_node as WN
    return pd.DataFrame(columns=list(WN.SESSION_COLUMNS))


def road_catches(row: str, judgement: pd.DataFrame, road_doc: dict, truth: dict, limit: int | None = None) -> tuple[pd.DataFrame, dict]:
    """The protocol of which node (reproduce/which_node.catches) on the judgement of a first entry on the road, without
    the session rows of the held-out runs: the processor control is not computed. Returns the catches row by row in the
    columns of node_macros (point, repetition, group, machine, run, caught, culprit_rank, injected_node_rank,
    nodes_in_process, right_within_five, injected_node_first, live_nodes, live_culprits, random_within_five,
    random_node_first) and the check of the recomputed rank against the judgement (limit: the culprit rank limit of the
    judgement, configs/alarms/culprit_rank.yaml by default)."""
    from ros2_anomaly.evaluation.attribution import chance_expectation
    from ros2_anomaly.reproduce import which_node as WN
    C = WN.catches(WN.ROW[row], judgement, road_views(road_doc), truth, _no_session, limit)
    P = C.catches.copy()
    for c in CATCH_COLUMNS:
        if c not in P.columns:
            P[c] = np.nan
    caught = P.caught.astype(bool)
    rank = pd.to_numeric(P.process_rank)
    P["right_within_five"] = caught & rank.notna() & (rank <= LAUNCH_LIMIT)
    n, q = pd.to_numeric(P.alive_nodes), pd.to_numeric(P.process_alive)
    P["random_within_five"] = [chance_expectation(int(a), int(b), LAUNCH_LIMIT) if (c and a == a and b == b) else np.nan
                               for c, a, b in zip(caught, n, q)]
    group = {(int(r), str(u)): g for r, u, g in zip(judgement.repetition, judgement.run, judgement["group"])} if "group" in judgement else {}
    P["group"] = [group.get((int(r), str(u))) for r, u in zip(P.repetition, P.run)]
    P = P.rename(columns=CATCH_COLUMNS)
    keep = ["row", "repetition", "group", "machine", "run", "run_type", "target", "point", "caught", "right_node", "right_within_five",
            "culprit_rank", "injected_node_rank", "injected_node_first", "nodes_in_process", "live_nodes", "live_culprits",
            "random_within_five", "random_node_first"]
    return P[[c for c in keep if c in P.columns]], C.check


def select_judgement(path: Path, entry: str, procedure: str | None = None, reading: str | None = None) -> pd.DataFrame:
    """The rows of one entry of a judgement of the road (reproduce/test_boots.py), with its procedure and reading of the
    warning when the file holds several."""
    from ros2_anomaly.reproduce import which_node as WN
    R = pd.read_csv(path, dtype={"entry": str, "machine": str}, float_precision="round_trip", low_memory=False)
    R = R.rename(columns={"method": "procedure"})
    R = R[R.entry.astype(str) == entry]
    if procedure is not None:
        R = R[R.procedure.astype(str) == procedure]
    if reading is not None:
        R = R[R.reading.astype(str) == reading]
    if not len(R):
        raise ValueError(f"{path}: no rows of {entry} {procedure} {reading}")
    if R.duplicated(["repetition", "run"]).any():
        raise ValueError(f"{path}: {entry} {procedure} {reading} judges a run twice")
    from io import StringIO
    buf = StringIO()
    R.to_csv(buf, index=False)
    buf.seek(0)
    return WN.read_judgement(buf)


# ------------------------------------------------------------------ measures at k of a unit on the road
K_TRANSFORMS = ("S", "K23", "K36")
K_STRETCH_ROWS, K_WINDOW_SECONDS = 12, 10.0
K_KINDS = ("node", "order")


def road_k_objects(doc: dict, fault_class: str) -> list[dict]:
    """The objects of the lists of the measures at k of every recording of a bench file of the road, for every decision
    score (S, K23, K36 of the rebased score): a negative for every stretch of ceil(12 / stride) clean windows before the
    fault (its largest decision score), and for a recording with a fault of the class (not long clean) a positive, the
    largest decision score over the ceil(12 / stride) windows from the first one at least half inside the fault. The
    group of a recording is the group of its run on the road."""
    from ros2_anomaly.evaluation import persistence as PE
    out = []
    groups = doc.get("groups") or {}
    for key, d in doc["recordings"].items():
        rep, run = (int(key[0]), str(key[1])) if isinstance(key, tuple) else (0, str(key))
        if str(d.get("role", "judged")) != "judged":
            raise ValueError(f"{run}: a recording of the road that is not judged")
        stride = int(d["stride"])
        nr = int(np.ceil(K_STRETCH_ROWS / stride))
        w = np.asarray(d["window"], int)
        o = np.argsort(w, kind="stable")
        w, sc = w[o], np.asarray(d["score_rebased"], float)[o]
        t0, t1 = (w - stride + 1) * K_WINDOW_SECONDS, (w + 1) * K_WINDOW_SECONDS
        if not (np.allclose(t0, np.asarray(d["t0"], float)[o]) and np.allclose(t1, np.asarray(d["t1"], float)[o])):
            raise ValueError(f"rows of {run} without their times")
        long_clean = bool(d["long_clean"])
        if long_clean:
            clean, cover = np.ones(len(w), bool), np.zeros(len(w))
        else:
            a, b = float(d["start_s"]), float(d["end_s"])
            cover = np.clip(np.minimum(t1, b) - np.maximum(t0, a), 0, None) / (t1 - t0)
            clean = (cover == 0) & (t1 <= a)
        T = PE.decision_scores(sc)
        ip = np.flatnonzero(clean)
        nb = len(ip) // nr
        neg = {tr: (T[tr][ip[:nb * nr]].reshape(nb, nr).max(1) if nb else np.zeros(0)) for tr in K_TRANSFORMS}
        pos = None
        if not long_clean and str(d["fault_class"]) == fault_class:
            gu = np.flatnonzero(cover >= 0.5)
            pp = (w >= w[gu[0]]) & (w <= w[gu[0]] + (nr - 1) * stride) if len(gu) else np.zeros(len(w), bool)
            pos = {tr: (float(T[tr][pp].max()) if pp.any() else -np.inf) for tr in K_TRANSFORMS}
        if run not in groups:
            raise ValueError(f"{run}: no group on the road")
        out.append(dict(repetition=rep, run=run, group=str(groups[run]), fold=int(d["fold"]),
                        machine=str(d["machine"]), neg=neg, pos=pos))
    return out


def _k_list(objects: list, right: dict, transform: str):
    sc, ep, tp = [], [], []
    for o in objects:
        n_ = o["neg"][transform]
        sc.append(np.r_[n_])
        ep.append(np.zeros(len(n_), int))
        tp.append(np.zeros(len(n_), int))
        if o["pos"] is not None:
            sc.append(np.r_[o["pos"][transform]])
            ep.append(np.r_[1])
            tp.append(np.r_[int(o["run"] in right.get(o["repetition"], ()))])
    sc = np.concatenate(sc) if sc else np.zeros(0)
    sc = np.where(sc == -np.inf, -1e300, np.where(sc == np.inf, 1e300, sc))
    return sc, (np.concatenate(ep) if ep else np.zeros(0, int)), (np.concatenate(tp) if tp else np.zeros(0, int))


def k_per_machine(objects: list, right: dict, transform: str) -> dict:
    """Per machine (in the order of the machines): the mean over the repetitions of the three measures corrected for
    chance with the culprit condition (node) and with the order only, and the mean counts of positives, positives with
    the right node and negatives."""
    from ros2_anomaly.evaluation.measures_at_k import corrected_for_chance
    out = {}
    for m in [x for x in MACHINES if x in {o["machine"] for o in objects}]:
        vn, vo, cnt = [], [], []
        for rp in sorted({o["repetition"] for o in objects if o["machine"] == m}):
            sc, pos, tp = _k_list([o for o in objects if o["machine"] == m and o["repetition"] == rp], right, transform)
            vn.append(corrected_for_chance(sc, pos, tp, scale="percent"))
            vo.append(corrected_for_chance(sc, pos, pos, scale="percent"))
            cnt.append((int(pos.sum()), int(tp.sum()), int((pos == 0).sum())))
        r = {f"{n}_node": float(np.mean([d[n] for d in vn])) for n in ("AUF1", "AUP", "AUR")}
        r.update({f"{n}_order": float(np.mean([d[n] for d in vo])) for n in ("AUF1", "AUP", "AUR")})
        r.update(positives=float(np.mean([c[0] for c in cnt])), positives_right_node=float(np.mean([c[1] for c in cnt])),
                 negatives=float(np.mean([c[2] for c in cnt])), repetitions=len(cnt))
        out[m] = r
    return out


def k_mean_over_machines(pm: dict) -> dict:
    """The mean over the machines where the measure exists; the counts summed."""
    r = {}
    for n in ("AUF1_node", "AUP_node", "AUR_node", "AUF1_order", "AUP_order", "AUR_order"):
        v = [x[n] for x in pm.values() if x[n] == x[n]]
        r[n] = float(np.mean(v)) if v else np.nan
    r["machines_with_measure"] = int(sum(x["AUF1_node"] == x["AUF1_node"] for x in pm.values()))
    for n in ("positives", "positives_right_node", "negatives"):
        r[n] = float(sum(x[n] for x in pm.values()))
    return r


def k_transform(rule: str, objects: list, right: dict) -> str:
    """The decision score of a unit: the one of its rule (S, K23, K36), or for another rule (CU) the one with the largest
    raw AUF1@k on the union (per machine the mean over the repetitions, then the mean over the machines)."""
    if rule in K_TRANSFORMS:
        return rule
    from ros2_anomaly.reproduce.correlation import raw_auf1

    def union_raw(tr):
        per_machine = []
        for m in sorted({o["machine"] for o in objects}, key=MACHINES.index):
            vg = []
            for rp in sorted({o["repetition"] for o in objects}):
                sc, ep, tp = _k_list([o for o in objects if o["machine"] == m and o["repetition"] == rp], right, tr)
                if len(sc):
                    vg.append(raw_auf1(sc, ep, tp))
            if vg:
                per_machine.append(float(np.mean(vg)))
        return float(np.nanmean(per_machine)) if per_machine else np.nan
    raw = {tr: union_raw(tr) for tr in K_TRANSFORMS}
    return max(K_TRANSFORMS, key=lambda x: (raw[x] if raw[x] == raw[x] else -np.inf, -K_TRANSFORMS.index(x)))


def unit_k_rows(uid: str, judgement: pd.DataFrame, doc: dict, fault_class: str, rule: str) -> list[dict]:
    """The measures at k of a unit on the road for the groups S, D and the union U: per machine and the mean over the
    machines (machine «mean over machines»). The positive of a fault is true when its run is caught with the right node
    at the most severe point that catches it, in the judgement of the unit."""
    from ros2_anomaly.reproduce.correlation import caught_with_the_right_node
    J = judgement.copy()
    for c in ["event"] + [f"{a}_{p}" for p in POINTS for a in ("caught", "right_node")]:
        J[c] = as_bool(J[c])
    right = caught_with_the_right_node(J, POINTS)
    objects = road_k_objects(doc, fault_class)
    keys = {(int(a), str(b)) for a, b in zip(judgement.repetition, judgement.run)}
    if not keys <= {(o["repetition"], o["run"]) for o in objects}:
        raise ValueError(f"{uid}: runs of the judgement missing from the bench file of the road")
    objects = [o for o in objects if (o["repetition"], o["run"]) in keys]
    tr = k_transform(rule, objects, right)
    rows = []
    for g in ("S", "D", "U"):
        og = [o for o in objects if g == "U" or o["group"] == g]
        pm = k_per_machine(og, right, tr)
        for m, r in pm.items():
            rows.append(dict(id=uid, group=g, machine=m, transform=tr, **r))
        rows.append(dict(id=uid, group=g, machine=MEAN, transform=tr, **k_mean_over_machines(pm)))
    return rows


# ------------------------------------------------------------------ the inputs of the two stages from the outputs of the road
SATURATIONS = ("saturate_cpu", "saturate_mem", "saturate_cpu_shadow", "saturate_mem_shadow")
EXTENDED_ROWS = {7: CORRELATION, 14: DRIFT, 15: DRIFT, 16: DRIFT, 17: DRIFT}     # the entries of the extended opening in the tables
EXTENDED_CLASS = {CORRELATION: "Broken Correlation", DRIFT: "Slow Drift"}
EXTENDED_KEYS = ["dataset", "machine", "schema", "repetition", "point"]


def _configs() -> Path:
    return Path(__file__).resolve().parents[2] / "configs" / "alarms"


def _yaml(name: str):
    import yaml
    return yaml.safe_load((_configs() / name).read_text())


def unit_specification(road_out: Path, simple_folder: Path) -> list[dict]:
    """The units of the tables stage on the outputs of the road: every entry of the Step shortlist with the procedure
    of the shortlist (and the fixed thresholds next to it, and for the first two the warning never counted), the four
    entries of the Broken Correlation judged on the road, the adopted Slow Drift entry with the betting and with the
    fixed thresholds, and the simple detector of every class. Each unit: id, fault_class, role, file, where, plus the
    bench key and the rule of its measures at k (None where the table does not report them)."""
    from ros2_anomaly.alarms.bench import Entry
    from ros2_anomaly.reproduce import simple_rows as SR
    road_out = Path(road_out)
    step_file = str(road_out / "test_boots" / STEP / "per_recording.csv.gz")
    bc_file = str(road_out / "test_boots_bc" / CORRELATION / "per_recording.csv.gz")
    drift_file = str(road_out / "test_boots" / DRIFT / "per_recording.csv.gz")
    simple_file = str(Path(simple_folder) / "per_recording.csv.gz")
    units = []
    for x in _yaml("step_shortlist.yaml")["entries"]:
        i = int(x["number"])
        if i > 5:
            continue
        key = Entry(name=f"{i:02d}@moving24", fault_class=STEP, configuration=x["configuration"], rule=x["rule"], reference="moving24").key
        gated = x["procedure"] == "gate_and_scale"
        uid = f"step_{i}"
        variants = [(uid, x["procedure"], "only_if_wrong" if gated else "not_counted")]
        if gated:
            variants.append((uid + "_fixed", "fixed_thresholds", "not_counted"))
        if i in (1, 2):
            variants.append((uid + "_not_counted", "gate_and_scale", "not_counted"))
        for u, proc, reading in variants:
            units.append(dict(id=u, fault_class=STEP, role="entry", file=step_file, bench=key, rule=x["rule"],
                              where={"entry": f"{i:02d}@moving24", "procedure": proc, "reading": reading, "shape": None}))
    bc = [x for x in _yaml("correlation_shortlist.yaml")["entries"]]
    for pos, x in enumerate(bc, start=1):
        if pos in (1, 2, 4, 5):
            units.append(dict(id=f"correlation_{pos}", fault_class=CORRELATION, role="entry", file=bc_file,
                              bench=Entry(name="", fault_class=CORRELATION, configuration=x["configuration"], rule=x["rule"],
                                          reference=x["reference"]).key, rule=x["rule"],
                              where={"entry": f"{x['configuration']}@{x['reference']}"}))
    for u, proc in (("drift_1", "betting"), ("drift_1_fixed", "fixed_thresholds")):
        units.append(dict(id=u, fault_class=DRIFT, role="entry", file=drift_file, bench=None, rule=None, where={"procedure": proc}))
    for r in SR.ROWS:
        units.append(dict(id=r.unit, fault_class=r.fault_class, role="simple", file=simple_file, bench=r.entry.key, rule=r.rule,
                          where={"unit": r.unit}))
    return units


def _unit_table(u: dict) -> pd.DataFrame:
    return read_units({"units": [u]})[0].table


def extended_catches(per_run: dict) -> pd.DataFrame:
    """The catches of the entries of the extended opening per group, machine and point, with the culprit criterion of
    the paper (means over the repetitions): the Broken Correlation entry caught when the catch has the culprit process
    within the limit (att_proc_K1); a Slow Drift entry, on the saturations, warned ten minutes ahead (A10) and, when the
    entry does not attribute or the saturation is a shadow one, named by the shared attributor (sat_correct), otherwise
    with the culprit process within the limit. per_run: {fault class: the per-run table of its adopted round}."""
    rows = []
    for v, cl in EXTENDED_ROWS.items():
        T = per_run[cl]
        t = T[[str(v) in str(x).split() for x in T.entry_number]].copy()
        if t.fold.isna().any() or not set(t.fold.astype(str)) <= {"S", "D"}:
            raise ValueError(f"entry {v}: rows without the group S or D")
        t["group"] = t.fold.astype(str)
        if cl == DRIFT:
            ev = t[t.type.astype(str).isin(SATURATIONS)].copy()
            via = (ev.attribution.astype(str) == "not_attributed") | (ev.arm.astype(str) == "shadow")
            ev["k1"] = as_bool(ev.A10) & np.where(via, as_bool(ev.sat_correct), as_bool(ev.att_proc_K1))
        else:
            ev = t[t.fault_class.astype(str) == EXTENDED_CLASS[cl]].copy()
            ev["k1"] = as_bool(ev.catch) & as_bool(ev.att_proc_K1)
        for (g, m), e in ev.groupby(["group", "machine"]):
            nr = t[(t.group == g) & (t.machine == m)].repetition.nunique()
            r = dict(entry_number=v, group=g, machine=m)
            for p in POINTS:
                x = e[e.point == p]
                r[f"right_{p}"] = float(x.k1.sum()) / nr
                r["faults"] = len(x) / nr
            rows.append(r)
    return pd.DataFrame(rows, columns=["entry_number", "group", "machine", "faults"] + [f"right_{p}" for p in POINTS])


def launch_rules() -> dict:
    """{entry number: rule} of the launch shortlist (configs/alarms/launch_shortlist.yaml, numbered class by class)."""
    rules, n = {}, 0
    for _cl, entries in _yaml("launch_shortlist.yaml")["classes"].items():
        for x in entries:
            n += 1
            rules[n] = str(x["rule"])
    return rules


def extended_false(per_judgement: dict, per_run: dict, rules: dict | None = None) -> pd.DataFrame:
    """The false episodes and clean hours of the entries of the extended opening per group, machine, repetition and point,
    from the rows of the meter of the adopted round with the rule of the entry (a row with nothing to judge, no run and
    no clean hour, is left out). rules: {entry number: rule}, by default those of the launch shortlist."""
    rules = launch_rules() if rules is None else rules
    rows = []
    for v, cl in EXTENDED_ROWS.items():
        G, R = per_judgement[cl], per_run[cl]
        g = G[np.array([str(v) in str(x).split() for x in G.entry_number], bool) & (G.rule.astype(str) == rules[v]).to_numpy()]
        r = R[np.array([str(v) in str(x).split() for x in R.entry_number], bool) & (R.rule.astype(str) == rules[v]).to_numpy()]
        if g.duplicated(EXTENDED_KEYS).any():
            raise ValueError(f"entry {v}: a judgement written twice")
        with_runs = set(map(tuple, r[EXTENDED_KEYS].astype(str).values))
        for x in g.itertuples(index=False):
            err = getattr(x, "error", None)
            err = None if err is None or (isinstance(err, float) and math.isnan(err)) or str(err).strip() == "" else str(err)
            key = tuple(str(getattr(x, k)) for k in EXTENDED_KEYS)
            nl = float(getattr(x, "n_long_cleans")) if getattr(x, "n_long_cleans") == getattr(x, "n_long_cleans") else math.nan
            if err is None and key not in with_runs and float(x.n_run) == 0 and float(x.ore) == 0 and not nl > 0:
                continue
            rows.append(dict(entry_number=v, group=str(x.schema)[len("test_"):], machine=str(x.machine), repetition=int(x.repetition),
                             point=str(x.point), episodes=float(x.ep), hours=float(x.ore)))
    return pd.DataFrame(rows, columns=["entry_number", "group", "machine", "repetition", "point", "episodes", "hours"])


def union_inputs(road: Path, road_out: Path, simple_folder: Path, extended: dict, out: Path, k_extended: Path | None = None,
                 k_extended_union: Path | None = None) -> dict:
    """The inputs of the tables and compose stages from the outputs of the road: units.json, first_step.csv.gz,
    drift.csv.gz, lead.csv, k_units.csv, extended_catches.csv and extended_false.csv under out. road: the bench folder of
    the road; road_out: the folder with test_boots/ and test_boots_bc/; extended: {fault class: folder of the adopted
    round of the extended opening with held_out_per_run.csv and held_out_per_judgement.csv}."""
    from ros2_anomaly.alarms.bench import read_bench_file
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    units = unit_specification(road_out, simple_folder)
    (out / "units.json").write_text(json.dumps(dict(units=[{k: u[k] for k in ("id", "fault_class", "role", "file", "where")} for u in units]),
                                               indent=1) + "\n")
    tables = {u["id"]: _unit_table(u) for u in units}
    tables["step_1"].to_csv(out / "first_step.csv.gz", index=False)
    tables["drift_1"].to_csv(out / "drift.csv.gz", index=False)
    lead = pd.read_csv(Path(road_out) / "test_boots" / DRIFT / "lead.csv")
    lead[["procedure", "point", "machine", "saturations", "warned_10min", "median_lead_min"]].to_csv(out / "lead.csv", index=False)
    k, docs = [], {}
    for u in units:
        if u["bench"] is None:
            continue
        if u["bench"] not in docs:
            docs.clear()
            docs[u["bench"]] = read_bench_file(Path(road) / "scores" / f"{u['bench']}.pkl")
        k += unit_k_rows(u["id"], tables[u["id"]], docs[u["bench"]], u["fault_class"], u["rule"])
    pd.DataFrame(k).to_csv(out / "k_units.csv", index=False)
    pr = {cl: pd.read_csv(Path(f) / "held_out_per_run.csv", low_memory=False, dtype={"entry_number": str}) for cl, f in extended.items()}
    pj = {cl: pd.read_csv(Path(f) / "held_out_per_judgement.csv", low_memory=False, dtype={"entry_number": str}) for cl, f in extended.items()}
    extended_catches(pr).to_csv(out / "extended_catches.csv", index=False)
    extended_false(pj, pr).to_csv(out / "extended_false.csv", index=False)
    for src, name in ((k_extended, "k_extended.csv"), (k_extended_union, "k_extended_union.csv")):
        if src is not None:
            K = pd.read_csv(src)
            missing = {"entry_number", "group", "machine", "AUF1_node", "AUP_node", "AUR_node"} - set(K.columns)
            if missing:
                raise ValueError(f"{src}: columns {sorted(missing)} missing")
            K.to_csv(out / name, index=False)
    return dict(units=len(units), k_rows=len(k))


# the first entries on the road: (row of which_node, file, entry, procedure, reading of the warning, bench file)
FIRST_ENTRIES = {STEP: ("S1", "catches_step.csv.gz", "01@moving24", "gate_and_scale", "only_if_wrong"),
                 CORRELATION: ("B1", "catches_correlation.csv.gz", "topic_graph_relations@moving24", "fixed_thresholds", None)}


def catches_of_the_road(step_judgement: Path, correlation_judgement: Path, road: Path, truth_file: Path, out: Path,
                        limit: int | None = None) -> dict:
    """catches_step.csv.gz and catches_correlation.csv.gz (the inputs of node_macros) and catches_checks.json under out,
    from the judgements of the first entries on the road and their bench files (road/scores/<entry key>.pkl)."""
    from ros2_anomaly.alarms.bench import read_bench_file
    from ros2_anomaly.reproduce import which_node as WN
    truth = WN.read_truth(truth_file)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    checks = {}
    for cl, path in ((STEP, step_judgement), (CORRELATION, correlation_judgement)):
        row, name, entry, procedure, reading = FIRST_ENTRIES[cl]
        J = select_judgement(path, entry, procedure, reading)
        doc = read_bench_file(Path(road) / "scores" / f"{bench_key(cl)}.pkl")
        P, check = road_catches(row, J, doc, truth, limit)
        bad = check["rank_disagrees"] + check["right_node_disagrees"] + check["window_not_found"]
        if bad:
            raise ValueError(f"{entry}: the rank recomputed at the alarm does not give the judgement back: {check}")
        P.to_csv(out / name, index=False)
        checks[cl] = dict(check, entry=entry, procedure=procedure, reading=reading, rows=int(len(P)), bench=bench_key(cl))
    (out / "catches_checks.json").write_text(json.dumps(checks, indent=1) + "\n")
    return checks


def bench_key(fault_class: str) -> str:
    """The bench file of the first entry of a class on the road: the key of alarms.bench.Entry."""
    import yaml
    from ros2_anomaly.alarms.bench import Entry
    cfg = Path(__file__).resolve().parents[2] / "configs" / "alarms"
    if fault_class == STEP:
        x = next(e for e in yaml.safe_load((cfg / "step_shortlist.yaml").read_text())["entries"] if int(e["number"]) == 1)
        return Entry(name="01@moving24", fault_class=STEP, configuration=x["configuration"], rule=x["rule"], reference="moving24").key
    x = yaml.safe_load((cfg / "correlation_shortlist.yaml").read_text())["entries"][0]
    return Entry(name=FIRST_ENTRIES[CORRELATION][2], fault_class=CORRELATION, configuration=x["configuration"], rule=x["rule"],
                 reference=x["reference"]).key


def compose(folder: Path, out: Path, tables_folder: Path | None = None) -> dict:
    """Reads the inputs under folder (Inputs, plus first_step.csv.gz, drift.csv.gz, lead.csv, catches_step.csv.gz and
    catches_correlation.csv.gz; the outputs of the tables stage in tables_folder, by default folder/tables) and writes
    the table, its data, the macros and their meanings under out."""
    folder, out = Path(folder), Path(out)
    I = Inputs(folder, tables_folder)
    tex, data = table_union(I)
    out.mkdir(parents=True, exist_ok=True)
    (out / "tab_closed_union.tex").write_text(tex)
    data.to_csv(out / "tab_closed_union.csv", index=False)
    TV = pd.read_csv(out / "tab_closed_union.csv")
    m = macros(I, TV, pd.read_csv(folder / "first_step.csv.gz"), pd.read_csv(folder / "drift.csv.gz"), pd.read_csv(folder / "lead.csv"))
    m += sessions(I.boots) + per_machine_faults(I, "correlation_1", "tiago_pro")
    cs, cc = folder / "catches_step.csv.gz", folder / "catches_correlation.csv.gz"
    if cs.is_file() and cc.is_file():
        m += node_macros(pd.read_csv(cs), pd.read_csv(cc), I)
    names = [x[0] for x in m]
    if len(names) != len(set(names)):
        raise ValueError("a macro written twice")
    (out / "numbers_held_out_union.tex").write_text("".join(f"\\newcommand{{\\{n}}}{{{v}}}\n" for n, v, _ in m))
    pd.DataFrame(m, columns=["macro", "value", "meaning"]).to_csv(out / "macro_meanings.csv", index=False)
    return dict(macros=len(m), table_rows=len(data))


def read_units(spec: dict) -> list:
    """The units of the tables stage from a specification: {"units": [{"id", "fault_class", "role", "file", "where"}]}, where
    "file" is a per-recording judgement (columns of evaluation/episodes.recording_rows, the false episodes as
    false_episodes_<point> or episodes_<point>) and "where" selects its rows ({column: value}, null for an empty cell)."""
    out = []
    for u in spec["units"]:
        R = pd.read_csv(u["file"], low_memory=False)
        R = R.rename(columns={f"false_episodes_{p}": f"episodes_{p}" for p in POINTS})
        for c, v in (u.get("where") or {}).items():
            R = R[R[c].isna()] if v is None else R[R[c].astype(str) == str(v)]
        if not len(R):
            raise ValueError(f"unit {u['id']}: no rows in {u['file']} with {u.get('where')}")
        out.append(H.Unit(id=u["id"], fault_class=u["fault_class"], role=u["role"], table=R.reset_index(drop=True)))
    return out


def groups_of_road(runs: dict) -> dict:
    """{(machine, boot): group} from the runs of the test road ({run: [boot, machine, group]})."""
    out = {}
    for run, (boot, machine, group) in runs.items():
        if out.setdefault((machine, boot), group) != group:
            raise ValueError(f"boot {boot} of {machine} is in two groups")
    return out


def main(argv=None) -> int:
    """tables --runs RUNS --units UNITS --out DIR: the tables of every unit (RUNS: the runs of the test road as
    reproduce/test_boots.py takes them; UNITS: the specification of read_units). compose --inputs DIR --out DIR: the
    table, the macros and the node counts on the union (DIR holds the inputs of compose; --tables the outputs of the
    tables stage, by default DIR/tables)."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="stage", required=True)
    t = sub.add_parser("tables")
    t.add_argument("--runs", required=True)
    t.add_argument("--units", required=True)
    t.add_argument("--out", required=True)
    c = sub.add_parser("compose")
    c.add_argument("--inputs", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--tables", default=None, help="the outputs of the tables stage (default: INPUTS/tables)")
    w = sub.add_parser("catches", help="which node on the road, catch by catch, for the first entry of the Step and of the Broken Correlation")
    w.add_argument("--step-judgement", required=True, help="per_recording.csv.gz of the Step on the road")
    w.add_argument("--correlation-judgement", required=True, help="per_recording.csv.gz of the Broken Correlation on the road")
    w.add_argument("--road", required=True, help="the bench folder of the road (scores/)")
    w.add_argument("--truth", required=True, help="truth of the fault runs of the road (JSON, as which_node.read_truth)")
    w.add_argument("--out", required=True, help="a folder: catches_step.csv.gz, catches_correlation.csv.gz, catches_checks.json")
    w.add_argument("--limit", type=int, default=None, help="the culprit rank limit of the judgements (configs/alarms/culprit_rank.yaml)")
    i = sub.add_parser("inputs", help="the inputs of the tables and compose stages from the outputs of the road")
    i.add_argument("--road", required=True, help="the bench folder of the road (scores/)")
    i.add_argument("--road-outputs", required=True, help="the folder with test_boots/ and test_boots_bc/")
    i.add_argument("--simple", required=True, help="the folder of reproduce/simple_rows.py")
    i.add_argument("--extended-correlation", required=True, help="the adopted round of the extended opening for entry 7 (G2, with)")
    i.add_argument("--extended-drift", required=True, help="the adopted round for the Slow Drift entries (official, with)")
    i.add_argument("--k-extended", default=None, help="measures at k of the extended entries per group S and D")
    i.add_argument("--k-extended-union", default=None, help="the same on the union (group U)")
    i.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.stage == "inputs":
        print(json.dumps(union_inputs(Path(a.road), Path(a.road_outputs), Path(a.simple),
                                      {CORRELATION: Path(a.extended_correlation), DRIFT: Path(a.extended_drift)}, Path(a.out),
                                      Path(a.k_extended) if a.k_extended else None,
                                      Path(a.k_extended_union) if a.k_extended_union else None)))
    elif a.stage == "catches":
        print(json.dumps(catches_of_the_road(Path(a.step_judgement), Path(a.correlation_judgement), Path(a.road), Path(a.truth),
                                             Path(a.out), a.limit)))
    elif a.stage == "tables":
        group_of = groups_of_road(json.loads(Path(a.runs).read_text()))
        print(json.dumps(tables(read_units(json.loads(Path(a.units).read_text())), group_of, Path(a.out))))
    else:
        print(json.dumps(compose(Path(a.inputs), Path(a.out), Path(a.tables) if a.tables else None)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
