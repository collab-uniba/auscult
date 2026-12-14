"""The pilot with drawn targets: the reading of its judgement.

The pilot is seven boots of the TIAGo recorded with targets drawn at random before the recording (three Step boots, a
freeze, a pulse and a step of CPU starvation and a sham each; four Broken Correlation boots, a message delay each), read
once with the frozen models and thresholds of the shortlists, like the held-out sessions. Its judgement is a per-run
table: one row per entry, procedure, operating point and run, with the catch, the rank of the culprit process at the row
of the alarm, the rank of the injected node there, the rank of the culprit process on the clean stretch before the
fault, the rise and the success, and the live nodes and culprits behind the chance values (columns PER_RUN_COLUMNS).

Here: the type of every run is read from the name of its folder; the runs of the fault types of each class count, the
shams and the probe runs do not; then the counts per entry, procedure and point, the verdict of the preregistered
criterion on the first entry of each class with its main procedure at one false episode per hour (Step: 6 or more
successes of 9 generalise, 2 or fewer do not; Broken Correlation: 3 or more of 4 generalise, 1 or fewer do not; a run
missing or with a target that could not be read counts as a failure), the table of the runs of the first entries, and
the macros of the paper: the pilot counts (anove*), the faults caught with the culprit process first (kpf*PilotCaught)
and the row of the pilot in the table of which node (wn*Pilot*): faults, faults caught with the culprit process first
and with the injected node first, split by whether the target shares its process with other nodes.
"""
from __future__ import annotations

import re

import pandas as pd

from ros2_anomaly.evaluation.operating_points import POINT_LABELS as POINTS

STEP, CORRELATION = "step", "broken_correlation"
COUNTED_TYPES = {STEP: ("freeze_stack_node", "cpu_impulse_stack_node", "cpu_step_stack_node"), CORRELATION: ("corr_link_stack_node",)}
SHAM_TYPE, PROBE_TYPE = "sham_stack_node", "corr_broken_link"
FIRST_ENTRY = {STEP: 1, CORRELATION: 7}          # the entry numbers of the first entry of each class in the judgement
OTHER_STEP_ENTRIES = {2: "Two", 3: "Three", 5: "Five"}
MAIN_POINT = "p1"
TARGET_READ = "read"
# the preregistered runs: (class, block label, type); a missing run is a failure
PREREGISTERED = tuple((STEP, b, t) for b in ("P1", "P2", "P3") for t in COUNTED_TYPES[STEP]) + \
    tuple((CORRELATION, b, "corr_link_stack_node") for b in ("BC1", "BC2", "BC3", "BC4"))
MECHANISM = {"freeze_stack_node": "freeze", "cpu_impulse_stack_node": "CPU starvation, pulse",
             "cpu_step_stack_node": "CPU starvation, step", "corr_link_stack_node": "message delay (twin)"}
# the order of the rows of the table: the order of the names of the types in the code that read the pilot first
TYPE_ORDER = ("freeze_stack_node", "corr_link_stack_node", "cpu_step_stack_node", "cpu_impulse_stack_node", SHAM_TYPE)
POINT_WORD = {"p1over6": "Sixth", "p1over3": "Third", "p1": "", "p6": "Six"}
CLASS_WORD = {STEP: "Step", CORRELATION: "Corr"}
PER_RUN_COLUMNS = ("entry_number", "configuration", "fault_class", "procedure", "main", "point", "run", "block_label", "type",
                   "target", "nodes_in_process", "target_state", "caught", "culprit_rank", "culprit_first", "culprit_within_five",
                   "injected_node_rank", "injected_node_first", "live_nodes", "live_culprits", "random_within_five",
                   "random_node_first", "clean_culprit_rank", "rise", "success", "success_ties_against", "cpu_culprit_within_five")


def type_from_folder(run: str) -> str:
    """The fault type written in the name of the run folder (<boot>__NN_<type>)."""
    return re.sub(r"^\d+_", "", str(run).partition("__")[2])


def prepare(R: pd.DataFrame) -> pd.DataFrame:
    """The per-run judgement with the type from the folder name and the flags counted, sham and probe."""
    R = R.copy()
    R["type"] = [type_from_folder(r) for r in R.run]
    R["counted"] = [t in COUNTED_TYPES.get(c, ()) for t, c in zip(R.type, R.fault_class)]
    R["sham"] = R.type == SHAM_TYPE
    R["probe"] = R.type == PROBE_TYPE
    for c in ("main", "caught", "culprit_first", "culprit_within_five", "injected_node_first", "rise", "success",
              "success_ties_against", "cpu_culprit_within_five"):
        R[c] = R[c].astype(str).str.lower().isin(("true", "1", "1.0"))
    return R


def verdict(successes: int, fault_class: str) -> str:
    if fault_class == STEP:
        return "generalizes" if successes >= 6 else ("does not generalize" if successes <= 2 else "inconclusive")
    return "generalizes" if successes >= 3 else ("does not generalize" if successes <= 1 else "inconclusive")


def criteria(R: pd.DataFrame) -> dict:
    """The preregistered criterion on the first entry of each class, main procedure, one false episode per hour."""
    out = {}
    for cl in (STEP, CORRELATION):
        g = R[(R.entry_number == FIRST_ENTRY[cl]) & R.main & (R.point == MAIN_POINT) & R.counted]
        successes, detail, runs = 0, [], 0
        for c, b, t in PREREGISTERED:
            if c != cl:
                continue
            runs += 1
            y = g[(g.block_label == b) & (g.type == t)]
            if len(y) != 1:
                detail.append(dict(block_label=b, type=t, outcome="missing run: failure"))
                continue
            if y.target_state.iloc[0] != TARGET_READ:
                detail.append(dict(block_label=b, type=t, run=y.run.iloc[0], outcome=f"target {y.target_state.iloc[0]}: failure"))
                continue
            successes += int(bool(y.success.iloc[0]))
            detail.append(dict(block_label=b, type=t, run=y.run.iloc[0], success=bool(y.success.iloc[0])))
        out[cl] = dict(successes=successes, runs=runs, verdict=verdict(successes, cl), detail=detail)
    return out


def counts(R: pd.DataFrame) -> pd.DataFrame:
    """Per entry, procedure and point, over the counted runs and the shams."""
    rows = []
    g = R[R.counted | R.sham]
    for (n, conf, proc, p), x in g.groupby(["entry_number", "configuration", "procedure", "point"]):
        v, f = x[x.counted], x[x.sham]
        rows.append(dict(entry_number=n, configuration=conf, procedure=proc, main=bool(x.main.iloc[0]), point=p, runs=len(v),
                         caught=int(v.caught.sum()), culprit_within_five=int(v.culprit_within_five.sum()), rises=int(v.rise.sum()),
                         successes=int(v.success.sum()), successes_ties_against=int(v.success_ties_against.sum()),
                         culprit_first=int(v.culprit_first.sum()), injected_node_first=int(v.injected_node_first.sum()),
                         random_within_five=round(float(v[v.caught].random_within_five.sum()), 2),
                         random_node_first=round(float(v[v.caught].random_node_first.sum()), 2),
                         cpu_culprit_within_five=int(v.cpu_culprit_within_five.sum()),
                         successes_freeze=int(v[v.type == "freeze_stack_node"].success.sum()),
                         successes_cpu=int(v[v.type.str.startswith("cpu_")].success.sum()),
                         shams=len(f), shams_caught=int(f.caught.sum()), shams_culprit_within_five=int(f.culprit_within_five.sum()),
                         shams_random_within_five=round(float(f[f.caught].random_within_five.sum()), 2)))
    return pd.DataFrame(rows).sort_values(["entry_number", "procedure", "point"]).reset_index(drop=True)


def first_entry_rows(R: pd.DataFrame) -> pd.DataFrame:
    """The counted runs and the shams of the first entry of each class, main procedure, one false episode per hour."""
    return R[R.main & (R.point == MAIN_POINT) & R.entry_number.isin(list(FIRST_ENTRY.values())) & (R.counted | R.sham)]


def which_node(R: pd.DataFrame) -> dict:
    """The pilot row of the table of which node, per class: faults (counted runs), faults caught with the culprit
    process first, faults caught with the injected node first, and both split by a target alone in its process or
    sharing it with other nodes."""
    out = {}
    d = first_entry_rows(R)
    for cl in (STEP, CORRELATION):
        g = d[(d.fault_class == cl) & d.counted]
        shared = g.nodes_in_process > 1
        out[cl] = dict(faults=len(g), caught=int(g.culprit_first.sum()), first=int(g.injected_node_first.sum()),
                       shared_caught=int((shared & g.culprit_first).sum()), shared_first=int((shared & g.injected_node_first).sum()),
                       alone_caught=int((~shared & g.culprit_first).sum()), alone_first=int((~shared & g.injected_node_first).sum()))
    return out


def which_node_from_table(tex: str) -> dict:
    """The same counts read from the rows of the pilot table (table_tex): a fault caught with the culprit process first
    is a caught row with culprit rank 1 at the alarm, with the injected node first a row with injected node rank 1."""
    out = {cl: dict(faults=0, caught=0, first=0, shared_caught=0, shared_first=0, alone_caught=0, alone_first=0) for cl in (STEP, CORRELATION)}
    for line in tex.splitlines():
        c = [x.strip() for x in line.rstrip("\\ ").split(" & ")]
        if len(c) != 10 or c[0] not in ("Step", "Broken corr."):
            continue
        cl = STEP if c[0] == "Step" else CORRELATION
        side = "shared" if c[3] == "yes" else "alone"
        caught_first = c[7] == "yes" and c[4] == "1"
        node_first = c[6] == "1"
        o = out[cl]
        o["faults"] += 1
        o["caught"] += caught_first
        o["first"] += node_first
        o[f"{side}_caught"] += caught_first
        o[f"{side}_first"] += node_first
    return out


def table_tex(R: pd.DataFrame) -> str:
    """The table of the counted runs of the first entry of each class (target, shared process, culprit rank at the alarm
    and on the clean stretch, injected node rank, caught, rise, success)."""
    def n(v):
        return "--" if pd.isna(v) else f"{int(v)}"
    d = first_entry_rows(R)
    L = ["\\resizebox{\\ifdim\\width>\\textwidth\\textwidth\\else\\width\\fi}{!}{", "\\begin{tabular}{llllrrrrrc}", "\\toprule",
         " & & & & Culprit & Culprit & Injected & & & \\\\",
         "Class & Fault & Target & Shared & rank & rank, & node & Caught & Rise & Success \\\\",
         " & & & process & at alarm & clean & rank & & & \\\\", "\\midrule"]
    for cl in (STEP, CORRELATION):
        x = d[(d.fault_class == cl) & ~d.sham]
        x = x.assign(_t=[TYPE_ORDER.index(t) if t in TYPE_ORDER else len(TYPE_ORDER) for t in x.type]).sort_values(["block_label", "_t"])
        for r in x.itertuples():
            target = str(r.target).replace("_", "\\_")
            L.append(f"{'Step' if cl == STEP else 'Broken corr.'} & {MECHANISM.get(r.type, r.type)} & {target} & "
                     f"{'yes' if r.nodes_in_process > 1 else 'no'} & {n(r.culprit_rank)} & {n(r.clean_culprit_rank)} & "
                     f"{n(r.injected_node_rank)} & {'yes' if r.caught else 'no'} & {'yes' if r.rise else 'no'} & "
                     f"{'\\checkmark' if r.success else '--'} \\\\")
        if cl == STEP:
            L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}}"]
    return "\n".join(L) + "\n"


def macros(R: pd.DataFrame) -> list[tuple[str, str, str]]:
    """(name, value, source) of the macros of the pilot."""
    C, cr, wn = counts(R), criteria(R), which_node(R)
    out = []
    for cl, pref in ((STEP, "anoveStep"), (CORRELATION, "anoveCorr")):
        n = FIRST_ENTRY[cl]
        out.append((f"{pref}Runs", str(cr[cl]["runs"]), f"criterion, {cl}"))
        out.append((f"{pref}Succ", str(cr[cl]["successes"]), f"criterion, {cl}"))
        out.append((f"{pref}Verdict", cr[cl]["verdict"], f"criterion, {cl}"))
        for p in POINTS:
            y = C[(C.entry_number == n) & C.main & (C.point == p)].iloc[0]
            s, src = POINT_WORD[p], f"counts, entry {n}, main procedure, {p}"
            out += [(f"{pref}Caught{s}", str(y.caught), src), (f"{pref}Attrib{s}", str(y.culprit_within_five), src),
                    (f"{pref}Rise{s}", str(y.rises), src), (f"{pref}Success{s}", str(y.successes), src),
                    (f"{pref}InjFirst{s}", str(y.injected_node_first), src), (f"{pref}RandomKFive{s}", f"{y.random_within_five:.2f}", src),
                    (f"{pref}RandomFirst{s}", f"{y.random_node_first:.2f}", src), (f"{pref}CpuKFive{s}", str(y.cpu_culprit_within_five), src)]
            if cl == STEP:
                out += [(f"{pref}SuccFreeze{s}", str(y.successes_freeze), src), (f"{pref}SuccCpu{s}", str(y.successes_cpu), src),
                        (f"{pref}Sham{s}", str(y.shams), src), (f"{pref}ShamCaught{s}", str(y.shams_caught), src),
                        (f"{pref}ShamAttrib{s}", str(y.shams_culprit_within_five), src),
                        (f"{pref}ShamRandom{s}", f"{y.shams_random_within_five:.2f}", src)]
    for n, s in OTHER_STEP_ENTRIES.items():
        y = C[(C.entry_number == n) & C.main & (C.point == MAIN_POINT)].iloc[0]
        out += [(f"anoveStep{s}Success", str(y.successes), f"counts, entry {n}"), (f"anoveStep{s}Caught", str(y.caught), f"counts, entry {n}")]
    for cl in (STEP, CORRELATION):
        w, c = wn[cl], CLASS_WORD[cl]
        src = f"which node, first entry of {cl}, main procedure, p1"
        out.append((f"kpf{c}PilotCaught", str(w["caught"]), src))
        out += [(f"wn{c}PilotFaults", str(w["faults"]), src), (f"wn{c}PilotFirst", str(w["first"]), src),
                (f"wn{c}PilotSharedCaught", str(w["shared_caught"]), src), (f"wn{c}PilotSharedFirst", str(w["shared_first"]), src),
                (f"wn{c}PilotAloneCaught", str(w["alone_caught"]), src), (f"wn{c}PilotAloneFirst", str(w["alone_first"]), src)]
    names = [m[0] for m in out]
    assert len(names) == len(set(names)), "a macro written twice"
    return out


def macros_tex(macro_rows) -> str:
    return "".join(f"\\newcommand{{\\{n}}}{{{v}}}\n" for n, v, _ in macro_rows)


def which_node_macros(counts_by_class: dict) -> list[tuple[str, str, str]]:
    """The wn*Pilot* macros from which_node or which_node_from_table."""
    out = []
    for cl in (STEP, CORRELATION):
        w, c = counts_by_class[cl], CLASS_WORD[cl]
        out += [(f"wn{c}Pilot{k}", str(w[q]), f"which node, {cl}") for k, q in
                (("Faults", "faults"), ("First", "first"), ("SharedCaught", "shared_caught"), ("SharedFirst", "shared_first"),
                 ("AloneCaught", "alone_caught"), ("AloneFirst", "alone_first"))]
    return out


def main(argv=None) -> int:
    """--table TEX: the wn*Pilot* macros counted from the rows of the pilot table. --judgement CSV --out DIR: from the
    per-run judgement (columns PER_RUN_COLUMNS) the counts, the table, every macro of the pilot (numbers_pilot.tex,
    macro_sources.csv), and the check that the which-node counts read back from the table are those of the judgement."""
    import argparse
    from pathlib import Path
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--table")
    ap.add_argument("--judgement")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.table:
        print(macros_tex(which_node_macros(which_node_from_table(Path(a.table).read_text()))), end="")
        return 0
    if not (a.judgement and a.out):
        ap.error("give --table, or --judgement and --out")
    R = prepare(pd.read_csv(a.judgement))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tex = table_tex(R)
    if which_node_from_table(tex) != which_node(R):
        raise SystemExit("the which-node counts of the table are not those of the judgement")
    m = macros(R)
    counts(R).to_csv(out / "counts.csv", index=False)
    (out / "pilot_target.tex").write_text(tex)
    (out / "numbers_pilot.tex").write_text(macros_tex(m))
    pd.DataFrame(m, columns=["macro", "value", "source"]).to_csv(out / "macro_sources.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
