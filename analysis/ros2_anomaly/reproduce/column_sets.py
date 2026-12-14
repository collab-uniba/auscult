"""The comparison of the column sets on the development boots: table tab:columnsets-k1 of the supplement and the macros
\\kcc of the paper.

The detectors of Table V whose column set is a free choice are judged again with every wider set of per-node and
per-process columns (detectors/broken_correlation/column_sets.py: S0 the 13 columns of the paper, S4 15, S3 16, S1 20,
S2 23), with the criterion of the paper and the nested choice of the shortlists: the Mahalanobis distance per node in
the Step, the gradient-boosted trees, the dense autoencoder and the PCA of the window vector in the Broken Correlation,
and the Mahalanobis baseline without scaling in both classes. The configurations stay those chosen with 13 columns.

Three steps.

  score    the scores of a free entry with a set: alarms/moving_reference.py with the column set (a bench model, or a
           lane model with the launch plan), as the scores of Table V are made with S0;
  numbers  for every entry and set, from its per-recording judgements and its unit choices: the caught faults and the
           false alarms per hour at one false alarm per hour, the area of every machine and their harmonic mean, for
           the reported unit and for the nested choice (in fold k the recordings of fold k judged by the unit chosen
           without k); and the difference of every wider set from S0 with the 95% interval by session (the boots
           resampled with replacement inside every machine, 20,000 resamples, seed 20261126, the same weights for the
           set and for S0, the boots of every machine being those of every table of the class);
  report   the macros, the source of every macro and the table.

The input of numbers is one folder per set (S0 is needed), SETS/<label>/choices.csv, with one row per table: fault_class
(step or broken_correlation), entry, value (reported or nested), fold (-1 for the reported row, 0 to 4 for the nested
one), unit (the unit judged, for the record) and judgement (the per-recording judgement of that unit as the stages
write it, a path relative to the folder of choices.csv). For the Step the units are those of the complete table of the
Step stage (unit, procedure, units_in_folds; reproduce/step.py) and the judgement of a unit is the reading of its
procedure, except the reported unit of the Mahalanobis baseline with 13 columns, which is that of Table V, the rule
frozen for the rows of comparison with the fixed thresholds (K36 (fixed_thresholds); numbers stops on another); for the Broken Correlation those of the nested choice with strict inner judgements of the shortlist stage
(nested_strict_per_model.csv; reproduce/correlation.py), and for the Mahalanobis baseline the nested choice of its
model without strict inner judgements, as in the supplement. A set folder may also hold table_iv_nested.csv (entry,
nested): the nested area of an entry with the definition of Table V where some unit chosen in a fold has no
per-recording judgement (the trees trained on the two robots); it is reported as it is, without an interval.

    python -m ros2_anomaly.reproduce.column_sets score --model NAME --dataset NAME --column-set S1 --out DIR [--plan PLAN]
    python -m ros2_anomaly.reproduce.column_sets numbers --sets SETS --out NUMBERS
    python -m ros2_anomaly.reproduce.column_sets report --numbers NUMBERS --sets SETS --out REPORT
    python -m ros2_anomaly.reproduce.column_sets rebuild --sets SETS --out DIR       (numbers, then report)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.detectors.broken_correlation import column_sets as CS
from ros2_anomaly.evaluation.area import harmonic_mean
from ros2_anomaly.evaluation.episodes import from_file_columns, read_recording_table
from ros2_anomaly.evaluation.intervals import boot_sums, weighted_area
from ros2_anomaly.evaluation.operating_points import POINT_LABELS
from ros2_anomaly.reproduce.supplementary import INTERVAL_RESAMPLES, INTERVAL_SEED, MACHINE_ORDER, boot_weights

CLASSES = ("step", "broken_correlation")
VALUES = ("reported", "nested")
ORDER = ("S0", "S4", "S3", "S1", "S2")             # 13, 15, 16, 20, 23 columns
WORD = {"S0": "Thirteen", "S4": "Fifteen", "S3": "Sixteen", "S1": "Twenty", "S2": "TwentyThree"}
POINT = "p1"
TIE = 1e-9
# the rows of the table: class, entry, stem of the macros, class mark, model, configuration, role mark
ENTRIES = (("step", "mahalanobis_node_ledoit_wolf", "StepMaha", r"\clstep", "Mahalanobis distance", "per node, normalized", ""),
           ("step", "mahalanobis_node_plain", "StepBase", "", "Mahalanobis distance", "per node, unscaled", r"\cmpsimple"),
           ("broken_correlation", "gradient_boosted_trees", "CorrTrees", r"\clcorr", r"Gradient-boosted trees$^{\dagger}$",
            "supervised, rows of (node, window)", ""),
           ("broken_correlation", "dense_autoencoder", "CorrAE", "", "Autoencoder", "dense, fitted on the reference of the run", ""),
           ("broken_correlation", "pca_whole_window", "CorrPCA", "", "PCA", "whole-window vector, SPE and Hotelling T2", ""),
           ("broken_correlation", "mahalanobis_node_plain", "CorrBase", "", "Mahalanobis distance", "per node, unscaled", r"\cmpsimple"))
TABLE_IV_ENTRY = "gradient_boosted_trees"
# with the 13 columns the reported unit of the Mahalanobis baseline of the Step is the one of Table V: the rule frozen for
# the rows of comparison with the fixed thresholds (reproduce/simple_rows.py); the wider sets choose it in the set
FROZEN_ROW = ("step", "mahalanobis_node_plain", "S0")
CSV_FLOAT = "%.17g"


# ------------------------------------------------------------------------------------------------------------- inputs
def read_choices(folder: Path) -> pd.DataFrame:
    c = pd.read_csv(Path(folder) / "choices.csv", dtype={"entry": str, "unit": str, "judgement": str})
    bad = c[~c.fault_class.isin(CLASSES) | ~c.value.isin(VALUES)]
    if len(bad):
        raise ValueError(f"{folder}/choices.csv: unknown class or value in {len(bad)} rows")
    for (cl, e, v), g in c.groupby(["fault_class", "entry", "value"]):
        want = [-1] if v == "reported" else list(range(5))
        if sorted(g.fold.astype(int)) != want:
            raise ValueError(f"{folder}/choices.csv: {cl} {e} {v} has folds {sorted(g.fold)}, {want} expected")
    return c


def read_table(path: Path) -> pd.DataFrame:
    """A per-recording judgement as the stages write it; on a recording without a fault no catch counts."""
    T = from_file_columns(read_recording_table(path))
    T["machine"] = T.machine.astype(str)
    T["event"] = T.event.astype(str).str.lower().isin(["true", "1", "1.0"])
    for p in POINT_LABELS:
        if T.loc[T.event, f"right_node_{p}"].isna().any():
            raise ValueError(f"{path}: a fault recording without the catch at {p}")
        right = T[f"right_node_{p}"].astype(str).str.lower().isin(["true", "1", "1.0"])
        T[f"right_node_{p}"] = np.where(T.event, right, False)
    if not set(T.machine) <= set(MACHINE_ORDER):
        raise ValueError(f"{path}: machines {sorted(set(T.machine))}")
    if T.groupby("boot").fold.nunique().max() != 1 or T.groupby("boot").machine.nunique().max() != 1:
        raise ValueError(f"{path}: a boot in two folds or on two machines")
    keep = ["repetition", "fold", "machine", "boot", "run", "event", "clean_hours"] + \
           [f"episodes_{p}" for p in POINT_LABELS] + [f"right_node_{p}" for p in POINT_LABELS]
    return T[keep].reset_index(drop=True)


def nested_table(pieces) -> pd.DataFrame:
    """pieces: (fold k, judgement of the unit chosen without k); in fold k count the recordings of fold k."""
    T = pd.concat([R[R.fold == k] for k, R in pieces], ignore_index=True)
    if T.groupby("boot").fold.nunique().max() != 1:
        raise ValueError("a boot in two folds")
    if len({frozenset(R.repetition.unique()) for _, R in pieces}) != 1:
        raise ValueError("different repetitions in the units of the folds")
    return T


def frozen_unit() -> str:
    """The reported unit of the Mahalanobis baseline of the Step with 13 columns, as choices.csv writes it."""
    from ros2_anomaly.reproduce.simple_rows import PROCEDURE, ROWS
    return f"{next(r.rule for r in ROWS if r.fault_class == 'step')} ({PROCEDURE})"


def entry_rows(sets: Path, labels) -> list[dict]:
    """One row per (class, entry, set) with its reported table, its nested table and the units."""
    rows = []
    for S in labels:
        folder = Path(sets) / S
        c = read_choices(folder)
        for (cl, e), g in c.groupby(["fault_class", "entry"], sort=False):
            r = g[g.value == "reported"].iloc[0]
            n = g[g.value == "nested"].sort_values("fold")
            if (cl, e, S) == FROZEN_ROW and str(r.unit) != frozen_unit():
                raise ValueError(f"{folder}: the reported unit of {cl} {e} is {r.unit}; with 13 columns it is {frozen_unit()}, "
                                 "the unit of Table V")
            if not len(n):
                raise ValueError(f"{folder}: {cl} {e} without the nested rows")
            rows.append(dict(fault_class=cl, entry=e, column_set=S, unit=str(r.unit),
                             units_in_folds=";".join(n.unit.astype(str)),
                             R=read_table(folder / r.judgement),
                             Rn=nested_table([(int(x.fold), read_table(folder / x.judgement)) for x in n.itertuples()])))
    return rows


# ------------------------------------------------------------------------------------------------------------- numbers
def over_machines(S: dict) -> dict:
    """Caught faults, faults and false alarms per hour of the machines together: sums over the machines and the boots,
    then the mean over the repetitions (for the rate, the mean of the ratios)."""
    E = sum(S[m][1].sum(0) for m in S)
    O = sum(S[m][2].sum(0) for m in S)
    Gi = sum(S[m][3].sum(0) for m in S)
    N = sum(S[m][4].sum(0) for m in S)
    with np.errstate(all="ignore"):
        return dict(rate=(E / O[:, None]).mean(0), caught=Gi.mean(0), faults=float(N.mean()))


def resampled(S: dict, boots: dict, W: dict) -> tuple[dict, np.ndarray]:
    """Observed area per machine, and the harmonic mean of the machines per resample (NaN when a machine has none)."""
    observed, A = {}, []
    for m in MACHINE_ORDER:
        sums = S[m]
        observed[m] = weighted_area(sums, np.ones(len(sums[0])))
        idx = np.array([boots[m].index(a) for a in sums[0]])
        A.append(np.array([weighted_area(sums, w) for w in W[m][:, idx]]))
    A = np.c_[A].T
    H = np.array([harmonic_mean(a) for a in A])
    H[np.isnan(A).any(1)] = np.nan
    return observed, H


def _percentiles(x):
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    if not ok.any():
        return np.nan, np.nan, np.nan, 0
    return (float(np.percentile(x[ok], 2.5)), float(np.percentile(x[ok], 97.5)), float(np.std(x[ok], ddof=1)),
            int(ok.sum()))


def numbers(rows: list[dict], resamples: int = INTERVAL_RESAMPLES, seed: int = INTERVAL_SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The numbers of every entry and set, and the differences of every wider set from S0 (paired, one draw of the
    weights per class over the boots of all its tables)."""
    point = list(POINT_LABELS).index(POINT)
    num, dif = [], []
    for cl in CLASSES:
        rr = [r for r in rows if r["fault_class"] == cl]
        if not rr:
            continue
        for r in rr:
            r["S"], r["Sn"] = boot_sums(r["R"]), boot_sums(r["Rn"])
        boots = {m: sorted({a for r in rr for S in (r["S"], r["Sn"]) if m in S for a in S[m][0]}) for m in MACHINE_ORDER}
        W = boot_weights(boots, resamples, seed)
        for r in rr:
            for value, S in (("reported", r["S"]), ("nested", r["Sn"])):
                observed, H = resampled(S, boots, W)
                r[f"H_{value}"] = H
                tot = over_machines(S)
                low, high, _, valid = _percentiles(100 * H)
                num.append(dict(fault_class=cl, entry=r["entry"], column_set=r["column_set"], value=value,
                                unit=r["unit"] if value == "reported" else "",
                                units_in_folds=r["units_in_folds"] if value == "nested" else "",
                                caught_p1=float(tot["caught"][point]), faults=tot["faults"],
                                false_per_hour_p1=float(tot["rate"][point]),
                                area_harmonic=100 * harmonic_mean([observed[m] for m in MACHINE_ORDER]),
                                **{f"area_{m}": 100 * observed[m] for m in MACHINE_ORDER},
                                area_low=low, area_high=high, valid_resamples=valid))
        base = {(r["entry"], v): r for r in rr if r["column_set"] == "S0" for v in VALUES}
        for r in rr:
            if r["column_set"] == "S0" or (r["entry"], "nested") not in base:
                continue
            b = base[(r["entry"], "nested")]
            for value in VALUES:
                d = 100 * (r[f"H_{value}"] - b[f"H_{value}"])
                low, high, se, valid = _percentiles(d)
                ok = np.isfinite(d)
                pa = next(x for x in num if x["fault_class"] == cl and x["entry"] == r["entry"]
                          and x["column_set"] == r["column_set"] and x["value"] == value)["area_harmonic"]
                pb = next(x for x in num if x["fault_class"] == cl and x["entry"] == r["entry"]
                          and x["column_set"] == "S0" and x["value"] == value)["area_harmonic"]
                outcome = "above" if low > 0 else ("below" if high < 0 else "level")
                dif.append(dict(fault_class=cl, entry=r["entry"], column_set=r["column_set"], value=value, area_set=pa,
                                area_s0=pb, difference=pa - pb, low=low, high=high, se=se,
                                share_positive=float((d[ok] > 100 * TIE).mean()), valid_resamples=valid, outcome=outcome))
    return pd.DataFrame(num), pd.DataFrame(dif)


def labels_in(sets: Path) -> list[str]:
    labels = [S for S in CS.LABELS if (Path(sets) / S / "choices.csv").is_file()]
    if "S0" not in labels:
        raise ValueError(f"{sets}: no S0/choices.csv, the set every difference is taken from")
    return labels


def write_numbers(sets: Path, out: Path, resamples: int = INTERVAL_RESAMPLES, seed: int = INTERVAL_SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    labels = labels_in(sets)
    N, D = numbers(entry_rows(sets, labels), resamples, seed)
    N.to_csv(out / "numbers_per_set.csv", index=False, float_format=CSV_FLOAT)
    D.to_csv(out / "differences_from_s0.csv", index=False, float_format=CSV_FLOAT)
    (out / "numbers.json").write_text(json.dumps(dict(sets=labels, resamples=resamples, seed=seed, point=POINT), indent=1))
    return N, D


# ------------------------------------------------------------------------------------------------------------- report
def signed(x: float, digits: int) -> str:
    s = f"{x:.{digits}f}"
    return "$-$" + s[1:] if s.startswith("-") else s


def count(x: float) -> str:
    return str(int(round(x))) if abs(x - round(x)) < 1e-9 else f"{x:.2f}".rstrip("0").rstrip(".")


def table_iv_nested(sets: Path, label: str) -> float | None:
    f = Path(sets) / label / "table_iv_nested.csv"
    if not f.is_file():
        return None
    t = pd.read_csv(f)
    t = t[t.entry == TABLE_IV_ENTRY]
    return float(t.nested.iloc[0]) if len(t) else None


def report(N: pd.DataFrame, D: pd.DataFrame, sets: Path | None = None) -> tuple[list[dict], str]:
    """The macros (name, value, meaning, source) and the body of the table, for the sets present in N."""
    labels = [S for S in ORDER if S in set(N.column_set)]
    macros = []

    def put(name, value, meaning, source):
        macros.append(dict(name="\\kcc" + name, value=value, meaning=meaning, source=source))

    def row(cl, e, S, value):
        r = N[(N.fault_class == cl) & (N.entry == e) & (N.column_set == S) & (N.value == value)]
        if len(r) != 1:
            raise ValueError(f"numbers: {len(r)} rows for {cl} {e} {S} {value}")
        return r.iloc[0]

    def diff(cl, e, S, value):
        r = D[(D.fault_class == cl) & (D.entry == e) & (D.column_set == S) & (D.value == value)]
        if len(r) != 1:
            raise ValueError(f"differences: {len(r)} rows for {cl} {e} {S} {value}")
        return r.iloc[0]

    NUM, DIF = "numbers_per_set.csv", "differences_from_s0.csv"
    for S in labels:
        put(f"Cols{WORD[S]}", str(CS.columns_of(S)), f"columns read for a node in set {S}", "detectors/broken_correlation/column_sets.py")
    above, below, pairs, body = [], [], 0, []
    for cl, e, stem, mark, model, config, role in ENTRIES:
        if not ((N.fault_class == cl) & (N.entry == e)).any():
            continue
        for i, S in enumerate(labels):
            rr, rn = row(cl, e, S, "reported"), row(cl, e, S, "nested")
            k = f"{stem}{WORD[S]}"
            what = f"{e} ({cl}), {CS.columns_of(S)} columns ({S})"
            put(k + "Caught", count(rr.caught_p1), f"{what}: faults caught with the right node at one false alarm per hour (of {count(rr.faults)})", NUM)
            put(k + "False", signed(rr.false_per_hour_p1, 2), f"{what}: false alarms per hour at that point", NUM)
            put(k + "Area", signed(rr.area_harmonic, 0), f"{what}: area, harmonic mean of the machines", NUM)
            put(k + "AreaTiago", signed(rr.area_tiago, 0), f"{what}: area on the TIAGo", NUM)
            put(k + "AreaPro", signed(rr.area_tiago_pro, 0), f"{what}: area on the TIAGo Pro", NUM)
            put(k + "AreaSim", signed(rr.area_simulation, 0), f"{what}: area in simulation", NUM)
            put(k + "Nest", signed(rn.area_harmonic, 0), f"{what}: nested area (harmonic mean)", NUM)
            cell = "--"
            if S != "S0":
                dn, dr = diff(cl, e, S, "nested"), diff(cl, e, S, "reported")
                pairs += 1
                put(k + "NestDiff", signed(dn.difference, 1), f"{what}: nested area minus that with 13 columns", DIF)
                put(k + "NestDiffLo", signed(dn.low, 1), f"{what}: lower 95% limit of the nested difference (boots resampled inside the machines)", DIF)
                put(k + "NestDiffHi", signed(dn.high, 1), f"{what}: upper 95% limit of the nested difference", DIF)
                put(k + "AreaDiff", signed(dr.difference, 1), f"{what}: reported area minus that with 13 columns", DIF)
                put(k + "AreaDiffLo", signed(dr.low, 1), f"{what}: lower 95% limit of the reported difference", DIF)
                put(k + "AreaDiffHi", signed(dr.high, 1), f"{what}: upper 95% limit of the reported difference", DIF)
                if dn.low > 0:
                    above.append((e, S))
                if dn.high < 0:
                    below.append((e, S))
                cell = f"{signed(dn.difference, 1)} [{signed(dn.low, 1)}, {signed(dn.high, 1)}]"
            first = (mark if i == 0 else "") + (role if i == 0 and role else "")
            mod = f"{model} & {config}" if i == 0 else " & "
            body.append(f"{first} & {mod} & {CS.columns_of(S)} & {count(rr.caught_p1)}/{count(rr.faults)} & "
                        f"{signed(rr.false_per_hour_p1, 2)} & {signed(rr.area_harmonic, 0)} & "
                        f"{signed(rr.area_tiago, 0)} / {signed(rr.area_tiago_pro, 0)} / {signed(rr.area_simulation, 0)} & "
                        f"{signed(rn.area_harmonic, 0)} & {cell} \\\\")
        if (cl == "step" and e == "mahalanobis_node_ledoit_wolf") or e in ("gradient_boosted_trees", "dense_autoencoder", "pca_whole_window"):
            body.append("\\addlinespace[2pt]")
        elif cl == "step" and e == "mahalanobis_node_plain":
            body.append("\\midrule")
    if body and (body[-1].startswith("\\addlinespace") or body[-1] == "\\midrule"):
        body = body[:-1]
    put("NumPairs", str(pairs), "pairs (entry, wider set) compared with the 13 columns", DIF)
    put("NumAbove", str(len(above)), "pairs whose nested area lies above that with 13 columns, the interval all above zero", DIF)
    put("NumBelow", str(len(below)), "pairs whose nested area lies below that with 13 columns, the interval all below zero", DIF)
    put("NumLevel", str(pairs - len(above) - len(below)), "pairs whose interval of the nested difference holds zero", DIF)
    if sets is not None:
        for S in labels:
            v = table_iv_nested(sets, S)
            if v is not None:
                put(f"CorrTrees{WORD[S]}NestTabIV", signed(100 * v, 0),
                    f"gradient_boosted_trees, {CS.columns_of(S)} columns ({S}): nested area with the definition of Table V "
                    "(the configuration trained on the two robots stays at 13 columns in every set)", f"{S}/table_iv_nested.csv")
    table = ["\\begin{tabularx}{\\textwidth}{@{}c l >{\\raggedright\\arraybackslash}X r r r r c r l@{}}", "\\toprule",
             " & & & & \\multicolumn{2}{c}{At one false per hour} & \\multicolumn{2}{c}{Area} & & \\\\",
             "\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}",
             " & Model & Config & Columns & Detected & False per h & Harmonic & T / P / S & Nested & Nested minus 13 [95\\% interval] \\\\",
             "\\midrule"] + body + ["\\bottomrule", "\\end{tabularx}"]
    return macros, "\n".join(table) + "\n"


def write_report(numbers_dir: Path, out: Path, sets: Path | None = None) -> list[dict]:
    rd = dict(keep_default_na=False, na_values=[""])
    N = pd.read_csv(Path(numbers_dir) / "numbers_per_set.csv", **rd)
    D = pd.read_csv(Path(numbers_dir) / "differences_from_s0.csv", **rd)
    macros, table = report(N, D, sets)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "tab_columnsets_k1.tex").write_text(table)
    pd.DataFrame(macros).to_csv(out / "macro_sources.csv", index=False)
    (out / "numbers_column_sets.tex").write_text(
        "% the comparison of the column sets on the development boots; the source of every macro in macro_sources.csv\n"
        + "".join(f"\\newcommand{{{m['name']}}}{{{m['value']}}}\n" for m in macros))
    return macros


# ------------------------------------------------------------------------------------------------------------- command
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ros2_anomaly.reproduce.column_sets", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    s = sub.add_parser("score", help="the scores of a free entry with a column set (alarms/moving_reference.py)")
    s.add_argument("--model", required=True)
    s.add_argument("--dataset", required=True, choices=("tiago", "tiago_pro", "simulation"))
    s.add_argument("--column-set", required=True, choices=sorted(CS.LABELS))
    s.add_argument("--out", required=True)
    s.add_argument("--plan", help="the launch plan (a lane model)")
    s.add_argument("--threads", type=int)
    s.add_argument("--gpu", type=int)
    s.add_argument("--datasets", help="the folder of the per-machine datasets rebuilt from the deposit (default: the "
                                      "active root of the launch registry)")
    n = sub.add_parser("numbers", help="numbers per entry and set, differences from S0 with the intervals")
    n.add_argument("--sets", required=True, help="the folder with S0/, S1/, ... each with choices.csv")
    n.add_argument("--out", required=True)
    n.add_argument("--resamples", type=int, default=INTERVAL_RESAMPLES)
    n.add_argument("--seed", type=int, default=INTERVAL_SEED)
    r = sub.add_parser("report", help="the \\kcc macros, their sources and the table tab:columnsets-k1")
    r.add_argument("--numbers", required=True, help="the output folder of numbers")
    r.add_argument("--sets", help="the folder of the sets, for table_iv_nested.csv")
    r.add_argument("--out", required=True)
    b = sub.add_parser("rebuild", help="numbers, then report, from the folder of the sets")
    b.add_argument("--sets", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--resamples", type=int, default=INTERVAL_RESAMPLES)
    b.add_argument("--seed", type=int, default=INTERVAL_SEED)
    a = ap.parse_args(argv)
    if a.command == "score":
        from ros2_anomaly.alarms import moving_reference as MR  # noqa: PLC0415
        spec = MR.load_specs()[a.model]
        o = MR.score_model(spec, MR.launch_dataset(a.dataset, Path(a.datasets) if a.datasets else None), Path(a.out),
                           threads=a.threads, gpu=a.gpu,
                           plan=Path(a.plan) if a.plan else None, column_set=a.column_set)
        print(json.dumps(dict(model=a.model, dataset=a.dataset, column_set=a.column_set, file=str(o.file), sha256=o.sha256)))
    elif a.command == "numbers":
        N, D = write_numbers(Path(a.sets), Path(a.out), a.resamples, a.seed)
        print(f"{len(N)} rows of numbers, {len(D)} differences in {a.out}")
    elif a.command == "report":
        m = write_report(Path(a.numbers), Path(a.out), Path(a.sets) if a.sets else None)
        print(f"{len(m)} macros and the table in {a.out}")
    else:
        out = Path(a.out)
        write_numbers(Path(a.sets), out / "numbers", a.resamples, a.seed)
        m = write_report(out / "numbers", out / "report", Path(a.sets))
        print(f"{len(m)} macros and the table in {out / 'report'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
