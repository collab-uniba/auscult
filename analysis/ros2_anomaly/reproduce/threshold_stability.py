"""How far the calibrated thresholds move with the sessions that calibrate them, on the development sessions.

The calibrated thresholds of an entry are set for each machine on the clean windows of the training recordings
(`evaluation/operating_points.py`, `alarms/bench.py` FixedThresholds). In the view of fold k of a development bench file
the training recordings are those of the four other folds: this is the calibration of Table V ("four_folds"). The
nested choice of the shortlists calibrates again inside each view on three folds, the training recordings of the view
without those of one more fold t (`reproduce/correlation.py`, strict_inner_table): "three_folds", one calibration for
every pair (k, t). For every entry, machine and nominal rate this module writes the threshold of every calibration and,
over the calibrations of a kind, the smallest, the median and the largest value and the ratio of the largest to the
smallest.

With --leave-out RUN (one or more runs of the bench file), the four-fold calibration is made again without those runs
("four_folds_without"), the judged recordings of every view are judged with both calibrations (the faults of the class
of the entry detected at each nominal rate, whatever node is ranked first), and the largest decision score of the rule
on the clean windows of every judged recording is written: the recordings with the largest ones are those that set the
strictest thresholds.

    python -m ros2_anomaly.reproduce.threshold_stability --data BENCH --entry MODEL:CLASS:RULE [--entry ...] \\
        [--leave-out RUN ...] [--table] --out OUT

BENCH is a folder of development bench files (`scores/<model>__moving24.pkl` and `boots.json`, as written by
`reproduce/development_bench.py` and by the bench-file functions of `reproduce/correlation.py`); CLASS is step,
broken_correlation or slow_drift, RULE one of S, K23, K36. Only development sessions are read. Writes, under OUT:
thresholds.csv, stability.csv and, with --leave-out, detected.csv and clean_peaks.csv; with --table,
tab_threshold_stability.tex and, with --leave-out, tab_strictest_thresholds.tex.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.alarms.bench import FOLDS, BenchData, Entry, FixedThresholds, fit_and_judge
from ros2_anomaly.evaluation.episodes import recording_rows
from ros2_anomaly.evaluation.operating_points import NOMINAL_RATES, POINT_LABELS, WINDOW_SECONDS
from ros2_anomaly.evaluation.persistence import decision_score

CLASSES = ("step", "broken_correlation", "slow_drift")
RULES = ("S", "K23", "K36")
REFERENCE = "moving24"
MACHINE_ORDER = ("tiago", "tiago_pro", "simulation")
MACHINE_TEXT = {"tiago": "TIAGo", "tiago_pro": "TIAGo Pro", "simulation": "Simulation"}
FOUR, THREE, WITHOUT = "four_folds", "three_folds", "four_folds_without"
CALIBRATION_TEXT = {FOUR: "four folds", THREE: "three folds (nested)", WITHOUT: "four folds, without the runs left out"}
RULE_TEXT = {"S": "1 of 1", "K23": "2 of 3", "K36": "3 of 6"}
TABLE_POINT = "p1"            # the threshold of the stability table: one false alarm per hour
STRICT_POINT = "p1over6"      # the strictest threshold: one false alarm every six hours


def parse_entry(text: str) -> Entry:
    """MODEL:CLASS:RULE, judged with the sliding reference window (moving24)."""
    parts = text.split(":")
    if len(parts) != 3 or parts[1] not in CLASSES or parts[2] not in RULES:
        raise SystemExit(f"--entry {text!r}: write MODEL:CLASS:RULE, CLASS one of {', '.join(CLASSES)}, RULE one of {', '.join(RULES)}")
    model, fault_class, rule = parts
    return Entry(name=f"{model}@{REFERENCE}.{rule}", fault_class=fault_class, configuration=model, rule=rule, reference=REFERENCE)


def calibrate(recordings, context) -> dict:
    """{machine: thresholds at the nominal rates} of the calibrated thresholds fitted on the clean windows of `recordings`."""
    m = FixedThresholds()
    m.fit([r.clean_view(False, False) for r in recordings], context)
    return {mac: np.asarray(m.thresholds[mac][0], float) for mac in context.machines}


def _clean_hours(recordings, machine: str) -> float:
    return float(sum(int(np.asarray(r.clean, bool).sum()) for r in recordings if r.machine == machine) * WINDOW_SECONDS / 3600.0)


def _rows(entry: Entry, calibration: str, view: int, left_out_fold, recordings, thresholds: dict) -> list[dict]:
    out = []
    for mac, th in thresholds.items():
        row = dict(entry=entry.name, configuration=entry.configuration, fault_class=entry.fault_class, rule=entry.rule,
                   machine=mac, calibration=calibration, view=view, left_out_fold=left_out_fold,
                   training_recordings=sum(1 for r in recordings if r.machine == mac), clean_hours=_clean_hours(recordings, mac))
        row.update({f"threshold_{p}": float(v) for p, v in zip(POINT_LABELS, th)})
        out.append(row)
    return out


def check_left_out(data: BenchData, leave_out: list[str]) -> None:
    runs = {d["run"] for d in data.doc["recordings"].values()}
    missing = [r for r in leave_out if r not in runs]
    if missing:
        raise SystemExit(f"{data.entry.key}: the runs to leave out are not in the bench file: {', '.join(missing)}")


def entry_thresholds(data: BenchData, leave_out: list[str] | None = None) -> pd.DataFrame:
    """The thresholds of every calibration of the entry, one row per (calibration, view, left-out fold, machine)."""
    entry, ctx = data.entry, data.context()
    rows = []
    for rep in data.repetitions[:1]:
        for k in range(FOLDS):
            training, _ = data.view(rep, k)
            rows += _rows(entry, FOUR, k, "", training, calibrate(training, ctx))
            for t in sorted({r.fold for r in training}):
                fit_on = [r for r in training if r.fold != t]
                rows += _rows(entry, THREE, k, t, fit_on, calibrate(fit_on, ctx))
            if leave_out:
                fit_on = [r for r in training if r.run not in leave_out]
                rows += _rows(entry, WITHOUT, k, "", fit_on, calibrate(fit_on, ctx))
    return pd.DataFrame(rows)


def stability(thresholds: pd.DataFrame) -> pd.DataFrame:
    """Over the calibrations of a kind, for every entry, machine and nominal rate: the smallest, the median and the
    largest threshold and the ratio of the largest to the smallest."""
    out = []
    for (entry, calibration, machine), g in thresholds.groupby(["entry", "calibration", "machine"], sort=False):
        for p, rate in zip(POINT_LABELS, NOMINAL_RATES):
            v = g[f"threshold_{p}"].to_numpy(float)
            lo, hi = float(np.min(v)), float(np.max(v))
            out.append(dict(entry=entry, configuration=g.configuration.iloc[0], rule=g.rule.iloc[0], calibration=calibration,
                            machine=machine, point=p, nominal_rate=float(rate), calibrations=len(v), smallest=lo,
                            median=float(np.median(v)), largest=hi, ratio=hi / lo if lo > 0 else np.nan))
    S = pd.DataFrame(out)
    S["_m"] = S.machine.map(MACHINE_ORDER.index)
    return S.sort_values(["entry", "calibration", "_m", "nominal_rate"], kind="stable").drop(columns="_m").reset_index(drop=True)


def detected(data: BenchData, leave_out: list[str]) -> pd.DataFrame:
    """The faults of the class of the entry detected at every nominal rate (whatever node is ranked first), and the false
    alarms per clean hour, with the four-fold calibration and with the one without the runs left out, per machine; the
    judged recordings are the same in both."""
    entry, ctx = data.entry, data.context()
    out = []
    for calibration in (FOUR, WITHOUT):
        rows = []
        for k in range(FOLDS):
            training, judged = data.view(data.repetitions[0], k)
            if calibration == WITHOUT:
                training = [r for r in training if r.run not in leave_out]
            counts, _ = fit_and_judge(FixedThresholds, {}, training, judged, ctx, entry.fault_class == "slow_drift")
            rows += recording_rows(entry.name, entry.fault_class, entry.reference, data.repetitions[0], k, [r.judged for r in judged], counts)
        R = pd.DataFrame(rows)
        for mac in MACHINE_ORDER:
            g = R[R.machine == mac]
            if not len(g):
                continue
            ev = g[g.event.astype(bool)]
            for p in POINT_LABELS:
                out.append(dict(entry=entry.name, calibration=calibration, machine=mac, point=p, faults=len(ev),
                                detected=int(ev[f"caught_{p}"].astype(bool).sum()) if len(ev) else 0,
                                false_alarms=float(g[f"episodes_{p}"].sum()), clean_hours=float(g.clean_hours.sum()),
                                false_alarms_per_hour=float(g[f"episodes_{p}"].sum() / g.clean_hours.sum())))
    return pd.DataFrame(out)


def clean_peaks(data: BenchData) -> pd.DataFrame:
    """For every judged recording: the largest decision score of the rule of the entry on its clean windows."""
    entry = data.entry
    out = []
    for k in range(FOLDS):
        for r in data.view(data.repetitions[0], k)[1]:
            clean = np.asarray(r.clean, bool)
            x = decision_score(r.scores, entry.rule)
            out.append(dict(entry=entry.name, machine=r.machine, fold=int(r.fold), run=r.run,
                            largest_clean_decision_score=float(np.where(clean, x, -np.inf).max()) if clean.any() else np.nan))
    P = pd.DataFrame(out)
    P["_m"] = P.machine.map(MACHINE_ORDER.index)
    P = P.sort_values(["_m", "largest_clean_decision_score"], ascending=[True, False], kind="stable").drop(columns="_m")
    P["rank_in_machine"] = P.groupby("machine").cumcount() + 1
    return P.reset_index(drop=True)


# ---------------------------------------------------------------------------------------------------------- the tables
def _name(configuration: str) -> str:
    """The name of the detector in the paper, or the configuration where the paper does not name it."""
    from ros2_anomaly.reports import paper_names
    if configuration not in paper_names.DETECTORS:
        return configuration
    model, config = paper_names.paper_name(configuration)
    return f"{model}, {config}" if config else model


def _tex(s: str) -> str:
    return s.replace("_", r"\_").replace("%", r"\%")


def _span(lo: float, hi: float, digits: int) -> str:
    return f"{lo:.{digits}f}--{hi:.{digits}f}"


def stability_table(S: pd.DataFrame, entries: list[Entry]) -> str:
    """The thresholds for one false alarm per hour over the calibrations: smallest--largest (ratio), per machine."""
    lines = [r"\begin{tabular}{@{}l l l r r r@{}}", r"\toprule",
             r"Entry & Rule & Calibration & " + " & ".join(MACHINE_TEXT[m] for m in MACHINE_ORDER) + r" \\", r"\midrule"]
    for i, e in enumerate(entries):
        for j, calibration in enumerate((FOUR, THREE)):
            cells = []
            for m in MACHINE_ORDER:
                x = S[(S.entry == e.name) & (S.calibration == calibration) & (S.machine == m) & (S.point == TABLE_POINT)]
                cells.append(f"{_span(x.smallest.iloc[0], x.largest.iloc[0], 2)} ({x.ratio.iloc[0]:.2f})" if len(x) else "--")
            head = [_tex(_name(e.configuration)), RULE_TEXT[e.rule]] if j == 0 else ["", ""]
            lines.append(" & ".join(head + [CALIBRATION_TEXT[calibration]] + cells) + r" \\")
        if i < len(entries) - 1:
            lines.append(r"\addlinespace[1.5pt]")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}", ""])


def strictest_table(thresholds: pd.DataFrame, D: pd.DataFrame, entries: list[Entry]) -> str:
    """The strictest thresholds (one false alarm every six hours) over the five views, smallest--largest, with every
    training recording and without the runs left out, the faults of the class detected there and the false alarms per
    clean hour, on the same judged recordings."""
    lines = [r"\begin{tabular}{@{}l l l r r r@{}}", r"\toprule",
             r"Entry & Calibrated on & & " + " & ".join(MACHINE_TEXT[m] for m in MACHINE_ORDER) + r" \\", r"\midrule"]
    for i, e in enumerate(entries):
        for j, calibration in enumerate((FOUR, WITHOUT)):
            T = thresholds[(thresholds.entry == e.name) & (thresholds.calibration == calibration)]
            th, det, fa = [], [], []
            for m in MACHINE_ORDER:
                v = T[T.machine == m][f"threshold_{STRICT_POINT}"].to_numpy(float)
                th.append(_span(v.min(), v.max(), 1) if len(v) else "--")
                d = D[(D.entry == e.name) & (D.calibration == calibration) & (D.machine == m) & (D.point == STRICT_POINT)]
                det.append(f"{int(d.detected.iloc[0])}/{int(d.faults.iloc[0])}" if len(d) and int(d.faults.iloc[0]) else "--")
                fa.append(f"{d.false_alarms_per_hour.iloc[0]:.2f}" if len(d) else "--")
            name = _tex(_name(e.configuration)) + f" ({RULE_TEXT[e.rule]})" if j == 0 else ""
            what = "every recording" if calibration == FOUR else "without the runs left out"
            lines.append(" & ".join([name, what, "threshold"] + th) + r" \\")
            lines.append(" & ".join(["", "", "detected"] + det) + r" \\")
            lines.append(" & ".join(["", "", "false per h"] + fa) + r" \\")
        if i < len(entries) - 1:
            lines.append(r"\addlinespace[1.5pt]")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}", ""])


def run(data_folder: Path, entries: list[Entry], out: Path, leave_out: list[str] | None = None, table: bool = False) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    T, D, P = [], [], []
    for e in entries:
        data = BenchData(e, Path(data_folder))
        if leave_out:
            check_left_out(data, leave_out)
        t = entry_thresholds(data, leave_out)
        T.append(t)
        if leave_out:
            D.append(detected(data, leave_out))
            P.append(clean_peaks(data))
    T = pd.concat(T, ignore_index=True)
    S = stability(T)
    T.to_csv(out / "thresholds.csv", index=False)
    S.to_csv(out / "stability.csv", index=False)
    if leave_out:
        D, P = pd.concat(D, ignore_index=True), pd.concat(P, ignore_index=True)
        D.to_csv(out / "detected.csv", index=False)
        P.to_csv(out / "clean_peaks.csv", index=False)
        (out / "left_out.txt").write_text("\n".join(leave_out) + "\n")
    if table:
        (out / "tab_threshold_stability.tex").write_text(stability_table(S, entries))
        if leave_out:
            (out / "tab_strictest_thresholds.tex").write_text(strictest_table(T, D, entries))
    return dict(thresholds=T, stability=S)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ros2_anomaly.reproduce.threshold_stability", description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, type=Path, help="folder of development bench files (scores/, boots.json)")
    ap.add_argument("--entry", required=True, action="append", help="MODEL:CLASS:RULE, judged with the sliding reference window")
    ap.add_argument("--leave-out", nargs="+", default=None, metavar="RUN", help="runs left out of a second four-fold calibration")
    ap.add_argument("--table", action="store_true", help="also write the LaTeX tables of the supplementary material")
    ap.add_argument("--out", required=True, type=Path, help="a new output folder")
    a = ap.parse_args(argv)
    entries = [parse_entry(x) for x in a.entry]
    r = run(a.data, entries, a.out, a.leave_out, a.table)
    S = r["stability"]
    for x in S[S.point == TABLE_POINT].itertuples():
        print(f"{x.entry} {x.calibration} {x.machine}: {x.smallest:.2f} to {x.largest:.2f}, ratio {x.ratio:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
