"""The Theil-Sen slope with the betting outside the development boots: its cells in the tables of the held-out sessions.

The judgements come from the held-out side of the betting (reproduce/drift_betting.held_out_betting): the Theil-Sen slope
over 30 windows of the CPU, judged with the betting (one repetition per seed) and with the fixed thresholds of its rule
(the cumulative sum) on the held-out sessions as one set. Nothing is scored or judged here.

On the held-out sessions both procedures go through the tables of the held-out sessions (evaluation/held_out_tables.py:
sums per boot, area per machine, harmonic mean over the machines with faults; groups S, D and their union). The measures
at k of the betting use, for every seed, the log of the mean capital without restart as the score of every window: a
positive for every saturation (not a long clean run), the largest score over the last 12 windows between the fault start
and 600 s before the near death; a negative for every block of 12 clean rows of every run; the positive is true when the
run is caught with the right node at the most severe point that catches it. Per machine the mean over the seeds of the
three measures corrected for chance, then the mean over the machines with a measure.

Writes the macros \\sdf* and the row of the Theil-Sen slope in the table of the held-out sessions (held-out sessions as
one set) in the number formats of the paper.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.evaluation import held_out_tables as H
from ros2_anomaly.evaluation.area import MACHINES
from ros2_anomaly.evaluation.measures_at_k import corrected_for_chance
from ros2_anomaly.evaluation.operating_points import POINT_LABELS as POINTS
from ros2_anomaly.reproduce.held_out_union import MEAN, SATURATIONS, count_text, mk, r0

BETTING, CUMULATIVE_SUM = "betting", "fixed_thresholds"
UNITS = {CUMULATIVE_SUM: "theil_sen_cumulative_sum", BETTING: "theil_sen_betting"}
STRETCH_ROWS, LEAD_S = 12, 600.0
MACHINE_WORD = {"tiago": "Tiago", "tiago_pro": "Pro", "simulation": "Sim"}


def _bool(s):
    return H.as_bool(s)


def read_judgement(path) -> pd.DataFrame:
    """A per-recording table of the held-out side of the betting."""
    R = pd.read_csv(path, low_memory=False, dtype={"machine": str})
    return R.rename(columns={f"false_episodes_{p}": f"episodes_{p}" for p in POINTS})


def closed_cells(R: pd.DataFrame, resamples: int = H.RESAMPLES, seed: int = H.SEED):
    """The rows of the two procedures on the held-out sessions per group (S, D, union) and per machine, with the group of
    every boot from the table (columns machine, boot, group)."""
    group_of = {}
    for m, b, g in zip(R.machine.astype(str), R.boot, R.group):
        if group_of.setdefault((m, b), g) != g:
            raise ValueError(f"boot {b} of {m} in two groups")
    units = [H.Unit(id=UNITS[p], fault_class="slow_drift", role="entry", table=R[R.procedure == p].drop(columns=["procedure", "group"]))
             for p in (CUMULATIVE_SUM, BETTING)]
    T, PM, _cf, boots, problems = H.tables(units, group_of, resamples, seed)
    if problems:
        raise ValueError(problems)
    return T, PM, boots


def right_runs(R: pd.DataFrame) -> dict:
    """{repetition: runs caught with the right node at the most severe point that catches them}."""
    out = {}
    for x in R[_bool(R.event)].itertuples():
        for p in POINTS:
            if bool(_bool(pd.Series([getattr(x, f"caught_{p}")])).iloc[0]):
                if bool(_bool(pd.Series([getattr(x, f"right_node_{p}")])).iloc[0]):
                    out.setdefault(int(x.repetition), set()).add(str(x.run))
                break
    return out


def objects(recordings: dict, values_of, right: dict) -> pd.DataFrame:
    """The objects of the measures at k (repetition, machine, run, is_fault, true_positive, score). values_of(run): the
    [(repetition, score per window)] of a run; recordings: {run: recording of the road (window, t1, clean, machine,
    long_clean, run_type, start_s, near_death_s)}."""
    rows = []
    for run, d in recordings.items():
        w, t1 = np.asarray(d["window"]), np.asarray(d["t1"], float)
        ip = np.flatnonzero(np.asarray(d["clean"], bool))
        nb = len(ip) // STRETCH_ROWS
        for rep, x in values_of(run):
            m = str(d["machine"])
            if nb:
                for v in x[ip[:nb * STRETCH_ROWS]].reshape(nb, STRETCH_ROWS).max(1):
                    rows.append((rep, m, run, 0, 0, float(v)))
            if d["long_clean"] or d["run_type"] not in SATURATIONS:
                continue
            pp = np.zeros(len(w), bool)
            ok = (t1 > d["start_s"]) & (t1 <= d["near_death_s"] - LEAD_S)
            if ok.any():
                pp = ok & (w >= w[ok].max() - (STRETCH_ROWS - 1))
            v = float(x[pp].max()) if pp.any() else -np.inf
            rows.append((rep, m, run, 1, int(run in right.get(rep, set())), v))
    og = pd.DataFrame(rows, columns=["repetition", "machine", "run", "is_fault", "true_positive", "score"])
    og["score"] = og.score.replace(-np.inf, -1e300).replace(np.inf, 1e300)
    return og


def measures_per_machine(og: pd.DataFrame) -> dict:
    """Per machine (in the order of the machines): the mean over the repetitions of the three measures corrected for
    chance with the culprit condition and with the order only, and the mean counts."""
    out = {}
    for m in [x for x in MACHINES if x in set(og.machine)]:
        gm = og[og.machine == m]
        vn, vo, cnt = [], [], []
        for _, q in gm.groupby("repetition"):
            sc, pos, tp = q.score.to_numpy(float), q.is_fault.to_numpy(), q.true_positive.to_numpy()
            vn.append(corrected_for_chance(sc, pos, tp, scale="percent"))
            vo.append(corrected_for_chance(sc, pos, pos, scale="percent"))
            cnt.append((int(pos.sum()), int(tp.sum()), int((pos == 0).sum())))
        r = {f"{n}_node": float(np.mean([d[n] for d in vn])) for n in ("AUF1", "AUP", "AUR")}
        r.update({f"{n}_order": float(np.mean([d[n] for d in vo])) for n in ("AUF1", "AUP", "AUR")})
        r.update(positives=float(np.mean([c[0] for c in cnt])), positives_right_node=float(np.mean([c[1] for c in cnt])),
                 negatives=float(np.mean([c[2] for c in cnt])), repetitions=len(cnt))
        out[m] = r
    return out


def mean_over_machines(pm: dict) -> dict:
    r = {}
    for n in ("AUF1_node", "AUP_node", "AUR_node", "AUF1_order", "AUP_order", "AUR_order"):
        v = [x[n] for x in pm.values() if x[n] == x[n]]
        r[n] = float(np.mean(v)) if v else np.nan
    r["machines_with_measure"] = int(sum(x["AUF1_node"] == x["AUF1_node"] for x in pm.values()))
    for n in ("positives", "positives_right_node", "negatives"):
        r[n] = float(sum(x[n] for x in pm.values()))
    return r


def betting_measures(R: pd.DataFrame, recordings: dict, statistic: dict) -> tuple[dict, dict]:
    """The measures at k of the betting on the held-out sessions: statistic {(seed, run): log of the mean capital}."""
    B = R[R.procedure == BETTING]
    seeds = sorted({s for s, _ in statistic})
    og = objects(recordings, lambda run: [(s, np.asarray(statistic[(s, run)], float)) for s in seeds], right_runs(B))
    pm = measures_per_machine(og)
    return pm, mean_over_machines(pm)


def row_text(t, me) -> str:
    """Detected | False per h | Harmonic | T / P / S | AUF1 | AUP | AUR."""
    return " | ".join([f"{count_text(t.right_p1)}/{count_text(t.faults)}", f"{t.false_p1 / t.clean_hours:.2f}", mk(t.area_machines_with_faults),
                       " / ".join(str(r0(t[f"area_{m}"])) for m in MACHINES), mk(me["AUF1_node"]), mk(me["AUP_node"]), mk(me["AUR_node"])])


def signed(x) -> str:
    return str(r0(x)) if x >= 0 else "-" + str(r0(-x))


def rows_and_macros(T: pd.DataFrame, PM: pd.DataFrame, me: dict) -> dict:
    """The macros \\sdf* (name, value, meaning) and the row of the table of the held-out sessions."""
    def t(uid, g):
        return T[(T.id == UNITS[uid]) & (T.group == g)].iloc[0]
    U, Ucu, S, D = t(BETTING, "union"), t(CUMULATIVE_SUM, "union"), t(BETTING, "S"), t(BETTING, "D")
    pmu = {m: PM[(PM.id == UNITS[BETTING]) & (PM.group == "union") & (PM.machine == m)].iloc[0] for m in MACHINES}
    one = "held-out sessions as one set, Theil-Sen slope with the betting"
    M = [("sdfDriftFiveCaught", count_text(U.right_p1), f"saturations caught at one false alarm per hour with the culprit criterion, mean over the four seeds; {one}"),
         ("sdfDriftFiveFaults", count_text(U.faults), f"saturations; {one}"),
         ("sdfDriftFiveFalse", count_text(U.false_p1), f"false alarms at one per hour, mean over the seeds; {one}"),
         ("sdfDriftFiveHours", f"{U.clean_hours:.1f}", f"clean hours; {one}"),
         ("sdfDriftFiveFalseRate", f"{U.false_p1 / U.clean_hours:.2f}", f"false alarms per hour at one; {one}"),
         ("sdfDriftFiveArea", mk(U.area_machines_with_faults), f"area, harmonic mean over the three machines; {one}"),
         ("sdfDriftFiveAreaTiago", str(r0(U.area_tiago)), f"area on the TIAGo; {one}"),
         ("sdfDriftFiveAreaPro", str(r0(U.area_tiago_pro)), f"area on the TIAGo Pro; {one}"),
         ("sdfDriftFiveAreaSim", str(r0(U.area_simulation)), f"area in simulation; {one}"),
         ("sdfDriftFiveAUFone", signed(me["AUF1_node"]), f"AUF1@k with the node, mean over the machines, signed; {one}"),
         ("sdfDriftFiveAUP", signed(me["AUP_node"]), f"AUP@k with the node, signed; {one}"),
         ("sdfDriftFiveAUR", signed(me["AUR_node"]), f"AUR@k with the node, signed; {one}")]
    for m in MACHINES:
        M.append((f"sdfDriftFiveCaught{MACHINE_WORD[m]}", count_text(pmu[m].right_p1), f"saturations caught on {m} (of {count_text(pmu[m].faults)}); {one}"))
    M += [("sdfDriftFiveSealedFalseRate", f"{S.false_p1 / S.clean_hours:.2f}", "false alarms per hour on the sealed boots, betting"),
          ("sdfDriftFiveDivisionFalseRate", f"{D.false_p1 / D.clean_hours:.2f}", "false alarms per hour on the division test, betting"),
          ("sdfDriftFiveCuCaught", count_text(Ucu.right_p1), "saturations caught with the cumulative sum, held-out sessions as one set"),
          ("sdfDriftFiveCuFalseRate", f"{Ucu.false_p1 / Ucu.clean_hours:.2f}", "false alarms per hour with the cumulative sum, held-out sessions as one set")]
    names = [x[0] for x in M]
    if len(set(names)) != len(names):
        raise ValueError("a macro written twice")
    row_v = (f" & Theil-Sen slope & 30 windows, CPU & {count_text(U.right_p1)}/{count_text(U.faults)} & {U.false_p1 / U.clean_hours:.2f} & "
             f"{mk(U.area_machines_with_faults)} & {r0(U.area_tiago)} / {r0(U.area_tiago_pro)} / {r0(U.area_simulation)} & "
             f"{mk(me['AUF1_node'])} & {mk(me['AUP_node'])} & {mk(me['AUR_node'])} \\\\\n")
    return dict(macros=M, row_table_V=row_v)


def write(closed: Path, recordings: dict, statistic: dict, out: Path) -> dict:
    """closed: the per-recording table on the held-out sessions; writes cells.csv, measures_at_k.csv,
    numbers_drift_held_out.tex, macro_meanings.csv and row_table_V_theil_sen.tex under out."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    R = read_judgement(closed)
    T, PM, boots = closed_cells(R)
    pm, me = betting_measures(R, recordings, statistic)
    o = rows_and_macros(T, PM, me)
    T.to_csv(out / "cells.csv", index=False)
    PM.to_csv(out / "per_machine.csv", index=False)
    pd.DataFrame([dict(machine=m, **r) for m, r in pm.items()] + [dict(machine=MEAN, **me)]).to_csv(out / "measures_at_k.csv", index=False)
    (out / "numbers_drift_held_out.tex").write_text("".join(f"\\newcommand{{\\{n}}}{{{v}}}\n" for n, v, _ in o["macros"]))
    pd.DataFrame(o["macros"], columns=["macro", "value", "meaning"]).to_csv(out / "macro_meanings.csv", index=False)
    (out / "row_table_V_theil_sen.tex").write_text(o["row_table_V"])
    return dict(macros=len(o["macros"]), boots=boots)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ros2_anomaly.reproduce.held_out_drift", description=__doc__.split("\n")[0])
    ap.add_argument("--closed", required=True, help="per-recording table of the held-out sessions")
    ap.add_argument("--road", required=True, help="pickle {recordings: {run: recording}} of the held-out sessions")
    ap.add_argument("--statistic", required=True, help="pickle {(seed, run): log of the mean capital per window}")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    import pickle
    road = pickle.load(open(a.road, "rb"))
    stat = pickle.load(open(a.statistic, "rb"))
    print(json.dumps(write(Path(a.closed), road["recordings"], stat, Path(a.out)), default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
