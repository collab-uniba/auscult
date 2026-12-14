"""Equivalent false episodes and the judgement of one recording, as the meter of the launch counts them.

On the clean rows a sequence of D rows in alarm costs ceil(D/12) false episodes (an alarm that triggers costs one
episode per trigger). A fault is caught when an alarm starts in a row with t1 > start and t0 <= end + 30 s; a
saturation is caught when the first alarm comes at least 600 s before the near death. The node is right when, at the
row of the alarm, the rank of the culprit process in the ranking of the detector is within the culprit rank limit
(evaluation.culprit_rank; for a saturation where the detector does not attribute, the answer of the common
attributor). Per machine the area uses the operating points averaged over the repetitions; the value of an entry is the
harmonic mean of the areas of its machines.
"""
from __future__ import annotations

from dataclasses import dataclass, fields as _fields
from typing import Sequence

import numpy as np
import pandas as pd

from ros2_anomaly.evaluation import culprit_rank
from ros2_anomaly.evaluation.area import MACHINES, harmonic_mean, log_area
from ros2_anomaly.evaluation.operating_points import NOMINAL_RATES, POINT_LABELS, WINDOW_SECONDS, EPISODE_ROWS

TOLERANCE_S = 30.0
LEAD_S = 600.0
SATURATION_TYPES = frozenset({"saturate_cpu", "saturate_mem", "saturate_cpu_shadow", "saturate_mem_shadow"})
RECORDING_COLUMNS = (("entry", "fault_class", "reference", "repetition", "fold", "machine", "boot", "run", "long_clean", "event",
                      "clean_rows", "clean_hours")
                     + tuple(f"{q}_{p}" for p in POINT_LABELS for q in ("episodes", "alarm_rows", "caught", "right_node", "delay")))


def equivalent_episodes(B) -> np.ndarray:
    """B: boolean (points, rows), true where the row is clean and in alarm. Sum of ceil(D/12) over the sequences."""
    B = np.atleast_2d(B)
    idx = np.arange(B.shape[1])
    last_false = np.maximum.accumulate(np.where(~B, idx[None, :], -1), axis=1)
    return (B & ((idx[None, :] - last_false - 1) % EPISODE_ROWS == 0)).sum(1).astype(float)


def right_node_from_rank(rank, limit: int | None = None) -> np.ndarray:
    """Per row: the culprit process is ranked within the limit (the culprit rank limit of the process when none is
    given; a missing rank is not)."""
    return culprit_rank.right_node(rank, limit)


@dataclass
class JudgedRecording:
    """The truth of one judged recording; it never reaches the threshold method.

    start_s, end_s: start and end of the fault; near_death_s: the near death of a saturation (nan if none); t0, t1:
    start and end of every row in seconds; clean: the clean rows; right_node: per row, whether an alarm there has the
    right node; fault: the rows of the fault (optional). build() computes event, zone and near-death zone."""
    run: str
    machine: str
    fold: int
    boot: str
    fault_class: str | None
    run_type: str
    long_clean: bool
    start_s: float
    end_s: float
    near_death_s: float
    t0: np.ndarray
    t1: np.ndarray
    clean: np.ndarray
    right_node: np.ndarray
    fault: np.ndarray | None = None
    event: bool = False
    zone: np.ndarray | None = None
    zone_idx: np.ndarray | None = None
    near_death_idx: np.ndarray | None = None

    @property
    def n(self) -> int:
        return len(self.t1)

    @classmethod
    def build(cls, *, slow_drift: bool, judged_class: str, **fields) -> "JudgedRecording":
        """The recording judged for `judged_class`: it counts as an event when it is a fault of that class (for the slow
        drift, a saturation); the zone holds the rows where an alarm onset is a catch, the near-death zone the rows
        before the near death."""
        for computed in ("event", "zone", "zone_idx", "near_death_idx"):
            if computed in fields:
                raise TypeError(f"{computed} is computed by build()")
        r = cls(**fields)
        r.event = (not r.long_clean) and ((r.run_type in SATURATION_TYPES) if slow_drift else (r.fault_class == judged_class))
        if r.long_clean:
            r.zone = np.zeros(r.n, bool)
            near = np.zeros(r.n, bool)
        else:
            r.zone = (r.t1 > r.start_s) & (r.t0 <= r.end_s + TOLERANCE_S)
            near = (r.t1 > r.start_s) & (r.t1 <= r.near_death_s) if np.isfinite(r.near_death_s) else np.zeros(r.n, bool)
        r.zone_idx, r.near_death_idx = np.flatnonzero(r.zone), np.flatnonzero(near)
        return r


JUDGED_RECORDING_FIELDS = tuple(f.name for f in _fields(JudgedRecording))


def judge_recording(rec: JudgedRecording, alarms, trigger: bool, slow_drift: bool) -> dict:
    """The counts of the meter on one recording. alarms: boolean (points, rows); trigger: every true value is a trigger
    (one episode each) instead of a level. Returns vectors per point: episodes, alarm_rows and, for an event, caught,
    right_node, delay (and lead for the slow drift)."""
    A = np.asarray(alarms, bool)
    P = A.shape[0]
    B = A & rec.clean[None, :]
    o = dict(episodes=(B.sum(1).astype(float) if trigger else equivalent_episodes(B)), alarm_rows=B.sum(1).astype(float))
    if not rec.event:
        return o
    on = A if trigger else (A & ~np.c_[np.zeros(P, bool), A[:, :-1]])
    has = np.zeros(P, bool)
    first = np.zeros(P, int)
    if len(rec.zone_idx):
        Z = on[:, rec.zone_idx]
        has = Z.any(1)
        first = rec.zone_idx[Z.argmax(1)]
    if slow_drift:
        caught = np.zeros(P, bool)
        lead = np.full(P, np.nan)
        delay = np.full(P, np.nan)
        if len(rec.near_death_idx):
            Q = on[:, rec.near_death_idx]
            hq = Q.any(1)
            iq = rec.near_death_idx[Q.argmax(1)]
            lead = np.where(hq, rec.near_death_s - rec.t1[iq], np.nan)
            caught = hq & (np.nan_to_num(lead, nan=-1.0) >= LEAD_S)
            delay = np.where(caught, rec.t1[iq] - rec.start_s, np.nan)
        right = caught & has & rec.right_node[first]
        o.update(caught=caught, right_node=right, delay=delay, lead=lead)
    else:
        o.update(caught=has, right_node=has & rec.right_node[first], delay=np.where(has, rec.t1[first] - rec.start_s, np.nan))
    return o


def recording_rows(entry: str, fault_class: str, reference: str, repetition: int, fold: int,
                   recs: Sequence[JudgedRecording], judged: Sequence[dict]) -> list[dict]:
    """The rows of the per-recording table (columns RECORDING_COLUMNS) for the recordings of one fold."""
    out = []
    for r, o in zip(recs, judged):
        row = dict(entry=entry, fault_class=fault_class, reference=reference, repetition=repetition, fold=fold, machine=r.machine,
                   boot=r.boot, run=r.run, long_clean=r.long_clean, event=r.event, clean_rows=int(r.clean.sum()),
                   clean_hours=float(r.clean.sum() * WINDOW_SECONDS / 3600.0))
        for j, p in enumerate(POINT_LABELS):
            row[f"episodes_{p}"] = float(o["episodes"][j])
            row[f"alarm_rows_{p}"] = float(o["alarm_rows"][j])
            if r.event:
                row[f"caught_{p}"] = bool(o["caught"][j])
                row[f"right_node_{p}"] = bool(o["right_node"][j])
                row[f"delay_{p}"] = float(o["delay"][j])
        out.append(row)
    return out


def per_machine(table: pd.DataFrame) -> pd.DataFrame:
    """From the per-recording table of one entry to one row per machine: area, area without the node, and per point the
    false episodes per hour realised, the share of clean time in alarm, catches, catches with the right node, median
    delay. The points are averaged over the repetitions before the area."""
    out = []
    order = sorted(table.machine.unique(), key=lambda x: (MACHINES.index(x) if x in MACHINES else len(MACHINES), x))
    for m in order:                          # machines in the order tiago, tiago_pro, simulation
        g = table[table.machine == m]
        ev = g[g.event]
        if not len(ev):
            continue
        row = dict(machine=m, repetitions=int(g.repetition.nunique()), clean_hours=float(g.clean_hours.sum() / g.repetition.nunique()),
                   faults=float(len(ev) / g.repetition.nunique()), recordings=int(g.run.nunique()))
        x, y, yr = [], [], []
        for p in POINT_LABELS:
            xr = g.groupby("repetition").apply(lambda q: q[f"episodes_{p}"].sum() / q.clean_hours.sum(), include_groups=False)
            yn = ev.groupby("repetition")[f"right_node_{p}"].mean()
            yd = ev.groupby("repetition")[f"caught_{p}"].mean()
            x.append(float(xr.mean()))
            y.append(float(yn.mean()))
            yr.append(float(yd.mean()))
            row[f"false_alarms_per_hour_{p}"] = x[-1]
            row[f"episodes_{p}"] = float(g[f"episodes_{p}"].sum() / g.repetition.nunique())
            row[f"alarm_time_share_{p}"] = float(g[f"alarm_rows_{p}"].sum() / g.clean_rows.sum())
            row[f"catches_{p}"] = float(ev[f"caught_{p}"].sum() / g.repetition.nunique())
            row[f"caught_right_node_{p}"] = float(ev[f"right_node_{p}"].sum() / g.repetition.nunique())
            rit = ev.loc[ev[f"caught_{p}"].astype(bool), f"delay_{p}"]
            row[f"median_delay_{p}"] = float(rit.median()) if len(rit) else np.nan
        row["area"] = float(log_area(x, y))
        row["area_without_node"] = float(log_area(x, yr))
        out.append(row)
    return pd.DataFrame(out)


def summary(table: pd.DataFrame, machines: pd.DataFrame | None = None) -> dict:
    """One row for the entry: harmonic and per-machine area, area without the node, counts at the point of one per
    hour, realised rate against nominal, time in alarm, delay."""
    M = per_machine(table) if machines is None else machines
    r = dict(entry=table.entry.iloc[0], fault_class=table.fault_class.iloc[0], reference=table.reference.iloc[0],
             area=harmonic_mean(M.area), area_without_node=harmonic_mean(M.area_without_node))
    for m in M.itertuples():
        r[f"area_{m.machine}"] = m.area
    for m in M.itertuples():
        r[f"caught_right_node_p1_{m.machine}"] = m.caught_right_node_p1
        r[f"catches_p1_{m.machine}"] = m.catches_p1
        r[f"faults_{m.machine}"] = m.faults
        r[f"false_alarms_per_hour_p1_{m.machine}"] = m.false_alarms_per_hour_p1
    for p, nom in zip(POINT_LABELS, NOMINAL_RATES):
        r[f"false_alarms_per_hour_{p}_median_over_machines"] = float(M[f"false_alarms_per_hour_{p}"].median())
        r[f"realized_over_nominal_{p}"] = float((M[f"false_alarms_per_hour_{p}"] / nom).median())
    r["alarm_time_share_p1"] = float(M.alarm_time_share_p1.mean())
    rit = M.median_delay_p1.to_numpy(float)
    r["median_delay_p1_s"] = float(np.median(rit[np.isfinite(rit)])) if np.isfinite(rit).any() else np.nan
    return r


# The columns of the judgement files whose public names differ from those of the evaluation core: the false episodes
# at every point. Every stage writes its per-recording files with the public names and reads them back with those of
# the core; a file that already has the names of the core reads back the same.
FILE_COLUMNS = {f"episodes_{p}": f"false_episodes_{p}" for p in POINT_LABELS}


def to_file_columns(table: pd.DataFrame) -> pd.DataFrame:
    return table.rename(columns=FILE_COLUMNS)


def from_file_columns(table: pd.DataFrame) -> pd.DataFrame:
    return table.rename(columns={v: k for k, v in FILE_COLUMNS.items()})


def read_recording_table(path) -> pd.DataFrame:
    """A per-recording table read back without losing digits."""
    return pd.read_csv(path, dtype={"entry": str, "machine": str}, float_precision="round_trip")
