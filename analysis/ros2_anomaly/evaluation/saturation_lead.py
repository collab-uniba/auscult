"""The lead of the warnings of the Slow Drift on the near death of the saturations.

The lead of a saturation at an operating point is the near death written by the injector minus the end of the window
of the first alarm after the start of the rise, as the judgement of a recording computes it (episodes.judge_recording).
Per model, procedure, machine and point the lead table gives: the saturations; warned_5min, warned_10min and
warned_15min, the saturations with an alarm at least 5, 10 and 15 minutes before the near death, averaged over the
repetitions (and the seeds, which count as repetitions); the chance of warned_10min as the meter of the launch computes
it, the sum over the saturations of 1 - exp(-lambda max(0, near death - 600 - start) / 3600), with lambda the false
alarms per hour of the calibration at the threshold in use; the false alarms per hour realised; the median lead and the
median delay from the start of the rise, in minutes, over the saturations warned at least 10 minutes ahead; the alarms
before the start of the rise (false alarms in the judged prologue of the saturations: they are already among the false
alarms, they are not lead).

The reading at equal false alarms compares, per model and machine, a base procedure (the fixed thresholds) at the
point of one false alarm per hour with the point of another procedure whose realised false alarms are the closest
from below (chosen on the rate, never on the lead).

Inputs are the extended per-recording tables of the judgements (one row per repetition, fold and recording, with the
columns of EXTENDED_COLUMNS); machines follow the order of area.MACHINES, models and procedures the order given by the
caller.
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import pandas as pd

from ros2_anomaly.evaluation.area import MACHINES
from ros2_anomaly.evaluation.operating_points import POINT_LABELS, WINDOW_SECONDS, candidate_rates

LEAD_MINUTES = (5, 10, 15)
CHANCE_MARGIN_S = 600.0             # the chance of warned_10min counts the rise up to 10 minutes before the near death
EQUAL_RATE_TOLERANCE = 1e-12
# ties in the false alarms of the reading at equal false alarms go to the points in this order (the order of the labels)
POINT_TIE_ORDER = ("p1", "p1over3", "p1over6", "p6")
EXTENDED_COLUMNS = (("entry", "repetition", "fold", "machine", "run", "long_clean", "event", "run_type", "rows", "clean_rows",
                     "start_s", "end_s", "t_near_death", "trigger")
                    + tuple(f"{q}_{p}" for p in POINT_LABELS
                            for q in ("false_episodes", "alarm_rows", "caught", "right_node", "lead", "calibration_rate")))
LEAD_COLUMNS = ("model", "procedure", "machine", "point", "saturations", "false_alarms_per_hour", "alarms_before_rise",
                "warned_5min", "warned_10min", "warned_15min", "chance_warned_10min", "median_lead_min", "median_delay_min")


def machine_order(machines: Sequence[str]) -> list[str]:
    """The machines in the order of area.MACHINES (others after them, by name)."""
    return sorted(set(machines), key=lambda m: (MACHINES.index(m) if m in MACHINES else len(MACHINES), m))


def extended_row(entry: str, repetition: int, fold: int, rec, judged: dict, trigger: bool, rates) -> dict:
    """The extended row of one judged recording (a JudgedRecording and the output of judge_recording): the counts per
    point, the lead of a saturation and the calibration rate at the thresholds of its machine (NaN where unknown)."""
    row = dict(entry=entry, repetition=repetition, fold=fold, machine=rec.machine, run=rec.run, long_clean=rec.long_clean,
               event=rec.event, run_type=rec.run_type, rows=rec.n, clean_rows=int(rec.clean.sum()), start_s=rec.start_s,
               end_s=rec.end_s, t_near_death=rec.near_death_s, trigger=trigger)
    for j, p in enumerate(POINT_LABELS):
        row[f"false_episodes_{p}"] = float(judged["episodes"][j])
        row[f"alarm_rows_{p}"] = float(judged["alarm_rows"][j])
        if rec.event:
            row[f"caught_{p}"] = bool(judged["caught"][j])
            row[f"right_node_{p}"] = bool(judged["right_node"][j])
            row[f"lead_{p}"] = float(judged.get("lead", np.full(len(POINT_LABELS), np.nan))[j])
        row[f"calibration_rate_{p}"] = float(rates[j]) if rates is not None else np.nan
    return row


def lead_rows(extended: pd.DataFrame, model: str | None = None, procedure: str | None = None) -> list[dict]:
    """The lead table of one judgement (one model or entry and one procedure): one row per machine with saturations and
    point. With model None the column is left out."""
    rows = []
    n_rep = extended.repetition.nunique()
    for machine in machine_order(extended.machine.unique()):
        em = extended[extended.machine == machine]
        ev = em[em.event.astype(bool)]
        if not len(ev):
            continue
        hours = em.clean_rows.sum() * WINDOW_SECONDS / 3600.0 / n_rep
        for p in POINT_LABELS:
            lead = ev[f"lead_{p}"].to_numpy(float)
            row = {} if model is None else dict(model=model)
            row.update(procedure=procedure, machine=str(machine), point=p, saturations=len(ev) / n_rep,
                       false_alarms_per_hour=float(em[f"false_episodes_{p}"].sum() / n_rep / hours),
                       alarms_before_rise=float(ev[f"false_episodes_{p}"].sum() / n_rep))
            for x in LEAD_MINUTES:
                row[f"warned_{x}min"] = float((np.nan_to_num(lead, nan=-1) >= 60 * x).sum() / n_rep)
            lam = ev[f"calibration_rate_{p}"].to_numpy(float)
            u = np.maximum(0.0, ev.t_near_death.to_numpy(float) - CHANCE_MARGIN_S - ev.start_s.to_numpy(float))
            row["chance_warned_10min"] = float(np.nansum(1 - np.exp(-lam * u / 3600.0)) / n_rep)
            ok = np.nan_to_num(lead, nan=-1) >= 600
            row["median_lead_min"] = float(np.median(lead[ok]) / 60) if ok.any() else np.nan
            delay = ev.t_near_death.to_numpy(float) - ev.start_s.to_numpy(float) - lead
            row["median_delay_min"] = float(np.median(delay[ok]) / 60) if ok.any() else np.nan
            rows.append(row)
    return rows


def lead_by_procedure(extended: pd.DataFrame, procedures: Sequence[str]) -> pd.DataFrame:
    """The lead table of one entry judged with several procedures (column «procedure» of the extended table)."""
    rows = []
    for proc in procedures:
        e = extended[extended.procedure == proc]
        if len(e):
            rows += lead_rows(e, None, proc)
    return pd.DataFrame(rows)


def equal_false_alarm_reading(lead: pd.DataFrame, base: str, others: Sequence[str],
                              model_rank: Callable[[str], object] | None = None) -> pd.DataFrame:
    """Per model and machine: the base procedure at the point of one false alarm per hour, and for every other procedure
    its point with the realised false alarms closest from below to those of the base (ties to the order of
    POINT_TIE_ORDER), with its saturations warned 10 and 15 minutes ahead, median lead and chance. Models in the order
    of model_rank (by name without it), machines in the order of area.MACHINES."""
    rank = model_rank or (lambda m: m)
    tie = {p: i for i, p in enumerate(POINT_TIE_ORDER)}
    out = []
    for model in sorted(lead.model.unique(), key=rank):
        gm = lead[lead.model == model]
        for machine in machine_order(gm.machine.unique()):
            g = gm[gm.machine == machine]
            o = g[(g.procedure == base) & (g.point == "p1")]
            if not len(o):
                continue
            o = o.iloc[0]
            d = {"model": model, "machine": machine, "saturations": o.saturations,
                 f"false_alarms_per_hour_{base}_p1": o.false_alarms_per_hour,
                 f"warned_10min_{base}_p1": o.warned_10min, f"warned_15min_{base}_p1": o.warned_15min,
                 f"chance_warned_10min_{base}_p1": o.chance_warned_10min,
                 f"median_lead_min_{base}_p1": o.median_lead_min}
            for proc in others:
                q = g[(g.procedure == proc) & (g.false_alarms_per_hour <= o.false_alarms_per_hour + EQUAL_RATE_TOLERANCE)]
                if len(q):
                    b = (q.assign(_tie=q.point.map(tie))
                         .sort_values(["false_alarms_per_hour", "_tie"], ascending=[False, True]).iloc[0])
                    d.update({f"{proc}_point": b.point, f"{proc}_false_alarms_per_hour": b.false_alarms_per_hour,
                              f"{proc}_warned_10min": b.warned_10min, f"{proc}_warned_15min": b.warned_15min,
                              f"{proc}_median_lead_min": b.median_lead_min, f"{proc}_chance_warned_10min": b.chance_warned_10min})
                else:
                    d.update({f"{proc}_point": None, f"{proc}_warned_10min": 0.0})
            out.append(d)
    return pd.DataFrame(out)


def rate_at_thresholds(clean: Sequence[np.ndarray], rule: str, thresholds, k: float) -> list[float]:
    """The false episodes per hour on the clean calibration sequences at each given threshold of the fixed thresholds
    (the lambda of the chance of warned_10min): the rate of the lowest candidate threshold at or above it; 0 for a threshold that
    is not finite or without candidates."""
    cand, rate = candidate_rates(clean, rule, k)
    out = []
    for x in np.asarray(thresholds, float):
        if not np.isfinite(x) or not len(cand):
            out.append(0.0)
        else:
            j = min(int(np.searchsorted(cand, x, side="left")), len(cand) - 1)
            out.append(float(rate[j]))
    return out
