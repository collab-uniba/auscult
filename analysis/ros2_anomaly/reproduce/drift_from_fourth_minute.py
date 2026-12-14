"""The Slow Drift judged from the fourth minute: no clue from where the reference of the recording ends.

Every recording is judged from window FIRST_WINDOW, the first that starts 240 s after the start of the recording (the
point where the moving reference of 24 windows of the bench starts), to the last window of the launch. The score of
the time to exhaustion is m2() of the bench (bench/s_S4_machine.py) on the machine series global_cpu_pct and
global_ram_avail_mb read as the launch read them on the first protocol (bench/i_input_variants.matrices); on the windows
already judged by the launch it is the same score, bit for bit. Clean and fault rows follow the bench: a clean row ends
before the fault starts, a fault row is covered by the fault for at least half of its length.

Judged from the fourth minute: the time to exhaustion with the betting at the theoretical threshold and a cold start
(every capital at 1 at window FIRST_WINDOW, so the seed does not matter), with its p-values against the clean windows of
the training recordings of the same machine taken from the same window; the fixed thresholds of the launch with the rule
of the unit, fitted on the same clean windows; and two clocks, the onset clock (one trigger at window FIRST_WINDOW + d,
d chosen on all development: most saturations caught with the right process, then fewest false alarms, then the
smallest d) and the positional oracle (the same alarm with d learned on the training folds). The node is judged with
the attributor of the saturations.

On the held-out sessions only the clean stretch from window FIRST_WINDOW to the last clean window before the fault is
scored again (held_out_scores); the windows from the start point of the launch on keep their saved scores, and the
overlap must be equal bit for bit. Betting and fixed thresholds are fitted on all development, the clocks use the delay
of all development.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from ros2_anomaly.alarms.bench import FOLDS, BenchData, Method, apply
from ros2_anomaly.alarms.betting import (DEFAULT_PHASES, JUDGEMENT_SEEDS, KAPPAS, MIN_REFERENCE_WINDOWS,
                                         Betting, Engine, bets, p_values)
from ros2_anomaly.evaluation.area import MACHINES
from ros2_anomaly.evaluation.episodes import LEAD_S, SATURATION_TYPES, judge_recording, per_machine, recording_rows, summary
from ros2_anomaly.evaluation.operating_points import POINT_LABELS, WINDOW_SECONDS
from ros2_anomaly.reproduce.drift import FIXED, FixedThresholdsWithRate, fitted_methods, positions

FIRST_WINDOW = 24
START_SHARE = 0.6                      # the launch judged from ceil(0.6 n_pre), the end of its held-out reference
METRICS = ("global_cpu_pct", "global_ram_avail_mb")
COLD_BETTING = "betting_cold_start"
ONSET_CLOCK = "onset_clock"
ORACLE = "positional_oracle"
ALL = "all"


# ====================================================================== the score from the fourth minute
def machine_series(dataset_folder: Path, run: str) -> tuple[np.ndarray, np.ndarray, int, float]:
    """(cpu, mem, rows of the reference, fault start in seconds) of one recording of a launch dataset, as the bench of
    the launch read them on the first protocol: the first column of each machine metric of the imputed test matrix."""
    from ros2_anomaly.bench import i_input_variants as I
    P, T, a, _ = I.matrices(Path(dataset_folder), run, METRICS)
    cpu = T[[c for c in T.columns if c.endswith("::global_cpu_pct")][0]].to_numpy(float)
    mem = T[[c for c in T.columns if c.endswith("::global_ram_avail_mb")][0]].to_numpy(float)
    return cpu, mem, len(P), float(a)


def fourth_minute_scores(dataset_folder: Path, run: str, until_fault: bool = False) -> dict:
    """The score of the time to exhaustion of one recording from window FIRST_WINDOW to the last window of the launch
    (the last window of the test is left out, as in the launch); with until_fault, only up to the last clean window
    before the fault (the opening of a held-out session)."""
    from ros2_anomaly.bench.s_S4_machine import m2
    cpu, mem, n_pre, a = machine_series(dataset_folder, run)
    n = len(cpu)
    idx = np.arange(FIRST_WINDOW, n - 1)
    if until_fault and np.isfinite(a):
        idx = idx[(idx + 1) * WINDOW_SECONDS <= a]
    return dict(window=idx.astype(np.int32), score=m2(cpu, mem, idx), n_pre=n_pre, n_test=n,
                launch_start=int(math.ceil(START_SHARE * n_pre)))


def bit_equal(a, b) -> bool:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and np.array_equal(a.view(np.int64), b.view(np.int64))


def score_check(scores: dict, recording: dict) -> dict:
    """The new score against the score saved by the launch on the windows the launch judged."""
    w, k0 = np.asarray(scores["window"]), scores["launch_start"] - FIRST_WINDOW
    saved_w, saved = np.asarray(recording["window"]), np.asarray(recording["score_raw"], float)
    n = min(len(w) - k0, len(saved_w))
    same_windows = bool(np.array_equal(w[k0:k0 + n], saved_w[:n]))
    return dict(run=recording["run"], windows_launch=len(saved_w), windows_new=len(w), windows_added=k0, same_windows=same_windows,
                bit_equal=bool(same_windows and bit_equal(scores["score"][k0:k0 + n], saved[:n])),
                max_difference=float(np.max(np.abs(scores["score"][k0:k0 + n] - saved[:n]))) if same_windows and n else np.nan)


def from_fourth_minute(doc: dict, scores: dict, configuration: str) -> dict:
    """The bench file of the time to exhaustion with every recording extended back to window FIRST_WINDOW: the added
    windows take the new scores (scores: {run: fourth_minute_scores}), the windows of the launch keep the saved ones. The
    new scores must cover the start of the launch windows (all of them on development, the clean stretch on a held-out
    session) and be equal to the saved ones there, bit for bit; the added windows must all end before the fault, and the
    clean and fault rows of the launch must come out again."""
    out = dict(doc, configuration=configuration)
    recs = {}
    for key, r in doc["recordings"].items():
        p = scores[r["run"]]
        w_new, saved_w = np.asarray(p["window"]), np.asarray(r["window"])
        k0 = int(p["launch_start"]) - FIRST_WINDOW
        overlap = min(len(w_new) - k0, len(saved_w))
        if (w_new[0] != FIRST_WINDOW or int(saved_w[0]) != int(p["launch_start"])
                or not np.array_equal(w_new[k0:k0 + overlap], saved_w[:overlap])):
            raise ValueError(f"{r['run']}: windows differ from those of the launch")
        if not bit_equal(np.asarray(p["score"])[k0:k0 + overlap], np.asarray(r["score_raw"], float)[:overlap]):
            raise ValueError(f"{r['run']}: the new score differs from the saved one")
        w = np.r_[np.arange(FIRST_WINDOW, int(saved_w[0])), saved_w]
        t0, t1 = w * WINDOW_SECONDS, (w + 1) * WINDOW_SECONDS
        n = len(w)
        if r["long_clean"]:
            clean, fault = np.ones(n, bool), np.zeros(n, bool)
        else:
            a, b = float(r["start_s"]), float(r["end_s"])
            cover = np.clip(np.minimum(t1, b) - np.maximum(t0, a), 0, None) / (t1 - t0)
            clean, fault = (cover == 0) & (t1 <= a), cover >= 0.5
            if k0 and not (t1[:k0] <= a).all():
                raise ValueError(f"{r['run']}: added windows after the fault start")
        if not (np.array_equal(clean[k0:], r["clean"]) and np.array_equal(fault[k0:], r["fault"])):
            raise ValueError(f"{r['run']}: clean or fault rows differ from those of the launch")
        x = dict(r)
        head = np.asarray(p["score"][:k0], float)
        x.update(window=w.astype(np.int32), t0=t0, t1=t1, score_raw=np.r_[head, np.asarray(r["score_raw"], float)],
                 score_rebased=np.r_[head, np.asarray(r["score_rebased"], float)], clean=clean, fault=fault)
        if r.get("saturation_right") is not None:
            x["saturation_right"] = np.r_[np.zeros(k0, bool), np.asarray(r["saturation_right"], bool)]
        recs[key] = x
    out["recordings"] = recs
    return out


# ====================================================================== the betting with a cold start
class ColdStartBetting(Betting):
    """The betting at the theoretical threshold with a cold start: every judged recording starts with every capital at 1
    (no saved state, the seed does not matter); the calibration rate counts the triggers of every training recording
    from a cold start."""

    def fit(self, training, context) -> None:
        super().fit(training, context)
        for m, c in self.calibrations.items():
            if c.states is None and c.calibration_rate is None:
                continue
            recs = [(str(p.boot), np.asarray(p.scores, float)) for p in training if p.machine == m and len(p.scores)]
            boots = sorted({b for b, _ in recs})
            per_boot = {b: np.sort(np.concatenate([s[np.isfinite(s)] for q, s in recs if q != b])) for b in boots}
            counts = np.zeros(len(c.thresholds))
            for b, s in recs:
                e = (bets(p_values(per_boot[b], s)) if len(per_boot[b]) >= MIN_REFERENCE_WINDOWS
                     else np.full((len(s), len(KAPPAS)), np.nan))
                engine = Engine(c.thresholds, c.phases)
                for t in range(len(e)):
                    counts += engine.step(e[t] if np.isfinite(e[t, 0]) else None)
            c.states = None
            c.calibration_rate = counts / c.hours
            self.diagnosis[m] = c.diagnosis()


def make_method(procedure: str, phases: int = DEFAULT_PHASES, seed: int | None = None) -> Method:
    if procedure == FIXED:
        return FixedThresholdsWithRate()
    if procedure == COLD_BETTING:
        return ColdStartBetting("theoretical", phases, 0 if seed is None else seed)
    raise ValueError(procedure)


# ====================================================================== judging
def judge_entry(data: BenchData, procedure: str, phases: int = DEFAULT_PHASES, run_rank: Callable | None = None,
                training_data: BenchData | None = None) -> pd.DataFrame:
    """The per-recording table of one entry judged with a procedure on every repetition, fold and seed (the seeds of the
    betting as repetitions 100 x repetition + seed). training_data, when given, gives the training recordings of every
    fold (the same folds): the p-values against another reference. The loop over seeds, repetitions and folds is the
    one of the slow drift stage (drift.fitted_methods), with the methods of this module."""
    rows, extended = [], []
    for rr, k, m, judged in fitted_methods(data, procedure, phases, make_method, training_data):
        trigger = m.alarm_kind == "trigger"
        counts = [judge_recording(r.judged, apply(m, r), trigger, True) for r in judged]
        rows += recording_rows(data.entry.name, data.entry.fault_class, data.entry.reference, rr, k,
                               [r.judged for r in judged], counts)
        extended += extended_rows(data.entry.name, rr, k, [r.judged for r in judged], counts)
    return _sorted(pd.DataFrame(rows), run_rank), _sorted(pd.DataFrame(extended), run_rank)


def _sorted(table: pd.DataFrame, run_rank: Callable | None) -> pd.DataFrame:
    return (table.assign(_rank=positions(table.run.tolist(), run_rank)).sort_values(["repetition", "fold", "_rank"], kind="stable")
            .drop(columns="_rank").reset_index(drop=True))


def extended_rows(entry: str, repetition: int, fold: int, recs: Sequence, counts: Sequence[dict]) -> list:
    """One row per judged recording with the counts per point and, for a saturation, caught, right node and lead."""
    out = []
    for r, o in zip(recs, counts):
        e = dict(entry=entry, repetition=repetition, fold=fold, machine=r.machine, run=r.run, long_clean=r.long_clean, event=r.event,
                 run_type=r.run_type, rows=r.n, clean_rows=int(r.clean.sum()), start_s=r.start_s, end_s=r.end_s,
                 t_near_death=r.near_death_s)
        for j, p in enumerate(POINT_LABELS):
            e[f"false_episodes_{p}"] = float(o["episodes"][j])
            if r.event:
                e[f"caught_{p}"] = bool(o["caught"][j])
                e[f"right_node_{p}"] = bool(o["right_node"][j])
                e[f"lead_{p}"] = float(o.get("lead", np.full(len(POINT_LABELS), np.nan))[j])
        out.append(e)
    return out


# ====================================================================== the clocks
def clock_alarms(rec, delays: Sequence[int], first: int = FIRST_WINDOW) -> np.ndarray:
    """(delays, rows): true at window first + d, when the recording has it."""
    w = np.rint(np.asarray(rec.t0, float) / WINDOW_SECONDS).astype(int)
    pos = {int(x): i for i, x in enumerate(w)}
    A = np.zeros((len(delays), rec.n), bool)
    for j, d in enumerate(delays):
        i = pos.get(first + int(d))
        if i is not None:
            A[j, i] = True
    return A


def choose_delay(recs: Sequence, delays: Sequence[int]) -> tuple[int, dict]:
    """The delay that catches most saturations with the right process; ties to fewer false episodes, then to the
    smaller delay. recs: JudgedRecording."""
    right, caught, ep = np.zeros(len(delays)), np.zeros(len(delays)), np.zeros(len(delays))
    for r in recs:
        o = judge_recording(r, clock_alarms(r, delays), True, True)
        ep += o["episodes"]
        if r.event:
            right += o["right_node"]
            caught += o["caught"]
    j = sorted(range(len(delays)), key=lambda i: (-right[i], ep[i], delays[i]))[0]
    return int(delays[j]), dict(caught_right=float(right[j]), caught=float(caught[j]), false=float(ep[j]),
                                curve=(np.asarray(delays), right, caught, ep))


def judge_clocks(data: BenchData, run_rank: Callable | None = None) -> dict:
    """The onset clock (the delay of all development) and the positional oracle (the delay of the training folds), on
    repetition 0. Returns both tables, the delay of the clock, its curve and the delays of the oracle per fold."""
    every = [data.recording(i) for i in data.doc["recordings"]]
    delays = np.arange(max(r.n for r in every))
    d_clock, info = choose_delay([r.judged for r in every], delays)
    out = {ONSET_CLOCK: ([], []), ORACLE: ([], [])}
    chosen = []
    rep = data.repetitions[0]
    for k in range(FOLDS):
        training, judged = data.view(rep, k)
        d_k, info_k = choose_delay([r.judged for r in training], delays)
        chosen.append(dict(fold=k, delay_windows=d_k, caught_right_training=info_k["caught_right"], false_training=info_k["false"]))
        for name, d in ((ONSET_CLOCK, d_clock), (ORACLE, d_k)):
            counts = [judge_recording(r.judged, clock_alarms(r.judged, [d] * len(POINT_LABELS)), True, True) for r in judged]
            out[name][0].extend(recording_rows(f"{name}_from_fourth_minute", data.entry.fault_class, data.entry.reference, 0, k,
                                               [r.judged for r in judged], counts))
            out[name][1].extend(extended_rows(f"{name}_from_fourth_minute", 0, k, [r.judged for r in judged], counts))
    return dict(tables={n: (_sorted(pd.DataFrame(a), run_rank), _sorted(pd.DataFrame(b), run_rank)) for n, (a, b) in out.items()},
                clock_delay=d_clock, clock_choice=info, oracle_delays=pd.DataFrame(chosen))


# ====================================================================== summaries
def summary_row(name: str, table: pd.DataFrame) -> dict:
    """Area, counts at one false alarm per hour, clean hours and median delay of one judgement."""
    M = per_machine(table)
    S = summary(table, M)
    n_rep = table.repetition.nunique()
    ev = table[table.event.astype(bool)]
    return dict(judgement=name, area=S["area"], **{f"area_{m}": S.get(f"area_{m}") for m in MACHINES},
                area_without_node=S["area_without_node"], caught_right_p1=float(ev.right_node_p1.astype(bool).sum() / n_rep),
                caught_p1=float(ev.caught_p1.astype(bool).sum() / n_rep), saturations=float(len(ev) / n_rep),
                false_p1=float(table.episodes_p1.sum() / n_rep), clean_hours=float(table.clean_hours.sum() / n_rep),
                false_alarms_per_hour_p1=float(table.episodes_p1.sum() / table.clean_hours.sum()),
                median_delay_p1_s=S["median_delay_p1_s"], repetitions=n_rep)


def realised_rates(table: pd.DataFrame) -> dict:
    """{(machine or ALL, point): false episodes over clean hours, the episodes averaged over the repetitions}."""
    out = {}
    n_rep = table.repetition.nunique()
    for m, g in [(m, table[table.machine == m]) for m in MACHINES if (table.machine == m).any()] + [(ALL, table)]:
        hours = g.clean_hours.sum() / n_rep
        for p in POINT_LABELS:
            out[(m, p)] = float(g[f"episodes_{p}"].sum() / n_rep / hours)
    return out


def chance_value(rec, rate: float) -> float:
    """The probability that a Poisson process of alarms at `rate` per hour catches the saturation with the right
    process: the first alarm after the fault start in a window at least LEAD_S before the near death, in the zone, with
    the right node. A window of 10 s has an alarm with probability p = 1 - exp(-rate 10/3600)."""
    if not rec.event or not len(rec.near_death_idx):
        return 0.0
    p = 1.0 - np.exp(-float(rate) * WINDOW_SECONDS / 3600.0)
    idx = rec.near_death_idx
    good = ((rec.near_death_s - rec.t1[idx]) >= LEAD_S) & rec.zone[idx] & rec.right_node[idx]
    j = np.arange(len(idx))
    return float(np.sum(np.where(good, p * (1.0 - p) ** j, 0.0)))


def lead_share(extended: pd.DataFrame, definition: str = "caught", slopes: dict | None = None,
               run_rank: Callable | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The share of the variance of the lead explained by the duration of the ramp: for every saturation the lead at one
    false alarm per hour averaged over the seeds (definition "caught": only the seeds caught with LEAD_S at least;
    "alarm": every seed with an alarm in the ramp) and the duration (near death minus fault start); the R2 of the line of
    the lead on the duration, for every machine and resource with at least three saturations and for all, and the delay
    from the start of the ramp (duration minus lead). Returns (per ramp, per group)."""
    from scipy.stats import spearmanr
    E = extended.copy()
    for c in ("event", "caught_p1"):
        E[c] = E[c].map(lambda v: str(v).strip().lower() in ("true", "1", "1.0"))
    S = E[E.event & E.run_type.isin(SATURATION_TYPES)].copy()
    S["duration"] = S.t_near_death - S.start_s
    lead = S.lead_p1.astype(float)
    if definition == "caught":
        lead = lead.where(S.caught_p1.astype(bool))
    S["lead"] = lead
    P = S.groupby("run", sort=False).agg(machine=("machine", "first"), run_type=("run_type", "first"), duration=("duration", "first"),
                                         lead=("lead", "mean"), caught=("caught_p1", lambda v: float(np.mean(v.astype(bool)))))
    P = P.reset_index()
    P = P.assign(_r=positions(P.run.tolist(), run_rank)).sort_values("_r").drop(columns="_r").reset_index(drop=True)
    P["resource"] = np.where(P.run_type.str.contains("_cpu"), "cpu", "mem")
    P["delay"] = P.duration - P.lead
    if slopes is not None:
        P["slope"] = P.run.map(slopes)
    groups = sorted([((m, r), q) for (m, r), q in P.groupby(["machine", "resource"], sort=False)],
                    key=lambda g: (MACHINES.index(g[0][0]), g[0][1])) + [((ALL, ALL), P)]
    rows = []
    for (m, r), q in groups:
        ok = q.lead.notna()
        row = dict(machine=m, resource=r, ramps=len(q), with_lead=int(ok.sum()))
        if ok.sum() >= 3:
            x, y = q.duration[ok].to_numpy(float), q.lead[ok].to_numpy(float)
            A = np.c_[np.ones(len(x)), x]
            cf, *_ = np.linalg.lstsq(A, y, rcond=None)
            rs = y - A @ cf
            den = float(((y - y.mean()) ** 2).sum())
            row["r2_lead_on_duration"] = 1.0 - float(rs @ rs) / den if den > 0 else np.nan
            row["slope_lead_on_duration"] = float(cf[1])
            delay = (x - y) / 60.0
            row["median_delay_min"] = float(np.median(delay))
            row["sd_delay_min"] = float(np.std(delay))
            row["variance_delay_min2"] = float(np.var(delay))
            row["variance_lead_min2"] = float(np.var(y / 60.0))
            row["variance_duration_min2"] = float(np.var(x / 60.0))
            row["median_lead_min"] = float(np.median(y / 60.0))
            if slopes is not None and m != ALL:
                sl = q.slope[ok].to_numpy(float)
                if np.isfinite(sl).all() and np.ptp(sl) > 0 and np.ptp(delay) > 0:
                    row["spearman_delay_slope"] = float(spearmanr(np.abs(sl), delay).correlation)
        rows.append(row)
    return P, pd.DataFrame(rows)


def onset_range_minutes(doc: dict) -> tuple[float, float]:
    """The earliest and the latest fault start of the saturations of the development boots, in minutes."""
    a = [float(r["start_s"]) for r in doc["recordings"].values() if r["run_type"] in SATURATION_TYPES]
    return min(a) / 60.0, max(a) / 60.0


# ====================================================================== the held-out sessions
def judge_road(dev: BenchData, road_doc: dict, delay: int, groups: dict | None = None, phases: int = DEFAULT_PHASES,
               seeds: Sequence[int] = JUDGEMENT_SEEDS, run_rank: Callable | None = None, calibration_fold: int | None = None) -> dict:
    """The time to exhaustion from the fourth minute on a road of held-out recordings (a bench document extended by
    from_fourth_minute): the betting with a cold start and the fixed thresholds of the rule of the entry, both fitted on
    the clean windows of every development recording (extended the same way) in the order of the runs, and the onset
    clock at the delay chosen on all development; with calibration_fold the two learn on the training recordings of that
    development fold instead (the check of the road on development data). Returns {procedure: (per recording, extended)}
    with the betting seeds as repetitions and the group of every run."""
    from ros2_anomaly.alarms.bench import make_recording
    ctx = dev.context()
    rank = run_rank or (lambda x: x)
    if calibration_fold is None:
        every = {}
        for k in range(FOLDS):
            tr, ju = dev.view(dev.repetitions[0], k)
            for r in tr + ju:
                every[r.run] = r
        training = [every[r] for r in sorted(every, key=rank)]
    else:
        training = dev.view(dev.repetitions[0], calibration_fold)[0]
    cold = ColdStartBetting("theoretical", phases, 0)
    cold.fit([r.clean_view(False, False) for r in training], ctx)
    fixed = FixedThresholdsWithRate()
    fixed.fit([r.clean_view(False, False) for r in training], ctx)
    keys = sorted(road_doc["recordings"], key=lambda k: rank(road_doc["recordings"][k]["run"]))
    recs = [make_recording(("road", road_doc["recordings"][k]["run"]), road_doc["recordings"][k], dev.entry, dev.attribution,
                           {road_doc["recordings"][k]["boot"]: road_doc["recordings"][k]["boot"]}) for k in keys]
    fold = -1 if calibration_fold is None else int(calibration_fold)
    out = {}
    for name, runs in ((COLD_BETTING, list(seeds)), (FIXED, [None]), (ONSET_CLOCK, [None])):
        rows, extended = [], []
        for s in runs:
            rr = 0 if s is None else int(s)
            if name == COLD_BETTING:
                cold.seed = rr
                counts = [judge_recording(r.judged, apply(cold, r), True, True) for r in recs]
            elif name == FIXED:
                counts = [judge_recording(r.judged, apply(fixed, r), fixed.alarm_kind == "trigger", True) for r in recs]
            else:
                counts = [judge_recording(r.judged, clock_alarms(r.judged, [delay] * len(POINT_LABELS)), True, True) for r in recs]
            rows += recording_rows(dev.entry.name, dev.entry.fault_class, dev.entry.reference, rr, fold, [r.judged for r in recs], counts)
            extended += extended_rows(dev.entry.name, rr, fold, [r.judged for r in recs], counts)
        R, E = pd.DataFrame(rows), pd.DataFrame(extended)
        R["group"] = R.run.map(groups or {})
        out[name] = (R, E)
    return out
