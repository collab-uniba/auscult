"""Measures at k of a unit: AUF1@k, AUP@k and AUR@k, raw, corrected for chance and calibrated.

For one machine and one repetition a unit gives a list of objects with a score: every fault of the class (the highest
decision score in its zone) and every clean stretch of 12 rows of 10 s (the highest decision score of the stretch). A
fault is a true positive when the run is caught with the right node at the most severe operating point where it is
caught. The raw curves are precision@k = TP/k, recall@k = TP/P and F1@k = 2TP/(k+P), with ties at their expected value,
and the areas are their means over k = 1..n, in percent. The measure corrected for chance is (area - chance) / (perfect
- chance): 0 is the list in random order, 1 the perfect list, below 0 worse than chance. The calibrated measures (Siblini
et al., «Master your Metrics with Calibration», IDA 2020) weigh every clean stretch so that the share of faults is
PI0. Every measure is computed per machine and averaged over the machines judged; over the folds, per fold and machine,
then the mean over the machines valid in the fold, then mean and standard deviation over the folds.

Which rows enter: the in-sample rows of the launch (the prologue share of the protocol), clean rows before the fault
start; for a step or a broken correlation the 12 rows from the first row covered at least half by the fault; for a
saturation the last 12 rows before 600 s from the near death; a slow creep is not a positive. The reader of the score
files is an argument, so the same code runs on the score files of the launch and on those of the bench.

Two arguments compute the same measures with two differences; the default of each is the definition of the development
tables. Which clean windows are negatives
(recording_objects, clean_negatives): "before_the_fault" in the development tables, where a recording with a fault gives
negatives only before it, "whole_recording" otherwise, where every whole stretch of clean rows counts, after the fault
as well. The order of the operations (ranking_areas, calibrated_areas, list_measures, arithmetic): "group_sums" in the
development tables, where the expected true positives at k come from the sums of every group of tied scores and the
calibrated integrals from the line of the group, "row_means" otherwise, where every tied row takes the mean label of
its group and the calibrated integrals start from the true positives at the start of the group. The two orders are the
same measure and differ only in the last bits (on 400 synthetic lists 2,854 of 6,800 values, the largest by 3.3e-13
points of a measure in percent); each is kept so that every published number comes back bit for bit.
"""
from __future__ import annotations

import re
import traceback
from multiprocessing import Pool

import numpy as np
import pandas as pd

from ros2_anomaly.evaluation import culprit_rank
from ros2_anomaly.evaluation.area import MACHINES as MACHINE_ORDER, N_FOLDS
from ros2_anomaly.evaluation.episodes import LEAD_S, SATURATION_TYPES
from ros2_anomaly.evaluation.operating_points import POINT_LABELS as POINTS, WINDOW_SECONDS
from ros2_anomaly.evaluation.persistence import TRANSFORMS, decision_scores

PI0 = 0.05
STRETCH_ROWS = 12
STEP_AND_CORRELATION = ("step", "broken_correlation")
NOTES = ("hours_diff", "short_positives", "empty_positives", "leftover_rows", "closed_in_file")


# ------------------------------------------------------------------ the measures of one list
def ranking_areas(score, true_positive, P, arithmetic: str = "group_sums"):
    """AUF1@k, AUP@k, AUR@k in percent: mean over k = 1..n, ties at their expected value.

    arithmetic="group_sums" (the default, the tables of the development boots) takes the expected true positives at k
    from the sums of every group of tied scores; arithmetic="row_means" (the check on public data) gives every row of
    a group the mean label of the group and sums the rows. The two are the same measure and differ in the last bits."""
    if arithmetic == "row_means":
        n = len(score)
        o = np.argsort(-score, kind="stable")
        s, y = score[o], true_positive[o].astype(float)
        cut = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
        count = np.diff(np.r_[cut, n])
        y = np.repeat(np.add.reduceat(y, cut) / count, count)
        tp = np.cumsum(y)
        k = np.arange(1, n + 1)
        return 100 * (2 * tp / (k + P)).mean(), 100 * (tp / k).mean(), 100 * (tp / P).mean()
    if arithmetic != "group_sums":
        raise ValueError(arithmetic)
    n = len(score)
    o = np.argsort(-score, kind="stable")
    s, t = score[o], true_positive[o].astype(float)
    new = np.r_[True, s[1:] != s[:-1]]
    gid = np.cumsum(new) - 1
    gs = np.bincount(gid).astype(float)
    gt = np.bincount(gid, weights=t)
    start = np.r_[0.0, np.cumsum(gs)[:-1]]
    before = np.r_[0.0, np.cumsum(gt)[:-1]]
    k = np.arange(1, n + 1, dtype=float)
    etp = before[gid] + gt[gid] * (k - start[gid]) / gs[gid]
    return 100 * np.mean(2 * etp / (k + P)), 100 * np.mean(etp / k), 100 * np.mean(etp / P)


def chance_and_ideal_f1(P, N):
    """Raw AUF1@k of the list in random order (exact expected value) and of the perfect list, in percent."""
    n = P + N
    k = np.arange(1, n + 1, dtype=float)
    chance = 100 * np.mean(2 * (k * P / n) / (k + P))
    ideal = 100 * np.mean(2 * np.minimum(k, P) / (k + P))
    return chance, ideal


def chance_and_perfect(P, N):
    """Raw AUP@k and AUR@k of the list in random order (E[TP(k)] = kP/n) and of the perfect list (TP(k) = min(k, P)),
    in percent: (aup_chance, aup_perfect, aur_chance, aur_perfect)."""
    n = P + N
    k = np.arange(1, n + 1, dtype=float)
    tp_c, tp_p = k * P / n, np.minimum(k, P)
    return 100 * np.mean(tp_c / k), 100 * np.mean(tp_p / k), 100 * np.mean(tp_c / P), 100 * np.mean(tp_p / P)


def _corrected_from_raw(f1, pr, rc, P, N):
    """(measure - chance) / (perfect - chance) from the raw areas in percent, on the scale 0 to 1."""
    cas, ide = chance_and_ideal_f1(P, N)
    pc, pp, rcs, rp = chance_and_perfect(P, N)

    def q(v, c, m):
        return (v - c) / (m - c) if m > c else np.nan
    return q(f1, cas, ide), q(pr, pc, pp), q(rc, rcs, rp)


def corrected_for_chance(score, positive, true_positive, scale: str = "percent") -> dict:
    """AUF1@k, AUP@k and AUR@k corrected for chance: (area - chance area) / (perfect area - chance area).

    scale="percent" computes, for every curve, 100 (mean - chance mean) / (perfect mean - chance mean) in one step;
    scale="unit" computes the raw areas in percent first (ranking_areas) and then the ratio, on the scale 0 to 1. The
    two orders compute the same measure and differ by at most 1.8e-14 points; both are kept to give back, bit for bit,
    the published values: the per-list tables use "percent", the unit tables of the launch "unit". Returns a dict with
    AUF1, AUP and AUR (NaN for a list without faults)."""
    if scale == "unit":
        P = int(np.asarray(positive, bool).sum())
        N = len(score) - P
        if P <= 0:
            return dict(AUF1=np.nan, AUP=np.nan, AUR=np.nan)
        f1, pr, rc = _corrected_from_raw(*ranking_areas(score, true_positive, P), P, N)
        return dict(AUF1=f1, AUP=pr, AUR=rc)
    if scale != "percent":
        raise ValueError(scale)
    o = np.argsort(-score, kind="stable")
    s, positive, true_positive = score[o], positive[o].astype(float), true_positive[o].astype(float)
    n, P = len(s), float(positive.sum())
    if P <= 0 or n == 0:
        return dict(AUF1=np.nan, AUP=np.nan, AUR=np.nan)
    gid = np.cumsum(np.r_[True, s[1:] != s[:-1]]) - 1
    gs = np.bincount(gid).astype(float)
    gt = np.bincount(gid, weights=true_positive)
    cs = np.cumsum(gs)
    start = cs - gs
    before = np.cumsum(gt) - gt
    k = np.arange(1, n + 1, dtype=float)
    etp = before[gid] + gt[gid] * (k - start[gid]) / gs[gid]
    cas, ide = k * P / n, np.minimum(k, P)
    out = {}
    for name, v, c, i in (("AUF1", np.mean(2 * etp / (k + P)), np.mean(2 * cas / (k + P)), np.mean(2 * ide / (k + P))),
                          ("AUP", np.mean(etp / k), np.mean(cas / k), np.mean(ide / k)),
                          ("AUR", np.mean(etp / P), np.mean(cas / P), np.mean(ide / P))):
        out[name] = 100 * (v - c) / (i - c) if i > c else np.nan
    return out


def calibrated_areas(score, true_positive, positive, pi0=PI0, arithmetic: str = "group_sums"):
    """Calibrated areas in percent (AUF1, AUP, AUR): depth in cumulative weight x from 0 to W = P/pi0; a fault weighs 1,
    a clean stretch r = pi(1-pi0)/(pi0(1-pi)); TP piecewise linear (ties: linear over the weight of the group); exact
    integrals in closed form on every group of equal score. Returns (auf1, aup, aur, pi, W).

    arithmetic="row_means" (the check on public data) takes the weight of a clean stretch as P(1-pi0)/(pi0 N) and writes
    the integrals from the true positives at the start of every group and the slope of the group; the default
    "group_sums" writes them from the line a + b x of the group. Same measure, different last bits."""
    P, N = int(positive.sum()), int((~positive).sum())
    if arithmetic == "row_means":
        r = P * (1 - pi0) / (pi0 * N)
        w = np.where(positive, 1.0, r)
        o = np.argsort(-score, kind="stable")
        s, y, q = score[o], true_positive[o].astype(float), w[o]
        cut = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
        yg, qg = np.add.reduceat(y, cut), np.add.reduceat(q, cut)
        x1 = np.cumsum(qg)
        x0 = np.r_[0.0, x1[:-1]]
        t0 = np.r_[0.0, np.cumsum(yg)[:-1]]
        g = yg / qg
        with np.errstate(divide="ignore", invalid="ignore"):
            lp = np.where(x0 > 0, np.log(x1 / np.where(x0 > 0, x0, 1)), 0.0)
        lf = np.log((x1 + P) / (x0 + P))
        ip = t0 * lp + g * (qg - x0 * lp)
        i_f = 2 * (t0 * lf + g * (qg - (x0 + P) * lf))
        i_r = (t0 * qg + g * qg ** 2 / 2) / P
        W = x1[-1]
        return 100 * i_f.sum() / W, 100 * ip.sum() / W, 100 * i_r.sum() / W, P / (P + N), W
    if arithmetic != "group_sums":
        raise ValueError(arithmetic)
    pi = P / (P + N)
    r = pi * (1 - pi0) / (pi0 * (1 - pi))
    weight = np.where(positive, 1.0, r)
    o = np.argsort(-score, kind="stable")
    s, t, w = score[o], true_positive[o].astype(float), weight[o]
    new = np.r_[True, s[1:] != s[:-1]]
    gid = np.cumsum(new) - 1
    gw = np.bincount(gid, weights=w)
    gt = np.bincount(gid, weights=t)
    x1 = np.cumsum(gw)
    x0 = x1 - gw
    x0[0] = 0.0
    tp0 = np.r_[0.0, np.cumsum(gt)[:-1]]
    b = gt / gw
    a = tp0 - b * x0                                   # TP = a + b x on the group
    with np.errstate(divide="ignore", invalid="ignore"):
        lp = np.where(x0 > 0, np.log(x1 / np.where(x0 > 0, x0, 1.0)), 0.0)
    ip = b * gw + np.where(x0 > 0, a * lp, 0.0)
    i_f1 = 2 * b * gw + 2 * (a - b * P) * np.log((x1 + P) / (x0 + P))
    i_r = (a * gw + b * (x1 ** 2 - x0 ** 2) / 2) / P
    W = x1[-1]
    return 100 * i_f1.sum() / W, 100 * ip.sum() / W, 100 * i_r.sum() / W, pi, W


def calibrated_expected(pi0=PI0):
    """Exact calibrated areas of the perfect list and of the list all in a tie (AUF1, AUP, AUR)."""
    perfect = (100 * pi0 * (2 * (1 - np.log(2)) + 2 * np.log((1 + pi0) / (2 * pi0))), 100 * pi0 * (1 + np.log(1 / pi0)),
               100 * (1 - pi0 / 2))
    tied = (100 * 2 * pi0 * (1 - pi0 * np.log(1 + 1 / pi0)), 100 * pi0, 50.0)
    return perfect, tied


EXPECTED_CALIBRATED = calibrated_expected()
# the same two lists in the arithmetic of the check on public data
EXPECTED_CALIBRATED_ROW_MEANS = ((100 * PI0 * (2 - 2 * np.log(2) + 2 * np.log((1 + PI0) / (2 * PI0))), 100 * PI0 * (1 - np.log(PI0)),
                                  100 - 50 * PI0), (200 * PI0 * (1 - PI0 * np.log((1 + PI0) / PI0)), 100 * PI0, 50.0))
ARITHMETICS = ("group_sums", "row_means")
CLEAN_NEGATIVES = ("before_the_fault", "whole_recording")
LIST_MEASURES = ("P", "N", "auf1_at_k", "aup_at_k", "aur_at_k", "auf1_chance", "auf1_ideal", "skill", "auf1_at_k_calibrated",
                 "aup_at_k_calibrated", "aur_at_k_calibrated", "pi", "check_calibrated", "auf1_at_k_corrected",
                 "aup_at_k_corrected", "aur_at_k_corrected", "check_corrected")


def list_measures(positive_scores, positive_labels, negative_scores, arithmetic: str = "group_sums") -> dict | None:
    """The measures of one list of objects (keys LIST_MEASURES): the faults with their scores and their labels (true
    when caught with the right node) and the clean objects with their scores; None without faults or without clean
    objects. N is the number of clean objects. Raw areas in percent, skill and the measures corrected for chance on the
    scale 0 to 1, calibrated areas in percent, and the two analytic checks (the same list made perfect and all in a tie).
    arithmetic chooses the order of the operations (ranking_areas, calibrated_areas): "group_sums" as the tables of the
    development boots, "row_means" as the check on public data."""
    sp, sn = np.asarray(positive_scores, float), np.asarray(negative_scores, float)
    lp = np.asarray(positive_labels, float)
    P, N = len(sp), len(sn)
    if P == 0 or N == 0:
        return None
    score, labels = np.r_[sp, sn], np.r_[lp, np.zeros(N)]
    positive = np.r_[np.ones(P, bool), np.zeros(N, bool)]
    every = positive.astype(float)
    f1, pr, rc = ranking_areas(score, labels, P, arithmetic)
    chance, ideal = chance_and_ideal_f1(P, N)
    o = {"P": P, "N": N, "auf1_at_k": f1, "aup_at_k": pr, "aur_at_k": rc, "auf1_chance": chance, "auf1_ideal": ideal,
         "skill": (f1 - chance) / (ideal - chance)}
    c1, c2, c3, pi, W = calibrated_areas(score, labels, positive, PI0, arithmetic)
    o.update(auf1_at_k_calibrated=c1, aup_at_k_calibrated=c2, aur_at_k_calibrated=c3, pi=pi)
    perfect = calibrated_areas(every, every, positive, PI0, arithmetic)
    tied = calibrated_areas(np.zeros(P + N), every, positive, PI0, arithmetic)
    expected = EXPECTED_CALIBRATED_ROW_MEANS if arithmetic == "row_means" else EXPECTED_CALIBRATED
    o["check_calibrated"] = max(max(abs(perfect[i] - expected[0][i]) for i in range(3)),
                                max(abs(tied[i] - expected[1][i]) for i in range(3)), abs(W - P / PI0))
    o["auf1_at_k_corrected"], o["aup_at_k_corrected"], o["aur_at_k_corrected"] = _corrected_from_raw(f1, pr, rc, P, N)
    cp = _corrected_from_raw(*ranking_areas(every, every, P, arithmetic), P, N)
    cz = _corrected_from_raw(*ranking_areas(np.zeros(P + N), every, P, arithmetic), P, N)
    o["check_corrected"] = max(max(abs(x - 1) for x in cp), max(abs(x) for x in cz))
    return o


def recording_objects(windows, statistic, clean, fault, event: bool, clean_negatives: str = "before_the_fault"):
    """(positive or None, [negatives]) of one recording: the highest decision statistic in the fault, over the
    STRETCH_ROWS windows from its first fault window, and in every whole stretch of STRETCH_ROWS consecutive clean
    rows, over the windows from the first to the last row of the stretch. clean_negatives chooses the clean rows:
    "before_the_fault" (the definition of the development tables: a recording with a fault gives negatives only before
    it) or "whole_recording" (the check on public data: after the fault as well). windows: the window of every row;
    statistic: what the method compares with its threshold; clean and fault: masks of the rows; event: the recording has
    a fault of the class judged."""
    if clean_negatives not in CLEAN_NEGATIVES:
        raise ValueError(clean_negatives)
    w = np.asarray(windows, int)
    st = np.asarray(statistic, float)
    clean, fault = np.asarray(clean, bool), np.asarray(fault, bool)
    pos = None
    if event and fault.any():
        lo = int(w[np.flatnonzero(fault)[0]])
        pos = float(st[(w >= lo) & (w <= lo + STRETCH_ROWS - 1)].max())
    keep = clean
    if clean_negatives == "before_the_fault" and fault.any():
        keep = clean & (np.arange(len(w)) < np.flatnonzero(fault)[0])
    wc = w[keep]
    neg = []
    for i in range(len(wc) // STRETCH_ROWS):
        lo, hi = int(wc[i * STRETCH_ROWS]), int(wc[i * STRETCH_ROWS + STRETCH_ROWS - 1])
        neg.append(float(st[(w >= lo) & (w <= hi)].max()))
    return pos, neg


def below_chance(value) -> bool:
    """True for a measure corrected for chance below zero: the tables print it as zero with a mark."""
    return bool(value == value and value < 0)


# ------------------------------------------------------------------ the judgements of the launch
def _true(s: pd.Series) -> pd.Series:
    return s.astype(object).where(s.notna(), False).astype(str).str.lower().isin(("true", "1", "1.0"))


def prepare(per_run: pd.DataFrame, per_run_slow_drift: pd.DataFrame, per_judgement: pd.DataFrame, meta: dict,
            closed=None, limit: int | None = None) -> tuple[dict, dict, dict, dict]:
    """From the judgements of the launch to the inputs of the measures: (runs, hours, right, configurations).

    per_run: one row per configuration, rule, repetition, run and operating point for the step and broken correlation
    classes (columns run, machine, outer_fold, fault_class, run_type, configuration, rule, repetition, point, catch,
    right_process_k<limit>, the culprit rank limit, the one of the process when None); per_run_slow_drift: the same for the slow drift class (plus t_near_death, warned_10min, saturation_right,
    attribution, arm); per_judgement: configuration, rule, repetition, machine, outer_fold, hours; meta: per run of
    development machine, fold, run_type, n_prologue, start_s, end_s, long_clean. closed(run) is true for a run of a closed
    block: none may appear."""
    g2, uf, gg = per_run, per_run_slow_drift, per_judgement
    r = g2[["run", "machine", "outer_fold", "fault_class", "run_type"]].astype(str).drop_duplicates()
    assert r.run.is_unique, "a run with two machines, folds or classes"
    runs = {x.run: dict(machine=x.machine, fold=int(x.outer_fold), fault_class=x.fault_class, run_type=x.run_type, long_clean=False)
            for x in r.itertuples()}
    ru = uf[["run", "machine", "outer_fold", "fault_class", "run_type"]].astype(str).drop_duplicates()
    for x in ru.itertuples():
        assert runs[x.run]["machine"] == x.machine and runs[x.run]["fold"] == int(x.outer_fold) and runs[x.run]["run_type"] == x.run_type
    tq = uf[["run", "t_near_death"]].assign(run=uf.run.astype(str)).drop_duplicates()
    assert tq.run.is_unique
    for x in tq.itertuples():
        runs[x.run]["t_near_death"] = float(x.t_near_death)
    if closed is not None:
        bad = [k for k in runs if closed(k)]
        assert not bad, f"runs of closed blocks in the judgements: {bad[:3]}"
    for k, v in meta.items():
        assert closed is None or not closed(k), k
        if k in runs:
            assert runs[k]["machine"] == v["machine"] and runs[k]["fold"] == int(v["fold"]) and runs[k]["run_type"] == v["run_type"]
            if "t_near_death" in runs[k]:
                x1, x2 = runs[k]["t_near_death"], float(v.get("t_near_death", np.nan))
                assert (np.isnan(x1) and np.isnan(x2)) or abs(x1 - x2) < 1e-6, k
            runs[k].update(n_prologue=int(v["n_prologue"]), start_s=float(v["start_s"]), end_s=float(v["end_s"]))
        else:
            assert v["long_clean"], k
            runs[k] = dict(machine=v["machine"], fold=int(v["fold"]), fault_class=None, run_type="none", long_clean=True,
                           n_prologue=int(v["n_prologue"]))
    hours = {(x.configuration, int(x.repetition), x.machine, int(x.outer_fold)): float(x.hours)
             for x in gg.astype({"configuration": str, "machine": str}).drop_duplicates(
                 ["configuration", "repetition", "machine", "outer_fold"]).itertuples()}
    # caught with the right node at the most severe point where the run is caught
    cols = ["configuration", "rule", "repetition", "run", "fault_class", "point", "caught", "right"]
    rk = culprit_rank.right_process_column(limit)
    a = g2[g2.fault_class.isin(STEP_AND_CORRELATION)][["configuration", "rule", "repetition", "run", "fault_class", "point", "catch", rk]].copy()
    a["caught"] = a.catch.astype(bool)
    a["right"] = _true(a[rk])
    b = uf[uf.run_type.astype(str).isin(SATURATION_TYPES)][["configuration", "rule", "repetition", "run", "fault_class", "point",
                                                        "warned_10min", rk, "saturation_right", "attribution", "arm"]].copy()
    via_sat = (b.attribution.astype(str) == "not_attributed") | (b.arm.astype(str) == "shadow")
    b["caught"] = b.warned_10min.astype(bool)
    b["right"] = b.caught & np.where(via_sat, _true(b.saturation_right), _true(b[rk]))
    c = pd.concat([a[cols], b[cols]])
    c = c[c.caught]
    c["severity"] = c.point.astype(str).map({p: i for i, p in enumerate(POINTS)})
    c = c.sort_values("severity").drop_duplicates(["configuration", "rule", "repetition", "run"], keep="first")
    c = c[c.right]
    right = {}
    for (cf, rg, rp), g in c.groupby([c.configuration.astype(str), c.rule.astype(str), c.repetition]):
        right[(cf, rg, int(rp))] = set(g.run.astype(str))
    att = gg.astype({"configuration": str, "rule": str, "machine": str})
    configurations = {}
    for cf, g in att.groupby("configuration"):
        configurations[cf] = dict(rules=sorted(set(g.rule)), repetitions=sorted(set(int(x) for x in g.repetition)),
                                  machines=sorted(set(g.machine), key=MACHINE_ORDER.index))
    return runs, hours, right, configurations


class Context:
    """What the measures of a configuration read: runs, score files (configuration, repetition, machine, fold) -> file,
    clean hours, right runs, configurations, the reader of a score file and the test for a run of a closed block.

    load(file) returns a dict with info (protocol, kept, step), role, run, window_id and score of every row."""

    def __init__(self, runs, files, hours, right, configurations, load, closed=None):
        self.runs, self.files, self.hours, self.right, self.configurations = runs, files, hours, right, configurations
        self.load, self.closed = load, closed


def k_objects(conf, rep, machine, ctx: Context):
    """The objects of (configuration, repetition, machine): clean stretches and faults with the three decision scores."""
    cache, notes = {}, dict(hours_diff=0.0, short_positives=0, empty_positives=0, leftover_rows=0, closed_in_file=0)
    neg, pos = [], []                    # (fold, S, K23, K36) and (fold, run, class, S, K23, K36)
    for k in range(N_FOLDS):
        f = ctx.files.get((conf, rep, machine, k))
        if f is None:
            continue
        if f not in cache:
            z = ctx.load(f)
            info = z["info"]
            # in-sample rows as in the meter of the launch, for the judged rows
            prot = str(info.get("protocol"))
            share = 0.6 if (prot == "P0" and info.get("kept", True)) else (1.0 if prot == "P0" else 0.0)
            g = z["role"] == "judged"
            cache[f] = (z["run"][g].astype(str), z["window_id"][g].astype(int), z["score"][g].astype(float),
                        int(info.get("step", 1)), share)
        run, wid, score, step, share = cache[f]
        nr = int(np.ceil(STRETCH_ROWS / step))     # rows per stretch: 12 windows of 10 s; with step 5, 3 rows of 50 s
        notes["step"] = max(notes.get("step", 1), step)
        clean_rows = 0
        for r in np.unique(run):
            ir = ctx.runs.get(r)
            if ir is None:
                if ctx.closed is not None and ctx.closed(r):
                    notes["closed_in_file"] += 1
                continue
            if ir["machine"] != machine or ir["fold"] != k:
                continue
            sel = run == r
            w, s = wid[sel], score[sel]
            o = np.argsort(w, kind="stable")
            w, s = w[o], s[o]
            keep = w >= int(np.ceil(share * ir["n_prologue"]))
            w, s = w[keep], s[keep]
            if not len(w):
                continue
            T = decision_scores(s)
            t0, t1 = (w - step + 1) * WINDOW_SECONDS, (w + 1) * WINDOW_SECONDS
            if ir["long_clean"]:
                clean, pp = np.ones(len(w), bool), None
            else:
                a, b = ir["start_s"], ir["end_s"]
                cover = np.clip(np.minimum(t1, b) - np.maximum(t0, a), 0, None) / (t1 - t0)
                clean = (cover == 0) & (t1 <= a)
                pp = np.zeros(len(w), bool)
                if ir["run_type"] in SATURATION_TYPES:
                    tq = ir.get("t_near_death", np.nan)
                    if np.isfinite(tq):
                        ok = (t1 > a) & (t1 <= tq - LEAD_S)
                        if ok.any():
                            pp = ok & (w >= w[ok].max() - (nr - 1) * step)
                elif ir["fault_class"] != "slow_drift":
                    gu = np.flatnonzero(cover >= 0.5)
                    if len(gu):
                        pp = (w >= w[gu[0]]) & (w <= w[gu[0]] + (nr - 1) * step)
                else:
                    pp = None                      # slow creep: not a positive
            ip = np.flatnonzero(clean)
            nb = len(ip) // nr
            clean_rows += len(ip) * step
            notes["leftover_rows"] += len(ip) - nb * nr
            if nb:
                ii = ip[:nb * nr]
                neg.append((np.full(nb, k),) + tuple(T[x][ii].reshape(nb, nr).max(1) for x in TRANSFORMS))
            if pp is not None:
                notes["short_positives"] += int(0 < pp.sum() < nr)
                notes["empty_positives"] += int(pp.sum() == 0)
                pos.append((k, r, ir["fault_class"]) + tuple(float(T[x][pp].max()) if pp.any() else -np.inf for x in TRANSFORMS))
        if (conf, rep, machine, k) in ctx.hours:
            notes["hours_diff"] = max(notes["hours_diff"], abs(clean_rows * WINDOW_SECONDS / 3600.0 - ctx.hours[(conf, rep, machine, k)]))
    return neg, pos, notes


def evaluate(neg, pos, fault_class, right, transform) -> dict:
    """One list (a machine and a repetition) for a class and a decision score: union of the folds and every fold, with
    and without the right node; empty when the class has no fault on the machine."""
    j = 1 + TRANSFORMS.index(transform)
    out = {}
    if neg:
        nf = np.concatenate([x[0] for x in neg])
        ns = np.concatenate([x[j] for x in neg])
    else:
        nf, ns = np.zeros(0, int), np.zeros(0)
    pc = [x for x in pos if x[2] == fault_class]
    pf = np.array([x[0] for x in pc], int)
    ps = np.array([x[2 + j] for x in pc], float)
    pv = np.array([x[1] in right for x in pc], bool)
    P, N = len(pc), len(ns)
    if P == 0:
        return out
    sc = np.r_[ps, ns]
    for name, tp in (("", np.r_[pv, np.zeros(N, bool)]), ("_without_node", np.r_[np.ones(P, bool), np.zeros(N, bool)])):
        f1, pr, rc = ranking_areas(sc, tp, P)
        cas, ide = chance_and_ideal_f1(P, N)
        out[f"auf1{name}"] = f1
        out[f"aup{name}"], out[f"aur{name}"] = pr, rc
        out[f"skill{name}"] = (f1 - cas) / (ide - cas) if ide > cas else np.nan
        out["P"], out["N"], out["right"] = P, N, int(pv.sum())
        out["chance"], out["ideal"] = cas, ide
        if name == "":
            posm = np.r_[np.ones(P, bool), np.zeros(N, bool)]
            out["auf1_calibrated"], out["aup_calibrated"], out["aur_calibrated"], out["pi"], out["W"] = calibrated_areas(sc, tp, posm)
            # analytic check on the true list: perfect and all in a tie
            perfect = calibrated_areas(np.r_[np.ones(P), np.zeros(N)], posm, posm)
            tied = calibrated_areas(np.zeros(P + N), posm, posm)
            out["check_calibrated"] = max(max(abs(perfect[i] - EXPECTED_CALIBRATED[0][i]) for i in range(3)),
                                          max(abs(tied[i] - EXPECTED_CALIBRATED[1][i]) for i in range(3)), abs(out["W"] - P / PI0))
            out["auf1_corrected"], out["aup_corrected"], out["aur_corrected"] = _corrected_from_raw(f1, pr, rc, P, N)
            # check: perfect list 1, list all in a tie 0, on the same P and N
            cp = _corrected_from_raw(*ranking_areas(np.r_[np.ones(P), np.zeros(N)], posm, P), P, N)
            cz = _corrected_from_raw(*ranking_areas(np.zeros(P + N), posm, P), P, N)
            out["check_corrected"] = max(max(abs(x - 1) for x in cp), max(abs(x) for x in cz))
        for k in range(N_FOLDS):
            mk_p, mk_n = pf == k, nf == k
            if mk_p.sum() == 0:
                continue
            f1k, prk, rck = ranking_areas(np.r_[ps[mk_p], ns[mk_n]], np.r_[tp[:P][mk_p], np.zeros(int(mk_n.sum()), bool)], int(mk_p.sum()))
            out[f"f{k}_auf1{name}"], out[f"f{k}_aup{name}"], out[f"f{k}_aur{name}"] = f1k, prk, rck
            ck, ik = chance_and_ideal_f1(int(mk_p.sum()), int(mk_n.sum()))
            out[f"f{k}_skill{name}"] = (f1k - ck) / (ik - ck) if ik > ck else np.nan
            if name == "":
                posk = np.r_[np.ones(int(mk_p.sum()), bool), np.zeros(int(mk_n.sum()), bool)]
                sk = np.r_[ps[mk_p], ns[mk_n]]
                tk = np.r_[tp[:P][mk_p], np.zeros(int(mk_n.sum()), bool)]
                c1, c2, c3, _, _ = calibrated_areas(sk, tk, posk)
                out[f"f{k}_auf1_calibrated"], out[f"f{k}_aup_calibrated"], out[f"f{k}_aur_calibrated"] = c1, c2, c3
                x1, x2, x3 = _corrected_from_raw(f1k, prk, rck, int(mk_p.sum()), int(mk_n.sum()))
                out[f"f{k}_auf1_corrected"], out[f"f{k}_aup_corrected"], out[f"f{k}_aur_corrected"] = x1, x2, x3
                perfect = calibrated_areas(posk.astype(float), posk, posk)
                out["check_calibrated"] = max(out.get("check_calibrated", 0.0), max(abs(perfect[i] - EXPECTED_CALIBRATED[0][i]) for i in range(3)))
    out["_list"] = (sc, np.r_[pv, np.zeros(N, bool)], P)
    return out


_FOLD_MEASURES = (("auf1", "auf1"), ("aup", "aup"), ("aur", "aur"), ("skill", "skill"))
_FOLD_MEASURES_CORE = (("auf1_calibrated", "auf1_calibrated"), ("aup_calibrated", "aup_calibrated"), ("aur_calibrated", "aur_calibrated"),
                       ("auf1_corrected", "auf1_corrected"), ("aup_corrected", "aup_corrected"), ("aur_corrected", "aur_corrected"))
_PER_MACHINE = ("auf1", "aup", "aur", "skill", "auf1_without_node", "skill_without_node", "P", "N", "right", "chance", "ideal",
                "auf1_calibrated", "aup_calibrated", "aur_calibrated", "pi", "check_calibrated", "auf1_corrected", "aup_corrected",
                "aur_corrected", "check_corrected")


def configuration_units(conf, requests, ctx: Context):
    """The units of one configuration: one row per requested (rule, class). For the rules CU and G the decision score is
    the best of S, K23 and K36 by raw AUF1@k. Returns (configuration, rows, error text or None)."""
    try:
        c = ctx.configurations[conf]
        rows, notes_all = [], dict(hours_diff=0.0, short_positives=0, empty_positives=0, leftover_rows=0, closed_in_file=0, step=1)
        objs = {}
        for rep in c["repetitions"]:
            for m in c["machines"]:
                neg, pos, notes = k_objects(conf, rep, m, ctx)
                objs[(rep, m)] = (neg, pos)
                notes_all["hours_diff"] = max(notes_all["hours_diff"], notes["hours_diff"])
                notes_all["step"] = max(notes_all["step"], notes.get("step", 1))
                for q in ("short_positives", "empty_positives", "leftover_rows", "closed_in_file"):
                    notes_all[q] += notes[q]
        for rule, fault_class in requests:
            tries = [rule] if rule in TRANSFORMS else list(TRANSFORMS)
            cand = []
            for tr in tries:
                per_m, pool = {}, []
                for m in c["machines"]:
                    acc = []
                    for rep in c["repetitions"]:
                        neg, pos = objs[(rep, m)]
                        o = evaluate(neg, pos, fault_class, ctx.right.get((conf, rule, rep), set()), tr)
                        if o:
                            pool.append((rep, o.pop("_list")))
                            acc.append(o)
                    if acc:
                        per_m[m] = pd.DataFrame(acc).mean(numeric_only=True).to_dict()      # mean over the repetitions
                if len(per_m) < len(c["machines"]):
                    continue
                row = dict(configuration=conf, rule=rule, fault_class=fault_class, transform=tr,
                           best_of_three=rule not in TRANSFORMS, n_repetitions=len(c["repetitions"]))
                M = pd.DataFrame(per_m).T
                for name in ("", "_without_node"):
                    row[f"auf1_at_k{name}"] = float(M[f"auf1{name}"].mean())
                    row[f"aup_at_k{name}"] = float(M[f"aup{name}"].mean())
                    row[f"aur_at_k{name}"] = float(M[f"aur{name}"].mean())
                    row[f"skill{name}"] = float(M[f"skill{name}"].mean())
                    if name == "":
                        row["auf1_at_k_calibrated"] = float(M["auf1_calibrated"].mean())
                        row["aup_at_k_calibrated"] = float(M["aup_calibrated"].mean())
                        row["aur_at_k_calibrated"] = float(M["aur_calibrated"].mean())
                        row["auf1_at_k_corrected"] = float(M["auf1_corrected"].mean())
                        row["aup_at_k_corrected"] = float(M["aup_corrected"].mean())
                        row["aur_at_k_corrected"] = float(M["aur_corrected"].mean())
                    for q, et in _FOLD_MEASURES + (_FOLD_MEASURES_CORE if name == "" else ()):
                        F = M[[x for x in M.columns if re.fullmatch(rf"f\d_{q}{name}", x)]]
                        pk = F.mean(axis=0, skipna=True).dropna()      # per fold: mean over the valid machines
                        row[f"{et}_fold_mean{name}"] = float(pk.mean())
                        row[f"{et}_fold_std0{name}"] = float(pk.std(ddof=0))
                        row[f"{et}_fold_std1{name}"] = float(pk.std(ddof=1)) if len(pk) > 1 else np.nan
                        row[f"{et}_fold_n{name}"] = int(len(pk))
                        for m in M.index:
                            fm = F.loc[m].dropna()
                            row[f"{et}_fold_mean_{m}{name}"] = float(fm.mean())
                            row[f"{et}_fold_std1_{m}{name}"] = float(fm.std(ddof=1)) if len(fm) > 1 else np.nan
                            row[f"{et}_fold_n_{m}{name}"] = int(len(fm))
                for m in M.index:
                    for q in _PER_MACHINE:
                        row[f"{q}_{m}"] = float(M.loc[m, q])
                # one list over the machines (a comparison variant), mean over the repetitions
                vals = []
                for rep in c["repetitions"]:
                    ll = [x[1] for x in pool if x[0] == rep]
                    sc = np.concatenate([x[0] for x in ll])
                    tp = np.concatenate([x[1] for x in ll])
                    P = sum(x[2] for x in ll)
                    f1, _, _ = ranking_areas(sc, tp, P)
                    cas, ide = chance_and_ideal_f1(P, len(sc) - P)
                    vals.append((f1, (f1 - cas) / (ide - cas)))
                row["auf1_at_k_single_list"], row["skill_single_list"] = [float(x) for x in np.mean(vals, axis=0)]
                cand.append(row)
            if not cand:
                continue
            best = max(cand, key=lambda x: x["auf1_at_k"])
            for x in cand:
                best[f"auf1_at_k_with_{x['transform']}"] = x["auf1_at_k"]
            best.update({f"note_{k}": v for k, v in notes_all.items()})
            rows.append(best)
        return conf, rows, None
    except Exception:                                         # a configuration that fails is reported, not hidden
        return conf, [], traceback.format_exc()


_CTX = None


def _one(arg):
    conf, requests = arg
    return configuration_units(conf, requests, _CTX)


def requests_from_units(units_by_class: dict) -> dict:
    """configuration -> [(rule, class)]: every unit of the unit tables, by class."""
    req = {}
    for fault_class, t in units_by_class.items():
        for x in t.itertuples():
            req.setdefault(x.configuration, []).append((x.rule, fault_class))
    return req


def all_units(requests: dict, ctx: Context, processes: int = 4, progress=None) -> tuple[pd.DataFrame, dict]:
    """The measures of every requested unit, configurations in parallel (fork). Returns (one row per unit in the order
    of the sorted configurations, errors by configuration)."""
    global _CTX
    _CTX = ctx
    jobs = sorted(requests.items())
    rows, errors, done = {}, {}, 0
    with Pool(processes) as p:
        for conf, rr, err in p.imap_unordered(_one, jobs, chunksize=1):
            rows[conf] = rr
            if err:
                errors[conf] = err
            done += 1
            if progress is not None:
                progress(done, len(jobs), len(errors))
    return pd.DataFrame([r for conf, _ in jobs for r in rows[conf]]), errors
