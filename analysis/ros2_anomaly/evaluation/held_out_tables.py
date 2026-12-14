"""The tables of the held-out sessions: every entry and every comparison row on the sealed boots (group S), on the
division test (group D) and on the two together as one set (the union).

Input: one per-recording table per unit (the columns of evaluation/episodes.recording_rows: machine, boot, run,
repetition, event, clean_hours, episodes_<point>, caught_<point>, right_node_<point>, delay_<point>), already judged
with the culprit criterion of the paper; nothing is scored or judged again here. A unit is an entry of a shortlist or a
comparison row (the simple detector, a check, an oracle, a clock).

Per unit and group: the recordings are summed per boot and repetition; per machine the area of the work comes from the
sums of every point (false episodes per clean hour and share of faults caught with the right node, averaged over the
repetitions), and the units report the harmonic mean of the areas over the machines with faults (and over all the
machines of the group, which is NaN when a machine with boots has no fault). Next to it: faults caught with the right
node at one false episode per hour with the exact Clopper-Pearson interval, the false episodes there per clean hour with
the exact Garwood interval, the median delay of the catches, and the 95% interval of the harmonic mean from resampling
the boots with replacement inside every machine (one urn per machine and group; in the union one urn per machine for the
two groups together). The same weights serve every unit, so an entry and a comparison row of its class are compared
replicate by replicate: the difference of the harmonic means and of the share of faults caught, with their intervals and
the share of replicates where the entry is above. 20,000 replicates, seed 20261126; the machines are drawn in the order
tiago, tiago_pro, simulation, and the boots of a machine in the order of their names.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from ros2_anomaly.evaluation.area import MACHINES, harmonic_rows, log_area
from ros2_anomaly.evaluation.intervals import clopper_pearson
from ros2_anomaly.evaluation.operating_points import POINT_LABELS as POINTS

GROUPS = ("S", "D", "union")
RESAMPLES = 20000
SEED = 20261126
TIE_TOLERANCE = 1e-9
P1 = POINTS.index("p1")
ROLES = ("entry", "simple", "check", "floor", "prior_oracle", "protocol_clock", "moving_clock")


@dataclass
class Unit:
    """An entry or a comparison row with its per-recording table. role: "entry" for an entry of a shortlist, otherwise
    the kind of comparison row; mark, model, config and alarm are the text of its row in the table."""
    id: str
    fault_class: str
    role: str
    table: pd.DataFrame
    mark: str = ""
    model: str = ""
    config: str = ""
    alarm: str = ""
    extra: dict = field(default_factory=dict)


def as_bool(s: pd.Series) -> pd.Series:
    """True, "True", 1 and "1.0" are true; NaN and everything else false (the per-recording files leave the catches of
    the recordings without a fault empty)."""
    return s.astype(object).where(s.notna(), False).astype(str).str.lower().isin(("true", "1", "1.0"))


def garwood(events, hours, alpha=0.05):
    """Exact interval of a rate per hour, the arithmetic of the held-out tables: tail alpha / 2, chi-square quantile
    halved, then divided by the hours."""
    e, t = float(events), float(hours)
    a = alpha / 2
    low = 0.0 if e <= 0 else float(stats.chi2.ppf(a, 2 * e)) / 2
    high = float(stats.chi2.ppf(1 - a, 2 * (e + 1))) / 2
    return low / t, high / t


def median(values) -> float:
    v = [float(x) for x in values if x == x]
    return float(np.median(v)) if v else math.nan


# ------------------------------------------------------------------ from the per-recording table to sums per boot
def boot_sums(table: pd.DataFrame, boots: dict) -> dict:
    """{machine: dict(episodes [boot, repetition, point], hours [boot, repetition], right [b, r, p], caught [b, r, p],
    faults [b, r])} over the given boots of every machine ({machine: [boot, ...]}, in that order); a repetition is a
    column. Boots without recordings stay at zero."""
    out = {}
    reps = sorted(table.repetition.unique())
    ir = {x: i for i, x in enumerate(reps)}
    for m in MACHINES:
        acc = boots[m]
        ia = {a: i for i, a in enumerate(acc)}
        g = table[table.machine == m]
        n, nr = len(acc), len(reps)
        ep, right, caught = np.zeros((n, nr, 4)), np.zeros((n, nr, 4)), np.zeros((n, nr, 4))
        hours, faults = np.zeros((n, nr)), np.zeros((n, nr))
        if not set(g.boot) <= set(acc):
            raise ValueError(f"{m}: boots outside the group: {sorted(set(g.boot) - set(acc))}")
        a = g.boot.map(ia).to_numpy(dtype=np.int64)
        r = g.repetition.map(ir).to_numpy(dtype=np.int64)
        np.add.at(hours, (a, r), g.clean_hours.to_numpy(float))
        for j, p in enumerate(POINTS):
            np.add.at(ep, (a, r, j), g[f"episodes_{p}"].to_numpy(float))
        ev = as_bool(g.event).to_numpy()
        np.add.at(faults, (a[ev], r[ev]), 1.0)
        for j, p in enumerate(POINTS):
            np.add.at(right, (a[ev], r[ev], j), as_bool(g.loc[ev, f"right_node_{p}"]).to_numpy(float))
            np.add.at(caught, (a[ev], r[ev], j), as_bool(g.loc[ev, f"caught_{p}"]).to_numpy(float))
        out[m] = dict(episodes=ep, hours=hours, right=right, caught=caught, faults=faults)
    return out


def weighted_areas(S: dict, W: dict, y: str = "right") -> np.ndarray:
    """The area of every machine for every row of boot weights: S from boot_sums, W {machine: [replicates, boots]}.
    Returns [replicates, machines]; NaN where the weighted clean hours or faults of a repetition are zero."""
    A = []
    for m in MACHINES:
        s, w = S[m], W[m]
        E, O = np.tensordot(w, s["episodes"], 1), np.tensordot(w, s["hours"], 1)
        G, N = np.tensordot(w, s[y], 1), np.tensordot(w, s["faults"], 1)
        bad = (O <= 0).any(-1) | (N <= 0).any(-1)
        with np.errstate(all="ignore"):
            x = (E / O[..., None]).mean(1)
            q = (G / N[..., None]).mean(1)
        a = log_area(x, q)
        a[bad] = np.nan
        A.append(a)
    return np.stack(A, -1)


def counts_at_one(S: dict) -> dict:
    """Per machine and over the machines, averaged over the repetitions, at one false episode per hour: faults caught
    with the right node, faults caught, faults, false episodes, false episodes per clean hour, clean hours."""
    out = {}
    for m in MACHINES:
        s = S[m]
        nr = s["hours"].shape[1]
        out[f"right_p1_{m}"] = float(s["right"][:, :, P1].sum() / nr)
        out[f"caught_p1_{m}"] = float(s["caught"][:, :, P1].sum() / nr)
        out[f"faults_{m}"] = float(s["faults"].sum() / nr)
        with np.errstate(all="ignore"):
            out[f"false_per_hour_p1_{m}"] = float(np.mean(s["episodes"][:, :, P1].sum(0) / s["hours"].sum(0)))
            out[f"false_p1_{m}"] = float(s["episodes"][:, :, P1].sum() / nr)
            out[f"clean_hours_{m}"] = float(s["hours"].sum() / nr)
    for q in ("right_p1", "faults", "false_p1", "clean_hours"):
        out[q] = sum(out[f"{q}_{m}"] for m in MACHINES)
    return out


def interval(d) -> dict:
    """95% percentile interval of the finite replicates, the shares above and below zero beyond the tie tolerance."""
    d = np.asarray(d, float)
    ok = np.isfinite(d)
    if not ok.any():
        return dict(low=np.nan, high=np.nan, share_above=np.nan, share_below=np.nan, valid=0)
    return dict(low=float(np.percentile(d[ok], 2.5)), high=float(np.percentile(d[ok], 97.5)),
                share_above=float((d[ok] > TIE_TOLERANCE).mean()), share_below=float((d[ok] < -TIE_TOLERANCE).mean()),
                valid=int(ok.sum()))


def weighted_share_caught(S: dict, W: dict, y: str = "right") -> np.ndarray:
    """Share of the faults caught (all machines together) for every row of weights: weighted catches over weighted
    faults, each averaged over the repetitions."""
    num, den = 0.0, 0.0
    for m in MACHINES:
        s, w = S[m], W[m]
        nr = s["hours"].shape[1]
        num = num + np.tensordot(w, s[y][:, :, P1].sum(1) / nr, 1)
        den = den + np.tensordot(w, s["faults"].sum(1) / nr, 1)
    with np.errstate(all="ignore"):
        return num / den


def delays(caught_rows: pd.DataFrame) -> dict:
    """The median, over the recordings caught at one false episode per hour (whatever the node), of the delay of the
    first alarm onset in the zone of the fault; and how many there are."""
    ev = caught_rows[as_bool(caught_rows["caught_p1"])]
    return dict(delay_median_s=median(ev["delay_p1"]), delay_caught=int(len(ev)))


def group_counts(Rg: pd.DataFrame, boots: dict, machines_all: list):
    """For one group: the sums per boot, the counts at one, the area of every machine, the machines with faults, the
    harmonic mean over all the machines of the group and over those with faults."""
    S = boot_sums(Rg, boots)
    c = counts_at_one(S)
    A = weighted_areas(S, {m: np.ones((1, len(boots[m]))) for m in MACHINES})[0]
    with_faults = [m for m in machines_all if S[m]["faults"].sum() > 0]
    area_all = float(harmonic_rows(A[None, :])[0]) if len(with_faults) == len(machines_all) else math.nan
    area_with = float(harmonic_rows(A[[MACHINES.index(m) for m in with_faults]][None, :])[0]) if with_faults else math.nan
    return S, c, A, with_faults, area_all, area_with


def boot_weights(boots: dict, resamples: int = RESAMPLES, seed: int = SEED) -> dict:
    """{group: {machine: [replicates, boots]}}: multinomial weights of the boots of every machine, drawn group after group
    (S, D, union) and machine after machine (tiago, tiago_pro, simulation) from one generator."""
    rng = np.random.default_rng(seed)
    W = {}
    for g in GROUPS:
        W[g] = {}
        for m in MACHINES:
            n = len(boots[(g, m)])
            W[g][m] = rng.multinomial(n, np.full(n, 1 / n), size=resamples).astype(float) if n else np.zeros((resamples, 0))
    return W


def boots_of_groups(group_of: dict, boot_key=None) -> dict:
    """{(group, machine): [boot, ...]} from {(machine, boot): "S" or "D"}; the union holds the boots of both groups.
    The boots of a machine are sorted by name (boot_key: another sort key)."""
    return {(g, m): sorted({b for (mm, b), gg in group_of.items() if mm == m and (gg == g or g == "union")}, key=boot_key)
            for g in GROUPS for m in MACHINES}


def tables(units: list[Unit], group_of: dict, resamples: int = RESAMPLES, seed: int = SEED, boot_key=None):
    """The rows of every unit per group, the counts per machine, the paired comparisons of every entry with the
    comparison rows of its class, the number of boots per group and machine, and the problems met (rows of boots that
    are not on the road, dropped). group_of: {(machine, boot): "S" or "D"}."""
    boots = boots_of_groups(group_of, boot_key)
    W = boot_weights(boots, resamples, seed)
    rows, per_machine, problems, replicates = [], [], [], {}
    for u in units:
        R = u.table
        inside = [(str(m), b) in group_of for m, b in zip(R.machine, R.boot)]
        if not all(inside):
            problems.append(f"{u.id}: {len(inside) - sum(inside)} rows of boots that are not on the road, dropped")
            R = R[inside]
        R = R.assign(group=[group_of[(str(m), b)] for m, b in zip(R.machine, R.boot)])
        for g in GROUPS:
            Rg = R if g == "union" else R[R.group == g]
            bg = {m: boots[(g, m)] for m in MACHINES}
            machines_all = [m for m in MACHINES if bg[m]]
            if not len(Rg):
                continue
            S, c, A, with_faults, area_all, area_with = group_counts(Rg, bg, machines_all)
            if with_faults:
                h = harmonic_rows(weighted_areas(S, W[g])[:, [MACHINES.index(m) for m in with_faults]])
                replicates[(u.id, g)] = (h, S, tuple(with_faults))
                iv = interval(h)
            else:
                iv = dict(low=math.nan, high=math.nan)
            k, n = c["right_p1"], c["faults"]
            lo, hi = clopper_pearson(k, n) if (n > 0 and abs(k - round(k)) < 1e-9) else (math.nan, math.nan)
            x, o = c["false_p1"], c["clean_hours"]
            glo, ghi = garwood(round(x), o) if abs(x - round(x)) < 1e-9 and o > 0 else (math.nan, math.nan)
            ev = Rg[as_bool(Rg.event)]
            dl = delays(ev) if len(ev) else dict(delay_median_s=math.nan, delay_caught=0)
            rows.append(dict(id=u.id, fault_class=u.fault_class, role=u.role, mark=u.mark, model=u.model, config=u.config,
                             alarm=u.alarm, group=g, machines_with_faults=";".join(with_faults), area=100 * area_all,
                             area_machines_with_faults=100 * area_with, area_ci_2_5=100 * iv["low"], area_ci_97_5=100 * iv["high"],
                             right_p1=k, caught_p1=c.get("caught_p1", math.nan), faults=n, cp_2_5=100 * lo, cp_97_5=100 * hi,
                             false_p1=x, clean_hours=o, false_per_hour=x / o if o > 0 else math.nan, garwood_2_5=glo,
                             garwood_97_5=ghi, **dl,
                             **{f"area_{m}": 100 * float(A[MACHINES.index(m)]) if m in with_faults else math.nan for m in MACHINES}))
            for m in MACHINES:
                cm = {q[:-len(m) - 1]: v for q, v in c.items() if q.endswith("_" + m)}
                if cm:
                    per_machine.append(dict(id=u.id, fault_class=u.fault_class, group=g, machine=m, **cm,
                                            area=100 * float(A[MACHINES.index(m)]) if m in with_faults else math.nan))
    T = pd.DataFrame(rows)
    comparisons = []
    for v in (u for u in units if u.role == "entry"):
        for r in (u for u in units if u.role != "entry" and u.fault_class == v.fault_class):
            for g in GROUPS:
                if (v.id, g) not in replicates or (r.id, g) not in replicates:
                    continue
                hv, Sv, mv = replicates[(v.id, g)]
                hr, Sr, mr = replicates[(r.id, g)]
                if mv != mr:
                    continue
                iv = interval(hv - hr)
                ivq = interval(weighted_share_caught(Sv, W[g]) - weighted_share_caught(Sr, W[g]))
                tv = T[(T.id == v.id) & (T.group == g)].iloc[0]
                tr = T[(T.id == r.id) & (T.group == g)].iloc[0]
                comparisons.append(dict(fault_class=v.fault_class, group=g, entry=v.id, row=r.id, row_role=r.role,
                                        area_entry=tv.area_machines_with_faults, area_row=tr.area_machines_with_faults,
                                        difference=tv.area_machines_with_faults - tr.area_machines_with_faults,
                                        ci_2_5=100 * iv["low"], ci_97_5=100 * iv["high"], share_entry_above=iv["share_above"],
                                        valid_resamples=iv["valid"], right_entry=tv.right_p1, right_row=tr.right_p1, faults=tv.faults,
                                        diff_share_caught=(tv.right_p1 - tr.right_p1) / tv.faults if tv.faults else math.nan,
                                        diff_share_ci_2_5=ivq["low"], diff_share_ci_97_5=ivq["high"],
                                        boots={m: len(boots[(g, m)]) for m in MACHINES}))
    return T, pd.DataFrame(per_machine), pd.DataFrame(comparisons), {f"{g}_{m}": len(boots[(g, m)]) for g in GROUPS for m in MACHINES}, problems
