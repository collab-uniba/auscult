"""The intervals of the units of the shortlists, from the clustered resampling of the boots, and the paired comparisons.

For every unit the per-run catches, the false episodes and clean hours, and the objects of the measures at k are summed
per boot; a replicate draws the boots of every machine with replacement (a multinomial weight per boot, the machines in
the order of area.MACHINES, seed SEED) and judges all the units of a class on the same draw. A replicate where a unit
of the class has no fault left on a machine, or a list at k without faults, is dropped, until RESAMPLES are valid.
The thresholds are those of the launch: what varies is the judgement on the boots given. For every unit, scope (every
machine, the worst machine, the mean and the harmonic mean over the machines) and measure: the estimate, the
percentile and BCa intervals (the acceleration from a jackknife that leaves out one boot at a time), the standard
error; for the shares caught and the rates of false episodes also the exact intervals of Clopper-Pearson and Garwood.
Between the six entries of the shortlist of a class: the paired differences with their intervals, the resampled
p-value with the Holm correction, the probability that the order is inverted, and the ranks; against the comparison
rows the differences alone.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats

from ros2_anomaly.evaluation.area import MACHINES, log_area
from ros2_anomaly.evaluation.intervals import ALPHA, bca_interval, clopper_pearson, garwood, percentile_interval, weighted_median
from ros2_anomaly.evaluation.operating_points import POINT_LABELS as POINTS

RESAMPLES, SEED = 2000, 20261124
FAULT_CLASSES = ("step", "broken_correlation", "slow_drift")
LIST_MEASURES = ("auf1_at_k_corrected", "aup_at_k_corrected", "aur_at_k_corrected")
PAIR_MEASURES = (("worst", "area", "area_worst_machine"), ("mean", "auf1_at_k_corrected", "auf1_at_k_corrected_mean"), ("harmonic", "area", "area_harmonic"))
CLOPPER = "Clopper-Pearson (mean count over the repetitions)"
GARWOOD = "Garwood (mean episodes over the repetitions / hours)"
REFERENCE = " (reference)"


class WeightedList:
    """One list at k (unit, machine, repetition), sorted once; a replicate changes only the weights of its boots."""

    def __init__(self, score, positive, true_positive, boot_index):
        o = np.argsort(-score, kind="stable")
        s = score[o]
        self.gid = np.cumsum(np.r_[True, s[1:] != s[:-1]]) - 1
        self.ng = self.gid[-1] + 1
        self.positive, self.true_positive, self.boot = positive[o].astype(float), true_positive[o].astype(float), boot_index[o]

    def measures(self, boot_weights):
        w = boot_weights[self.boot].astype(float)
        P = float((w * self.positive).sum())
        n = int(round(w.sum()))
        if P <= 0 or n == 0:
            return None
        gs = np.bincount(self.gid, weights=w, minlength=self.ng)
        gt = np.bincount(self.gid, weights=w * self.true_positive, minlength=self.ng)
        cs = np.cumsum(gs)
        start = cs - gs
        before = np.cumsum(gt) - gt
        k = np.arange(1, n + 1, dtype=float)
        g = np.searchsorted(cs, k - 1e-9, side="left")
        g = np.minimum(g, self.ng - 1)
        etp = before[g] + gt[g] * (k - start[g]) / np.where(gs[g] > 0, gs[g], 1)
        f1, pr, rc = np.mean(2 * etp / (k + P)), np.mean(etp / k), np.mean(etp / P)
        chance = k * P / n
        ideal = np.minimum(k, P)
        out = {}
        for name, v, c, i in (("auf1_at_k_corrected", f1, np.mean(2 * chance / (k + P)), np.mean(2 * ideal / (k + P))),
                              ("aup_at_k_corrected", pr, np.mean(chance / k), np.mean(ideal / k)),
                              ("aur_at_k_corrected", rc, np.mean(chance / P), np.mean(ideal / P))):
            out[name] = 100 * (v - c) / (i - c) if i > c else np.nan
        out["auf1_at_k"] = 100 * f1
        return out


def _structures(units, per_run, episodes, objects, boots, index):
    S = {}
    for x in units.itertuples(index=False):
        pr = per_run[(per_run["fault_class"] == x.fault_class) & (per_run["configuration"] == x.configuration) & (per_run["rule"] == x.rule)]
        ep = episodes[(episodes["fault_class"] == x.fault_class) & (episodes["configuration"] == x.configuration) & (episodes["rule"] == x.rule)]
        og = objects[(objects["fault_class"] == x.fault_class) & (objects["configuration"] == x.configuration) & (objects["rule"] == x.rule)
                     & (objects["transform"] == x.transform)]
        macs = [m for m in MACHINES if m in set(ep["machine"])]
        reps = sorted(set(ep["repetition"]))
        st = dict(macs=macs, reps=reps, A={}, lists={}, lists_rebased={}, delay={})
        for m in macs:
            n = len(boots[m])
            Pa, Ga, Ea, Oa = (np.zeros((n, len(reps), 4)) for _ in range(4))
            for i, r in enumerate(reps):
                for j, p in enumerate(POINTS):
                    q = pr[(pr["machine"] == m) & (pr["repetition"] == r) & (pr["point"] == p)]
                    np.add.at(Pa[:, i, j], q["boot"].map(index[m]).values, q["caught"].astype(float).values)
                    np.add.at(Ga[:, i, j], q["boot"].map(index[m]).values, 1.0)
                    e = ep[(ep["machine"] == m) & (ep["repetition"] == r) & (ep["point"] == p)]
                    np.add.at(Ea[:, i, j], e["boot"].map(index[m]).values, e["false_episodes"].values)
                    np.add.at(Oa[:, i, j], e["boot"].map(index[m]).values, e["hours"].values)
            st["A"][m] = (Pa, Ga, Ea, Oa)
            q = pr[(pr["machine"] == m) & (pr["point"] == "p1over3") & pr["catch"].astype(bool)]
            st["delay"][m] = (q["delay_s"].values.astype(float), q["boot"].map(index[m]).values)
            for flag, dest in ((False, "lists"), (True, "lists_rebased")):
                o = og[(og["machine"] == m) & (og["rebased"] == flag)]
                if not len(o):
                    continue
                st[dest][m] = [WeightedList(o[o["repetition"] == r]["score"].values.astype(float), o[o["repetition"] == r]["is_fault"].values,
                                            o[o["repetition"] == r]["true_positive"].values, o[o["repetition"] == r]["boot"].map(index[m]).values) for r in reps]
        S[(x.entry, x.model)] = st
    return S


def _judge(st, W, lists="lists"):
    out = {}
    for m in st["macs"]:
        Pa, Ga, Ea, Oa = st["A"][m]
        w = W[m]
        caught, faults = np.tensordot(w, Pa, 1), np.tensordot(w, Ga, 1)
        e, o = np.tensordot(w, Ea, 1), np.tensordot(w, Oa, 1)
        if faults[0, 0] <= 0:
            return None
        y = (caught / faults).mean(0)
        xx = (e / o).mean(0)
        r = dict(area=float(log_area(xx, y)))
        for j, p in enumerate(POINTS):
            r[f"caught_{p}"] = float(caught[:, j].mean())
            r["faults"] = float(faults[0, 0])
            r[f"share_caught_{p}"] = float(y[j])
            r[f"false_episodes_{p}"] = float(e[:, j].mean())
            r[f"hours_{p}"] = float(o[:, j].mean())
            r[f"false_alarms_per_hour_{p}"] = float(xx[j])
        dv, db = st["delay"][m]
        r["median_delay_p1over3"] = weighted_median(dv, w[db].astype(float)) if len(dv) else np.nan
        if m in st[lists]:
            mm = [lst.measures(w) for lst in st[lists][m]]
            if any(z is None for z in mm):
                return None
            for k in mm[0]:
                r[k] = float(np.mean([z[k] for z in mm]))
        out[m] = r
    return out


def _scopes(o):
    ms = list(o)
    worst = min(ms, key=lambda m: o[m]["area"])
    o["worst"] = dict(o[worst], machine=worst)
    o["worst_k"] = {k: min(o[m][k] for m in ms) for k in LIST_MEASURES}
    o["mean"] = {k: float(np.mean([o[m][k] for m in ms])) for k in o[ms[0]] if isinstance(o[ms[0]][k], float)}
    ar = [o[m]["area"] for m in ms]
    o["harmonic"] = {"area": 0.0 if min(ar) <= 0 else float(len(ar) / sum(1 / a for a in ar))}
    return o


def _series(lst, scope, measure):
    return np.array([np.nan if o is None else (o[scope][measure] if scope in o and measure in o[scope] else np.nan) for o in lst], float)


def resample_class(fault_class: str, units: pd.DataFrame, per_run, episodes, objects, boots: dict, rng, list_entry: str = "shortlist",
                   replicates: int = RESAMPLES) -> tuple[list, list, dict]:
    """The long rows, the pairs and the summary of one class. units: entry, model, configuration, rule, training and
    transform of every unit of the class, in their order; boots: machine -> the boots in the order of the launch; rng
    is shared by the classes, in the order of FAULT_CLASSES."""
    index = {m: {a: i for i, a in enumerate(boots[m])} for m in boots}
    vc = units[units["fault_class"] == fault_class].reset_index(drop=True)
    S = _structures(vc.assign(fault_class=fault_class), per_run, episodes, objects, boots, index)
    one = {m: np.ones(len(boots[m])) for m in boots}
    estimates = {k: _scopes(_judge(st, one)) for k, st in S.items()}
    R = {k: [] for k in S}
    dropped, valid = 0, 0
    while valid < replicates:
        W = {m: rng.multinomial(len(boots[m]), np.full(len(boots[m]), 1 / len(boots[m]))) for m in boots}
        oo, ok = {}, True
        for k, st in S.items():
            o = _judge(st, W)
            if o is None:
                ok = False
                break
            oo[k] = _scopes(o)
        if not ok:
            dropped += 1
            continue
        valid += 1
        for k in S:
            R[k].append(oo[k])
    J = {k: [] for k in S}
    for m in boots:
        for i in range(len(boots[m])):
            W = {mm: np.ones(len(boots[mm])) for mm in boots}
            W[m][i] = 0
            for k, st in S.items():
                o = _judge(st, W)
                J[k].append(_scopes(o) if o is not None else None)
    rows = []
    measures = ["area", *LIST_MEASURES, "median_delay_p1over3"] + [f"share_caught_{p}" for p in POINTS] + [f"false_alarms_per_hour_{p}" for p in POINTS]
    for x in vc.itertuples(index=False):
        k = (x.entry, x.model)
        st, o = S[k], estimates[k]
        base = dict(fault_class=fault_class, entry=x.entry, model=x.model, configuration=x.configuration, rule=x.rule, training=x.training)
        for scope in st["macs"] + ["worst", "mean", "harmonic"]:
            machine = o["worst"]["machine"] if scope == "worst" else (scope if scope not in ("mean", "harmonic") else "")
            for mes in measures:
                if scope == "mean" and (mes.startswith("share_caught") or mes.startswith("false_alarms") or mes.startswith("median_delay")):
                    continue
                if mes not in o[scope] or (scope == "harmonic" and mes != "area"):
                    continue
                th = o[scope][mes]
                rep, jk = _series(R[k], scope, mes), _series(J[k], scope, mes)
                lo, hi = percentile_interval(rep)
                blo, bhi = bca_interval(th, rep, jk)
                row = dict(base, scope=scope, machine_of_scope=machine, measure=mes, estimate=th, percentile_low=lo, percentile_high=hi, bca_low=blo,
                           bca_high=bhi, standard_error=float(np.nanstd(rep, ddof=1)), finite_replicates=int(np.isfinite(rep).sum()))
                if mes.startswith("share_caught") and scope != "mean":
                    p = mes.split("_")[-1]
                    xg, ng = o[scope][f"caught_{p}"], o[scope]["faults"]
                    row.update(count=xg, of=ng, exact_method=CLOPPER, exact_low=clopper_pearson(xg, ng)[0], exact_high=clopper_pearson(xg, ng)[1])
                if mes.startswith("false_alarms_per_hour") and scope != "mean":
                    p = mes.split("_")[-1]
                    e, t = o[scope][f"false_episodes_{p}"], o[scope][f"hours_{p}"]
                    row.update(count=e, of=t, exact_method=GARWOOD, exact_low=garwood(e, t)[0], exact_high=garwood(e, t)[1])
                rows.append(row)
        for mes in LIST_MEASURES:
            th = o["worst_k"][mes]
            rep = np.array([z["worst_k"][mes] for z in R[k]])
            jk = np.array([z["worst_k"][mes] if z is not None else np.nan for z in J[k]])
            lo, hi = percentile_interval(rep)
            blo, bhi = bca_interval(th, rep, jk)
            rows.append(dict(base, scope="minimum_over_machines", machine_of_scope="", measure=mes, estimate=th, percentile_low=lo, percentile_high=hi,
                             bca_low=blo, bca_high=bhi, standard_error=float(np.std(rep, ddof=1)), finite_replicates=int(np.isfinite(rep).sum())))
    pairs, summary = [], {f"dropped_{fault_class}": dropped}
    listed = [k for k in S if k[0] == list_entry]
    assert len(listed) == 6, listed
    refs = [k for k in S if k[0] != list_entry]
    keys = list(S.keys())
    for scope, mes, label in PAIR_MEASURES:
        M = np.array([[z[scope][mes] for z in R[k]] for k in keys])
        obs = np.array([estimates[k][scope][mes] for k in keys])
        il = [keys.index(k) for k in listed]
        pv = []
        npairs = len(il) * (len(il) - 1) // 2
        for a_ in range(len(il)):
            for b_ in range(a_ + 1, len(il)):
                i, j = il[a_], il[b_]
                d, do = M[i] - M[j], obs[i] - obs[j]
                inv = float(np.mean(np.sign(d) != np.sign(do)) - 0.5 * np.mean(d == 0)) if do != 0 else np.nan
                p = float(min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0))))
                lo, hi = percentile_interval(d)
                slo, shi = percentile_interval(d, ALPHA / npairs)
                pairs.append(dict(fault_class=fault_class, measure=label, a=keys[i][1], b=keys[j][1], estimate_a=obs[i], estimate_b=obs[j], difference=do,
                                  prob_inversion=inv, ci95_low=lo, ci95_high=hi, ci_simultaneous_bonferroni_low=slo, ci_simultaneous_bonferroni_high=shi,
                                  p_boot=p, comparisons=npairs))
                pv.append(len(pairs) - 1)
        ps = np.array([pairs[i]["p_boot"] for i in pv])
        o_ = np.argsort(ps)
        adj = np.maximum.accumulate(np.minimum(1, (len(ps) - np.arange(len(ps))) * ps[o_]))
        for r_, i in enumerate(o_):
            pairs[pv[i]]["p_holm"] = float(adj[r_])
        for i in il:
            for k2 in refs:
                j = keys.index(k2)
                d, do = M[i] - M[j], obs[i] - obs[j]
                lo, hi = percentile_interval(d)
                pairs.append(dict(fault_class=fault_class, measure=label, a=keys[i][1], b=k2[1] + REFERENCE, estimate_a=obs[i], estimate_b=obs[j], difference=do,
                                  prob_inversion=float(np.mean(np.sign(d) != np.sign(do))) if do != 0 else np.nan, ci95_low=lo, ci95_high=hi,
                                  p_boot=float(min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0)))), comparisons=np.nan))
        Ml = M[il]
        rk = np.apply_along_axis(lambda v: stats.rankdata(-v, method="average"), 0, Ml)
        rko = stats.rankdata(-obs[il], method="average")
        top = np.argmax(Ml, axis=0)
        summary[f"{fault_class}|{scope}|{mes}|prob_first_stays_first"] = float(np.mean(top == np.argmax(obs[il])))
        summary[f"{fault_class}|{scope}|{mes}|prob_same_order"] = float(np.mean(np.all(rk == rko[:, None], axis=0)))
    return rows, pairs, summary


def resample_shortlists(units, per_run, episodes, objects, boot_key: Callable | None = None, replicates: int = RESAMPLES, seed: int = SEED):
    """The long table, the pairs and the summary of the three classes. The boots of every machine are those of the
    episodes, in the order of boot_key (alphabetical when none is given)."""
    boots = {m: sorted(set(episodes["boot"][episodes["machine"] == m].astype(str)), key=boot_key) for m in MACHINES}
    rng = np.random.default_rng(seed)
    summary = dict(resamples=replicates, seed=seed, boots_per_machine={m: len(v) for m, v in boots.items()})
    rows, pairs = [], []
    for fc in FAULT_CLASSES:
        r, p, s = resample_class(fc, units, per_run, episodes, objects, boots, rng, replicates=replicates)
        rows += r
        pairs += p
        summary.update(s)
    return pd.DataFrame(rows), pd.DataFrame(pairs), summary
