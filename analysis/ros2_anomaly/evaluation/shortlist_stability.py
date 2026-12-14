"""How stable the shortlist of a class is when its choice is made again on resampled data.

Two schemes, RESAMPLES replicates each with seed SEED (the generator starts again for every rule and scheme). Per fold:
for every machine the five folds are drawn with replacement (catches, faults, false episodes and hours together), again
until every machine with faults keeps some. Per boot: for every machine its boots with faults of the class are drawn
with replacement and weigh the catches and the faults of their runs, the false episodes stay as they are. In every
replicate the shortlist is chosen again with the rule over the machines, and for every entry of the shortlist chosen
on all the data its place is kept: the share of replicates in the shortlist and in the first place, the median place
and its 5% and 95% quantiles; for the shortlist, how often the same five models with names, the same five units and
the same model without names come back, and the margin between the fifth and the sixth unit with names.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from ros2_anomaly.evaluation.area import MACHINES, N_FOLDS, JudgementTensors
from ros2_anomaly.evaluation.nested import UnitPool
from ros2_anomaly.evaluation.shortlist import SHORTLIST_WITH_NAMES

RESAMPLES, SEED = 2000, 20261124
RULES = ("worst", "harmonic")
SCHEMES = ("per_fold", "per_boot")
NOT_LISTED = 999
WITHOUT_NAMES = " (without names)"


def _run_hits(tensors: JudgementTensors):
    """The catches with the right node per unit, run and point, averaged over the repetitions, and where they exist."""
    with np.errstate(all="ignore"):
        H = np.nanmean(tensors.hits, -1)
    present = np.isfinite(H)
    return np.nan_to_num(H), present


def stability(pool: UnitPool, tensors: JudgementTensors, rule: str, scheme: str, replicates: int = RESAMPLES, seed: int = SEED,
              boot_key: Callable | None = None, shortlist: list | None = None) -> dict:
    """The stability of the shortlist of one class under one rule and one scheme. shortlist: the (configuration, rule)
    of the six entries, checked against the choice on all the data."""
    A0 = pool.areas()
    v0 = pool.value(A0, rule)
    with0, without0 = pool.select(v0, A0)
    chosen = list(with0[:SHORTLIST_WITH_NAMES]) + [without0[0]]
    if shortlist is not None:
        got = [(pool.units["configuration"][u], pool.units["rule"][u]) for u in chosen]
        assert got == [tuple(x) for x in shortlist], (rule, got)
    listed = [pool.model_codes[u] for u in chosen]
    names = [pool.model_names[m] for m in listed]
    H, present = _run_hits(tensors)
    rm = np.asarray(tensors.run_machine)
    rb = np.asarray(tensors.run_boot).astype(str)
    faults = np.zeros((len(MACHINES), N_FOLDS))
    for m, f in zip(rm, tensors.run_fold):
        faults[m, f] += 1
    boots = {m: sorted(set(rb[rm == m]), key=boot_key) for m in range(len(MACHINES))}
    onehot = np.eye(len(MACHINES))[rm]
    rng = np.random.default_rng(seed)
    places = np.full((replicates, len(chosen)), NOT_LISTED, int)
    fifth, sixth = np.zeros(replicates), np.zeros(replicates)
    same5, same5_units, same_free = np.zeros(replicates, bool), np.zeros(replicates, bool), np.zeros(replicates, bool)
    for b in range(replicates):
        if scheme == "per_fold":
            while True:
                W = np.zeros((len(MACHINES), N_FOLDS))
                for m in range(len(MACHINES)):
                    np.add.at(W[m], rng.integers(0, N_FOLDS, N_FOLDS), 1)
                if all((W[m] * faults[m]).sum() > 0 for m in range(len(MACHINES)) if faults[m].sum() > 0):
                    break
            A = pool.areas(W, W)
        else:
            w = np.zeros(len(rm))
            for m in range(len(MACHINES)):
                acc = boots[m]
                if not acc:
                    continue
                draw = rng.choice(len(acc), len(acc), replace=True)
                cnt = np.bincount(draw, minlength=len(acc))
                for i, a in enumerate(acc):
                    w[rb == a] = cnt[i]
            P = np.einsum("urp,r,rm->ump", H, w, onehot)
            G = np.einsum("ur,r,rm->um", present[:, :, 0].astype(float), w, onehot)
            A = pool.areas(P=P, G=G)
        v = pool.value(A, rule)
        wn, wo = pool.select(v, A)
        mc, ms = pool.model_codes[wn], pool.model_codes[wo]
        for j, m in enumerate(listed):
            arr = ms if j == SHORTLIST_WITH_NAMES else mc
            pos = np.where(arr == m)[0]
            places[b, j] = pos[0] + 1 if len(pos) else NOT_LISTED
        fifth[b], sixth[b] = v[wn[4]], v[wn[5]]
        same5[b] = set(mc[:SHORTLIST_WITH_NAMES]) == set(listed[:SHORTLIST_WITH_NAMES])
        same5_units[b] = set(wn[:SHORTLIST_WITH_NAMES]) == set(with0[:SHORTLIST_WITH_NAMES])
        same_free[b] = ms[0] == listed[SHORTLIST_WITH_NAMES]
    entries = {}
    for j, name in enumerate(names):
        p = places[:, j]
        top = 1 if j == SHORTLIST_WITH_NAMES else SHORTLIST_WITH_NAMES
        entries[name + (WITHOUT_NAMES if j == SHORTLIST_WITH_NAMES else "")] = {
            "prob_in_the_shortlist": float((p <= top).mean()), "median_place": float(np.median(p)),
            "place_q05_q95": [float(np.quantile(p, .05)), float(np.quantile(p, .95))], "prob_first_place": float((p == 1).mean())}
    gap = fifth - sixth
    return {"entries": entries, "share_same_five_models": float(same5.mean()), "share_same_five_units": float(same5_units.mean()),
            "share_same_without_names": float(same_free.mean()),
            "fifth_minus_sixth_median_q05_q95": [float(np.median(gap)), float(np.quantile(gap, .05)), float(np.quantile(gap, .95))]}


def same_five(pool: UnitPool, tensors: JudgementTensors, replicates: int = RESAMPLES, seed: int = SEED, boot_key: Callable | None = None,
              shortlist: list | None = None) -> dict:
    """The stability of the shortlist of one class for the two rules over the machines and the two schemes; the
    declared shortlist, when given, is checked for the harmonic rule, the rule of the shortlist."""
    return {rule: {scheme: stability(pool, tensors, rule, scheme, replicates, seed, boot_key, shortlist if rule == "harmonic" else None)
                   for scheme in SCHEMES} for rule in RULES}
