"""The measures at k from the order alone of the units of a class, and their difference from the positional control.

For every unit (configuration and rule) of a class the objects of the measures at k (rebased scores for the step and
the broken correlation, the scores of the launch for the slow drift) give, per machine and repetition, AUF1@k, AUP@k
and AUR@k with the condition of the node and with the order alone (every fault a true positive), corrected for chance;
the mean over the repetitions and then over the machines is the estimate. The boots are resampled inside every machine
(RESAMPLES replicates, seed SEED, the same draws for every unit); a replicate where a unit has no fault or only faults
is dropped. Every unit gets the 95% percentile intervals and, when it is judged on the same machines as the positional
control, the difference of its AUF1@k from the order alone from that of the control, with its interval and the share of
replicates where it is positive. Units, machines and boots follow the order of the names of the launch.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from ros2_anomaly.evaluation.area import MACHINES
from ros2_anomaly.evaluation.measures_at_k import corrected_for_chance

RESAMPLES, SEED = 2000, 20261124
POSITIONAL_CONTROL = "positional_oracle"
INFINITE = 1e300


def _measures(score, is_fault, true_positive):
    """AUF1, AUP, AUR corrected for chance, or None for a list with no fault or only faults."""
    P = int(is_fault.sum())
    if P == 0 or P == len(score):
        return None
    d = corrected_for_chance(score, is_fault, true_positive)
    return [d["AUF1"], d["AUP"], d["AUR"]]


def positional_control_table(objects: pd.DataFrame, fault_class: str, unit_key: Callable | None = None, boot_key: Callable | None = None,
                             replicates: int = RESAMPLES, seed: int = SEED) -> pd.DataFrame:
    """objects: fault_class, configuration, rule, repetition, machine, boot, is_fault, true_positive, score, rebased.
    unit_key(configuration, rule) and boot_key(boot): the order of the names of the launch (alphabetical by default)."""
    d = objects[(objects["fault_class"] == fault_class) & (objects["rebased"] == (fault_class != "slow_drift"))]
    d = d.assign(score=d["score"].replace(-np.inf, -INFINITE))
    units = sorted(set(zip(d["configuration"], d["rule"])), key=(lambda u: unit_key(*u)) if unit_key else None)
    machines = [m for m in MACHINES if m in set(d["machine"])]
    boots = {m: np.array(sorted(d[d["machine"] == m]["boot"].astype(str).unique(), key=boot_key)) for m in machines}
    pieces = {}
    for (c, r, rep, m, a), g in d.groupby(["configuration", "rule", "repetition", "machine", d["boot"].astype(str)]):
        pieces[(c, r, rep, m, a)] = (g["score"].to_numpy(float), g["is_fault"].to_numpy(bool), g["true_positive"].to_numpy(bool))
    reps = {u: sorted(d[(d["configuration"] == u[0]) & (d["rule"] == u[1])]["repetition"].unique()) for u in units}
    mach = {u: [m for m in machines if m in set(d[(d["configuration"] == u[0]) & (d["rule"] == u[1])]["machine"])] for u in units}
    empty = (np.zeros(0), np.zeros(0, bool), np.zeros(0, bool))

    def value(u, chosen):
        per_machine = []
        for m in mach[u]:
            per_rep = []
            for rep in reps[u]:
                bl = [pieces.get((u[0], u[1], rep, m, a), empty) for a in chosen[m]]
                p = np.concatenate([x[0] for x in bl])
                f = np.concatenate([x[1] for x in bl])
                t = np.concatenate([x[2] for x in bl])
                if len(p) == 0:
                    return None
                a1, a2 = _measures(p, f, t), _measures(p, f, f)
                if a1 is None:
                    return None
                per_rep.append(a1 + a2)
            per_machine.append(np.mean(per_rep, axis=0))
        return np.mean(per_machine, axis=0)

    estimate = {u: value(u, boots) for u in units}
    rng = np.random.default_rng(seed)
    rep_values = {u: [] for u in units}
    dropped = 0
    for _ in range(replicates):
        chosen = {m: rng.choice(boots[m], size=len(boots[m]), replace=True) for m in machines}
        val = {u: value(u, chosen) for u in units}
        if any(x is None for x in val.values()):
            dropped += 1
            continue
        for u in units:
            rep_values[u].append(val[u])
    control = [u for u in units if u[0].startswith(POSITIONAL_CONTROL)]
    assert len(control) == 1, control
    R = {u: np.array(rep_values[u]) for u in units}
    rows = []
    for u in units:
        lo, hi = np.percentile(R[u], [2.5, 97.5], axis=0)
        diff = R[u][:, 3] - R[control[0]][:, 3]
        same = mach[u] == mach[control[0]]
        e = estimate[u]
        rows.append(dict(fault_class=fault_class, configuration=u[0], rule=u[1], n_machines=len(mach[u]), repetitions=len(reps[u]),
                         auf1_at_k=e[0], auf1_at_k_low=lo[0], auf1_at_k_high=hi[0], aup_at_k=e[1], aur_at_k=e[2],
                         auf1_at_k_order_only=e[3], auf1_at_k_order_only_low=lo[3], auf1_at_k_order_only_high=hi[3], aup_at_k_order_only=e[4],
                         aur_at_k_order_only=e[5], order_only_minus_positional_control=(e[3] - estimate[control[0]][3]) if same else np.nan,
                         order_only_minus_positional_control_low=np.percentile(diff, 2.5) if same else np.nan,
                         order_only_minus_positional_control_high=np.percentile(diff, 97.5) if same else np.nan,
                         share_replicates_difference_positive=float(np.mean(diff > 0)) if same else np.nan, replicates=len(R[u]), dropped=dropped))
    return pd.DataFrame(rows)
