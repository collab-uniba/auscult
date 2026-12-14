"""The measures at k of the best unit of every model of the step and of the broken correlation.

Every unit given (in the tables of the paper, the best unit of its model with the harmonic mean over the machines) is
judged on the objects of its configuration and rule, as measures_at_k builds them: the clean stretches of twelve
windows before the fault and one positive per fault run of the class, the highest decision score of the first twelve
windows that the fault covers by half. The objects are built twice: on the scores as the launch wrote them and on the
scores rebased after the regime change of a run (rebase_runs, the rebasing of the alarm bench).

The measures are corrected for chance (measures_at_k.corrected_for_chance, in percent). With the condition of the
node, a fault is a true positive when it is caught with the right node at the most severe point where it is caught:
AUF1, AUP and AUR on the union of the folds of every machine, averaged over the repetitions and then over the machines.
With the order alone every fault is a true positive: AUF1, and the area under the ROC curve from AUR. Fold by fold:
per fold and machine the mean over the repetitions, then the mean over the machines of the fold, then the mean, the
standard deviation (divisor n - 1) and the number of the valid folds. Machines are taken in the order of area.MACHINES.
"""
from __future__ import annotations

from multiprocessing import Pool

import numpy as np
import pandas as pd

from ros2_anomaly.alarms.bench import rebase
from ros2_anomaly.evaluation import culprit_rank
from ros2_anomaly.evaluation.area import MACHINES, N_FOLDS
from ros2_anomaly.evaluation.measures_at_k import STRETCH_ROWS, Context, corrected_for_chance
from ros2_anomaly.evaluation.operating_points import POINT_LABELS as POINTS, WINDOW_SECONDS
from ros2_anomaly.evaluation.persistence import decision_scores

CLASSES = ("step", "broken_correlation")
SCORES = (("not_rebased", False), ("rebased", True))
MEASURES = ("auf1", "aup", "aur")
INFINITE = 1e300


def right_node_runs(per_run: pd.DataFrame, configurations, limit: int | None = None) -> dict:
    """(configuration, rule, repetition) -> the runs of the step and broken correlation caught with the right node at
    the most severe point where they are caught (culprit rank limit: limit, the one of the process when None)."""
    rk = culprit_rank.right_process_column(limit)
    a = per_run[per_run["fault_class"].isin(CLASSES) & per_run["configuration"].astype(str).isin(set(configurations))]
    a = a[["configuration", "rule", "repetition", "run", "point", "catch", rk]].copy()
    a = a[a["catch"].astype(bool)]
    a["right"] = a[rk].astype(object).where(a[rk].notna(), False).astype(str).str.lower().isin(("true", "1", "1.0"))
    a["severity"] = a["point"].astype(str).map({p: i for i, p in enumerate(POINTS)})
    a = a.sort_values("severity").drop_duplicates(["configuration", "rule", "repetition", "run"], keep="first")
    a = a[a["right"]]
    return {(c, r, int(p)): set(g["run"].astype(str)) for (c, r, p), g in a.groupby([a["configuration"].astype(str), a["rule"].astype(str), a["repetition"]])}


def rebase_runs(run, window_id, score, baseline_rows, changes: dict) -> np.ndarray:
    """The scores of a score file rebased after the regime change of every run in `changes` (run -> window of the
    change), on the rows that are not baseline rows; the other rows are left as they are."""
    s = np.asarray(score, float).copy()
    for r, c in changes.items():
        m = (run == r) & ~baseline_rows
        if not m.any():
            continue
        idx = np.flatnonzero(m)
        s[idx] = rebase(window_id[m], s[idx], None, c)[0]
    return s


def unit_objects(conf, rep, machine, fold, uses, ctx: Context, right: dict, changes: dict) -> list:
    """The objects of one score file for the units of the configuration that use it: uses is a list of (fault_class,
    rule, transform). Rows (fault_class, configuration, rule, repetition, machine, fold, rebased, is_fault,
    true_positive, score)."""
    z = ctx.load(ctx.files[(conf, rep, machine, fold)])
    info = z["info"]
    prot = str(info.get("protocol"))
    share = 0.6 if (prot == "P0" and info.get("kept", True)) else (1.0 if prot == "P0" else 0.0)
    step = int(info.get("step", 1))
    nr = int(np.ceil(STRETCH_ROWS / step))
    out = []
    for rebased in (False, True):
        score = np.asarray(z["score"], float)
        if rebased and str(info.get("arm")) != "slow_drift":
            score = rebase_runs(z["run"].astype(str), z["window_id"].astype(int), score, z["baseline"], changes)
        g = z["role"] == "judged"
        run, wid, s_all = z["run"][g].astype(str), z["window_id"][g].astype(int), score[g]
        for r in np.unique(run):
            ir = ctx.runs.get(r)
            if ir is None or ir["machine"] != machine or int(ir["fold"]) != fold:
                continue
            sel = run == r
            o = np.argsort(wid[sel], kind="stable")
            w, s = wid[sel][o], s_all[sel][o]
            keep = w >= int(np.ceil(share * ir["n_prologue"]))
            w, s = w[keep], s[keep]
            if not len(w):
                continue
            t0, t1 = (w - step + 1) * WINDOW_SECONDS, (w + 1) * WINDOW_SECONDS
            if ir["long_clean"]:
                clean = np.ones(len(w), bool)
            else:
                cover = np.clip(np.minimum(t1, ir["end_s"]) - np.maximum(t0, ir["start_s"]), 0, None) / (t1 - t0)
                clean = (cover == 0) & (t1 <= ir["start_s"])
            T = decision_scores(s)
            ip = np.flatnonzero(clean)
            nb = len(ip) // nr
            for fc, rule, transform in uses:
                x = T[transform]
                if nb:
                    for v in x[ip[:nb * nr]].reshape(nb, nr).max(1):
                        out.append((fc, conf, rule, rep, machine, fold, rebased, 0, 0, float(v)))
                if ir["long_clean"] or ir["fault_class"] != fc:
                    continue
                gu = np.flatnonzero(cover >= 0.5)
                pp = (w >= w[gu[0]]) & (w <= w[gu[0]] + (nr - 1) * step) if len(gu) else np.zeros(len(w), bool)
                v = float(x[pp].max()) if pp.any() else -np.inf
                out.append((fc, conf, rule, rep, machine, fold, rebased, 1, int(r in right.get((conf, rule, rep), ())), v))
    return out


OBJECT_COLUMNS = ["fault_class", "configuration", "rule", "repetition", "machine", "fold", "rebased", "is_fault", "true_positive", "score"]


def _measures(q: pd.DataFrame, condition: str) -> dict:
    tp = q["true_positive"] if condition == "node" else q["is_fault"]
    d = corrected_for_chance(q["score"].to_numpy(float), q["is_fault"].to_numpy(), tp.to_numpy())
    return {"auf1": d["AUF1"], "aup": d["AUP"], "aur": d["AUR"]}


def _by_machine(g: pd.DataFrame):
    present = set(g["machine"])
    return [(m, g[g["machine"] == m]) for m in MACHINES if m in present]


def unit_measures(unit: dict, objects: pd.DataFrame) -> dict:
    """The measures of one unit (fault_class, model, role, without_names, configuration, rule) from its objects."""
    g = objects[(objects["fault_class"] == unit["fault_class"]) & (objects["configuration"] == unit["configuration"]) & (objects["rule"] == unit["rule"])]
    row = {k: unit[k] for k in ("fault_class", "model", "role", "without_names", "configuration", "rule")}
    row["n_machines"] = g["machine"].nunique()
    for name, flag in SCORES:
        gg = g[g["rebased"] == flag]
        node, order = [], []
        per_machine = _by_machine(gg)
        for _, gm in per_machine:
            reps = [q for _, q in gm.groupby("repetition")]
            vn = [_measures(q, "node") for q in reps]
            vo = [_measures(q, "order") for q in reps]
            node.append(np.mean([d["auf1"] for d in vn]))
            order.append((np.mean([d["auf1"] for d in vo]), np.mean([d["aur"] for d in vo])))
        row[f"auf1_at_k_node_{name}"] = float(np.mean(node)) if node else np.nan
        row[f"auf1_at_k_order_only_{name}"] = float(np.mean([a for a, _ in order])) if order else np.nan
        row[f"auroc_{name}"] = float((1 + np.mean([b for _, b in order]) / 100) / 2) if order else np.nan
        for mes in ("aup", "aur"):
            pm = [np.mean([_measures(q, "node")[mes] for _, q in gm.groupby("repetition")]) for _, gm in per_machine]
            row[f"{mes}_at_k_node_{name}"] = float(np.mean(pm)) if pm else np.nan
        val = {}
        for kf in sorted(set(gg["fold"])):
            for m, gkm in _by_machine(gg[gg["fold"] == kf]):
                vs = [_measures(q, "node") for _, q in gkm.groupby("repetition")]
                val[(kf, m)] = {n: (float(np.nanmean([d[n] for d in vs])) if any(d[n] == d[n] for d in vs) else np.nan) for n in MEASURES}
        for n in MEASURES:
            per_k = []
            for kf in sorted({a for a, _ in val}):
                v = [val[(a, m)][n] for (a, m) in val if a == kf and val[(a, m)][n] == val[(a, m)][n]]
                if v:
                    per_k.append(float(np.mean(v)))
            row[f"{n}_at_k_fold_mean_{name}"] = float(np.mean(per_k)) if per_k else np.nan
            row[f"{n}_at_k_fold_std_{name}"] = float(np.std(per_k, ddof=1)) if len(per_k) > 1 else np.nan
            row[f"{n}_at_k_fold_valid_{name}"] = len(per_k)
    return row


def _work(arg):
    conf, rep, machine, fold, uses, ctx, right, changes = arg
    return unit_objects(conf, rep, machine, fold, uses, ctx, right, changes)


def model_measures(units: pd.DataFrame, ctx: Context, right: dict, changes: dict, processes: int = 4) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The table of the measures of the units (one row per unit, in the order given) and the objects. units: fault_class,
    model, role, without_names, configuration, rule, transform_at_k."""
    work = {}
    for x in units.itertuples(index=False):
        for key in ctx.files:
            if key[0] == x.configuration:
                work.setdefault(key, set()).add((x.fault_class, x.rule, x.transform_at_k))
    args = [(c, r, m, k, sorted(u), ctx, right, changes) for (c, r, m, k), u in work.items()]
    if processes > 1:
        with Pool(processes) as p:
            parts = p.map(_work, args, chunksize=4)
    else:
        parts = [_work(a) for a in args]
    objects = pd.DataFrame([row for part in parts for row in part], columns=OBJECT_COLUMNS)
    objects["score"] = objects["score"].replace(-np.inf, -INFINITE).replace(np.inf, INFINITE)
    table = pd.DataFrame([unit_measures(u, objects) for u in units.to_dict("records")])
    return table, objects
