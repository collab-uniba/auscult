"""Value of a unit over the machines and the shortlist rule of a fault class.

A unit is a configuration and a persistence rule under one training: each machine alone (no suffix), the two robots
together (suffix @two_robots, judged on the two robots) or the three machines together (suffix @all_three). Its value is
the harmonic mean of its areas over the machines it is judged on, zero when one area is zero. A model fitted on the
recording has no training: under the label of the two robots it is the same detector, with the same areas on the
robots, so those units do not count as one more configuration. For every class the shortlist is the five best
candidates that read the node names plus the best one that does not, each in the unit that gives it its best value;
ties go to the larger mean of the areas, then to the configuration and the rule in alphabetical order.

Two tables come from these rules: the shortlist document (shortlist_document) and the per-model table
(per_model_table), one row per model in its best unit with its per-fold statistics and its best unit under each
training.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ros2_anomaly.evaluation.area import harmonic_mean

TRAININGS = ("single_machine", "two_robots", "all_three")
TRAINING_PATTERN = r"@(two_robots|all_three)$"
SHORTLIST_WITH_NAMES, SHORTLIST_WITHOUT_NAMES = 5, 1
WITHOUT_NAMES_PREFIXES = ("name_free_",)
SAME_TOLERANCE = 1e-9
BORDER_TOLERANCE = 1e-6
ROBOT_AREAS = ["area_tiago", "area_tiago_pro"]
AREAS = ["area_tiago", "area_tiago_pro", "area_simulation"]
ROUND = 6


def training_of(configuration: pd.Series) -> pd.Series:
    """The training of every unit from the suffix of its configuration."""
    return configuration.str.extract(TRAINING_PATTERN)[0].fillna("single_machine")


def base_configuration(configuration: pd.Series) -> pd.Series:
    """The configuration without the suffix of the training."""
    return configuration.str.replace(TRAINING_PATTERN, "", regex=True)


def without_names(units: pd.DataFrame) -> pd.Series:
    """True for the models that do not read the node names: the column without_names when the table has it, else the
    prefix of the model name."""
    if "without_names" in units:
        return units["without_names"].astype(bool)
    return units["model"].str.startswith(WITHOUT_NAMES_PREFIXES)


def same_detector(units: pd.DataFrame, complete: bool = True) -> pd.DataFrame:
    """Per model: «all» is true when every unit of the model under the two robots has the same areas on the two robots
    (within SAME_TOLERANCE) as the same configuration and rule without training, «any» when at least one does.
    complete=True stops if a configuration and rule of the model is missing under one of the trainings; with
    complete=False a missing pair counts as different."""
    pairs = units if complete else units[units["training"].isin(["single_machine", "two_robots"])]
    w = pairs.pivot_table(index=["model", "base_configuration", "rule"], columns="training", values=ROBOT_AREAS, aggfunc="first")
    if complete:
        assert w.notna().all().all(), "a configuration and rule is missing under one of the trainings"
    same = ((w[("area_tiago", "two_robots")] - w[("area_tiago", "single_machine")]).abs() < SAME_TOLERANCE) & \
           ((w[("area_tiago_pro", "two_robots")] - w[("area_tiago_pro", "single_machine")]).abs() < SAME_TOLERANCE)
    if not complete:
        w2 = w[[(a, t) for a in ROBOT_AREAS for t in ("single_machine", "two_robots")]]
        same = same & w2.notna().all(axis=1)
    return same.groupby(level="model").agg(["all", "any"])


def _round(x):
    return None if pd.isna(x) else round(float(x), ROUND)


def _name_rank(u: pd.DataFrame, sort_key=None) -> np.ndarray:
    """The rank of every unit in the order of the names: sort_key(configuration, rule), or alphabetical (configuration,
    then rule) when none is given."""
    conf, rule = u["configuration"].astype(str).to_numpy(), u["rule"].astype(str).to_numpy()
    if sort_key is None:
        return np.lexsort((rule, conf)).argsort()
    return np.array([sort_key(c, r) for c, r in zip(conf, rule)])


def shortlist_document(units: pd.DataFrame, check: pd.DataFrame | None = None,
                       n_with: int = SHORTLIST_WITH_NAMES, n_without: int = SHORTLIST_WITHOUT_NAMES, sort_key=None) -> dict:
    """The shortlist of one fault class from its candidate units.

    units: one row per unit (configuration and rule), with model, role, configuration, rule and the three areas; only
    the candidates count. check: the same units from an independent implementation of the area (configuration, rule,
    three areas): the units judged on three machines must agree within 1e-6, and the largest difference is reported.
    sort_key: as in per_model_table, the order of the names of the launch for the ties.
    Returns the entries of the shortlist with their units under the other trainings, and the border of the list."""
    u = units[units["role"] == "candidate"].copy()
    u["_name_rank"] = _name_rank(u, sort_key)
    u["training"] = training_of(u["configuration"])
    assert set(u["training"]) == set(TRAININGS), set(u["training"])
    u["base_configuration"] = base_configuration(u["configuration"])
    assert not u.duplicated(["configuration", "rule"]).any()
    dmax = None
    if check is not None:
        p = check[check["role"] == "candidate"]
        z = u[u["training"] != "two_robots"].merge(p[["configuration", "rule"] + AREAS], on=["configuration", "rule"],
                                                   suffixes=("", "_check"), validate="1:1")
        assert len(z) == len(p) == int((u["training"] != "two_robots").sum()), (len(z), len(p))
        dmax = max(float((z[k] - z[k + "_check"]).abs().max()) for k in AREAS)
        assert dmax < 1e-6, dmax
    assert u[u["training"] != "two_robots"][AREAS].notna().all().all()
    assert u[u["training"] == "two_robots"]["area_simulation"].isna().all() and u[u["training"] == "two_robots"][ROBOT_AREAS].notna().all().all()
    per_model = same_detector(u, complete=True)
    mixed = per_model[per_model["all"] != per_model["any"]]
    u["same_detector"] = u["model"].map(per_model["all"])
    robots = u[ROBOT_AREAS].apply(lambda r: harmonic_mean(r.to_numpy(float)), axis=1)
    three = u[AREAS].apply(lambda r: harmonic_mean(r.to_numpy(float)) if r.notna().all() else np.nan, axis=1)
    u["value"] = np.where(u["training"] == "two_robots", np.where(u["same_detector"], np.nan, robots), three)
    u["worst"] = np.where(u["training"] == "two_robots", u[ROBOT_AREAS].min(axis=1), u[AREAS].min(axis=1, skipna=False))
    u["mean"] = u[AREAS].mean(axis=1)
    v = u.dropna(subset=["value"]).sort_values(["value", "mean", "_name_rank"], ascending=[False, False, True])
    m = v.groupby("model", sort=False).head(1).copy()
    m["without_names"] = without_names(m)
    with_n, without_n = m[~m["without_names"]], m[m["without_names"]]
    border_with = with_n["value"].iloc[n_with - 1:n_with + 1].tolist()
    border_without = without_n["value"].iloc[n_without - 1:n_without + 1].tolist()
    assert border_with[0] - border_with[1] > BORDER_TOLERANCE and border_without[0] - border_without[1] > BORDER_TOLERANCE, (border_with, border_without)
    entries = []
    for _, r in pd.concat([with_n.head(n_with), without_n.head(n_without)]).iterrows():
        siblings = u[(u["base_configuration"] == r["base_configuration"]) & (u["rule"] == r["rule"])]
        others = {x["training"]: {"tiago": _round(x["area_tiago"]), "tiago_pro": _round(x["area_tiago_pro"]),
                                  "simulation": _round(x["area_simulation"])} for _, x in siblings.iterrows()}
        best_per_training = {}
        for t in ("single_machine", "all_three", "two_robots"):
            q = u[(u["model"] == r["model"]) & (u["training"] == t)]
            val = (q[ROBOT_AREAS] if t == "two_robots" else q[AREAS]).apply(lambda r_: harmonic_mean(r_.to_numpy(float)), axis=1)
            i = val.idxmax()
            best_per_training[t] = {"configuration": q.loc[i, "configuration"], "rule": q.loc[i, "rule"], "area_harmonic": round(float(val.loc[i]), ROUND)}
        entries.append({"model": r["model"], "without_names": bool(r["without_names"]), "configuration": r["configuration"], "rule": r["rule"],
                        "training": r["training"], "same_detector_under_both_labels": bool(r["same_detector"]),
                        "judged_machines": 2 if r["training"] == "two_robots" else 3,
                        "area_tiago": round(float(r["area_tiago"]), ROUND), "area_tiago_pro": round(float(r["area_tiago_pro"]), ROUND),
                        "area_simulation": _round(r["area_simulation"]),
                        "area_harmonic": round(float(r["value"]), ROUND), "area_worst_machine": round(float(r["worst"]), ROUND),
                        "same_configuration_in_other_trainings": others, "best_unit_per_training": best_per_training})
    return {"entries": entries, "candidates": int(m.shape[0]), "models_fitted_on_run": int(per_model["all"].sum()),
            "models_with_mixed_labels": sorted(mixed.index.tolist()),
            "first_excluded_with_names": {"model": with_n["model"].iloc[n_with], "area_harmonic": round(border_with[1], ROUND),
                                          "distance_from_last_entered": round(border_with[0] - border_with[1], ROUND)},
            "second_without_names": {"model": without_n["model"].iloc[n_without], "area_harmonic": round(border_without[1], ROUND),
                                     "distance_from_first": round(border_without[0] - border_without[1], ROUND)},
            "max_difference_between_the_two_implementations_on_three_machine_units": dmax}


def per_model_table(units: pd.DataFrame, fold_areas: pd.DataFrame, shortlist_entries: list[dict] | None = None,
                    sort_key=None) -> pd.DataFrame:
    """One row per model in its best unit, with every column of the unit and: area_harmonic, same_detector,
    base_configuration, the mean, standard deviation (divisor n-1) and number over the folds of the harmonic mean of
    the areas of the machines judged in the fold (area_fold_harmonic_mean, _std, _valid), and for every training its
    best unit and areas (prefix <training>__).

    units: every unit of the class (candidates and anchors), with model, role, without_names, configuration, rule,
    training, area_mean and the three areas. fold_areas: configuration, rule, fold and area, one row per machine
    judged in the fold. shortlist_entries: when given, the five best candidates with names and the best without names
    must be those entries (model, configuration, rule). sort_key maps (configuration, rule) to the rank that breaks
    the ties of the areas, the order of the names of the launch (alphabetical, configuration then rule, when none is
    given): the best unit of a model and the order of the rows follow it."""
    u = units.copy()
    u["_name_rank"] = _name_rank(u, sort_key)
    u["area_harmonic"] = [harmonic_mean(r) for r in u[AREAS].to_numpy(float)]
    u["base_configuration"] = base_configuration(u["configuration"])
    same = same_detector(u, complete=False)["all"]
    u["same_detector"] = u["model"].map(same).fillna(False).astype(bool)
    in_play = u[~(u["same_detector"] & (u["training"] == "two_robots"))]
    v = in_play.sort_values(["area_harmonic", "area_mean", "_name_rank"], ascending=[False, False, True])
    m = v.groupby("model", sort=False).head(1).copy()
    if shortlist_entries is not None:
        cand = m[m["role"] == "candidate"]
        with_n, without_n = cand[~cand["without_names"].astype(bool)], cand[cand["without_names"].astype(bool)]
        expected = [(x["model"], x["configuration"], x["rule"]) for x in shortlist_entries]
        got = [(r.model, r.configuration, r.rule) for r in pd.concat([with_n.head(SHORTLIST_WITH_NAMES), without_n.head(SHORTLIST_WITHOUT_NAMES)]).itertuples()]
        assert got == expected, (got, expected)
    pf = fold_areas.merge(m[["configuration", "rule"]], on=["configuration", "rule"])
    stat = {}
    for (cf, rg), g in pf.groupby(["configuration", "rule"]):
        per_k = [harmonic_mean(gk["area"].to_numpy(float)) for _, gk in g.groupby("fold")]
        per_k = [x for x in per_k if x == x]
        stat[(cf, rg)] = (float(np.mean(per_k)) if per_k else np.nan, float(np.std(per_k, ddof=1)) if len(per_k) > 1 else np.nan, len(per_k))
    for j, name in enumerate(("area_fold_harmonic_mean", "area_fold_harmonic_std", "area_fold_harmonic_valid")):
        m[name] = [stat.get((r.configuration, r.rule), (np.nan,) * 3)[j] for r in m.itertuples()]
    for t in ("single_machine", "two_robots", "all_three"):
        g = u[u["training"] == t].sort_values(["area_harmonic", "area_mean", "_name_rank"], ascending=[False, False, True]).groupby("model", sort=False).head(1).set_index("model")
        for col in ("configuration", "rule", "area_tiago", "area_tiago_pro", "area_simulation", "area_harmonic"):
            m[f"{t}__{col}"] = m["model"].map(g[col])
    return m.sort_values(["area_harmonic", "area_mean"], ascending=[False, False]).drop(columns="_name_rank")
