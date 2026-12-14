"""Tests of reproduce/launch_shortlist.py on synthetic data only: no real boot, no real score, no held-out run.

The central property: judging a development fold as the held-out group (a trial) gives the numbers of the outer loop
of the meter for that fold, because the held-out judgement is the meter with the held-out boots in place of the judged
fold and nothing else.
"""
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ros2_anomaly.evaluation import event_metrics
from ros2_anomaly.orchestration.launch import meter
from ros2_anomaly.reproduce import launch_shortlist as LS
from tests.launch import synthetic_launch as S

REPO = Path(__file__).resolve().parents[3]
FIELDS = ("ep", "ore", "false_alarms", "shams", "stretches", "n_run", "theta", "k_cu", "calibration_lam",
          "calibration_hours", "threshold", "error")


# ---------------------------------------------------------------- the shortlist of the launch
def test_the_shortlist_of_the_launch():
    doc = LS.read_shortlist()
    order = {r[1] for r in csv.reader(open(REPO / "configs/schema/order_configurations.tsv"), delimiter="\t")
             if len(r) == 2 and not r[0].startswith("#")}
    entries = [(cl, v) for cl in LS.CLASSES for v in doc["classes"][cl]]
    assert len(entries) == 18
    for cl, v in entries:
        assert v["configuration"] in order, v["configuration"]
        assert v["rule"] in event_metrics.RULES + ("G",)
        assert v["training"] in LS.DATASETS_OF
        suffix = "@" + v["configuration"].split("@", 1)[1] if "@" in v["configuration"] else ""
        assert suffix == LS.SUFFIX_OF[v["training"]]
        area = v["development_area"]
        values = [area["per_machine"][m] for m in LS.MACHINES]
        assert area["worst_machine"] == min(values)
        assert area["harmonic_mean"] == pytest.approx(3 / sum(1 / x for x in values), abs=2e-6)
    # in every class the entries are ranked by the harmonic mean of the area, the name-free detector last
    for cl in LS.CLASSES:
        named = [v for v in doc["classes"][cl] if not v["name_free"]]
        assert len(named) == 5 and doc["classes"][cl][-1]["name_free"]
        hm = [v["development_area"]["harmonic_mean"] for v in named]
        assert hm == sorted(hm, reverse=True)


# ---------------------------------------------------------------- the trial is the outer loop
def _trial_and_outer(model, k, group="S"):
    asg = S.assignment()
    idx, kf = meter.build_index(asg)
    d, man, run_boot = S.universe(asg, model, seed=3)
    info = dict(S.INFO, model=model, protocol="P0")
    idx_t = LS.trial_index(idx, k, group)
    src_t, dropped = meter.source_from_data("f", d, info, man, run_boot, idx_t, safety_belt=False, fitted_on_run=True)
    assert not dropped
    src_o, _ = meter.source_from_data("f", d, info, man, run_boot, idx, fitted_on_run=True)
    machines = sorted({r["machine"] for r in src_t.segs}, key=meter.machine_key)
    p = dict(sources=[src_t], T=tuple(x for x in range(kf) if x != k), ids=dict(configuration=model), rules=("S", "CU"),
             machines=machines)
    judgements, per_run, cals = LS.Judge.judge_entry(p, (group,))
    outer = [s for s in meter.schemes(kf, inner=False) if s[1] == k][0]
    return judgements, per_run, cals, src_o, outer


@pytest.mark.parametrize("k,group", [(0, "S"), (3, "S"), (1, "D")])
def test_a_trial_gives_the_outer_loop(k, group):
    judgements, per_run, cals, src_o, outer = _trial_and_outer("mean", k, group)
    assert len(judgements) == 2 * 2 * 4 and len(cals) == len(judgements)
    for g in judgements:
        assert g["judged_fold"] == group and g["schema"] == f"test_{group}"
        ge, rr, _ = meter.judge_scheme([src_o], g["machine"], outer, g["rule"], g["point_value"], {})
        for c in FIELDS:
            a, b = g.get(c), ge.get(c)
            assert a == b or (isinstance(a, float) and np.isnan(a) and np.isnan(b)), (c, a, b)
        mine = [r for r in per_run if r["machine"] == g["machine"] and r["rule"] == g["rule"]
                and r["point_value"] == g["point_value"]]
        assert [(r["run"], r["catch"], r["delay_s"], r["chance"]) for r in mine] == \
               [(r["run"], r["catch"], r["delay_s"], r["chance"]) for r in rr]
        assert all(r["fold"] == group for r in mine)


def test_a_trial_never_calibrates_on_the_trial_fold():
    """Negative: with the trial fold among the calibration folds the threshold changes somewhere."""
    asg = S.assignment()
    idx, kf = meter.build_index(asg)
    d, man, run_boot = S.universe(asg, "mean", seed=3, perturb_fold=2)
    idx_t = LS.trial_index(idx, 2)
    src, _ = meter.source_from_data("f", d, dict(S.INFO, model="mean", protocol="P0"), man, run_boot, idx_t,
                                    safety_belt=False, fitted_on_run=True)
    good = dict(sources=[src], T=(0, 1, 3, 4), ids={}, rules=("S",), machines=["simulation"])
    g_ok, _, _ = LS.Judge.judge_entry(good, ("S",))
    # the same runs also as calibration rows of fold 2, and fold 2 among the calibration folds
    leak = meter.Source("f", src.segs + [dict(r, fold=2) for r in src.segs if r["fold"] == "S"], fitted_on_run=True)
    g_leak, _, _ = LS.Judge.judge_entry(dict(good, sources=[leak], T=(0, 1, 2, 3, 4)), ("S",))
    assert [g["n_run"] for g in g_ok] == [g["n_run"] for g in g_leak]
    assert [g["theta"] for g in g_ok] != [g["theta"] for g in g_leak]


# ---------------------------------------------------------------- the held-out boots
def test_the_held_out_index():
    asg = S.assignment()
    idx, _ = meter.build_index(asg)
    idx.forbidden.update({940: "sealed", 941: "division_test", 990: "sealed"})
    perimeter = {"machines": {
        "simulation": {"sealed": [{"group": "g", "blocks": [{"block": 940, "boot": "boot_sim_s"}]}],
                       "division_test": [{"block": 941, "boot": "boot_sim_d"}]},
        "r238": {"sealed": [{"group": "g", "blocks": [{"block": 990, "boot": "boot_r_s"},
                                                      {"block": 991, "boot": "boot_r_s"}]}],
                 "division_test": [{"block": 992, "boot": None}]}}}
    boots = LS.held_out_boots(perimeter)
    assert boots["r238"]["S"] == {"boot_r_s": {990, 991}} and boots["simulation"]["D"] == {"boot_sim_d": {941}}
    assert boots["r238"]["D"] == {"None": {992}}
    new = LS.held_out_index(idx, perimeter)
    assert new["boot_sim_s"] == ("simulation", "S") and new["boot_sim_d"] == ("simulation", "D")
    assert new.blocks["boot_r_s"] == {990, 991}
    assert not {940, 941, 990} & set(new.forbidden)
    assert {940, 941, 990} <= set(idx.forbidden)                      # the index of the launch is not touched
    assert all(new[a] == idx[a] for a in idx)
    clash = {"machines": {"simulation": {"sealed": [{"block": 900, "boot": next(iter(idx))}]}}}
    with pytest.raises(SystemExit):
        LS.held_out_index(idx, clash)


def test_the_trial_index():
    asg = S.assignment()
    idx, _ = meter.build_index(asg)
    t = LS.trial_index(idx, 1, "D")
    assert {a for a, (m, f) in t.items() if f == "D"} == {a for a, (m, f) in idx.items() if f == 1}
    assert t.sha == idx.sha and t.blocks == idx.blocks and t.forbidden == idx.forbidden


# ---------------------------------------------------------------- the table of the entries
def _table():
    def fo(name, conf, datasets, reps=1):
        return dict(form=name, configuration=conf, datasets=list(datasets), downstream_listing={
            ds: dict(repetitions=reps, rows=[dict(repetition=r, model=conf.split("@")[0], adapted_on_run=True,
                                                  role="candidate", leak=False,
                                                  files=[dict(file=f"/x/{conf}__{ds}__r{r}.npz")])
                                             for r in range(reps)]) for ds in datasets})
    entries = []
    for n in range(1, 19):
        cl = LS.CLASSES[(n - 1) // 6]
        conf, rule = f"model_{n}", "K36"
        if n in (2, 9):
            conf = "shared"                                    # one row serving a Step and a Broken Correlation entry
        if n == 14:
            conf, rule = "shared", "S"                          # the same configuration with another rule
        forms = [fo("shortlist", conf, ("tiago", "tiago_pro", "simulation"))]
        if n == 1:
            forms.append(fo("pool_all_three", conf + "@all_three", ("all_three",)))
        rounds = [g for g in LS.ROUNDS if g == "official" or cl in LS.G2_CLASSES]
        entries.append(dict(entry_number=n, entry_class=cl, configuration=conf, rule=rule, rounds=rounds, forms=forms))
    return dict(entries=entries)


def test_the_entries_of_a_row_and_their_columns():
    t = _table()
    ch = LS.choices(t, "official")
    assert ch["shared"] == {"K36": [2, 9], "S": [14]} and ch["model_1@all_three"] == {"K36": [1]}
    assert "shared" in LS.choices(t, "G2") and LS.choices(t, "G2")["shared"] == {"K36": [2, 9]}
    assert LS.entries_of_a_rule(t, "official", "shared", "tiago", "K36") == \
        [(2, "Step", "shortlist"), (9, "Broken Correlation", "shortlist")]
    rows = pd.DataFrame(dict(configuration=["shared", "shared", "model_3"], dataset=["tiago", "tiago", "simulation"],
                             rule=["K36", "S", "K36"]))
    LS.entry_columns(t, "official", rows)
    assert list(rows.entry_number) == ["2 9", "14", "3"]
    assert list(rows.entry_class) == ["Step|Broken Correlation", "Slow Drift", "Step"]
    assert list(rows.entry_form) == ["shortlist"] * 3


def test_the_development_listing_and_a_row_of_the_held_out_listing():
    t = _table()
    rows = LS.development_listing(t, "official")
    keys = [(r["configuration"], r["file"][0].split("__")[1]) for r in rows]
    assert len(keys) == len(set(keys)) and ("shared", "tiago") in keys       # a configuration of two entries once
    assert len(rows) == 3 * 17 - 3                                             # 18 entries, "shared" three times
    pool = LS.development_listing(t, "official", only_entries={1}, form_name="pool_all_three")
    assert [r["configuration"] for r in pool] == ["model_1@all_three"]
    r = LS.listing_row(t, 9, "tiago", 0, "/held_out/a.npz")
    assert r["configuration"] == "shared" and r["file"] == ["/held_out/a.npz"] and r["protocol"] == "P0"
    for bad in ((9, "all_three", 0), (9, "tiago", 3)):
        with pytest.raises(SystemExit):
            LS.listing_row(t, *bad, "/held_out/a.npz")


def _prepared(rows):
    return [dict(ids=dict(configuration=c, dataset=d, repetition=r)) for c, d, r in rows]


def test_the_coverage_of_the_entries():
    t = _table()
    full = [(v["configuration"], ds, 0) for v in t["entries"] for ds in ("tiago", "tiago_pro", "simulation")]
    full = sorted(set(full))
    problems, gaps, state = LS.entries_coverage(t, "official", _prepared(full), {})
    assert not problems and not gaps and state[14]["state"] == "judged"
    problems, gaps, state = LS.entries_coverage(t, "official", _prepared([x for x in full if x[0] != "model_3"]), {})
    assert not problems and gaps and state[3] == {"state": "absent"}
    problems, _, _ = LS.entries_coverage(t, "official", _prepared(full + [("model_1@all_three", "all_three", 0)]), {})
    assert any("several forms" in p for p in problems)
    problems, _, state = LS.entries_coverage(t, "official", _prepared(full), {3: "no file"})
    assert any("declared out" in p for p in problems) and state[3]["state"] == "out"
    problems, gaps, state = LS.entries_coverage(t, "official", _prepared(full + [("model_4", "tiago", 1)]), {})
    assert any("repetitions [1]" in p for p in problems)


# ---------------------------------------------------------------- rows without attribution, files refused
def test_rows_without_attribution_follow_the_culprit_limit():
    pr = pd.DataFrame(dict(catch=[True, True, False, True], attribution=["node", "node", "node", "not_attributed"],
                           arm=["a", "a", "a", "a"], att_proc_K1=[True, np.nan, np.nan, np.nan],
                           att_proc_K5=[True, True, np.nan, np.nan]))
    assert list(LS.missing_attribution(pr, 1).index) == [1]
    assert list(LS.missing_attribution(pr, 5).index) == []
    pr.loc[2, "arm"] = ""
    assert list(LS.missing_attribution(pr, 5).index) == [2]
    with pytest.raises(SystemExit):
        LS.missing_attribution(pr, 2)


def test_refused_score_files(tmp_path):
    base = dict(run=np.array(["block900__run_01"]), role=np.array(["judged"]), window_id=np.array([0]),
                score=np.array([0.0]))
    ok = tmp_path / "ok.npz"
    np.savez(ok, **base, info=json.dumps(dict(arm="slow_drift")), renumbered=np.array(1))
    LS.check_file(ok)
    for name, extra, info in (("thin", dict(thinned=np.array(1)), dict(arm="new_models")),
                              ("raw", {}, dict(arm="slow_drift"))):
        f = tmp_path / f"{name}.npz"
        np.savez(f, **base, **extra, info=json.dumps(info))
        with pytest.raises(SystemExit):
            LS.check_file(f)


def test_cells_compared_with_the_outer_loop():
    assert LS._same(True, "True") and LS._same("1.0", True) and not LS._same(True, "0")
    assert LS._same(1.0, 1.0 + 1e-13) and not LS._same(1.0, 1.0 + 1e-9)
    assert LS._same(np.nan, "") and LS._same(None, "nan") and not LS._same(None, 0)
    assert LS._same("node", "node") and not LS._same("node", "process")


def test_the_held_out_listings():
    t = _table()
    for v in t["entries"]:
        v["adapted_on_run"] = v["entry_number"] == 1
    adapted = {"model_1@all_three": "/held_out/pool.npz"}
    trained = {(v["configuration"], ds, 0): [f"/held_out/{v['configuration']}__{ds}.npz"]
               for v in t["entries"] if v["entry_number"] != 1 for ds in ("tiago", "tiago_pro", "simulation")}
    g2, official, prov = LS.held_out_listings(t, adapted, trained, entries_out=(18,))
    assert official[0] == dict(configuration="model_1@all_three", repetition=0, model="model_1", adapted_on_run=True,
                               role="candidate", leak=False, protocol="P0", file=["/held_out/pool.npz"])
    keys = [(r["configuration"], r["file"][0]) for r in official]
    assert len(keys) == len(set(keys)) and not any(c == "model_18" for c, _ in keys)
    assert len(official) == 1 + 3 * 14 and len(g2) == 1 + 3 * 10          # "shared" once; entry 18 out
    assert {r["configuration"] for r in g2} <= {r["configuration"] for r in official}
    assert prov["model_1@all_three|all_three|r0"]["provenance"] == "lane adapted on the run"
