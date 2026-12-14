"""Tests of selection.py: a case built by hand and a whole synthetic case passed through the meter.

The outcomes and the reasons that the selection writes into its document are checked on their text, so the
assertions change with the messages.
"""
import json

import numpy as np
import pandas as pd
import pytest

from ros2_anomaly.orchestration.launch import meter, selection
from tests.launch import synthetic_launch as S


# ---------------------------------------------------------------- case built by hand
def tables(spec, machines=("simulation", "r238"), k=5):
    """spec: {conf: dict(modello, ruolo, costo, falsi, rip={rep: {machine: {class: (catches, runs, chance)}}})}.
    Only the outer scheme; the runs of a class go round the folds."""
    pr, pg = [], []
    for conf, c in spec.items():
        for rep, per_m in c["rip"].items():
            ids = dict(configuration=conf, repetition=rep, model=c["model"], protocol="P0", rule="S",
                       point_value=1 / 3, selection_role=c["role"], cost_s=c.get("cost", 1.0),
                       leak=c.get("leak", False), schema="outer", inner_fold=-1)
            for m in machines:
                ids = dict(ids, dataset=f"L_{m}")              # One dataset per machine
                for e in range(k):
                    pg.append(dict(ids, machine=m, outer_fold=e, error=None, ep=c.get("false_alarms", 0.0), ore=1.0,
                                   shams=0, stretches=1, calibration_in_sample=False))
                for cl, (catches, n, chance) in per_m[m].items():
                    for i in range(n):
                        pr.append(dict(ids, machine=m, outer_fold=i % k, run=f"{m}_{cl}_{i}", fault_class=cl,
                                       type="x", catch=i < catches, delay_s=10.0 + c.get("slow", 0),
                                       chance=chance / n))
    return pd.DataFrame(pr), pd.DataFrame(pg)


def _same(step, broken_correlation):
    return {"simulation": {"Step": step, "Broken Correlation": broken_correlation}, "r238": {"Step": step, "Broken Correlation": broken_correlation}}


SPEC = {
    "random": dict(model="random", role="null", rip={0: _same((2, 10, 0), (2, 10, 0))}),
    "z": dict(model="zscore", role="floor",
              rip={0: {"simulation": {"Step": (10, 10, 0), "Broken Correlation": (8, 10, 0)},
                       "r238": {"Step": (10, 10, 0), "Broken Correlation": (4, 10, 0)}}}),
    # A: Step 9 and 8 -> worst 6; BC 9 and 6, above the floor (8+1, 4+1) by one run
    "A": dict(model="A", role="candidate", cost=10,
              rip={0: {"simulation": {"Step": (9, 10, 0), "Broken Correlation": (9, 10, 0)},
                       "r238": {"Step": (8, 10, 0), "Broken Correlation": (6, 10, 0)}}}),
    # B: strong on one machine, weak on the other
    "B": dict(model="B", role="candidate", cost=1,
              rip={0: {"simulation": {"Step": (10, 10, 0), "Broken Correlation": (2, 10, 0)},
                       "r238": {"Step": (3, 10, 0), "Broken Correlation": (2, 10, 0)}}}),
    # C: worst distance 6.5, half a run above A, but it costs more: tie within one run, A wins
    "C": dict(model="C", role="candidate", cost=50,
              rip={0: {"simulation": {"Step": (9, 10, 0), "Broken Correlation": (2, 10, 0)},
                       "r238": {"Step": (9, 10, 0.5), "Broken Correlation": (2, 10, 0)}}}),
    # D: everything caught but one false alarm per hour at 1/3: not admitted
    "D": dict(model="D", role="candidate", cost=0.1, false_alarms=1.0, rip={0: _same((10, 10, 0), (10, 10, 0))}),
    # E: two repetitions, the worse one catches 4 Steps on sim: minimum over the repetitions
    "E": dict(model="E", role="candidate", cost=0.1,
              rip={0: _same((10, 10, 0), (2, 10, 0)),
                   1: {"simulation": {"Step": (4, 10, 0), "Broken Correlation": (2, 10, 0)},
                       "r238": {"Step": (10, 10, 0), "Broken Correlation": (2, 10, 0)}}}),
    # F: BC with the highest worst distance (6) but below the floor on the simulation (8 < 8+1)
    "F": dict(model="F", role="candidate", cost=0.1,
              rip={0: {"simulation": {"Step": (2, 10, 0), "Broken Correlation": (8, 10, 0)},
                       "r238": {"Step": (2, 10, 0), "Broken Correlation": (10, 10, 0)}}}),
    # G: candidate with a declared leak, out anyway
    "G": dict(model="G", role="candidate", cost=0.1, leak=True, rip={0: _same((10, 10, 0), (10, 10, 0))}),
}


def test_expected_winner_on_the_built_case():
    pr, pg = tables(SPEC)
    pr, pg = selection.prepare(pr, pg)
    t = selection.table(pr, pg, 1 / 3, "catch")
    st = selection.choose(t, "Step")
    assert st["bars"] == {"r238": 2.0, "simulation": 2.0}
    d = {c["conf"]: c for c in st["ranking"]}
    assert d["A|S"]["worst_distance"] == 6 and d["C|S"]["worst_distance"] == 6.5
    assert d["B|S"]["worst_distance"] == 1 and d["E|S"]["worst_distance"] == 2
    assert not d["D|S"]["admitted"] and not d["G|S"]["admitted"]
    assert st["choice"] == "A|S" and set(st["tied_within_one_run"]) == {"A|S", "C|S"}
    broken_correlation = selection.choose(t, "Broken Correlation")
    assert broken_correlation["floor"] == {"r238": 4.0, "simulation": 8.0}
    dbc = {c["conf"]: c for c in broken_correlation["ranking"]}
    assert dbc["F|S"]["worst_distance"] == 6 and dbc["F|S"]["exceeds_floor"] is False
    assert broken_correlation["choice"] == "A|S"
    # without A nobody beats the floor: the class stays without a specialist, and says so
    spec = {k: v for k, v in SPEC.items() if k != "A"}
    pr, pg = selection.prepare(*tables(spec))
    broken_correlation = selection.choose(selection.table(pr, pg, 1 / 3, "catch"), "Broken Correlation")
    assert broken_correlation["choice"] is None and broken_correlation["outcome"] == "none beats the univariate floor"


def test_attributed_measure():
    """With the attributed catch the node counts: A catches everything but attributes little, H catches less and
    attributes."""
    spec = {"random": SPEC["random"], "z": SPEC["z"],
            "A": dict(model="A", role="candidate", rip={0: _same((10, 10, 0), (10, 10, 0))}),
            "H": dict(model="H", role="candidate", rip={0: _same((8, 10, 0), (10, 10, 0))})}
    pr, pg = tables(spec)
    pr["att_proc_K5"] = np.where(pr.model == "A", pr.run.str.endswith(("_0", "_1", "_2")), pr.catch)
    pr["chance_att_proc_K5"] = 0.0
    pr, pg = selection.prepare(pr, pg)
    assert selection.choose(selection.table(pr, pg, 1 / 3, "catch"), "Step")["choice"] == "A|S"
    assert selection.choose(selection.table(pr, pg, 1 / 3, "attributed"), "Step")["choice"] == "H|S"


# ---------------------------------------------------------------- whole case, from the meter
# Machines and pools come from the synthetic assignment (pool L_two on sim and r238)
ROUTES = dict(machines=["r238", "simulation"], composition={"L_two": ["r238", "simulation"], "all": ["r238", "simulation"]})
CONF = {"good": "candidate", "mean": "candidate", "random": "null", "step_only": "floor"}
MODEL = {"good": "good", "mean": "mean", "random": "random", "step_only": "zscore"}


def _meter(assignment, perturb=None):
    pr, pg = [], []
    k = int(assignment["k"])
    for name, role in CONF.items():
        so = S.source(assignment, name, seed=7, perturb_fold=perturb)
        ids = dict(configuration=name, repetition=0, model=MODEL[name], protocol="P0", cost_s=1.0,
                   selection_role=role, leak=False, dataset="L_two", model_identity=MODEL[name])
        g, r = meter.evaluate([so], k, ids, point_values=(1 / 3,), rules=("S", "K36"), with_vus=False)
        pg += g
        pr += r
    return pd.DataFrame(pr), pd.DataFrame(pg)


@pytest.fixture(scope="module")
def two_worlds():
    assignment = S.assignment()
    return assignment, _meter(assignment), _meter(assignment, perturb=0)


def test_whole_and_nested_selection(two_worlds, tmp_path, monkeypatch):
    assignment, (pr, pg), _ = two_worlds
    res = selection.select(pr, pg, measure="catch", **ROUTES)
    assert res["whole_data"]["Step"]["choice"] == "good|S"
    assert res["whole_data"]["Broken Correlation"]["choice"].startswith("good|")
    assert res["whole_data"]["Slow Drift"]["choice"].startswith("good|")
    # inside, with fewer hours of clean data, the rule S is sometimes not admitted: the configuration changes, the
    # model does not
    st = res["stability"]["Step"]
    assert st["out_of"] == 5 and st["most_frequent_model_count"] == 5 and st["model_equal_to_whole_data"] == 5
    assert st["equal_to_whole_data"] == sum(s == "good|S" for s in st["choices_per_fold"])
    assert all(s.startswith("good|") for s in st["choices_per_fold"])
    for a in res["nested"]:
        for cl, x in a["fault_classes"].items():
            assert set(x["on_outer_fold"]) <= {"simulation", "r238"}
    # writing: fingerprint, inputs, no rewriting
    f_run, f_judge = tmp_path / "per_run.csv", tmp_path / "per_judgement.csv"
    pr.to_csv(f_run, index=False)
    pg.to_csv(f_judge, index=False)
    out = tmp_path / "fixed_selection.json"
    f_assignment = tmp_path / "fold.json"
    f_assignment.write_text(json.dumps(assignment))
    f_inputs = tmp_path / "inputs.json"
    f_inputs.write_text(json.dumps(dict(test_mode=False, assignment={"content_sha256": assignment["content_sha256"]},
                                        outputs={"r": selection.sha256(f_run), "g": selection.sha256(f_judge)})))
    common = ["--assignment", str(f_assignment), "--meter-inputs", str(f_inputs)]
    from ros2_anomaly.tracking import mlflow_tracking as MT
    monkeypatch.setattr(MT, "require_fingerprint", lambda: {})     # the fingerprint has its own tests (fixes after the dress rehearsal)
    assert selection.main(["--per-run", str(f_run), "--per-judgement", str(f_judge), "--out", str(out),
                           "--measure", "catch"] + common) == 0
    doc = json.loads(out.read_text())
    assert doc["content_sha256"] == selection.fingerprint(doc)
    assert doc["inputs"]["per_run"][str(f_run)] == selection.sha256(f_run)
    assert doc["whole_data"]["Step"]["choice"] == "good|S"     # from the CSV as from memory
    pg.assign(ep=pg.ep + 1).to_csv(f_judge, index=False)
    with pytest.raises(SystemExit, match="among the outputs of no given meter input"):       # W3: table changed
        selection.main(["--per-run", str(f_run), "--per-judgement", str(f_judge), "--out", str(out),
                        "--measure", "catch"] + common)
    f_inputs.write_text(json.dumps(dict(test_mode=False, assignment={"content_sha256": assignment["content_sha256"]},
                                        outputs={"r": selection.sha256(f_run), "g": selection.sha256(f_judge)})))
    with pytest.raises(SystemExit, match="is not rewritten"):
        selection.main(["--per-run", str(f_run), "--per-judgement", str(f_judge), "--out", str(out),
                        "--measure", "catch"] + common)


def test_inner_choice_invariant_to_the_labels_of_the_held_out_fold(two_worlds):
    """Fold 0 changes scores, fault types and instants; the nested choice of outer fold 0 and all the judgements of
    its inner loop stay identical to the bit, while the judgement of fold 0 really changes."""
    _, (pr, pg), (pr2, pg2) = two_worlds
    keys = ["configuration", "rule", "machine", "inner_fold", "run"]
    a = selection.view(pr, "inner", 0).sort_values(keys).reset_index(drop=True)
    b = selection.view(pr2, "inner", 0).sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)
    ga = selection.view(pg, "inner", 0).sort_values(keys[:4]).reset_index(drop=True)
    gb = selection.view(pg2, "inner", 0).sort_values(keys[:4]).reset_index(drop=True)
    pd.testing.assert_frame_equal(ga, gb)
    e0 = selection.view(pr, "outer", 0).sort_values(keys).reset_index(drop=True)
    e0b = selection.view(pr2, "outer", 0).sort_values(keys).reset_index(drop=True)
    assert not e0[["fault_class", "catch"]].equals(e0b[["fault_class", "catch"]])
    r1, r2 = selection.select(pr, pg, measure="catch", **ROUTES), selection.select(pr2, pg2, measure="catch", **ROUTES)
    for cl in selection.CLASSES:
        x, y = r1["nested"][0]["fault_classes"][cl], r2["nested"][0]["fault_classes"][cl]
        assert (x["choice"], x["outcome"], x["internal_distance"]) == (y["choice"], y["outcome"], y["internal_distance"])


def test_minor_points_of_the_review():
    """Cost = maximum over machines and repetitions; a floor not admitted is declared and never zero; flags and
    saturations without near death reported."""
    pr, pg = tables(SPEC)
    # the cost of A on r238 is 100: with the maximum A is not the cheapest among the ties, C wins
    pg.loc[(pg.configuration == "A") & (pg.machine == "r238"), "cost_s"] = 100.0
    # the floor on r238 makes too many false alarms: not admitted, but its 4 stays the bar to beat
    pg.loc[(pg.configuration == "z") & (pg.machine == "r238"), "ep"] = 5.0
    pg["calibration_sees_judged"] = pg.configuration == "B"
    pr2, pg2 = selection.prepare(pr, pg)
    t = selection.table(pr2, pg2, 1 / 3, "catch")
    assert selection.choose(t, "Step")["choice"] == "C|S"
    broken_correlation = selection.choose(t, "Broken Correlation")
    assert broken_correlation["floor_not_admitted_on"] == ["r238"] and broken_correlation["floor"]["r238"] == 4.0
    assert "calibration_sees_judged" in selection.choose(t, "Step")["not_admitted"]["B|S"]
    # a saturation without near death is in the denominator as a missed catch
    sd = pr[(pr.fault_class == "Step") & (pr.configuration == "A") & (pr.machine == "simulation")].iloc[:1].copy()
    sd = sd.assign(fault_class="Slow Drift", type="saturate_cpu", run="sim_sat_0", catch=True, A10=False)
    v = selection.run_value(pd.concat([sd]).assign(conf="A|S"), "catch")
    assert bool(v.counted.iloc[0]) and bool(v.without_qm.iloc[0]) and v.v.iloc[0] == 0.0


def test_no_choice_is_not_stability():
    assignment = S.assignment()
    pr, pg = _meter(assignment)
    res = selection.select(pr, pg[pg.configuration != "good"].copy(), measure="catch", **ROUTES)
    for cl in selection.CLASSES:
        st = res["stability"][cl]
        n_none = sum(x is None for x in st["choices_per_fold"])
        assert st["equal_to_whole_data"] <= 5 - n_none
        if n_none == 5:
            assert st["count"] == 0 and st["most_frequent"] is None
