"""Tests of the fixes after the dress rehearsal: anchors of the launch meter, routes of the selection by
covered machines, missing nulls explained, recursive code fingerprint, attribution mode from the outputs of the meter
and launch metrics in the runs of the cells.

The texts that the code writes into its outputs (reasons of the selection, warnings of the meter inputs, disagreements
of mlflow_metrics, values of the MLflow fields) are checked on their text, so the assertions change with the
messages."""
import json
import types

import numpy as np
import pandas as pd
import pytest

from ros2_anomaly.orchestration.launch import meter as ML
from ros2_anomaly.orchestration.launch import selection as SL
from ros2_anomaly.tracking import mlflow_metrics as MM
from ros2_anomaly.tracking import mlflow_tracking as TM

SIM, R238, PRO = "simulation", "tiago", "tiago_pro"
THREE = (SIM, R238, PRO)


# ---------------------------------------------------------------- anchors of the launch meter (A1, R1)
def _assignment(tmp_path, **fields):
    """An assignment with the right fingerprint (perimeter.check_assignment verifies it)."""
    from ros2_anomaly.orchestration.launch import fold_assignment as FA
    doc = dict(k=5, seed=42, machines={}, **fields)
    doc["content_sha256"] = FA.fingerprint(doc)
    f = tmp_path / "fold.json"
    f.write_text(json.dumps(doc))
    return doc, f


def _registry(doc, sp="p" * 64):
    return {"perimeter": {"sha256": sp}, "assignment_sha256": doc["content_sha256"]}


def test_missing_anchors_error_outside_test_mode_warning_in_test_mode(tmp_path):
    doc, f = _assignment(tmp_path)
    with pytest.raises(SystemExit, match="perimeter_sha256"):
        ML.check_anchors(doc, f, perimeter_sha="p" * 64, registry=_registry(doc), test_mode=False)
    doc, f = _assignment(tmp_path, perimeter_sha256="p" * 64)
    with pytest.raises(SystemExit, match="assignment_sha256"):
        ML.check_anchors(doc, f, perimeter_sha="p" * 64, registry={"perimeter": {"sha256": "p" * 64}}, test_mode=False)
    with pytest.raises(SystemExit, match="launch registry missing"):
        ML.check_anchors(doc, f, perimeter_sha="p" * 64, registry=None, test_mode=False)
    doc, f = _assignment(tmp_path)
    r = ML.check_anchors(doc, f, perimeter_sha="p" * 64, registry={}, test_mode=True)
    assert len(r["warnings"]) == 3 and all(x.startswith("TEST MODE") for x in r["warnings"])
    assert r["comparison"] == "skipped in test_mode"


def test_different_anchors_always_error_and_single_comparison(tmp_path):
    doc, f = _assignment(tmp_path, perimeter_sha256="q" * 64)
    with pytest.raises(SystemExit, match="perimeter"):
        ML.check_anchors(doc, f, perimeter_sha="p" * 64, registry=_registry(doc), test_mode=True)
    doc, f = _assignment(tmp_path, perimeter_sha256="p" * 64)
    with pytest.raises(SystemExit, match="different from the one of the launch registry"):
        ML.check_anchors(doc, f, perimeter_sha="p" * 64, registry=dict(_registry(doc), assignment_sha256="x"),
                         test_mode=True)
    r = ML.check_anchors(doc, f, perimeter_sha="p" * 64, registry=_registry(doc), test_mode=False)
    assert r["comparison"] == "perimeter.check_assignment" and not r["warnings"]
    import inspect
    assert "check_assignment" in inspect.getsource(ML.check_anchors)


# ---------------------------------------------------------------- routes of the selection (V1) and nulls (V2)
def tables(spec, k=5):
    """spec: {configuration: dict(modello, ruolo, dataset={machine: dataset}, prese={machine: n}, falsi)}.
    Step only, outer scheme and inner loop, 10 runs per machine, zero chance."""
    pr, pg = [], []
    for conf, c in spec.items():
        for m, ds in c["dataset"].items():
            ids = dict(configuration=conf, repetition=0, model=c["model"], protocol="P0", rule="S",
                       point_value=1 / 3, selection_role=c["role"], cost_s=1.0, leak=False, schema="outer",
                       inner_fold=-1, dataset=ds, machine=m)
            for e in range(k):
                for j in [-1] + [j for j in range(k) if j != e]:
                    pg.append(dict(ids, schema="outer" if j < 0 else "inner", outer_fold=e, inner_fold=j,
                                   error=None, ep=c.get("false_alarms", 0.0), ore=1.0, shams=0, stretches=1,
                                   calibration_in_sample=False))
            for i in range(10):
                f = i % k
                pr.append(dict(ids, outer_fold=f, run=f"{m}_{i}", fault_class="Step", type="x",
                               catch=i < c["catches"][m], delay_s=10.0, chance=0.0))
                pr += [dict(pr[-1], schema="inner", outer_fold=e, inner_fold=f) for e in range(k) if e != f]
    return pd.DataFrame(pr), pd.DataFrame(pg)


def _per_machine(name, catches, role="candidate", model=None, machines=THREE, false_alarms=0.0):
    ds = {SIM: "simulation", R238: "tiago", PRO: "tiago_pro"}
    return dict(model=model or name, role=role, false_alarms=false_alarms, dataset={m: ds[m] for m in machines},
                catches={m: catches for m in machines})


ROUTES_SPEC = {
    "random": _per_machine("random", 2, role="null"),
    "random@two_robots": dict(_per_machine("random", 2, role="null", machines=(R238, PRO)),
                              dataset={R238: "two_robots", PRO: "two_robots"}),
    "A": _per_machine("A", 8),                                             # per machine, three machines
    "B@all_three": dict(_per_machine("B", 6), dataset={m: "all_three" for m in THREE}),  # pool of three
    "C": _per_machine("C", 10, machines=(R238, PRO), false_alarms=5.0),    # without simulation and with false alarms
    "D@two_robots": dict(_per_machine("D", 9, machines=(R238, PRO)), dataset={R238: "two_robots", PRO: "two_robots"}),
}
COMPOSITION = {"two_robots": [R238, PRO], "all_three": list(THREE)}


def test_routes_by_covered_machines_and_reason_always_written():
    pr, pg = tables(ROUTES_SPEC)
    res = SL.select(pr, pg, measure="catch", machines=list(THREE), composition=COMPOSITION)
    assert res["vie"]["main"]["configurations"] == ["A|S", "B@all_three|S", "C|S", "random|S"]
    assert res["vie"]["only_robot"]["configurations"] == ["D@two_robots|S", "random@two_robots|S"]
    st = res["whole_data"]["Step"]
    assert st["choice"] == "A|S" and st["machines"] == [R238, PRO, SIM]       # the machine order of the launch
    reason_c = st["not_admitted"]["C|S"]
    # the reason of the missing machine is there even if the one of the false alarms is already there
    assert "false alarms" in reason_c and f"does not cover {SIM}" in reason_c
    assert "D@two_robots|S" not in {c["conf"] for c in st["ranking"]}
    robot = res["only_robot"]["whole_data"]["Step"]
    assert robot["choice"] == "D@two_robots|S" and robot["machines"] == [R238, PRO]
    assert {c["conf"] for c in robot["ranking"]} == {"D@two_robots|S"}
    assert res["only_robot"]["stability"]["Step"]["out_of"] == 5


def test_machine_without_data_in_the_view_admits_nobody():
    spec = {k: v for k, v in ROUTES_SPEC.items() if k in ("random", "A")}
    spec = {k: dict(v, dataset={m: d for m, d in v["dataset"].items() if m != SIM}) for k, v in spec.items()}
    pr, pg = tables(spec)
    res = SL.select(pr, pg, measure="catch", machines=list(THREE), composition=COMPOSITION)
    st = res["whole_data"]["Step"]
    assert st["choice"] is None and f"does not cover {SIM}" in st["not_admitted"]["A|S"]
    assert st["outcome"] == "no admitted configuration (reasons in not_admitted)"


def test_missing_null_explained_error_and_declared_substitute():
    spec = {"A": _per_machine("A", 8), "R": _per_machine("theil_sen_strong_pairs", 2, role="null")}
    pr, pg = tables(spec)
    with pytest.raises(SystemExit, match="models with role null that are not nulls.*expected nulls.*random"):
        SL.select(pr, pg, measure="catch", machines=list(THREE), composition=COMPOSITION)
    res = SL.select(pr, pg, measure="catch", machines=list(THREE), composition=COMPOSITION,
                    substitute_nulls=("theil_sen_strong_pairs",))
    assert res["substitute_nulls"] == ["theil_sen_strong_pairs"] and res["whole_data"]["Step"]["choice"] == "A|S"
    spec = {"A": _per_machine("A", 8), "random": _per_machine("random", 2, role="null", machines=(SIM, R238))}
    pr, pg = tables(spec)
    with pytest.raises(SystemExit, match=f"no null model on {PRO}.*zero.*null.*random"):
        SL.select(pr, pg, measure="catch", machines=list(THREE), composition=COMPOSITION)


def test_missing_floor_explained():
    spec = {"A": _per_machine("A", 8), "random": _per_machine("random", 2, role="null")}
    pr, pg = tables(spec)
    pr["fault_class"] = "Broken Correlation"
    pr, pg = SL.prepare(pr, pg)
    t = SL.table(pr, pg, 1 / 3, "catch")
    with pytest.raises(SystemExit, match="zscore.*run_step.*--floor-bc"):
        SL.choose(t, "Broken Correlation")


# ---------------------------------------------------------------- code fingerprint and attribution mode
def test_code_fingerprint_is_the_recursive_one_of_the_perimeter(monkeypatch):
    from ros2_anomaly.orchestration.launch import perimeter as P
    # Isolated from the real launch registry (before, it read the fingerprint frozen in the launch registry
    # and failed at every change of the code after the freeze, which is not what it tests)
    monkeypatch.setattr(TM, "frozen_fingerprint", lambda: "")
    TM._FINGERPRINT.clear()
    fp = TM.code_fingerprint()
    assert fp["code_fingerprint"] == P.code_fingerprint()["sha256"] and len(fp["code_fingerprint"]) == 64
    assert "recursive" in fp["as_code_fingerprint"]


def test_fingerprint_without_perimeter_error_in_the_launch_fallback_in_test_mode(monkeypatch):
    monkeypatch.setattr(TM, "_recursive_fingerprint", lambda: (None, "ImportError: fake"))
    monkeypatch.delenv("PERIMETER_TEST_MODE", raising=False)
    TM._FINGERPRINT.clear()
    with pytest.raises(TM.CodeFingerprintMissing, match="PERIMETER_TEST_MODE=1"):
        TM.code_fingerprint()
    monkeypatch.setenv("PERIMETER_TEST_MODE", "1")
    fp = TM.code_fingerprint()
    assert fp["as_code_fingerprint"].startswith("TRIAL FALLBACK") and len(fp["code_fingerprint"]) == 32
    TM._FINGERPRINT.clear()


def test_attribution_mode_does_not_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("MLFLOW_MODE_ATTRIBUTION", "five_folds")
    monkeypatch.setattr(TM, "code_fingerprint", lambda: {})
    c = TM.common_fields(sources=[{}])
    assert c["attribution_mode"] == "" and c["declared_attribution_mode"] == "five_folds"
    assert TM.common_fields(sources=[{}], attribution_mode="boot")["attribution_mode"] == "boot"
    pr = pd.DataFrame({"att_proc_K5": [True, None]})
    assert MM.meter_attribution_mode({"attribution_mode": "five_folds"}, pr)[0] == "five_folds"
    assert MM.meter_attribution_mode({"attribution_mode": "none"}, pr)[0] is None
    assert MM.meter_attribution_mode({}, pr)[0] == "five_folds"
    assert MM.meter_attribution_mode({}, pd.DataFrame({"x": [1]}))[0] is None


# ---------------------------------------------------------------- launch metrics in the right run
def _run(**tags):
    return types.SimpleNamespace(data=types.SimpleNamespace(tags={k: str(v) for k, v in tags.items()}),
                                 info=types.SimpleNamespace(run_id="r1"))


def test_check_run_by_repeat_seed_fold():
    info = dict(repetition=0, seed=0, training_folds=[1, 4], judged_folds=[0, 2, 3])
    assert MM.check_run(_run(repetition=0, seed=0, fold="[1, 4]"), info, {0}) == []
    assert MM.check_run(_run(repetition=0, seed=0, fold="[0, 2, 3]"), info, {0}) == []
    assert any("repetition of the run" in x for x in MM.check_run(_run(repetition=1, seed=0), info, {0}))
    assert any("list of the meter" in x for x in MM.check_run(_run(repetition=0, seed=0), info, {2}))
    assert any("seed" in x for x in MM.check_run(_run(repetition=0, seed=3), info, {0}))
    assert any("fold" in x for x in MM.check_run(_run(repetition=0, seed=0, fold="[2]"), info, {0}))


def test_launch_metrics_outer_sums():
    gg = pd.DataFrame([dict(schema=s, rule="S", point_value=1 / 3, machine=m, ore=2.0, ep=1.0, stretches=2, shams=1,
                            n_run=3, error=None, calibration_hours=8.0)
                       for s in ("outer", "inner") for m in (SIM, R238)])
    rr = pd.DataFrame([dict(schema="outer", rule="S", point_value=1 / 3, machine=SIM, fault_class="Step", catch=p,
                            chance=0.25, delay_s=5.0, att_proc_K5=p, chance_att_proc_K5=0.1, vus_pr=0.5)
                       for p in (True, True, False)])
    met = MM.launch_metrics("A", gg, rr)
    assert met["launch.A.S.p1over3.all.judgement.false_alarms_per_hour"] == 0.5
    assert met["launch.A.S.p1over3.all.judgement.judgements"] == 2.0           # the outer scheme only
    assert met["launch.A.S.p1over3.simulation.step.catches"] == 2.0
    assert met["launch.A.S.p1over3.simulation.step.catches_beyond_chance"] == pytest.approx(1.25)
    assert met["launch.A.S.p1over3.simulation.step.att_proc_K5_beyond_chance"] == pytest.approx(1.7)
    assert np.isclose(met["launch.A.S.p1over3.simulation.step.vus_pr_median"], 0.5)


# ---------------------------------------------------------------- bare name of the dataset (A4)
def test_bare_name_from_the_registry(tmp_path, monkeypatch):
    from ros2_anomaly.orchestration.launch import perimeter as P
    folder = tmp_path / "root" / "tiago"
    folder.mkdir(parents=True)
    reg = {"dataset": {"tiago": {"folder": str(folder)}}}
    monkeypatch.setattr(P, "registry_dataset", lambda c, r: (True, "ok"))
    assert ML.resolve_dataset("tiago", reg) == str(folder)
    assert ML.resolve_dataset("/a/path/tiago", reg) == "/a/path/tiago"   # goes through registry_dataset (fake)
    assert ML.resolve_dataset(None, reg) is None
    with pytest.raises(SystemExit, match="not registered"):
        ML.resolve_dataset("tiago_pro", reg)
    with pytest.raises(SystemExit, match="launch registry missing"):
        ML.resolve_dataset("tiago", None)
    with pytest.raises(SystemExit, match="outside the active root"):
        ML.resolve_dataset("tiago", dict(reg, launch_root={"active": str(tmp_path / "other")}))
    monkeypatch.setattr(P, "registry_dataset", lambda c, r: (False, "superseded"))
    with pytest.raises(SystemExit, match="superseded"):
        ML.resolve_dataset("tiago", reg)


def test_full_path_outside_the_registry_or_superseded_is_an_error(tmp_path, monkeypatch):
    from ros2_anomaly.orchestration.launch import perimeter as P
    monkeypatch.setattr(P, "registry_dataset", lambda c, r: (None, ""))
    with pytest.raises(SystemExit, match="not admitted"):
        ML.resolve_dataset(str(tmp_path / "tiago"), {"dataset": {}})
    monkeypatch.setattr(P, "registry_dataset", lambda c, r: (False, "dataset tiago superseded in the registry"))
    with pytest.raises(SystemExit, match="superseded"):
        ML.check_dataset(str(tmp_path / "tiago"), {"dataset": {}})


def test_different_model_identity_in_the_configuration_is_an_error():
    spec = {"random": _per_machine("random", 2, role="null"), "A": _per_machine("A", 8)}
    pr, pg = tables(spec)
    pg["model_identity"] = pg.model
    pg.loc[(pg.configuration == "A") & (pg.machine == SIM), "model_identity"] = "other_parameters"
    with pytest.raises(SystemExit, match="model_identity"):
        SL.select(pr, pg, measure="catch", machines=list(THREE), composition=COMPOSITION)
    assert ML.model_identity({"model": "A", "dataset": "x", "seed": 1}) == ML.model_identity(
        {"model": "A", "dataset": "y", "seed": 2})
    assert ML.model_identity({"model": "A", "hyperparameters": {"a": 1}}) != ML.model_identity(
        {"model": "A", "hyperparameters": {"a": 2}})


def test_missing_per_run_rows_do_not_count_as_zero():
    pr, pg = tables({"random": _per_machine("random", 2, role="null"), "A": _per_machine("A", 8)})
    pr = pr[~((pr.configuration == "A") & (pr.machine == PRO))]
    res = SL.select(pr, pg, measure="catch", machines=list(THREE), composition=COMPOSITION)
    st = res["whole_data"]["Step"]
    assert st["choice"] is None and "per-run rows missing" in st["not_admitted"]["A|S"]


def test_selection_refuses_test_mode_inputs_without_the_flag(tmp_path):
    from ros2_anomaly.orchestration.launch import fold_assignment as FA
    assignment = dict(k=5, machines={})
    assignment["content_sha256"] = FA.fingerprint(assignment)
    t = tmp_path / "t.csv"
    t.write_text("x\n1\n")
    inp = tmp_path / "ing.json"
    inp.write_text(json.dumps(dict(test_mode=True, assignment={"content_sha256": assignment["content_sha256"]},
                                   outputs={"t": SL.sha256(t)})))
    with pytest.raises(SystemExit, match="--test-mode"):
        SL.check_inputs([t], [t], [inp], assignment, test_mode=False)
    assert SL.check_inputs([t], [t], [inp], assignment, test_mode=True)
    inp.write_text(json.dumps(dict(test_mode=False, assignment={"content_sha256": "other"}, outputs={})))
    with pytest.raises(SystemExit, match="assignment"):
        SL.check_inputs([t], [t], [inp], assignment, test_mode=False)


def test_different_fingerprint_stops_the_launch(monkeypatch):
    monkeypatch.setattr(TM, "_recursive_fingerprint", lambda: (lambda: {"sha256": "a" * 64, "per_root": {}}, None))
    monkeypatch.setattr(TM, "frozen_fingerprint", lambda: "b" * 64)
    monkeypatch.delenv("PERIMETER_TEST_MODE", raising=False)
    TM._FINGERPRINT.clear()
    with pytest.raises(TM.CodeFingerprintMismatch):
        TM.require_fingerprint()
    monkeypatch.setenv("PERIMETER_TEST_MODE", "1")
    assert TM.require_fingerprint()["fingerprint_code_equal_to_registry"] == "False"
    TM._FINGERPRINT.clear()


def test_e12_refuses_launch_npz(tmp_path, monkeypatch):
    monkeypatch.setattr(TM, "require_fingerprint", lambda: {})
    monkeypatch.setattr(MM.meter, "read", lambda f: (None, {"sha256_assignment": "x", "dataset": "L"}))
    f = tmp_path / "a.npz"
    f.write_bytes(b"x")
    with pytest.raises(SystemExit, match="launch npz"):
        MM.main(["--npz", str(f), "--dry"])


def test_registry_without_frozen_fingerprint_stops_outside_test_mode(monkeypatch, capsys):
    monkeypatch.setattr(TM, "frozen_fingerprint", lambda: "")
    monkeypatch.setattr(TM, "code_fingerprint", lambda: {"code_fingerprint": "a" * 64})
    monkeypatch.delenv("PERIMETER_TEST_MODE", raising=False)
    with pytest.raises(TM.FingerprintNotFrozen, match="frozen"):
        TM.require_fingerprint()
    for main, argv in ((ML.main, ["--assignment", "x", "--list", "y", "--out", "z"]),
                       (SL.main, ["--per-run", "a", "--per-judgement", "b", "--meter-inputs", "c",
                                  "--assignment", "d", "--out", "e"]),
                       (MM.main, ["--mode", "launch", "--meter", "f"])):
        if main is ML.main:
            monkeypatch.setattr(ML, "check_event_metrics", lambda: None)
        with pytest.raises(TM.FingerprintNotFrozen):
            main(argv)
    monkeypatch.setenv("PERIMETER_TEST_MODE", "1")
    assert TM.require_fingerprint() == {"code_fingerprint": "a" * 64}
    assert "TEST MODE WARNING" in capsys.readouterr().err
