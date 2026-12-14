"""The transfer lane does not block the selection, a FAILED cell exits 0,
role and adapted_on_run from the plan with a cross check, a repetition missing in the transfer is an error, arm
and specialist on the common repetitions only, blind prior.

The frozen version loaded a fresh copy of the plan module for every test; here the module is imported normally and
every replacement of one of its attributes (or of the transfer, meter, event_metrics and attribution modules) is undone
at the end of the test or of the block (monkeypatch, pytest.MonkeyPatch), so that nothing leaks into the other tests
of the session. The cells built here by hand run in
the repository root (they were run in the old orchestrator folder): their commands do not depend on it."""
import json
import types

import numpy as np
import pandas as pd
import pytest

from ros2_anomaly.config import REPO_ROOT
from ros2_anomaly.evaluation import attribution as ATT
from ros2_anomaly.orchestration.launch import selection as SL
from ros2_anomaly.orchestration.launch import transfer as TL


def _pl():
    from ros2_anomaly.orchestration.launch import plan
    return plan


# ------------------------------------------------------------------ 1. FAILED exits 0, the lane does not block
def test_failed_transfer_cell_exits_zero_a_crash_does_not(monkeypatch):
    row = dict(arm="A3_fine_tuning", outcome="FAILED", reason="A3: 5 righe identiche al freddo",
               counters={}, n_judged=5, n_calibration=3, expected_identical=False)
    monkeypatch.setattr(TL, "run_adapt", lambda *a: [row])
    argv = ["adapt", "--model", "network_a", "--source", "simulation", "--target", "tiago", "--judged-fold", "0",
            "--arm", "A3_fine_tuning", "--seed", "0"]
    assert TL.main(argv) == 0

    def crash(*a):
        raise RuntimeError("CUDA error")
    monkeypatch.setattr(TL, "run_adapt", crash)
    with pytest.raises(RuntimeError):
        TL.main(argv)


def _cell(fam, ds, phase, command, resource, rep=0, seed=None, fold=None, depends=(), weight=1, cwd=None, output=True):
    return dict(id="|".join([fam, ds, phase, f"r{rep}"] + ([f"s{seed}"] if seed is not None else [])), family=fam,
                dataset=ds, phase=phase, repetition=rep, seed=seed, fold=fold, resource=resource, peso=weight,
                command=command, depends=list(depends), cwd=str(cwd or REPO_ROOT), output_npz=output)


def test_selection_depends_only_on_the_meters_and_the_lane_has_its_own_downstream():
    PL = _pl()
    a = types.SimpleNamespace(datasets=["tiago"], families=["simple", "transfer_network_a"], dataset_of={},
                              repeats=[0, 1], max_cells=1, no_downstream=False, output="/nonexistent",
                              protocols=["P0"])
    cells = {c["id"]: c for c in PL.build_cells(a)}
    sel = next(c for c in cells.values() if c["phase"] == "selection")
    assert all(cells[d]["phase"] == "meter" for d in sel["depends"])
    mt = next(c for c in cells.values() if c["phase"] == "transfer_meter")
    assert mt["depends_terminal"] == mt["depends"] and len(mt["depends"]) > 1
    tr = next(c for c in cells.values() if c["phase"] == "transfer_trace")
    assert tr["depends_terminal"] == [mt["id"]] and set(tr["depends"]) == set(sel["depends"]) | {mt["id"]}


def _execute(tmp_path, PL, cells):
    U = tmp_path / "u"
    (U / "plans").mkdir(parents=True)
    pf = U / "plans" / "plan_x.json"
    pf.write_text(json.dumps(dict(sha256="0" * 64, cells=cells)))
    (U / "plans" / "active_plan.txt").write_text(str(pf))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(PL, "mlflow_run", lambda *a, **k: (None, None))
        mp.setattr(PL, "used_gpu_memory_gib", lambda: {})
        # the guard of the local MLflow store (10 GB, a constant of the launch) reads the free space of the machine
        mp.setattr(PL, "MLFLOW_GUARD_GB", 0)
        mp.setattr(PL, "MLFLOW_GUARD_INODES", 0)
        mp.setattr(PL, "environment", lambda U, c, gpu, plan: dict(PATH="/usr/bin:/bin"))
        a = types.SimpleNamespace(output=str(U), gpu0_max=1, gpu1_max=1, network_b_gpu0=1, network_b_gpu1=1,
                                  reserve=0, poll_interval_s=0.05, network_a_max=1)
        rc = PL.execute(a)
    return rc, {json.loads(line)["id"]: json.loads(line)["outcome"] for line in open(U / "state" / "outcomes.jsonl")} \
        if (U / "state" / "outcomes.jsonl").exists() else PL.read_outcomes(U)


def test_crash_in_the_lane_does_not_block_the_selection_and_the_downstream_of_the_lane_starts(tmp_path):
    PL = _pl()
    exits = lambda n: ["-I", "-c", f"import sys; sys.exit({n})"]   # noqa: E731
    cells = [_cell("transfer_network_a", "tiago", "failed", exits(0), "cpu", output=False),    # FAILED: exits 0
             _cell("transfer_network_a", "tiago", "crash", exits(1), "cpu", output=False),      # a real crash
             _cell("simple", "tiago", "one", exits(0), "cpu", output=False)]
    cells.append(_cell("downstream", "tiago", "meter", exits(0), "cpu", depends=[cells[2]["id"]], output=False))
    cells.append(_cell("downstream", "all", "selection", exits(0), "cpu", depends=[cells[3]["id"]], output=False))
    cells.append(_cell("downstream", "transfer", "transfer_meter", exits(0), "cpu",
                       depends=[cells[0]["id"], cells[1]["id"]], output=False))
    cells[-1]["depends_terminal"] = list(cells[-1]["depends"])
    cells.append(_cell("downstream", "all", "transfer_trace", exits(0), "cpu",
                       depends=[cells[3]["id"], cells[5]["id"]], output=False))
    cells[-1]["depends_terminal"] = [cells[5]["id"]]
    rc, outcomes = _execute(tmp_path, PL, cells)
    es = {r["id"]: r["outcome"] for r in outcomes} if isinstance(outcomes, list) else outcomes
    assert es[cells[0]["id"]] == "FINISHED" and es[cells[1]["id"]] == "FAILED"
    assert es[cells[4]["id"]] == "FINISHED"                        # selection
    assert es[cells[5]["id"]] == "FINISHED"                        # downstream of the lane, despite the crash
    assert es[cells[6]["id"]] == "FINISHED"
    assert rc == 1                                                 # the crash stays a FAILED of the plan


def test_without_terminal_dependencies_the_downstream_is_skipped_as_before(tmp_path):
    PL = _pl()
    exits = lambda n: ["-I", "-c", f"import sys; sys.exit({n})"]   # noqa: E731
    cells = [_cell("transfer_network_a", "tiago", "crash", exits(1), "cpu", output=False)]
    cells.append(_cell("downstream", "transfer", "transfer_meter", exits(0), "cpu", depends=[cells[0]["id"]],
                       output=False))
    _, outcomes = _execute(tmp_path, PL, cells)
    es = {r["id"]: r["outcome"] for r in outcomes} if isinstance(outcomes, list) else outcomes
    assert es[cells[1]["id"]] == "FAILED"


# ------------------------------------------------------------------ 2 and 3. role and fitted on the run from the plan
def test_floors_of_the_catalogue_and_role_in_the_list():
    PL = _pl()
    for m in ("robust_zscore_segment_mean_sd", "autoregressive_segment_residual", "robust_zscore_segment_slopes"):
        assert PL.ROLES[m] == "floor"
    assert PL.ROLES["C4_svdd_P37_max_ins"] == "control"


def test_choose_treats_the_floor_like_the_other_floors(monkeypatch):
    rows = []
    for conf, mod, role, v in (("n", "zero", "null", 0.0), ("p", "robust_zscore_segment_mean_sd", "floor", 9.0),
                               ("q", "zscore_largest_column", "floor", 9.0), ("c", "cand", "candidate", 5.0)):
        rows.append(dict(conf=conf, model=mod, selection_role=role, fault_class="Slow Drift", machine="m",
                         value_min=v, admitted=True, reasons="", median_delay_s=1.0, cost_s=1.0,
                         saturations_without_qm=0))
    t = pd.DataFrame(rows)
    monkeypatch.setattr(SL, "bars", lambda t: {("m", "Slow Drift"): 0.0})
    s = SL.choose(t, "Slow Drift")
    assert s["choice"] == "c" and s["n_candidates"] == 1


def test_fitted_on_the_run_is_declared_by_the_plan_and_the_row_is_compared():
    PL = _pl()
    d = PL.declared_adapted(["simple", "position_checks", "p37_c", "p37_svdd", "c", "a1", "orc_sd_g2",
                             "orc_bc_g2", "transfer_c"])
    assert d["simple"] is True and d["p37_c"] is True and d["a1"] is True
    assert d["position_checks"] is False and d["p37_svdd"] is False and d["c"] is False
    assert d["orc_sd_g2"]["robust_zscore_segment_mean_sd"] is False and d["orc_bc_g2"]["mahalanobis_node_ledoit_wolf"] is True
    assert "transfer_c" not in d
    plan = {"adapted_on_run": d}
    assert PL.adapted_of_entry(plan, [dict(_fam="simple")], "x", "mahalanobis_node_plain") is True
    assert PL.adapted_of_entry(plan, [dict(_fam="c", adapted_on_run=False)], "x", "C2") is False
    with pytest.raises(SystemExit, match="do not agree"):
        PL.adapted_of_entry(plan, [dict(_fam="c", adapted_on_run=True)], "x", "C2")
    with pytest.raises(SystemExit, match="does not declare"):
        PL.adapted_of_entry({}, [dict(_fam="c")], "x", "C2")


def test_p37_svdd_per_fold_set():
    PL = _pl()
    a = types.SimpleNamespace(datasets=["tiago"], families=["p37_svdd"], dataset_of={}, repeats=[0, 1],
                              max_cells=None, no_downstream=True, output="/nonexistent", protocols=["P0"])
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(PL.TL, "plan_cells", lambda *x, **k: [])
        cells = PL.build_cells(a)
    assert len(cells) == 2 * len(PL.ring_fold_sets())
    for c in cells:
        assert c["command"][:3] == ["-m", "ros2_anomaly.bench.s_C_svdd", "--without-training"] and "--fold" in c["command"]
        assert c["seeds"] == list(PL.REPEATS[c["repetition"]])


# ------------------------------------------------------------------ 4. missing repetition = error
def _write_cell(root, mod, s, t, g, arm, seed, outcome="valid"):
    d = TL.arm_dir(mod, s, t, g, arm, seed, root)
    d.mkdir(parents=True, exist_ok=True)
    (d / "cell.json").write_text(json.dumps(dict(model=mod, source=s, target=t, judged_fold=g,
                                                  arm=arm, seed=seed, outcome=outcome, reason="m",
                                                  valid_per_launch=True)))


def test_missing_seed_and_arm_are_written_errors(tmp_path, monkeypatch):
    from ros2_anomaly.orchestration.launch import meter
    root = tmp_path / "r"
    for arm in ("A0_cold", "A1_recalibration"):
        for seed in (0, 1, 2):                         # seed 3 of repetition 1 is missing
            _write_cell(root, "network_a", "simulation", "tiago", 0, arm, seed, outcome="FAILED")
    ass = tmp_path / "ass.json"
    ass.write_text("{}")
    monkeypatch.setattr(TL, "l_three_dataset_dir", lambda: tmp_path)
    monkeypatch.setattr(meter, "build_index", lambda a: ({}, 5))
    from ros2_anomaly.evaluation import event_metrics
    monkeypatch.setattr(event_metrics, "manifest", lambda c: {})
    monkeypatch.setattr(ATT, "boots", lambda c: {})
    doc = TL.transfer_meter(root, ass, tmp_path / "out", test_mode=True)
    e = doc["errors"]
    assert "transfer|network_a|simulation_on_tiago|g0|A3_fine_tuning|r0" in e and "transfer|network_a|simulation_on_tiago|g0|A3_fine_tuning|r1" in e
    assert "the seeds [3] of the set" in e["transfer|network_a|simulation_on_tiago|g0|A0_cold|r1"]
    assert "transfer|network_a|simulation_on_tiago|g0|A0_cold|r0" in doc["discarded"]     # FAILED: an outcome, not an error
    assert json.loads((tmp_path / "out" / "input_transfer.json").read_text())["n_errors"] == len(e) == 4
    doc2 = TL.transfer_meter(root, ass, tmp_path / "out2", test_mode=False)   # outside test mode: folds and pairs
    assert doc2["n_errors"] == len(TL.PAIRS) * TL.K * 3 * 2 - 2


def test_arm_and_specialist_on_the_common_repetitions_only(monkeypatch):
    def rows(rep_v, **k):
        return [dict(point_value=SL.POINT_VALUE, protocol=SL.PROTOCOL, repetition=r, boot="a1", v=v, counted=True, **k)
                for r, v in rep_v]
    base = dict(rule="S", fault_class="Step", machine="m")
    t = pd.DataFrame(rows([(0, 0.9), (1, 0.1)], model="network_a", source="simulation", target="tiago",
                          arm="A0_cold", calibration_from="target", specialist="R", **base))
    s = pd.DataFrame(rows([(0, 0.5)], configuration="R", schema="outer", **base))
    monkeypatch.setattr(SL, "run_value", lambda d, measure: d)
    tr = SL.trace_transfer(s, t)
    r = tr["rows"][0]
    assert r["repetitions"] == "0" and r["arm_only_repetitions"] == "1"
    assert r["value_min"] == pytest.approx(0.9) and r["drop"] == pytest.approx(-0.4)


# ------------------------------------------------------------------ 6. blind prior
def test_blind_prior_points_at_a_live_probe_and_abstains_without():
    c = ATT.Cell.__new__(ATT.Cell)
    c.nodes = ["/a", "/probe1", "/probe2", "/move_group"]
    M = np.array([[1.0, 2.0, np.nan, 0.5], [1.0, np.nan, np.nan, 0.5]])
    cul = dict(names={"/probe1"}, process={"/probe1"})
    o = c.blind_prior_floor("run_x", 0, M, cul, None, ("/probe1", "/probe2"))
    assert o["pav_blind_prior_node"] == "/probe1" and o["pav_blind_prior_proc"] and not o["pav_blind_prior_abstained"]
    o = c.blind_prior_floor("run_x", 1, M, cul, None, ("/probe1", "/probe2"))
    assert o["pav_blind_prior_abstained"] and not o["pav_blind_prior_proc"]
    o = c.blind_prior_floor("run_x", None, M, cul, None, ("/probe1",))
    assert o["pav_blind_prior_abstained"] is None and not o["pav_blind_prior_proc"]
    o = c.blind_prior_floor("run_x", 0, M, ATT.OUT_OF_GRAPH, None, ("/probe1",))
    assert o["pav_blind_prior_node"] == "/probe1" and not o["pav_blind_prior_proc"]   # shadow: always wrong
