"""Transfer lane (design of 4 Nov 2026): split without leakage, counts of the adaptation, cells of the plan. Synthetic."""
import sys
from types import SimpleNamespace

import pytest

from ros2_anomaly.orchestration.launch import transfer as TL

torch = pytest.importorskip("torch")


def assignment():
    mac = {}
    for i, (k, m) in enumerate(TL.MACHINES.items()):
        mac[m] = {"fold": {f"boot_{k}_{j}": j % 5 for j in range(10)}}
    return {"k": 5, "machines": mac}


def test_nine_pairs_six_sources():
    assert len(TL.PAIRS) == 9 and len(TL.SOURCES) == 6
    assert all(t not in s.split("+") for s, t in TL.PAIRS)
    assert ("tiago+tiago_pro", "simulation") in TL.PAIRS and ("simulation+tiago_pro", "tiago") in TL.PAIRS and ("simulation+tiago", "tiago_pro") in TL.PAIRS


def test_split_without_leakage():
    a = assignment()
    for s, t in TL.PAIRS:
        for g in range(5):
            sp = TL.split(a, s, t, g)
            S, A, G = map(set, (sp["source"], sp["adaptation"], sp["judged"]))
            A3, T3 = set(sp["adaptation_a3"]), set(sp["calibration_a3"])
            assert not (S & A or S & G or A & G) and not (A3 & T3) and A3 | T3 == A and not (T3 & G)
            fb = a["machines"][TL.MACHINES[t]]["fold"]
            assert all(fb[x] == g for x in G) and all(fb[x] != g for x in A) and len(G) == 2 and len(A) == 8
            assert all(fb[x] == TL.f_cal(g) for x in T3) and len(A3) == 6
            assert len(S) == 10 * len(s.split("+"))          # all the folds of the sources


def test_split_stops_if_the_target_is_among_the_sources():
    with pytest.raises(SystemExit):
        TL.split(assignment(), "simulation+tiago", "tiago", 0)
    with pytest.raises(SystemExit):
        TL.split(assignment(), "simulation", "tiago", 5)


def _network():
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.Linear(3, 1))


def _state(m):
    return {k: v.detach().clone() for k, v in m.state_dict().items()}


def test_cold_untouched_and_fine_tuning_changes():
    m = _network()
    s0 = _state(m)
    c = TL.counters(s0, _state(m), "A0_cold", identical_rows=7)
    assert c["loaded_modules"] == 0 and c["reduced_optimizers"] == 0 and c["changed_tensors"] == 0
    assert TL.verdict(c, "A0_cold", 7)["outcome"] == "valid"
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    m(torch.randn(8, 4)).pow(2).mean().backward()
    opt.step()
    c3 = TL.counters(s0, _state(m), "A3_fine_tuning", identical_rows=0, reduced_optimisers=1)
    assert c3["changed_tensors"] == 4 and c3["total_tensors"] == 4
    assert TL.verdict(c3, "A3_fine_tuning", 7)["outcome"] == "valid"


def test_cells_that_fail():
    m = _network()
    s0 = _state(m)
    stuck = TL.counters(s0, _state(m), "A3_fine_tuning", identical_rows=0, reduced_optimisers=1)
    assert TL.verdict(stuck, "A3_fine_tuning", 7)["outcome"] != "valid"          # weights not moved
    a1 = TL.counters(s0, _state(m), "A1_recalibration", identical_rows=6, reloaded_statistics=1,
                     reduced_optimisers=1)
    assert TL.verdict(a1, "A1_recalibration", 7)["outcome"] != "valid"             # one row differs from the cold arm
    a1z = TL.counters(s0, _state(m), "A1_recalibration", identical_rows=7)
    assert TL.verdict(a1z, "A1_recalibration", 7)["outcome"] != "valid"            # nothing reloaded
    a0 = dict(TL.counters(s0, _state(m), "A0_cold", identical_rows=7), loaded_modules=1)
    assert TL.verdict(a0, "A0_cold", 7)["outcome"] != "valid"
    a3i = TL.counters(s0, {k: v + 1 for k, v in s0.items()}, "A3_fine_tuning", identical_rows=2,
                      reduced_optimisers=1)
    assert TL.verdict(a3i, "A3_fine_tuning", 7)["outcome"] != "valid"           # rows identical to the cold arm


def test_a1_with_statistics_that_touch_the_rows():
    m = _network()
    s0 = _state(m)
    c = TL.counters(s0, _state(m), "A1_recalibration", identical_rows=3, reloaded_statistics=2,
                    reduced_optimisers=2)
    assert TL.verdict(c, "A1_recalibration", 7, identical_expected=False)["outcome"] == "valid"
    assert TL.verdict(c, "A1_recalibration", 7, identical_expected=True)["outcome"] != "valid"


def test_seed_ensemble():
    import numpy as np
    a = {"r": (np.array([[1.0, -np.inf], [3.0, 0.0]]), ["/a", "/b"], np.array([5, 6]))}
    b = {"r": (np.array([[3.0, -np.inf], [1.0, 2.0]]), ["/a", "/b"], np.array([5, 6]))}
    v, ix = TL.seed_ensemble([a, b])["r"]
    assert list(v) == [2.0, 1.0] and list(ix) == [5, 6]
    with pytest.raises(SystemExit):
        TL.seed_ensemble([a, {"r": (a["r"][0], ["/a", "/c"], a["r"][2])}])


# A stand-in for the cell factory of the launch plan (same signature, launch/plan.py:cell); the keys of the cell are
# those of the plan file. The namespace `a` carries the attributes of the parsed arguments of the launch plan.
def _cell(fam, ds, phase, command, resource, repeat=0, seed=None, fold=None, depends=(), weight=1, cwd=None,
          output=True):
    return dict(id="|".join([fam, ds, phase, f"r{repeat}", f"s{seed}"]), family=fam, dataset=ds, phase=phase,
                resource=resource, command=command, depends=list(depends), seed=seed)


def test_cells_of_the_plan():
    a = SimpleNamespace(families=["network_a", "transfer_network_a", "transfer_network_b", "transfer_c"], repeats=[0, 1, 2],
                        max_cells=0)
    c = TL.plan_cells(a, _cell, {0: (0, 1), 1: (2, 3), 2: (4, 5)}, downstream="ros2_anomaly.orchestration.launch.plan")
    per_model = 4 * (6 + 9 * 5 * 2)                       # repeats 0 and 1, two seeds each
    assert len(c) == 7 * per_model + 1 and c[-1]["phase"] == "transfer_meter"
    ids = {x["id"] for x in c}
    assert len(ids) == len(c) and all(d in ids for x in c for d in x["depends"])
    assert len(c[-1]["depends"]) == len(c) - 1
    assert {x["seed"] for x in c[:-1]} == {0, 1, 2, 3}
    assert {x["resource"] for x in c if x["family"] == "transfer_network_a"} == {"gpu0"}
    assert {x["resource"] for x in c if x["family"] in ("transfer_network_b", "transfer_c")} == {"gpu"}
    assert not TL.plan_cells(SimpleNamespace(families=["network_a"], repeats=[0], max_cells=0), _cell, {0: (0, 1)})
    p = TL.plan_cells(SimpleNamespace(families=["transfer_network_a"], repeats=[0], max_cells=1), _cell, {0: (0, 1)})
    assert len(p) == 2 * (1 + 2) and all("simulation" in x["phase"] for x in p)


def test_seeds_like_the_plan_and_meter_with_choice(monkeypatch):
    import inspect
    monkeypatch.setattr(sys, "argv", ["x"])
    from ros2_anomaly.orchestration.launch import plan as PL
    assert all(PL.REPEATS[r] == TL.REPEAT_SEEDS[r] for r in TL.TRANSFER_REPEATS)
    assert "transfer_network_b" in PL.ALL_FAMILIES and PL.PEAK_GIB["transfer_network_b"] == PL.PEAK_GIB["network_b"]
    assert PL.estimate_key({"family": "transfer_network_b", "phase": "network_b_A3_fine_tuning_simulation_on_tiago_g0"}) == \
        "transfer/network_b/train"
    assert PL.estimate_key({"family": "transfer_c", "phase": "c_tcn_A0+A1_simulation_on_tiago_g0"}) == "transfer/c/write"
    from ros2_anomaly.orchestration.launch import meter as ML
    assert "choice" in inspect.signature(ML.judge_scheme).parameters


def _rows(conf, rep, boot, caught, **extra):
    return dict(configuration=conf, rule="S", point_value=1 / 3, protocol="P0", schema="outer", repetition=rep,
                machine="tiago", boot=boot, fault_class="Step", type="cpu_hog", catch=caught, chance=0.0,
                t_near_death=float("nan"), A10=False, chance_A10=0.0, **extra)


def test_transfer_trace():
    import pandas as pd

    from ros2_anomaly.orchestration.launch import selection as SL
    mac, tr = [], []
    for rep in (0, 1):
        for boot in ("b1", "b2", "b3", "b4"):
            mac.append(_rows("R_A_cusum_max_ins", rep, boot, True))                 # A specialist: 1.0
            mac.append(_rows("RB_max_ins", rep, boot, boot != "b4"))                 # B specialist: 0.75
            ids = dict(source="simulation", target="tiago", arm="A3_fine_tuning", calibration_from="target_fcal")
            tr.append(_rows("t_a", rep, boot, boot in ("b1",), model="network_a", specialist="R_A_cusum_max_ins",
                            **ids))                                                  # A arm: 0.25
            tr.append(_rows("t_b", rep, boot, boot != "b4", model="network_b", specialist="RB_max_ins", **ids))
    out = SL.trace_transfer(pd.DataFrame(mac), pd.DataFrame(tr))
    r = {x["model"]: x for x in out["rows"]}
    assert r["network_a"]["drop"] == pytest.approx(0.75) and r["network_a"]["worse_arm"] == 3
    assert r["network_a"]["tied"] == 1 and r["network_b"]["drop"] == pytest.approx(0.0)
    assert out["n_flips"] == 1
    assert out["flips"][0]["first_in_machine"] == "network_a"
    assert out["flips"][0]["first_in_arm"] == "network_b"
