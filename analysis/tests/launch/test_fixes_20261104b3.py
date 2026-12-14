"""Decision D2 in meter.source_from_data, seeds in the plan, controls.

The frozen version loaded a fresh copy of the plan module for every test; here the module is imported normally and
the replacement of an attribute of the transfer module is undone at the end of the block (pytest.MonkeyPatch), so that
nothing leaks into the other tests of the session."""
import types

import pytest

from ros2_anomaly.orchestration.launch import meter


def _pl():
    from ros2_anomaly.orchestration.launch import plan
    return plan


@pytest.mark.parametrize("info, declared, text", [
    ({"model": "x"}, False, "no training_folds"),                      # fold fields absent
    ({"model": "x", "adapted_on_run": True}, False, "no training_folds"),   # the info does not declare
    ({"model": "x", "training_folds": []}, False, "empty"),
    ({"model": "x", "training_folds": []}, True, "empty"),
    ({"model": "x", "adapted_on_run": False}, True, "the list decides"),
])
def test_without_fold_fields_not_fitted_on_the_run_unless_the_list_declares_it(info, declared, text):
    with pytest.raises(SystemExit, match=text):
        meter.source_from_data("f.npz", {}, info, None, {}, None, fitted_on_run=declared)


def test_real_seeds_in_the_plan_and_controls_as_control():
    PL = _pl()
    a = types.SimpleNamespace(protocols=["P0"], datasets=["tiago"], families=["c", "network_a", "network_b", "run_checks",
                                                                            "position_checks"],
                              dataset_of={}, repeats=[0, 1, 2, 3], max_cells=None, no_downstream=True,
                              output="/nonexistent", transfer=False)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(PL.TL, "plan_cells", lambda *x, **k: [])
        cells = PL.build_cells(a)
    for c in cells:
        if c["family"] in ("c", "network_a", "network_b"):
            assert c["seed"] is not None and c["seeds"], c["id"]
            if c["phase"] != "train":
                assert c["seeds"] == list(PL.REPEATS[c["repetition"]]) and len(c["seeds"]) == 2
    ctl = {c["family"]: c["command"] for c in cells if c["family"].endswith("_checks")}
    assert ctl["position_checks"][-4:] == ["--fold", "nested", "--dataset", "tiago"]
    for m in ("clock", "steadiness", "positional_oracle", "blind_decider"):
        assert PL.ROLES[m] == "control"


def test_p37_one_cell_per_repetition_with_the_two_seeds_without_fold():
    PL = _pl()
    a = types.SimpleNamespace(protocols=["P0"], datasets=["tiago"], families=["p37_network_a", "p37_network_b", "p37_c"],
                              dataset_of={}, repeats=[0, 1, 2, 3], max_cells=None, no_downstream=True,
                              output="/nonexistent")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(PL.TL, "plan_cells", lambda *x, **k: [])
        cells = PL.build_cells(a)
    assert len(cells) == 4 * (1 + 1 + 4)
    for c in cells:
        s1, s2 = PL.REPEATS[c["repetition"]]
        assert c["seeds"] == [s1, s2] and "--fold" not in c["command"]
        assert c["command"][-6:] == ["--dataset", "tiago", "--seed", str(s1), "--repetition", str(c["repetition"])]
        assert [str(s1), str(s2)] == [x for x in c["command"] if x.isdigit()][:2]
    assert PL.ROLES["RB_P37_max_ins"] == PL.ROLES["C5_tcn_P37_top5_ins"] == "control"
