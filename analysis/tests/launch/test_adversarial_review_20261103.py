"""Adversarial tests of the independent review. One change from the review: in
test 8 the run carries `release`, as the saturation runs of the manifest do (the adopted fix holds for the runs with
a release). Every test asserts the SAFE behaviour: a test that fails is a hole found.
Only synthetic worlds (blocks 900+) with PERIMETER_TEST_MODE=1; no CSV, no real sealed boot.
"""
import json
import types

import numpy as np
import pytest

from ros2_anomaly.evaluation import attribution  # noqa: F401  (real perimeter at import, before the test environment)
from ros2_anomaly.orchestration.launch import fold_assignment as FA
from ros2_anomaly.orchestration.launch import perimeter as P
from tests.launch.test_anchoring_20261103 import SIM, _perimeter, _root


@pytest.fixture
def world(tmp_path, monkeypatch):
    per = tmp_path / "perimeter.json"
    per.write_text(json.dumps(_perimeter()))
    reg = tmp_path / "registry.json"
    monkeypatch.setenv(P.ENV_TEST_MODE, "1")
    monkeypatch.setenv(P.ENV_PERIMETER, str(per))
    monkeypatch.setenv(P.ENV_REGISTRY, str(reg))
    P._CACHE.clear()
    P._PROCESS_FINGERPRINT.clear()
    # a root with ALL the development blocks of the perimeter (901-906)
    a = _root(tmp_path, "root_a", blocks=(901, 902, 903, 904, 905, 906))
    P.create_registry(root=a)
    yield {"tmp": tmp_path, "per": per, "reg": reg, "a": a}
    P._CACHE.clear()
    P._PROCESS_FINGERPRINT.clear()


# 1. seed and k are not fixed: an assignment with another seed is fixed and passes the check of bench and meter
@pytest.mark.parametrize("k,seed", [(5, 7), (4, 42)])
def test_fix_refuses_seed_or_k_different_from_the_rule(world, k, seed):
    t = world["tmp"]
    inp = t / "ing.json"
    inp.write_text(json.dumps(P.assignment_input()))
    doc = FA.build(json.loads(inp.read_text()), str(inp), k=k, seed=seed)
    out = t / f"fold_{k}_{seed}.json"
    FA.write(doc, out)
    assert doc["perimeter_sha256"] == P.sha256()
    with pytest.raises(SystemExit):
        P.fix_assignment(out)          # HOLE if it does not raise: the rule wants Random(42) and 5 folds


# 2. a root without a development block of the perimeter is recorded without error (and the assignment stays)
def test_registry_refuses_a_root_without_a_development_block(world):
    out = world["tmp"] / "fold.json"
    P.write_assignment(out)
    P.fix_assignment(out)
    b = _root(world["tmp"], "root_b", blocks=(901, 902, 903, 904, 906))      # 905 missing (long clean)
    with pytest.raises(SystemExit):
        P.redo_registry(".before_b", root=b)  # HOLE if it does not raise: 905 stays in a fold without any run


# 3. a new block, outside the perimeter, in the recorded root: it passes the registry and the bench discards it silently
def test_registry_refuses_an_unknown_block_in_the_root(world):
    b = _root(world["tmp"], "root_b", blocks=(901, 902, 903, 904, 905, 906, 907))
    assert P.role(SIM, 907) == P.UNKNOWN
    with pytest.raises(SystemExit):
        P.redo_registry(".before_b", root=b)


# 4. «superato» on a bare name of the active root is lost at the next --redo without --superseded
def test_superseded_is_not_lost_at_redo(world):
    P.redo_registry(".before_s1", superseded={"simulation": "P1 su baseline vietate"})
    assert P.registry_dataset(world["a"] / "simulation")[0] is False
    P.redo_registry(".before_s2")
    assert P.registry_dataset(world["a"] / "simulation")[0] is False   # HOLE if it comes back True


# 5. md5_folds is written in the registry but not checked: folds.json changed after the registry passes
def test_folds_changed_after_the_registry_refused(world):
    f = world["a"] / "simulation" / "folds.json"
    folds = json.loads(f.read_text())
    folds["boot_902_renamed"] = folds.pop("boot_902")
    f.write_text(json.dumps(folds))
    ok, _ = P.registry_dataset(world["a"] / "simulation")
    assert ok is not True                   # HOLE if True: runs of 902 out of the assignment, discarded silently


# 6. the protections that hold: --redo on a root rebuilt with the name of the boot moved stops (184/194)
def test_holds_moved_boot(world):
    c = _root(world["tmp"], "root_c", blocks=(901, 902, 903, 904, 905, 906), boot={904: "boot_904x"})
    with pytest.raises(SystemExit, match="boot different from"):
        P.redo_registry(".before_c", root=c)


def test_holds_return_to_the_superseded_root(world):
    a = world["a"]
    b = _root(world["tmp"], "root_b", blocks=(901, 902, 903, 904, 905, 906))
    P.redo_registry(".before_b", root=b)
    assert P.registry_dataset(a / "simulation")[0] is False
    P.redo_registry(".before_a", root=a)                 # return: B superseded, A active, no duplicate key
    reg = P.read_registry()
    assert reg["launch_root"]["superseded"] == [str(b)]
    assert P.registry_dataset(a / "simulation")[0] is True and P.registry_dataset(b / "simulation")[0] is False
    assert all(reg["dataset"][n]["folder"] == str(a / n) for n in P.LAUNCH_DATASETS)


# 7. labels of B1: the -1 rows of the shadow run never enter the training; a non-shadow run without a target: STOP
def _run(name, a, b, n, target):
    return types.SimpleNamespace(name=name, role="calibration_pool", z=np.zeros((n, 1)), a=a, b=b, type="saturate_mem_shadow",
                                 target_name=target)


def test_shadow_minus_one_and_non_shadow_stops(world):
    from ros2_anomaly.bench import s_B_common as S
    nodes = ["/a", "/b", "/creep_probe"]
    n = 300
    t = np.repeat(np.arange(n), len(nodes))
    node = np.tile(np.arange(len(nodes)), n)
    r = _run("x_block901__02_saturate_mem_shadow", 600.0, 2500.0, n, "saturate_shadow")
    count = {}
    y = S.row_labels(r, t, node, nodes, route="shadow", count=count)
    assert (y == 1).sum() == 0 and (y == 0).sum() > 0 and (y == -1).sum() > 0
    assert count[r.name][1] > 0
    m = y >= 0                                              # the mask of cross_fit_launch
    assert set(np.unique(y[m])) == {0}
    with pytest.raises(SystemExit, match="STOP"):
        S.row_labels(_run("x_block901__01_saturate_mem", 600.0, 2500.0, n, ""), t, node, nodes, route="dummy_node")
    with pytest.raises(SystemExit, match="STOP"):
        S.row_labels(_run("x_block901__01_saturate_mem", 600.0, 2500.0, n, "outside"), t, node, nodes, route=None)


# 8. the window of the release of the saturation is labelled clean (0) in the training.
#    Numbers of a real DEVELOPMENT run (Pro 202/02, manifest only): a 591.75, b = t_near_death 2548.793,
#    rilascio 2610.217 (plus about 5 s of release). The meter excludes up to the release + 60 s.
def test_release_window_is_not_clean(world):
    from ros2_anomaly.bench import measurement_bench as B
    a, b, release = 591.75, 2548.793, 2610.217
    r = _run("x_block901__02_saturate_mem_shadow", a, b, 400, "saturate_shadow")
    r.release = release                    # from the manifest, as in the launch loader of the bench
    y = B.labels(r)
    without = B.labels(_run("x_block901__02_saturate_mem_shadow", a, b, 400, "saturate_shadow"))
    t = np.arange(len(without)) * 10.0
    assert (without[t >= b + 60] == 0).all()   # without a release the rule of before (from b + 60 s)
    assert (y[t >= release + 60] == 0).all() and (y[(t >= b + 60) & (t + 10 <= release + 60)] == -1).all()
    t0 = np.arange(len(y)) * 10.0
    inside_release = (t0 + 10 > release) & (t0 < release + 5)
    assert inside_release.any()
    assert (y[inside_release] != 0).all()   # HOLE if 0: rows with the load being released taught as clean
