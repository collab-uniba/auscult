"""Since the evening of 4 Nov 2026: the networks of the orchestrator in the transfer lane. Structure only: cells of the
plan, seeds, cost and memory keys; the checks on the data are those of the trial run (sim -> 238)."""
import sys
from types import SimpleNamespace

from ros2_anomaly.orchestration.launch import transfer as TL


# A stand-in for the cell factory of the launch plan (same signature, launch/plan.py:cell); the keys of the cell are
# those of the plan file. The namespace `a` carries the attributes of the parsed arguments of the launch plan.
def _cell(fam, ds, phase, command, resource, repeat=0, seed=None, fold=None, depends=(), weight=1, cwd=None,
          output=True):
    return dict(id="|".join([fam, ds, phase, f"r{repeat}"] + ([f"s{seed}"] if seed is not None else [])), family=fam,
                dataset=ds, phase=phase, repetition=repeat, seed=seed, resource=resource, command=command,
                depends=list(depends))


def test_models_and_seeds():
    assert len(TL.SD_MODELS) == 10 and len(TL.MECH_MODELS) == 4
    assert all(TL.RESOURCE[m] == "gpu" for m in TL.SD_MODELS + TL.MECH_MODELS)
    assert TL.seeds_of("tcn_autoencoder__raw") == {0: (0,)}
    assert TL.seeds_of("name_free_masked_autoencoder_shared") == TL.REPEAT_SEEDS
    assert "name_free_masked_autoencoder_affine_map" not in TL.EXCLUDED
    g, q = TL.specialist("deep_svdd_segments__raw"), TL.specialist("deep_svdd_segments__peer_relative")
    assert g.startswith("deep_svdd_segments#") and q.startswith("deep_svdd_segments#") and g != q      # the representation counts
    assert TL.specialist("name_free_masked_autoencoder_two_phase").startswith("name_free_masked_autoencoder_two_phase#")
    assert TL.specialist("network_a") == "R_A_cusum_max_ins"


def test_launch_configuration_unchanged_without_representation():
    import hashlib
    import json

    from ros2_anomaly.orchestration import worker
    hyper = {"lr": 0.001, "n_networks": 5}
    old = "m#" + hashlib.sha256(json.dumps(hyper, sort_keys=True, default=str).encode()).hexdigest()[:10]
    assert worker.launch_configuration("m", hyper, "-") == worker.launch_configuration("m", hyper, None) == old
    assert worker.launch_configuration("m", hyper, "raw") != old


def test_pairing_with_the_same_configuration():
    import pandas as pd

    from ros2_anomaly.orchestration.launch import selection as SL
    from tests.launch.test_transfer import _rows
    mac, tr = [], []
    for rep in (0, 1):
        for boot in ("b1", "b2"):
            mac.append(_rows("l3_x#aaaaaaaaaa", rep, boot, True))         # the transferred configuration
            mac.append(_rows("l3_x#bbbbbbbbbb", rep, boot, False))        # another oat point: does not count
            mac.append(_rows("l3_x#aaaaaaaaaa@all_three", rep, boot, False))  # the pool: does not count
            tr.append(_rows("t", rep, boot, True, model="l3_x__raw", specialist="l3_x#aaaaaaaaaa",
                            source="simulation", target="tiago", arm="A0_cold", calibration_from="target"))
    r = SL.trace_transfer(pd.DataFrame(mac), pd.DataFrame(tr))["rows"][0]
    assert r["value_min_specialist"] == r["value_min"] and r["error"] is None


def test_cells_of_the_plan_orchestrator():
    a = SimpleNamespace(families=["transfer_sd", "network_mech_transfer"], repeats=[0, 1, 2, 3], max_cells=0)
    c = TL.plan_cells(a, _cell, {0: (0, 1), 1: (2, 3), 2: (4, 5), 3: (6, 7)},
                      downstream="ros2_anomaly.orchestration.launch.plan")
    per_seed = 6 + 9 * 5 * 2
    sd = [x for x in c if x["family"] == "transfer_sd"]
    mech = [x for x in c if x["family"] == "network_mech_transfer"]
    assert len(sd) == 10 * per_seed and {(x["repetition"], x["seed"]) for x in sd} == {(0, 0)}
    assert len(mech) == 4 * 4 * per_seed and {x["seed"] for x in mech} == {0, 1, 2, 3}
    assert len(c) == len(sd) + len(mech) + 1 and c[-1]["phase"] == "transfer_meter"
    ids = {x["id"] for x in c}
    assert len(ids) == len(c) and all(d in ids for x in c for d in x["depends"])
    p = TL.plan_cells(SimpleNamespace(families=["transfer_sd"], repeats=[0], max_cells=1), _cell, {0: (0, 1)})
    assert len(p) == 10 * (1 + 2) and all("simulation" in x["phase"] for x in p)


def test_the_launch_plan_knows_the_families(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["x"])
    from ros2_anomaly.orchestration.launch import plan as PL
    assert {"transfer_sd", "network_mech_transfer"} <= set(PL.ALL_FAMILIES)
    assert PL.PEAK_GIB["transfer_sd"] == PL.PEAK_GIB["network_mech_transfer"] == PL.PEAK_GIB["orc_gpu"]
    assert PL.estimate_key({"family": "transfer_sd", "phase": "tcn_autoencoder__raw_A3_fine_tuning_simulation_on_tiago_g0"}) == \
        "transfer/sd/train"
    assert PL.estimate_key({"family": "network_mech_transfer", "phase": "name_free_masked_autoencoder_shared_A0+A1_simulation_on_tiago_g0"}) == \
        "transfer/network_mech/write"
    assert all(k in PL.ESTIMATE_S for k in ("transfer/sd/train", "transfer/sd/write", "transfer/network_mech/train",
                                            "transfer/network_mech/write"))
