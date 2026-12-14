"""Every model of the mechanism lanes of the launch plan resolves to its mechanism, under the name the scheduler passes."""
from ros2_anomaly.orchestration.launch.plan import ORCHESTRATOR
from ros2_anomaly.orchestration.run_mechanisms import resolve_name
from ros2_anomaly.orchestration.scheduler import bare_name

LANES = {"orc_mech_g2": {"M7b", "M7"}, "orc_few_shot": {"M12"}, "orc_deep_few_shot": {"M13"},
         "orc_mech_network_g2": {"M14", "M15", "M16"}}


def test_every_model_of_the_mechanism_lanes_resolves():
    for lane, keys in LANES.items():
        got = {m: resolve_name(bare_name(m)) for m in ORCHESTRATOR[lane]}
        assert all(got.values()), (lane, got)
        assert set(got.values()) == keys, (lane, got)


def test_the_two_quantile_models_keep_their_mechanisms():
    assert resolve_name(bare_name("name_free_quantile_depth_share_outside")) == "M7b"
    assert resolve_name(bare_name("name_free_quantile_depth_max")) == "M7"
    assert resolve_name("an_unknown_model") is None


def test_every_mechanism_module_is_a_file_of_the_package():
    import importlib.util
    from ros2_anomaly.orchestration.run_mechanisms import REGISTRY, mechanism_module
    missing = {k: m.module for k, m in REGISTRY.items() if importlib.util.find_spec(mechanism_module(m.module)) is None}
    assert not missing, missing


def test_every_catalogue_mechanism_has_its_module_and_the_plan_knows_its_mode():
    import importlib.util
    import yaml
    from ros2_anomaly.orchestration.plan import MECHANISM_MODE, MODELS_YAML, launch_lane
    from ros2_anomaly.orchestration.run_mechanisms import mechanism_module
    entries = [e for e in yaml.safe_load(MODELS_YAML.read_text())["models"]
               if str(e.get("executor") or "").startswith("ros2_anomaly/orchestration/run_mechanisms.py")]
    assert entries
    for e in entries:
        assert importlib.util.find_spec(mechanism_module(str(e["modulo"]))) is not None, e["id"]
    lanes = {e["id"]: launch_lane(e) for e in entries if str(e["modulo"]) in MECHANISM_MODE}
    assert {e["id"] for e in entries if "quantile" in e["id"]} <= set(lanes)
    assert all(lane == "mech" and mode for lane, mode, _ in lanes.values()), lanes
