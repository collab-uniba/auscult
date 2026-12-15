"""The alarm method of the Step: the judgement of an entry in the three readings of the warning, against the expected
outputs, and the frozen parameters."""
from pathlib import Path

import numpy as np
import pytest
import yaml

from ros2_anomaly.alarms import gate_and_scale as G
from ros2_anomaly.alarms.bench import Entry
from ros2_anomaly.reproduce import step as S


CONFIG = Path(__file__).resolve().parents[3] / "configs" / "alarms" / "step_method.yaml"
FILES = ("not_counted.csv", "only_if_wrong.csv", "always_counted.csv", "recordings.csv", "suspensions.csv", "thresholds.csv",
         "shams.csv")
JOBS = [("S", "fixed_thresholds", {}), ("K36", "fixed_thresholds", {}), ("CU", "fixed_thresholds", {}),
        ("K36", "gate_and_scale", {"without_names": False}), ("K23", "gate_and_scale", {"without_names": True}),
        ("CU", "gate_and_scale", {"without_names": False})]


@pytest.mark.parametrize("rule,procedure,parameters", JOBS)
def test_judge_entry_against_expected(bench_folder, expected, tmp_path, rule, procedure, parameters, reference):
    v = Entry(name=f"synthetic@moving24.{rule}", fault_class="step", configuration="synthetic", rule=rule, reference="moving24")
    res = S.judge_entry(dict(entry=v, data_folder=str(bench_folder), procedure=procedure, parameters=parameters, shams=True))
    S.write_judgement(res, tmp_path / "out")
    name = f"synthetic@moving24.{rule}__{procedure}"
    for f in FILES:
        path = tmp_path / "out" / (f + ".gz" if f.split(".")[0] in G.READINGS else f)
        got = path.read_text() if path.suffix != ".gz" else __import__("gzip").decompress(path.read_bytes()).decode()
        # byte for byte on the reference machine, every number within the tolerance elsewhere (tests/conftest.py)
        reference.text(f"{name} {f}", got, expected(name, f))


def test_the_method_needs_without_names():
    with pytest.raises(ValueError):
        G.GateAndScale()


def test_frozen_parameters_agree_with_the_defaults():
    cfg = yaml.safe_load(CONFIG.read_text())
    assert cfg["gate"] == G.GATE
    assert {k: cfg["scale"][k] for k in ("q", "floor", "min_windows")} == G.SCALE
    assert tuple(cfg["classes"]) == G.CLASSES
    assert cfg["warning"]["tolerance_windows"] == G.WARNING_TOLERANCE_WINDOWS
    assert cfg["warning"]["reading"] in G.READINGS


def test_node_form_and_scales():
    assert G.node_form("/move_group_private_1a2b3c4d5e") == "/move_group_private_#"
    assert G.node_form("/launch_ros_12345") == "/launch_ros_#"
    assert G.node_form("/arm_1_actuator") == "/arm_1_actuator"
    rng = np.random.default_rng(1)
    M = rng.normal(size=(200, 3))
    sc = G.NodeScales().fit([(["/a", "/b_1a2b3c", "/b_4d5e6f"], M)])
    c, s, v = sc.vectors(["/a", "/b_999999", "/new"])
    assert v.tolist() == [True, True, False]
    assert s[2] == sc.typical_scale and c[2] == sc.typical_centre
