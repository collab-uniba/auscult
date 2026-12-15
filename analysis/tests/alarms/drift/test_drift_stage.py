"""The steps of the Slow Drift stage on synthetic per-recording tables, against values computed by the code that produced
the numbers of the work: the tensors and the areas of a unit, the realised false alarms within the nominal rate, the
saturations lost by the betting, the admission rule; and the frozen choices of the class."""
import json
import types
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ros2_anomaly.alarms.betting import DEFAULT_PHASES
from ros2_anomaly.reproduce import drift as D

DATA = Path(__file__).resolve().parent / "data"
CONFIG = Path(__file__).resolve().parents[3] / "configs" / "alarms" / "drift_betting.yaml"
EXP = json.loads((DATA / "stage_expected.json").read_text())


def finite_list(x):
    return [None if not np.isfinite(v) else float(v) for v in np.asarray(x, float)]


def tables():
    return D.read_table(DATA / "stage_fixed.csv"), D.read_table(DATA / "stage_betting.csv")


def test_tensors_and_areas_of_a_unit(reference):
    R0, R1 = tables()
    t0, t1 = D.unit_tensors(R0), D.unit_tensors(R1)
    # bit for bit on the reference machine, within the tolerance elsewhere (tests/conftest.py, `reference`)
    reference.values("tensors_fixed", [np.asarray(x).tolist() for x in t0], EXP["tensors_fixed"])
    reference.values("tensors_betting", [np.asarray(x).tolist() for x in t1], EXP["tensors_betting"])
    reference.values("areas_fixed", finite_list(D.tensor_areas(*t0)), EXP["areas_fixed"])
    reference.values("areas_betting", finite_list(D.tensor_areas(*t1)), EXP["areas_betting"])


def test_false_alarms_within_the_nominal_rate():
    _, R1 = tables()
    t1 = D.unit_tensors(R1)
    assert D.rates_within_nominal(t1[2], t1[3], [0, 1, 2]) == EXP["within_three"]
    assert D.rates_within_nominal(t1[2], t1[3], [0, 1]) == EXP["within_two"]
    assert [D.rates_within_nominal(t1[2], t1[3], [0, 1, 2], k) for k in range(5)] == EXP["within_left_out"]


def test_saturations_lost_by_the_betting():
    R0, R1 = tables()
    assert D.lost_per_fold(R0, R1).tolist() == EXP["lost_per_fold"]


def test_the_admission_rule():
    R0, R1 = tables()
    t1 = D.unit_tensors(R1)
    lost = D.lost_per_fold(R0, R1)
    units = pd.DataFrame(dict(model=["m", "m", "n", "n"], configuration=["m", "m", "n", "n"], rule=["K36"] * 4,
                              protocol=[D.FIXED, D.BETTING, D.FIXED, D.BETTING]))
    pool = types.SimpleNamespace(units=units, new=np.ones(4, bool))
    info = {("m", "m", "K36"): dict(lost_per_fold=lost, E=t1[2], O=t1[3], machines=[0, 1, 2]),
            ("n", "n", "K36"): dict(lost_per_fold=np.zeros(5), E=t1[2] * 0, O=t1[3], machines=[0, 1, 2])}
    a, af = D.admission(pool, info, rate_condition=True)
    assert a.tolist() == EXP["admitted"] and af.tolist() == EXP["admitted_per_fold"]
    a, af = D.admission(pool, info, rate_condition=False)
    assert a.tolist() == EXP["admitted_without_rate"] and af.tolist() == EXP["admitted_per_fold_without_rate"]


def test_models_of_the_class_skip_rule_g_and_sort_by_area_then_rank():
    T = pd.DataFrame(dict(model_id=["b", "a", "c", "d"], chosen_unit=["b|K36", "a|S", "c|G", "d|CU"],
                          area_harmonic=[1.0, 1.0, 9.0, 2.0], role="candidate", without_names=False))
    m = D.models_of_the_class(T, {"a": 1})
    assert m.model_id.tolist() == ["d", "a", "b"] and m.phases.tolist() == [DEFAULT_PHASES, 1, DEFAULT_PHASES]
    m = D.models_of_the_class(T, {}, model_rank={"a": 1, "b": 0, "d": 2}.get)
    assert m.model_id.tolist() == ["d", "b", "a"]


def test_the_frozen_choices_of_the_class():
    c = yaml.safe_load(CONFIG.read_text())
    assert c["adopted"] == {"time_to_exhaustion": D.BETTING}
    assert list(c["procedures"]) == list(D.PROCEDURES)
    assert {k: v["threshold_kind"] for k, v in c["procedures"].items() if k != D.FIXED} == D.THRESHOLD_KIND
    assert c["admission"]["rates_within_nominal"] == D.RATE_CONDITION and c["admission"]["tolerance"] == D.RATE_TOLERANCE
    assert c["not_judged_rule"] == D.NOT_JUDGED_RULE
    s = c["shortlist"]
    assert [e["number"] for e in s] == [13, 14, 15, 16, 17, 18]
    assert [e["procedure"] for e in s] == [D.BETTING] + [D.FIXED] * 5
    assert all(e["configuration"].split("#")[0].split("@")[0] == e["model"] for e in s)


def test_the_list_of_the_paper_next_to_the_launch_list():
    c = yaml.safe_load(CONFIG.read_text())
    p, launch = c["paper_list"]["entries"], {e["model"]: e for e in c["shortlist"]}
    assert [e["place"] for e in p] == ["1", "2", "3", "4", "5", "N"]
    assert [e["procedure"] for e in p] == [D.BETTING, D.FIXED, D.FIXED, D.BETTING, D.FIXED, D.FIXED]
    printed = {"S": "1/1", "K23": "2/3", "K36": "3/6", "CU": "Page"}
    for e in p + c["paper_list"]["comparison"]:
        assert e["configuration"].split("#")[0].split("@")[0] == e["model"]
        assert e["table_rule"] == (D.BETTING if e["procedure"] == D.BETTING else printed[e["rule"]])
    changed = [e["model"] for e in p if e["model"] not in launch or {k: e[k] for k in ("configuration", "rule", "procedure")}
               != {k: launch[e["model"]][k] for k in ("configuration", "rule", "procedure")}]
    assert changed == ["theil_sen_slope_cpu", "name_free_masked_autoencoder_two_phase"]


def test_positions_follow_any_rank_and_keep_ties():
    assert D.positions(["b", "a", "b", "c"]).tolist() == [1, 0, 1, 2]
    assert D.positions(["b", "a", "c"], {"a": 2, "b": 0, "c": 1}.get).tolist() == [0, 2, 1]
    assert D.positions(["a", "q", "z"], lambda n: (n != "z", n)).tolist() == [1, 2, 0]


def test_the_order_of_the_launch_comes_from_the_public_tables():
    from ros2_anomaly.data import name_order
    key = D.launch_order("runs")
    runs = name_order.frozen_sorted("runs", list(name_order.ranks("runs"))[:5])
    assert sorted(reversed(runs), key=key) == runs
    assert D.launch_order("configurations") is not None


def test_the_head_of_a_road_row_is_made_of_extended_columns():
    from ros2_anomaly.evaluation.saturation_lead import EXTENDED_COLUMNS
    assert set(D.ROAD_HEAD) <= set(EXTENDED_COLUMNS)


def test_a_judgement_file_has_the_public_false_episodes_and_reads_back_with_the_names_of_the_core(tmp_path):
    from ros2_anomaly.evaluation.episodes import to_file_columns
    from ros2_anomaly.evaluation.operating_points import POINT_LABELS
    R = pd.DataFrame({"run": ["a", "b"], **{f"episodes_{p}": [1.0, 2.0] for p in POINT_LABELS}})
    to_file_columns(R).to_csv(tmp_path / "per_recording.csv.gz", index=False)
    on_disk = pd.read_csv(tmp_path / "per_recording.csv.gz")
    assert all(f"false_episodes_{p}" in on_disk and f"episodes_{p}" not in on_disk for p in POINT_LABELS)
    pd.testing.assert_frame_equal(D.read_judgement_table(tmp_path / "per_recording.csv.gz"), R)


def test_the_full_table_names_the_launch_unit_as_the_development_tables_compare_it():
    launch = pd.DataFrame(dict(model_id=["m"], chosen_unit=["m#abc|G"], role=["candidate"], without_names=[False],
                               area_harmonic=[0.5], area_tiago=[0.4], area_tiago_pro=[0.5], area_simulation=[0.6]))
    empty = pd.DataFrame(columns=["model"])
    lead = pd.DataFrame(columns=["point", "model", "procedure", "warned_10min"])
    equal = pd.DataFrame(columns=["model", f"warned_10min_{D.FIXED}_p1", f"{D.BETTING}_warned_10min"])
    T = D.full_table(launch, empty, empty, lead, equal)
    assert T.loc[0, "launch_unit"] == "m#abc|G" and T.loc[0, "status"] == D.NOT_JUDGED
