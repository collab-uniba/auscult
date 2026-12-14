"""The test road on a development fold of the synthetic bench: the judgement of the road must be the judgement of that
fold in the bench, whose expected rows were computed by the code that produced the numbers of the paper."""
import io
from pathlib import Path

import pandas as pd
import pytest
import yaml

from ros2_anomaly.alarms.bench import read_bench_file, write_bench_file
from ros2_anomaly.reproduce import test_boots as TB

CONFIGS = Path(__file__).resolve().parents[3] / "configs" / "alarms"


def road_of_fold(bench_folder, k, folder):
    doc = read_bench_file(bench_folder / "scores" / "synthetic__moving24.pkl")
    boots = __import__("json").loads((bench_folder / "boots.json").read_text())
    rec = {doc["recordings"][key]["run"]: dict(doc["recordings"][key], boot=boots[doc["recordings"][key]["boot"]])
           for key in doc["views"][(0, k)]["judged"]}
    (folder / "scores").mkdir(parents=True)
    write_bench_file(dict(configuration="synthetic", reference="moving24", meta=doc["meta"], recordings=rec,
                          groups={r: "S" for r in rec}, regime_changes={r: c for r, c in doc["regime_changes"].items() if r in rec}),
                     folder / "scores" / "synthetic__moving24.pkl")
    return {r: (d["boot"], d["machine"], "S") for r, d in rec.items()}


@pytest.mark.parametrize("k", [0, 2])
def test_road_of_a_fold_is_the_fold_of_the_bench(bench_folder, expected, tmp_path, k):
    runs = road_of_fold(bench_folder, k, tmp_path / "road")
    method = yaml.safe_load((CONFIGS / "step_method.yaml").read_text())
    method["checks"] = []
    entry = dict(number=1, model="synthetic", configuration="synthetic", rule="K36", without_names=False,
                 procedure="gate_and_scale", with_scale=True)
    frozen = dict(method=method, shortlist=dict(entries=[entry]))
    road = TB.TestRoad(runs=runs, data_folder=tmp_path / "road", development_folder=bench_folder, out=tmp_path / "out",
                       calibration_fold=k)
    summary = TB.judge_step(road, frozen)
    assert summary["applications_differing"] == 0
    read = dict(keep_default_na=False, na_values=[""], float_precision="round_trip")
    R = pd.read_csv(tmp_path / "out" / "per_recording.csv.gz", **read)
    for proc in ("fixed_thresholds", "gate_and_scale"):
        for q in ("not_counted", "only_if_wrong", "always_counted"):
            got = R[(R.entry == "01@moving24") & (R.procedure == proc) & (R.reading == q)].drop(columns=["procedure", "reading", "shape", "group"])
            got = got.assign(entry="synthetic@moving24.K36").sort_values("run").reset_index(drop=True)
            want = pd.read_csv(io.StringIO(expected(f"synthetic@moving24.K36__{proc}", f"{q}.csv")), **read)
            want = want[want.fold == k].drop(columns="procedure").sort_values("run").reset_index(drop=True)
            pd.testing.assert_frame_equal(got, want, check_exact=True, check_dtype=False)
    C = pd.read_csv(tmp_path / "out" / "counts.csv")
    assert set(C.set) == {"S+D", "S"} and set(C.point) == {"p1over6", "p1over3", "p1", "p6"}
    assert ((C.cp_low <= C.caught_right_node / C.faults) & (C.caught_right_node / C.faults <= C.cp_high)).all()
    for name in ("areas.csv", "per_machine.csv", "warnings.csv", "summary.json"):
        assert (tmp_path / "out" / name).exists()


def test_the_thresholds_are_checked_on_all_the_development(bench_folder, tmp_path):
    runs = road_of_fold(bench_folder, 0, tmp_path / "road")
    method = yaml.safe_load((CONFIGS / "step_method.yaml").read_text())
    method["checks"] = []
    entry = dict(number=1, model="synthetic", configuration="synthetic", rule="K36", without_names=False,
                 procedure="gate_and_scale", with_scale=True, scales_sha256="0" * 64,
                 thresholds=dict(gate_and_scale={m: [1.0] * 4 for m in ("tiago", "tiago_pro", "simulation")},
                                 fixed_thresholds={m: [1.0] * 4 for m in ("tiago", "tiago_pro", "simulation")}))
    road = TB.TestRoad(runs=runs, data_folder=tmp_path / "road", development_folder=bench_folder, out=tmp_path / "out",
                       calibration_fold=None)
    with pytest.raises(RuntimeError):
        TB.judge_step(road, dict(method=method, shortlist=dict(entries=[entry])))


def test_unknown_class():
    with pytest.raises(KeyError):
        TB.run(["no_such_class"], None, {})


def test_the_three_classes_are_loaded():
    from ros2_anomaly.reproduce import correlation, drift

    for name in (TB.STEP, TB.BROKEN_CORRELATION, TB.SLOW_DRIFT):
        assert name in TB.JUDGES
    assert TB.step_frozen(CONFIGS)["shortlist"]["entries"]
    assert correlation.correlation_frozen(CONFIGS)["shortlist"]
    assert drift.drift_frozen(CONFIGS)
