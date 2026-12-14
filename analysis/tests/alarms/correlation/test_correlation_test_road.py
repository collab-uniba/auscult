"""The Broken Correlation on the test road, on a tiny synthetic bench: a development fold plays the road, then the
calibration on all the development boots with the frozen thresholds checked. It needs the bench and the test road."""
import json

import numpy as np
import pytest

pytest.importorskip("ros2_anomaly.reproduce.test_boots")

from ros2_anomaly.alarms import bench as B  # noqa: E402
from ros2_anomaly.reproduce import correlation as RC  # noqa: E402
from ros2_anomaly.reproduce import test_boots as TB  # noqa: E402


def record(run, machine, k, fault, rng):
    w = np.arange(24, 240, dtype=np.int32)
    t0, t1 = w * 10.0, (w + 1) * 10.0
    s = rng.normal(0, 1, len(w))
    zone = (t0 >= 1500) & (t1 <= 1800)
    if fault:
        s[zone] += 8
    M = np.stack([s, s / 2], 1).astype(np.float32)
    return dict(run=run, role="judged", machine=machine, fold=k, boot=f"raw_{k}", fault_class="broken_correlation" if fault else None,
                run_type="corr_broken_link" if fault else "long_clean", long_clean=not fault, start_s=1500.0 if fault else np.nan,
                end_s=1800.0 if fault else np.nan, near_death_s=np.nan, stride=1, window=w, t0=t0, t1=t1, score_raw=s, score_rebased=s,
                rebased=False, clean=(t1 <= 1500) if fault else np.ones(len(w), bool), fault=zone if fault else np.zeros(len(w), bool),
                attribution="node", nodes=["/a", "/b"], node_scores=M, node_scores_rebased=M, culprit_columns=np.array([True, False]),
                rank_raw=np.ones(len(w), np.float32), rank_rebased=np.ones(len(w), np.float32), saturation_right=None, arm="probe",
                change_window=None)


def write(tmp_path):
    rng = np.random.default_rng(5)
    recs, views = {}, {}
    for k in range(5):
        for m in ("tiago", "tiago_pro", "simulation"):
            for i, fault in enumerate((True, False)):
                run = f"{m}_{k}_{i}"
                recs[(0, run)] = record(run, m, k, fault, rng)
    for k in range(5):
        views[(0, k)] = dict(judged=[key for key, d in recs.items() if d["fold"] == k],
                             training=[key for key, d in recs.items() if d["fold"] != k])
    doc = dict(configuration="synthetic", reference="moving24", repetitions=[0], machines=["tiago", "tiago_pro", "simulation"],
               meta=dict(attribution="node", arm="probe", supervised=False, adapted=False, stride=1, model="synthetic"),
               supervised=False, score_files={}, recordings=recs, views=views, regime_changes={}, closed_runs_in_files=0, admitted_runs=30)
    dev, road = tmp_path / "development", tmp_path / "road"
    (dev / "scores").mkdir(parents=True)
    (road / "scores").mkdir(parents=True)
    (dev / "boots.json").write_text(json.dumps({f"raw_{k}": f"boot_{k:02d}" for k in range(5)}))
    entry = RC.shortlist_entry(dict(configuration="synthetic", rule="S", reference="moving24", number=1))
    B.write_bench_file(doc, dev / "scores" / f"{entry.key}.pkl")
    road_doc = dict(doc, recordings={k: recs[k] for k in views[(0, 0)]["judged"]}, groups={recs[k]["run"]: "S" for k in views[(0, 0)]["judged"]})
    B.write_bench_file(road_doc, road / "scores" / f"{entry.key}.pkl")
    runs = {recs[k]["run"]: (recs[k]["boot"], recs[k]["machine"], "S") for k in views[(0, 0)]["judged"]}
    frozen = dict(shortlist=dict(entries=[dict(number=1, configuration="synthetic", rule="S", reference="moving24", source="detector",
                                               calibration_order="views"),
                                          dict(number=2, configuration="trees", rule="K36", reference="P0", source="launch")]),
                  thresholds=None)
    return dev, road, runs, frozen, entry


def test_a_development_fold_as_the_road_and_the_frozen_thresholds(tmp_path):
    assert TB.JUDGES[TB.BROKEN_CORRELATION] is RC.judge_broken_correlation
    dev, road, runs, frozen, entry = write(tmp_path)
    s = TB.run([TB.BROKEN_CORRELATION], TB.TestRoad(runs, road, dev, tmp_path / "fold", calibration_fold=0), {TB.BROKEN_CORRELATION: frozen})
    s = s[TB.BROKEN_CORRELATION]
    assert s["mode"] == "development_fold_0" and s["entries"] == [entry.name] and s["launch_entries_not_judged_here"] == ["trees"]
    for f in ("per_recording.csv.gz", "per_machine.csv", "counts.csv", "areas.csv", "thresholds.json", "summary.json"):
        assert (tmp_path / "fold" / f).exists()
    TB.run([TB.BROKEN_CORRELATION], TB.TestRoad(runs, road, dev, tmp_path / "all"), {TB.BROKEN_CORRELATION: frozen})
    th = json.loads((tmp_path / "all" / "thresholds.json").read_text())
    s = TB.run([TB.BROKEN_CORRELATION], TB.TestRoad(runs, road, dev, tmp_path / "checked"), {TB.BROKEN_CORRELATION: dict(frozen, thresholds=th)})
    assert s[TB.BROKEN_CORRELATION]["thresholds_check"]["ok"]
    th[entry.name]["tiago"][1] += 1e-9
    with pytest.raises(RuntimeError):
        TB.run([TB.BROKEN_CORRELATION], TB.TestRoad(runs, road, dev, tmp_path / "wrong"), {TB.BROKEN_CORRELATION: dict(frozen, thresholds=th)})


def test_development_calibration_orders():
    class R:
        def __init__(self, key, run):
            self.key, self.run = key, run

    class D:
        repetitions = [0]

        def view(self, rep, k):
            return [], [R((k, f"run_{4 - k}"), f"run_{4 - k}")]
    d = D()
    assert [r.run for r in RC.development_calibration(d, "views")] == [f"run_{4 - k}" for k in range(5)]
    assert [r.run for r in RC.development_calibration(d, "runs")] == [f"run_{k}" for k in range(5)]
    with pytest.raises(ValueError):
        RC.development_calibration(d, "other")
