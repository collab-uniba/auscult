"""The measures at k with the moving reference on synthetic bench files: objects, catches, the order of the machines and
the choice of the decision score for the cumulative rule."""

import numpy as np
import pandas as pd

from ros2_anomaly.evaluation.measures_at_k import corrected_for_chance
from ros2_anomaly.reports import measures_moving as mm


def _recording(run, machine, fold, scores, fault=None, long_clean=False, fault_class="broken_correlation"):
    w = np.arange(len(scores))
    start, end = (fault if fault else (np.nan, np.nan))
    return dict(run=run, role="judged", machine=machine, fold=fold, fault_class=None if long_clean else fault_class, long_clean=long_clean,
                start_s=float(start), end_s=float(end), stride=1, window=w, t0=w * 10.0, t1=(w + 1) * 10.0, score_rebased=np.asarray(scores, float))


def _doc(recs):
    return dict(configuration="c", reference="moving24", recordings={(0, r["run"]): r for r in recs},
                views={(0, r["fold"]): {"judged": [(0, x["run"]) for x in recs if x["fold"] == r["fold"]]} for r in recs})


def test_objects_negatives_and_positive():
    clean = list(range(24)) + [100.0] * 12
    rec = _recording("a", "tiago", 0, clean, fault=(240.0, 360.0))
    objs = mm.objects(_doc([rec]))
    assert len(objs) == 1 and objs[0]["pos"]["S"] == 100.0
    assert list(objs[0]["neg"]["S"]) == [11.0, 23.0]                      # two stretches of 12 clean windows before the fault


def test_true_catches_take_the_strictest_point_that_catches():
    J = pd.DataFrame([dict(repetition=0, run="a", event=True, caught_p1over6=False, right_node_p1over6=False, caught_p1over3=True, right_node_p1over3=True,
                           caught_p1=True, right_node_p1=True, caught_p6=True, right_node_p6=True),
                      dict(repetition=0, run="b", event=True, caught_p1over6=True, right_node_p1over6=False, caught_p1over3=True, right_node_p1over3=True,
                           caught_p1=True, right_node_p1=True, caught_p6=True, right_node_p6=True)])
    assert mm.true_catches(J) == {0: {"a"}}


def test_the_machines_follow_the_order_of_the_launch():
    rng = np.random.default_rng(0)
    objs = []
    for m in ("simulation", "tiago", "tiago_pro"):
        for f in range(2):
            objs.append(dict(rep=0, run=f"{m}{f}", fold=f, machine=m, neg={t: rng.random(5) for t in mm.TRANSFORMS}, pos={t: float(rng.random()) for t in mm.TRANSFORMS}))
    true = {0: {"tiago0", "simulation1"}}
    r = mm.count(objs, true, "S")
    per = []
    for m in ("tiago", "tiago_pro", "simulation"):
        sel = [o for o in objs if o["machine"] == m]
        sc = np.concatenate([np.r_[o["neg"]["S"], o["pos"]["S"]] for o in sel])
        ep = np.concatenate([np.r_[np.zeros(5, int), 1] for _ in sel])
        tp = np.concatenate([np.r_[np.zeros(5, int), int(o["run"] in true[0])] for o in sel])
        per.append(corrected_for_chance(sc, ep, tp)["AUF1"])
    assert r["auf1_at_k_node"] == float(np.mean(per))


def test_raw_auf1_is_the_uncorrected_mean():
    score, pos, tp = np.array([3.0, 2.0, 2.0, 1.0]), np.array([1, 0, 1, 0]), np.array([1, 0, 0, 0])   # the tied pair holds no true positive
    assert abs(mm.raw_auf1(score, pos, tp) - np.mean([2 / 3, 2 / 4, 2 / 5, 2 / 6])) < 1e-15
    assert np.isnan(mm.raw_auf1(score, np.zeros(4, int), tp))


def test_the_step_entries_take_their_own_class(tmp_path):
    """The objects of a step entry: a positive for the step faults only; the measures of unit() with the class step."""
    import pickle
    rng = np.random.default_rng(3)
    recs = []
    for i, (machine, fold) in enumerate((("tiago", 0), ("tiago_pro", 1), ("simulation", 2), ("tiago", 3))):
        scores = list(rng.normal(0, 1, 48)) + [9.0 + i] * 12
        recs.append(_recording(f"s{i}", machine, fold, scores, fault=(480.0, 600.0), fault_class="step"))
        recs.append(_recording(f"c{i}", machine, fold, list(rng.normal(0, 1, 48)) + [9.0] * 12, fault=(480.0, 600.0)))
    doc = _doc(recs)
    assert sum(o["pos"] is not None for o in mm.objects(doc, "step")) == 4
    assert sum(o["pos"] is not None for o in mm.objects(doc)) == 4
    f = tmp_path / "c__moving24.pkl"
    f.write_bytes(pickle.dumps(doc))
    J = pd.DataFrame([dict(repetition=0, run=r["run"], fault_class="step", event=r["fault_class"] == "step",
                           **{f"{c}_{p}": r["fault_class"] == "step" for p in mm.POINTS for c in ("caught", "right_node")})
                      for r in recs])
    out = mm.unit("c", f, J, "K36", None, dict(configuration="c", procedure="fixed"), fault_class="step")
    assert out["transform"] == "K36" and out["positives"] == 4 and out["true_positives"] == 4
    assert out["auf1_at_k_node"] == 100.0
