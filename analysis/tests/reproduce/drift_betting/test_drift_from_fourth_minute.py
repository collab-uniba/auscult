"""The Slow Drift judged from the fourth minute, on a small synthetic bench file: three machines, four boots each, five
folds, clean recordings and saturations with a rising score; the launch judged from window 30, the new judgement from
window 24."""
import json
import pickle

import numpy as np
import pandas as pd
import pytest

from ros2_anomaly.alarms.bench import FOLDS, BenchData
from ros2_anomaly.alarms.betting import Betting
from ros2_anomaly.bench.s_S4_machine import m2
from ros2_anomaly.evaluation.area import MACHINES
from ros2_anomaly.reproduce import drift as D
from ros2_anomaly.reproduce import drift_from_fourth_minute as F

W = 10.0
LAUNCH_START = 30
CONF = "synthetic"
NEW = "synthetic_from_fourth_minute"


def series(rng, n, saturation, start):
    cpu = 30 + rng.normal(0, 1.0, n)
    mem = 4000 + rng.normal(0, 20.0, n)
    if saturation:
        cpu[start:] += 0.8 * np.arange(n - start)
    return cpu, mem


def recording(cpu, mem, run, machine, fold, boot, saturation, start):
    n = len(cpu)
    w = np.arange(LAUNCH_START, n - 1)
    s = m2(cpu, mem, w)
    t0, t1 = w * W, (w + 1) * W
    if saturation:
        a = start * W + 3.0
        tq = b = a + 100 * W
        cover = np.clip(np.minimum(t1, b) - np.maximum(t0, a), 0, None) / (t1 - t0)
        clean, fault = (cover == 0) & (t1 <= a), cover >= 0.5
    else:
        a = b = tq = np.inf
        clean, fault = np.ones(len(w), bool), np.zeros(len(w), bool)
    return dict(run=run, role="judged", machine=machine, fold=fold, boot=boot, fault_class="slow_drift" if saturation else None,
                run_type="saturate_cpu" if saturation else "none", long_clean=not saturation, start_s=a, end_s=b, near_death_s=tq,
                stride=1, window=w.astype(np.int32), t0=t0, t1=t1, score_raw=s, score_rebased=s.copy(), rebased=False, clean=clean,
                fault=fault, attribution="not_attributed", nodes=None, node_scores=None, node_scores_rebased=None, culprit_columns=None,
                rank_raw=None, rank_rebased=None, saturation_right=(t1 > a) if saturation else None, arm="new_models", change_window=None)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    rng = np.random.default_rng(11)
    recs, raw = {}, {}
    for m in MACHINES:
        for fold in range(FOLDS):
            for j in range(2):
                run, sat, start = f"{m}_f{fold}_r{j}", j == 1, 60 + 3 * fold
                cpu, mem = series(rng, 140, sat, start)
                raw[run] = (cpu, mem)
                recs[(0, run)] = recording(cpu, mem, run, m, fold, f"{m}_boot_{(fold + j) % 4}", sat, start)
    views = {(0, k): dict(judged=[x for x, d in recs.items() if d["fold"] == k], training=[x for x, d in recs.items() if d["fold"] != k])
             for k in range(FOLDS)}
    doc = dict(configuration=CONF, reference="P0", repetitions=[0], machines=list(MACHINES), meta=dict(attribution="not_attributed"),
               supervised=False, score_files={}, recordings=recs, views=views, regime_changes={}, closed_runs_in_files=0,
               admitted_runs=len(recs))
    scores = {}
    for run, (cpu, mem) in raw.items():
        idx = np.arange(F.FIRST_WINDOW, len(cpu) - 1)
        scores[run] = dict(window=idx.astype(np.int32), score=m2(cpu, mem, idx), n_pre=50, n_test=len(cpu), launch_start=LAUNCH_START)
    new = F.from_fourth_minute(doc, scores, NEW)
    folder = tmp_path_factory.mktemp("bench")
    (folder / "scores").mkdir()
    pickle.dump(new, open(folder / "scores" / f"{D.entry_of(NEW, NEW, 'K36').key}.pkl", "wb"))
    (folder / "boots.json").write_text(json.dumps({d["boot"]: d["boot"] for d in recs.values()}))
    return dict(doc=doc, new=new, scores=scores, folder=folder, raw=raw)


def test_the_extension_back_to_the_fourth_minute(world):
    doc, new = world["doc"], world["new"]
    for key, r in doc["recordings"].items():
        x = new["recordings"][key]
        k0 = LAUNCH_START - F.FIRST_WINDOW
        assert x["window"][0] == F.FIRST_WINDOW and np.array_equal(x["window"][k0:], r["window"])
        assert F.bit_equal(x["score_raw"][k0:], r["score_raw"])
        assert np.array_equal(x["clean"][k0:], r["clean"]) and x["clean"][:k0].all()
        if r["saturation_right"] is not None:
            assert not x["saturation_right"][:k0].any()
    assert F.score_check(world["scores"][doc["recordings"][(0, "tiago_f0_r1")]["run"]], doc["recordings"][(0, "tiago_f0_r1")])["bit_equal"]


def test_the_extension_stops_on_a_different_score(world):
    bad = {r: dict(p, score=p["score"] + 1e-9) for r, p in world["scores"].items()}
    with pytest.raises(ValueError, match="differs"):
        F.from_fourth_minute(world["doc"], bad, NEW)


def test_the_extension_of_a_held_out_session_with_the_clean_stretch_only(world):
    doc = world["doc"]
    one = {(0, "tiago_f0_r1"): doc["recordings"][(0, "tiago_f0_r1")]}
    r = one[(0, "tiago_f0_r1")]
    p = world["scores"]["tiago_f0_r1"]
    clean_only = dict(p, window=p["window"][(p["window"] + 1) * W <= r["start_s"]])
    clean_only["score"] = p["score"][:len(clean_only["window"])]
    x = F.from_fourth_minute(dict(doc, recordings=one), {"tiago_f0_r1": clean_only}, NEW)["recordings"][(0, "tiago_f0_r1")]
    assert np.array_equal(x["window"], np.r_[np.arange(F.FIRST_WINDOW, LAUNCH_START), r["window"]])


def test_the_cold_start_does_not_depend_on_the_seed(world):
    e = D.entry_of(NEW, NEW, "K36")
    R, _ = F.judge_entry(BenchData(e, world["folder"]), F.COLD_BETTING, 18)
    cols = [c for c in R.columns if c.startswith(("episodes_", "caught_", "right_node_", "delay_"))]
    parts = [g.sort_values(["fold", "run"])[cols].reset_index(drop=True) for _, g in R.groupby("repetition")]
    assert len(parts) == 4 and all(p.equals(parts[0]) for p in parts[1:])


def test_the_cold_start_has_no_state_and_counts_its_rate_from_one(world):
    e = D.entry_of(NEW, NEW, "K36")
    data = BenchData(e, world["folder"])
    training = [r.clean_view(False, False) for r in data.view(0, 0)[0]]
    hot, cold = Betting("theoretical", 18), F.ColdStartBetting("theoretical", 18)
    hot.fit(training, data.context())
    cold.fit(training, data.context())
    for m in MACHINES:
        assert hot.calibrations[m].states is not None and cold.calibrations[m].states is None
        assert np.array_equal(hot.calibrations[m].thresholds, cold.calibrations[m].thresholds)
        assert cold.calibrations[m].calibration_rate.shape == (4,)


def test_the_clock_alarm_and_the_choice_of_the_delay(world):
    e = D.entry_of(NEW, NEW, "K36")
    data = BenchData(e, world["folder"])
    r = data.recording((0, "tiago_f0_r1")).judged
    A = F.clock_alarms(r, [0, 5, 10_000])
    assert A[0, 0] and A[1, 5] and not A[2].any() and A.sum() == 2
    recs = [data.recording(k).judged for k in data.doc["recordings"]]
    d, info = F.choose_delay(recs, np.arange(120))
    rate = info["curve"]
    assert info["caught_right"] == rate[1].max()
    best = np.flatnonzero(rate[1] == rate[1].max())
    assert rate[3][d] == rate[3][best].min()
    clocks = F.judge_clocks(data)
    assert clocks["clock_delay"] == d and len(clocks["oracle_delays"]) == FOLDS


def test_the_road_on_a_development_fold_gives_the_development_judgement(world):
    e = D.entry_of(NEW, NEW, "K36")
    data = BenchData(e, world["folder"])
    bet, _ = F.judge_entry(data, F.COLD_BETTING, 18)
    fix, _ = F.judge_entry(data, D.FIXED, 18)
    clocks = F.judge_clocks(data)
    cells = [f"{c}_{p}" for p in ("p1over6", "p1", "p6") for c in ("episodes", "alarm_rows")]
    for k in range(FOLDS):
        judged = data.view(0, k)[1]
        road = dict(recordings={r.run: data.doc["recordings"][r.key] for r in judged})
        o = F.judge_road(data, road, clocks["clock_delay"], None, 18, calibration_fold=k)
        for name, dev in ((F.COLD_BETTING, bet), (D.FIXED, fix), (F.ONSET_CLOCK, clocks["tables"][F.ONSET_CLOCK][0])):
            a = dev[dev.fold == k].set_index(["repetition", "run"]).sort_index()[cells]
            b = o[name][0].set_index(["repetition", "run"]).sort_index()[cells]
            pd.testing.assert_frame_equal(a, b, check_dtype=False)


def test_the_lead_share_of_a_perfect_line():
    rows = []
    for i, m in enumerate(["tiago_pro"] * 4):
        for s in range(2):
            rows.append(dict(repetition=s, run=f"r{i}", machine=m, event=True, run_type="saturate_mem", caught_p1=True,
                             lead_p1=100.0 + 2.0 * (600 + 100 * i), t_near_death=1000.0 + 600 + 100 * i, start_s=1000.0))
    P, Q = F.lead_share(pd.DataFrame(rows))
    q = Q[(Q.machine == "tiago_pro") & (Q.resource == "mem")].iloc[0]
    assert q.r2_lead_on_duration == pytest.approx(1.0) and q.slope_lead_on_duration == pytest.approx(2.0)
    assert len(P) == 4 and Q.iloc[-1].machine == "all"


def test_the_chance_of_a_saturation(world):
    e = D.entry_of(NEW, NEW, "K36")
    data = BenchData(e, world["folder"])
    r = data.recording((0, "tiago_f0_r1")).judged
    assert F.chance_value(r, 0.0) == 0.0
    x = F.chance_value(r, 1.0)
    assert 0.0 < x < 1.0
    assert F.chance_value(data.recording((0, "tiago_f0_r0")).judged, 5.0) == 0.0
