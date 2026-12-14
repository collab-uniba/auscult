"""The betting for every candidate of the Slow Drift, its bounds and its held-out side, on a small synthetic bench file:
three machines, four boots each, five folds, clean recordings and saturations with a rising score, one repetition."""
import json

import numpy as np
import pandas as pd
import pytest

from ros2_anomaly.alarms.bench import FOLDS, BenchData
from ros2_anomaly.alarms.betting import Engine, KAPPAS
from ros2_anomaly.evaluation.area import MACHINES
from ros2_anomaly.evaluation.operating_points import NOMINAL_RATES
from ros2_anomaly.reproduce import drift as D
from ros2_anomaly.reproduce import drift_betting as B


WINDOW = 10.0


def recording(rng, run, machine, fold, boot, saturation: bool, n: int = 90, start: int = 30, launch_start: int = 30):
    w = np.arange(launch_start, launch_start + n)
    t0, t1 = w * WINDOW, (w + 1) * WINDOW
    s = rng.gamma(2.0, 1.0, n)
    a = b = tq = np.inf
    if saturation:
        a = float((launch_start + start) * WINDOW + 3.0)
        tq = b = float(a + 40 * WINDOW)
        rise = (t1 > a)
        s = s + np.where(rise, 0.4 * np.maximum(0, (t1 - a) / WINDOW), 0.0)
    cover = np.clip(np.minimum(t1, b) - np.maximum(t0, a), 0, None) / (t1 - t0) if saturation else np.zeros(n)
    clean = (cover == 0) & (t1 <= a) if saturation else np.ones(n, bool)
    fault = cover >= 0.5
    return dict(run=run, role="judged", machine=machine, fold=fold, boot=boot, fault_class="slow_drift" if saturation else None,
                run_type="saturate_cpu" if saturation else "none", long_clean=not saturation, start_s=a, end_s=b,
                near_death_s=tq, stride=1, window=w.astype(np.int32), t0=t0, t1=t1, score_raw=s, score_rebased=s.copy(),
                rebased=False, clean=clean, fault=fault, attribution="not_attributed", nodes=None, node_scores=None,
                node_scores_rebased=None, culprit_columns=None, rank_raw=None, rank_rebased=None,
                saturation_right=(t1 > a) if saturation else None, arm="new_models", change_window=None)


def bench(seed: int = 7, configuration: str = "synthetic_time_to_exhaustion") -> dict:
    rng = np.random.default_rng(seed)
    recs = {}
    for m in MACHINES:
        for fold in range(FOLDS):
            for j in range(2):
                boot = f"{m}_boot_{(fold + j) % 4}"
                run = f"{m}_f{fold}_r{j}"
                recs[(0, run)] = recording(rng, run, m, fold, boot, saturation=(j == 1))
    views = {}
    for k in range(FOLDS):
        views[(0, k)] = dict(judged=[key for key, d in recs.items() if d["fold"] == k],
                             training=[key for key, d in recs.items() if d["fold"] != k])
    return dict(configuration=configuration, reference="P0", repetitions=[0], machines=list(MACHINES),
                meta=dict(attribution="not_attributed", arm="new_models"), supervised=False, score_files={}, recordings=recs,
                views=views, regime_changes={}, closed_runs_in_files=0, admitted_runs=len(recs))


def write(folder, doc, key):
    import pickle
    (folder / "scores").mkdir(parents=True, exist_ok=True)
    with open(folder / "scores" / f"{key}.pkl", "wb") as h:
        pickle.dump(doc, h, protocol=4)
    boots = sorted({d["boot"] for d in doc["recordings"].values()})
    (folder / "boots.json").write_text(json.dumps({b: b for b in boots}))


CONF = "synthetic_time_to_exhaustion"


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    f = tmp_path_factory.mktemp("bench")
    write(f, bench(), D.entry_of(CONF, CONF, "K36").key)
    return f


def entry(rule="K36"):
    return D.entry_of(CONF, CONF, rule)


def test_the_bound_under_h0():
    assert B.h0_bound(1.0, 18) == pytest.approx(360.0 / (18 * (20.0 - 1.0)))
    assert B.h0_bound(1.0, 1) == pytest.approx(360.0 / 359.0)
    assert B.h0_bound(400.0, 1) == np.inf


def test_the_frozen_seeds_of_the_bootstrap_do_not_change():
    assert B.GROUP_SEEDS == {("tiago",): 157, ("tiago_pro",): 337, ("simulation",): 329, ("tiago", "tiago_pro", "simulation"): 823}
    assert B.POINT_SEEDS == {"p1over6": 447, "p1over3": 444, "p1": 161, "p6": 166}
    assert (B.BOOTSTRAP_DRAWS, B.BOOTSTRAP_SEED) == (10000, 20261128)


def test_the_rate_with_its_interval(folder):
    R = D.judge_model(entry(), folder, D.BETTING, 18).per_recording.drop(columns="procedure")
    d = B.rate_with_interval(R, "p6")
    hours = R.groupby("run").clean_hours.first().sum()
    ep = R.groupby("run").episodes_p6.mean().sum()
    assert d["hours"] == pytest.approx(hours) and d["episodes"] == pytest.approx(ep)
    assert d["rate"] == pytest.approx(ep / hours)
    assert d["low"] <= d["rate"] <= d["high"] or d["episodes"] == 0
    assert d["boots"] == 12 and d["recordings"] == 30
    again = B.rate_with_interval(R, "p6")
    assert again == d
    T = B.rate_table(R, "betting", 18)
    assert len(T) == 16 and set(T.machine) == {"tiago", "tiago_pro", "simulation", "all"}


def test_the_theoretical_bound_table(folder):
    cal = D.calibrate_on_all_development(BenchData(entry(), folder), 18)
    T = B.theoretical_bound_table(cal)
    assert len(T) == 12
    x = T[(T.machine == "tiago") & (T.point == "p1")].iloc[0]
    assert x.threshold == pytest.approx(20.0) and x.min_arl_windows == pytest.approx(18 * 19.0)
    assert x.start_term_mean == pytest.approx(x.A0_mean / 19.0)


def test_starting_states_and_the_start_term(folder):
    S = B.starting_states(entry(), folder)
    assert len(S) == 6 * 5 * 4 and set(S.seed) == {0, 1, 2, 3}
    cal = D.calibrate_on_all_development(BenchData(entry(), folder), 18)
    R = D.judge_model(entry(), folder, D.BETTING, 18).per_recording.drop(columns="procedure")
    LP = B.start_term_table(S, B.theoretical_bound_table(cal), B.rate_table(R, "betting", 18))
    x = LP[(LP.machine == "all") & (LP.point == "p1")].iloc[0]
    assert x.bound_with_start_per_hour == pytest.approx(x.bound_long_per_hour + x.start_term_per_hour)


def test_the_statistic_without_the_restart_is_the_mean_capital():
    rng = np.random.default_rng(3)
    clean = [(f"b{i}", rng.gamma(2.0, 1.0, 60)) for i in range(4)]
    from ros2_anomaly.alarms.bench import CleanRecording
    training = [CleanRecording(machine="tiago", boot=b, fold=0, long_clean=True, scores=s, node_scores=None, node_names=None)
                for b, s in clean]
    cal = B.no_restart_calibrations(training, ["tiago"], 18)["tiago"]
    assert np.isinf(cal.thresholds).all() and cal.states is not None
    s = rng.gamma(2.0, 1.0, 40)
    x = B.betting_statistic(cal, 0, s)
    # by hand: the same start and the same bets, never a trigger
    import struct
    import zlib
    st = cal.states[zlib.crc32(struct.pack("<dq", float(s[0]), 0)) % len(cal.states)]
    e = Engine(cal.thresholds, 18, st)
    n = len(cal.clean_scores)
    for i, v in enumerate(s):
        p = (1.0 + n - np.searchsorted(cal.clean_scores, v, side="left")) / (n + 1.0)
        assert not e.step(KAPPAS * p ** (KAPPAS - 1.0)).any()
        assert x[i] == np.log(e.statistic()[0])


def test_the_objects_of_a_recording():
    d = dict(window=np.arange(30, 120), stride=1, t1=(np.arange(30, 120) + 1) * 10.0, long_clean=False, run_type="saturate_mem",
             start_s=603.0, near_death_s=1500.0, clean=(np.arange(30, 120) + 1) * 10.0 <= 603.0)
    st = np.arange(90, dtype=float)
    o = B.objects_of_recording(d, st)
    # the saturation: the last 12 windows that end after the fault start and 600 s before the near death (60 to 89)
    assert o[0] == (1, 59.0)
    negatives = [v for e, v in o if e == 0]
    assert len(negatives) == int(d["clean"].sum()) // 12
    assert negatives[0] == 11.0


def test_measures_at_k_of_the_betting(folder):
    j = D.judge_model(entry(), folder, D.BETTING, 18).per_recording
    og = B.unit_objects(entry(), folder, j, True, 18)
    assert set(og.repetition) == {0, 1, 2, 3}
    m = B.unit_measures(og)
    assert m["machines"] == 3 and m["positives"] == 15 * 4
    assert m["valid_folds"] >= 1 and np.isfinite(m["auf1_fold_mean"])


def test_the_betting_models_fall_back_to_the_launch_setting(folder):
    s = pd.DataFrame([dict(model_id="a", role="candidate", without_names=False, configuration=CONF, rule="K36", area=0.2),
                      dict(model_id="b", role="candidate", without_names=False, configuration="missing", rule="S", area=0.5),
                      dict(model_id="c", role="candidate", without_names=False, configuration=CONF, rule="G", area=0.9)])
    T = B.betting_models(s, {"b": f"{CONF}|CU"}, folder)
    assert list(T.model_id) == ["b", "a"]
    assert list(T.setting) == [B.LAUNCH_SETTING, B.CHOSEN] and T.iloc[0].rule == "CU" and (T.phases == 18).all()


def test_the_held_out_road_on_a_development_fold_gives_the_development_judgement(folder):
    e = entry("CU")
    data = BenchData(e, folder)
    dev_bet = D.judge_model(e, folder, D.BETTING, 18).per_recording
    dev_fix = D.judge_model(e, folder, D.FIXED, 18).per_recording
    cells = [f"{c}_{p}" for p in ("p1over6", "p1", "p6") for c in ("episodes", "alarm_rows")]
    for k in range(FOLDS):
        o = B.held_out_betting(e, folder, B.road_from_development_fold(data, k), None, 18, calibration_fold=k)
        R = o["per_recording"]
        for proc, dev in ((D.BETTING, dev_bet), (D.FIXED, dev_fix)):
            a = dev[dev.fold == k].set_index(["repetition", "run"]).sort_index()[cells]
            b = R[R.procedure == proc].set_index(["repetition", "run"]).sort_index()[cells]
            pd.testing.assert_frame_equal(a, b, check_dtype=False)
        assert len(o["statistic"]) == 6 * 4


def test_development_rows_and_the_numbers_of_the_paper():
    L = pd.DataFrame([dict(place=1, model="a", rule="betting", area=0.824, area_tiago=0.66, area_tiago_pro=0.96, area_simulation=0.92,
                           caught_p1=23.25, faults=29.0, false_alarms_per_hour_p1=0.1826),
                      dict(place="without names", model="b", rule="3 of 6", area=0.305, area_tiago=0.2, area_tiago_pro=0.3,
                           area_simulation=0.62, caught_p1=15.75, faults=29.0, false_alarms_per_hour_p1=2.68)])
    names = pd.DataFrame([dict(model="a", paper_name="Time to exhaustion", config="x_y", fitted_on="run", without_names=False),
                          dict(model="b", paper_name="Masked autoencoder", config="two-phase", fitted_on="labels", without_names=True)])
    bm = pd.DataFrame([dict(model="a", auf1_fold_mean=0.86, auf1_fold_sd=0.11, aup_fold_mean=0.87, aup_fold_sd=0.09, aur_fold_mean=-0.1,
                            aur_fold_sd=0.2)])
    fm = pd.DataFrame([dict(model="b", auf1_fold_mean=35.0, auf1_fold_sd=32.0, aup_fold_mean=45.0, aup_fold_sd=29.0, aur_fold_mean=14.0,
                            aur_fold_sd=43.0)])
    rows = B.development_rows(L, names, bm, fm)
    assert rows[0] == ("\\cldrift & Time to exhaustion & x\\_y & \\fitrun & 23.25/29 & 0.18 & 82 & 66 / 96 / 92 & 86 $\\pm$ 11 & "
                       "87 $\\pm$ 9 & 0$^{\\ast}$ \\\\")
    assert rows[1].startswith(" & Masked autoencoder\\,\\mdnamefree & two-phase & \\fitlabels & 15.75/29 & 2.68 & 30 &")
    n = B.shortlist_numbers_for_the_paper(L, dict(candidates_area_zero=55, candidates_above_best_row=6, candidates_best_with_betting=14,
                                                 candidates=113))
    assert n == dict(DriftOne="82", DriftThree="30", NumDriftZero="55", NumDriftAboveRows="6", NumDriftBetBest="14", NumDriftCand="113")


def test_the_nominal_rates_are_the_four_points():
    assert list(NOMINAL_RATES) == pytest.approx([1 / 6, 1 / 3, 1.0, 6.0])


def test_judge_model_fits_the_methods_the_factory_gives(folder):
    seen = []

    def fixed_for_every_seed(procedure, phases, seed):
        seen.append((procedure, phases, seed))
        return D.make_method(D.FIXED)

    default = D.judge_model(entry(), folder, D.BETTING, 18).per_recording
    other = D.judge_model(entry(), folder, D.BETTING, 18, method_factory=fixed_for_every_seed).per_recording
    assert {s for _, _, s in seen} == set(D.procedure_seeds(D.BETTING)) and {p for p, _, _ in seen} == {D.BETTING}
    assert list(other.columns) == list(default.columns) and not other.equals(default)
