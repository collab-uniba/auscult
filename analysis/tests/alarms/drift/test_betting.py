"""The betting of the Slow Drift on synthetic recordings, against values computed by the code that produced the numbers
of the work: the calibration (theoretical and calibrated thresholds, saved states, calibration rate, insufficient
history), the triggers of judged recordings for the four seeds, the method on the bench protocol, and the file of a
calibration. The constants must agree with configs/alarms/drift_betting.yaml."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from ros2_anomaly.alarms import betting as B
from ros2_anomaly.alarms.bench import CleanRecording, Context
from ros2_anomaly.reproduce import drift as D

DATA = Path(__file__).resolve().parent / "data"
CONFIG = Path(__file__).resolve().parents[3] / "configs" / "alarms" / "drift_betting.yaml"
DOC = json.loads((DATA / "betting_synthetic.json").read_text())
MACHINES = ("tiago", "tiago_pro", "simulation")


def scores(x):
    return np.array([np.nan if v is None else v for v in x], float)


def finite_list(x):
    return [None if not np.isfinite(v) else float(v) for v in np.asarray(x, float)]


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a, np.float64)).tobytes()).hexdigest()


def triggers(A):
    A = np.asarray(A, bool)
    return [np.flatnonzero(A[:, j]).tolist() for j in range(A.shape[1])]


def training_of(machine):
    return [(r["boot"], scores(r["scores"])) for r in DOC["training"] if r["machine"] == machine]


def test_constants_agree_with_the_frozen_choices():
    c = yaml.safe_load(CONFIG.read_text())["betting"]
    assert B.KAPPAS.tolist() == c["kappas"]
    g = c["threshold_grid"]
    assert np.array_equal(B.THRESHOLD_GRID, np.geomspace(g["start"], g["stop"], g["points"]))
    assert (B.MIN_REFERENCE_WINDOWS, B.MIN_OTHER_BOOTS, B.SAVE_EVERY, B.FLOW_SEED) == (
        c["min_reference_windows"], c["min_other_boots"], c["save_every"], c["flow_seed"])
    assert B.FLOW_MACHINE_SEEDS == c["flow_machine_seeds"]
    assert B.JUDGEMENT_SEEDS == tuple(c["seeds"])
    assert B.DEFAULT_PHASES == c["default_phases"]
    assert D.PHASES == c["phases"]


def test_the_frozen_seeds_of_the_stream_do_not_change():
    assert B.FLOW_SEED == 20261126
    assert B.FLOW_MACHINE_SEEDS == {"tiago": 80164162, "tiago_pro": 1807013631, "simulation": 785039888}
    orders = {m: np.random.default_rng([B.FLOW_SEED, B.FLOW_MACHINE_SEEDS[m]]).permutation(10).tolist() for m in MACHINES}
    assert orders == {"tiago": [1, 5, 2, 7, 3, 6, 8, 0, 9, 4], "tiago_pro": [7, 9, 8, 4, 2, 0, 3, 5, 6, 1],
                      "simulation": [8, 7, 1, 6, 0, 3, 9, 2, 4, 5]}


def test_theoretical_thresholds_are_360_over_rate_and_phases():
    assert B.theoretical_thresholds([1 / 6, 1 / 3, 1.0, 6.0], 18).tolist() == [120.0, 60.0, 20.0, 360.0 / 108.0]


@pytest.mark.parametrize("phases", [5, 18])
def test_calibration_and_triggers_of_the_theoretical_threshold(phases, reference):
    exp = DOC["expected"][f"module_theoretical_L{phases}"]
    cal = {}
    for m in MACHINES:
        c = B.calibrate_machine(training_of(m), m, phases, "theoretical")
        e = exp["calibration"][m]
        rate = c.calibration_rate if c.calibration_rate is not None else np.zeros(4)
        # bit for bit on the reference machine, within the tolerance elsewhere (tests/conftest.py, `reference`)
        reference.values(f"theoretical_L{phases}_{m}_thresholds", finite_list(c.thresholds), e["thresholds"])
        reference.values(f"theoretical_L{phases}_{m}_calibration_rate", finite_list(rate), e["calibration_rate"])
        assert (c.hours, c.boots, c.recordings) == (e["hours"], e["boots"], e["recordings"])
        assert len(c.clean_scores) == e["reference_windows"]
        assert sha(c.clean_scores) == e["reference_sha256"]
        assert (None if c.states is None else len(c.states)) == e["states"]
        if c.states is None:
            assert e["states_sha256"] is None
        else:
            reference.arrays(f"betting_theoretical_L{phases}_{m}_states", [np.asarray(c.states, np.float64)],
                             lambda a: sha(a[0]), e["states_sha256"])
        assert bool(c.note) == e["insufficient_history"]
        cal[m] = c
    got = [[triggers(B.apply_calibration(scores(r["scores"]), cal[r["machine"]], seed)) for seed in B.JUDGEMENT_SEEDS]
           for r in DOC["judged"]]
    assert got == exp["triggers"]


@pytest.mark.parametrize("kind", ["theoretical", "calibrated"])
def test_the_method_on_the_bench_protocol(kind, reference):
    exp = DOC["expected"][f"class_{kind}_L5"]
    training = [CleanRecording(machine=r["machine"], boot=r["boot"], fold=0, long_clean=False, scores=scores(r["scores"]))
                for r in DOC["training"]]
    ctx = Context(entry="x", fault_class="slow_drift", rule="K36", reference="P0")
    methods = {}
    for seed in B.JUDGEMENT_SEEDS:
        m = B.Betting(threshold_kind=kind, phases=5, seed=seed)
        m.fit(training, ctx)
        methods[seed] = m
    assert methods[0].alarm_kind == "trigger"
    for mach in MACHINES:
        e = exp["calibration"][mach]
        c = methods[0].calibrations[mach]
        reference.values(f"class_{kind}_{mach}_thresholds", finite_list(c.thresholds), e["thresholds"])
        assert (None if c.states is None else len(c.states)) == e["states"]
        if c.states is None:
            assert e["states_sha256"] is None
        else:
            reference.arrays(f"betting_class_{kind}_L5_{mach}_states", [np.asarray(c.states, np.float64)],
                             lambda a: sha(a[0]), e["states_sha256"])
        d = dict(methods[0].diagnosis[mach])
        d.pop("machine")
        insufficient = "note" in d
        d.pop("note", None)
        d = {k: (finite_list(v) if isinstance(v, list) else v) for k, v in d.items()}
        reference.values(f"class_{kind}_{mach}_diagnosis", dict(d, insufficient_history=insufficient), e["diagnosis"])
    got = []
    for r in DOC["judged"]:
        per_seed = []
        for seed in B.JUDGEMENT_SEEDS:
            st = methods[seed].new_recording({"machine": r["machine"], "node_names": None})
            per_seed.append(triggers(np.array([st.window(x, None) for x in scores(r["scores"]).tolist()], bool)))
        got.append(per_seed)
    assert got == exp["triggers"]


@pytest.mark.parametrize("rule", ["K36", "CU"])
def test_the_fixed_thresholds_with_their_calibration_rate(rule, reference):
    exp = DOC["expected"][f"fixed_thresholds_{rule}"]
    training = [CleanRecording(machine=r["machine"], boot=r["boot"], fold=0, long_clean=False, scores=scores(r["scores"]))
                for r in DOC["training"]]
    m = D.FixedThresholdsWithRate(rule=rule)
    m.fit(training, Context(entry="x", fault_class="slow_drift", rule="K36", reference="P0"))
    assert m.alarm_kind == exp["alarm_kind"]
    for mach, e in exp["calibration"].items():
        d = m.diagnosis[mach]
        reference.values(f"fixed_{rule}_{mach}_thresholds", finite_list(d["thresholds"]), e["thresholds"])
        reference.values(f"fixed_{rule}_{mach}_calibration_rate", finite_list(d["calibration_rate"]), e["calibration_rate"])
        assert (d["k"], d["calibration_hours"]) == (e["k"], e["hours"])
    got = []
    for r in DOC["judged"]:
        st = m.new_recording({"machine": r["machine"]})
        got.append(triggers(np.array([st.window(x, None) for x in scores(r["scores"]).tolist()], bool)))
    assert got == exp["alarms"]


def test_a_machine_without_training_never_triggers():
    rec = B.BettingRecording(B.empty_calibration("tiago", 18))
    assert not any(rec.window(x).any() for x in np.linspace(0, 50, 200))


def test_the_file_of_a_calibration_reads_back_the_same(tmp_path):
    cal = {m: B.calibrate_machine(training_of(m), m, 5, "theoretical") for m in MACHINES}
    f = tmp_path / "calibration.npz"
    B.save_calibration(cal, f, extra=dict(entry="x"))
    again, meta = B.load_calibration(f)
    assert meta["format"] == B.CALIBRATION_FORMAT and meta["extra"] == dict(entry="x")
    for m, c in cal.items():
        d = again[m]
        assert np.array_equal(d.clean_scores, c.clean_scores) and np.array_equal(d.thresholds, c.thresholds)
        assert (d.states is None) == (c.states is None)
        if c.states is not None:
            assert np.array_equal(d.states, c.states)
            assert np.array_equal(d.calibration_rate, c.calibration_rate)
        s = scores(DOC["judged"][0]["scores"])
        for seed in B.JUDGEMENT_SEEDS:
            assert np.array_equal(B.apply_calibration(s, d, seed), B.apply_calibration(s, c, seed))
    with np.load(f, allow_pickle=False) as z:
        assert "parameters" in z.files


def test_an_unknown_threshold_kind_stops():
    with pytest.raises(ValueError):
        B.Betting(threshold_kind="tuned")
    with pytest.raises(ValueError):
        B.calibrate_machine(training_of("tiago"), "tiago", 5, "tuned")
