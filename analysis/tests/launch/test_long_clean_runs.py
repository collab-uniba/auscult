"""Long clean runs in the launch meter, synthetic data only: no real boot, no real score."""
import numpy as np
import pytest

from ros2_anomaly.evaluation import event_metrics
from ros2_anomaly.orchestration.launch import meter
from tests.launch import synthetic_launch as S

INFO_P0 = dict(S.INFO, protocol="P0", holdout=True, file="x")


def _long_clean(name, n=360, n_pre=100, s=None):
    w = np.arange(n)
    p = dict(run=np.array([name] * n), role=np.array(["judged"] * n), window_id=w,
             score=np.zeros(n) if s is None else np.asarray(s, float))
    mr = {"anomaly_type": "none", "long_clean": True, "sham": False, "start_seconds": None,
          "end_seconds": None, "n_pre_windows": n_pre}
    return p, mr


def _segs(parts_man, fold, info=INFO_P0):
    parts, man = zip(*parts_man)
    man = {k: v for (p, _), v in zip(parts_man, man) for k in [p["run"][0]]}
    segs = meter.launch_segments(S.merge(list(parts)), info, man)
    return [dict(r, boot=r["run"], machine="simulation", fold=fold, t_near_death=np.nan, release=np.nan) for r in segs]


def test_event_metrics_intact():
    assert meter.check_event_metrics() == meter.EVENT_METRICS_MD5


def test_long_clean_segment_all_clean_after_the_reference():
    p, mr = _long_clean("block901__long_clean", n=360, n_pre=100)
    with pytest.raises((TypeError, ValueError)):          # event_metrics.segments alone cannot handle it
        event_metrics.segments(S.merge([p]), INFO_P0, {"block901__long_clean": mr})
    (r,) = _segs([(p, mr)], 0)
    assert r["long_clean"] and len(r["s"]) == 360 - 60      # ceil(0.6 x 100) = 60 reference windows
    assert r["t0"].min() == 600.0
    assert r["clean"].all() and not r["fault"].any() and not r["tail"].any()
    assert np.isnan(r["a"]) and np.isnan(r["b"]) and r["fault_class"] is None


def test_calibration_and_judgement():
    """Fold 0 judged: one real run (fault at 50) and one long clean run with two peaks of 1000; folds 1-4 of
    calibration: real runs with clean data < 1 and one long clean run with a peak of 5 (it must enter the
    threshold)."""
    rng = np.random.default_rng(3)
    segs = []
    for f in range(5):
        p, mr = S.synthetic_run(f"block91{f}__run_01", "callback_slowdown", 360, 2400.0, 3000.0,
                                rng.uniform(0, 1, 360), 50.0)
        sp = rng.uniform(0, 1, 360)
        if f == 0:
            sp[[200, 300]] = 1000.0
        if f == 1:
            sp[250] = 5.0
        pl, mpl = _long_clean(f"block92{f}__long_clean", s=sp)
        segs += _segs([(p, mr), (pl, mpl)], f, info=dict(S.INFO, file="x"))
    so = meter.Source("x", segs, fitted_on_run=True)
    sch = [s for s in meter.schemes(5) if s[0] == "outer" and s[1] == 0][0]
    cal = [r for r in segs if r["fold"] in sch[4]]
    ca = meter.calibrate_fold(cal, "S", 0.1)                         # 0.1 x ~6 hours: no false alarm admitted
    real = [r for r in cal if not r.get("long_clean")]
    assert meter.calibrate_fold(real, "S", 0.1)["theta"] < 1.0        # without the long clean run the threshold does not see the 5
    assert ca["duration"] == pytest.approx(np.median([r["b"] - r["a"] for r in real])) == 600.0
    assert ca["theta"] >= 5.0                                  # the peak of the long clean run of calibration counts
    cal_hours = sum(r["clean"].sum() * 10 for r in cal) / 3600
    assert ca["ore"] == pytest.approx(cal_hours)
    assert ca["ore"] > sum(r["clean"].sum() * 10 for r in real) / 3600
    g, rows, t = meter.judge_scheme([so], "simulation", sch, "S", 1 / 6, with_vus=True)
    assert [r["run"] for r in rows] == ["block910__run_01"]   # no row for the long clean run
    assert rows[0]["catch"] and g["n_run"] == 1 and g["n_long_cleans"] == 1
    assert g["ep_long_cleans"] == 2 and g["ep"] >= 2          # the two peaks are false alarms
    assert g["long_cleans_hours"] == pytest.approx(360 * 10 / 3600)   # synthetic P1: nothing in sample
    assert g["stretches"] == 1 and g["shams"] <= 1                 # the sham only on the real run
    assert t["run"] == [("block910__run_01", "judged")]     # attribution: real runs only
    assert np.isfinite(g["sham_duration_s"])


def test_fold_of_long_clean_runs_only():
    segs = []
    for f in range(5):
        pl, mpl = _long_clean(f"block93{f}__long_clean")
        segs += _segs([(pl, mpl)], f, info=dict(S.INFO, file="x"))
    so = meter.Source("x", segs, fitted_on_run=True)
    sch = [s for s in meter.schemes(5) if s[0] == "outer" and s[1] == 0][0]
    g, rows, t = meter.judge_scheme([so], "simulation", sch, "S", 1, with_vus=True)
    assert rows == [] and g["n_run"] == 0 and g["n_long_cleans"] == 1 and g["shams"] == 0
    assert np.isnan(g["sham_duration_s"]) and np.isnan(g["sham_catch"])


def test_bench_labels_zero_and_calibration_pool_only():
    B = pytest.importorskip("ros2_anomaly.bench.measurement_bench")
    a, b = B._start_end({"long_clean": True, "start_seconds": None, "end_seconds": None})
    assert a == b == float("inf")
    assert B._start_end({"start_seconds": 1, "end_seconds": 2}) == (1.0, 2.0)

    # the fields of the bench Run (nome, ruolo, z, a, b, rilascio) keep their names: the runs are pickled
    R = type("R", (), dict(name="block94__long_clean", role="calibration_pool", z=np.zeros((50, 3)), a=a, b=b,
                           release=float("nan")))
    assert (B.labels(R) == 0).all()
    R.role = "judged"
    with pytest.raises(SystemExit):
        B.labels(R)
