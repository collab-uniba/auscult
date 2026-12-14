"""Tests of meter.py, on synthetic data only: no real boot, no real score.

The errors that the meter writes into its tables (error column, reasons of the discarded runs) are checked on
their text, so the assertions change with the messages.
"""
import json

import numpy as np
import pytest

from ros2_anomaly.evaluation import attribution as ATT
from ros2_anomaly.evaluation import event_metrics
from ros2_anomaly.orchestration.launch import meter
from tests.launch import synthetic_launch as S


def _segs(names_types_scores, machine="simulation", fold=0, a=2400.0, b=3000.0, n=360):
    """Segments labelled by hand (machine, fold) via event_metrics.segments."""
    parts, man = [], {}
    for name, fault_type, clean, g in names_types_scores:
        p, mr = S.synthetic_run(name, fault_type, n, a, b, clean, g)
        parts.append(p)
        man[name] = mr
    segs = event_metrics.segments(S.merge(parts), dict(S.INFO, file="x"), man)
    return [dict(r, boot=r["run"], machine=machine, fold=fold, t_near_death=np.nan) for r in segs]


def test_event_metrics_unchanged_and_functions_identical():
    assert meter.check_event_metrics() == meter.EVENT_METRICS_MD5
    for name in ("alarms", "onsets", "calibrate", "false_alarms_per_hour", "judge", "sham_catch"):
        assert getattr(meter, name) is getattr(event_metrics, name)
    assert [meter.point_label(p) for p in meter.OPERATING_POINTS] == ["p1over6", "p1over3", "p1", "p6"]


def test_threshold_does_not_see_the_judged_fold():
    """Fold 0 has three peaks of 1000 in the clean data and faults at 50; the other folds have clean data < 1. If
    the threshold saw fold 0, at 1/3 it would rise above 1000 and the faults of fold 0 would not be caught."""
    rng = np.random.default_rng(1)
    segs = []
    for f in range(5):
        rows = []
        for i in range(2):
            clean = rng.uniform(0, 1, 360)
            if f == 0:
                clean[[100, 150, 200]] = 1000.0      # three episodes per run: 6 in 6.7 hours, beyond 1/3
            rows.append((f"block9{f}{i}__run_01", "callback_slowdown", clean, 50.0))
        segs += _segs(rows, fold=f)
    so = meter.Source("x", segs, fitted_on_run=True)
    sch = [s for s in meter.schemes(5) if s[0] == "outer" and s[1] == 0][0]
    g, rows, cal = meter.judge_scheme([so], "simulation", sch, "S", 1 / 3, with_vus=False)
    assert cal["theta"] < 1.0
    assert all(r["catch"] for r in rows) and len(rows) == 2
    assert g["ep"] == 6 and g["false_alarms"] > 0           # the peak of fold 0 is a false alarm, judged honestly
    # counter-proof: the same calibration with fold 0 inside changes the result
    leak = meter.calibrate_fold(segs, "S", 1 / 3)
    assert leak["theta"] >= 1000.0
    assert not any(event_metrics.judge(r, "S", leak["theta"], leak["k"])[0] for r in segs if r["fold"] == 0)
    # inner loop: outer 0, inner 1, calibration on 2, 3, 4 only
    sch_i = [s for s in meter.schemes(5) if s[0] == "inner" and s[1] == 0 and s[2] == 1][0]
    assert sch_i[4] == (2, 3, 4)
    gi, ri, cal_i = meter.judge_scheme([so], "simulation", sch_i, "S", 1 / 3, with_vus=False)
    assert cal_i["theta"] < 1.0 and {r["fold"] for r in ri} == {1} and gi["n_run"] == 2


def test_point_one_sixth_zero_false_alarms_on_three_and_a_half_hours():
    rng = np.random.default_rng(2)
    # six runs with 35 minutes of clean data each: 3.5 hours
    cal = _segs([(f"block95{i}__run_01", "callback_slowdown", rng.uniform(0, 1, 360), 5.0) for i in range(6)],
                a=2100.0, b=2700.0)
    hours = sum(r["clean"].sum() for r in cal) * 10 / 3600
    assert 3.4 < hours < 3.6
    for rule in event_metrics.RULES:
        t6 = meter.calibrate_fold(cal, rule, 1 / 6)
        assert event_metrics.false_alarms_per_hour(cal, rule, t6["theta"], t6["k"]) == 0.0, rule
        t3 = meter.calibrate_fold(cal, rule, 1 / 3)
        assert event_metrics.false_alarms_per_hour(cal, rule, t3["theta"], t3["k"]) * hours <= 1 + 1e-9, rule
    mx = max(r["s"][r["clean"]].max() for r in cal)
    assert meter.calibrate_fold(cal, "S", 1 / 6)["theta"] >= mx


def test_persistence_identical_to_event_metrics_and_to_E12():
    """With one boot per fold the fold meter is E12 (s_E12_single_meter.evaluate_one), row by row."""
    rng = np.random.default_rng(3)
    segs = []
    for f in range(5):
        fault_type = ("callback_slowdown", "corr_broken_link")[f % 2]
        segs += _segs([(f"block96{f}__run_01", fault_type, rng.gamma(2, 1, 360), rng.gamma(2, 1, 360) + 1.5)],
                      fold=f)
    so = meter.Source("x", segs, fitted_on_run=True)
    for rule in event_metrics.RULES:
        for point_value in meter.OPERATING_POINTS:
            catches = chance = ep = shams = 0.0
            for e in range(5):
                sch = [s for s in meter.schemes(5, False) if s[1] == e][0]
                g, rows, _ = meter.judge_scheme([so], "simulation", sch, rule, point_value, with_vus=False)
                catches += sum(r["catch"] for r in rows)
                chance += sum(r["chance"] for r in rows)
                ep += g["ep"]
                shams += g["shams"]
                # and the catch of every run is event_metrics.judge with event_metrics.calibrate on the others
                inside = [r for r in segs if r["fold"] != e and r["clean"].any()]
                k = meter.k_cu(inside)
                th = event_metrics.calibrate(inside, rule, k, point_value)
                for r, x in zip([r for r in segs if r["fold"] == e], rows):
                    p, delay = event_metrics.judge(r, rule, th, k)
                    assert x["catch"] == p and (x["delay_s"] == delay or (np.isnan(delay) and np.isnan(x["delay_s"])))
            # E12, copied from its lines (equal durations: CHOICE 1 changes nothing here)
            e12 = dict(catches=0, chance=0.0, ep=0.0, shams=0)
            duration = float(np.median([r["b"] - r["a"] for r in segs]))
            for a in range(5):
                inside = [r for r in segs if r["boot"] != segs[a]["boot"]]
                v = np.concatenate([r["s"][r["clean"]] for r in inside])
                k = float(np.quantile(np.log1p(np.maximum(v, 0)), event_metrics.QUANTILE_K_CU))
                th = event_metrics.calibrate(inside, rule, k, point_value)
                lam = event_metrics.false_alarms_per_hour(inside, rule, th, k) if np.isfinite(th) else 0.0
                lam = lam if np.isfinite(lam) else 0.0
                r = segs[a]
                if np.isfinite(th):
                    e12["shams"] += round(event_metrics.sham_catch([r], rule, th, k, duration))
                    e12["ep"] += r["clean"][event_metrics.onsets(event_metrics.alarms(r, rule, th, k), rule)].sum()
                p, _ = event_metrics.judge(r, rule, th, k)
                e12["catches"] += p
                e12["chance"] += 1 - np.exp(-lam * (r["b"] - r["a"] + event_metrics.CATCH_TOLERANCE) / 3600.0)
            assert (catches, ep, shams) == (e12["catches"], e12["ep"], e12["shams"]), (rule, point_value)
            assert np.isclose(chance, e12["chance"]), (rule, point_value)


def test_lead_time_A10_on_a_ramp():
    n, a, tq = 360, 600.0, 2400.0
    t1 = (np.arange(n) + 1) * 10.0
    s = np.where(t1 > a, (t1 - a) / 60.0, 0.0)          # minutes since the fault start
    p, mr = S.synthetic_run("block970__run_01", "saturate_cpu", n, a, 3000.0, 0.0, s, tq)
    p["score"] = np.where(t1 > a, s, 0.0)
    r = event_metrics.segments(p, dict(S.INFO, file="x"), {"block970__run_01": mr})[0]
    r = dict(r, t_near_death=tq)
    assert meter.lead_time(r, "S", 10.0, 0.0) == pytest.approx(tq - 1210.0)      # first row above 10: t1 = 1210
    assert meter.lead_time(r, "K36", 10.0, 0.0) == pytest.approx(tq - 1230.0)    # three out of six: two rows later
    assert np.isnan(meter.lead_time(r, "S", 40.0, 0.0))                            # above 40 only after the death
    assert meter.lead_time_chance(r, 1.0, 10) == pytest.approx(1 - np.exp(-(tq - 600.0 - a) / 3600.0))
    # in the complete judgement: calibration on four folds of low clean data, A(5), A(10) and A(15) caught, chance 0
    cal = []
    for f in range(1, 5):
        cal += _segs([(f"block97{f}__run_01", "saturate_cpu", np.full(360, 0.5), 50.0)], fold=f, a=600.0)
    judged = dict(r, boot="x", machine="simulation", fold=0)
    sch = [x for x in meter.schemes(5, False) if x[1] == 0][0]
    _, rows, ca = meter.judge_scheme([meter.Source("x", cal + [judged], fitted_on_run=True)], "simulation", sch, "S", 1 / 3,
                                     with_vus=False)
    lt = rows[0]["lead_s"]
    assert ca["theta"] == pytest.approx(0.5) and lt == pytest.approx(tq - 640.0)   # (640 - 600) / 60 > 0.5
    assert rows[0]["A10"] and rows[0]["A15"] and rows[0]["chance_A10"] == 0.0


def test_vus_pr_secondary():
    segs = _segs([("block980__run_01", "callback_slowdown", 0.1, 9.0)])
    assert meter.vus(segs[0]) == pytest.approx(1.0)
    segs = _segs([("block981__run_01", "callback_slowdown", np.linspace(0, 1, 360), 0.0)])
    assert meter.vus(segs[0]) < 0.5


def test_file_per_fold_and_supervised():
    """Decision D4: the supervised models want nested trainings, otherwise a written error, never a flag."""
    assignment = S.assignment()
    base = S.source(assignment, "good")

    def f_per(folds_trained, name, sup):
        trained = frozenset((m, f) for m in ("simulation", "r238") for f in folds_trained)
        return meter.Source(name, base.segs, trained, sup)

    every = range(5)
    outers = [f_per([f for f in every if f != e], f"f{e}", True) for e in every]
    inners = [f_per([f for f in every if f not in (e, j)], f"f{e}_{j}", True) for e in every for j in every if j != e]
    thirds = [f_per([f for f in every if f not in (e, j, t)], f"f{e}_{j}_{t}", True)
              for e in every for j in every for t in every if len({e, j, t}) == 3]
    sch_e = [s for s in meter.schemes(5) if s[0] == "outer" and s[1] == 2][0]
    sch_i = [s for s in meter.schemes(5) if s[0] == "inner" and s[1] == 2 and s[2] == 4][0]
    _, err = meter.choose_sources(outers, "simulation", sch_e)
    assert "nested" in err                              # calibration without a file that excludes t and e
    sel, err = meter.choose_sources(outers + inners, "simulation", sch_e)
    assert err is None and sel[2].name == "f2" and not any(sel[3].values())
    _, err = meter.choose_sources(outers, "simulation", sch_i)
    assert "nested" in err                              # judgement without a file that excludes e and j
    _, err = meter.choose_sources(outers + inners, "simulation", sch_i)
    assert "calibration" in err                              # inner calibration without a file that excludes t, e, j
    sel, err = meter.choose_sources(outers + inners + thirds, "simulation", sch_i)
    assert err is None and sel[2].name in ("f2_4", "f4_2") and not any(sel[3].values())
    # Unsupervised without inner files: error in the row, never the file that has seen the judged fold
    sel, err = meter.choose_sources([f_per([f for f in every if f != e], f"r{e}", False) for e in every], "simulation", sch_i)
    assert sel is None and "a file that excludes" in err
    # decision D2: without training_folds and without declaration it is an error
    _, err = meter.choose_sources([meter.Source("unknown", base.segs)], "simulation", sch_e)
    assert "adapted on the run" in err


def test_fingerprint_of_the_assignment_in_the_files_per_fold():
    """Decision D3: a file per fold without sha256_assignment, or with another one, is refused."""
    assignment = S.assignment()
    idx, _ = meter.build_index(assignment)
    d, man, run_boot = S.universe(assignment, "good")
    info = dict(S.INFO, training_folds=[0, 1, 2, 3])
    with pytest.raises(SystemExit, match="sha256_assignment"):
        meter.source_from_data("x", d, info, man, run_boot, idx)
    with pytest.raises(SystemExit, match="sha256_assignment"):
        meter.source_from_data("x", d, dict(info, sha256_assignment="0" * 64), man, run_boot, idx)
    so, _ = meter.source_from_data("x", d, dict(info, sha256_assignment=idx.sha), man, run_boot, idx)
    assert so.trained == frozenset((m, f) for m in ("simulation", "r238") for f in range(4))
    with pytest.raises(SystemExit, match="fitted on the run"):
        meter.source_from_data("x", d, S.INFO, man, run_boot, idx)
    # explicit fields: a string made of digits only is not a fold
    with pytest.raises(SystemExit, match="training_folds"):
        meter.source_from_data("x", d, dict(info, training_folds=["3"], sha256_assignment=idx.sha), man,
                               run_boot, idx)


def test_admitted_false_alarms_declared_and_saturation_without_near_death():
    assignment = S.assignment()
    idx, k = meter.build_index(assignment)
    d, man, run_boot = S.universe(assignment, "good")
    sat = sorted(r for r in man if man[r]["anomaly_type"] == "saturate_cpu")[0]
    man = dict(man, **{sat: {kk: v for kk, v in man[sat].items() if kk != "t_near_death"}})
    so, _ = meter.source_from_data("x", d, S.INFO, man, run_boot, idx, fitted_on_run=True)
    g, r = meter.evaluate([so], k, point_values=(1 / 3,), rules=("S",), with_vus=False)
    for x in g:
        assert x["calibration_admitted_false_alarms"] == int(np.floor(x["calibration_hours"] / 3 + 1e-9))
    # five boots per machine: the inner loop calibrates on three, about 2 hours of clean data, zero admitted
    small = S.assignment(S.perimeter({"simulation": 5, "r238": 5}))
    so2 = S.source(small, "mean")
    g2, _ = meter.evaluate([so2], 5, point_values=(1 / 3,), rules=("S",), with_vus=False)
    inners = [x for x in g2 if x["schema"] == "inner" and x["error"] is None]
    assert inners and all(x["calibration_hours"] < 3 and x["calibration_admitted_false_alarms"] == 0 for x in inners)
    rows = [x for x in r if x["run"] == sat]
    assert rows and all(x["without_near_death"] and not x["A10"] for x in rows)


def test_runs_outside_the_perimeter_discarded_and_safety_belt():
    assignment = S.assignment()
    idx, _ = meter.build_index(assignment)
    d, man, run_boot = S.universe(assignment, "good")
    extra, mr = S.synthetic_run("block940__run_01", "callback_slowdown", clean=0.1, fault=5.0)
    d2 = S.merge([d, extra])
    man2 = dict(man, **{"block940__run_01": mr})
    f, dropped = meter.source_from_data("x", d2, S.INFO, man2, dict(run_boot, **{"block940__run_01": "sigillata_x"}),
                                        idx, fitted_on_run=True)
    assert set(dropped) == {"block940__run_01"} and all(r["run"] != "block940__run_01" for r in f.segs)
    assert "sealed" in dropped["block940__run_01"]          # 940 is among the sealed blocks of the perimeter
    # a sealed block of the code inside the assignment stops everything (fake an assignment that contains it)
    fake = dict(run_boot)
    boot0 = sorted(idx)[0]
    idx.blocks[boot0] = idx.blocks[boot0] | {128}
    extra, mr = S.synthetic_run("block128__run_09", "callback_slowdown", clean=0.1, fault=5.0)
    with pytest.raises(SystemExit, match="sealed"):
        meter.source_from_data("x", S.merge([d, extra]), S.INFO, dict(man, **{"block128__run_09": mr}),
                               dict(fake, **{"block128__run_09": boot0}), idx, fitted_on_run=True)


def test_five_fold_cell_uses_the_thresholds_of_the_meter(tmp_path):
    """five_folds mode of the attribution: same thresholds, same judged runs, same alarm row."""
    assignment = S.assignment()
    idx, k = meter.build_index(assignment)
    d, man, run_boot = S.universe(assignment, "mean", seed=4)
    ds = tmp_path / "L_fake"
    ds.mkdir()
    (ds / "manifest.json").write_text(json.dumps({"runs": man}))
    folds = {}
    for r, a in run_boot.items():
        folds.setdefault(a, []).append(r)
    (ds / "folds.json").write_text(json.dumps(folds))
    info = dict(S.INFO, dataset=str(ds))
    f = tmp_path / "scores.npz"
    np.savez_compressed(f, **d, info=np.array(json.dumps(info)))
    so, dropped = meter.source_from_file(f, idx, fitted_on_run=True)
    assert not dropped
    cals = {}
    judgements, per_run = meter.evaluate([so], k, point_values=(1 / 3, 1.0), rules=("S", "CU"), with_vus=False,
                                         calibrations=cals)
    assert all(g["error"] is None for g in judgements)
    cell = meter.FiveFoldCell(f)
    for (fn, m, sc, e, j, rule, point_value), t in list(cals.items())[:40]:
        c = cell.per_scheme({(rule, point_value): t})
        judged, shams, duration = c.calibrations(rule, point_value)
        assert set(judged) == {r for r, _ in t["run"]} and duration == t["duration"]
        mine = {x["run"]: x for x in per_run if (x["machine"], x["schema"], x["outer_fold"], x["inner_fold"],
                                                 x["rule"], x["point_value"]) == (m, sc, e, j, rule, point_value)}
        for run, (r, th, kk, lam) in judged.items():
            assert th == t["theta"] and kk == t["k"]
            i = ATT.alarm_row(r, rule, th, kk)
            assert (i is not None) == mine[run]["catch"]


# ---------------------------------------------------------------- full crossing of the supervised models
def _supervised(assignment, drop=()):
    """One file per role of the full crossing (85), 'buono' scores copied and marked with the file that gave them,
    exact training_folds. `drop`: training sets not to produce."""
    base = S.source(assignment, "good")
    roles, unique = meter.supervised_trainings(5)
    sources = []
    for r in roles:
        if tuple(r["training_folds"]) in drop:
            continue
        name = f"{r['role']}_{r['e']}_{r['j']}_{r['t']}"
        trained = frozenset((m, f) for m in ("simulation", "r238") for f in r["training_folds"])
        segs = [dict(s, _source=name, _add=tuple(r["training_folds"])) for s in base.segs]
        sources.append(meter.Source(name, segs, trained, True))
    return sources, roles, unique


def test_full_crossing_admitted_and_honest():
    assignment = S.assignment()
    sources, roles, unique = _supervised(assignment)
    assert len(roles) == 85 and len(sources) == 85 and len(unique) == 25
    for sch in meter.schemes(5):
        _, e, j, G, T = sch
        for m in ("simulation", "r238"):
            sel, err = meter.choose_sources(sources, m, sch)
            assert err is None and not any(sel[3].values()), (sch, err)
            judged, cal, fg, _ = sel
            assert set(G for _ in [0]) and all(G not in r["_add"] and e not in r["_add"] for r in judged)
            for r in cal:                   # honest calibration: the file of the clean data has not seen t, e, G
                assert not ({r["fold"], e, G} & set(r["_add"])), (sch, r["_source"])
    g, r = meter.evaluate(sources, 5, dict(configuration="sup", repetition=0, model="sup", protocol="P0",
                                           selection_role="candidate", cost_s=1.0, leak=False),
                          point_values=(1 / 3,), rules=("K36",), with_vus=False)
    assert all(x["error"] is None for x in g)
    import pandas as pd
    from ros2_anomaly.orchestration.launch import selection
    pg = pd.DataFrame(g)
    pr = pd.DataFrame(r)
    for e in range(5):
        t = selection.table(*[selection.prepare(pr, pg)[i].pipe(selection.view, "inner", e) for i in (0, 1)],
                            1 / 3, "catch")
        # admission per file and flags: no reason of the crossing (the false alarms of a small loop can still
        # exclude a machine, and that is the rule of the meter, not of the crossing)
        reasons = " ".join(t.reasons)
        assert not any(x in reasons for x in ("nested", "calibration_", "judged_", "missing")), (e, reasons)
        assert t.admitted.any(), e


def test_crossing_with_one_missing_set_only_its_loops():
    """With the training on {0, 1} removed (that is without 2, 3, 4) only the inner loops (e, j) with e, j in
    {2, 3, 4} fail, which calibrate the third fold with that file; everything else is judged. The roles (e, j, t)
    and (j, e, t) ask for the same set: it is one training only."""
    assignment = S.assignment()
    sources, _, _ = _supervised(assignment, drop={(0, 1)})
    broken = set()
    for sch in meter.schemes(5):
        for m in ("simulation", "r238"):
            _, err = meter.choose_sources(sources, m, sch)
            if err:
                assert "[0, 1]" in err
                broken.add((sch[0], sch[1], sch[2]))
    expected = {("inner", e, j) for e in (2, 3, 4) for j in (2, 3, 4) if j != e}
    assert broken == expected


def test_list_of_the_trainings(capsys):
    import json as _json
    import tempfile
    doc = S.assignment()
    with tempfile.TemporaryDirectory() as d:
        f = f"{d}/fold.json"
        open(f, "w").write(_json.dumps(doc))
        assert meter.main(["supervised_trainings", "--assignment", f]) == 0
    out = _json.loads(capsys.readouterr().out)
    assert out["n_roles"] == 85 and out["n_trainings"] == 25
    assert out["sha256_assignment"] == doc["content_sha256"]
    assert [len(x) for x in out["trainings"]].count(4) == 5 and [len(x) for x in out["trainings"]].count(2) == 10


def test_tail_of_the_saturation_after_the_release():
    """D8: b = 3000, rilascio = 3061. An alarm at b + 65 (in the held load and in the release) is not false; one
    at rilascio + 70 is a false alarm of the tail. Without rilascio, the rule of event_metrics.py: at b + 65 it is
    already tail."""
    n, a, b, rel = 360, 1200.0, 3000.0, 3061.0
    s = np.zeros(n)
    t0 = np.arange(n) * 10.0
    s[(t0 > a) & (t0 < b)] = 5.0                          # fault caught
    s[t0 == 3060.0] = 50.0                                # row [3060, 3070]: contains b + 65
    p, mr = S.synthetic_run("block975__run_01", "saturate_cpu", n, a, b, 0.0, None, 2900.0)
    p["score"] = s
    cal = []
    for f in range(1, 5):
        cal += _segs([(f"block97{5 + f}__run_01", "saturate_cpu", np.full(360, 0.5), 50.0)], fold=f, a=600.0)
    sch = [x for x in meter.schemes(5, False) if x[1] == 0][0]

    def judgement(scores, release):
        q = dict(p, score=scores)
        m = {"block975__run_01": dict(mr, **({"release": release} if release is not None else {}))}
        r = meter.label_segments(event_metrics.segments(q, dict(S.INFO, file="x"), m), {"block975__run_01": "a"},
                                 _fake_index(), m, safety_belt=False)[0]
        g, rows, _ = meter.judge_scheme([meter.Source("x", cal + r, fitted_on_run=True)], "simulation", sch, "S", 1 / 3,
                                        with_vus=False)
        return g, rows

    g, rows = judgement(s, rel)
    assert rows[0]["catch"] and g["ep_tail"] == 0                     # b + 65 in the margin: no false alarm
    s2 = s.copy()
    s2[t0 == 3060.0] = 0.0
    s2[t0 == 3130.0] = 50.0                                            # row [3130, 3140]: rilascio + 70 = 3131
    g, _ = judgement(s2, rel)
    assert g["ep_tail"] == 1
    g, _ = judgement(s, None)                                          # without rilascio: tail from b + 60
    assert g["ep_tail"] == 1


def _fake_index():
    idx = meter.Index({"a": ("simulation", 0)})
    idx.blocks, idx.forbidden, idx.sha = {"a": {975}}, {}, "x"
    return idx


def _long(name, clean, fold, n=2000):
    """A synthetic long clean run as meter.mark_long_clean marks it: all clean, no fault."""
    r = _segs([(name, "callback_slowdown", clean, 0.0)], fold=fold, a=1e9, b=1e9, n=n)[0]
    return dict(r, long_clean=True, a=np.nan, b=np.nan, fault_class=None, type="none",
                fault=np.zeros(n, bool), clean=np.ones(n, bool), tail=np.zeros(n, bool))


def test_equivalent_episodes_on_the_long_clean_runs():
    """FE (stuck false alarms): five folds of short runs, clean U(0,1) and fault 50; two long clean
    runs of 2000 rows, the one of fold 1 like the clean data, the one of fold 0 stationary at level 5 (above the
    calibration, below the faults). On fold 0 S stays stuck in alarm: 2000 rows are worth ceil(2000/12) = 167
    episodes and the judgement goes beyond twice the point (the per-hour gate stops it); the CU counts every firing
    as before. On fold 1 the long clean run stays clean."""
    rng = np.random.default_rng(4)
    segs = []
    for f in range(5):
        segs += _segs([(f"block9{f}{i}__run_01", "callback_slowdown", rng.uniform(0, 1, 360), 50.0)
                       for i in range(2)], fold=f)
    segs.append(_long("block980__run_01", 5.0 + rng.uniform(0, 0.2, 2000), 0))
    segs.append(_long("block981__run_01", rng.uniform(0, 1, 2000), 1))
    so = meter.Source("x", segs, fitted_on_run=True)
    outer = {s[1]: s for s in meter.schemes(5, inner=False)}
    s0, _, _ = meter.judge_scheme([so], "simulation", outer[0], "S", 1 / 3, with_vus=False)
    assert s0["rows_long_cleans_in_alarm"] == 2000 and s0["long_cleans_alarm_share"] == 1.0
    assert s0["ep_long_cleans"] == 167                      # with event_metrics.onsets it would have been 1
    assert s0["false_alarms"] > 2 / 3
    c0, _, _ = meter.judge_scheme([so], "simulation", outer[0], "CU", 1 / 3, with_vus=False)
    lc = [r for r in segs if r.get("long_clean") and r["fold"] == 0][0]
    firings = len(event_metrics.onsets(event_metrics.alarms(lc, "CU", c0["theta"], c0["k_cu"]), "CU"))
    assert c0["ep_long_cleans"] == firings > 100             # CU: every firing, as before
    for rule in ("S", "K23", "K36", "CU"):
        g1, _, _ = meter.judge_scheme([so], "simulation", outer[1], rule, 1 / 3, with_vus=False)
        assert g1["long_cleans_rows"] == 2000 and g1["false_alarms"] <= 2 / 3, rule
        judged = [r for r in segs if r["fold"] == 1]
        ref = event_metrics.alarm_share(judged, rule, g1["theta"], g1["k_cu"])   # descriptive column
        assert g1["clean_alarm_share"] == pytest.approx(ref), rule


def test_honest_K36_episode_is_worth_one():
    """FE: an honest episode of K36 (three peaks in six rows, 6 rows in alarm) is worth one episode as with
    event_metrics.onsets; 13 consecutive rows are worth two, 24 two, 25 three; the CU counts the firings."""
    s = np.zeros(400)
    s[[100, 102, 104]] = 10.0
    r = _segs([("block990__run_01", "callback_slowdown", s, 0.0)], a=1e9, b=1e9, n=400)[0]
    al = event_metrics.alarms(r, "K36", 5.0, 0.0)
    assert 1 < al.sum() <= meter.EPISODE_ROWS
    assert meter.launch_episodes(r, "K36", 5.0, 0.0) == 1 == len(event_metrics.onsets(al, "K36"))
    for d, expected in ((12, 1), (13, 2), (24, 2), (25, 3)):
        s = np.zeros(400)
        s[50:50 + d] = 10.0
        r = _segs([("block991__run_01", "callback_slowdown", s, 0.0)], a=1e9, b=1e9, n=400)[0]
        assert meter.launch_episodes(r, "S", 5.0, 0.0) == expected, d
        assert meter.false_alarms_per_hour_launch([r], "S", 5.0, 0.0) == pytest.approx(expected / (400 * 10 / 3600))
    th = 1.0
    cu = meter.launch_episodes(r, "CU", th, 0.0)
    assert cu == len(event_metrics.onsets(event_metrics.alarms(r, "CU", th, 0.0), "CU")) and cu > 3
