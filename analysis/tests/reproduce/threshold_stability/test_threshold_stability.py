"""How far the calibrated thresholds move with the sessions that calibrate them (reproduce/threshold_stability.py), on
the synthetic bench of the Step tests: three machines, five folds, a regime change in one recording."""
import gzip
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ros2_anomaly.alarms.bench import BenchData, FixedThresholds, fit_and_judge
from ros2_anomaly.evaluation import operating_points as OP
from ros2_anomaly.evaluation.persistence import decision_score
from ros2_anomaly.reproduce import threshold_stability as TS

DATA = Path(__file__).resolve().parents[2] / "alarms" / "step" / "data"
EXPECTED_K36 = DATA / "expected__synthetic@moving24.K36__fixed_thresholds__thresholds.csv.gz"
CHANGE = "2026-01-02_block912__01_freeze_stack_node"       # the recording with a regime change


@pytest.fixture(scope="module")
def bench(tmp_path_factory):
    d = tmp_path_factory.mktemp("bench")
    (d / "scores").mkdir()
    (d / "scores" / "synthetic__moving24.pkl").write_bytes(gzip.decompress((DATA / "synthetic__moving24.pkl.gz").read_bytes()))
    (d / "boots.json").write_bytes((DATA / "boots.json").read_bytes())
    return d


def entry(rule="K36"):
    return TS.parse_entry(f"synthetic:step:{rule}")


def test_parse_entry():
    e = entry()
    assert (e.name, e.configuration, e.fault_class, e.rule, e.reference) == ("synthetic@moving24.K36", "synthetic", "step", "K36", "moving24")
    for bad in ("synthetic:step", "synthetic:steps:K36", "synthetic:step:CU"):
        with pytest.raises(SystemExit):
            TS.parse_entry(bad)


def test_the_four_fold_thresholds_are_those_of_the_judgement_of_the_step(bench, reference):
    # the calibration of Table V: the expected thresholds of the judgement of the Step on the same bench, written by the
    # code that produced the numbers of the paper
    T = TS.entry_thresholds(BenchData(entry(), bench))
    four = T[T.calibration == TS.FOUR]
    assert len(four) == 15 and set(four.left_out_fold) == {""}
    E = pd.read_csv(EXPECTED_K36, float_precision="round_trip")
    got = {(int(x.view), x.machine, p): float(getattr(x, f"threshold_{p}")) for x in four.itertuples() for p in OP.POINT_LABELS}
    want = {(int(x.fold), x.machine, x.point): float(x.threshold) for x in E.itertuples()}
    assert set(got) == set(want)
    reference.values("four-fold thresholds of the synthetic bench", [got[k] for k in sorted(want)], [want[k] for k in sorted(want)])


def test_the_three_fold_thresholds_leave_out_one_more_fold(bench):
    data = BenchData(entry(), bench)
    T = TS.entry_thresholds(data)
    three = T[T.calibration == TS.THREE]
    assert len(three) == 5 * 4 * 3                      # five views, four folds to leave out in each, three machines
    for k in range(5):
        training, _ = data.view(0, k)
        for t in sorted({r.fold for r in training}):
            for m in ("tiago", "tiago_pro", "simulation"):
                clean = [r.scores[np.asarray(r.clean, bool)] for r in training if r.fold != t and r.machine == m]
                th, _ = OP.calibrate(clean, "K36")
                row = three[(three.view == k) & (three.left_out_fold == t) & (three.machine == m)].iloc[0]
                assert [row[f"threshold_{p}"] for p in OP.POINT_LABELS] == th.tolist()
                assert row.training_recordings == len(clean)
                assert row.clean_hours == pytest.approx(sum(len(x) for x in clean) * 10 / 3600)
                assert t != k


def test_the_summary_over_the_calibrations():
    rows = []
    for v, x in enumerate([2.0, 8.0, 4.0]):
        rows.append(dict(entry="e", configuration="c", fault_class="step", rule="K36", machine="tiago", calibration=TS.FOUR, view=v,
                         left_out_fold="", **{f"threshold_{p}": x * (j + 1) for j, p in enumerate(OP.POINT_LABELS)}))
    S = TS.stability(pd.DataFrame(rows))
    assert list(S.point) == list(OP.POINT_LABELS)
    one = S[S.point == "p1"].iloc[0]
    assert (one["smallest"], one["median"], one["largest"], one["ratio"], one["calibrations"]) == (6.0, 12.0, 24.0, 4.0, 3)


def test_leaving_out_a_run(bench):
    data = BenchData(entry(), bench)
    T = TS.entry_thresholds(data, [CHANGE])
    without = T[T.calibration == TS.WITHOUT]
    assert len(without) == 15
    machine = next(d["machine"] for d in data.doc["recordings"].values() if d["run"] == CHANGE)
    for k in range(5):
        training, _ = data.view(0, k)
        kept = [r for r in training if r.run != CHANGE and r.machine == machine]
        th, _ = OP.calibrate([r.scores[np.asarray(r.clean, bool)] for r in kept], "K36")
        row = without[(without.view == k) & (without.machine == machine)].iloc[0]
        assert [row[f"threshold_{p}"] for p in OP.POINT_LABELS] == th.tolist()
        four = T[(T.calibration == TS.FOUR) & (T.view == k) & (T.machine == machine)].iloc[0]
        if not any(r.run == CHANGE for r in training):        # the view where the run is judged: nothing left out
            assert [row[f"threshold_{p}"] for p in OP.POINT_LABELS] == [four[f"threshold_{p}"] for p in OP.POINT_LABELS]
    with pytest.raises(SystemExit, match="not in the bench file"):
        TS.check_left_out(data, ["no_such_run"])


def test_detected_with_both_calibrations(bench):
    data = BenchData(entry(), bench)
    D = TS.detected(data, [CHANGE])
    four = D[(D.calibration == TS.FOUR) & (D.point == "p1")].set_index("machine")
    rows = []
    for k in range(5):
        training, judged = data.view(0, k)
        counts, _ = fit_and_judge(FixedThresholds, {}, training, judged, data.context(), False)
        for r, c in zip(judged, counts):
            rows.append((r.machine, bool(r.judged.event), bool(c["caught"][2]) if r.judged.event else False))
    for m in ("tiago", "tiago_pro", "simulation"):
        assert four.loc[m, "faults"] == sum(1 for x in rows if x[0] == m and x[1])
        assert four.loc[m, "detected"] == sum(1 for x in rows if x[0] == m and x[2])
    # the judged recordings are the same with the two calibrations
    assert (D[D.calibration == TS.FOUR].faults.to_numpy() == D[D.calibration == TS.WITHOUT].faults.to_numpy()).all()


def test_the_largest_clean_decision_scores(bench):
    data = BenchData(entry(), bench)
    P = TS.clean_peaks(data)
    assert len(P) == len(data.doc["recordings"]) and set(P.machine) == {"tiago", "tiago_pro", "simulation"}
    for m, g in P.groupby("machine"):
        assert list(g.rank_in_machine) == list(range(1, len(g) + 1))
        assert g.largest_clean_decision_score.is_monotonic_decreasing
    r = next(r for k in range(5) for r in data.view(0, k)[1] if r.run == CHANGE)
    want = float(np.where(np.asarray(r.clean, bool), decision_score(r.scores, "K36"), -np.inf).max())
    assert P[P.run == CHANGE].largest_clean_decision_score.iloc[0] == want


def test_the_command(bench, tmp_path):
    out = tmp_path / "out"
    assert TS.main(["--data", str(bench), "--entry", "synthetic:step:K36", "--entry", "synthetic:step:S",
                    "--leave-out", CHANGE, "--table", "--out", str(out)]) == 0
    for f in ("thresholds.csv", "stability.csv", "detected.csv", "clean_peaks.csv", "left_out.txt",
              "tab_threshold_stability.tex", "tab_strictest_thresholds.tex"):
        assert (out / f).is_file(), f
    S = pd.read_csv(out / "stability.csv")
    assert set(S.calibration) == {TS.FOUR, TS.THREE, TS.WITHOUT} and set(S.entry) == {"synthetic@moving24.K36", "synthetic@moving24.S"}
    tex = (out / "tab_threshold_stability.tex").read_text()
    assert tex.startswith(r"\begin{tabular}") and tex.count(r"\\") == 1 + 2 * 2
    assert "three folds (nested)" in tex and "3 of 6" in tex and "1 of 1" in tex
    strict = (out / "tab_strictest_thresholds.tex").read_text()
    assert strict.count("false per h") == 4 and strict.count("detected") == 4
    with pytest.raises(FileExistsError):
        TS.main(["--data", str(bench), "--entry", "synthetic:step:K36", "--out", str(out)])
