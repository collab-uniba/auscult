"""Supplementary analyses: the extended rows of a recording, the creeps, the delays of the class, the fixed band."""
import numpy as np
import pandas as pd

from ros2_anomaly.evaluation.episodes import JudgedRecording
from ros2_anomaly.evaluation.operating_points import POINT_LABELS
from ros2_anomaly.reproduce import supplementary as X


class _Rec:
    def __init__(self, judged):
        self.judged = judged


def _recording(run="2026-01-01_block1__02_creep_stack_node", start=35.0, end=75.0):
    n = 12
    t0 = np.arange(n) * 10.0
    t1 = t0 + 10.0
    right = np.zeros(n, bool)
    right[4] = True
    j = JudgedRecording.build(slow_drift=False, judged_class="step", run=run, machine="tiago", fold=0, boot="boot_01",
                              fault_class="slow_drift", run_type="cpu_creep", long_clean=False, start_s=start, end_s=end,
                              near_death_s=np.nan, t0=t0, t1=t1, clean=t1 <= start, right_node=right)
    return _Rec(j)


def test_extended_rows_read_the_first_onset_in_the_zone():
    r = _recording()
    Xs = np.zeros((12, len(POINT_LABELS)), bool)
    Xs[4:6, :] = True          # onset at row 4 (t1 = 50), inside the fault
    Xs[11, 0] = True           # an alarm in the tail (t0 = 110 > 75 + 30) at the first point
    rows = X.extended_rows(r, Xs, trigger=False, names_nodes=True)
    assert len(rows) == len(POINT_LABELS)
    first = rows[0]
    assert first["caught"] and first["right_node"] and first["delay"] == 15.0 and not first["in_tail"]
    assert first["tail_onsets"] == 1 and first["tail_alarm_rows"] == 1
    assert rows[1]["tail_onsets"] == 0
    assert first["fault_duration_s"] == 40.0


def test_a_long_clean_run_gives_no_extended_row():
    r = _recording()
    r.judged.long_clean = True
    assert X.extended_rows(r, np.zeros((12, 4), bool), False, True) == []


def _extended():
    rows = []
    for m, run, caught, right, delay in (("tiago", "a__02_creep_stack_node", True, True, 20.0),
                                         ("tiago", "b__01_cpu_creep", True, False, 30.0),
                                         ("simulation", "c__02_creep_stack_node", False, False, np.nan),
                                         ("simulation", "d__02_freeze_stack_node", True, True, 25.0)):
        for p in POINT_LABELS:
            rows.append(dict(entry="e", repetition=0, fold=0, machine=m, run=run, run_fault_class="step" if "freeze" in run else "slow_drift",
                             run_type=run.split("__")[1][3:], point=p, caught=caught, right_node=right, delay=delay, in_tail=False,
                             names_nodes=True))
    return pd.DataFrame(rows)


def test_creeps_and_their_targets():
    C = X.creeps(_extended())
    assert X.creeps_on_target(C, X.TARGET_STACK, "creeps") == 2.0
    assert X.creeps_on_target(C, X.TARGET_STACK, "caught_right_node") == 1.0
    assert X.creeps_on_target(C, X.TARGET_DUMMY, "caught") == 1.0
    m = X.creep_macros(C, "1")
    assert m == {"aTreCreepStepOneStackCaughtOne": "2", "kpaaTreCreepStepOneStackCaughtOne": "1"}
    assert list(C[C.machine != X.ALL].machine.unique()) == ["simulation", "tiago"]


def test_class_delays_leave_the_creeps_out():
    D = X.class_delays(_extended(), "step")
    x = D[(D.machine == X.ALL) & (D.point == "p1")].iloc[0]
    assert x.faults == 1.0 and x.caught == 1.0 and x.delay_median_s == 25.0
    assert X.delay_macros(D, "1")["kpaaTreDelayStepOneMedianOne"] == "25"


def test_band_counts_and_a_negative():
    per_run = pd.DataFrame(dict(dataset=["tiago"] * 3, run=["r1", "r2", "r3"], fault_class=["step", "step", "slow_drift"]))
    eff = pd.DataFrame([("tiago", "r1", "target", "cb_count", 0.9, 0.0), ("tiago", "r2", "target", "cb_count", 0.9, 0.5),
                        ("tiago", "r2", "target", "r_pub_cb", 0.6, 0.05), ("tiago", "r3", "machine", "global_cpu_pct", 0.7, 0.1)],
                       columns=["dataset", "run", "place", "column", "outside_fault", "outside_clean"])
    counts, flags = X.band_counts(per_run, eff)
    c = counts.set_index("fault_class")
    assert c.loc["step", "shown"] == 1 and c.loc["step", "shown_with_ratios"] == 2 and c.loc["slow_drift", "shown"] == 1
    assert c.loc[X.ALL, "runs"] == 3
    m = X.band_macros(counts)
    assert m["AtwoBandStep"] == "1" and m["AtwoBandStepTot"] == "2" and m["AtwoBandAllRatios"] == "3"
    eff.loc[0, "outside_clean"] = 0.2           # the clean windows outside the band too often: no longer shown
    assert X.band_counts(per_run, eff)[0].set_index("fault_class").loc["step", "shown"] == 0


def _judgement(seed=3, reps=1, shift=0.0):
    """A per-recording judgement as the stages write it: three machines, four boots each in folds 0 to 3, two recordings
    per boot (one with a fault)."""
    rng = np.random.default_rng(seed)
    rows = []
    for m in X.MACHINE_ORDER:
        for b in range(4):
            for rep in range(reps):
                for i, event in enumerate((False, True)):
                    row = dict(repetition=rep, fold=b, machine=m, boot=f"boot_{m}_{b}", run=f"{m}_{b}_{i}", event=event,
                               clean_hours=float(rng.uniform(0.2, 0.6)))
                    for k, p in enumerate(POINT_LABELS):
                        row[f"false_episodes_{p}"] = int(rng.poisson((0.2, 0.4, 1.0, 5.0)[k] * row["clean_hours"] * (1 + shift)))
                        row[f"right_node_{p}"] = bool(event and rng.uniform() < 0.3 + 0.15 * k - shift)
                    rows.append(row)
    return pd.DataFrame(rows)


def test_comparison_counts_and_cells(tmp_path):
    T = _judgement(reps=2)
    T.to_csv(tmp_path / "j.csv.gz", index=False)
    c = X.comparison_counts(X.read_judgement(tmp_path / "j.csv.gz"))
    assert c["all"]["faults"] == 12.0
    ev = T[T.event]
    assert c["all"]["caught_right_node"] == ev.right_node_p1.sum() / 2
    detected, fph = X.comparison_cells(c)
    assert detected == f"{X.count_text(ev.right_node_p1.sum() / 2)}/12"
    assert fph == f"{T.false_episodes_p1.sum() / T.clean_hours.sum():.2f}"
    assert X.count_text(33.5) == "33.5" and X.count_text(37.0) == "37" and X.signed(-3.49) == "$-$3.5"


def test_the_rows_of_comparison_keep_their_frozen_rule():
    import pytest
    T = _judgement(reps=1).assign(procedure="fixed_thresholds")
    X.check_frozen_rule(T.assign(entry="mahalanobis_node_plain@moving24.K36"), "step")
    X.check_frozen_rule(T.assign(entry="mahalanobis_node_plain@moving24.K36.broken_correlation"), "broken_correlation")
    X.check_frozen_rule(T.assign(entry="mahalanobis_node_plain"), "slow_drift")
    with pytest.raises(SystemExit):
        X.check_frozen_rule(T.assign(entry="mahalanobis_node_plain@moving24.S"), "step")
    with pytest.raises(SystemExit):
        X.check_frozen_rule(T.assign(entry="mahalanobis_node_plain@moving24.K36", procedure="gate_and_scale"), "step")


def test_nested_table_takes_fold_k_from_the_unit_of_fold_k():
    A, B = _judgement(seed=1), _judgement(seed=2)
    N = X.nested_table([(0, A), (1, B), (2, A), (3, B)])
    assert len(N) == len(A)
    assert (N[N.fold == 1].clean_hours.to_numpy() == B[B.fold == 1].clean_hours.to_numpy()).all()


def test_paired_difference_of_a_table_with_itself_is_zero_and_the_seed_matters():
    T = X.from_file_columns(_judgement())
    U = X.from_file_columns(_judgement(shift=0.2))
    boots = {m: sorted(T[T.machine == m].boot.unique()) for m in X.MACHINE_ORDER}
    W = X.boot_weights(boots, 200)
    a, b = X.resampled_areas(T, boots, W), X.resampled_areas(U, boots, W)
    zero = X.paired_difference(a, a)
    assert zero["difference"] == 0 and zero["low"] == 0 and zero["high"] == 0
    d = X.paired_difference(a, b)
    assert d["valid_resamples"] == 200 and d["low"] < d["high"]
    W2 = X.boot_weights(boots, 200, seed=7)
    d2 = X.paired_difference(X.resampled_areas(T, boots, W2), X.resampled_areas(U, boots, W2))
    assert d2["difference"] == d["difference"] and (d2["low"], d2["high"]) != (d["low"], d["high"])
    g = X.mean_paired_difference([a, b], [a, a])
    assert abs(g["difference"] + d["difference"] / 2) < 1e-12


def test_parse_unit():
    assert X.parse_unit("name_free#44136fa355|K23 (gate_and_scale)") == ("name_free", "K23", "gate_and_scale")
