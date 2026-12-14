"""Which node: ranks, random values, the catch of a synthetic recording, the node table and the macros."""
import math

import numpy as np
import pandas as pd
import pytest

from ros2_anomaly.evaluation.operating_points import POINT_LABELS
from ros2_anomaly.reproduce import which_node as W


def test_pessimistic_rank_counts_ties_against_the_culprit():
    v = np.array([3.0, 5.0, 5.0, np.nan, 1.0])
    assert W.pessimistic_rank(v, [False, True, False, False, False]) == 2.0
    assert math.isnan(W.pessimistic_rank(v, [False, False, False, True, False]))     # the culprit is not alive


def test_among_first_is_the_exact_probability_with_random_ties():
    v = np.ones(10)
    culprit = np.zeros(10, bool)
    culprit[:2] = True
    assert W.among_first(v, culprit, 5) == pytest.approx(1 - math.comb(8, 5) / math.comb(10, 5))
    assert W.among_first(np.array([1.0, 2.0, 3.0]), [False, False, True], 1) == 1.0
    assert W.among_first(np.array([1.0, 2.0, 3.0]), [True, False, False], 2) == 0.0


def test_target_of():
    assert W.target_of(dict(arm="shadow", injected_nodes=[])) == "outside_ros"
    assert W.target_of(dict(arm="probe", injected_nodes=["/corr_probe"])) == "dummy_node"
    assert W.target_of(dict(arm="stack_node", injected_nodes=["/move_group"])) == "move_group"
    assert W.target_of(dict(arm="stack_node", injected_nodes=["/target_detector_server"])) == "other_node"
    assert W.target_of(None) is None


def _synthetic():
    """One step fault run on /move_group, judged in fold 0: the detector ranks /move_group second inside its process,
    so the process is first and the injected node is not."""
    nodes = ["/move_group", "/move_group_private", "/other", "/corr_probe"]
    n = 6
    M = np.array([[1.0, 1.0, 1.0, np.nan]] * 4 + [[5.0, 6.0, 1.0, np.nan]] * 2, np.float32)
    t1 = (np.arange(n) + 1) * 10.0
    rec = dict(run="r1", machine="simulation", window=np.arange(n), t1=t1, start_s=35.0, clean=np.array([1, 1, 1, 0, 0, 0], bool),
               nodes=nodes, node_scores=M, node_scores_rebased=None, rank_rebased=np.array([1, 1, 1, 1, 1, 1], np.float32),
               saturation_right=None)
    bench = dict(meta=dict(attribution="node"), repetitions=[0], recordings={(0, "r1"): rec},
                 views={(0, 0): dict(judged=[(0, "r1")], training=[])})
    truth = {"r1": dict(run_type="freeze_stack_node", arm="stack_node", injected_nodes=["/move_group"],
                        culprit_process=["/move_group", "/move_group_private"], first_window_id=100)}
    j = dict(entry="e", fault_class="step", reference="moving24", repetition=0, fold=0, machine="simulation", boot="boot_01",
             run="r1", long_clean=False, event=True, clean_rows=3, clean_hours=3 * 10 / 3600)
    for p in POINT_LABELS:
        j.update({f"episodes_{p}": 0.0, f"alarm_rows_{p}": 0.0, f"caught_{p}": True, f"right_node_{p}": True, f"delay_{p}": 15.0})
    session = pd.DataFrame(dict(window_id=[104, 104, 104], node_name=pd.Categorical(["/move_group", "/move_group_private", "/other"]),
                                pid=[7, 7, 8], cpu_pct_mean=np.float32([np.nan, 40.0, 3.0]), rss_mb_mean=np.float32([1, 1, 1]),
                                global_cpu_pct=np.float32([10, 10, 10]), global_ram_avail_mb=np.float32([5, 5, 5]),
                                global_ram_pct=np.float32([50, 50, 50])))
    return bench, truth, pd.DataFrame([j]), session


def test_catches_of_a_synthetic_recording():
    bench, truth, R, session = _synthetic()
    C = W.catches(W.ROW["S1"], R, bench, truth, lambda run, machine: session, limit=5)
    assert C.check["catches"] == len(POINT_LABELS) and C.check["rank_disagrees"] == 0
    x = C.catches.iloc[0]
    assert x.window_found and x.bench_window == 4 and x.session_rows == 3
    assert x.process_rank == 1.0 and x.node_rank == 2.0 and not x.injected_node_first
    assert x.injected_node_first_random_node == pytest.approx(1 / 3)
    assert x.always_move_group_injected_node_first == 1.0 and x.target_prior_injected_node_first == 1.0
    assert x.live_dummy_node_abstained == 1.0
    assert x.most_processor_time_caught == 1.0
    row = W.node_table_development(C)
    assert row == dict(faults=1.0, caught=1.0, first=0.0, shared_caught=1.0, shared_first=0.0, alone_caught=0.0, alone_first=0.0,
                       first_not_caught=0.0)
    clean = C.clean.iloc[0]
    assert clean.windows == 3 and clean["first"] == 0.0 and clean.within_limit == 3.0


def test_the_limit_is_checked_against_the_judgement():
    """Negative: a judgement that says right node where the recomputed rank of the process is beyond the limit."""
    bench, truth, R, session = _synthetic()
    rec = bench["recordings"][(0, "r1")]
    rec["node_scores"] = rec["node_scores"].copy()
    rec["node_scores"][4] = [1.0, 1.0, 9.0, np.nan]
    C = W.catches(W.ROW["S1"], R, bench, truth, lambda run, machine: session, limit=1)
    assert C.check["rank_disagrees"] == len(POINT_LABELS)
    assert W.node_table_development(C)["caught"] == 0.0


def test_the_wrong_delay_finds_no_window():
    bench, truth, R, session = _synthetic()
    R.loc[0, "delay_p1"] = 16.0
    C = W.catches(W.ROW["S1"], R, bench, truth, lambda run, machine: session, limit=5)
    assert C.check["window_not_found"] == 1


def test_count_text_and_macros():
    assert W.count_text(39.0) == "39" and W.count_text(23.25) == "23.25" and W.count_text(float("nan")) == "--"
    assert W.random_text(2.6269) == "2.63" and W.random_text(10.6397) == "10.6"
    m = W.node_table_macros(dict(faults=39.0, first=28.0, shared_first=11.0, alone_first=17.0, shared_caught=22.0, alone_caught=17.0),
                            dict(faults=28.0, first=22.0, shared_first=0.0, alone_first=22.0, shared_caught=1.0, alone_caught=22.0))
    assert m["kpfWnCorrDevSharedCaught"] == "1" and m["kpfWnCorrDevAloneCaught"] == "22" and m["wnStepDevSharedCaught"] == "22"


def test_session_rows_types(tmp_path):
    d = tmp_path / "ds"
    (d / "sessions" / "s__test").mkdir(parents=True)
    (d / "manifest.json").write_text('{"runs": {"r": {"test_session": "s__test"}}}')
    cols = list(W.SESSION_COLUMNS) + ["cb_count"]
    pd.DataFrame([[1, "/a", 3, 1.5, 2.0, 3.0, 4.0, 5.0, 9]], columns=cols).to_csv(d / "sessions" / "s__test" / "aggregated_000.csv", index=False)
    x = W.session_rows(d, "r")
    assert list(x.columns) == list(W.SESSION_COLUMNS)
    assert x.cpu_pct_mean.dtype == np.float32 and x.window_id.dtype == np.int64 and str(x.node_name.dtype) == "category"
