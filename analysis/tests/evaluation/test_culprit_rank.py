"""Tests of the culprit rank limit (ros2_anomaly.evaluation.culprit_rank) and of the readers that use it."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ros2_anomaly.evaluation import culprit_rank
from ros2_anomaly.evaluation.episodes import right_node_from_rank
from ros2_anomaly.evaluation.verified_units import counted_runs


@pytest.fixture(autouse=True)
def _fresh_limit():
    culprit_rank.use(None)
    yield
    culprit_rank.use(None)


def test_the_configured_limit_is_the_first_process():
    assert culprit_rank.read_config() == 1
    assert culprit_rank.limit() == 1
    assert culprit_rank.right_process_column() == "right_process_k1"


def test_a_row_is_right_when_the_rank_is_within_the_limit():
    rank = [1, 2, np.nan, 5, 6, 1.0]
    assert right_node_from_rank(rank).tolist() == [True, False, False, False, False, True]
    assert right_node_from_rank(rank, 2).tolist() == [True, True, False, False, False, True]
    culprit_rank.use(5)
    assert right_node_from_rank(rank).tolist() == [True, True, False, True, False, True]
    assert culprit_rank.right_process_column() == "right_process_k5"


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "1"])
def test_a_limit_must_be_a_positive_integer(bad, tmp_path):
    with pytest.raises(ValueError):
        culprit_rank.use(bad)
    f = tmp_path / "culprit_rank.yaml"
    f.write_text(f"culprit_rank_limit: {bad!r}\n" if not isinstance(bad, str) else "culprit_rank_limit: '1'\n")
    with pytest.raises(ValueError):
        culprit_rank.read_config(f)


def test_the_readers_of_the_launch_take_the_column_of_the_limit():
    rows = [dict(configuration="c", rule="S", repetition=0, model="m", role="candidate", dataset="d", machine="tiago",
                 outer_fold=0, point="p1", run=f"r{i}", fault_class="step", run_type="freeze", catch=True, delay_s=1.0,
                 vus_pr=0.5, right_process_k1=i == 0, right_process_k2=i < 2) for i in range(3)]
    per_run = pd.DataFrame(rows)
    sd = per_run.iloc[:0].assign(warned_10min=[], saturation_right=[], attribution=[], arm=[])
    assert counted_runs(per_run, sd).caught.tolist() == [True, False, False]
    assert counted_runs(per_run, sd, 2).caught.tolist() == [True, True, False]
    with pytest.raises(KeyError):
        counted_runs(per_run, sd, 3)
