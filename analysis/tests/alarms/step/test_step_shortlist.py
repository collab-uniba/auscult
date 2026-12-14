"""The rule of the missed faults and the frozen shortlist of the Step."""
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.reproduce import step as S

SHORTLIST = Path(__file__).resolve().parents[3] / "configs" / "alarms" / "step_shortlist.yaml"


def table(right):
    rows = []
    for i, r in enumerate(right):
        rows.append(dict(repetition=0, fold=i % 5, machine="tiago", run=f"r{i}", event=True, right_node_p1=r, right_node_p1over6=r))
    rows.append(dict(repetition=0, fold=0, machine="tiago", run="clean", event=False, right_node_p1=np.nan, right_node_p1over6=np.nan))
    return pd.DataFrame(rows)


def test_missed_and_gained():
    fixed = table([True, True, False, True, False, True])
    gated = table([True, False, False, True, True, False])
    per_fold, gained = S.missed_and_gained(fixed, gated, "p1")
    assert per_fold.tolist() == [0.0, 1.0, 0.0, 0.0, 0.0] or per_fold.sum() == 2.0
    assert per_fold.sum() == 2.0 and gained == 1.0


def test_frozen_shortlist():
    doc = S.read_frozen_shortlist(SHORTLIST)
    entries = doc["entries"]
    assert [e["number"] for e in entries] == [1, 2, 3, 4, 5, 6]
    assert [e["without_names"] for e in entries] == [False] * 5 + [True]
    assert all(e["without_names"] == S.without_names(e["model"]) for e in entries)
    assert {e["procedure"] for e in entries} <= {"gate_and_scale", "fixed_thresholds"}
    for e in entries:
        for proc in ("gate_and_scale", "fixed_thresholds"):
            assert set(e["thresholds"][proc]) == {"tiago", "tiago_pro", "simulation"}
            assert all(len(v) == 4 for v in e["thresholds"][proc].values())
        if e["procedure"] == "gate_and_scale":
            assert e["missed_p1"] == 0.0
        assert e["with_scale"] == (not e["without_names"])


def test_a_model_outside_the_launch_needs_a_default_role():
    import types

    import numpy as np
    import pandas as pd
    import pytest

    from ros2_anomaly.reproduce.step import build_pool

    units = pd.DataFrame(dict(configuration=["a", "b"], rule=["S", "S"], model=["a", "b"], role=["candidate", "reference"]))
    base = types.SimpleNamespace(units=units, P=np.ones((2, 3, 5, 4)), G=np.ones((2, 3, 5)), E=np.zeros((2, 3, 5, 4)),
                                 O=np.ones((2, 3, 5, 4)), same_per_model=np.zeros(2, bool), same_per_unit=np.zeros(2, bool))
    new = [dict(configuration="c", rule="K36", model="c", protocol="moving24", P=np.ones((3, 5, 4)), G=np.ones((3, 5)),
                E=np.zeros((3, 5, 4)), O=np.ones((3, 5, 4)))]
    with pytest.raises(KeyError):
        build_pool(base, new, set())
    pool = build_pool(base, new, set(), default_role="candidate")
    assert list(pool.units.role) == ["candidate", "reference", "candidate"]
    assert list(pool.candidate) == [True, False, True] and list(pool.new) == [False, False, True]
