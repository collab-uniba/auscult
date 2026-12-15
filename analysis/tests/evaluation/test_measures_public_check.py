"""Tests of the two arguments of ros2_anomaly.evaluation.measures_at_k used by the check on public data.

The check on public data computes the measures at k in another order of the operations (arithmetic="row_means") and
takes as negatives every clean stretch of a recording, after the fault as well (clean_negatives="whole_recording").
The lists and recordings in tests/evaluation/data/measures_public_check_expected.json were made once for these tests;
the expected values were computed by the code of that check, written as exact hexadecimal floats.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from ros2_anomaly.evaluation.measures_at_k import LIST_MEASURES, evaluate, list_measures, recording_objects
from ros2_anomaly.evaluation.persistence import decision_score

DATA = json.loads((Path(__file__).resolve().parent / "data" / "measures_public_check_expected.json").read_text())


def _value(v):
    return float.fromhex(v) if isinstance(v, str) else v


@pytest.mark.parametrize("case", DATA["lists"])
def test_list_measures_in_the_order_of_the_public_check(case, reference):
    got = list_measures(np.array(case["positive_scores"]), np.array(case["positive_labels"]), np.array(case["negative_scores"]),
                        arithmetic="row_means")
    assert tuple(got) == LIST_MEASURES
    for k, v in case["expected"].items():
        e = _value(v)
        if reference.exact:      # bit for bit on the reference machine (tests/conftest.py, `reference`)
            assert (got[k] != got[k] and e != e) or np.float64(got[k]).tobytes() == np.float64(e).tobytes(), k
        else:                    # within the tolerance elsewhere
            reference.values(k, float(got[k]), e)


def test_the_two_orders_differ_in_the_last_bits_only():
    differ = 0
    for case in DATA["lists"]:
        a = list_measures(np.array(case["positive_scores"]), np.array(case["positive_labels"]), np.array(case["negative_scores"]))
        for k, v in case["expected"].items():
            e = _value(v)
            if a[k] == a[k]:
                assert abs(a[k] - e) <= 1e-12 * max(1.0, abs(e)), k
                differ += a[k] != e
    assert differ > 0


def test_the_default_order_is_the_one_of_the_development_tables():
    case = DATA["lists"][0]
    sp, lp, sn = (np.array(case[k]) for k in ("positive_scores", "positive_labels", "negative_scores"))
    got = list_measures(sp, lp, sn)
    e = evaluate([(np.zeros(len(sn), int), sn, sn, sn)], [(0, f"r{j}", "step", sp[j], sp[j], sp[j]) for j in range(len(sp))], "step",
                 {f"r{j}" for j in range(len(sp)) if lp[j]}, "S")
    for x, y in (("auf1", "auf1_at_k"), ("skill", "skill"), ("auf1_calibrated", "auf1_at_k_calibrated"), ("aur_corrected", "aur_at_k_corrected")):
        assert np.float64(e[x]).tobytes() == np.float64(got[y]).tobytes(), x


@pytest.mark.parametrize("case", DATA["recordings"])
def test_objects_of_a_recording_with_every_clean_stretch(case):
    s = np.array(case["scores"])
    statistic = decision_score(s, "K23")
    clean, fault = np.array(case["clean"]), np.array(case["fault"])
    pos, neg = recording_objects(np.array(case["windows"]), statistic, clean, fault, True, clean_negatives="whole_recording")
    assert pos.hex() == case["expected"]["positive"]
    assert [x.hex() for x in neg] == case["expected"]["negatives"]
    _, before = recording_objects(np.array(case["windows"]), statistic, clean, fault, True)
    assert len(before) < len(neg) and before == neg[:len(before)]
