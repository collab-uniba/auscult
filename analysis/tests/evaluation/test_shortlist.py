"""Tests of ros2_anomaly.evaluation.shortlist on synthetic units.

The data in tests/evaluation/data were made once for these tests: eleven models (three of them without names, three
fitted on the recording), two rules, the three trainings, random areas. The expected shortlist and per-model table were
computed on them by the code that produced the numbers of the paper; every comparison is exact.
"""
import io
import json
from pathlib import Path

import pandas as pd

from ros2_anomaly.evaluation.shortlist import per_model_table, same_detector, shortlist_document, training_of

DATA = Path(__file__).resolve().parent / "data"


def read(name):
    return pd.read_csv(DATA / name)


def test_training_of_the_suffix():
    got = training_of(pd.Series(["a", "a@two_robots", "a#h2@all_three"])).tolist()
    assert got == ["single_machine", "two_robots", "all_three"]


def test_shortlist_document():
    doc = shortlist_document(read("shortlist_units.csv"), read("shortlist_check.csv"))
    expected = json.loads((DATA / "shortlist_expected.json").read_text())
    assert json.loads(json.dumps(doc)) == expected
    assert [e["model"] for e in doc["entries"]][-1].startswith("name_free_")


def test_per_model_table():
    doc = json.loads((DATA / "shortlist_expected.json").read_text())
    table = per_model_table(read("shortlist_all_units.csv"), read("shortlist_fold_areas.csv"), doc["entries"])
    buf = io.StringIO()
    table.to_csv(buf, index=False)
    assert buf.getvalue() == (DATA / "per_model_expected.csv").read_text()


def test_same_detector_of_models_fitted_on_the_recording():
    units = read("shortlist_all_units.csv")
    units = units[units["role"] == "candidate"].assign(base_configuration=units["configuration"].str.replace(r"@(two_robots|all_three)$", "", regex=True))
    same = same_detector(units, complete=True)
    assert sorted(same.index[same["all"]]) == ["A1", "A2", "name_free_X1"]


def test_the_order_key_breaks_the_ties_of_the_areas():
    # two units of one model with the same areas: without a key the first configuration in alphabetical order wins,
    # with the key of the launch names the other one; the rows of the table follow the same key
    u = pd.DataFrame([dict(model=m, role="candidate", without_names=False, configuration=c, rule="S", training="single_machine",
                           area_tiago=0.5, area_tiago_pro=0.6, area_simulation=0.7, area_mean=0.6) for m, c in
                      (("a", "a_one"), ("a", "a_two"), ("b", "b_one"))]
                     + [dict(model=m, role="candidate", without_names=False, configuration=c + "@two_robots", rule="S", training="two_robots",
                             area_tiago=0.1, area_tiago_pro=0.1, area_simulation=float("nan"), area_mean=0.1) for m, c in (("a", "a_one"), ("b", "b_one"))])
    folds = pd.DataFrame(columns=["configuration", "rule", "fold", "machine", "area"])
    assert per_model_table(u, folds).configuration.tolist() == ["a_one", "b_one"]
    rank = {"b_one": 0, "a_two": 1, "a_one": 2, "a_one@two_robots": 3, "b_one@two_robots": 4}
    t = per_model_table(u, folds, sort_key=lambda c, r: rank[c])
    assert t.configuration.tolist() == ["b_one", "a_two"] and "_name_rank" not in t
