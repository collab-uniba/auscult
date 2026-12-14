"""Tests of fold_assignment, on synthetic perimeters only (blocks 900+)."""
import copy
import json

import pytest

from ros2_anomaly.orchestration.launch import fold_assignment as FA
from tests.launch import synthetic_launch as S


def test_balanced_per_stratum_and_in_total():
    doc = S.assignment()
    for m, d in doc["machines"].items():
        tot = [len(x) for x in d["per_fold"]]
        assert min(tot) >= 1 and max(tot) - min(tot) <= 1, (m, tot)
        for s, c in d["counts"].items():
            assert max(c) - min(c) <= 1, (m, s, c)
        assert sorted(a for f in d["per_fold"] for a in f) == sorted(d["fold"])


def test_deterministic_and_independent_of_the_order():
    per = S.perimeter()
    a = FA.build(per, "", safety_belt=set())
    reversed_per = copy.deepcopy(per)
    for md in reversed_per["machines"].values():
        md["development"].reverse()
    b = FA.build(reversed_per, "", safety_belt=set())
    assert a["machines"] == b["machines"]
    assert a["pool"] == b["pool"]


def test_the_written_rule():
    """Rebuilt by hand: a new Random(42) per machine, strata in order, sorted by number, shuffled, continuous
    round."""
    import random
    per = FA.read_perimeter(S.perimeter())
    doc = S.assignment()
    for m, entries in per["machines"].items():
        rng, pos, expected = random.Random(42), 0, {}
        for s in FA.STRATA:
            l = sorted((v for v in entries if v["stratum"] == s), key=lambda v: v["block"])
            l = [v["boot"] for v in l]
            rng.shuffle(l)
            for a in l:
                expected[a] = pos % 5
                pos += 1
        assert doc["machines"][m]["fold"] == expected


def test_pool_union_of_the_folds():
    doc = S.assignment()
    for k in range(5):
        expected = sorted(f"{m}:{a}" for m, d in doc["machines"].items() for a in d["per_fold"][k])
        assert doc["pool"]["all"][k] == expected
        assert doc["pool"]["L_two"][k] == expected


@pytest.mark.parametrize("cat", FA.FORBIDDEN)
def test_refuses_the_forbidden_boots(cat):
    per = S.perimeter()
    # the first development block of sim declared forbidden by r238 (the lists hold for all machines)
    per["machines"]["r238"][cat].append(per["machines"]["simulation"]["development"][0]["block"])
    with pytest.raises(SystemExit, match=cat):
        FA.build(per, "", safety_belt=set())
    per = S.perimeter()
    per[cat] = [{"boot": per["machines"]["simulation"]["development"][3]["boot"]}]
    with pytest.raises(SystemExit, match=cat):
        FA.build(per, "", safety_belt=set())


def test_safety_belt_of_the_sealed_blocks_of_the_code():
    per = S.perimeter()
    per["machines"]["simulation"]["development"][0]["block"] = 128
    with pytest.raises(SystemExit, match="is sealed"):
        FA.build(per, "")


def test_fingerprint_and_no_rewriting(tmp_path):
    doc = S.assignment()
    FA.verify(doc)
    out = tmp_path / "fold.json"
    FA.write(doc, out)
    read_back = json.loads(out.read_text())
    assert FA.fingerprint(read_back) == read_back["content_sha256"] == doc["content_sha256"]
    assert (tmp_path / "fold.json.sha256").read_text().split()[0] == FA.sha256_file(out)
    FA.write(doc, out)                       # identical: nothing to do
    (tmp_path / "fold.json.sha256").unlink()
    FA.write(doc, out)                       # the missing .sha256 is recreated
    assert (tmp_path / "fold.json.sha256").read_text().split()[0] == FA.sha256_file(out)
    other = FA.build(S.perimeter({"simulation": 10, "r238": 12}), "", safety_belt=set())
    with pytest.raises(SystemExit, match="is not rewritten"):
        FA.write(other, out)
    read_back["machines"]["simulation"]["fold"]["boot_simulation_00"] = 4 - read_back["machines"]["simulation"]["fold"]["boot_simulation_00"]
    with pytest.raises(SystemExit, match="does not match"):
        FA.verify(read_back)


def test_empty_fold_refused():
    with pytest.raises(SystemExit, match="empty"):
        FA.build(S.perimeter({"simulation": 4}), "", safety_belt=set())


def test_explicit_entries_and_forbidden_lists_in_the_document():
    """A string of digits only is the name of a boot, never a block; the forbidden lists are in the document,
    under the fingerprint."""
    per = S.perimeter()
    per["mai"] = ["955"]                      # boot named «955», not block 955 (development of sim)
    doc = FA.build(per, "", safety_belt=set())
    assert doc["forbidden"]["mai"]["boots"] == ["955"] and 955 not in doc["forbidden"]["mai"]["blocks"]
    assert 940 in doc["forbidden"]["sealed"]["blocks"] and 941 in doc["forbidden"]["division_test"]["blocks"]
    per["mai"] = [955]
    with pytest.raises(SystemExit, match="mai"):
        FA.build(per, "", safety_belt=set())
