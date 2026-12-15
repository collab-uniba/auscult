"""The launch datasets rebuilt from the deposit: their fingerprint leaves out the places and times of the build, sees
every data file, and the check accepts a folder with the fingerprint of configs/launch/deposit_datasets.json."""
import json

import pytest

from ros2_anomaly.orchestration.launch import perimeter as P


def dataset(folder, built_in="/one/place", value="1"):
    folder.mkdir(parents=True)
    (folder / "sessions" / "a__test").mkdir(parents=True)
    (folder / "sessions" / "a__test" / "aggregated_000.csv").write_text(f"window_id,x\n0,{value}\n")
    (folder / "folds.json").write_text(json.dumps({"boot_1": ["a"]}))
    (folder / "manifest.json").write_text(json.dumps({
        "generated": built_in + "-time", "source": built_in, "machines": [{"name": "tiago", "blocks_folder": built_in}],
        "sessions": {"a__test": {"origin": built_in + "/a", "rows": 1}}, "runs": {"a": {"n_pre_windows": 3}},
        "launch": {"builder": built_in + "/b.py", "builder_md5": "x", "wrapper": built_in + "/w.py", "wrapper_md5": "y",
                   "command_line": [built_in], "check_errors": []}}))
    return folder


def test_the_fingerprint_ignores_where_and_when_the_dataset_was_built(tmp_path):
    a = P.dataset_fingerprint(dataset(tmp_path / "a" / "tiago"))
    b = P.dataset_fingerprint(dataset(tmp_path / "b" / "tiago", built_in="/another/place"))
    assert a == b and a[1] == 3


def test_the_fingerprint_sees_the_data_and_the_manifest(tmp_path):
    a = P.dataset_fingerprint(dataset(tmp_path / "a" / "tiago"))
    assert P.dataset_fingerprint(dataset(tmp_path / "b" / "tiago", value="2")) != a
    c = dataset(tmp_path / "c" / "tiago")
    man = json.loads((c / "manifest.json").read_text())
    man["runs"]["a"]["n_pre_windows"] = 4
    (c / "manifest.json").write_text(json.dumps(man))
    assert P.dataset_fingerprint(c) != a


def test_a_rebuilt_dataset_is_admitted_by_its_fingerprint(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "removed_runs", lambda doc=None: {})
    good = dataset(tmp_path / "good" / "tiago")
    fp, n = P.dataset_fingerprint(good)
    doc = {"datasets": {"tiago": {"fingerprint": fp, "files": n}}}
    ok, reason = P.deposit_dataset(good, doc=doc)
    assert ok and "rebuilt from the deposit" in reason
    bad = dataset(tmp_path / "bad" / "tiago", value="9")
    ok, reason = P.deposit_dataset(bad, doc=doc)
    assert ok is False and "REPRODUCE.md" in reason
    assert P.deposit_dataset(dataset(tmp_path / "other" / "simulation"), doc=doc) is None
    monkeypatch.setattr(P, "removed_runs", lambda doc=None: {"a": "removed"})
    ok, reason = P.deposit_dataset(good, doc=doc)
    assert ok is False and "removed" in reason


@pytest.mark.parametrize("name", ["tiago", "tiago_pro", "simulation"])
def test_the_published_fingerprints_name_the_three_datasets(name):
    entry = P.read_deposit_datasets()["datasets"][name]
    assert len(entry["fingerprint"]) == 64 and entry["files"] > 200 and f"--machines {name}" in entry["command"]


def _outside_pair(machine="simulation"):
    """A block of the perimeter whose role is not development (configs/launch/boot_perimeter.json)."""
    return next(b for (m, b), r in sorted(P.table().items(), key=lambda x: (str(x[0][0]), x[0][1]))
                if m == machine and r != "development")


def test_a_rebuilt_dataset_with_sessions_outside_development_is_refused_with_the_blocks(tmp_path, monkeypatch):
    """The deposit unpacked whole instead of its development blocks: the dataset is refused, and the reason names the
    blocks outside development instead of ending in a traceback (version 1.1.0 read the campaign datasets C1-C3)."""
    monkeypatch.setattr(P, "removed_runs", lambda doc=None: {})
    monkeypatch.setattr(P, "HISTORICAL_DATASETS", {"C1_sim": tmp_path / "missing"})
    P._HISTORICAL.clear()
    block = _outside_pair()
    folder = dataset(tmp_path / "whole" / "simulation")
    man = json.loads((folder / "manifest.json").read_text())
    man["runs"] = {f"2026-01-01_block{block}__01_cpu_creep": {"machine": "simulation"}}
    (folder / "manifest.json").write_text(json.dumps(man))
    kind, reason = P._classify(folder)
    assert kind == "refused"
    assert "not a launch dataset" in reason and "outside the development sessions" in reason
    assert f"simulation block {block} ({P.role('simulation', block)})" in reason
    assert P.main(["dataset", str(folder)]) == 1


def test_a_dataset_outside_the_registry_without_the_campaign_datasets_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "removed_runs", lambda doc=None: {})
    monkeypatch.setattr(P, "HISTORICAL_DATASETS", {"C1_sim": tmp_path / "missing"})
    P._HISTORICAL.clear()
    folder = dataset(tmp_path / "other" / "my_dataset")
    kind, reason = P._classify(folder)
    assert kind == "refused" and "campaign datasets" in reason
