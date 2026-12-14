"""Tests of the boot perimeter, of the launch registry, of the P1 rule and of the seal (revised
evening after the independent review).

The seal and the «only_test» mode are tested on a SYNTHETIC dataset (manifest and folds written here, no CSV) in a
temporary folder with PERIMETER_TEST_MODE=1: no real sealed boot is opened. The tests of «the real file» read the
perimeter and the registry of the launch from the configuration (config.BOOT_PERIMETER_FILE and
config.LAUNCH_REGISTRY_FILE; the frozen copies of the launch are in configs/launch/). Run:
    AUSCULT_BOOT_PERIMETER_FILE=configs/launch/boot_perimeter.json \\
    AUSCULT_LAUNCH_REGISTRY_FILE=configs/launch/launch_registry.json \\
    python -m pytest -q tests/launch/test_perimeter.py
test_shared_seeds, test_launch_dataset_no_old_stages and test_dataset_not_of_the_pilot_does_not_use_the_mode also
read the datasets of the campaign and of the launch root (the registry names them).
"""
import json
import os
from pathlib import Path

import pytest

from ros2_anomaly.config import CAMPAIGN_DATASETS_DIR
from ros2_anomaly.orchestration.launch import perimeter as P

SIM, R238, PRO = "simulation", "tiago", "tiago_pro"


# ---------------------------------------------------------------- the real file
def test_roles_per_machine_and_block():
    assert P.role(SIM, 128) == "sealed" and P.role(SIM, 231) == "sealed"
    assert P.role(R238, 163) == "sealed" and P.role(R238, 167) == "development"
    assert {P.role(PRO, b) for b in (179, 182, 180, 196, 204, 206)} == {"sealed"}
    assert {P.role(R238, b) for b in (217, 220)} == {"sealed"}
    assert {P.role(R238, b) for b in (212, 213, 214, 215)} == {"development"}
    assert {P.role(PRO, b) for b in (199, 200, 202)} == {"development"}
    assert P.role(PRO, 203) == "outside_launch" and P.role(R238, 216) == "outside_launch"
    assert P.role(PRO, 130) == "never_in_paper" and P.role(PRO, 131) == "never_in_paper"
    assert P.role(SIM, 123) == "division_test" and P.role(R238, 168) == "division_test"
    assert P.role(R238, 173) == "reserved" and P.role(R238, 222) == "pilot"
    assert P.role(SIM, 15) == "outside_launch" and P.role(PRO, 15) == "outside_launch"
    assert P.role(SIM, 999) == P.UNKNOWN and P.role(None, 155) == "outside_launch"
    boot = {v["block"]: v["boot"] for v in P.development(SIM)}
    assert boot[153] == boot[154]


def test_removed_runs_and_extraction():
    t = P.removed_runs()
    assert len(t) == 17 and "2026-10-23_block197__03_node_cpu_runaway" in t
    assert "2026-10-30_block216__02_saturate_mem_shadow" in t and "2026-10-02_block157__03_corr_link_stack_node" in t
    assert {"2026-10-27_block203__01_saturate_mem", "2026-10-27_block203__02_saturate_cpu_shadow"} <= set(t)
    e = P.read()["extraction"]
    assert [x["result"] for x in e["outcomes"]] == [[179, 182], [180, 196], [220], [217], [204], [206]]
    assert e["pending"] == []


def test_perimeter_complete_and_anchored():
    assert P.strata_to_extract() == []
    P.require_complete()
    assert len(P.sealed()) == 16 and P.for_fold_assignment()
    reg = P.read_registry()
    assert reg["perimeter"]["sha256"] == P.sha256() and reg["perimeter"]["strata_to_extract"] == []


# The three tests below read the REAL registry, perimeter and datasets, and fail at a rebuild of the
# datasets (active root datasets_lancio_20261103, block 230 of the 238 added, forbidden P1 runs removed from the
# new datasets). They read a frozen copy of the frozen state of the launch (registry, perimeter, manifest and folds
# of the five datasets of the root 20261102, manifests of the historical datasets C1-C3) with PERIMETER_TEST_MODE=1; the
# assertions are the same. The copy is not in the repository: its folder is given by AUSCULT_TEST_PERIMETER_DATA, and
# without it these tests are skipped.
_EVENING = os.environ.get("AUSCULT_TEST_PERIMETER_DATA", "")
EVENING_DATA = Path(_EVENING) if _EVENING else None
EVENING_ROOT = EVENING_DATA / "datasets_launch_20261102" if EVENING_DATA else None
EVENING_HISTORICAL = EVENING_DATA / "historical" if EVENING_DATA else None


@pytest.fixture
def evening_state(tmp_path, monkeypatch):
    """Registry (folders rewritten onto the copy), perimeter and frozen datasets; module caches reset."""
    if EVENING_DATA is None:
        pytest.skip("AUSCULT_TEST_PERIMETER_DATA not set: the frozen state of the launch is not available")
    reg = json.loads((EVENING_DATA / "launch_registry.json").read_text())
    for v in reg["dataset"].values():
        # the folders recorded under the root datasets_launch_20261102 move onto the copy
        recorded = Path(v["folder"])
        if recorded.parent.name == "datasets_launch_20261102":
            v["folder"] = str(EVENING_ROOT / recorded.name)
    f = tmp_path / "launch_registry.json"
    f.write_text(json.dumps(reg, indent=1))
    monkeypatch.setenv("PERIMETER_TEST_MODE", "1")
    monkeypatch.setenv("LAUNCH_REGISTRY", str(f))
    monkeypatch.setenv("BOOT_PERIMETER", str(EVENING_DATA / "boot_perimeter.json"))
    monkeypatch.setattr(P, "HISTORICAL_DATASETS", {k: EVENING_HISTORICAL / "datasets" / k for k in P.HISTORICAL_DATASETS})
    for c in ("_CACHE", "_MAN", "_HISTORICAL", "_CLASSES"):
        monkeypatch.setattr(P, c, {})
    from ros2_anomaly.orchestration import scheduler
    monkeypatch.setattr(scheduler, "_DATASET_CLASSES", {})
    monkeypatch.setattr(scheduler, "_DATASET_FOLDERS", {})
    return EVENING_ROOT


def test_conversion_read_by_fold_assignment(evening_state):
    from ros2_anomaly.orchestration.launch import fold_assignment as FA
    per = FA.read_perimeter(P.for_fold_assignment())
    FA.check(per)
    assert {m: len(v) for m, v in per["machines"].items()} == {R238: 16, PRO: 19, SIM: 22}
    assert {217, 220, 204, 206} <= set(per["forbidden"]["sealed"]["blocks"])
    assert {130, 131, 203, 216} <= set(per["forbidden"]["mai"]["blocks"])


def test_p1_on_the_launch_datasets(evening_state):
    root = evening_state
    expected = {"2026-09-29_block127__0%d" % i for i in (2, 3, 4, 5)} | {"2026-10-05_block160__01",
                                                                          "2026-10-05_block160__02"}
    for ds in ("simulation", "all_three"):
        assert {x["run"][:23] for x in P.p1_forbidden(root / ds)} == expected, ds
    for ds in ("tiago", "tiago_pro", "two_robots"):
        assert P.p1_forbidden(root / ds) == []


def test_dataset_classification_and_guards(evening_state):
    from ros2_anomaly.orchestration import scheduler
    root = evening_state
    for ds in P.LAUNCH_DATASETS:                                    # all superseded
        c, reason = P.classify_dataset(root / ds)
        assert c == "refused" and "superseded" in reason
    assert P.classify_dataset(root / "L_other")[0] == "refused"
    for ds in ("C1_sim", "C2_robot", "C3_sim_robot"):
        assert P.classify_dataset(EVENING_HISTORICAL / "datasets" / ds)[0] == "historical"
        assert P.classify_dataset(EVENING_HISTORICAL / "datasets_screening_20261021" / ds)[0] == "historical"
    assert "superseded" in scheduler.names_the_pro({"fields": {"dataset": "tiago_pro", "dataset_root": str(root)}})
    assert scheduler.names_the_pro({"fields": {"dataset": "C1_sim",
                                              "dataset_root": str(EVENING_HISTORICAL / "datasets_screening_20261021")}}) == ""
    with pytest.raises(SystemExit):
        from ros2_anomaly.orchestration import protocol
        protocol.load_boots(root / "tiago")

def test_launch_dataset_no_old_stages(world):
    from ros2_anomaly.orchestration import protocol, scheduler
    ds, _, _, _ = world()
    b = protocol.load_boots(ds)
    assert b.of_launch
    for f in (protocol.nested_splits, protocol.non_nested_split):
        with pytest.raises(SystemExit):
            f(b)
    assert protocol.SPLIT_TEST_SET not in {a.set for a in b.boots}
    assert scheduler.names_the_pro({"fields": {"dataset": ds.name, "dataset_root": str(ds.parent)}}) == ""
    # the call is guarded even when the dataset of the cell is in the registry: a dataset with the TIAGo Pro that is not in
    # the registry, written here, so that the test reads no dataset of the archive
    pro = ds.parent.parent / "outside_the_registry" / "tiago_pro"
    (pro / "P0").mkdir(parents=True)
    (pro / "manifest.json").write_text(json.dumps({"sessions": {"2026-10-20_block180__baseline": {"machine": P.PRO}}}))
    cell = {"fields": {"dataset": ds.name, "dataset_root": str(ds.parent)},
            "call": {"other": str(pro / "P0")}}
    assert scheduler.names_the_pro(cell)


def test_shared_seeds(tmp_path):
    """A development run with the same (type, run seed) as a run of a sealed block of the same machine is reported,
    unless it is a removed run. On a synthetic dataset: the check on the launch datasets reads the position plans of
    the sealed blocks, which no test may open."""
    doc = _synthetic_perimeter(True)
    seeds = {901: [("callback_slowdown", "11"), ("removed", "22"), ("cpu_creep", "33")],
             902: [("callback_slowdown", "11"), ("removed", "22"), ("cpu_creep", "44")]}
    sessions, runs = {}, {}
    for block, rows in seeds.items():
        folder = tmp_path / "blocks" / f"2026-01-01_block{block}"
        (folder / "00_baseline").mkdir(parents=True)
        (folder / "position_plan.tsv").write_text(
            f"# block_master_seed={block}\ntipo\tseme_run\n" + "".join(f"{t}\t{x}\n" for t, x in rows))
        sessions[f"2026-01-01_block{block}__baseline"] = {"origin": str(folder / "00_baseline"), "machine": SIM}
        for i, (t, _) in enumerate(rows, start=1):
            runs[f"2026-01-01_block{block}__{i:02d}_{t}"] = {"machine": SIM}
    ds = tmp_path / "D_semi"
    ds.mkdir()
    (ds / "manifest.json").write_text(json.dumps({"sessions": sessions, "runs": runs}))
    found = P.shared_seeds(folders=[ds], doc=doc)
    # the removed run 02_tolta shares its seed too, and is not reported; the cpu_creep seeds differ
    assert found == [{"machine": SIM, "development": 901, "sealed": 902, "type": "callback_slowdown",
                      "run_seed": "11", "run": "2026-01-01_block901__01_callback_slowdown"}]
    del doc["removed_runs"]
    assert [x["run"] for x in P.shared_seeds(folders=[ds], doc=doc)] == [
        "2026-01-01_block901__01_callback_slowdown", "2026-01-01_block901__02_removed"]


def test_override_only_in_test_mode(monkeypatch, tmp_path):
    f = tmp_path / "p.json"
    f.write_text("{}")
    monkeypatch.delenv(P.ENV_TEST_MODE, raising=False)
    monkeypatch.setenv(P.ENV_PERIMETER, str(f))
    with pytest.raises(SystemExit):
        P.perimeter_file()
    monkeypatch.setenv(P.ENV_REGISTRY, str(f))
    with pytest.raises(SystemExit):
        P.registry_file()


def test_validation():
    doc = json.loads(P.PERIMETER_FILE.read_text())
    bad = json.loads(json.dumps(doc))
    bad["machines"]["robot_tiago-999"] = bad["machines"].pop(R238)
    with pytest.raises(SystemExit, match="machines not in the archive"):
        P._validate(bad)
    bad = json.loads(json.dumps(doc))
    bad[P.ALL].append({"block": 120})
    with pytest.raises(SystemExit, match="development on a machine"):
        P._validate(bad)


def test_code_fingerprint(tmp_path, monkeypatch):
    # on a fake tree (the real one changes while others work): deterministic, recursive, without copies
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x.py").write_text("1")
    (tmp_path / "a" / "x.py.before_20261102").write_text("2")
    (tmp_path / "a" / "__pycache__").mkdir()
    (tmp_path / "a" / "__pycache__" / "y.py").write_text("3")
    monkeypatch.setattr(P, "_code_roots", lambda: {"r": tmp_path})
    a, b = P.code_fingerprint(), P.code_fingerprint()
    assert a["sha256"] == b["sha256"] and a["n_file"] == 1
    (tmp_path / "a" / "x.py").write_text("4")
    assert P.code_fingerprint()["sha256"] != a["sha256"]


# ---------------------------------------------------------------- synthetic world for the seal
def _synthetic_perimeter(complete: bool) -> dict:
    sealed = [{"group": "trial", "state": "fixed", "blocks": [{"block": 902, "boot": "boot_902"}]}]
    if not complete:
        sealed.append({"group": "saturation", "state": P.TO_EXTRACT, "candidates": [903, 904]})
    return {"schema": P.SCHEMA, "machines": {SIM: {
        "development": [{"block": 901, "boot": "boot_901", "stratum": "step"}],
        "sealed": sealed, "division_test": [{"block": 905, "boot": "boot_905"}], "reserved": [],
        "pilot": [], "outside_launch": [], "never_in_paper": []}},
        "removed_runs": {"2026-01-01_block901__02_removed": {"machine": SIM, "reason": "trial"}}}


def _synthetic_dataset(d: Path, with_removed=False) -> Path:
    ds = d / "D_trial"
    ds.mkdir()
    run, sess, fo, ist = {}, {}, {}, {}
    names = [(901, 1000.0, "01_callback_slowdown"), (902, 9000.0, "01_callback_slowdown"),
             (905, 20000.0, "01_callback_slowdown")]
    if with_removed:
        names.append((901, 1000.0, "02_removed"))
    for b, t, tail in names:
        k = f"2026-01-01_block{b}__{tail}"
        run[k] = {"anomaly_type": "callback_slowdown", "test_session": k + "__test", "machine": SIM,
                  "first_window_id": 0, "p1_reference": "2026-01-01_block902__baseline"}
        sess[k + "__test"] = {"windows": 10, "machine": SIM}
        fo[k] = f"boot_{b}"
        ist[k] = t
    (ds / "manifest.json").write_text(json.dumps({"runs": run, "sessions": sess, "fold_of_run": fo,
                                                  "boot_instants": ist}))
    folds = {}
    for k, f in fo.items():
        folds.setdefault(f, []).append(k)
    (ds / "folds.json").write_text(json.dumps(folds))
    return ds


@pytest.fixture
def world(tmp_path, monkeypatch):
    def make(complete=True, with_removed=False, fixed=True):
        per = tmp_path / "perimeter.json"
        per.write_text(json.dumps(_synthetic_perimeter(complete)))
        ds = _synthetic_dataset(tmp_path, with_removed)
        sel = tmp_path / "fixed_selection.json"
        sel.write_text(json.dumps({"whole_data": {"Step": {"choice": "conf_a"}}}))
        reg = tmp_path / "registry.json"
        reg.write_text(json.dumps({"dataset": {"D_trial": {"folder": str(ds),
                                                            "md5_manifest": P.md5_file(ds / "manifest.json")}},
                                   "perimeter": {"sha256": P.sha256(per)},
                                   "fixed_selection_sha256": P.sha256_file(sel) if fixed else None,
                                   "fixed_selection_file": str(sel)}))
        monkeypatch.setenv(P.ENV_TEST_MODE, "1")
        monkeypatch.setenv(P.ENV_PERIMETER, str(per))
        monkeypatch.setenv(P.ENV_REGISTRY, str(reg))
        monkeypatch.delenv(P.ENV_SEAL, raising=False)
        monkeypatch.delenv(P.ENV_ALLOW, raising=False)
        P._CACHE.clear()

        def seal(sha_sel=None, sha_per=None):
            s = tmp_path / "SEAL.json"
            s.write_text(json.dumps({"fixed_selection_sha256": sha_sel or P.sha256_file(sel),
                                     "boot_perimeter_sha256": sha_per or P.sha256(per)}))
            return s
        return ds, seal, per, reg
    yield make
    P._CACHE.clear()


def test_seal_refusal_without_seal(world):
    from ros2_anomaly.evaluation import attribution
    from ros2_anomaly.orchestration import protocol
    ds, _, _, _ = world()
    assert P.verified_seal() is False
    with pytest.raises(SystemExit):
        P.require_seal("trial")
    for mode in ("inside", "only_test"):
        with pytest.raises(SystemExit):
            protocol.load_boots(ds, sealed=mode)
    assert attribution.sealed_open() is False
    b = protocol.load_boots(ds)
    assert [a.blocks for a in b.boots] == [(901,)]
    assert {e for _, e, _ in b.excluded} == {protocol.SEALED_SET, protocol.SPLIT_TEST_SET}


def test_seal_refusal_with_wrong_hash(world, monkeypatch):
    from ros2_anomaly.orchestration import protocol
    ds, seal, _, _ = world()
    for s in (seal(sha_sel="0" * 64), seal(sha_per="f" * 64)):
        with pytest.raises(SystemExit):
            P.verify_seal(s)
        monkeypatch.setenv(P.ENV_SEAL, str(s))
        with pytest.raises(SystemExit):
            P.verified_seal()
        with pytest.raises(SystemExit):
            protocol.load_boots(ds, sealed="only_test")


def test_seal_refused_if_the_registry_has_no_selection(world):
    _, seal, _, _ = world(fixed=False)
    with pytest.raises(SystemExit, match="not written in the registry"):
        P.verify_seal(seal())


def test_perimeter_changed_after_the_registry(world):
    _, seal, per, _ = world()
    s = seal()
    d = json.loads(per.read_text())
    d["note"] = "changed"
    per.write_text(json.dumps(d))
    P._CACHE.clear()
    with pytest.raises(P.PerimeterNotAnchored):
        P.read()
    with pytest.raises(SystemExit):
        P.verify_seal(s)


def test_test_only_with_the_right_seal(world, monkeypatch):
    from ros2_anomaly.evaluation import attribution
    from ros2_anomaly.orchestration import protocol
    ds, seal, _, _ = world()
    s = seal()
    assert P.verify_seal(s)["fixed_selection_sha256"]
    monkeypatch.setenv(P.ENV_SEAL, str(s))
    assert P.verified_seal() and attribution.sealed_open()
    b = protocol.load_boots(ds, sealed="only_test")
    d = protocol.sealed_test_split(b)
    assert d.training == ("boot_901",) and d.validation == () and set(d.test) == {"boot_902", "boot_905"}
    with pytest.raises(SystemExit):                                  # never in the old splits
        protocol.nested_splits(b)
    with pytest.raises(SystemExit):                                  # never in the pool
        protocol.check_pool_without_sealed(b, ["2026-01-01_block902__01_callback_slowdown"], "trial")
    protocol.check_pool_without_sealed(b, ["2026-01-01_block901__01_callback_slowdown"], "trial")


def test_opening_only_once_and_only_cells_of_the_selection(world, tmp_path):
    _, seal, _, _ = world()
    s = seal()
    wave = tmp_path / "wave"
    wave.mkdir()
    with pytest.raises(SystemExit, match="outside the fixed selection"):
        P.open_test(wave, "wave", [{"configuration": "conf_b"}], s)
    P.open_test(wave, "wave", [{"configuration": "conf_a"}], s)
    assert (wave / P.OPENINGS).read_text().count("wave=wave") == 1
    with pytest.raises(SystemExit, match="already been opened"):
        P.open_test(wave, "wave", [{"configuration": "conf_a"}], s)


def test_seal_refused_if_a_stratum_is_to_extract(world, monkeypatch):
    from ros2_anomaly.orchestration import protocol
    ds, seal, _, _ = world(complete=False)
    s = seal()
    with pytest.raises(P.PerimeterIncomplete):
        P.verify_seal(s)
    with pytest.raises(P.PerimeterIncomplete):
        protocol.load_boots(ds)
    monkeypatch.setenv(P.ENV_ALLOW, "1")
    assert [a.blocks for a in protocol.load_boots(ds).boots] == [(901,)]
    with pytest.raises(P.PerimeterIncomplete):
        P.verify_seal(s)


def test_removed_runs_in_the_dataset_refuse(world):
    ds, _, _, _ = world(with_removed=True)
    c, reason = P.classify_dataset(ds)
    assert c == "refused" and "runs removed" in reason


def test_p1_synthetic(world):
    ds, _, _, _ = world()
    v = P.p1_forbidden(ds)
    assert {x["reference_role"] for x in v} == {"sealed"} and len(v) == 3
    with pytest.raises(SystemExit):
        P.check_p1(ds, run=["2026-01-01_block901__01_callback_slowdown"])


# ---------------------------------------------------------------- the pilot mode
def _ds(d: Path, name: str, blocks) -> Path:
    ds = d / name
    ds.mkdir()
    run, sess, fo, ist = {}, {}, {}, {}
    for i, b in enumerate(blocks):
        k = f"2026-01-01_block{b}__01_callback_slowdown"
        run[k] = {"anomaly_type": "callback_slowdown", "test_session": k + "__test", "machine": SIM,
                  "first_window_id": 0}
        sess[k + "__test"] = {"windows": 10, "machine": SIM}
        fo[k] = f"boot_{b}"
        ist[k] = 1000.0 + 10000.0 * i
    (ds / "manifest.json").write_text(json.dumps({"runs": run, "sessions": sess, "fold_of_run": fo,
                                                  "boot_instants": ist}))
    (ds / "folds.json").write_text(json.dumps({f: [k] for k, f in fo.items()}))
    return ds


def _needs_the_historical_datasets():
    if not (CAMPAIGN_DATASETS_DIR / "C1_sim" / "manifest.json").exists():
        pytest.skip("the datasets of the October screening are not on this machine")


@pytest.fixture
def pilot_world(tmp_path, monkeypatch):
    per = tmp_path / "perimeter.json"
    per.write_text(json.dumps({"schema": P.SCHEMA, "machines": {SIM: {
        "development": [{"block": 901, "boot": "boot_901", "stratum": "step"},
                     {"block": 907, "boot": "boot_907", "stratum": "broken_correlation"}],
        "sealed": [{"group": "trial", "state": "fixed", "blocks": [{"block": 902}]}],
        "division_test": [], "reserved": [], "pilot": [{"block": 222}], "outside_launch": [{"block": 908}],
        "never_in_paper": []}}}))
    reg = tmp_path / "registry.json"
    reg.write_text(json.dumps({"dataset": {}, "perimeter": {"sha256": P.sha256(per)}}))
    monkeypatch.setenv(P.ENV_TEST_MODE, "1")
    monkeypatch.setenv(P.ENV_PERIMETER, str(per))
    monkeypatch.setenv(P.ENV_REGISTRY, str(reg))
    monkeypatch.delenv(P.ENV_SEAL, raising=False)
    P._CACHE.clear()
    yield tmp_path
    P._CACHE.clear()


def test_pilot_never_in_training_or_calibration(pilot_world):
    _needs_the_historical_datasets()
    from ros2_anomaly.evaluation import attribution
    from ros2_anomaly.orchestration import protocol
    ds = _ds(pilot_world, "D_pilot", (901, 907, 222))
    with pytest.raises(SystemExit):                                  # not registered: refused
        protocol.load_boots(ds)
    P.register_pilot(ds)
    assert P.classify_dataset(ds)[0] == "pilot"
    b = protocol.load_boots(ds)
    d = protocol.pilot_split(b)
    assert d.training == ("boot_901", "boot_907") and d.validation == () and d.test == ("boot_222",)
    with pytest.raises(SystemExit):
        protocol.check_pool_without_sealed(b, ["2026-01-01_block222__01_callback_slowdown"], "trial")
    for f in (protocol.nested_splits, protocol.non_nested_split):   # old stages refused
        with pytest.raises(SystemExit):
            f(b)
    with pytest.raises(SystemExit):                                  # no sealed mode in the pilot
        protocol.load_boots(ds, sealed="inside")
    assert attribution.pilot("2026-01-01_block222__01_callback_slowdown", str(ds))
    with pytest.raises(SystemExit):                                  # a second registration does not pass
        P.register_pilot(ds)


def test_pilot_refuses_sealed_and_out_of_launch(pilot_world):
    for name, blocks in (("D_sig", (901, 902, 222)), ("D_outside", (901, 908, 222))):
        ds = _ds(pilot_world, name, blocks)
        with pytest.raises(SystemExit, match="not admitted"):
            P.register_pilot(ds)


def test_dataset_not_of_the_pilot_does_not_use_the_mode(pilot_world, monkeypatch):
    from ros2_anomaly.orchestration import protocol
    from tests.orchestration import historical_datasets as H
    ds = _ds(pilot_world, "D_svil", (901, 907))
    with pytest.raises(SystemExit, match="no pilot boot"):
        P.register_pilot(ds)
    # the historical dataset through the stand-in root, which opens no file of a closed block
    if H.source_root() is None:
        pytest.skip(f"{H.SOURCE_ENV} not set: the copy of the historical datasets is not available")
    root = H.build(H.source_root(), pilot_world / "historical")
    monkeypatch.setattr(P, "HISTORICAL_DATASETS", {k: root / k for k in P.HISTORICAL_DATASETS})
    monkeypatch.setattr(P, "_HISTORICAL", {})
    historical = protocol.load_boots(root / "C1_sim")
    with pytest.raises(SystemExit, match="is not a pilot dataset"):     # message of the protocol module
        protocol.pilot_split(historical)


def test_pilot_recognised_by_seed_before_the_number(pilot_world):
    _needs_the_historical_datasets()
    """The BC blocks of the pilot with seeds 3001 and 3005 do not have a number yet. A block not listed
    with the seme_master_blocco of the pilot is «pilota» in the pilot dataset (never development), and outside the
    registry a block outside the campaign datasets is refused anyway."""
    from ros2_anomaly.orchestration import protocol
    per = json.loads(Path(P.perimeter_file()).read_text())
    per["pilot_seeds"] = {"seeds": [3001, 3005]}
    Path(P.perimeter_file()).write_text(json.dumps(per))
    reg = json.loads(Path(P.registry_file()).read_text())
    reg["perimeter"]["sha256"] = P.sha256()
    Path(P.registry_file()).write_text(json.dumps(reg))
    P._CACHE.clear()
    ds = _ds(pilot_world, "D_seed", (901, 935))
    block_dir = pilot_world / "raw" / "2026-11-03_block935"
    (block_dir / "01_callback_slowdown").mkdir(parents=True)
    (block_dir / "position_plan.tsv").write_text("# modo=completo block_master_seed=3001\ntipo\tseme_run\n")
    m = json.loads((ds / "manifest.json").read_text())
    m["sessions"]["2026-01-01_block935__01_callback_slowdown__test"]["origin"] = str(block_dir / "01_callback_slowdown")
    (ds / "manifest.json").write_text(json.dumps(m))
    assert P.manifest_roles(m)[(SIM, 935)] == "pilot"
    assert P.classify_dataset(ds)[0] == "refused"               # not registered
    P.register_pilot(ds)
    d = protocol.pilot_split(protocol.load_boots(ds))
    assert d.test == ("boot_935",) and d.training == ("boot_901",)
