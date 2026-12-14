"""The reader of the deposit: layout, index tables, MANIFEST.sha256, and the view of a raw archive with other names."""

import hashlib
import json

import pytest

from ros2_anomaly.data import deposit, names


@pytest.fixture(autouse=True)
def public_names_only(monkeypatch):
    monkeypatch.delenv(names.LEGACY_ENV, raising=False)
    names.clear_cache()
    yield
    names.clear_cache()


def _tiny(tmp_path):
    root = tmp_path / "deposit"
    block = root / "tiago" / "2026-10-29_block215"
    (block / "creation_session").mkdir(parents=True)
    run = block / "01_saturate_mem" / "traces" / "session_1"
    run.mkdir(parents=True)
    (run / "aggregated_000.csv").write_text("window_id,node_name\n0,/a\n")
    (block / "00_baseline").mkdir()
    (block / "index.tsv").write_text("# stack_in_trace=yes\nrun\ttype\tstart\tduration_s\twindows\toutcome\tfolder\tmotion\n"
                                     "00\tbaseline\t2026-10-29T17:34:19+00:00\t900\t90\tok\t00_baseline\tyes\n")
    (root / "blocks.tsv").write_text("machine\tblock\tdate\tfolder\tboot\trole\tstratum\n"
                                     "tiago\t215\t2026-10-29\ttiago/2026-10-29_block215\tboot_1\tdevelopment\tslow_drift\n")
    (root / "runs.tsv").write_text("machine\tblock\tboot\trole\trun\ttype\tcatalogue_name\tfamily\tduration_s\twindows\t"
                                   "outcome\tkept_by_analysis\treason_not_kept\n"
                                   "tiago\t215\tboot_1\tdevelopment\t01_saturate_mem\tsaturate_mem\tMemory saturation, "
                                   "visible\tsaturation\t2638\t261\tok\tyes\t\n")
    files = sorted(p for p in root.rglob("*") if p.is_file())
    (root / "MANIFEST.sha256").write_text("".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(root)}\n" for p in files))
    return root


def test_machines_and_classes():
    assert deposit.machines() == ["tiago", "tiago_pro", "simulation"]
    assert [deposit.machine_class(m) for m in deposit.machines()] == ["robot", "robot", "simulation"]
    with pytest.raises(names.UnknownName):
        deposit.machine_class("tiago_2")


def test_layout(tmp_path):
    root = _tiny(tmp_path)
    blocks = deposit.blocks(root / "tiago")
    assert [b.name for b in blocks] == ["2026-10-29_block215"]
    assert [r.name for r in deposit.run_folders(blocks[0])] == ["00_baseline", "01_saturate_mem"]
    assert [p.parent.name for p in deposit.aggregates(blocks[0] / "01_saturate_mem")] == ["session_1"]
    assert deposit.long_sessions(root / "tiago") == []


def test_another_spelling_stops_the_reading(tmp_path):
    root = _tiny(tmp_path)
    (root / "tiago" / "2026-10-29_block215" / "02_saturate_gpu").mkdir()
    with pytest.raises(names.UnknownName):
        deposit.run_folders(root / "tiago" / "2026-10-29_block215")
    (root / "tiago" / "2026-10-30_blk216").mkdir()
    with pytest.raises(names.UnknownName):
        deposit.blocks(root / "tiago")


def test_index_tables(tmp_path):
    root = _tiny(tmp_path)
    assert deposit.blocks_table(root)[0]["stratum"] == "slow_drift"
    assert deposit.runs_table(root)[0]["family"] == "saturation"
    assert deposit.read_tsv(root / "tiago" / "2026-10-29_block215" / "index.tsv")[0]["outcome"] == "ok"
    (root / "blocks.tsv").write_text("machine\tblock\tboot\trole\tstratum\ntiago\t215\tboot_1\tdevelopment\tdrift\n")
    with pytest.raises(names.UnknownName):
        deposit.blocks_table(root)
    (root / "blocks.tsv").write_text("machine\tblock\tboot\trole\tlayer\ntiago\t215\tboot_1\tdevelopment\tstep\n")
    with pytest.raises(names.UnknownName):
        deposit.blocks_table(root)


def test_manifest_check(tmp_path):
    root = _tiny(tmp_path)
    assert deposit.check_manifest(root) == 4
    assert deposit.check_manifest(root, only=["tiago"]) == 2
    (root / "runs.tsv").write_text("changed\n")
    with pytest.raises(ValueError):
        deposit.check_manifest(root)


def test_json_reader_checks_the_keys_of_the_files_the_builder_reads(tmp_path):
    p = tmp_path / "anomaly_log.json"
    p.write_text(json.dumps({"anomalies": [{"start_ns": 1, "end_ns": 2}]}))
    assert deposit.read_json(p)["anomalies"][0]["end_ns"] == 2
    p.write_text(json.dumps({"anomalies": [{"start_ns": 1, "made_up_key": 2}]}))
    with pytest.raises(names.UnknownName):
        deposit.read_json(p)
    q = tmp_path / "other.json"
    q.write_text(json.dumps({"free": {"keys": 1}}))
    assert deposit.read_json(q) == {"free": {"keys": 1}}


def test_archive_view_needs_the_local_table(tmp_path):
    with pytest.raises(names.UnknownName):
        deposit.archive_view(tmp_path / "archive", tmp_path / "view", {"tiago": [215]})


def test_archive_view_with_a_local_table(tmp_path, monkeypatch):
    archive = tmp_path / "archive"
    run = archive / "host_one" / "blocks_old" / "2026-10-29_oldblock215" / "01_old_mem" / "traces" / "session_1"
    run.mkdir(parents=True)
    (run / "aggregated_000.csv").write_text("window_id,node_name,old_majflt\n0,/a,1.0\n")
    (run.parent.parent / "old_index.tsv").write_text("x\n")
    table = tmp_path / "legacy.tsv"
    table.write_text("kind\tlegacy_name\tpublic_name\twhere\tnote\n"
                     "machine_folder\thost_one/blocks_old\ttiago\ttest\t\n"
                     "folder_regex\t^(\\d{4}-\\d{2}-\\d{2})_oldblock(\\d+)$\t\\1_block\\2\ttest\t\n"
                     "run_type\told_mem\tsaturate_mem\ttest\t\n"
                     "file\told_index.tsv\tindex.tsv\ttest\t\n"
                     "column\told_majflt\tmajflt_per_s\ttest\t\n")
    monkeypatch.setenv(names.LEGACY_ENV, str(table))
    names.clear_cache()
    view = deposit.archive_view(archive, tmp_path / "view", {"tiago": [215]})
    run_view = view / "tiago" / "2026-10-29_block215" / "01_saturate_mem"
    assert (run_view / "index.tsv").is_symlink()
    df = deposit.read_aggregate(next(iter(deposit.aggregates(run_view))))
    assert list(df.columns) == ["window_id", "node_name", "majflt_per_s"]
    with pytest.raises(FileNotFoundError):
        deposit.archive_view(archive, tmp_path / "view2", {"tiago": [216]})


def test_block_list_with_an_extra_folder(tmp_path):
    root = _tiny(tmp_path)
    extra = root / "extra" / "2026-10-12_block300"
    (extra / "01_freeze_stack_node").mkdir(parents=True)
    out = deposit.block_list(root, tmp_path / "lists", {"tiago": [215, 300]}, {"tiago": [root / "extra"]})
    assert sorted(p.name for p in (out / "tiago").iterdir()) == ["2026-10-12_block300", "2026-10-29_block215"]
    assert [b.name for b in deposit.blocks(out / "tiago")] == ["2026-10-12_block300", "2026-10-29_block215"]
    with pytest.raises(FileNotFoundError):
        deposit.block_list(root, tmp_path / "lists2", {"tiago": [301]})


def test_the_graph_of_a_run_is_found_in_graphs_also_through_a_block_list(tmp_path):
    root = _tiny(tmp_path)
    run = root / "tiago" / "2026-10-29_block215" / "01_saturate_mem"
    graphs = root / "graphs" / "tiago" / "2026-10-29_block215" / "01_saturate_mem"
    graphs.mkdir(parents=True)
    (graphs / "graph.json").write_text('{"n_topics": 0, "topics": []}')
    assert deposit.graph_folder(root, run) == graphs.resolve()
    out = deposit.block_list(root, tmp_path / "lists", {"tiago": [215]})
    assert deposit.graph_folder(root, out / "tiago" / "2026-10-29_block215" / "01_saturate_mem") == graphs.resolve()
    assert deposit.graph_folder(root, root / "tiago" / "2026-10-29_block215" / "00_baseline") is None
    assert deposit.graph_folder(root, tmp_path / "elsewhere" / "01_saturate_mem") is None
