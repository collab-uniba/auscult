"""The table of public names and its reader: closed vocabularies, strict lookups, the local table of legacy names."""

import json
import re

import pytest

from ros2_anomaly.data import names


@pytest.fixture
def no_legacy(monkeypatch):
    monkeypatch.delenv(names.LEGACY_ENV, raising=False)
    names.clear_cache()
    yield
    names.clear_cache()


@pytest.fixture
def legacy_table(tmp_path, monkeypatch):
    """A local legacy table with made-up names, written in a temporary folder."""
    f = tmp_path / "legacy_names.tsv"
    rows = [
        ("run_type", "old_freeze", "freeze_stack_node"),
        ("column", "old_majflt", "majflt_per_s"),
        ("attribution_token", "shared_old", "psutil_shared"),
        ("attribution_token", "_old_session", "_creation_session"),
        ("json_key", "old_protocol", "protocol"),
        ("json_key", "old_arm", "arm"),
        ("value", "old_ceiling", "ceiling"),
        ("value_regex", r"old wait of (\d+) s", r"wait of \1 s"),
        ("identifier", "old_delay", "message_delay"),
        ("identifier_regex", r"(?<![A-Za-z0-9])oldblock(\d+)(?![A-Za-z0-9])", r"block\1"),
        ("folder_regex", r"^(\d{4}-\d{2}-\d{2})_oldblock(\d+)$", r"\1_block\2"),
        ("json_field_dropped", "anomaly_log.json:anomalies[].console", "(not deposited)"),
        ("dataset", "old_both", "two_robots"),
        ("dataset_reason", "old text", "no aggregated_000.csv"),
        ("dataset_reason_regex", r"old only (\d+) windows", r"only \1 clean windows before the injection"),
    ]
    f.write_text("kind\tlegacy_name\tpublic_name\twhere\tnote\n"
                 + "".join(f"{k}\t{a}\t{b}\ttest\t\n" for k, a, b in rows), encoding="utf-8")
    monkeypatch.setenv(names.LEGACY_ENV, str(f))
    names.clear_cache()
    yield f
    monkeypatch.delenv(names.LEGACY_ENV, raising=False)
    names.clear_cache()


def test_public_table_is_well_formed_and_public(no_legacy):
    rows = names.public_rows()
    assert len(rows) >= 800
    text = "\n".join("\t".join(r.values()) for r in rows)
    assert text.isascii()
    # the public table never names a recording machine or a local path: no absolute path, and no token shaped
    # like a host name with a serial number (letters, a dash, digits and one letter)
    assert not re.search(r"(?<![\w.])/[A-Za-z0-9_.-]+/", text)
    assert not re.search(r"\b[a-z]+-[a-z]*\d+[a-z]\b", text, re.I)
    assert {r["name"] for r in rows if r["kind"] == "machine"} == {"tiago", "tiago_pro", "simulation"}
    for kind in names.kinds():
        assert names.public_names(kind)


def test_the_names_of_the_paper(no_legacy):
    assert [names.label("machine", m) for m in ("tiago", "tiago_pro", "simulation")] == ["TIAGo", "TIAGo Pro",
                                                                                          "simulation"]
    assert {m: names.note("machine", m) for m in names.public_names("machine")} == {
        "tiago": "robot", "tiago_pro": "robot", "simulation": "simulation"}
    assert sorted(names.label("fault_class", c) for c in names.public_names("fault_class")) == [
        "Broken Correlation", "Slow Drift", "Step"]
    launch = {d for d in names.public_names("dataset")
              if not names.note("dataset", d).startswith("not a dataset of the launch")}
    assert launch == {"tiago", "tiago_pro", "simulation", "two_robots", "all_three"}
    assert names.public_names("dataset") - launch == {"shams_tiago", "shams_tiago_pro", "shams_simulation"}
    assert names.label("dataset", "two_robots") == "TIAGo + Pro"
    assert names.label("dataset", "all_three") == "All three"
    assert len(names.public_names("run_type")) == 20
    assert names.note("run_type", "saturate_mem_shadow") == "saturation"
    assert names.label("model", "ridge_cost_on_work_max") == "Ridge regression; cost given work; max node"


def test_strict_lookup_stops_on_unknown_names(no_legacy):
    assert names.run_type("freeze_stack_node") == "freeze_stack_node"
    assert names.column("majflt_per_s") == "majflt_per_s"
    for kind, name in (("run_type", "freeze_stack_nodes"), ("column", "majflt_per_second"),
                       ("attribution_token", "psutil_other"), ("file", "index.csv"), ("dataset", "robots"),
                       ("machine", "tiago_pro_2")):
        with pytest.raises(names.UnknownName):
            names.public(kind, name)
    assert names.public("run_type", "freeze_stack_nodes", strict=False) == "freeze_stack_nodes"


def test_attribution_source_grammar(no_legacy):
    for v in ("cb=lttng_ust|sys=psutil_shared_creation_session", "cb=absent|sys=psutil_exclusive_substring",
              "cb=lttng_ust|sys=absent", "cb=absent|sys=psutil_exclusive_traced"):
        assert names.check_attribution_source(v) == v
    for v in ("cb=lttng_ust|sys=psutil_other", "cb=other|sys=absent", "cb=absent|sys=psutil_shared_session",
              "sys=absent"):
        with pytest.raises(names.UnknownName):
            names.check_attribution_source(v)


def test_json_keys_are_checked(no_legacy):
    doc = {"anomalies": [{"start_ns": 1, "end_ns": 2, "protocol": {"arm": "stack_node"}}]}
    assert names.check_json_keys(doc, "anomaly_log.json") is doc
    with pytest.raises(names.UnknownName):
        names.check_json_keys({"anomalies": [{"start_ns": 1, "made_up_key": 2}]}, "anomaly_log.json")


def test_block_and_run_names(no_legacy):
    assert names.block_folder("2026-11-02_block227") == "2026-11-02_block227"
    with pytest.raises(names.UnknownName):
        names.block_folder("2026-11-02_blk227")
    assert names.block_number("2026-09-19_block120__02_freeze_stack_node") == 120
    assert names.block_number("no block here") is None
    assert names.run_folder("02_saturate_cpu_shadow") == "02_saturate_cpu_shadow"
    with pytest.raises(names.UnknownName):
        names.run_folder("02_saturate_gpu")
    assert names.run_name("2026-09-23_block121__long_clean__test") == "2026-09-23_block121__long_clean__test"


def test_without_the_local_table_nothing_is_translated(no_legacy):
    assert not names.has_legacy_names()
    doc = {"old_protocol": {"old_arm": "old_ceiling"}}
    assert names.translate_json(doc, "anomaly_log.json") == doc
    assert names.attribution_source("cb=lttng_ust|sys=shared_old") == "cb=lttng_ust|sys=shared_old"
    assert names.reason("old text") == "old text"


def test_legacy_names_come_from_a_local_file(legacy_table):
    assert names.has_legacy_names()
    assert names.run_type("old_freeze") == "freeze_stack_node"
    assert names.column("old_majflt") == "majflt_per_s"
    assert names.public("dataset", "old_both") == "two_robots"
    assert names.legacy("run_type", "freeze_stack_node") == "old_freeze"
    assert names.attribution_source("cb=lttng_ust|sys=shared_old_old_session") == \
        "cb=lttng_ust|sys=psutil_shared_creation_session"
    assert names.block_folder("2026-10-04_oldblock159") == "2026-10-04_block159"
    assert names.block_number("2026-10-04_oldblock159__01_old_freeze") == 159
    assert names.run_name("2026-10-04_oldblock159__01_old_freeze__test") == "2026-10-04_block159__01_freeze_stack_node__test"
    doc = {"anomalies": [{"old_protocol": {"old_arm": "old_ceiling", "note": "old wait of 30 s"},
                          "console": "dropped", "command": "run --mode old_delay"}]}
    assert names.translate_json(doc, "anomaly_log.json") == {
        "anomalies": [{"protocol": {"arm": "ceiling", "note": "wait of 30 s"}, "command": "run --mode message_delay"}]}
    assert names.reason("old text") == "no aggregated_000.csv"
    assert names.reason("old only 7 windows") == "only 7 clean windows before the injection"
    assert names.field_value("old_ceiling", "target.saturation.reason") == "ceiling"


def test_a_local_row_must_map_to_a_public_name(tmp_path, monkeypatch):
    f = tmp_path / "bad.tsv"
    f.write_text("kind\tlegacy_name\tpublic_name\twhere\tnote\nrun_type\told_x\tnot_a_public_type\ttest\t\n")
    monkeypatch.setenv(names.LEGACY_ENV, str(f))
    names.clear_cache()
    try:
        with pytest.raises(ValueError):
            names.legacy_rows()
    finally:
        monkeypatch.delenv(names.LEGACY_ENV)
        names.clear_cache()


def test_a_missing_local_file_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setenv(names.LEGACY_ENV, str(tmp_path / "missing.tsv"))
    names.clear_cache()
    try:
        with pytest.raises(FileNotFoundError):
            names.legacy_rows()
    finally:
        monkeypatch.delenv(names.LEGACY_ENV)
        names.clear_cache()


def _scoped_table(tmp_path, monkeypatch, extra=""):
    f = tmp_path / "legacy_scope.tsv"
    f.write_text("kind\tlegacy_name\tpublic_name\twhere\tnote\n"
                 "output_key\told_class\tfault_class\tthe evaluation outputs\t\n"
                 "output_key@data/identity_lane.py\told_class\tnode_class\tthe identity lane\t\n" + extra,
                 encoding="utf-8")
    monkeypatch.setenv(names.LEGACY_ENV, str(f))
    names.clear_cache()


def test_a_row_with_a_scope_holds_for_its_output_only(tmp_path, monkeypatch):
    _scoped_table(tmp_path, monkeypatch)
    try:
        assert names.public("output_key", "old_class") == "fault_class"
        assert names.public("output_key", "old_class", scope="data/identity_lane.py") == "node_class"
        assert names.public("output_key", "old_class", scope="another/module.py") == "fault_class"
        assert names.legacy("output_key", "node_class", scope="data/identity_lane.py") == "old_class"
        assert names.legacy_map("output_key") == {"old_class": "fault_class"}
    finally:
        monkeypatch.delenv(names.LEGACY_ENV)
        names.clear_cache()


def test_a_row_with_a_scope_must_map_to_a_public_name(tmp_path, monkeypatch):
    _scoped_table(tmp_path, monkeypatch, "output_key@data/identity_lane.py\told_key\tnot_a_public_key\tx\t\n")
    try:
        with pytest.raises(ValueError, match="not a public name"):
            names.legacy_rows()
    finally:
        monkeypatch.delenv(names.LEGACY_ENV)
        names.clear_cache()


def test_json_like_keeps_the_form_of_the_source(no_legacy):
    for text in ('{\n  "a": [\n    1,\n    2\n  ],\n  "b": "x"\n}\n', '{"a": [1, 2], "b": "x"}', '{"a":[1,2],"b":"x"}'):
        assert names.json_like(text, json.loads(text)) == text


def test_a_json_text_is_translated_in_the_form_of_its_source(legacy_table):
    text = '{\n    "old_protocol": {\n        "old_arm": "old_ceiling"\n    }\n}\n'
    out = names.translate_json_text(text, "anomaly_log.json")
    assert out == json.dumps({"protocol": {"arm": "ceiling"}}, indent=4) + "\n"
    public = '{"protocol": {"arm": "ceiling"}}'
    assert names.translate_json_text(public, "anomaly_log.json") == public
