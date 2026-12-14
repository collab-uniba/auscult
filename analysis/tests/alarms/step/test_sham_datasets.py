"""Tests of the builder of the sham datasets on a small synthetic deposit: the choice of the shams and the blocks from
the two tables, the sham run turned into a run with a fault, the long cleans whose median does not count the shams,
the P1 leg of the simulation, the boots, and the registers that make the dataset read as a launch dataset."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from ros2_anomaly.data import build_dataset as bd
from ros2_anomaly.data import build_sham_datasets as bs
from ros2_anomaly.data import names

COLUMNS = ("window_start,window_end,window_id,node_name,pid,cb_count,cb_mean_us,cb_p95_us,pub_count,cpu_pct_mean,"
           "rss_mb_mean,num_threads_mean,vol_ctx_per_s,invol_ctx_per_s,attribution_source,generation")
EXCLUSIVE = "cb=lttng_ust|sys=psutil_exclusive"
BLOCKS_HEADER = "machine\tblock\tfolder\tboot\trole\tstratum"
RUNS_HEADER = "machine\tblock\tboot\trole\trun\ttype\tfamily\toutcome\tkept_by_analysis\treason_not_kept"
BASELINE_WINDOWS = 120
RUN_WINDOWS = 60
FAULT_OF = {11: 30, 12: 34, 16: 38, 17: 42}       # block -> window where its fault run starts
SHAM_OF = {10: 40, 11: 44}                        # block -> window where its sham starts


@pytest.fixture(autouse=True)
def public_names_only(monkeypatch):
    monkeypatch.delenv(names.LEGACY_ENV, raising=False)
    for v in ("BOOT_PERIMETER", "LAUNCH_REGISTRY", "PERIMETER_TEST_MODE"):
        monkeypatch.delenv(v, raising=False)
    names.clear_cache()
    yield
    names.clear_cache()


def _t0(block: int) -> int:
    """Start of the recordings of a block, in ns: one day per block."""
    return bd.ns_of(f"2026-08-{block:02d}T10:00:00+00:00")


def _iso(t0: int, w: int) -> str:
    s = t0 // 10**9 + 10 * w
    from datetime import datetime, timezone
    return datetime.fromtimestamp(s, timezone.utc).isoformat()


def _csv(path: Path, t0: int, windows: int, cpu: float) -> None:
    lines = [COLUMNS]
    for w in range(windows):
        for node, pid in (("/amcl", 777), ("/move_group", 900)):
            lines.append(f"{_iso(t0, w)},{_iso(t0, w + 1)},{w},{node},{pid},5,12.5,60.0,10,{cpu + w % 7},100.0,13.0,"
                         f"400.0,150.0,{EXCLUSIVE},0")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def _provenance(run: Path, boot_epoch: float) -> None:
    captured = "2026-09-01T12:00:00+00:00"
    run.mkdir(parents=True, exist_ok=True)
    (run / "provenance_pre.json").write_text(json.dumps(
        {"captured_at": captured, "host": {"uptime_s": bd.ns_of(captured) / 1e9 - boot_epoch, "cpu_cores_logical": 16}}))


def _anomaly(run: Path, t0: int, start_w: int, sham: bool) -> None:
    start = t0 + start_w * 10 * 10**9
    a = {"anomaly_type": bs.SHAM_TYPE if sham else "node_cpu_runaway", "return_code": 3 if sham else 0,
         "duration_seconds": 120, "start_ns": start, "end_ns": start + 120 * 10**9}
    if sham:
        a.update(target={"node_name": "/move_group", "process_name": "move_group"},
                 command="real_node_degradation --node /move_group --mechanism cpu_starvation --duration-s 120",
                 degradation={"mechanism": "cpu_starvation", "effective_mechanism": "sham_no_mechanism",
                              "fallback": False, "sham": True,
                              "parameters": {"sham": True, "declared_mechanism": "cpu_starvation"},
                              "activation": {"outcome": "sham_declared"}})
    else:
        a["target"] = {"process_name": "amcl"}
    (run / "anomaly_log.json").write_text(json.dumps({"anomalies": [a]}))


def _deposit(tmp_path: Path, machine: str = "tiago") -> Path:
    """Blocks 10 and 11 hold a sham (11 also a fault run), 12, 16 and 17 a fault run; 13 has no baseline, 14 a
    saturation, 15 the boot of 12, 18 is never reached; 9 is sealed and holds a sham. Only the chosen blocks have
    folders that can be read: 14 has an aggregate with a column that is not public, which stops any reading."""
    root = tmp_path / "deposit"
    root.mkdir()
    boot = {n: 1_788_000_000.0 + 86_400 * n for n in range(9, 19)}
    boot[15] = boot[12]
    blocks = [BLOCKS_HEADER, f"{machine}\t9\t{machine}/2026-08-09_block9\tboot_{int(boot[9])}\tsealed\tstep"]
    runs = [RUNS_HEADER, f"{machine}\t9\tboot_{int(boot[9])}\tsealed\t01_{bs.SHAM_TYPE}\t{bs.SHAM_TYPE}\tsham\tsham_ok\tyes\t"]
    for n in range(10, 19):
        folder = f"{machine}/2026-08-{n:02d}_block{n}"
        b = f"boot_{int(boot[n])}"
        blocks.append(f"{machine}\t{n}\t{folder}\t{b}\tdevelopment\tstep")
        kinds = []
        if n != 13:
            kinds.append(("00_baseline", "baseline", "baseline", "ok"))
        if n == 14:
            kinds.append(("01_saturate_cpu", "saturate_cpu", "saturation", "ok"))
        elif n in SHAM_OF and n not in FAULT_OF:
            kinds.append((f"01_{bs.SHAM_TYPE}", bs.SHAM_TYPE, "sham", "sham_ok"))
        else:
            kinds.append(("01_node_cpu_runaway", "node_cpu_runaway", "abrupt", "ok"))
            if n in SHAM_OF:
                kinds.append((f"02_{bs.SHAM_TYPE}", bs.SHAM_TYPE, "sham", "sham_ok"))
        for run, kind, family, outcome in kinds:
            runs.append(f"{machine}\t{n}\t{b}\tdevelopment\t{run}\t{kind}\t{family}\t{outcome}\tyes\t")
        if n in (10, 11, 12, 16, 17):
            t0 = _t0(n)
            _csv(root / folder / "00_baseline" / "traces" / "s0" / "aggregated_000.csv", t0, BASELINE_WINDOWS, 1.0)
            _provenance(root / folder / "00_baseline", boot[n])
            for run, kind, _, _ in kinds[1:]:
                r = root / folder / run
                _csv(r / "traces" / "s1" / "aggregated_000.csv", t0, RUN_WINDOWS, 2.0)
                _provenance(r, boot[n])
                sham = kind == bs.SHAM_TYPE
                _anomaly(r, t0, SHAM_OF[n] if sham else FAULT_OF[n], sham)
    bad = root / f"{machine}/2026-08-14_block14/00_baseline/traces/s0/aggregated_000.csv"
    bad.parent.mkdir(parents=True)
    bad.write_text("window_start,not_a_public_column\n")
    (root / "blocks.tsv").write_text("\n".join(blocks) + "\n")
    (root / "runs.tsv").write_text("\n".join(runs) + "\n")
    return root


def test_the_choice_comes_from_the_two_tables(tmp_path):
    c = bs.choose(_deposit(tmp_path), "tiago")
    assert c["shams"] == [f"2026-08-10_block10__01_{bs.SHAM_TYPE}", f"2026-08-11_block11__02_{bs.SHAM_TYPE}"]
    assert c["blocks"] == [f"2026-08-{n:02d}_block{n}" for n in (10, 11, 12, 16, 17)]
    assert c["added"] == [12, 16, 17]
    assert c["left_out"] == {13: "no baseline", 14: "saturation", 15: "boot already present"}
    assert c["boots"] == bs.MIN_BOOTS


def test_too_few_boots_stop_the_choice(tmp_path):
    root = _deposit(tmp_path)
    t = root / "blocks.tsv"
    t.write_text("\n".join(x for x in t.read_text().splitlines() if "\t17\t" not in x and "\t18\t" not in x) + "\n")
    with pytest.raises(SystemExit, match="only 4 boots"):
        bs.choose(root, "tiago")


def test_the_sham_becomes_a_run_with_a_fault(tmp_path):
    root = _deposit(tmp_path)
    man = bs.build(root, tmp_path / "out", "tiago")
    key = f"2026-08-10_block10__01_{bs.SHAM_TYPE}"
    e = man["runs"][key]
    assert e["recorded_sham"] is True and e["sham"] is False
    assert e["range_seconds"] == f"{SHAM_OF[10] * 10}-{SHAM_OF[10] * 10 + 120}"
    assert e["imitated_mechanism"] == "cpu_starvation" and e["recorded_command"].startswith("real_node_degradation")
    assert e["protocols"] == ["P0", "P1"] and e["n_pre_windows"] == SHAM_OF[10]
    assert man["sham_dataset"]["shams_as_runs"] == [key, f"2026-08-11_block11__02_{bs.SHAM_TYPE}"]
    fault = man["runs"]["2026-08-11_block11__01_node_cpu_runaway"]
    assert "recorded_sham" not in fault and fault["n_pre_windows"] == FAULT_OF[11]
    out = tmp_path / "out" / "shams_tiago" / "root" / "shams_tiago"
    meta = json.loads((out / "P1" / key / "meta.json").read_text())
    assert meta["baseline_session"] == "sessions/2026-08-10_block10__baseline"
    assert meta["anomaly"]["time_range_seconds"] == e["range_seconds"]


def test_the_median_of_the_long_cleans_does_not_count_the_shams(tmp_path):
    man = bs.build(_deposit(tmp_path), tmp_path / "out", "tiago")
    med = float(sorted(FAULT_OF.values())[1] + sorted(FAULT_OF.values())[2]) / 2
    R = math.ceil(0.6 * med - 1e-9)
    lc = man["sham_dataset"]["long_cleans"]
    assert (lc["median_n_pre"], lc["R"], lc["n_pre"]) == (med, R, 36)
    e = man["runs"]["2026-08-12_block12__long_clean"]
    assert e["long_clean"] and e["n_pre_windows"] == 36 and e["reference_windows"] == R
    assert e["judged_windows"] == BASELINE_WINDOWS - R and e["runs_in_median"] == len(FAULT_OF)
    assert sorted(k for k in man["runs"] if k.endswith("__long_clean")) == \
        [f"2026-08-{n:02d}_block{n}__long_clean" for n in (10, 11, 12, 16, 17)]


def test_boots_folds_and_registers(tmp_path, monkeypatch):
    from ros2_anomaly.orchestration.launch import fold_assignment as AF
    from ros2_anomaly.orchestration.launch import perimeter as P
    man = bs.build(_deposit(tmp_path), tmp_path / "out", "tiago")
    top = tmp_path / "out" / "shams_tiago"
    folds = json.loads((top / "root" / "shams_tiago" / "folds.json").read_text())
    assert len(folds) == 5 and all(len({k.split("__")[0] for k in v}) == 1 for v in folds.values())
    assert man["sham_dataset"]["logical_cores"] == 16
    assert (top / "archive" / "tiago" / "blocks" / "2026-08-10_block10" / "00_baseline" / "provenance_pre.json").is_file()
    per = json.loads((top / "registers" / "boot_perimeter.json").read_text())
    dev = per["machines"]["tiago"]["development"]
    assert [v["block"] for v in dev] == [10, 11, 12, 16, 17] and {v["stratum"] for v in dev} == {"long_clean"}
    monkeypatch.setenv("BOOT_PERIMETER", str(top / "registers" / "boot_perimeter.json"))
    monkeypatch.setenv("LAUNCH_REGISTRY", str(top / "registers" / "launch_registry.json"))
    monkeypatch.setenv("PERIMETER_TEST_MODE", "1")
    fa = json.loads((top / "registers" / "fold_assignment.json").read_text())
    anchored = P.check_assignment(fa)
    assert anchored["assignment_sha256"] == fa["content_sha256"]
    assert sorted(fa["machines"]["tiago"]["fold"].values()) == list(range(AF.K))
    sealed = json.loads((top / "registers" / "sealed.json").read_text())
    assert sealed["configurations"]["shams_tiago"]["run"] == []


def test_the_simulation_takes_p1_from_the_closest_other_block(tmp_path):
    man = bs.build(_deposit(tmp_path, "simulation"), tmp_path / "out", "simulation")
    e = man["runs"][f"2026-08-11_block11__02_{bs.SHAM_TYPE}"]
    assert e["p1_reference"] == "2026-08-10_block10__baseline"
    assert e["machine_class"] == "simulation" and e["anti_oracle_protocol"] is False
    assert man["runs"]["2026-08-17_block17__01_node_cpu_runaway"]["p1_reference"] == "2026-08-16_block16__baseline"


def test_the_builder_never_writes_over_a_dataset(tmp_path):
    root = _deposit(tmp_path)
    bs.build(root, tmp_path / "out", "tiago")
    with pytest.raises(SystemExit, match="never writes over"):
        bs.build(root, tmp_path / "out", "tiago")
