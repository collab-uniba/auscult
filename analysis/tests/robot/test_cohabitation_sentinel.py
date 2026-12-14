#!/usr/bin/env python3
"""
Tests of the cohabitation sentinel.

Two arms, two ways of testing them.

Arm B is tested on synthetic CSVs written by hand, one per case: the flat
machine, the cohabitation step at the tail, the same step but explained by the
ROS graph (which must be acquitted), the opposite directions, the memory-only
occupant, the contamination at the head that spoils the calibration. The
synthetic cases serve to pin the RULE; that the rule gives the right verdicts
on the real data is proved by the last tests, which run only if
AUSCULT_SENTINEL_BLOCKS names the folder of the August blocks of the simulation
(15 to 20).

Arm A is tested on the judgement of the sample, not on the sampling: the
function that decides is kept separate from the one that measures on purpose,
so the synthetic cases (RAM growing, CPU moving, load high and rising,
available RAM below the floor) are written without occupying the machine for a
minute. Of the real sampling the fallback without psutil is tested.

The verdict values, the JSON keys and the arm B printed text are interface of
the sentinel (see its header) and are asserted as they are.

Run:
    .venv/bin/python3 -m pytest tests/robot -q
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

from ros2_anomaly.config import REPO_ROOT

# The sentinel is a robot-side script, not a module of the package: it is
# loaded from its file.
_SPEC = importlib.util.spec_from_file_location(
    "cohabitation_sentinel", REPO_ROOT / "robot" / "cohabitation_sentinel.py")
sc = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(sc)

# The checks on real data read the August blocks of the simulation (15 to 20) from the
# folder named by AUSCULT_SENTINEL_BLOCKS, the one that holds the <date>_blocco<N>
# folders. Without it they are skipped.
_BLOCKS = os.environ.get("AUSCULT_SENTINEL_BLOCKS", "").strip()
ARCHIVE = Path(_BLOCKS).expanduser() if _BLOCKS else None
NO_ARCHIVE = ("set AUSCULT_SENTINEL_BLOCKS to the folder of the August blocks of the "
              "simulation (15 to 20) to run the checks on real data")


def _archive_has(*parts: str) -> bool:
    return ARCHIVE is not None and ARCHIVE.joinpath(*parts).is_dir()

HEADER = ("window_start,window_end,window_id,node_name,pid,cb_count,"
          "cb_mean_us,cb_p95_us,pub_count,cpu_pct_mean,rss_mb_mean,"
          "num_threads_mean,vol_ctx_per_s,invol_ctx_per_s,"
          "global_cpu_pct,global_ram_pct,global_ram_avail_mb,"
          "load_avg_1m,load_avg_5m,cpu_freq_ghz")

RAM_TOTAL_MB = 31709.0
NODES = ("/alfa", "/beta", "/gamma")


def _iso(w: int) -> str:
    return f"2026-08-20T10:{(w * 10) // 60:02d}:{(w * 10) % 60:02d}+00:00"


def write_csv(path: Path, windows: int, cpu, ram, rss, cpun,
              load=4.0, nodes=NODES, extra_unknown=False):
    """Synthetic CSV: one row per (window, node), equal machine columns.

    cpu, ram, rss, cpun can be constants or functions of the window.
    rss and cpun are the values PER NODE: the sentinel sums over the nodes.
    """
    def val(x, w):
        return x(w) if callable(x) else x

    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [HEADER]
    for w in range(windows):
        avail = RAM_TOTAL_MB * (1.0 - val(ram, w) / 100.0)
        names = list(nodes) + (["unknown_9999"] if extra_unknown else [])
        for i, node in enumerate(names):
            # the unattributed PID must weigh a lot, so if the sentinel counted
            # it the veto would fire and the test would fail
            r = 5000.0 if node.startswith("unknown_") else val(rss, w)
            c = 400.0 if node.startswith("unknown_") else val(cpun, w)
            rows.append(
                f"{_iso(w)},{_iso(w + 1)},{w},{node},{1000 + i},50,"
                f"12.5,60.0,40,{c:.3f},{r:.3f},"
                f"13.0,400.0,150.0,"
                f"{val(cpu, w):.3f},{val(ram, w):.3f},{avail:.3f},"
                f"{val(load, w):.3f},4.0,3.9")
    path.write_text("\n".join(rows) + "\n")
    return path


def step(low, high, start, end=None):
    """Low value outside [start, end), high inside."""
    def f(w):
        return high if (w >= start and (end is None or w < end)) else low
    return f


def judgement(path, cores=20):
    return sc.judge_windows(sc.Windows(path), cores)


# ═══════════════════════════════════════════════════════════════════════════
# 1. the thresholds are those declared at the head of the file
# ═══════════════════════════════════════════════════════════════════════════

def test_declared_thresholds_do_not_change_silently():
    """The thresholds are a priori: if they change, the date must change too.

    0.53 and 0.90 are the maxima measured on the four clean baselines of
    blocks 15-18; the declared rule is 2 times the maximum, rounded up to the
    half point.
    """
    assert sc.RAM_THRESHOLD_PP == 1.5
    assert sc.CPU_THRESHOLD_PP == 2.0
    assert sc.VETO_SHARE == 0.5
    assert sc.MIN_WINDOWS == 9
    assert sc.SUSPECT_SEVERITY == 1.0 and sc.COHABITED_SEVERITY == 2.0
    assert sc.CALIBRATION_DATE == "2026-08-14"
    assert 2 * 0.53 <= sc.RAM_THRESHOLD_PP and sc.RAM_THRESHOLD_PP < 2 * 0.53 + 0.5
    assert 2 * 0.90 <= sc.CPU_THRESHOLD_PP and sc.CPU_THRESHOLD_PP < 2 * 0.90 + 0.5


# ═══════════════════════════════════════════════════════════════════════════
# 2. arm B, the cases of the rule
# ═══════════════════════════════════════════════════════════════════════════

def test_flat_machine_is_quiet(tmp_path):
    f = write_csv(tmp_path / "a.csv", 92, cpu=29.0, ram=16.6, rss=700.0, cpun=20.0)
    e = judgement(f)
    assert e["verdetto"] == "QUIETA"
    assert e["punteggio"] == 0.0
    assert e["ram_totale_mb"] == pytest.approx(RAM_TOTAL_MB, abs=1.0)


def test_small_noise_stays_quiet(tmp_path):
    """Below threshold it passes: it is the 2.8x and 2.1x margin on the measured clean data."""
    f = write_csv(tmp_path / "a.csv", 92,
                  cpu=step(29.0, 29.9, 60), ram=step(16.6, 17.1, 60),
                  rss=700.0, cpun=20.0)
    e = judgement(f)
    assert e["verdetto"] == "QUIETA"
    assert e["punteggio"] < 1.0


def test_cohabited_tail_like_the_baseline_of_19(tmp_path):
    """RAM and CPU rise together at the tail, the nodes stay still: COABITATA."""
    f = write_csv(tmp_path / "a.csv", 92,
                  cpu=step(29.0, 33.0, 67), ram=step(16.6, 23.3, 67),
                  rss=700.0, cpun=20.0, load=step(6.5, 8.0, 67))
    e = judgement(f)
    assert e["verdetto"] == "COABITATA"
    t = e["tratto"]
    assert t["estensione_da"] == 67 and t["estensione_a"] == 91
    assert t["scarto_ram_pp"] == pytest.approx(6.7, abs=0.01)
    assert t["scarto_cpu_pp"] == pytest.approx(4.0, abs=0.01)
    assert t["veto_grafo_ros"] is False
    assert t["quota_ram_dei_nodi"] == pytest.approx(0.0, abs=0.01)


def test_cohabited_head_spoils_the_calibration_like_20(tmp_path):
    """The contamination at the head is the one that poisons the calibration."""
    f = write_csv(tmp_path / "a.csv", 92,
                  cpu=step(29.0, 36.0, 0, 25), ram=step(26.9, 30.6, 0, 25),
                  rss=700.0, cpun=20.0)
    e = judgement(f)
    assert e["verdetto"] == "COABITATA"
    assert e["tratto"]["estensione_da"] == 0
    assert e["tratto"]["estensione_a"] == 24


def test_intermediate_severity_is_suspect(tmp_path):
    """Between one and two times the threshold it is marked as suspect, not rejected."""
    f = write_csv(tmp_path / "a.csv", 92,
                  cpu=step(29.0, 31.6, 67), ram=step(16.6, 18.6, 67),
                  rss=700.0, cpun=20.0)
    e = judgement(f)
    assert e["verdetto"] == "SOSPETTA"
    assert 1.0 <= e["punteggio"] < 2.0


def test_veto_when_the_ram_belongs_to_the_traced_nodes(tmp_path):
    """If the RSS of the nodes explains the step, it is the measured system.

    Three nodes that grow by 800 MB each make 2400 MB, that is more than half
    of the 2124 MB of extra global RAM: the veto fires.
    """
    f = write_csv(tmp_path / "a.csv", 92,
                  cpu=step(29.0, 33.0, 67), ram=step(16.6, 23.3, 67),
                  rss=step(700.0, 1500.0, 67), cpun=20.0)
    e = judgement(f)
    assert e["verdetto"] == "QUIETA"
    assert e["tratto"]["veto_grafo_ros"] is True
    assert "grafo ROS spiega" in e["tratto"]["motivo"]


def test_veto_when_the_cpu_belongs_to_the_traced_nodes(tmp_path):
    """The injected fault is INSIDE the graph: it is not cohabitation.

    Three nodes that rise by 20 core points each make 60 points, that is 3.0
    machine points on 20 cores: more than half of the 4.0 global points.
    """
    f = write_csv(tmp_path / "a.csv", 92,
                  cpu=step(29.0, 33.0, 67), ram=step(16.6, 23.3, 67),
                  rss=700.0, cpun=step(20.0, 40.0, 67))
    e = judgement(f)
    assert e["verdetto"] == "QUIETA"
    assert e["tratto"]["veto_grafo_ros"] is True
    assert e["tratto"]["quota_cpu_dei_nodi"] >= sc.VETO_SHARE


def test_veto_depends_on_the_logical_cores(tmp_path):
    """The same CPU points of the nodes weigh less on a bigger machine."""
    f = write_csv(tmp_path / "a.csv", 92,
                  cpu=step(29.0, 33.0, 67), ram=step(16.6, 23.3, 67),
                  rss=700.0, cpun=step(20.0, 40.0, 67))
    assert judgement(f, cores=20)["verdetto"] == "QUIETA"       # veto
    assert judgement(f, cores=64)["verdetto"] == "COABITATA"    # no veto


def test_opposite_directions_are_not_cohabitation(tmp_path):
    """An occupant takes memory and cores together, not one up and the other down."""
    f = write_csv(tmp_path / "a.csv", 92,
                  cpu=step(29.0, 24.0, 67), ram=step(16.6, 23.3, 67),
                  rss=700.0, cpun=20.0)
    e = judgement(f)
    assert e["verdetto"] == "QUIETA"
    assert "versi opposti" in e["tratto"]["motivo"]


def test_memory_only_occupant_does_not_reject(tmp_path):
    """The case of run 01 of block 15: 1.4 GB more, CPU and load still.

    Without CPU contention the callback latencies are not affected, and the
    sentinel must not throw away a good recording.
    """
    f = write_csv(tmp_path / "a.csv", 121,
                  cpu=18.0, ram=step(23.2, 27.6, 38), rss=700.0, cpun=20.0)
    e = judgement(f)
    assert e["verdetto"] == "QUIETA"


def test_short_spike_is_not_a_regime(tmp_path):
    """Five spike windows do not make a stretch: the minimum is 9."""
    f = write_csv(tmp_path / "a.csv", 92,
                  cpu=step(29.0, 45.0, 40, 45), ram=step(16.6, 26.0, 40, 45),
                  rss=700.0, cpun=20.0)
    e = judgement(f)
    assert e["verdetto"] == "QUIETA"


def test_too_short_recording_is_undecidable(tmp_path):
    f = write_csv(tmp_path / "a.csv", 12, cpu=29.0, ram=16.6, rss=700.0, cpun=20.0)
    e = judgement(f)
    assert e["verdetto"] == "INDECIDIBILE"
    assert "finestre" in e["motivo"]


def test_unknown_rows_do_not_count_as_graph(tmp_path):
    """Dataset rule: the unattributed PIDs are not nodes.

    If the sentinel counted them, the 5000 MB of unknown_9999 would make the
    veto fire and the cohabited tail would be acquitted.
    """
    f = write_csv(tmp_path / "a.csv", 92,
                  cpu=step(29.0, 33.0, 67), ram=step(16.6, 23.3, 67),
                  rss=700.0, cpun=20.0, extra_unknown=True)
    e = judgement(f)
    assert e["verdetto"] == "COABITATA"
    assert e["nodi_mediani"] == 3


def test_alternative_column_names(tmp_path):
    """The columns are looked up in the data: if the name changes, the sentinel holds."""
    f = tmp_path / "a.csv"
    write_csv(f, 92, cpu=step(29.0, 33.0, 67), ram=step(16.6, 23.3, 67),
              rss=700.0, cpun=20.0)
    text = f.read_text()
    text = (text.replace("global_cpu_pct", "sys_cpu_pct")
                .replace("global_ram_pct", "sys_ram_pct")
                .replace("global_ram_avail_mb", "mem_available_mb")
                .replace("load_avg_1m", "loadavg_1m"))
    f.write_text(text)
    e = judgement(f)
    assert e["verdetto"] == "COABITATA"
    assert "sys_cpu_pct" in e["colonne_macchina_trovate"]


def test_without_machine_columns_it_says_so(tmp_path):
    f = tmp_path / "a.csv"
    write_csv(f, 92, cpu=29.0, ram=16.6, rss=700.0, cpun=20.0)
    f.write_text(f.read_text().replace("global_cpu_pct", "boh"))
    with pytest.raises(ValueError, match="machine columns"):
        sc.Windows(f)


# ═══════════════════════════════════════════════════════════════════════════
# 3. arm B, the surroundings: where it writes, what it writes, how it exits
# ═══════════════════════════════════════════════════════════════════════════

def run_tree(base: Path, name: str, **kw) -> Path:
    """Real structure of a run: <run>/traces/session_XXX/aggregated_000.csv."""
    run = base / name
    write_csv(run / "traces" / "session_20260820_100000" / "aggregated_000.csv", **kw)
    return run


def test_verdict_written_next_to_the_run_not_inside_traces(tmp_path):
    run = run_tree(tmp_path, "00_baseline", windows=92,
                   cpu=step(29.0, 33.0, 67), ram=step(16.6, 23.3, 67),
                   rss=700.0, cpun=20.0)
    rc = sc.main(["--verifica", str(run), "--silenzioso"])
    assert rc == 2
    verdict = run / "coabitazione.json"
    assert verdict.is_file()
    j = json.loads(verdict.read_text())
    assert j["verdetto"] == "COABITATA"
    assert j["versione_sentinella"] == sc.VERSION
    assert j["soglie"]["ram_pp"] == sc.RAM_THRESHOLD_PP
    assert j["tratto"]["estensione_da"] == 67
    assert not (run / "traces" / "coabitazione.json").exists()


def test_whole_block_one_line_per_run(tmp_path, capsys):
    block = tmp_path / "blocco99"
    run_tree(block, "00_baseline", windows=92, cpu=29.0, ram=16.6,
             rss=700.0, cpun=20.0)
    run_tree(block, "01_callback_correlation", windows=92,
             cpu=step(29.0, 33.0, 67), ram=step(16.6, 23.3, 67),
             rss=700.0, cpun=20.0)
    run_tree(block, "02_corr_publish_ratio", windows=92, cpu=18.0, ram=23.2,
             rss=700.0, cpun=20.0)
    rc = sc.main(["--verifica", str(block), "--silenzioso"])
    out = capsys.readouterr().out
    assert rc == 2                       # the worst one rules
    assert "3 run: 2 quiete, 0 sospette, 1 coabitate" in out
    for name in ("00_baseline", "01_callback_correlation", "02_corr_publish_ratio"):
        assert (block / name / "coabitazione.json").is_file()


def test_no_file_does_not_write(tmp_path):
    run = run_tree(tmp_path, "00_baseline", windows=92, cpu=29.0, ram=16.6,
                   rss=700.0, cpun=20.0)
    assert sc.main(["--verifica", str(run), "--niente-file", "--silenzioso"]) == 0
    assert not (run / "coabitazione.json").exists()


def test_short_recording_is_printed_without_exploding(tmp_path, capsys):
    """An INDECIDIBILE verdict has no stretch: the printing must not break."""
    run = run_tree(tmp_path, "00_baseline", windows=12, cpu=29.0, ram=16.6,
                   rss=700.0, cpun=20.0)
    assert sc.main(["--verifica", str(run)]) == 0
    out = capsys.readouterr().out
    assert "INDECIDIBILE" in out and "finestre" in out
    assert json.loads((run / "coabitazione.json").read_text())["verdetto"] == "INDECIDIBILE"


def test_missing_target_exits_three(tmp_path):
    assert sc.main(["--verifica", str(tmp_path / "non_c_e"), "--silenzioso"]) == 3


def test_folder_without_csv_exits_three(tmp_path):
    (tmp_path / "vuota").mkdir()
    assert sc.main(["--verifica", str(tmp_path / "vuota"), "--silenzioso"]) == 3


def test_logical_cores_read_from_the_provenance(tmp_path):
    run = run_tree(tmp_path, "00_baseline", windows=92, cpu=29.0, ram=16.6,
                   rss=700.0, cpun=20.0)
    (run / "provenance_pre.json").write_text(json.dumps(
        {"host": {"hostname": "laptop", "cpu_cores_logical": 20}}))
    n, source = sc.find_logical_cores(run / "traces" / "session_20260820_100000")
    assert n == 20 and source.endswith("provenance_pre.json")
    n, source = sc.find_logical_cores(tmp_path / "altrove")
    assert n == 20 and source == "predefinito dichiarato"


# ═══════════════════════════════════════════════════════════════════════════
# 4. arm A, the gate
# ═══════════════════════════════════════════════════════════════════════════

def make_sample(cpu, ram_used, avail=20000.0, load1=4.0, load15=4.0, n=30):
    def series(x):
        return [x(i) if callable(x) else x for i in range(n)]
    return {"t": list(range(n)), "cpu": series(cpu),
            "ram_usata_mb": series(ram_used), "ram_libera_mb": series(avail),
            "ram_pct": series(30.0), "load1": series(load1),
            "load5": series(load1), "load15": series(load15)}


def ramp(start, end, n=30):
    return lambda i: start + (end - start) * i / (n - 1.0)


def test_gate_quiet_machine():
    e = sc.judge_sample(make_sample(cpu=28.0, ram_used=5300.0))
    assert e["verdetto"] == "QUIETA"
    assert e["bocciature"] == []


def test_gate_ram_growing():
    e = sc.judge_sample(make_sample(cpu=28.0, ram_used=ramp(5300.0, 6400.0)))
    assert e["verdetto"] == "OCCUPATA"
    assert any("RAM occupata cresce" in b for b in e["bocciature"])
    assert e["ram_crescita_mb"] >= sc.A_RAM_MB


def test_gate_ram_going_down_does_not_reject():
    """A process that FREES memory is not an occupant arriving."""
    e = sc.judge_sample(make_sample(cpu=28.0, ram_used=ramp(6400.0, 5300.0)))
    assert e["verdetto"] == "QUIETA"


def test_gate_cpu_not_stationary():
    e = sc.judge_sample(make_sample(cpu=ramp(28.0, 42.0), ram_used=5300.0))
    assert e["verdetto"] == "OCCUPATA"
    assert any("CPU della macchina si sposta" in b for b in e["bocciature"])


def test_gate_high_but_stable_load_passes():
    """The load must be high AND rising: the sim alone already weighs."""
    e = sc.judge_sample(make_sample(cpu=28.0, ram_used=5300.0,
                                    load1=9.5, load15=9.4))
    assert e["verdetto"] == "QUIETA"


def test_gate_high_and_rising_load():
    e = sc.judge_sample(make_sample(cpu=28.0, ram_used=5300.0,
                                    load1=9.9, load15=7.7))
    assert e["verdetto"] == "OCCUPATA"
    assert any("alto E in salita" in b for b in e["bocciature"])


def test_gate_available_ram_floor():
    e = sc.judge_sample(make_sample(cpu=28.0, ram_used=27000.0, avail=4000.0))
    assert e["verdetto"] == "OCCUPATA"
    assert any("RAM libera" in b for b in e["bocciature"])


def test_gate_warn_only_exits_zero(monkeypatch, capsys):
    """The non-blocking mode must print everything and not stop the sitting."""
    def fake_sample(seconds, step=2.0):
        st = make_sample(cpu=28.0, ram_used=ramp(5300.0, 6400.0))
        top = [(90.0, 4242, "cattivo"), (10.0, 7, "buono")]
        return st, top, top, True, float(seconds)
    monkeypatch.setattr(sc, "sample", fake_sample)
    assert sc.main(["--secondi", "4"]) == 2
    assert sc.main(["--secondi", "4", "--avvisa-e-basta"]) == 0
    out = capsys.readouterr().out
    assert "OCCUPATA" in out
    assert "pid 4242" in out and "cattivo" in out   # it says who it is
    assert "Remedy" in out and "OUTSIDE the container" in out
    assert "SALTA_SENTINELLA=1" in out


def test_gate_writes_the_json(monkeypatch, tmp_path):
    def fake_sample(seconds, step=2.0):
        return make_sample(cpu=28.0, ram_used=5300.0), [], [], True, float(seconds)
    monkeypatch.setattr(sc, "sample", fake_sample)
    out = tmp_path / "cancello.json"
    assert sc.main(["--secondi", "4", "--json", str(out)]) == 0
    j = json.loads(out.read_text())
    assert j["verdetto"] == "QUIETA" and j["soglie"]["cpu_pp"] == sc.A_CPU_PP


def test_proc_fallback_without_psutil():
    """Inside the container psutil may be missing: /proc must be enough."""
    reader = sc.ProcReader()
    tot, avail, pct = sc.ProcReader.memory()
    assert tot > 0 and 0.0 <= pct <= 100.0 and avail <= tot
    l1, l5, l15 = sc.ProcReader.load()
    assert l1 >= 0.0 and l15 >= 0.0
    proc = sc.ProcReader.processes()
    assert len(proc) > 0
    pid, name, jif, rss = proc[0]
    assert pid > 0 and isinstance(name, str) and rss >= 0.0
    assert reader.cpu_pct() == reader.cpu_pct() or True   # does not raise


# ═══════════════════════════════════════════════════════════════════════════
# 5. the building blocks
# ═══════════════════════════════════════════════════════════════════════════

def test_worst_stretch_finds_the_step():
    series = [10.0] * 60 + [20.0] * 20
    shift, lo, hi = sc.worst_stretch(series, 9)
    assert shift == pytest.approx(10.0)
    assert lo >= 60 and hi <= 80


def test_worst_stretch_does_not_exceed_half_the_recording():
    series = [10.0] * 20 + [20.0] * 60
    shift, lo, hi = sc.worst_stretch(series, 9)
    assert hi - lo <= len(series) // 2


def test_extension_widens_up_to_the_edge_of_the_disturbance():
    series = [10.0] * 67 + [16.7] * 25
    _, lo, hi = sc.worst_stretch(series, 9)
    assert lo >= 67                       # the stretch sits entirely inside the step
    elo, ehi = sc.extend_stretch(series, lo, hi)
    assert elo == 67 and ehi == 92


# ═══════════════════════════════════════════════════════════════════════════
# 6. the real data, if the archive is there
# ═══════════════════════════════════════════════════════════════════════════

@pytest.mark.skipif(not _archive_has(), reason=NO_ARCHIVE)
@pytest.mark.parametrize("block,run,expected", [
    ("2026-08-12_blocco15", "00_baseline", "QUIETA"),
    ("2026-08-13_blocco16", "00_baseline", "QUIETA"),
    ("2026-08-13_blocco17", "00_baseline", "QUIETA"),
    ("2026-08-13_blocco18", "00_baseline", "QUIETA"),
    ("2026-08-14_blocco19", "00_baseline", "COABITATA"),
    ("2026-08-14_blocco20", "00_baseline", "COABITATA"),
    # the injected fault is INSIDE the graph and must not be confused with cohabitation
    ("2026-08-12_blocco15", "04_corr_thread_leak", "QUIETA"),
    ("2026-08-13_blocco17", "04_corr_thread_leak", "QUIETA"),
    ("2026-08-12_blocco15", "06_cpu_creep", "QUIETA"),
    ("2026-08-13_blocco16", "06_cpu_creep", "QUIETA"),
    ("2026-08-13_blocco18", "06_cpu_creep", "QUIETA"),
    ("2026-08-14_blocco20", "06_cpu_creep", "QUIETA"),
    # the real event straddling two recordings of block 18
    ("2026-08-13_blocco18", "01_callback_correlation", "COABITATA"),
    ("2026-08-13_blocco18", "02_corr_publish_ratio", "COABITATA"),
])
def test_verdicts_on_the_real_data(block, run, expected):
    folder = ARCHIVE / block / run
    if not folder.is_dir():
        pytest.skip(f"{folder} is not there")
    csvp = sc.run_csv(folder)
    assert csvp is not None
    cores, _ = sc.find_logical_cores(csvp.parent)
    e = sc.judge_windows(sc.Windows(csvp), cores)
    assert e["verdetto"] == expected, f"{block}/{run}: {e['punteggio']:.2f}"


@pytest.mark.skipif(not _archive_has("2026-08-14_blocco19"), reason=NO_ARCHIVE)
def test_the_tail_of_19_is_the_documented_one():
    """The investigation says windows 67-91 out of 92: the sentinel must point there."""
    csvp = sc.run_csv(ARCHIVE / "2026-08-14_blocco19" / "00_baseline")
    e = sc.judge_windows(sc.Windows(csvp), 20)
    t = e["tratto"]
    assert t["estensione_da"] >= 60 and t["estensione_da"] <= 75
    assert t["estensione_a"] == 91
    assert t["scarto_rss_nodi_mb"] < 50.0        # the nodes did not grow
    assert t["veto_grafo_ros"] is False


# ═══════════════════════════════════════════════════════════════════════════
# 7. holes found by the adversarial check
#
# The check broke one line at a time and looked whether the tests noticed.
# Nine mutations out of ten were already caught by somebody; one was not, and
# it was precisely the heart of the rule. These tests close that hole and the
# two smaller ones found with it.
# ═══════════════════════════════════════════════════════════════════════════

def test_the_score_is_the_MINIMUM_of_the_two_ratios(tmp_path):
    """The conjunction between RAM and CPU is the rule, not a detail.

    Replacing min with max in the score made none of the 51 tests
    fail, yet it turns the rule from "RAM AND CPU together" into "RAM OR CPU",
    and on the real data it makes three clean runs COABITATA (b15/01, b19/01,
    b19/02) and three more SOSPETTA. Here the case is that of b15/01: the RAM
    moves by almost four points, the CPU by half a point, the two directions
    agree and the ROS graph is still. With min() it is worth 0.3 and passes;
    with max() it would be worth 2.6 and it would be a false alarm on a good
    recording.
    """
    f = write_csv(tmp_path / "a.csv", 121,
                  cpu=step(18.0, 18.45, 39), ram=step(23.2, 27.09, 39),
                  rss=700.0, cpun=20.0)
    e = judgement(f)
    assert e["verdetto"] == "QUIETA"
    seen_unbalanced = False
    for c in e["tratti_esaminati"]:
        if c["veto_grafo_ros"] or c["scarto_ram_pp"] * c["scarto_cpu_pp"] <= 0:
            assert c["punteggio"] == 0.0
            continue
        r = abs(c["scarto_ram_pp"]) / sc.RAM_THRESHOLD_PP
        u = abs(c["scarto_cpu_pp"]) / sc.CPU_THRESHOLD_PP
        assert c["punteggio"] == pytest.approx(min(r, u), abs=0.02)
        if r > 2.0 and u < 0.5:
            seen_unbalanced = True
    assert seen_unbalanced, "the case does not put min() and max() in disagreement"


@pytest.mark.skipif(not _archive_has("2026-08-12_blocco15"), reason=NO_ARCHIVE)
def test_the_run_that_tells_min_from_max_on_the_real_data():
    """b15/01: +3.89 pp of RAM outside the ROS graph, but the CPU stays still.

    It is a good recording and must stay QUIETA. It is also the run on which
    the wrong rule (max instead of min) would show at once.
    """
    csvp = sc.run_csv(ARCHIVE / "2026-08-12_blocco15" / "01_callback_correlation")
    e = sc.judge_windows(sc.Windows(csvp), 20)
    t = e["tratto"]
    assert e["verdetto"] == "QUIETA"
    assert abs(t["scarto_ram_pp"]) / sc.RAM_THRESHOLD_PP > 2.0
    assert e["punteggio"] < 1.0


@pytest.mark.skipif(not _archive_has(), reason=NO_ARCHIVE)
def test_the_calibration_population_still_gives_053_and_090():
    """The thresholds say they come from here: then from here they must come.

    If one day somebody touches worst_stretch, the maxima of the four clean
    baselines change and the rule declared at the head of the file (2 times the
    maximum, rounded to the half point) no longer leads to 1.5 and 2.0. This
    test makes it noticed instead of leaving the header lying.
    """
    import math
    max_ram = max_cpu = 0.0
    seen = 0
    for block in ("2026-08-12_blocco15", "2026-08-13_blocco16",
                  "2026-08-13_blocco17", "2026-08-13_blocco18"):
        folder = ARCHIVE / block / "00_baseline"
        if not folder.is_dir():
            continue
        f = sc.Windows(sc.run_csv(folder))
        lmin = max(sc.MIN_WINDOWS, len(f) // 10)
        max_ram = max(max_ram, abs(sc.worst_stretch(f.ram, lmin)[0]))
        max_cpu = max(max_cpu, abs(sc.worst_stretch(f.cpu, lmin)[0]))
        seen += 1
    if seen < 4:
        pytest.skip("clean baselines missing from the archive")
    assert max_ram == pytest.approx(0.53, abs=0.01)
    assert max_cpu == pytest.approx(0.90, abs=0.01)
    up_to_half_point = lambda x: math.ceil(x * 2.0) / 2.0        # noqa: E731
    assert up_to_half_point(2 * max_ram) == sc.RAM_THRESHOLD_PP
    assert up_to_half_point(2 * max_cpu) == sc.CPU_THRESHOLD_PP


class _FakePsutil:
    """Just enough psutil to make sample() run, with known numbers."""

    class _VM:
        total = 31709 * 1024 * 1024          # bytes, that is 31709 MiB
        available = 20000 * 1024 * 1024      # bytes, that is 20000 MiB
        percent = 36.9

    class _P:
        def __init__(self, pid):
            self.pid = pid
            self.info = {"pid": pid, "name": f"finto{pid}",
                         "memory_info": type("m", (), {"rss": 1024 * 1024 * 1024})()}

        def cpu_times(self):
            return (1.0, 0.5)

    @staticmethod
    def cpu_percent(interval=None):
        return 20.0

    @staticmethod
    def virtual_memory():
        return _FakePsutil._VM()

    @staticmethod
    def process_iter(attrs=None):
        return [_FakePsutil._P(1), _FakePsutil._P(2)]


def test_the_ram_of_arm_A_is_in_MiB_with_psutil(monkeypatch):
    """psutil and /proc must give the SAME number, or A_RAM_MB means two things.

    The collector writes global_ram_avail_mb as vm.available/1024/1024, and
    A_RAM_MB is calibrated on those MiB; the /proc fallback reads MemAvailable in
    KiB and divides by 1024, so MiB too. the psutil road divided by 1e6:
    same name, different unit, 4.9% apart on the threshold depending on which
    of the two roads was taken.
    """
    monkeypatch.setattr(sc, "_psutil", lambda: _FakePsutil)
    history, _cpu, ram, with_psutil, _d = sc.sample(0.02, step=0.01)
    assert with_psutil is True
    assert history["ram_libera_mb"][0] == pytest.approx(20000.0, abs=1.0)
    assert history["ram_usata_mb"][0] == pytest.approx(11709.0, abs=1.0)
    assert ram[0][0] == pytest.approx(1024.0, abs=1.0)   # 1 GiB of RSS = 1024 MiB


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))


# ═══════════════════════════════════════════════════════════════════════════
# 8. the third verdict of arm B: CONTAMINATA
# ═══════════════════════════════════════════════════════════════════════════
# The numbers of the fixtures are those of blocks 23 and 26 of the Pro: statsdcc
# from 0.9 to 27 GB in 40 windows, global RAM at 99%, 351 MB free, and the ROS
# graph veto that keeps the cohabitation score at zero because the culprit is a
# traced node.

def test_declared_contamination_thresholds():
    assert sc.C_RAM_PCT == 80.0
    assert sc.C_RSS_MB == 5000.0
    assert sc.C_AVAIL_MB == 1500.0
    assert sc.CONTAMINATION_DATE == "2026-09-16"
    assert sc.CONTAMINATED_EXIT_CODE == 4


def test_clean_run_is_not_contaminated(tmp_path):
    f = write_csv(tmp_path / "a.csv", 92, cpu=29.0, ram=16.6, rss=700.0, cpun=20.0)
    e = judgement(f)
    assert e["verdetto"] == "QUIETA"
    assert e["verdetto_coabitazione"] == "QUIETA"
    assert e["contaminazione"]["contaminata"] is False
    assert e["contaminazione"]["motivi"] == []
    assert e["contaminazione"]["rss_max_mb"] == pytest.approx(700.0)


def test_statsdcc_at_27_gb_contaminates_even_with_the_veto(tmp_path):
    """The case of 26/03: the global RAM rises by 77 points and the graph veto
    keeps the score at zero, but the machine ran out of memory."""
    f = write_csv(tmp_path / "a.csv", 149,
                  cpu=step(21.0, 36.0, 20, 58), ram=step(21.0, 98.9, 20, 58),
                  rss=step(700.0, 27128.0, 20, 58), cpun=20.0)
    e = judgement(f)
    assert e["verdetto"] == "CONTAMINATA"
    assert e["verdetto_coabitazione"] == "QUIETA"    # the veto did its job
    c = e["contaminazione"]
    assert c["contaminata"] is True
    assert c["finestre_colpite"] == "20-57"
    assert c["n_finestre_colpite"] == 38
    assert c["processo_rss_max"] in NODES
    assert c["rss_max_mb"] == pytest.approx(27128.0)
    assert c["ram_pct_max"] == pytest.approx(98.9)
    assert c["n_finestre_ram_oltre"] == 38
    assert c["n_finestre_libera_sotto"] == 38   # 31709 * 1.1% = 349 MB
    assert len(c["motivi"]) == 3


def test_large_rss_alone_is_enough_as_in_23_02(tmp_path):
    """23/02: statsdcc at 13 GB in the last ten windows, global RAM still at
    69%. The third condition is enough."""
    f = write_csv(tmp_path / "a.csv", 264, cpu=29.0, ram=step(45.0, 68.9, 254),
                  rss=step(700.0, 13413.0, 254), cpun=20.0)
    e = judgement(f)
    assert e["verdetto"] == "CONTAMINATA"
    c = e["contaminazione"]
    assert c["n_finestre_ram_oltre"] == 0
    assert c["n_finestre_libera_sotto"] == 0
    assert c["n_finestre_rss_oltre"] == 10
    assert c["finestre_colpite"] == "254-263"


def test_large_unknown_counts_for_the_contamination(tmp_path):
    """In the veto sum the unknown_ stay out (dataset rule), but a 5 GB process
    without a name weighs on the machine all the same: here the fixture puts
    unknown_9999 at exactly 5000 MB, which does NOT exceed the threshold
    (above, not at least), and the run stays QUIETA."""
    f = write_csv(tmp_path / "a.csv", 92, cpu=29.0, ram=16.6, rss=700.0,
                  cpun=20.0, extra_unknown=True)
    e = judgement(f)
    assert e["verdetto"] == "QUIETA"
    assert e["contaminazione"]["processo_rss_max"] == "unknown_9999"
    assert e["contaminazione"]["rss_max_mb"] == pytest.approx(5000.0)


def test_contaminated_wins_over_cohabited_and_keeps_it(tmp_path):
    f = write_csv(tmp_path / "a.csv", 92,
                  cpu=step(29.0, 33.0, 67), ram=step(16.6, 23.3, 67),
                  rss=step(700.0, 6000.0, 80), cpun=20.0)
    e = judgement(f)
    assert e["verdetto"] == "CONTAMINATA"
    assert e["verdetto_coabitazione"] == "COABITATA"
    assert e["punteggio"] >= sc.COHABITED_SEVERITY


def test_short_contaminated_recording_is_not_undecidable(tmp_path):
    f = write_csv(tmp_path / "a.csv", 12, cpu=29.0, ram=step(16.6, 95.0, 5),
                  rss=700.0, cpun=20.0)
    e = judgement(f)
    assert e["verdetto"] == "CONTAMINATA"
    assert e["verdetto_coabitazione"] == "INDECIDIBILE"


def test_compact_ranges():
    assert sc.ranges([]) == "-"
    assert sc.ranges([5]) == "5"
    assert sc.ranges([20, 21, 22, 30, 41, 42]) == "20-22,30,41-42"


def test_block_with_contaminated_run_exits_four_and_old_lines_stay(tmp_path, capsys):
    block = tmp_path / "blocco26"
    run_tree(block, "00_baseline", windows=92, cpu=29.0, ram=16.6,
             rss=700.0, cpun=20.0)
    run_tree(block, "03_cpu_gradino_nodo_vero", windows=149,
             cpu=step(21.0, 36.0, 20, 58), ram=step(21.0, 98.9, 20, 58),
             rss=step(700.0, 27128.0, 20, 58), cpun=20.0)
    rc = sc.main(["--verifica", str(block), "--silenzioso", "--niente-file"])
    out = capsys.readouterr().out
    assert rc == sc.CONTAMINATED_EXIT_CODE
    assert "2 run: 1 quiete, 0 sospette, 0 coabitate, 1 contaminate" in out
    assert "03_cpu_gradino_nodo_vero     CONTAMINATA  0.00" in out
    assert "20-57" in out
    assert "soglie a priori del 2026-09-16" in out
    # the line of the quiet run is the usual one, space by space
    assert "   00_baseline                  QUIETA       0.00" in out
    # and without contaminated runs the summary does NOT change: no ", 0 contaminate" tail
    block2 = tmp_path / "blocco24"
    run_tree(block2, "00_baseline", windows=92, cpu=29.0, ram=16.6,
             rss=700.0, cpun=20.0)
    run_tree(block2, "01_cpu_creep", windows=92, cpu=29.0, ram=16.6,
             rss=700.0, cpun=20.0)
    sc.main(["--verifica", str(block2), "--silenzioso", "--niente-file"])
    out2 = capsys.readouterr().out
    assert "2 run: 2 quiete, 0 sospette, 0 coabitate\n" in out2
    assert "CONTAMINATA" not in out2 and " contaminate" not in out2
