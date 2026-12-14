"""Tests of the external degrader of real nodes.

What is tested here, and why exactly this.
The parts that can silently ruin a campaign are three: hooking the wrong process,
leaving a node throttled, and declaring successful an injection that did not
bite. They are three things that can be tested without ROS and without privileges, and they
are the ones these tests cover.

The tests that need writable cgroups or NET_ADMIN run only where those exist, and elsewhere
they are skipped stating the reason: a test that pretends to have tested is worse than a test
that is missing.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from ros2_anomaly.config import CONFIGS_DIR, REPO_ROOT
from ros2_anomaly.injection import anomaly_injector
from ros2_anomaly.injection import real_node_degradation as deg

MODULE = Path(deg.__file__).resolve()


# ── tools ───────────────────────────────────────────────────────────────────


@pytest.fixture()
def guinea_pig(tmp_path: Path):
    """A Python process that spins around and takes enough memory not to look
    like a shell: it is the fake target of the tests that touch a real process."""
    code = (
        "import time\n"
        "ballast = bytearray(40*1024*1024)\n"
        "ballast[::4096] = b'x'*len(ballast[::4096])\n"
        "end = time.time() + 120\n"
        "while time.time() < end:\n"
        "    sum(i*i for i in range(20000))\n"
    )
    p = subprocess.Popen([sys.executable, "-c", code],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1.5)
    yield p
    try:
        p.kill()
        p.wait(timeout=5)
    except OSError:
        pass


class FakeProc:
    """Stand-in for /proc in the resolution tests: name, command line, memory."""

    def __init__(self, pid, comm, cmdline, rss_kb):
        self.pid, self.comm, self.cmdline, self.rss_kb = pid, comm, cmdline, rss_kb


def _mount_fake_proc(monkeypatch, processes):
    by_pid = {p.pid: p for p in processes}
    monkeypatch.setattr(deg, "_process_list", lambda: sorted(by_pid))
    monkeypatch.setattr(deg, "_cmdline", lambda pid: by_pid[pid].cmdline)
    monkeypatch.setattr(deg, "_comm", lambda pid: by_pid[pid].comm)
    monkeypatch.setattr(deg, "_rss_kb", lambda pid: by_pid[pid].rss_kb)


# ── 1. resolving node -> pid ────────────────────────────────────────────────


def test_exact_match_beats_substring(monkeypatch):
    """The orchestration shell carries the node name in its own arguments.

    It is the same trap the collector documents in discovery._find_node_pid: a
    naive scan would take the shell and the fault would be attributed to the wrong
    process, that is the ground truth would be false without anybody
    noticing.
    """
    _mount_fake_proc(monkeypatch, [
        FakeProc(10, "python3", "python3 run_one.py --node-name move_group", 50000),
        FakeProc(20, "move_group", "/opt/ros/humble/lib/move_group --ros-args", 300000),
    ])
    pid, match = deg.find_node_pid("/move_group")
    assert pid == 20
    assert match == "esatto"


def test_ros_args_match(monkeypatch):
    _mount_fake_proc(monkeypatch, [
        FakeProc(30, "component_container", "component_container --ros-args -r "
                                            "__node:=amcl", 200000),
    ])
    pid, match = deg.find_node_pid("/amcl")
    assert (pid, match) == (30, "ros_args")


def test_shells_are_discarded(monkeypatch):
    """bash, unbuffer, multilog and ros2 launch are never the node.

 on the TIAGo Pro the SIGSTOP of tf_publisher_drop ended up on the wrapper
    and the run looked successful while the node went on undisturbed.
    """
    _mount_fake_proc(monkeypatch, [
        FakeProc(40, "bash", "bash -c ros2 launch expressive_eyes eyes.launch.py", 4000),
        FakeProc(41, "expressive_eyes", "/opt/pal/lib/expressive_eyes", 120000),
    ])
    pid, _ = deg.find_node_pid("/robot_face/expressive_eyes")
    assert pid == 41


def test_collector_map_wins_over_everything(tmp_path: Path, monkeypatch):
    """node_pid_map.json comes from the rcl_node_init tracepoint, not from a search in
    /proc: when it is there, it is the match to trust."""
    node_map = tmp_path / "node_pid_map.json"
    node_map.write_text(json.dumps({
        "schema_version": 2,
        "nodi": {"/move_group": [
            {"pid": 111, "da_quando_ns": 1, "fino_a_quando_ns": 2, "fonte": "tracepoint_init"},
            {"pid": os.getpid(), "da_quando_ns": 3, "fino_a_quando_ns": None,
             "fonte": "tracepoint_init"},
        ]},
    }))
    _mount_fake_proc(monkeypatch, [
        FakeProc(99, "move_group", "/opt/ros/humble/lib/move_group", 300000)])
    pid, match = deg.find_node_pid("/move_group", node_map)
    assert pid == os.getpid()
    assert match == "mappa_collector"


def test_map_ignores_a_dead_generation(tmp_path: Path, monkeypatch):
    """A closed entry (fino_a_quando_ns not null) is a node reborn elsewhere: using it
    would mean throttling a pid recycled by somebody else."""
    node_map = tmp_path / "node_pid_map.json"
    node_map.write_text(json.dumps({"nodi": {"/x": [
        {"pid": 111, "da_quando_ns": 1, "fino_a_quando_ns": 2}]}}))
    _mount_fake_proc(monkeypatch, [FakeProc(7, "x", "/usr/bin/x", 90000)])
    pid, match = deg.find_node_pid("/x", node_map)
    assert (pid, match) == (7, "esatto")


# ── 2. safety ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("node", [
    "/controller_manager", "/arm_left_controller", "/mobile_base_controller",
    "/pal_safety_node", "/twist_mux", "/emergency_stop",
])
def test_refuses_forbidden_targets(monkeypatch, node):
    monkeypatch.setattr(deg, "in_simulation", lambda: (True, "test"))
    monkeypatch.setattr(deg, "_cmdline", lambda pid: "/opt/ros/lib/something")
    monkeypatch.setattr(deg, "_rss_kb", lambda pid: 200000)
    with pytest.raises(deg.SafetyRefusal, match="vietati"):
        deg.check_target(node, 1234, conferma_robot_fisico=True,
                         consenti_vietato=False)


def test_forbidden_target_is_recognised_from_the_command_line_too(monkeypatch):
    """The node name can be harmless while the process is the controller
    manager: both are checked."""
    monkeypatch.setattr(deg, "in_simulation", lambda: (True, "test"))
    monkeypatch.setattr(deg, "_cmdline",
                        lambda pid: "/opt/ros/humble/lib/controller_manager/ros2_control_node")
    monkeypatch.setattr(deg, "_rss_kb", lambda pid: 200000)
    with pytest.raises(deg.SafetyRefusal):
        deg.check_target("/harmless_name", 1234, conferma_robot_fisico=True,
                         consenti_vietato=False)


def test_forbidden_exemption_does_not_hold_outside_simulation(monkeypatch):
    monkeypatch.setattr(deg, "in_simulation", lambda: (False, "no clue"))
    monkeypatch.setattr(deg, "_cmdline", lambda pid: "/opt/ros/lib/x")
    monkeypatch.setattr(deg, "_rss_kb", lambda pid: 200000)
    with pytest.raises(deg.SafetyRefusal):
        deg.check_target("/head_controller", 1234, conferma_robot_fisico=True,
                         consenti_vietato=True)


def test_outside_simulation_the_switch_is_needed(monkeypatch):
    monkeypatch.setattr(deg, "in_simulation", lambda: (False, "no clue"))
    monkeypatch.setattr(deg, "_cmdline", lambda pid: "/opt/ros/lib/any_node")
    monkeypatch.setattr(deg, "_rss_kb", lambda pid: 200000)
    with pytest.raises(deg.SafetyRefusal, match="conferma-robot-fisico"):
        deg.check_target("/any_node", 1234, conferma_robot_fisico=False,
                         consenti_vietato=False)
    report = deg.check_target("/any_node", 1234,
                              conferma_robot_fisico=True, consenti_vietato=False)
    assert report["simulazione"] is False


def test_refuses_a_too_light_shell(monkeypatch):
    """Below 10 MB it is a wrapper, not a node: throttling it produces nothing and the run
    would come out successful for nothing."""
    monkeypatch.setattr(deg, "in_simulation", lambda: (True, "test"))
    monkeypatch.setattr(deg, "_cmdline", lambda pid: "bash -c start")
    monkeypatch.setattr(deg, "_rss_kb", lambda pid: 3000)
    with pytest.raises(deg.SafetyRefusal, match="guscio"):
        deg.check_target("/something", 1234, conferma_robot_fisico=True,
                         consenti_vietato=False)


# ── 3. ramp ─────────────────────────────────────────────────────────────────


def test_ramp_is_the_dummy_node_ramp():
    """+3 points per minute, that is +0.5 points per 10 s window: it is the shape of
    cpu_creep, the one that sits below the L1 band by construction."""
    assert deg.ramp_intensity(0, 3.0) == 0.0
    assert deg.ramp_intensity(10, 3.0) == pytest.approx(0.5)
    assert deg.ramp_intensity(60, 3.0) == pytest.approx(3.0)
    assert deg.ramp_intensity(1200, 3.0) == pytest.approx(60.0)


def test_ramp_does_not_exceed_the_maximum():
    assert deg.ramp_intensity(100000, 3.0, maximum=40.0) == 40.0


def test_fixed_intensity_switches_off_the_ramp():
    assert deg.ramp_intensity(0, 3.0, fixed=25.0) == 25.0
    assert deg.ramp_intensity(9999, 3.0, fixed=25.0) == 25.0


# ── 4. log format ───────────────────────────────────────────────────────────


def _fake_options(**kw):
    o = deg._parser().parse_args([])
    for k, v in kw.items():
        setattr(o, k, v)
    return o


def test_log_has_the_keys_the_pipeline_reads(tmp_path: Path):
    """build_dataset.anomaly_range_seconds reads anomaly_type, start_ns, end_ns,
    duration_seconds, return_code and target.process_name. If one is missing, the run enters
    no dataset and we notice it when the campaign is over."""
    o = _fake_options(nodo="/move_group", meccanismo="fame_cpu", durata_s=300,
                      braccio="nodo_vero", coppia="creep_01")
    start = time.time_ns()
    rec = deg._record(o, 0, start, start + 300 * 10**9,
                      {"node_name": "/move_group", "process_name": "move_group", "pid": 42},
                      None, {"efficacia": {"criterio": "ok"}})
    for key in ("anomaly_type", "start_ns", "end_ns", "duration_seconds",
                "return_code", "target", "command"):
        assert key in rec, key
    assert rec["target"]["process_name"] == "move_group"
    assert rec["anomaly_type"] == "nodo_vero_fame_cpu"
    assert rec["duration_seconds"] == pytest.approx(300.0)

    path = tmp_path / "anomaly_log.json"
    deg.write_log(path, rec)
    reread = json.loads(path.read_text())
    assert list(reread) == ["anomalies"]
    assert reread["anomalies"][0]["start_ns"] == start


def test_anomaly_name_can_be_overridden():
    """The phase that will plug this degrader into the catalogue must be able to align the
    name without touching this file."""
    o = _fake_options(meccanismo="fame_cpu", tipo_anomalia="creep_nodo_vero")
    assert deg._record(o, 0, 1, 2, None, None, {})["anomaly_type"] == "creep_nodo_vero"


def test_log_declares_arm_and_pair(tmp_path: Path):
    """Without arm and pair the paired comparison cannot be rebuilt, and it is the
    whole point of the experiment."""
    o = _fake_options(braccio="nodo_vero", coppia="creep_01")
    rec = deg._record(o, 0, 1, 2, {"process_name": "x"}, None,
                      {"gemelli": {"braccio": o.braccio, "coppia": o.coppia}})
    assert rec["degrado"]["gemelli"] == {"braccio": "nodo_vero", "coppia": "creep_01"}


def test_an_injection_that_does_not_bite_exits_non_zero(tmp_path: Path, guinea_pig):
    """It is the contract with build_dataset: a non-zero return_code downgrades the run to
    sham control instead of counting it as a positive. Here we degrade with zero intensity,
    that is we do not degrade at all, and expect rc=3."""
    path = tmp_path / "anomaly_log.json"
    rc = deg.main([
        "--pid", str(guinea_pig.pid), "--nodo", "/cavia", "--meccanismo", "declassamento_priorita",
        "--durata-s", "4", "--secondi-riferimento", "1", "--intensita-fissa", "0",
        "--passo-rampa-s", "1", "--log-file", str(path), "--niente-guardiano",
        "--conferma-robot-fisico",
    ])
    rec = json.loads(path.read_text())["anomalies"][0]
    assert rc == rec["return_code"]
    assert rc != 0
    assert rec["degrado"]["efficacia"]["esito"] in ("non_morde", "non_valutata")
    assert rec["degrado"]["efficacia"]["criterio"]


def test_dummy_node_is_frozen_before_taking_the_mechanism_apart():
    """Regression, and not a theoretical one: measured in the container.

    The internal measures of the mechanism live in the object the restore takes apart: the
    throttling counter lives in the cgroup that gets removed, the delayed packets
    live in the qdisc that gets deleted. Read after the restore they always came back
    zero, and the message delay was declared "does not bite" with rc=3 while
    netem had just delayed 57 packets of the talker.
    An efficacy check that rejects successful injections does the same damage as one
    that promotes failed ones: it throws away a campaign.
    """
    class Fake(deg.Mechanism):
        def __init__(self):
            super().__init__(1, deg.Recipe(), _fake_options())
            self.taken_apart = False

        def _live_dummy_node(self):
            return {"pacchetti_ritardati": 0 if self.taken_apart else 57}

        def stop(self):
            self.taken_apart = True

    m = Fake()
    frozen = m.freeze_dummy_node()
    m.stop()
    assert frozen == {"pacchetti_ritardati": 57}
    assert m.probe() == {"pacchetti_ritardati": 57}, \
        "after taking it apart the dummy node must return the snapshot, not zero"


# ── 5. restore ──────────────────────────────────────────────────────────────


def test_restore_sends_sigcont(guinea_pig):
    """The minimal net: if the recipe says the target is stopped, restore
    wakes it up. Without this a node would stay frozen forever."""
    os.kill(guinea_pig.pid, signal.SIGSTOP)
    time.sleep(0.3)
    assert deg._stat_fields(guinea_pig.pid)[2] in ("T", "t")
    deg.restore({"pid": guinea_pig.pid, "manda_cont": True})
    time.sleep(0.3)
    assert deg._stat_fields(guinea_pig.pid)[2] not in ("T", "t")


def test_restore_is_repeatable(guinea_pig):
    """It is called by the finally, by the signal handler and by the guardian: applying it
    three times must not break anything."""
    recipe = {"pid": guinea_pig.pid, "manda_cont": True, "concorrenti": [], "nice_originale": {}}
    for _ in range(3):
        deg.restore(recipe)
    assert deg._alive(guinea_pig.pid)


def test_guardian_restores_if_the_parent_dies(tmp_path: Path, guinea_pig, monkeypatch):
    """The test that matters: the degrader is killed with SIGKILL, which cannot be
    caught, and the target must run again all the same."""
    state = tmp_path / "stato"
    state.mkdir()
    fake_parent = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    recipe = state / "ricetta.json"
    recipe.write_text(json.dumps({"pid": guinea_pig.pid, "manda_cont": True,
                                  "scadenza_ns": time.time_ns() + 60 * 10**9}))
    guardian = subprocess.Popen(
        [sys.executable, str(MODULE), "--guardiano", str(recipe),
         "--pid-padre", str(fake_parent.pid)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        os.kill(guinea_pig.pid, signal.SIGSTOP)
        time.sleep(0.3)
        assert deg._stat_fields(guinea_pig.pid)[2] in ("T", "t")
        fake_parent.kill()
        fake_parent.wait(timeout=5)
        guardian.wait(timeout=15)
        time.sleep(0.3)
        assert deg._stat_fields(guinea_pig.pid)[2] not in ("T", "t"), \
            "the guardian did not wake the target up"
        assert not recipe.exists()
    finally:
        for p in (guardian, fake_parent):
            try:
                p.kill()
            except OSError:
                pass
        try:
            os.kill(guinea_pig.pid, signal.SIGCONT)
        except OSError:
            pass


def test_restore_orphans_empties_the_folder(tmp_path: Path, guinea_pig):
    state = tmp_path / "orfani"
    state.mkdir()
    (state / "ricetta_a.json").write_text(json.dumps({"pid": guinea_pig.pid, "manda_cont": True}))
    os.kill(guinea_pig.pid, signal.SIGSTOP)
    time.sleep(0.2)
    outcomes = deg.restore_orphans(state)
    assert len(outcomes) == 1
    assert list(state.glob("*.json")) == []
    time.sleep(0.2)
    assert deg._stat_fields(guinea_pig.pid)[2] not in ("T", "t")


def test_restore_moves_the_threads_back_too(tmp_path: Path, monkeypatch):
    """In the simulation container the cgroup root is of type "domain threaded",
    the children are born "domain invalid" and cgroup.procs answers EOPNOTSUPP: the migration
    is done by THREAD. The restore must know it, otherwise it moves back zero threads and
    leaves the node throttled inside a cgroup that then cannot even be removed.
    """
    monkeypatch.setattr(deg, "CGROUP_ROOT", tmp_path)
    origin = tmp_path
    (origin / "cgroup.threads").write_text("")
    (origin / "cgroup.procs").write_text("")
    created = tmp_path / "degradatore_999"
    created.mkdir()
    (created / "cpu.max").write_text("5000 100000")
    (created / "cgroup.threads").write_text("101\n102\n103\n")
    (created / "cgroup.procs").write_text("")

    actions = deg.restore({"pid": 0, "cgroup_creato": str(created),
                           "cgroup_origine": "/", "cgroup_a_thread": True})

    assert (origin / "cgroup.threads").read_text() == "103"  # last one written
    assert sum("threads 10" in a for a in actions) == 3
    assert (created / "cpu.max").read_text() == "max"


def test_restore_check_does_not_trust_the_actions(guinea_pig):
    """It looks at the real state of the system, not at the list of what was attempted:
    an action performed is not a proof that it succeeded."""
    recipe = deg.Recipe(pid=guinea_pig.pid)
    assert deg._check_restore(guinea_pig.pid, recipe)["tutto_a_posto"] is True
    os.kill(guinea_pig.pid, signal.SIGSTOP)
    time.sleep(0.3)
    outcome = deg._check_restore(guinea_pig.pid, recipe)
    os.kill(guinea_pig.pid, signal.SIGCONT)
    assert outcome["tutto_a_posto"] is False
    assert any("fermo" in n for n in outcome["note"])


# ── 6. mechanisms on a real process ─────────────────────────────────────────


def test_freezes_really_bite(tmp_path: Path, guinea_pig):
    """Complete, short injection: the target must really come out stopped, the
    log must say so, and at the end the process must run again."""
    path = tmp_path / "anomaly_log.json"
    rc = deg.main([
        "--pid", str(guinea_pig.pid), "--nodo", "/cavia", "--meccanismo", "congelamenti",
        "--durata-s", "6", "--secondi-riferimento", "1", "--passo-rampa-s", "1",
        "--intensita-fissa", "100", "--stop-ms", "200", "--periodo-ms", "500",
        "--log-file", str(path), "--niente-guardiano", "--conferma-robot-fisico",
    ])
    rec = json.loads(path.read_text())["anomalies"][0]
    d = rec["degrado"]
    assert d["meccanismo_effettivo"] == "congelamenti_sigstop"
    assert d["efficacia"]["sonda_meccanismo"]["raffiche_con_stato_T"] > 0
    assert rc == 0, d["efficacia"]["criterio"]
    assert d["ripristino"]["verifica"]["tutto_a_posto"] is True
    time.sleep(0.3)
    assert deg._stat_fields(guinea_pig.pid)[2] not in ("T", "t")
    assert rec["end_ns"] > rec["start_ns"]
    assert 5.0 < rec["duration_seconds"] < 12.0


def test_fallback_to_competitors_is_declared(tmp_path: Path, guinea_pig, monkeypatch):
    """When the quota on the control group cannot be written we must fall back, and the
    fallback must be IN THE LOG: a campaign in which nobody knows which tool bit
    cannot be analysed."""
    monkeypatch.setattr(deg.FameCgroup, "prepare",
                        lambda self, ref: (_ for _ in ()).throw(deg.Fallback("finto: cgroup "
                                                                             "non scrivibile")))
    path = tmp_path / "anomaly_log.json"
    deg.main([
        "--pid", str(guinea_pig.pid), "--nodo", "/cavia", "--meccanismo", "fame_cpu",
        "--durata-s", "6", "--secondi-riferimento", "1", "--passo-rampa-s", "1",
        "--intensita-fissa", "100", "--core-concorrenza", "1",
        "--log-file", str(path), "--niente-guardiano", "--conferma-robot-fisico",
    ])
    d = json.loads(path.read_text())["anomalies"][0]["degrado"]
    assert d["meccanismo_effettivo"] == "fame_cpu_concorrenti"
    assert d["ripiego"] is True
    assert d["ripieghi_tentati"] and "cgroup non scrivibile" in d["ripieghi_tentati"][0]
    assert "limite_dichiarato" in d["parametri"]
    assert d["ripristino"]["verifica"]["tutto_a_posto"] is True


@pytest.mark.skipif(not os.access("/sys/fs/cgroup/cgroup.procs", os.W_OK),
                    reason="cgroup v2 not writable here: the preferred mode cannot "
                           "be tested on this machine")
def test_cpu_starvation_with_cgroup(tmp_path: Path, guinea_pig):
    path = tmp_path / "anomaly_log.json"
    rc = deg.main([
        "--pid", str(guinea_pig.pid), "--nodo", "/cavia", "--meccanismo", "fame_cpu",
        "--durata-s", "8", "--secondi-riferimento", "2", "--passo-rampa-s", "1",
        "--intensita-fissa", "90", "--log-file", str(path),
        "--niente-guardiano", "--conferma-robot-fisico",
    ])
    d = json.loads(path.read_text())["anomalies"][0]["degrado"]
    assert d["meccanismo_effettivo"] == "fame_cpu_cgroup"
    assert rc == 0, d["efficacia"]["criterio"]
    assert d["efficacia"]["sonda_meccanismo"]["nr_throttled_delta"] > 0
    assert not Path(d["parametri"]["cgroup"]).exists(), "the cgroup was not removed"


def test_dry_run_touches_nothing(guinea_pig, capsys, monkeypatch):
    """The environment declares itself simulation because here we test that the dry run
    TOUCHES nothing. That outside the simulation it must refuse instead is tested by
    test_dry_run_does_not_hide_the_physical_robot_refusal."""
    monkeypatch.setattr(deg, "in_simulation", lambda: (True, "test"))
    before = deg._stat_fields(guinea_pig.pid)[2]
    rc = deg.main(["--pid", str(guinea_pig.pid), "--nodo", "/cavia", "--meccanismo", "fame_cpu",
                   "--durata-s", "1200", "--dry-run"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "DRY RUN" in out
    assert "ramp" in out
    assert deg._stat_fields(guinea_pig.pid)[2] == before


def test_missing_target_exits_with_six(tmp_path: Path):
    path = tmp_path / "anomaly_log.json"
    rc = deg.main(["--nodo", "/node_that_really_does_not_exist_12345",
                   "--meccanismo", "fame_cpu", "--durata-s", "2",
                   "--log-file", str(path), "--niente-guardiano",
                   "--conferma-robot-fisico"])
    assert rc == 6
    assert json.loads(path.read_text())["anomalies"][0]["return_code"] == 6


# ── 7. UDP ports, the basis of the message delay ────────────────────────────


def test_reads_the_process_udp_ports():
    """The message delay filters on the target's ports instead of on the whole
    loopback: it is the difference between an injection on a node and a system-wide hammering."""
    code = ("import socket, time\n"
            "s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)\n"
            "s.bind(('127.0.0.1', 0))\n"
            "print(s.getsockname()[1], flush=True)\n"
            "time.sleep(30)\n")
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    try:
        port = int(p.stdout.readline().strip())
        time.sleep(0.3)
        ports = deg.process_udp_ports(p.pid)
        assert port in ports
    finally:
        p.kill()
        p.wait(timeout=5)


# ── 8. the pipeline really reads these logs ─────────────────────────────────
#
# The tests above prove that the keys are there. It is not the same as proving
# that the pipeline uses them: here the REAL FUNCTION of build_dataset is called on the logs
# produced by the degrader and we look at which decision it takes.
# build_dataset is a frozen analysis module and must not be touched: it is only imported.

pd = pytest.importorskip("pandas", reason="pandas is needed to import build_dataset")
try:
    from ros2_anomaly.data.build_dataset import anomaly_range_seconds
except Exception as _e:  # noqa: BLE001
    anomaly_range_seconds = None
    _bd_reason = str(_e)


# The degrader writes the names of the archive (schema 2), and the reader of the deposit accepts them only through a
# private table of legacy names. The real one is not part of the repository: these tests load a fake one with the
# names their records use, and nothing else.
DEGRADER_LEGACY_KEYS = {
    "appaiata": "paired", "attesa_dormita_da": "wait_slept_by", "braccio": "arm",
    "chiavi_di_sonda_omesse": "omitted_dummy_node_keys", "coppia": "pair", "criterio": "criterion",
    "degrado": "degradation", "efficacia": "activation", "modo_posizione": "position_mode",
    "oracolo_di_presenza": "presence_oracle", "posizione_spenta_perche": "position_off_reason",
    "protocollo": "protocol", "sorteggi_ereditati_da": "draws_inherited_from",
}


def _clear_name_caches():
    from ros2_anomaly.data import names
    if hasattr(names, "clear_cache"):
        names.clear_cache()


@pytest.fixture()
def degrader_legacy_names(tmp_path: Path, monkeypatch):
    """A fake private table with the legacy keys of the degrader records, named by AUSCULT_LEGACY_NAMES."""
    table = tmp_path / "legacy_names_of_the_degrader.tsv"
    rows = ["kind\tlegacy_name\tpublic_name\twhere\tnote"]
    rows += [f"json_key\t{k}\t{v}\tanomaly_log.json of the degrader\tfake table of this test"
             for k, v in sorted(DEGRADER_LEGACY_KEYS.items())]
    table.write_text("\n".join(rows) + "\n", encoding="utf-8")
    monkeypatch.setenv("AUSCULT_LEGACY_NAMES", str(table))
    _clear_name_caches()
    yield table
    monkeypatch.delenv("AUSCULT_LEGACY_NAMES")
    _clear_name_caches()


def _fake_test_set(start_ns: int, lead_s: int = 100, n: int = 40):
    """Fake test set whose windows start lead_s before the injection."""
    t0 = start_ns - lead_s * 10**9
    rows = []
    for i in range(n):
        a = pd.Timestamp(t0 + i * 10 * 10**9, unit="ns", tz="UTC")
        rows.append({"window_id": i, "window_start": a.isoformat(),
                     "window_end": (a + pd.Timedelta(seconds=10)).isoformat()})
    return pd.DataFrame(rows)


@pytest.mark.skipif(anomaly_range_seconds is None, reason="build_dataset not importable")
def test_pipeline_derives_the_window_from_the_degrader_log(tmp_path: Path, degrader_legacy_names):
    """The real contract: build_dataset must derive the anomaly window from the
    log this tool writes, without adaptations."""
    o = _fake_options(nodo="/worker", meccanismo="fame_cpu", durata_s=120)
    start = time.time_ns()
    rec = deg._record(o, 0, start, start + 120 * 10**9,
                      {"node_name": "/worker", "process_name": "worker", "pid": 42},
                      None, {"efficacia": {"criterio": "strozzato 1194 volte"}})
    deg.write_log(tmp_path / "anomaly_log.json", rec)

    rng, info = anomaly_range_seconds(tmp_path, _fake_test_set(start))

    assert rng == "100-220", f"the pipeline did not read the window: {info}"
    assert info["anomaly_type"] == "nodo_vero_fame_cpu"
    assert info["target"] == "worker"
    assert info["return_code"] == 0


@pytest.mark.skipif(anomaly_range_seconds is None, reason="build_dataset not importable")
@pytest.mark.parametrize("code", [2, 3, 5])
def test_pipeline_downgrades_a_rejected_injection_to_sham(tmp_path: Path, code, degrader_legacy_names):
    """The most valuable piece: an injection that did not bite must NOT enter as a
    positive to detect, otherwise the recall is computed on an anomaly that is not there.
    The contract is the return_code, and here it is checked on the real function.
    """
    o = _fake_options(nodo="/worker", meccanismo="pressione_memoria", durata_s=120)
    start = time.time_ns()
    rec = deg._record(o, code, start, start + 120 * 10**9,
                      {"process_name": "worker", "pid": 42}, None,
                      {"efficacia": {"criterio": "nessun page fault maggiore"}})
    deg.write_log(tmp_path / "anomaly_log.json", rec)

    rng, info = anomaly_range_seconds(tmp_path, _fake_test_set(start))

    assert rng is None, "a rejected injection entered as a positive to detect"
    assert "sham" in info["reason"]


# ── 9. regressions measured in the field ──────────────────────


def test_dry_run_does_not_hide_the_physical_robot_refusal(guinea_pig, monkeypatch, capsys):
    """The dry run must foresee the refusal, not wrongly reassure.

    It does not pass conferma_robot_fisico=True by default: with that default, on the physical
    robot and without the switch it would say everything is fine, and the refusal would arrive
    only at the real launch, that is at the worst moment, with the session already started.
    """
    monkeypatch.setattr(deg, "in_simulation", lambda: (False, "no clue"))
    rc = deg.main(["--pid", str(guinea_pig.pid), "--nodo", "/cavia", "--dry-run"])
    assert rc == 2
    assert "RIFIUTO" in capsys.readouterr().out

    rc = deg.main(["--pid", str(guinea_pig.pid), "--nodo", "/cavia", "--dry-run",
                   "--conferma-robot-fisico"])
    assert rc == 0


def test_an_unexpected_error_still_writes_the_log(tmp_path: Path, guinea_pig, monkeypatch):
    """If the degrader blows up halfway through the injection the window has ALREADY been degraded.

    Without a record that run is left with a degraded hole and no ground truth,
    that is unusable, and silently so on top of that. The record must come out anyway, with
    a non-zero code and the reason written inside, and the target must be freed again.
    """
    def blow_up(self, intensity, elapsed_s):
        raise RuntimeError("guasto finto del degradatore")

    monkeypatch.setattr(deg.Congelamenti, "update", blow_up)
    path = tmp_path / "anomaly_log.json"
    rc = deg.main([
        "--pid", str(guinea_pig.pid), "--nodo", "/cavia", "--meccanismo", "congelamenti",
        "--durata-s", "6", "--secondi-riferimento", "1", "--passo-rampa-s", "1",
        "--intensita-fissa", "100", "--log-file", str(path),
        "--niente-guardiano", "--conferma-robot-fisico",
    ])
    assert rc != 0
    rec = json.loads(path.read_text())["anomalies"][0]
    assert "guasto finto" in rec["degrado"]["errore"]
    assert rec["start_ns"] > 0 and rec["end_ns"] >= rec["start_ns"]
    assert rec["degrado"]["ripristino"]["verifica"]["tutto_a_posto"] is True
    time.sleep(0.3)
    assert deg._stat_fields(guinea_pig.pid)[2] not in ("T", "t"), "target left stopped"


def test_quota_saturation_is_declared(monkeypatch):
    """Measured in the container: with base 5.79% of a core and floor at 2% the
    quota reaches the minimum at 65% intensity and from there the ramp is FLAT.
    If the log does not say so, whoever analyses attributes to the ramp a shape it did not
    have and reads as "resistance of the node" what is only the floor of the quota.
    """
    written = []
    monkeypatch.setattr(deg, "_write", lambda p, t: written.append((str(p), t)) or True)

    m = deg.FameCgroup.__new__(deg.FameCgroup)
    m.o = _fake_options(quota_minima_frac=0.02, periodo_cgroup_us=100000)
    m.cg = Path("/fake")
    m.base_frac = 0.0579
    m.period_us = 100000
    m.journal = []
    m.saturated_since_s = None
    m.params = {"quota_al_minimo_da_s": None}

    for t, intensity in [(0, 0.0), (30, 30.0), (60, 60.0), (90, 90.0)]:
        m.update(intensity, t)

    assert m.params["quota_al_minimo_da_s"] == 90.0, \
        "the quota saturation did not end up in the log"
    assert m.journal[-1][2] == 2000, "the quota is not at the floor"
    assert m.journal[0][2] == 5790


# ── 10. twin arms: plugging into the shape of the block ────────
#
# Here the degrader is not tested, the PAIRED COMPARISON is. If one of
# these five tests breaks the campaign runs anyway, produces data that
# look good, and the question it was meant to answer stays unanswered.

TARGETS_SIM = CONFIGS_DIR / "faults" / "tiago_pro.yaml"
RUN_BLOCK = REPO_ROOT / "robot" / "run_block.sh"
INJECTOR = Path(anomaly_injector.__file__).resolve()

try:
    from ros2_anomaly.data.build_dataset import SIM_EVALUATION_CATALOG
except Exception:  # noqa: BLE001
    SIM_EVALUATION_CATALOG = None


def _probe_plan(fault_type: str, seed: int, dest: Path) -> Path:
    """The plan of a dummy node, asked to the REAL INJECTOR and not paraphrased."""
    out = subprocess.run(
        [sys.executable, str(INJECTOR), "--type", fault_type,
         "--targets-yaml", str(TARGETS_SIM), "--modo-posizione", "completo",
         "--seme-posizione", str(seed), "--anticipo-s", "240",
         "--coppia", f"prova_{fault_type}", "--piano-json"],
        capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    dest.write_text(out.stdout)
    return dest


def test_twin_inherits_the_three_draws_of_the_dummy_node(tmp_path: Path):
    """It is the whole mechanism of the paired comparison.

    The two rows must differ by ONE thing only, who falls ill. If wait, duration or
    tail differed, the difference between the two rows would also measure where the
    fault falls inside the recording, and it could no longer be attributed to anything.
    """
    plan = _probe_plan("cpu_creep", 424243, tmp_path / "piano.json")
    expected = json.loads(plan.read_text())

    o = _fake_options(nodo="/move_group", meccanismo="fame_cpu",
                      tipo_anomalia="cpu_creep", braccio="nodo_vero",
                      coppia="b99_cpu_creep", protocollo_file=str(plan))
    proto = deg.record_protocol(o)

    for key in ("attesa_s", "durata_degrado_s", "coda_s"):
        assert proto[key] == expected[key], key
    for key in ("attesa_seme", "durata_seme", "coda_seme",
                "seme_posizione_master"):
        assert proto[key] == expected[key], key
    assert proto["gemella_di"] == "cpu_creep"
    assert proto["braccio"] == "nodo_vero"
    assert proto["coppia"] == "b99_cpu_creep"


def test_dummy_node_keys_do_not_end_up_in_the_twin(tmp_path: Path):
    """In the real-node arm there is no dummy node: copying lead, jitter,
    warm-up and self-shutdown ceiling would say something false about this
    recording, and it would be a lie hard to spot because it is plausible."""
    plan = _probe_plan("corr_broken_link", 777, tmp_path / "piano.json")
    o = _fake_options(braccio="nodo_vero", coppia="x", protocollo_file=str(plan))
    proto = deg.record_protocol(o)
    for key in ("anticipo_s", "node_baseline_s", "baseline_jitter_s",
                "baseline_jitter_seed", "baseline_totale_s", "post_run_s"):
        assert key not in proto, f"{key} has no referent in this arm"
    assert "oracolo_di_presenza" in proto
    assert "impossibile per costruzione" in proto["oracolo_di_presenza"]


def test_log_has_the_protocol_field_even_without_a_plan():
    """It is not pedantry: build_dataset.py, which is FROZEN, marks a block as
    collected with the anti-oracle protocol only if ALL its runs declare the field
    "protocollo". A single twin without it, and the whole block loses the right to enter
    the honest P3 pool, baseline included. That is, the twin would not ruin itself,
    it would ruin the other seven recordings, silently."""
    o = _fake_options(braccio="nodo_vero", coppia=None, protocollo_file=None)
    rec = deg._record(o, 0, 1, 2, {"process_name": "move_group"}, None, {})
    assert "protocollo" in rec
    assert rec["protocollo"]["modo_posizione"] == "fisso"
    assert "NON sono appaiate" in rec["protocollo"]["posizione_spenta_perche"]


@pytest.mark.skipif(SIM_EVALUATION_CATALOG is None,
                    reason="build_dataset not importable")
def test_type_written_by_the_twins_is_in_the_frozen_catalogue():
    """build_dataset.py line 1099 discards every sim run whose anomaly_type is not in
    SIM_EVALUATION_CATALOG, which is a frozenset of six names inside a frozen file.
    A twin called creep_nodo_vero would be recorded, transferred and then
    thrown away with a log line, after spending its machine time."""
    yaml = pytest.importorskip("yaml")
    d = yaml.safe_load(TARGETS_SIM.read_text())
    for twin in ("creep_nodo_vero", "corr_link_nodo_vero"):
        cfg = d[twin]
        assert cfg["tipo_anomalia_nel_log"] in SIM_EVALUATION_CATALOG, twin
        # and it must be exactly the one of the dummy node it is paired with, not
        # another name of the catalogue that happens to be in it
        assert cfg["tipo_anomalia_nel_log"] == cfg["gemella_di"], twin
        assert cfg["gemella_di"] in d, f"{twin} points to a dummy node that does not exist"


@pytest.mark.skipif(not RUN_BLOCK.exists(), reason="run_block.sh missing")
def test_run_block_really_pairs_the_two_rows(tmp_path: Path):
    """The test worth more than all the others in this section: run_block.sh, the real one,
    is asked for the plan of a block with the two pairs inside, and we check that the
    twin rows have the same three numbers.

    It is the only way to test the pairing without recording two hours: --list makes the
    real draws, with the real injector, and then exits without touching anything.
    """
    out = subprocess.run(
        ["bash", str(RUN_BLOCK), "99", "--list"],
        capture_output=True, text=True, timeout=300,
        env={**os.environ, "SEME_POSIZIONE": "424242",
             "TIPI": "cpu_creep creep_nodo_vero corr_broken_link corr_link_nodo_vero"})
    assert out.returncode == 0, out.stdout + out.stderr

    numbers = {}
    for line in out.stdout.splitlines():
        fields = line.split()
        if len(fields) >= 5 and fields[0] in ("cpu_creep", "creep_nodo_vero",
                                              "corr_broken_link", "corr_link_nodo_vero"):
            numbers[fields[0]] = fields[1:4]
    assert len(numbers) == 4, f"plan not readable: {out.stdout}"
    assert numbers["cpu_creep"] == numbers["creep_nodo_vero"], \
        "the creep twin does NOT have the draws of its dummy node"
    assert numbers["corr_broken_link"] == numbers["corr_link_nodo_vero"], \
        "the correlation break twin does NOT have the draws of its dummy node"
    # and the two pairs must differ from each other, otherwise the "draw"
    # is a constant and we would not notice
    assert numbers["cpu_creep"] != numbers["corr_broken_link"]


def test_safety_refusal_still_writes_the_log(tmp_path: Path, guinea_pig,
                                             monkeypatch):
    """Same family as the fix on the unexpected error: if degrade
    exits without a log, run_block finds no anomaly_log.json, build_dataset
    discards the run with "ground truth missing" and nowhere is it written WHY
    it was not injected. With the log, instead, the run enters as a sham control and the
    reason for the refusal is in there."""
    monkeypatch.setattr(deg, "_cmdline",
                        lambda pid: "/opt/ros/humble/lib/controller_manager/ros2_control_node")
    path = tmp_path / "anomaly_log.json"
    rc = deg.main(["--pid", str(guinea_pig.pid), "--nodo", "/cavia", "--meccanismo",
                   "congelamenti", "--durata-s", "2", "--log-file", str(path),
                   "--niente-guardiano", "--conferma-robot-fisico"])
    assert rc == 2
    assert path.exists(), "refusal without a log: the run would vanish silently"
    rec = json.loads(path.read_text())["anomalies"][0]
    assert rec["return_code"] == 2
    assert rec["degrado"]["sicurezza"]["rifiutato"] is True
    assert "protocollo" in rec


def test_ros2_run_launcher_does_not_beat_the_node(monkeypatch):
    """Regression measured in the container, not inferred.

    `ros2 run demo_nodes_cpp talker --ros-args -r __node:=nodo_finto_stack` leaves
    TWO processes around: the ros2cli launcher, which is Python, weighs 26 MB (above the shell
    threshold) and has the node name on its command line, and the real node. Before
    this fix the launcher won, with two silent consequences: throttling it
    does not touch the node, and having no UDP port it made the message delay be
    declared impossible on a node that does have ports (7410, 7411, 34311, seen with
    ss inside the container).
    """
    _mount_fake_proc(monkeypatch, [
        FakeProc(10900, "ros2", "/usr/bin/python3 /opt/ros/humble/bin/ros2 run "
                                "demo_nodes_cpp talker --ros-args -r __node:=fake_node",
                 26000),
        FakeProc(10901, "talker", "/opt/ros/humble/lib/demo_nodes_cpp/talker "
                                  "--ros-args -r __node:=fake_node", 13400),
    ])
    pid, match = deg.find_node_pid("/fake_node")
    assert pid == 10901, "it hooked the launcher instead of the node"
    assert match == "ros_args"


def test_actual_wait_overrides_the_plan_wait(tmp_path: Path):
    """In economic and fixed mode the plan's wait is NOT the one the dummy node
    really sleeps: it contains a 0-200 jitter that the injector draws from a seed of its own, and
    the plan computation and the recording are two different draws. run_block reads
    the real wait from the dummy node's log and writes it into the plan before passing it here:
    if this field did not follow it, the manifest would state one wait and the recording would
    contain another, and nobody could notice afterwards."""
    plan = tmp_path / "piano.json"
    plan.write_text(json.dumps({
        "tipo": "corr_broken_link", "modo_posizione": "economico",
        "attesa_s": 654.3, "durata_degrado_s": 300.0, "coda_s": 480.0,
        "attesa_fonte": "registro della run di corr_broken_link"}))
    o = _fake_options(braccio="nodo_vero", coppia="b21_corr_broken_link",
                      protocollo_file=str(plan))
    proto = deg.record_protocol(o)
    assert proto["attesa_s"] == 654.3
    assert proto["attesa_fonte"].startswith("registro della run")
    assert proto["coda_s"] == 480.0


# ── 11. the three fixes from the adversarial acceptance test ───
#
# All three come from a measurement made in the container, not from a reading
# of the code, and all three concern the direction in which it is worse to be wrong:
# declaring successful something that did not happen.


def _fake_starvation(**kw):
    """A FameCgroup assembled by hand, without real cgroups: it only serves to test
    the efficacy verdict, which is the part that decides whether a run enters the
    dataset as a positive or as a sham control."""
    m = deg.FameCgroup.__new__(deg.FameCgroup)
    m.o = _fake_options(**{k: v for k, v in kw.items()
                           if k in ("strozzature_al_s_minime", "quota_minima_frac")})
    m.base_frac = kw.get("base_frac", 0.11)
    m.params = {"intensita_di_saturazione_pct": kw.get("saturation", 81.8)}
    m.journal = [[float(kw.get("seconds", 150)), 100.0, 2000]]
    m._frozen = {"nr_throttled": kw["throttlings"],
                 "nr_throttled_delta": kw["throttlings"],
                 "secondi_di_quota": float(kw.get("seconds", 150)),
                 "strozzature_al_s": kw["throttlings"] / float(kw.get("seconds", 150))}
    return m


def test_a_single_throttling_is_no_longer_a_successful_injection():
    """Measured in the container on /talker_vero, which uses 0.0% of a core:
    3 throttlings in 40 s and CPU from 0.0% to 0.0% gave rc=0, that is a window in which
    nothing had happened entered the dataset as a positive to detect.
    In the paired comparison that fake positive falls entirely on the new arm, that is right
    on the number the experiment exists to measure."""
    m = _fake_starvation(throttlings=3, seconds=40, base_frac=0.11)
    ok, note = m.bites({"cpu_pct": 0.0}, {"cpu_pct": 0.0})
    assert ok is False, f"three throttlings in 40 s declared a success: {note}"
    assert "sotto il fondo" in note


def test_a_real_starvation_stays_successful():
    """The floor must not reject the good injections: on the same bench the ones that
    bit did 1483 and 1494 throttlings in 150 s, that is about 10/s."""
    m = _fake_starvation(throttlings=1483, seconds=150)
    ok, note = m.bites({"cpu_pct": 11.0}, {"cpu_pct": 10.9})
    assert ok is True, note
    assert "9.8" in note or "/s" in note


def test_a_too_light_target_says_so_instead_of_pretending():
    """If the baseline consumption does not exceed the absolute floor of the quota, the ramp
    cannot tighten anything: the saturation intensity is 0 and the mechanism is not
    applicable to that target. Saying it here costs one line, finding it out from the data costs a campaign."""
    m = _fake_starvation(throttlings=3, seconds=40, base_frac=0.02, saturation=0.0)
    ok, note = m.bites({"cpu_pct": 0.0}, {"cpu_pct": 0.0})
    assert ok is False
    assert "saturazione e' 0" in note


def test_delay_without_loss_declares_its_limit():
    """The corr_broken_link dummy node delays nothing: it sends 42% of the messages to the
    consumer (route_frac 0.42) and throws away the rest. A constant delay of 50 ms SHIFTS the
    packets and does not change a count per 10 000 ms window.
    Measured in the container: 2403 delayed packets and the downstream consumer
    steady at exactly 20 msg/s. With --perdita-pct 58 the same consumer went down to
    11.8 msg/s on average. The log must tell the two shapes apart."""
    m = deg.RitardoMessaggi.__new__(deg.RitardoMessaggi)
    m.o = _fake_options(perdita_pct=0.0)
    m._frozen = {"pacchetti_ritardati": 2403, "pacchetti_scartati": 0}
    ok, note = m.bites({}, {})
    assert ok is True
    assert "spostati, non tolti" in note


def test_declared_loss_that_does_not_happen_is_a_failure():
    """With loss on the criterion changes: if netem sees the packets but drops
    none, the filter is not catching the traffic we believed and the twin
    is NOT reproducing the dummy node's fault. It must exit does-not-bite, not rc=0."""
    m = deg.RitardoMessaggi.__new__(deg.RitardoMessaggi)
    m.o = _fake_options(perdita_pct=58.0)
    m._frozen = {"pacchetti_ritardati": 2403, "pacchetti_scartati": 0}
    ok, note = m.bites({}, {})
    assert ok is False, note
    assert "non ne ha scartato nessuno" in note

    m._frozen = {"pacchetti_ritardati": 1615, "pacchetti_scartati": 2252}
    ok, note = m.bites({}, {})
    assert ok is True and "58" in note


def test_loss_survives_the_ramp_updates():
    """`tc qdisc change` REPLACES the netem configuration: if the loss were set
    only at start, the first step of the ramp would silently delete it and the
    log would keep declaring it."""
    m = deg.RitardoMessaggi.__new__(deg.RitardoMessaggi)
    m.o = _fake_options(perdita_pct=58.0, ritardo_jitter_ms=10.0)
    argv = m._netem_args(50.0)
    assert "loss" in argv and "58.00%" in argv
    m.o = _fake_options(perdita_pct=0.0, ritardo_jitter_ms=10.0)
    assert "loss" not in m._netem_args(50.0)


def test_unreadable_plan_is_not_confused_with_a_missing_plan(tmp_path: Path):
    """The case in which the plan is there but broken is the only one in which something went wrong,
    and it was exactly the one in which the log blamed the wrong cause: it said "no
    plan passed" and whoever read the manifest would have looked for a missing option in
    run_block.sh instead of a broken file next to the run."""
    broken = tmp_path / "piano_rotto.json"
    broken.write_text("[anomaly_injector] a log line that ended up in the file\n{}")
    o = _fake_options(braccio="nodo_vero", coppia="b21_cpu_creep",
                      protocollo_file=str(broken))
    proto = deg.record_protocol(o)
    assert "piano_gemella_illeggibile" in proto
    assert "NON si e' potuto leggere" in proto["posizione_spenta_perche"]
    assert proto["appaiata"] is False

    o = _fake_options(braccio="nodo_vero", coppia="b21_cpu_creep", protocollo_file=None)
    proto = deg.record_protocol(o)
    assert "nessun piano" in proto["posizione_spenta_perche"]
    assert proto["appaiata"] is False


def test_a_paired_twin_declares_it_in_a_single_field(tmp_path: Path):
    """Whoever assembles the paired table must be able to filter in one line, without inferring
    the pairing from the presence of three numbers."""
    plan = tmp_path / "piano.json"
    plan.write_text(json.dumps({"tipo": "cpu_creep", "modo_posizione": "completo",
                                "attesa_s": 1297.1, "durata_degrado_s": 1114.3,
                                "coda_s": 732.9}))
    o = _fake_options(braccio="nodo_vero", coppia="b21_cpu_creep",
                      protocollo_file=str(plan))
    proto = deg.record_protocol(o)
    assert proto["appaiata"] is True
    assert proto["gemella_di"] == "cpu_creep"
    o.coppia = None
    assert deg.record_protocol(o)["appaiata"] is False


def test_run_block_passes_the_loss_to_the_correlation_twin():
    """The fix holds only if the value really reaches the degrader: the bridge is
    the MAP of argomenti_gemella in run_block.sh, and the value is in the targets yaml."""
    import yaml
    root = REPO_ROOT
    y = yaml.safe_load((root / "configs/faults/tiago_pro.yaml").read_text())
    assert y["corr_link_nodo_vero"]["perdita_pct"] == 58.0, \
        "the correlation twin would only delay, that is it would inject a fault different from the dummy node's"
    assert abs(y["corr_link_nodo_vero"]["perdita_pct"] / 100.0
               - (1.0 - y["corr_broken_link"]["route_frac"])) < 1e-9, \
        "the twin's loss is no longer the complement of the dummy node's route_frac"
    text = (root / "robot/run_block.sh").read_text()
    assert "('perdita_pct', '--perdita-pct')" in text, \
        "argomenti_gemella does not pass the loss: the value in the yaml would be a dead letter"


# ── the group-stop of a MULTI-THREADED process ─────────────────
#
# Defect found by the adversarial acceptance test while trying the four overt faults on
# a real ROS 2 node inside the container. The efficacy check of the
# freezes read /proc/<pid>/stat ONCE right after os.kill: on a
# single-threaded process T is always seen, on a node with 25 threads and the
# machine busy it is not, because os.kill returns when the signal is queued
# while the group-stop still has to reach all the threads. Measured:
# 15 bursts out of 20 on an idle machine, 10/20 and 13/20 and 13/20 under contention,
# that is below the 80% threshold and therefore rc=3 "does not bite" in three trials out of
# three. build_dataset (frozen, line 486) downgrades a non-zero rc, so
# congelamento_nodo_vero would have produced no positive at all, while the stop
# was really there: CPU of the target from 19.9% to 5.6% and downstream consumer from 21
# to 9.4 messages per second.


def test_state_T_is_waited_for_not_guessed(monkeypatch):
    """The group leader enters T with a few milliseconds of delay: the dummy node
    must wait for it, not reject the injection."""
    reads = {"n": 0}

    def slow_stat(pid):
        reads["n"] += 1
        return ["1", "(cavia)", "R" if reads["n"] < 4 else "T"]

    monkeypatch.setattr(deg, "_stat_fields", slow_stat)
    c = deg.Congelamenti.__new__(deg.Congelamenti)
    c.pid = 1
    c.max_stop_wait_s = 0.0
    assert c._really_stopped() is True
    assert reads["n"] >= 4
    assert 0.0 < c.max_stop_wait_s < deg.Congelamenti.STATE_T_WAIT_S


def test_if_sigstop_never_really_arrives_it_is_still_rejected(monkeypatch):
    """The fix does not loosen the criterion: a target that never
    stops must keep making the dummy node fail, after the declared wait."""
    monkeypatch.setattr(deg, "_stat_fields", lambda pid: ["1", "(cavia)", "R"])
    c = deg.Congelamenti.__new__(deg.Congelamenti)
    c.pid = 1
    c.max_stop_wait_s = 0.0
    t0 = time.monotonic()
    assert c._really_stopped() is False
    assert time.monotonic() - t0 >= deg.Congelamenti.STATE_T_WAIT_S * 0.8


def test_cpu_drop_saves_an_injection_that_bit(monkeypatch):
    """Second proof: if state T was seen few times but the target
    worked much less, the effect is there and the run must not be thrown away."""
    c = deg.Congelamenti.__new__(deg.Congelamenti)
    c.bursts, c.bursts_seen_stopped, c.stopped_time_s = 20, 10, 18.0
    c.max_stop_wait_s = 0.001
    c._frozen = None
    ok, note = c.bites({"cpu_pct": 19.9}, {"cpu_pct": 5.6})
    assert ok is True
    assert "la CPU del bersaglio e' scesa" in note


def test_without_cpu_drop_and_without_state_T_it_is_rejected(monkeypatch):
    """The self-check of the second proof: without any measurable effect the
    verdict stays 'does not bite'."""
    c = deg.Congelamenti.__new__(deg.Congelamenti)
    c.bursts, c.bursts_seen_stopped, c.stopped_time_s = 20, 10, 18.0
    c.max_stop_wait_s = 0.2
    c._frozen = None
    ok, note = c.bites({"cpu_pct": 19.9}, {"cpu_pct": 19.5})
    assert ok is False
    assert "non stanno arrivando dove crediamo" in note


def test_a_too_short_stop_says_why(monkeypatch):
    """Perfect bursts but too light a cycle: the log must tell
    'the recipe is weak' apart from 'the mechanism does not reach'."""
    c = deg.Congelamenti.__new__(deg.Congelamenti)
    c.bursts, c.bursts_seen_stopped, c.stopped_time_s = 20, 20, 0.04
    c.max_stop_wait_s = 0.002
    c._frozen = None
    ok, note = c.bites({"cpu_pct": 16.7}, {"cpu_pct": 17.2})
    assert ok is False
    assert "fermo totale" in note


def test_the_loop_uses_the_waiting_dummy_node(monkeypatch):
    """It is not enough that _really_stopped exists: the LOOP must use it.

    With the single read of before this test fails, because the group leader
    enters T after three reads and the first burst would come out unseen.
    """
    import threading
    delay = {"n": 0}

    def slow_stat(pid):
        delay["n"] += 1
        return ["1", "(cavia)", "R" if delay["n"] % 4 else "T"]

    monkeypatch.setattr(deg, "_stat_fields", slow_stat)
    monkeypatch.setattr(deg.os, "kill", lambda pid, sig: None)

    c = deg.Congelamenti.__new__(deg.Congelamenti)
    c.pid = 1
    c.stop_s, c.period_s = 0.05, 0.10
    c.intensity = 100.0
    c.bursts = c.bursts_seen_stopped = 0
    c.stopped_time_s = 0.0
    c.max_stop_wait_s = 0.0
    c._stop_evt = threading.Event()
    th = threading.Thread(target=c._loop, daemon=True)
    th.start()
    time.sleep(0.8)
    c._stop_evt.set()
    th.join(timeout=2)
    assert c.bursts >= 3
    assert c.bursts_seen_stopped == c.bursts, \
        "the loop reads the state only once: slow bursts are not seen"


# ── 12. the drawn target ─────────────────────────────────────────────────────
#
# The injector draws the target and writes it into the plan; the degrader
# copies it into the record and refuses a --nodo that does not coincide.
# Without the refusal a BERSAGLIO_GEMELLE forgotten in the environment would
# hit /move_group while the manifest says /hri_face_detect, and the runs would
# measure the wrong thing.

TARGETS_TIAGO = CONFIGS_DIR / "faults" / "tiago.yaml"


def _overt_plan(fault_type: str, seed: int, dest: Path) -> Path:
    """The plan of an overt fault of the TIAGo, asked to the real injector."""
    out = subprocess.run(
        [sys.executable, str(INJECTOR), "--type", fault_type,
         "--targets-yaml", str(TARGETS_TIAGO), "--modo-posizione", "completo",
         "--seme-posizione", str(seed), "--anticipo-s", "240", "--piano-json"],
        capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    dest.write_text(out.stdout)
    return dest


def test_the_drawn_target_reaches_the_record(tmp_path: Path):
    plan = _overt_plan("congelamento_nodo_vero", 2001, tmp_path / "piano.json")
    expected = json.loads(plan.read_text())
    assert expected["bersaglio_nodo"] in expected["bersaglio_candidati"]
    o = _fake_options(nodo=expected["bersaglio_nodo"], meccanismo="congelamenti",
                      braccio="nodo_vero", coppia=None, protocollo_file=str(plan))
    proto = deg.record_protocol(o)
    for key in ("bersaglio_nodo", "bersaglio_seme", "bersaglio_candidati"):
        assert proto[key] == expected[key], key
    assert deg.diverging_target(o, proto) is None
    # the leading slash does not count, as in _collector_map
    o.nodo = expected["bersaglio_nodo"].lstrip("/")
    assert deg.diverging_target(o, proto) is None


def test_without_a_draw_the_record_does_not_change(tmp_path: Path):
    """A plan without bersagli_ammessi (the catalogue of the TIAGo Pro) carries
    no new key, and the degrader has nothing to compare."""
    plan = _probe_plan("cpu_creep", 424243, tmp_path / "piano.json")
    o = _fake_options(nodo="/move_group", braccio="nodo_vero", coppia="x",
                      protocollo_file=str(plan))
    proto = deg.record_protocol(o)
    assert not any(k.startswith("bersaglio_") for k in proto)
    assert deg.diverging_target(o, proto) is None


def test_a_node_other_than_the_draw_is_refused_in_the_dry_run(tmp_path: Path, guinea_pig, capsys,
                                                               monkeypatch):
    monkeypatch.setattr(deg, "in_simulation", lambda: (True, "test"))
    plan = tmp_path / "piano.json"
    plan.write_text(json.dumps({"tipo": "congelamento_nodo_vero",
                                "modo_posizione": "completo", "attesa_s": 900.0,
                                "durata_degrado_s": 40.0, "coda_s": 300.0,
                                "bersaglio_nodo": "/hri_face_detect",
                                "bersaglio_seme": 12345,
                                "bersaglio_candidati": ["/analyzers", "/hri_face_detect"]}))
    rc = deg.main(["--pid", str(guinea_pig.pid), "--nodo", "/move_group",
                   "--meccanismo", "congelamenti", "--durata-s", "40",
                   "--protocollo-file", str(plan), "--dry-run"])
    out = capsys.readouterr().out
    assert rc == 2
    assert "RIFIUTO" in out and "/hri_face_detect" in out
    # and with the right node the position line says who the target is
    rc = deg.main(["--pid", str(guinea_pig.pid), "--nodo", "/hri_face_detect",
                   "--meccanismo", "congelamenti", "--durata-s", "40",
                   "--protocollo-file", str(plan), "--dry-run"])
    out = capsys.readouterr().out
    assert rc == 0, out
    line = next(r for r in out.splitlines() if r.strip().startswith("position"))
    assert "target /hri_face_detect (seed 12345, among 2)" in line


def test_a_node_other_than_the_draw_writes_the_record_and_touches_nothing(
        tmp_path: Path, guinea_pig):
    plan = tmp_path / "piano.json"
    plan.write_text(json.dumps({"tipo": "cpu_impulso_nodo_vero",
                                "modo_posizione": "completo",
                                "bersaglio_nodo": "/led_manager_node",
                                "bersaglio_seme": 7,
                                "bersaglio_candidati": ["/led_manager_node"]}))
    path = tmp_path / "anomaly_log.json"
    before = deg._stat_fields(guinea_pig.pid)[2]
    rc = deg.main(["--pid", str(guinea_pig.pid), "--nodo", "/cavia", "--meccanismo",
                   "congelamenti", "--durata-s", "2", "--log-file", str(path),
                   "--protocollo-file", str(plan), "--niente-guardiano",
                   "--conferma-robot-fisico"])
    assert rc == 2
    rec = json.loads(path.read_text())["anomalies"][0]
    assert rec["return_code"] == 2
    assert rec["target"] is None
    assert rec["degrado"]["configurazione"]["rifiutato"] is True
    assert rec["protocollo"]["bersaglio_nodo"] == "/led_manager_node"
    assert deg._stat_fields(guinea_pig.pid)[2] == before
