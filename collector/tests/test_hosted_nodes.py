"""Tests of the "PID of hosted nodes" work (config section `discovery`).

They cover, without ROS 2 and without a robot (fake CLI + fake _find_node_pid, in the style of test_honesty.py):
  - attribution declared via config: the component inherits the PID of the right host, with match_kind "ospitato:<process>" and history in node_pid_map.json;
  - host without a PID (or dead): the node stays without one and the warning stays;
  - the exact match always wins over the hosted one;
  - section absent: one warning per unmatched node at every cycle (checked with caplog);
  - section present: warning once per node, declared unattributable marked once and never again, summary every N cycles;
  - pid_count sees the new shared ones: rows with sys=psutil_condiviso;
  - closing summary in session_info.json (attribuzione_pid), only with the section present.

Run with: PYTHONPATH=src python3 -m pytest tests/test_hosted_nodes.py -v
"""

import copy
import json
import logging
from datetime import datetime, timezone

from ros2_collector import discovery
from ros2_collector.config import DEFAULT_CONFIG, load_config
from ros2_collector.discovery import (discover_ros2_nodes_fallback,
                                      attribution_summary)
from ros2_collector.state import SharedState
from ros2_collector.window_flusher import WindowFlusher


# ═══════════════════════════════════════════════════════════
# Fake scene: CLI and /proc without ROS
# ═══════════════════════════════════════════════════════════

class CliResult:
    """Fake result of `ros2 node list`."""

    def __init__(self, nodes):
        self.returncode = 0
        self.stdout = "\n".join(nodes) + "\n"
        self.stderr = ""


def config_with_discovery(**fields):
    """Default config plus the discovery section (already normalised)."""
    c = copy.deepcopy(DEFAULT_CONFIG)
    d = {"ospiti": {}, "ospitati_ignoti": [], "riepilogo_ogni_cicli": 30}
    d.update(fields)
    c["discovery"] = d
    return c


def prepare(monkeypatch, nodes, pid_per_node, config=None):
    """Set up the scene: node list from the fake CLI, fake /proc.

    pid_per_node: name -> (pid, match_kind) for the nodes the fake _find_node_pid must find; the others stay (None, None).
    """
    state = SharedState(config or copy.deepcopy(DEFAULT_CONFIG))
    monkeypatch.setattr(discovery.subprocess, "run",
                        lambda *a, **k: CliResult(nodes))
    monkeypatch.setattr(
        discovery, "_find_node_pid",
        lambda node_name, procs=None: pid_per_node.get(node_name,
                                                       (None, None)))
    return state


def pid_warnings(caplog, node):
    return [r for r in caplog.records
            if r.levelno == logging.WARNING
            and r.getMessage() == f"Could not find PID for node {node}"]


# ═══════════════════════════════════════════════════════════
# Attribution declared via config
# ═══════════════════════════════════════════════════════════

class TestHostAttribution:
    HOSTS = {"/controller_manager": ["/head_controller", "/arm_*_controller",
                                     "/*_gravity_compensation_controller"]}

    def test_component_inherits_the_host_pid(self, monkeypatch):
        state = prepare(
            monkeypatch,
            ["/controller_manager", "/head_controller",
             "/arm_left_controller"],
            {"/controller_manager": (10, "sottostringa")},
            config=config_with_discovery(ospiti=self.HOSTS))
        discover_ros2_nodes_fallback(state)
        assert state.node_pid_map["/controller_manager"] == 10
        assert state.node_pid_map["/head_controller"] == 10
        assert state.node_pid_map["/arm_left_controller"] == 10
        assert state.node_match_kind["/head_controller"] == \
            "ospitato:/controller_manager"
        # The history documents the link in node_pid_map.json.
        entry = state.node_pid_history["/head_controller"][-1]
        assert entry["fonte"] == "discovery_cli"
        assert entry["match"] == "ospitato:/controller_manager"

    def test_host_after_its_hosted_nodes_in_the_list(self, monkeypatch):
        # The attribution is a second pass: the order of the CLI list does not matter even if the host appears last.
        state = prepare(
            monkeypatch,
            ["/head_controller", "/controller_manager"],
            {"/controller_manager": (10, "sottostringa")},
            config=config_with_discovery(ospiti=self.HOSTS))
        discover_ros2_nodes_fallback(state)
        assert state.node_pid_map["/head_controller"] == 10

    def test_host_without_pid_node_stays_without_and_warning_stays(
            self, monkeypatch, caplog):
        caplog.set_level(logging.DEBUG, logger="ros2_collector")
        state = prepare(
            monkeypatch,
            ["/controller_manager", "/head_controller"],
            {},  # no PID for anybody
            config=config_with_discovery(ospiti=self.HOSTS))
        discover_ros2_nodes_fallback(state)
        assert "/head_controller" not in state.node_pid_map
        assert len(pid_warnings(caplog, "/head_controller")) == 1

    def test_dead_host_does_not_attribute(self, monkeypatch, caplog):
        caplog.set_level(logging.DEBUG, logger="ros2_collector")
        state = prepare(
            monkeypatch,
            ["/controller_manager", "/head_controller"],
            {},
            config=config_with_discovery(ospiti=self.HOSTS))
        state.node_pid_map["/controller_manager"] = 10
        state.dead_pids.add(10)
        discover_ros2_nodes_fallback(state)
        # No invented attribution on a dead PID.
        assert "/head_controller" not in state.node_pid_map
        assert len(pid_warnings(caplog, "/head_controller")) == 1

    def test_exact_match_always_beats_hosted(self, monkeypatch):
        state = prepare(
            monkeypatch,
            ["/controller_manager", "/head_controller"],
            {"/controller_manager": (10, "sottostringa"),
             "/head_controller": (55, "esatto")},
            config=config_with_discovery(ospiti=self.HOSTS))
        discover_ros2_nodes_fallback(state)
        assert state.node_pid_map["/head_controller"] == 55
        assert state.node_match_kind["/head_controller"] == "esatto"

    def test_empty_map_no_attribution(self, monkeypatch):
        state = prepare(
            monkeypatch,
            ["/controller_manager", "/head_controller"],
            {"/controller_manager": (10, "sottostringa")},
            config=config_with_discovery())  # ospiti: {}
        discover_ros2_nodes_fallback(state)
        assert "/head_controller" not in state.node_pid_map


# ═══════════════════════════════════════════════════════════
# Section absent: one warning per node at every cycle
# ═══════════════════════════════════════════════════════════

class TestSectionAbsent:
    def test_absent_config_warns_at_every_cycle(self, monkeypatch, caplog):
        # Two discovery cycles, two warnings for the same node.
        caplog.set_level(logging.DEBUG, logger="ros2_collector")
        state = prepare(monkeypatch, ["/head_controller"], {})
        assert "discovery" not in state.config
        discover_ros2_nodes_fallback(state)
        discover_ros2_nodes_fallback(state)
        assert len(pid_warnings(caplog, "/head_controller")) == 2
        # No new line: no hosted node, no summary.
        texts = [r.getMessage() for r in caplog.records]
        assert not any("Hosted node" in t or "ospitato" in t for t in texts)
        assert not any("without a declared rule" in t for t in texts)

    def test_absent_config_node_found_log(self, monkeypatch,
                                                    caplog):
        caplog.set_level(logging.DEBUG, logger="ros2_collector")
        state = prepare(monkeypatch, ["/amcl"], {"/amcl": (42, "esatto")})
        discover_ros2_nodes_fallback(state)
        assert state.node_pid_map["/amcl"] == 42
        texts = [r.getMessage() for r in caplog.records]
        assert "Fallback discovered: /amcl (PID 42, match esatto)" in texts


# ═══════════════════════════════════════════════════════════
# Section present: one warning per node
# ═══════════════════════════════════════════════════════════

class TestSectionPresent:
    def test_warning_only_once_per_node(self, monkeypatch, caplog):
        caplog.set_level(logging.DEBUG, logger="ros2_collector")
        state = prepare(monkeypatch, ["/head_controller"], {},
                        config=config_with_discovery())
        for _ in range(5):
            discover_ros2_nodes_fallback(state)
        assert len(pid_warnings(caplog, "/head_controller")) == 1

    def test_unattributable_hosted_marked_once_and_never_again(self, monkeypatch,
                                                               caplog):
        caplog.set_level(logging.DEBUG, logger="ros2_collector")
        node = "/transform_listener_impl_5606a1a2b3c4"
        state = prepare(
            monkeypatch, [node], {},
            config=config_with_discovery(
                ospitati_ignoti=["/transform_listener_impl_*"]))
        discover_ros2_nodes_fallback(state)
        discover_ros2_nodes_fallback(state)
        # Never a WARNING: ephemeral helper, not a mystery.
        assert len(pid_warnings(caplog, node)) == 0
        marks = [r for r in caplog.records
                 if "declared unattributable" in r.getMessage()]
        assert len(marks) == 1
        assert marks[0].levelno == logging.INFO
        assert node in state.unattributable_hosted_nodes
        assert node not in state.node_pid_map

    def test_summary_every_n_cycles(self, monkeypatch, caplog):
        caplog.set_level(logging.DEBUG, logger="ros2_collector")
        state = prepare(monkeypatch, ["/mystery"], {},
                        config=config_with_discovery(riepilogo_ogni_cicli=2))

        def summary_lines():
            return [r for r in caplog.records
                    if "without a PID of their own and without a declared"
                    in r.getMessage()]

        discover_ros2_nodes_fallback(state)   # cycle 1: only the warning
        assert len(summary_lines()) == 0
        discover_ros2_nodes_fallback(state)   # cycle 2: summary
        assert len(summary_lines()) == 1
        assert summary_lines()[0].levelno == logging.INFO
        discover_ros2_nodes_fallback(state)   # cycle 3: silence
        assert len(summary_lines()) == 1
        discover_ros2_nodes_fallback(state)   # cycle 4: summary
        assert len(summary_lines()) == 2

    def test_attributed_node_does_not_appear_in_the_summary(self, monkeypatch,
                                                            caplog):
        caplog.set_level(logging.DEBUG, logger="ros2_collector")
        state = prepare(
            monkeypatch,
            ["/controller_manager", "/head_controller"],
            {"/controller_manager": (10, "sottostringa")},
            config=config_with_discovery(
                ospiti={"/controller_manager": ["/head_controller"]},
                riepilogo_ogni_cicli=1))
        discover_ros2_nodes_fallback(state)
        # Everything explained: no summary to emit.
        assert not [r for r in caplog.records
                    if "without a declared rule" in r.getMessage()]


# ═══════════════════════════════════════════════════════════
# pid_count sees the new shared ones (psutil_condiviso row)
# ═══════════════════════════════════════════════════════════

class ListWriter:
    def __init__(self):
        self.rows = []

    def write_row(self, row):
        self.rows.append(row)

    def write_rows(self, rows):
        self.rows.extend(rows)


class TestSharedPsutil:
    def test_hosted_comes_out_psutil_condiviso(self):
        config = config_with_discovery(
            ospiti={"/controller_manager": ["/head_controller"]})
        config["onesta"]["enabled"] = True
        state = SharedState(config)
        state.register_node_mapping("/controller_manager", 10, "discovery_cli",
                                    match_kind="sottostringa")
        state.register_node_mapping("/head_controller", 10, "discovery_cli",
                                    match_kind="ospitato:/controller_manager")
        for node in ("/controller_manager", "/head_controller"):
            state.windows[0][node].cpu_samples.append(2.0)
        flusher = WindowFlusher(state, ListWriter(), None)
        flusher._flush_window(0)
        rows = {r["node_name"]: r for r in flusher.agg_writer.rows}
        # The hosted node declares the sharing, it does not photocopy silently.
        assert rows["/head_controller"]["attribution_source"].endswith(
            "sys=psutil_condiviso")
        # And so does the host: it is the same process for both. The `_sottostringa` suffix stays its own (the fragile match is the host's, not the hosted node's).
        assert rows["/controller_manager"]["attribution_source"].endswith(
            "sys=psutil_condiviso_sottostringa")


# ═══════════════════════════════════════════════════════════
# Closing summary
# ═══════════════════════════════════════════════════════════

class TestClosingSummary:
    def _populated_state(self):
        state = SharedState(config_with_discovery())
        state.register_node_mapping("/amcl", 1, "tracepoint_init")
        state.register_node_mapping("/controller_manager", 10, "discovery_cli",
                                    match_kind="sottostringa")
        state.register_node_mapping("/head_controller", 10, "discovery_cli",
                                    match_kind="ospitato:/controller_manager")
        state.unattributable_hosted_nodes.add("/transform_listener_impl_abc")
        state.nodes_without_pid_warned.add("/mystery")
        return state

    def test_four_classes_counted_right(self):
        rp = attribution_summary(self._populated_state())
        assert rp["nodi_con_pid_proprio"] == 2
        assert rp["nodi_ospitati_attribuiti"] == 1
        assert rp["ospitati_attribuiti"] == ["/head_controller"]
        assert rp["nodi_ospitati_ignoti"] == 1
        assert rp["nodi_senza_spiegazione"] == 1
        assert rp["senza_spiegazione"] == ["/mystery"]

    def test_node_warned_then_attributed_is_no_longer_unexplained(self):
        state = self._populated_state()
        # /misterioso finds a home in a later cycle.
        state.register_node_mapping("/mystery", 10, "discovery_cli",
                                    match_kind="ospitato:/controller_manager")
        rp = attribution_summary(state)
        assert rp["nodi_senza_spiegazione"] == 0
        assert rp["nodi_ospitati_attribuiti"] == 2

    def test_session_info_with_discovery_has_the_block(self, tmp_path,
                                                       monkeypatch):
        from ros2_collector import session_info
        monkeypatch.setattr(
            session_info.subprocess, "run",
            lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError()))
        state = self._populated_state()
        session_info.write_session_info(
            tmp_path, state.config, state,
            datetime.now(timezone.utc), [], None, None)
        info = json.loads((tmp_path / "session_info.json").read_text())
        assert info["attribuzione_pid"]["nodi_ospitati_attribuiti"] == 1
        assert info["attribuzione_pid"]["senza_spiegazione"] == \
            ["/mystery"]

    def test_session_info_without_discovery_has_no_summary(self, tmp_path,
                                                               monkeypatch):
        from ros2_collector import session_info
        monkeypatch.setattr(
            session_info.subprocess, "run",
            lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError()))
        state = SharedState(copy.deepcopy(DEFAULT_CONFIG))
        session_info.write_session_info(
            tmp_path, state.config, state,
            datetime.now(timezone.utc), [], None, None)
        info = json.loads((tmp_path / "session_info.json").read_text())
        assert "attribuzione_pid" not in info


# ═══════════════════════════════════════════════════════════
# Config: normalisation of the discovery section
# ═══════════════════════════════════════════════════════════

class TestDiscoveryConfig:
    def test_absent_by_default(self):
        config = load_config(None, {})
        assert "discovery" not in config

    def test_present_normalised_with_defaults(self):
        config = load_config(None, {"discovery": {"ospiti": {"/cm": None}}})
        d = config["discovery"]
        assert d["ospiti"] == {"/cm": []}
        assert d["ospitati_ignoti"] == []
        assert d["riepilogo_ogni_cicli"] == 30

    def test_empty_section_is_valid(self):
        config = load_config(None, {"discovery": {}})
        assert config["discovery"]["ospiti"] == {}
