"""Tests of psutil sampling on ALL the traced processes, not only on the PIDs matched by name.

They cover, without ROS 2, without lttng and without a robot:
  - the "unknown_<pid>" placeholder is the same name resolve_node gives to the events of that pid (psutil and trace on the same row);
  - a real name on the same pid retires the placeholder without making the pid ambiguous, and the placeholder is not registered on a pid that already has a name;
  - the discovery registers the pids of 'lttng list -u' and of the cgroup that no name covers, with match_kind lttng_list / cgroup, never the dead ones nor itself;
  - the row of the flusher declares `sys=psutil_diretto_tracciato`;
  - the postprocess: the placeholder donates its psutil values to the nodes of the creation session with that vpid (`righe_psutil_svuotate` = 0), the label is direct/shared depending on how many names the pid hosts, and before the merge the placeholder row is spread over the names valid at the window (rows created or filled, placeholder removed); rename_unknown does not rename towards a placeholder.

Run with: PYTHONPATH=src python3 -m pytest tests/test_placeholders.py -v
"""

import copy
import csv

from ros2_collector import discovery
from ros2_collector.config import DEFAULT_CONFIG, load_config
from ros2_collector.postprocess import (_detach_processes_without_node,
                                        correct_pids_from_bridge,
                                        names_on_pid_at_window,
                                        rename_unknown, spread_placeholders)
from ros2_collector.state import (SharedState, is_placeholder, placeholder_name,
                                  placeholder_pid)
from ros2_collector.window_flusher import WindowFlusher


class ListWriter:
    def __init__(self):
        self.rows = []

    def write_row(self, row):
        self.rows.append(row)

    def write_rows(self, rows):
        self.rows.extend(rows)


def honest_config():
    c = copy.deepcopy(DEFAULT_CONFIG)
    c["onesta"]["enabled"] = True
    return c


# ═══════════════════════════════════════════════════════════
# The name of the placeholder
# ═══════════════════════════════════════════════════════════

class TestPlaceholderName:
    def test_helper(self):
        assert placeholder_name(62836) == "unknown_62836"
        assert is_placeholder("unknown_62836")
        assert not is_placeholder("/amcl")
        assert placeholder_pid("unknown_62836") == 62836
        assert placeholder_pid("/amcl") is None
        assert placeholder_pid("unknown_x") is None

    def test_resolve_node_uses_the_same_name(self):
        """An event from a pid without a name and the registration of the discovery must give THE SAME name, otherwise psutil and trace end up on two rows."""
        st = SharedState(honest_config())
        assert st.resolve_node(62836) == ("unknown_62836", "unknown")
        assert st.resolve_for_registration(62836, "/x") == "unknown_62836"
        with st.lock:
            st.register_node_mapping("unknown_62836", 62836, "processo_tracciato",
                                     match_kind="lttng_list")
        assert st.resolve_node(62836) == ("unknown_62836", "pid")


# ═══════════════════════════════════════════════════════════
# Placeholders and real names on the same pid
# ═══════════════════════════════════════════════════════════

class TestPlaceholderRetirement:
    def test_real_name_retires_the_placeholder(self):
        st = SharedState(honest_config())
        with st.lock:
            st.register_node_mapping("unknown_500", 500, "processo_tracciato",
                                     match_kind="lttng_list", ts_ns=10)
            st.register_node_mapping("/statsdcc", 500, "tracepoint_init",
                                     ts_ns=20)
        assert "unknown_500" not in st.node_pid_map
        assert st.node_pid_map["/statsdcc"] == 500
        assert 500 not in st.ambiguous_pids
        assert st.pid_node_map[500] == "/statsdcc"
        assert st.resolve_node(500) == ("/statsdcc", "pid")
        history = st.node_pid_history["unknown_500"]
        assert history[-1]["fino_a_quando_ns"] == 20
        assert history[-1]["sostituito_da"] == "/statsdcc"
        assert "unknown_500" not in st.node_match_kind

    def test_placeholder_not_registered_on_named_pid(self):
        st = SharedState(honest_config())
        with st.lock:
            st.register_node_mapping("/amcl", 600, "discovery_cli",
                                     match_kind="esatto")
            st.register_node_mapping("unknown_600", 600, "processo_tracciato",
                                     match_kind="lttng_list")
        assert "unknown_600" not in st.node_pid_map
        assert "unknown_600" not in st.node_pid_history
        assert 600 not in st.ambiguous_pids

    def test_two_real_names_stay_ambiguous(self):
        """The placeholder rule does not touch the case of processes with several nodes: two real names on the same pid make it ambiguous as always."""
        st = SharedState(honest_config())
        with st.lock:
            st.register_node_mapping("unknown_700", 700, "processo_tracciato",
                                     match_kind="lttng_list")
            st.register_node_mapping("/controller_manager", 700,
                                     "tracepoint_init")
            st.register_node_mapping("/head_controller", 700, "tracepoint_init")
        assert 700 in st.ambiguous_pids
        assert "unknown_700" not in st.node_pid_map

    def test_death_of_the_placeholder_leaves_the_tombstone(self):
        st = SharedState(honest_config())
        with st.lock:
            st.register_node_mapping("unknown_800", 800, "processo_tracciato",
                                     match_kind="cgroup", ts_ns=5)
            affected = st.mark_pid_death(800, ts_ns=9)
        assert affected == ["unknown_800"]
        assert st.tombstones[-1]["nodo"] == "unknown_800"


# ═══════════════════════════════════════════════════════════
# Discovery: the two sources of pids
# ═══════════════════════════════════════════════════════════

LTTNG_OUTPUT = """UST events:
-------------

PID: 59244 - Name: ign gazebo -r -v 4 -s /opt/x/empty.sdf
      ros2:rcl_init (loglevel: TRACE_DEBUG_LINE (13)) (type: tracepoint)

PID: 59246 - Name: /opt/ros/humble/lib/moveit_ros_move_group/move_group
      ros2:rcl_init (loglevel: TRACE_DEBUG_LINE (13)) (type: tracepoint)

PID: 60631 - Name: /usr/bin/python3
"""


class TestDiscoveryTracedProcesses:
    def test_lttng_list_parser(self):
        assert discovery.parse_lttng_pids(LTTNG_OUTPUT) == {
            59244: "ign gazebo -r -v 4 -s /opt/x/empty.sdf",
            59246: "/opt/ros/humble/lib/moveit_ros_move_group/move_group",
            60631: "/usr/bin/python3",
        }

    def test_registers_only_the_pids_without_a_name(self, monkeypatch, tmp_path):
        st = SharedState(honest_config())
        with st.lock:
            st.register_node_mapping("/move_group", 59246, "discovery_cli",
                                     match_kind="esatto")
        st.dead_pids.add(60631)
        cg = tmp_path / "cgroup.procs"
        cg.write_text("59244\n59246\n900\n901\n")
        st.config["system_metrics"]["psutil_extra_cgroup"] = str(cg)
        # invented pids: without /proc/<pid>/maps the filter would discard them
        st.config["system_metrics"]["psutil_extra_cgroup_solo_strumentati"] = False
        monkeypatch.setattr(discovery, "pids_registered_with_tracer",
                            lambda timeout_s=10.0: discovery.parse_lttng_pids(
                                LTTNG_OUTPUT))
        monkeypatch.setattr(discovery.os, "getpid", lambda: 901)
        count = discovery.discover_traced_processes(st)
        # 59244 from the tracer; 59246 already named; 60631 dead; 900 from the cgroup; 901 is the collector itself.
        assert count == {"lttng_list": 1, "cgroup": 1, "already_known": 1}
        assert st.node_pid_map["unknown_59244"] == 59244
        assert st.node_match_kind["unknown_59244"] == "lttng_list"
        assert st.node_pid_map["unknown_900"] == 900
        assert st.node_match_kind["unknown_900"] == "cgroup"
        assert "unknown_60631" not in st.node_pid_map
        assert "unknown_901" not in st.node_pid_map
        assert "unknown_59246" not in st.node_pid_map
        # Second cycle: nothing new, no duplicates in the history.
        count2 = discovery.discover_traced_processes(st)
        assert count2 == {"lttng_list": 0, "cgroup": 0, "already_known": 1}
        assert len(st.node_pid_history["unknown_59244"]) == 1

    def test_cgroup_filters_the_non_instrumented(self, monkeypatch, tmp_path):
        """Of the cgroup only the pids with liblttng-ust mapped enter; with the filter off all of them enter. The answer is read once per pid."""
        st = SharedState(honest_config())
        cg = tmp_path / "cgroup.procs"
        cg.write_text("10\n11\n12\n")
        st.config["system_metrics"]["psutil_extra_cgroup"] = str(cg)
        monkeypatch.setattr(discovery, "pids_registered_with_tracer",
                            lambda timeout_s=10.0: {})
        reads = []

        def instrumented(pid, proc_root="/proc"):
            reads.append(pid)
            return {10: True, 11: False, 12: None}[pid]
        monkeypatch.setattr(discovery, "is_instrumented_process", instrumented)
        count = discovery.discover_traced_processes(st)
        assert count["cgroup"] == 1
        assert "unknown_10" in st.node_pid_map
        assert "unknown_11" not in st.node_pid_map
        assert "unknown_12" not in st.node_pid_map
        discovery.discover_traced_processes(st)
        assert sorted(reads) == [10, 11, 12]        # cache: once per pid
        st2 = SharedState(honest_config())
        st2.config["system_metrics"]["psutil_extra_cgroup"] = str(cg)
        st2.config["system_metrics"]["psutil_extra_cgroup_solo_strumentati"] = False
        count2 = discovery.discover_traced_processes(st2)
        assert count2["cgroup"] == 3

    def test_is_instrumented_process_reads_maps(self, tmp_path):
        (tmp_path / "10").mkdir()
        (tmp_path / "10" / "maps").write_text(
            "7f00 r-xp 00000000 08:01 1 /usr/lib/x86_64-linux-gnu/liblttng-ust.so.1\n")
        (tmp_path / "11").mkdir()
        (tmp_path / "11" / "maps").write_text("7f00 r-xp 00000000 08:01 1 /bin/bash\n")
        # lttng-sessiond: maps -ctl and -common but is not instrumented
        (tmp_path / "13").mkdir()
        (tmp_path / "13" / "maps").write_text(
            "7f00 r-xp 00000000 08:01 1 /usr/lib/x86_64-linux-gnu/liblttng-ust-ctl.so.5.0.0\n"
            "7f01 r-xp 00000000 08:01 1 /usr/lib/x86_64-linux-gnu/liblttng-ust-common.so.1.0.0\n")
        assert discovery.is_instrumented_process(10, str(tmp_path)) is True
        assert discovery.is_instrumented_process(11, str(tmp_path)) is False
        assert discovery.is_instrumented_process(12, str(tmp_path)) is None
        assert discovery.is_instrumented_process(13, str(tmp_path)) is False

    def test_trace_off_does_not_call_lttng(self, monkeypatch, tmp_path):
        st = SharedState(honest_config())
        st.trace_disabled = True
        called = []
        monkeypatch.setattr(discovery, "pids_registered_with_tracer",
                            lambda timeout_s=10.0: called.append(1) or {})
        cg = tmp_path / "cgroup.procs"
        cg.write_text("1234\n")
        st.config["system_metrics"]["psutil_extra_cgroup"] = str(cg)
        st.config["system_metrics"]["psutil_extra_cgroup_solo_strumentati"] = False
        count = discovery.discover_traced_processes(st)
        assert called == []
        assert count["cgroup"] == 1
        assert st.node_pid_map["unknown_1234"] == 1234

    def test_missing_lttng_does_not_break(self, monkeypatch):
        st = SharedState(honest_config())
        monkeypatch.setattr(discovery, "pids_registered_with_tracer",
                            lambda timeout_s=10.0: None)
        count = discovery.discover_traced_processes(st)
        assert count == {"lttng_list": 0, "cgroup": 0, "already_known": 0}
        assert st.node_pid_map == {}

    def test_config_off_skips_the_new_part(self, monkeypatch):
        st = SharedState(honest_config())
        st.config["system_metrics"]["psutil_tutti_i_tracciati"] = False
        monkeypatch.setattr(discovery, "_discovery_by_name", lambda s: None)
        monkeypatch.setattr(discovery, "discover_traced_processes",
                            lambda s: (_ for _ in ()).throw(
                                AssertionError("it must not be called")))
        discovery.discover_ros2_nodes_fallback(st)

    def test_config_normalised(self):
        c = load_config(None, {})
        assert c["system_metrics"]["psutil_tutti_i_tracciati"] is True
        assert c["system_metrics"]["psutil_extra_cgroup"] == ""

    def test_summary_counts_the_placeholders_apart(self):
        st = SharedState(honest_config())
        st.config["discovery"] = {"ospiti": {}, "ospitati_ignoti": [],
                                  "riepilogo_ogni_cicli": 30}
        with st.lock:
            st.register_node_mapping("/amcl", 1, "discovery_cli",
                                     match_kind="esatto")
            st.register_node_mapping("unknown_2", 2, "processo_tracciato",
                                     match_kind="lttng_list")
        rp = discovery.attribution_summary(st)
        assert rp["nodi_con_pid_proprio"] == 1
        assert rp["processi_tracciati_senza_nome"] == 1
        assert rp["segnaposto_processi_tracciati"] == {"unknown_2": "lttng_list"}


# ═══════════════════════════════════════════════════════════
# The row of the flusher
# ═══════════════════════════════════════════════════════════

class TestPlaceholderRow:
    def test_sys_psutil_diretto_tracciato(self):
        st = SharedState(honest_config())
        with st.lock:
            st.register_node_mapping("unknown_62836", 62836,
                                     "processo_tracciato",
                                     match_kind="lttng_list")
            nwd = st.window_bucket(0, "unknown_62836")
            nwd.cpu_samples.append(12.0)
            nwd.rss_samples.append(100.0)
            nwd.vms_samples.append(200.0)
            nwd.threads_samples.append(3)
        flusher = WindowFlusher(st, ListWriter(), None)
        flusher._flush_window(0)
        rows = {r["node_name"]: r for r in flusher.agg_writer.rows}
        assert rows["unknown_62836"]["attribution_source"] == \
            "cb=assente|sys=psutil_diretto_tracciato"
        assert rows["unknown_62836"]["cpu_pct_mean"] == 12.0
        assert rows["unknown_62836"]["pid"] == 62836


# ═══════════════════════════════════════════════════════════
# Postprocess: the placeholder donor
# ═══════════════════════════════════════════════════════════

FIELDS = ["cpu_pct_mean", "cpu_pct_max", "rss_mb_mean", "rss_mb_max",
          "vms_mb_mean", "num_threads_mean", "io_read_kbs", "io_write_kbs",
          "vol_ctx_per_s", "invol_ctx_per_s", "majflt_al_s", "minflt_al_s"]


def row(wid, name, pid, psutil=None, attr="cb=assente|sys=assente",
        cb_count=""):
    r = {"window_id": str(wid), "node_name": name, "pid": pid,
         "cb_count": cb_count, "pub_count": "", "take_count": "",
         "attribution_source": attr}
    for i, c in enumerate(FIELDS):
        r[c] = "" if psutil is None else str(psutil + i)
    return r


class TestPostprocessPlaceholders:
    def _scenario(self):
        """A TIAGo Pro baseline in small: pid 62836 (ros2_control_node) hosts three nodes of the creation session, never sampled by name; the discovery matched /controller_manager to another pid (60054, wrapper) and the collector sampled 62836 as unknown_62836. Pid 777 hosts a single node (/pb27_node), matched by the discovery to 59905."""
        by_key = {}
        order = []

        def put(r):
            k = (r["window_id"], r["node_name"])
            by_key[k] = r
            order.append(k)

        for wid in (0, 1):
            put(row(wid, "unknown_62836", 62836, psutil=10 + wid,
                    attr="cb=assente|sys=psutil_diretto_tracciato"))
            put(row(wid, "unknown_777", 777, psutil=50 + wid,
                    attr="cb=assente|sys=psutil_diretto_tracciato"))
            # discovery row with the wrong pid and the psutil of the wrapper
            put(row(wid, "/controller_manager", 60054, psutil=90,
                    attr="cb=lttng_ust|sys=psutil_diretto", cb_count="5"))
            put(row(wid, "/pb27_node", 59905, psutil=95,
                    attr="cb=lttng_ust|sys=psutil_diretto", cb_count="2"))
            # rows added by the merge: pid of the bridge, empty psutil
            put(row(wid, "/head_controller", 62836,
                    attr="cb=lttng_ust|sys=assente", cb_count="7"))
            put(row(wid, "/torso_controller", 62836,
                    attr="cb=lttng_ust|sys=assente", cb_count="8"))
        tracepoint_nodes = {"/controller_manager": 62836,
                            "/head_controller": 62836,
                            "/torso_controller": 62836,
                            "/pb27_node": 777}
        discovery_mismatch = {
            "/controller_manager": {"pid_discovery": 60054, "vpid": 62836},
            "/pb27_node": {"pid_discovery": 59905, "vpid": 777}}
        names_per_pid = {62836: 3, 777: 1}
        return by_key, order, tracepoint_nodes, discovery_mismatch, names_per_pid

    def test_placeholder_donates_and_no_row_emptied(self):
        by_key, order, nt, dd, npp = self._scenario()
        result = correct_pids_from_bridge(by_key, nt, dd, honesty=True,
                                          names_per_pid=npp)
        assert result["righe_psutil_svuotate"] == 0
        assert result["righe_psutil_copiate"] == 4       # 2 nodes x 2 windows
        assert result["righe_aggiunte_riempite"] == 4    # 2 nodes x 2 windows
        assert result["righe_pid_corrette"] == 4
        cm = by_key[("1", "/controller_manager")]
        assert cm["pid"] == 62836
        assert cm["cpu_pct_mean"] == "11"               # from the donor
        assert cm["attribution_source"] == \
            "cb=lttng_ust|sys=psutil_condiviso_ponte"
        hc = by_key[("0", "/head_controller")]
        assert hc["rss_mb_mean"] == "12"
        assert hc["attribution_source"] == \
            "cb=lttng_ust|sys=psutil_condiviso_ponte"
        pb = by_key[("0", "/pb27_node")]
        assert pb["pid"] == 777
        assert pb["cpu_pct_mean"] == "50"
        assert pb["attribution_source"] == \
            "cb=lttng_ust|sys=psutil_diretto_ponte"

    def test_without_donor_it_is_emptied_as_before(self):
        by_key, order, nt, dd, npp = self._scenario()
        for wid in ("0", "1"):
            del by_key[(wid, "unknown_62836")]
        result = correct_pids_from_bridge(by_key, nt, dd, honesty=True,
                                          names_per_pid=npp)
        assert result["righe_psutil_svuotate"] == 2      # /controller_manager
        assert result["righe_psutil_copiate"] == 2       # /pb27_node
        assert by_key[("0", "/controller_manager")]["attribution_source"] \
            == "cb=lttng_ust|sys=assente_ponte"

    def test_spread_creates_and_fills_the_named_rows(self):
        """Before the merge: pid 62836 hosts three names (one row already exists without psutil, two are missing), pid 777 hosts a single one that has no rows (node mute in the trace): the placeholder row passes to the names, with the right label, and disappears."""
        by_key, order = {}, []

        def put(r):
            k = (r["window_id"], r["node_name"])
            by_key[k] = r
            order.append(k)

        put(row(0, "unknown_62836", 62836, psutil=10,
                attr="cb=assente|sys=psutil_diretto_tracciato"))
        put(row(0, "unknown_777", 777, psutil=50,
                attr="cb=assente|sys=psutil_diretto_tracciato"))
        put(row(0, "/head_controller", 62836,
                attr="cb=assente|sys=assente"))
        put(row(0, "unknown_999", 999, psutil=1))      # pid not explained
        nt = {"/controller_manager": 62836, "/head_controller": 62836,
              "/torso_controller": 62836, "/pb27_node": 777}
        result = spread_placeholders(by_key, order, {62836, 777}, {}, nt,
                                     t0_ns=0, window_ns=10_000_000_000)
        assert result["righe_segnaposto_sparse"] == 2
        assert result["pid_segnaposto_sparsi"] == [777, 62836]
        assert result["righe_nominate_create"] == 3
        assert result["righe_nominate_riempite"] == 1
        assert result["righe_nominate_gia_piene"] == 0
        assert ("0", "unknown_62836") not in by_key
        assert ("0", "unknown_777") not in by_key
        assert ("0", "unknown_999") in by_key
        hc = by_key[("0", "/head_controller")]
        assert hc["cpu_pct_mean"] == "10" and hc["pid"] == 62836
        assert hc["attribution_source"] == \
            "cb=assente|sys=psutil_condiviso_ponte"
        cm = by_key[("0", "/controller_manager")]
        assert cm["rss_mb_mean"] == "12" and cm["pid"] == 62836
        assert cm["attribution_source"] == \
            "cb=assente|sys=psutil_condiviso_ponte"
        pb = by_key[("0", "/pb27_node")]
        assert pb["cpu_pct_mean"] == "50" and pb["pid"] == 777
        assert pb["attribution_source"] == \
            "cb=assente|sys=psutil_diretto_ponte"
        assert len(order) == len(by_key) and all(k in by_key for k in order)
        # idempotent: a second pass does nothing
        result2 = spread_placeholders(by_key, order, {62836, 777}, {}, nt,
                                      t0_ns=0, window_ns=10_000_000_000)
        assert result2["righe_segnaposto_sparse"] == 0

    def test_spread_with_history_respects_the_window(self):
        """/statsdcc: pid 5 until t=25 s, then pid 6. The placeholder unknown_6 in window 0 (0-10 s) has no valid names and stays; in window 3 (30-40 s) it passes to /statsdcc."""
        w = 10_000_000_000
        history = {"/statsdcc": [{"pid": 5, "da_quando_ns": 0},
                                 {"pid": 6, "da_quando_ns": 25 * w // 10}]}
        assert names_on_pid_at_window(6, 0, w, history, {}) == set()
        assert names_on_pid_at_window(6, 2 * w, w, history, {}) == {"/statsdcc"}
        assert names_on_pid_at_window(5, 2 * w, w, history, {}) == {"/statsdcc"}
        assert names_on_pid_at_window(6, 3 * w, w, history, {}) == {"/statsdcc"}
        by_key = {("0", "unknown_6"): row(0, "unknown_6", 6, psutil=1),
                  ("3", "unknown_6"): row(3, "unknown_6", 6, psutil=2)}
        order = list(by_key)
        result = spread_placeholders(by_key, order, {5, 6}, history, {}, 0, w)
        assert result["righe_segnaposto_sparse"] == 1
        assert result["righe_segnaposto_senza_nome_alla_finestra"] == 1
        assert ("0", "unknown_6") in by_key
        assert ("3", "/statsdcc") in by_key
        assert by_key[("3", "/statsdcc")]["cpu_pct_mean"] == "2"

    def test_placeholder_with_trace_stays(self):
        by_key = {("0", "unknown_5"): row(0, "unknown_5", 5, psutil=1,
                                          cb_count="3")}
        order = [("0", "unknown_5")]
        result = spread_placeholders(by_key, order, {5}, {}, {"/a": 5}, 0, 10)
        assert result["righe_segnaposto_sparse"] == 0
        assert result["righe_segnaposto_con_traccia_tenute"] == 1
        assert ("0", "unknown_5") in by_key

    def test_spread_corrects_again_the_row_with_the_wrong_pid(self):
        """A simulation baseline: /head_controller/incrementer written by the robot with pid 29463 (wrong match of the discovery) and psutil full of THAT process; the tracepoints put it on 29469, which has only the placeholder row. The named row takes the psutil and the pid of the placeholder (corrected again), it does not stay "already full", and the placeholder disappears: this way correct_pids_from_bridge finds nothing to empty."""
        by_key, order = {}, []

        def put(r):
            k = (r["window_id"], r["node_name"])
            by_key[k] = r
            order.append(k)

        put(row(0, "unknown_29469", 29469, psutil=70,
                attr="cb=assente|sys=psutil_diretto_tracciato"))
        put(row(0, "/head_controller/incrementer", 29463, psutil=10,
                attr="cb=assente|sys=psutil_diretto"))
        nt = {"/head_controller/incrementer": 29469}
        result = spread_placeholders(by_key, order, {29469}, {}, nt,
                                     t0_ns=0, window_ns=10_000_000_000)
        assert result["righe_nominate_ricorrette"] == 1
        assert result["righe_nominate_gia_piene"] == 0
        assert ("0", "unknown_29469") not in by_key
        hc = by_key[("0", "/head_controller/incrementer")]
        assert hc["pid"] == 29469 and hc["cpu_pct_mean"] == "70"
        assert hc["attribution_source"] == "cb=assente|sys=psutil_diretto_ponte"
        dd = {"/head_controller/incrementer": {"pid_discovery": 29463,
                                              "vpid": 29469}}
        result2 = correct_pids_from_bridge(by_key, nt, dd, True)
        assert result2["righe_psutil_svuotate"] == 0
        assert result2["righe_pid_corrette"] == 0

    def test_detach_the_traced_processes_without_node(self, tmp_path):
        """The 35 python3 launch processes of the TIAGo Pro stack: placeholders never explained by the creation session and without a trace in any window leave the aggregate and end up in `processi_senza_nodo.csv`; a placeholder not explained but with a trace in one window (the background scenario, 42775) stays."""
        by_key, order = {}, []

        def put(r):
            k = (r["window_id"], r["node_name"])
            by_key[k] = r
            order.append(k)

        for w in (0, 1):
            put(row(w, "unknown_27836", 27836, psutil=5,
                    attr="cb=assente|sys=psutil_diretto_tracciato"))
            put(row(w, "/amcl", 100, psutil=1, cb_count="3"))
        put(row(0, "unknown_42775", 42775,
                attr="cb=lttng_ust|sys=assente"))
        put(row(1, "unknown_42775", 42775,
                attr="cb=lttng_ust|sys=assente"))
        by_key[("1", "unknown_42775")]["pub_count"] = "12"
        columns = ["window_id", "node_name", "pid", "cb_count", "pub_count",
                   "take_count", "attribution_source"] + list(FIELDS)
        result = _detach_processes_without_node(by_key, order, {100}, tmp_path,
                                                columns)
        assert result["pid_segnaposto_senza_nodo"] == [27836]
        assert result["righe_segnaposto_senza_nodo_tolte"] == 2
        assert ("0", "unknown_27836") not in by_key
        assert ("0", "unknown_42775") in by_key
        assert ("1", "/amcl") in by_key
        assert len(order) == 4
        rows = list(csv.DictReader(open(tmp_path / "processi_senza_nodo.csv")))
        assert [r["node_name"] for r in rows] == ["unknown_27836"] * 2
        assert rows[0]["cpu_pct_mean"] == "5"

    def test_stale_bridge_does_not_correct_towards_a_dead_pid(self):
        """Run 03 of 101: /orchestrator_v2 is reborn at every run and in run 03 it lost its rcl_node_init. The tracepoint history stops at the pid of run 02 (born at t=100), which has no sample in the window because it is dead, and the discovery found the new pid at t=500: the row stays with the pid of the discovery and its psutil, counted in righe_ponte_stantio."""
        by_key = {("0", "/orchestrator_v2"): row(0, "/orchestrator_v2", 130218,
                                                 psutil=30,
                                                 attr="cb=assente|sys=psutil_diretto")}
        history = {"/orchestrator_v2": [{"pid": 66881, "da_quando_ns": 10},
                                        {"pid": 107266, "da_quando_ns": 100},
                                        {"pid": 173096, "da_quando_ns": 5000}]}
        dd = {"/orchestrator_v2": {"pid_discovery": 130218, "vpid": 107266}}
        sd = {"/orchestrator_v2": [{"pid": 130218, "da_quando_ns": 500}]}
        result = correct_pids_from_bridge(by_key, {"/orchestrator_v2": 107266},
                                          dd, True, history, t0_ns=1000,
                                          window_ns=10, discovery_history=sd)
        assert result["righe_ponte_stantio"] == 1
        assert result["righe_pid_corrette"] == 0
        assert result["righe_psutil_svuotate"] == 0
        r = by_key[("0", "/orchestrator_v2")]
        assert r["pid"] == 130218 and r["cpu_pct_mean"] == "30"
        # Without the history of the discovery it would be corrected as before.
        result2 = correct_pids_from_bridge(by_key, {"/orchestrator_v2": 107266},
                                           dd, True, history, t0_ns=1000,
                                           window_ns=10)
        assert result2["righe_pid_corrette"] == 1
        assert result2["righe_psutil_svuotate"] == 1

    @staticmethod
    def _launcher_scenario(alive_windows):
        """The discovery matched /controller_manager by substring to an idle launcher (pid 100), found by its first scan 25 s after the start of the session; the creation session puts the node on pid 200, born at its rcl_node_init 300 s before the start. Pid 200 is sampled under another name (/rt_device_manager) in `alive_windows`."""
        s = 10**9
        t0, w = 1_000_000 * s, 10 * s
        by_key = {}
        for wid in range(2, 8):
            by_key[(str(wid), "/controller_manager")] = row(
                wid, "/controller_manager", "100", psutil=0,
                attr="cb=lttng_ust|sys=psutil_diretto_sottostringa")
            if wid in alive_windows:
                by_key[(str(wid), "/rt_device_manager")] = row(
                    wid, "/rt_device_manager", "200", psutil=30,
                    attr="cb=lttng_ust|sys=psutil_condiviso_ponte")
        history = {"/controller_manager": [{"pid": 200,
                                            "da_quando_ns": t0 - 300 * s}]}
        sd = {"/controller_manager": [{"pid": 100, "da_quando_ns": t0 + 25 * s}]}
        dd = {"/controller_manager": {"pid_discovery": 100, "vpid": 200}}
        result = correct_pids_from_bridge(
            by_key, {"/controller_manager": 200}, dd, True, history,
            t0_ns=t0, window_ns=w, names_per_pid={200: 2, 100: 1},
            discovery_history=sd)
        return by_key, result

    def test_scan_time_is_not_the_birth_of_the_launcher(self):
        """The time in node_pid_map.json is the time of the scan, not the birth of the process: the launcher was found after the init, but the process of the init is alive and sampled in every window. The creation session is not stale: the six rows move to pid 200 with its process columns."""
        by_key, result = self._launcher_scenario(alive_windows=range(2, 8))
        assert result["righe_ponte_stantio"] == 0
        assert result["righe_pid_corrette"] == 6
        assert result["righe_psutil_copiate"] == 6
        assert result["righe_psutil_svuotate"] == 0
        assert result["nodi_corretti"] == {"/controller_manager": 6}
        for wid in range(2, 8):
            r = by_key[(str(wid), "/controller_manager")]
            assert r["pid"] == 200
            assert r["cpu_pct_mean"] == "30" and r["minflt_al_s"] == "41"
            assert r["attribution_source"] == \
                "cb=lttng_ust|sys=psutil_condiviso_ponte"

    def test_stale_rule_decides_window_by_window(self):
        """Pid 200 is sampled in windows 2-4 and not in 5-7: the first three rows are corrected; in the last three the process of the init has no sample, so the rule keeps the pid of the discovery and its values, as for a dead process."""
        by_key, result = self._launcher_scenario(alive_windows=(2, 3, 4))
        assert result["righe_pid_corrette"] == 3
        assert result["righe_ponte_stantio"] == 3
        for wid in (2, 3, 4):
            assert by_key[(str(wid), "/controller_manager")]["pid"] == 200
        for wid in (5, 6, 7):
            r = by_key[(str(wid), "/controller_manager")]
            assert r["pid"] == "100" and r["cpu_pct_mean"] == "0"
            assert r["attribution_source"] == \
                "cb=lttng_ust|sys=psutil_diretto_sottostringa"

    def test_rename_unknown_does_not_rename_towards_a_placeholder(self):
        maps = {"pid_node_map": {1: "/amcl", 2: "unknown_2"},
                "subscription_node_map": {10: "unknown_1", 11: "unknown_2"},
                "publisher_map": {20: ("unknown_2", "/t")}}
        n = rename_unknown(maps)
        assert n == 1
        assert maps["subscription_node_map"] == {10: "/amcl", 11: "unknown_2"}
        assert maps["publisher_map"][20] == ("unknown_2", "/t")


def test_fill_machine_columns_per_window():
    """The rows added by the creation session have the six machine columns empty (23.7 per cent of the rows on a TIAGo Pro). Every window lends its values to the empty rows; a window without donors stays empty."""
    from ros2_collector.postprocess import fill_machine_columns, GLOBAL_FIELDS
    full = {"global_cpu_pct": "21.5", "global_ram_pct": "30.0", "global_ram_avail_mb": "22000",
            "load_avg_1m": "3.1", "load_avg_5m": "3.0", "cpu_freq_ghz": "1.9"}
    empty = {c: "" for c in GLOBAL_FIELDS}
    by_key = {
        ("3", "/a"): dict(full, node_name="/a"),
        ("3", "/bridged"): dict(empty, node_name="/bridged"),
        ("3", "/half"): dict(empty, node_name="/half", load_avg_1m="9.9"),
        ("4", "/only_empty"): dict(empty, node_name="/only_empty"),
    }
    n = fill_machine_columns(by_key)
    assert n == 2
    assert by_key[("3", "/bridged")]["global_cpu_pct"] == "21.5"
    assert by_key[("3", "/bridged")]["cpu_freq_ghz"] == "1.9"
    # the half row keeps its own value and takes only the empty ones
    assert by_key[("3", "/half")]["load_avg_1m"] == "9.9"
    assert by_key[("3", "/half")]["global_ram_pct"] == "30.0"
    # window 4 has no donors: it stays empty, nothing invented
    assert all(by_key[("4", "/only_empty")][c] == "" for c in GLOBAL_FIELDS)
    # the donor does not change
    assert by_key[("3", "/a")] == dict(full, node_name="/a")
