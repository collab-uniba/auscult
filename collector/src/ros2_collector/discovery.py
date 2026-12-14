"""
Fallback node discovery via ROS 2 CLI.

When the collector starts after nodes are already running, their
rcl_node_init events have already been emitted and missed. This module
uses `ros2 node list` to find active nodes, then searches /proc to
match each node name to a PID.

The search is slow (~1s per node on systems with many processes) because
it iterates all processes looking for one whose cmdline contains the
node name. On a TIAGo Pro with ~150 nodes, expect ~2 minutes.

Nodes discovered this way are added to SharedState.node_pid_map. Nodes
that couldn't be matched to a PID are logged as warnings but still
exist in the ROS 2 graph: their trace events will be captured by
TraceConsumer via rcl_node_init if they restart, or attributed via PID
if the PID is discovered from trace events later.

Limitations:
    - Component nodes (multiple nodes in one process) may not be found because their name doesn't appear in the process cmdline. The config section `discovery` (see config.yaml) allows DECLARING who hosts them: the node inherits the PID of the host with match_kind "ospitato:<process>", the row comes out with `sys=psutil_condiviso` (pid_count in the flusher) and node_pid_map.json documents everything. With the section absent the warnings repeat at every cycle.
    - Internal nodes (transform_listener_impl_*, launch_ros_*) often can't be matched because their names are dynamically generated. With `discovery.ospitati_ignoti` they are declared not attributable: marked once, never logged again.
    - The search is O(nodes × processes), which is slow on busy systems.
"""

import fnmatch
import logging
import os
import re
import subprocess
from typing import Optional

import psutil

from .state import SharedState, is_placeholder, placeholder_name

log = logging.getLogger("ros2_collector")


def _discovery_config(state: SharedState) -> Optional[dict]:
    """The `discovery` section of the config, or None if absent.

    None means no section: one warning per unmatched node at every cycle. The section present, even empty, enables the warning once per node plus the periodic summary. No default in DEFAULT_CONFIG, on purpose: the difference between absent and present IS the contract.
    """
    d = state.config.get("discovery")
    return d if isinstance(d, dict) else None


def _host_for_node(node_name: str, hosts: dict) -> Optional[str]:
    """First host process whose fnmatch pattern covers the node, or None.

    The list of hosts is CONFIG declared per environment, never a heuristic in the code: a node can look hosted by a wrapper and be instead a dead channel, as /gripper_right_controller on a TIAGo Pro.
    """
    for host, patterns in (hosts or {}).items():
        for pat in patterns or []:
            if fnmatch.fnmatchcase(node_name, pat):
                return host
    return None


def _is_unattributable_hosted(node_name: str, patterns: list) -> bool:
    """True if the node belongs to a class declared not attributable."""
    return any(fnmatch.fnmatchcase(node_name, p) for p in patterns or [])


def discover_ros2_nodes_fallback(state: SharedState):
    """One discovery cycle: first the nodes by name, then the traced processes.

    Called by cli.py at startup and then every 20 s (REDISCOVERY_INTERVAL_S). The second part (discover_traced_processes) exists because the psutil sampler reads only the PIDs of node_pid_map, and the discovery by name does not find the processes that host nodes whose names differ from the executable (ros2_control_node with 37 nodes on a TIAGo Pro): those nodes would have a trace and no system metrics, and the postprocess could not make up for it because those PIDs were never sampled. Here every process registered with the tracer (or in the cgroup of the stack) that no name covers enters node_pid_map as "unknown_<pid>", the same name resolve_node gives to its events.
    """
    _discovery_by_name(state)
    sm = state.config.get("system_metrics") or {}
    if sm.get("enabled", True) and sm.get("psutil_tutti_i_tracciati", True):
        discover_traced_processes(state)


def _discovery_by_name(state: SharedState):
    """Discover already-running ROS 2 nodes via CLI and /proc.

    Populates state.node_pid_map for nodes whose PID can be found.
    Logs warnings for nodes that couldn't be matched.

    Args:
        state: SharedState to populate with discovered node→PID mappings.
    """
    log.info("Attempting ROS 2 node discovery via CLI fallback...")

    try:
        result = subprocess.run(
            ["ros2", "node", "list"],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode != 0:
            log.warning("ros2 node list failed: %s", result.stderr.strip())
            return

        nodes = [n.strip() for n in result.stdout.strip().split("\n") if n.strip()]
        log.info("Found %d active nodes via CLI", len(nodes))

        # Discovery section of the config: None = no section.
        dcfg = _discovery_config(state)
        without_pid: list[str] = []

        for node_name in nodes:
            if not state.should_track_node(node_name):
                continue
            known_pid = state.node_pid_map.get(node_name)
            if known_pid is not None and known_pid not in state.dead_pids:
                continue  # Already known and alive (from a previous discovery)
            # A node mapped to a dead PID must be searched again: that is how a rebirth (restart of the stack) is seen and ticks the generation counter instead of leaving the node orphaned.

            pid, match = _find_node_pid(node_name)
            if pid is not None:
                # Under lock: this can run while SystemMetricsCollector
                # iterates the maps (periodic re-discovery from the wait loop).
                with state.lock:
                    state.register_node_mapping(node_name, pid, "discovery_cli",
                                                match_kind=match)
                if match == "sottostringa":
                    # The most fragile match: declared here and in attribution_source on the CSV row.
                    log.warning("Fallback discovered by SUBSTRING: %s "
                                "(PID %d). No exact match found.",
                                node_name, pid)
                else:
                    log.info("Fallback discovered: %s (PID %d, match %s)",
                             node_name, pid, match)
            elif dcfg is None:
                # No discovery section: one warning per node AT EVERY cycle.
                log.warning("Could not find PID for node %s", node_name)
            else:
                # Second pass further down: the normal round must be finished first, because the host (e.g. /controller_manager) can appear in the list AFTER the nodes it hosts.
                without_pid.append(node_name)

        if dcfg is not None:
            _attribute_hosted(state, without_pid, dcfg)

    except FileNotFoundError:
        log.warning("ros2 CLI not found. Skipping fallback discovery.")
    except subprocess.TimeoutExpired:
        log.warning("ros2 node list timed out. Skipping fallback discovery.")


def _attribute_hosted(state: SharedState, without_pid: list, dcfg: dict):
    """Second pass over the nodes left without a PID, with the discovery section.

    Three possible outcomes, in order:
      1. the node matches a pattern of discovery.ospiti and the host HAS a live PID: it inherits that PID with match_kind "ospitato:<process>". The CSV row already comes out with sys=psutil_condiviso thanks to pid_count in the flusher, and node_pid_map.json documents the link. The exact match always wins: one gets here only if _find_node_pid found nothing, and a later rcl_node_init overwrites anyway.
      2. the node matches `discovery.ospitati_ignoti`: marked as declared unattributable ONCE (INFO) and never logged again. Ephemeral helpers (/transform_listener_impl_*, /_ros2cli_*), not mysteries.
      3. no rule explains it: WARNING at the first appearance, then only the periodic summary. If the declared host has no PID the node ends up here: no invented attribution.

    Cost: fnmatch on a few dozen names every 20 s, no /proc.
    """
    hosts = dcfg.get("ospiti") or {}
    unattributable_cfg = dcfg.get("ospitati_ignoti") or []
    unexplained: list[str] = []

    for node_name in without_pid:
        host = _host_for_node(node_name, hosts)
        if host is not None:
            host_pid = state.node_pid_map.get(host)
            if host_pid is not None and host_pid not in state.dead_pids:
                with state.lock:
                    state.register_node_mapping(
                        node_name, host_pid, "discovery_cli",
                        match_kind=f"ospitato:{host}")
                log.info("Hosted node: %s inherits PID %d of %s "
                         "(rule discovery.ospiti)",
                         node_name, host_pid, host)
                continue
            # Host declared but without a (live) PID: the node stays without one and falls into the unexplained branch below, warning included.

        if _is_unattributable_hosted(node_name, unattributable_cfg):
            if node_name not in state.unattributable_hosted_nodes:
                state.unattributable_hosted_nodes.add(node_name)
                log.info("Node %s: declared unattributable (in "
                         "discovery.ospitati_ignoti), no PID and no "
                         "further warnings", node_name)
            continue

        unexplained.append(node_name)
        if node_name not in state.nodes_without_pid_warned:
            state.nodes_without_pid_warned.add(node_name)
            # The same text as without the section, greppable, but ONCE per node.
            log.warning("Could not find PID for node %s", node_name)

    # Periodic summary instead of the spam: one INFO line every N cycles (default 30, that is every ~10 minutes with discovery every 20 s).
    state.discovery_cycles += 1
    every = int(dcfg.get("riepilogo_ogni_cicli", 30) or 30)
    if unexplained and state.discovery_cycles % every == 0:
        log.info("%d nodes without a PID of their own and without a declared "
                 "rule: detail in the closing summary (session_info.json, "
                 "attribuzione_pid)", len(unexplained))


# ── Traced processes without a name: the "unknown_<pid>" placeholder ──
#
# WHY. The psutil sampler (system_metrics._sample) samples the PIDs of state.node_pid_map, which the discovery by name fills by looking for the node name in the command line of the processes. A process hosting nodes whose names differ from its executable (ros2_control_node with 37 nodes and a vendor manager with 23 on the TIAGo Pro; ign gazebo in simulation with the controllers) is not found by name and is NOT sampled: on one baseline 47 named nodes with a trace came out with `sys=assente`, and the 9 nodes whose pid the creation session corrected had their psutil emptied (801 rows), because the right pid had never been sampled. It has to be done while recording: downstream there is nothing to copy.
#
# WHAT IS DONE. Two sources of PIDs, in order:
#   1. 'lttng list -u': the applications registered with lttng-sessiond, that is EXACTLY the processes that can emit trace events (lines "PID: N - Name: ..."; about 28 ms for 11 applications in a simulation container). It is not called with the trace off (--no-trace): the lttng command restarts the sessiond by itself and the paired cost measurement wants lttng never touched.
#   2. the cgroup of the stack, if configured (`system_metrics.psutil_extra_cgroup`, on the TIAGo Pro /sys/fs/cgroup/system.slice/pal_startup.service/cgroup.procs): all the processes of the stack, including those without tracepoints (rclpy nodes without rclpy_tracing, processes that are not ROS). It is the source that stays alive even with --no-trace, so it is the one that makes the two recordings of the instrument-cost measurement pairable. By default (`psutil_extra_cgroup_solo_strumentati`) only its processes with liblttng-ust mapped are kept, that is those that 'lttng list -u' would see.
# Every live PID that no name covers enters node_pid_map as "unknown_<pid>" (state.placeholder_name: the same name resolve_node gives to the events of that PID, so psutil and trace end up in the same row), source "processo_tracciato", match_kind "lttng_list" or "cgroup".
# The placeholder retires by itself when a real name arrives on that PID (state.register_node_mapping -> retire_placeholder) and is never registered on a dead PID (dead_pids) or on one that already has a name.

_RE_LTTNG_PID = re.compile(r"^PID:\s*(\d+)\s+-\s+Name:\s*(.*)$")


def parse_lttng_pids(output: str) -> dict:
    """pid -> executable name from the "PID: N - Name: ..." lines of 'lttng list -u'. Pure function, for the tests."""
    found = {}
    for line in output.splitlines():
        m = _RE_LTTNG_PID.match(line.strip())
        if m:
            found[int(m.group(1))] = m.group(2).strip()
    return found


def pids_registered_with_tracer(timeout_s: float = 10.0) -> Optional[dict]:
    """The applications registered with lttng-sessiond ('lttng list -u'): pid -> name. None if the command is missing, fails or times out (the caller says so once and goes on with the other sources)."""
    try:
        result = subprocess.run(["lttng", "list", "-u"], capture_output=True,
                                text=True, timeout=timeout_s)
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return None
    if result.returncode != 0:
        return None
    return parse_lttng_pids(result.stdout)


def cgroup_pids(path: str) -> Optional[set]:
    """The PIDs listed in a cgroup.procs file (one per line), or None if the file cannot be read."""
    if not path:
        return None
    try:
        with open(path) as fh:
            return {int(r) for r in fh.read().split() if r.isdigit()}
    except OSError:
        return None


# The tracer library in the memory maps of an instrumented process: "liblttng-ust.so" (move_group maps liblttng-ust.so.1, -common and -tracepoint). "lttng-ust" is NOT enough: the daemons lttng-sessiond, lttng-consumerd and lttng-runas map liblttng-ust-ctl and liblttng-ust-common without being instrumented, and with the loose criterion all four would enter as placeholders.
_TRACER_LIB = "liblttng-ust.so"


def is_instrumented_process(pid: int, proc_root: str = "/proc") -> Optional[bool]:
    """True if the process has liblttng-ust.so mapped (/proc/<pid>/maps), that is it is a process that CAN emit tracepoints: it is the same set that 'lttng list -u' lists, read without calling lttng. None if maps cannot be read (dead process or one of another user without permissions)."""
    try:
        with open(f"{proc_root}/{pid}/maps") as fh:
            for line in fh:
                if _TRACER_LIB in line:
                    return True
        return False
    except OSError:
        return None


def discover_traced_processes(state: SharedState) -> dict:
    """Register as "unknown_<pid>" every traced process (or process of the cgroup of the stack) that no node name covers. Returns the count per source.

    Called at every discovery cycle, AFTER the part by name, so a real name always wins over the placeholder. Cost: one 'lttng list -u' (tens of ms) and one read of cgroup.procs every 20 s.
    """
    sm = state.config.get("system_metrics") or {}
    count = {"lttng_list": 0, "cgroup": 0, "already_known": 0}
    candidates = {}                     # pid -> (match_kind, description)

    if state.trace_disabled:
        if not getattr(state, "_lttng_list_skip_logged", False):
            state._lttng_list_skip_logged = True
            log.info("traced processes: 'lttng list -u' not called with the "
                     "trace off (lttng would restart the sessiond); the "
                     "cgroup source remains, if configured")
    else:
        from_tracer = pids_registered_with_tracer()
        if from_tracer is None:
            if not getattr(state, "_lttng_list_failure_logged", False):
                state._lttng_list_failure_logged = True
                log.warning("traced processes: 'lttng list -u' does not "
                            "answer, the instrumented processes without a name "
                            "will NOT be sampled by psutil in this session")
        else:
            for pid, name in from_tracer.items():
                candidates.setdefault(pid, ("lttng_list", name))

    cg_path = str(sm.get("psutil_extra_cgroup") or "").strip()
    if cg_path:
        from_cgroup = cgroup_pids(cg_path)
        if from_cgroup is None:
            if not getattr(state, "_cgroup_failure_logged", False):
                state._cgroup_failure_logged = True
                log.warning("traced processes: %s not readable, the cgroup "
                            "source stays off", cg_path)
        else:
            # Of the cgroup only the processes with liblttng-ust mapped are kept, by default: on the Pro pal_startup.service also contains shells and supervisors that are not nodes and emit nothing, and every extra pid is one psutil row per window.
            # The answer of /proc/<pid>/maps is read ONCE per pid (cache in state), because a process does not become instrumented later.
            instrumented_only = bool(sm.get("psutil_extra_cgroup_solo_strumentati",
                                            True))
            cache = getattr(state, "_cgroup_instrumented", None)
            if cache is None:
                cache = state._cgroup_instrumented = {}
            for pid in from_cgroup:
                if instrumented_only:
                    if pid not in cache:
                        cache[pid] = is_instrumented_process(pid)
                    if not cache[pid]:
                        continue
                candidates.setdefault(pid, ("cgroup", cg_path))

    if not candidates:
        return count

    me = os.getpid()
    new = []
    with state.lock:
        named_pids = {p for n, p in state.node_pid_map.items()
                      if not is_placeholder(n)}
        for pid in sorted(candidates):
            if pid <= 0 or pid == me or pid in state.dead_pids:
                continue
            if pid in named_pids:
                count["already_known"] += 1
                continue
            name = placeholder_name(pid)
            if not state.should_track_node(name):
                continue
            if state.node_pid_map.get(name) == pid:
                continue                    # already registered in an earlier cycle
            match_kind, descr = candidates[pid]
            state.register_node_mapping(name, pid, "processo_tracciato",
                                        match_kind=match_kind)
            count[match_kind] += 1
            new.append((name, match_kind, descr))

    for name, match_kind, descr in new:
        log.info("Traced process without a name: %s (%s: %s) sampled by "
                 "psutil as a placeholder", name, match_kind, descr)
    return count


def attribution_summary(state: SharedState) -> dict:
    """Summary of the PID attribution, for the end of the session.

    Four classes that do not overlap:
      - with a PID of their own: match "tracepoint", "esatto", "ros_args" or "sottostringa";
      - hosted and attributed: PID inherited from a discovery.ospiti rule;
      - hosted and unattributable: declared not attributable, never mapped;
      - without explanation: no PID and no rule. The only ones that deserve the final warning.
    """
    mapped = set(state.node_pid_map)
    # Placeholders of the traced processes without a name (discover_traced_processes): they are not nodes with a PID of their own, they are processes of which only the PID is known; counted apart, with the source (lttng_list or cgroup).
    placeholders = {n: state.node_match_kind.get(n, "")
                    for n in sorted(mapped) if is_placeholder(n)}
    mapped = mapped.difference(placeholders)
    hosted = sorted(
        n for n in mapped
        if str(state.node_match_kind.get(n, "")).startswith("ospitato:"))
    with_own_pid = sorted(mapped.difference(hosted))
    unattributable = sorted(state.unattributable_hosted_nodes - mapped)
    unexplained = sorted(state.nodes_without_pid_warned - mapped
                         - state.unattributable_hosted_nodes)
    return {
        "nodi_con_pid_proprio": len(with_own_pid),
        "nodi_ospitati_attribuiti": len(hosted),
        "nodi_ospitati_ignoti": len(unattributable),
        "nodi_senza_spiegazione": len(unexplained),
        "processi_tracciati_senza_nome": len(placeholders),
        "ospitati_attribuiti": hosted,
        "ospitati_ignoti": unattributable,
        "senza_spiegazione": unexplained,
        "segnaposto_processi_tracciati": placeholders,
    }


# Name of the kind of match for each rank, declared later in attribution_source. The substring (rank 1) wins ONLY if no process offers an exact match or a __node:= token: it is the case of the /controller_manager wrapper, which can absorb by substring the metrics of other nodes (14,235 rows in an early set of recordings).
_RANK_NAME = {3: "esatto", 2: "ros_args", 1: "sottostringa"}


def _declared_node(cmdline: list) -> Optional[str]:
    """The name after __node:= in the command line, or None if there is none."""
    for tok in cmdline:
        if tok.startswith("__node:="):
            return tok[len("__node:="):]
    return None


def _substring_evidence(cmdline: list, search_name: str) -> bool:
    """True if the command line contains search_name in a position that is evidence of the node, according to the criterion below (rank 1).

    A plain `search_name in " ".join(cmdline)`, any position, puts /mobile_base_controller on the PID of twist_mux, whose command line is
        twist_mux --ros-args ... -r cmd_vel_out:=mobile_base_controller/cmd_vel_unstamped
    and in simulation 7,549 callbacks per window of the controller would come out with the PID and the psutil metrics of twist_mux. On a robot the same mechanism acts on other names.

    CRITERION, token by token (a token is an argv entry, never the joined string):
      1. a token `a:=b` (remap -r/--remap, parameter -p, __ns:=) carries evidence ONLY if the name is in part `a`, that is in the name the process remaps: for a private topic `/<node>/...` that node is its own (e.g. play_motion2_node has `-r /play_motion2_executor/robot_description:=/robot_description` and really hosts /play_motion2_executor). The name in part `b` (the target of the remap) NEVER counts: it is a topic of another node, the twist_mux case. An exact `__node:=<name>` does not get here (it is rank 2); `__node:=<name>_other` has the name in `b` and does not count.
      2. if the process declares `__node:=Z` with Z different from the name searched, no token after `--ros-args` counts (neither remaps nor --params-file with a path containing the name): those tokens describe Z.
      3. everything else counts as always: the path of a script (`/opt/pal/alum/lib/twist_mux/joystick_relay.py`), a free argument before `--ros-args`, the line of an orchestration shell (which loses anyway against an exact match, see rank 3).
    """
    declared = _declared_node(cmdline)
    other_node = declared is not None and declared != search_name
    after_ros_args = False
    for tok in cmdline:
        if tok == "--ros-args":
            after_ros_args = True
            continue
        if tok == "--" and after_ros_args:
            # A "--" after --ros-args closes the ROS arguments.
            after_ros_args = False
            continue
        if search_name not in tok:
            continue
        if other_node and after_ros_args:
            continue                                    # rule 2
        if ":=" in tok:
            left = tok.split(":=", 1)[0]
            if search_name in left:
                return True                             # rule 1, part a
            continue                                    # rule 1, part b
        return True                                     # rule 3
    return False

def _find_node_pid(node_name: str, procs=None) -> tuple[Optional[int], Optional[str]]:
    """Search /proc for the process backing a node name.

    Match ranking (highest wins, first-found breaks ties):
      3. exact: basename(cmdline[0]) == name, or comm == name (comm is
         truncated to 15 chars): covers executables named after the node
         and processes renamed via setproctitle/prctl;
      2. ros-args: a "__node:=<name>" token in the cmdline;
      1. substring in the cmdline, with the criterion of _substring_evidence (not "anywhere": a name inside the target of a remap or after --ros-args of a process that declares another __node:= does not count). Because the whole
         process list is scanned before deciding, a substring match is
         returned ONLY when no exact or ros-args match exists anywhere.

    The ranking exists because orchestration shells (e.g. run_one.sh)
    carry the node name inside their own argv (--anomaly "... --node-name
    X ...") and would win a plain first-substring-match scan, attributing
    the node's metrics to the wrong PID.

    Args:
        node_name: full ROS 2 node name.
        procs: iterable of process-like objects with an .info dict
            (pid, cmdline, name). Default: psutil.process_iter. Injectable
            for tests on machines without ROS.

    Returns:
        (pid, match_kind) where match_kind is "esatto", "ros_args" or
        "sottostringa"; (None, None) if not found.
    """
    # Strip leading slash for cmdline matching
    # /amcl → "amcl", /head_controller/safe_command_node → "safe_command_node"
    search_name = node_name.split("/")[-1]
    ros_token = f"__node:={search_name}"

    best_pid: Optional[int] = None
    best_rank = 0
    try:
        if procs is None:
            procs = psutil.process_iter(["pid", "cmdline", "name"])
        for proc in procs:
            try:
                cmdline = proc.info.get("cmdline") or []
                if not cmdline:
                    continue
                comm = proc.info.get("name") or ""
                base0 = cmdline[0].rsplit("/", 1)[-1]
                if base0 == search_name or comm == search_name[:15]:
                    rank = 3
                elif any(tok == ros_token for tok in cmdline):
                    rank = 2
                elif _substring_evidence(cmdline, search_name):
                    rank = 1
                else:
                    continue
                if rank > best_rank:
                    best_rank = rank
                    best_pid = proc.info["pid"]
                    if rank == 3:
                        break
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
    except Exception:
        pass

    if best_pid is None:
        return None, None
    return best_pid, _RANK_NAME[best_rank]
