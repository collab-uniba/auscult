#!/usr/bin/env python3
"""Admission gate of a recorded block: twelve go/no-go criteria on a block already transferred and decoded.

It runs on the server AFTER the transfer of the block and AFTER the decoding of the 00_baseline with the creation session
(postprocess.py <session> --ponte <block>/ponte/ctf). It reads only files already written: INDICE.tsv,
ponte/riavvio.json, ponte.json and aggregated_000.csv of the baseline, memoria.json, coabitazione.json, and the
decoded runs. It touches nothing. It exits 0 if every applicable criterion passes, 1 otherwise.

The criteria:
  1. named nodes in the baseline >= NOMINATI_MIN and anonymous nodes with a trace (unknown_<pid> with callbacks,
     publications or takes, not one of our nodes) = 0;
  2. events discarded by the creation session = 0 (line "# ponte: eventi_scartati=N" of INDICE.tsv and eventi_scartati of
     riavvio.json);
  3a. no psutil row emptied by the creation session (ponte.json, righe.righe_psutil_svuotate = 0), or only on nodes that are
     reborn by design and declared by name;
  3b. psutil on ros2_control_node: ALL the rows of the baseline with the pid of the process that hosts
     /controller_manager have rss_mb_mean;
  4a. all the nodes back after the restart of the stack (riavvio.json: tornati_tutti, and as many nodes after as
     before, without the declared pools of variable size);
  4b. the cgroups delegated again after the restart (CGROUP_ATTESI paths);
  5. motion witness "si" in every run of the INDEX (column movimento);
  6. resident memory added by the creation session: median rss_mb_mean of /twist_mux in the baseline within +60 MiB of the
     reference without creation session (RIFERIMENTO_RSS=0 skips it where there is no reference);
  7. memory guard with verdict ok in every run (memoria.json), and cohabitation sentinel not CONTAMINATA
     (coabitazione.json);
  8. state of the stack run by run: in the clean prefix of every run the total of callbacks per window within
     TOLL_CB of the baseline and the nodes with callbacks at least QUOTA_NODI of those of the baseline (not
     applicable to a block of baseline only);
  9. the CTF streams per cpu complete in every run (none below half the median of the streams of its session);
  10. no node active at the start of the baseline goes silent inside the baseline (a warning unless
     CRITERIO_10_BOCCIA=1).
"""
import csv
import glob
import json
import os
import re
import sys

TWIST_MUX_RSS_REFERENCE = 896.9   # baseline without creation session on the TIAGo Pro, median over 89 windows
RSS_OFFSET_MAX_MIB = 60.0         # 30 expected + margin
#: THE POOLS OF VARIABLE SIZE, left out of the count of criterion 4a.
#: `eulero_db_client_impl` is the pool of clients of the data layer of PAL: its size depends on how many connections
#: are needed, so after a restart of the stack it can have fewer instances without anything being broken (seven
#: before and five after on one block of the TIAGo, which explain exactly the drop from 172 to 170 nodes; seven
#: against six on another; intermittent). In both cases the canonical FAMILIES all come back, 136 against 136.
#: They are excluded by DECLARED NAME and not by a heuristic: a new family is added here by hand, with the
#: measurement next to it.
VARIABLE_POOLS = (
    "/eulero_db_client_impl",
)


def _family(name: str) -> str:
    """The name without its variable tail, with the same rule as robot/run_block.sh.

    run_block.sh does `sed -E 's/_[0-9a-f]{6,}$//; s/_[0-9]+$//'` to compare the families: here it is repeated
    identically, otherwise the two tools would say different things about the same creation session.
    """
    name = re.sub(r"_[0-9a-f]{6,}$", "", name)
    name = re.sub(r"_[0-9]+$", "", name)
    return name


def _count_without_pools(path: str):
    """(nodes, excluded) reading a list of names, without the declared pools."""
    try:
        with open(path) as f:
            names = [r.strip() for r in f if r.strip()]
    except OSError:
        return None, 0
    kept = [n for n in names if _family(n) not in VARIABLE_POOLS]
    return len(kept), len(names) - len(kept)


NAMED_MIN = int(os.environ.get("NOMINATI_MIN", "159"))  # TIAGo Pro 159; TIAGo: NOMINATI_MIN=150


def read_json(p):
    try:
        with open(p) as f:
            return json.load(f)
    except Exception as e:  # noqa: BLE001
        return {"_errore": str(e)}


def main(block):
    outcomes = []

    # A criterion has THREE states, not two. "NA" means that the criterion does not apply to this block (the
    # criterion 8 on a block of baseline only), and a criterion that does not apply leaves the count instead of
    # being a pass given for free or a rejection made up. It is passed as ok="NA".
    def crit(name, ok, detail):
        outcomes.append((name, ok, detail))
        label = "NA" if ok == "NA" else ("PASS" if ok else "NO-GO")
        print(f"  [{label}] {name}: {detail}")

    print(f"Gate of the block {block}")
    # INDEX
    index = os.path.join(block, "INDICE.tsv")
    rows = []
    creation_session_line = ""
    with open(index) as f:
        for r in f:
            if r.startswith("# ponte:"):
                creation_session_line = r.strip()
            elif not r.startswith("#") and not r.startswith("run\t"):
                rows.append(r.rstrip("\n").split("\t"))
    mov = [r[7] if len(r) > 7 else "?" for r in rows]
    crit("5. motion witness 'si' in every run", all(m == "si" for m in mov) and len(mov) > 0,
         f"{mov.count('si')}/{len(mov)} runs with 'si' ({', '.join(mov)})")

    # creation session / restart
    restart = read_json(os.path.join(block, "ponte", "riavvio.json"))
    discarded = restart.get("eventi_scartati", None)
    discarded_index = None
    for tok in creation_session_line.split():
        if tok.startswith("eventi_scartati="):
            discarded_index = int(tok.split("=")[1])
    crit("2. events discarded by the creation session = 0", (discarded == 0 or discarded is None) and (discarded_index == 0 or discarded_index is None) and not (discarded is None and discarded_index is None),
         f"riavvio.json eventi_scartati={discarded}, INDEX '{creation_session_line}'")
    # 4a: the comparison is made WITHOUT the pools of variable size declared in VARIABLE_POOLS, when the lists of
    # names are there. When they are not (older blocks did not write them) the raw count of riavvio.json is used and
    # the report SAYS so, so that a 4a verified on the families is told apart from one verified on bare names.
    raw_before = restart.get("n_nodi_prima")
    raw_after = restart.get("n_nodi_dopo")
    fam_before, excl_before = _count_without_pools(os.path.join(block, "ponte", "nodi_prima.txt"))
    fam_after, excl_after = _count_without_pools(os.path.join(block, "ponte", "nodi_dopo.txt"))
    if fam_before is not None and fam_after is not None:
        ok_4a = bool(restart.get("tornati_tutti")) and fam_after >= fam_before
        det_4a = (f"without the declared pools {fam_before} before and {fam_after} after "
                  f"(raw {raw_before} and {raw_after}; excluded {excl_before} and {excl_after} "
                  f"instances of {','.join(VARIABLE_POOLS)}), "
                  f"tornati_tutti={restart.get('tornati_tutti')} in "
                  f"{restart.get('secondi_ponte_prima_della_baseline')} s of creation session")
    else:
        ok_4a = bool(restart.get("tornati_tutti")) and (raw_after or 0) >= (raw_before if raw_before is not None else 999)
        det_4a = (f"on the RAW counts because ponte/nodi_prima.txt is not there: "
                  f"before {raw_before} after {raw_after} "
                  f"tornati_tutti={restart.get('tornati_tutti')} in "
                  f"{restart.get('secondi_ponte_prima_della_baseline')} s of creation session")
    crit("4a. nodes back after the restart", ok_4a, det_4a)
    # In simulation (DELEGA_CGROUP_PATHS empty) there is no delegation to redo: CGROUP_ATTESI=0 declares it; on the
    # robots they are 6.
    CGROUPS_EXPECTED = int(os.environ.get("CGROUP_ATTESI", "6"))
    crit("4b. cgroups delegated after the restart", len(restart.get("cgroup_delegati", [])) == CGROUPS_EXPECTED,
         f"{len(restart.get('cgroup_delegati', []))} paths")

    # baseline decoded with the creation session
    sess = sorted(glob.glob(os.path.join(block, "00_baseline", "traces", "session_*")))
    if not sess:
        crit("1/3/6. baseline decoded", False, "no traces/session_* in the 00_baseline")
    else:
        s = sess[-1]
        pj = read_json(os.path.join(s, "ponte.json"))
        emptied = pj.get("righe", {}).get("righe_psutil_svuotate", None)
        # On a block in which nodes are REBORN BY DESIGN (reserved: /slam_toolbox and /lifecycle_manager_slam shut
        # down once the map is saved, /amcl, /map_server, /map_saver and /lifecycle_manager_localization restart
        # with new pids) the creation session empties the psutil rows of the dead pid, and requiring zero would reject the
        # design of the phases instead of a defect. The nodes expected to be reborn are declared BY NAME
        # (NODI_RINATI_ATTESI=/amcl,/map_server,...), like the variable pools of criterion 4a and the silent nodes
        # of criterion 8: never by heuristic. ponte.json does not say WHICH rows were emptied, only how many, and
        # gives the names of the CORRECTED rows in nodi_corretti, which is a superset (on a reserved block: 15
        # emptied out of 18 corrected). The check is therefore on the superset, which cannot let an undeclared
        # node pass.
        REBORN_EXPECTED = {x.strip() for x in os.environ.get("NODI_RINATI_ATTESI", "").split(",") if x.strip()}
        corrected = pj.get("nodi_corretti", {}) or {}
        undeclared = sorted(set(corrected) - REBORN_EXPECTED)
        if emptied == 0:
            crit("3a. ponte.json righe_psutil_svuotate = 0", True, "righe_psutil_svuotate=0")
        elif REBORN_EXPECTED and not undeclared:
            crit("3a. ponte.json righe_psutil_svuotate: only on DECLARED reborn nodes", True,
                 f"righe_psutil_svuotate={emptied}, rows corrected on {sorted(corrected)}, all declared in NODI_RINATI_ATTESI")
        else:
            crit("3a. ponte.json righe_psutil_svuotate = 0", False,
                 f"righe_psutil_svuotate={emptied}"
                 + (f"; nodes with corrected rows NOT declared in NODI_RINATI_ATTESI: {undeclared}"
                    if undeclared else "; NODI_RINATI_ATTESI not declared"))
        csvp = os.path.join(s, "aggregated_000.csv")
        if not os.path.exists(csvp):
            crit("1. baseline decoded", False, f"{csvp} is missing: run the postprocess with --ponte")
        else:
            import pandas as pd
            df = pd.read_csv(csvp, low_memory=False)
            names = df["node_name"].dropna().unique().tolist()
            anon = sorted(n for n in names if str(n).startswith("unknown_"))
            # The anonymous nodes that count are those WITH a trace channel (a process with events but without a
            # name in the creation session). The psutil-only placeholders of the processes without a node (the launch
            # python3 of PAL) are moved by the postprocess into processi_senza_nodo.csv; if an older CSV still has
            # them, they are not counted here. And an anonymous node with a trace whose pid the discovery maps onto
            # one of OUR nodes (/orchestrator_v2, when its registration with the tracer comes late) is not a hole
            # of the protocol: it is written down but does not reject.
            ours = ("/orchestrator_v2", "/collector_testimone_movimento",
                    "/collector_graph_snapshot", "/collector_osservatore_pub")
            our_pids = set()
            try:
                import json as _json
                npm = _json.load(open(os.path.join(s, "node_pid_map.json")))
                npm_nodes = npm.get("nodi", npm) if isinstance(npm, dict) else {}
                for n in ours:
                    for v in (npm_nodes.get(n) or []):
                        our_pids.add(int(v.get("pid", 0) if isinstance(v, dict) else v))
            except Exception:
                pass
            with_trace, our_anon, psutil_only = [], [], []
            for n in anon:
                r = df[df["node_name"] == n]
                has_trace = ((r["cb_count"].fillna(0) > 0) | (r["pub_count"].fillna(0) > 0) | (r["take_count"].fillna(0) > 0)).any()
                row_pid = int(r["pid"].dropna().iloc[0]) if r["pid"].notna().any() else 0
                pid = row_pid if row_pid > 0 else int(str(n).split("_")[1])
                if not has_trace:
                    psutil_only.append(n)
                elif pid in our_pids:
                    our_anon.append(n)
                else:
                    with_trace.append(n)
            crit(f"1. named >= {NAMED_MIN} and anonymous with a trace (not ours) = 0",
                 len(names) - len(anon) >= NAMED_MIN and len(with_trace) == 0,
                 f"named {len(names) - len(anon)}, anonymous with a trace {len(with_trace)} {with_trace[:5]}, "
                 f"our anonymous {len(our_anon)} {our_anon[:3]}, psutil-only placeholders {len(psutil_only)}")
            cm = df[df["node_name"] == "/controller_manager"]["pid"].dropna()
            if len(cm) == 0:
                crit("3b. psutil on ros2_control_node", False, "/controller_manager is not in the CSV")
            else:
                pid = int(cm.mode().iloc[0])
                p = df[df["pid"] == pid]
                with_rss = int(p["rss_mb_mean"].notna().sum())
                crit("3b. psutil on ros2_control_node (pid of /controller_manager)", with_rss == len(p) and len(p) > 0,
                     f"pid {pid}: {with_rss}/{len(p)} rows with rss_mb_mean, {p['node_name'].nunique()} nodes on the pid")
            tm = df[df["node_name"] == "/twist_mux"]["rss_mb_mean"].dropna()
            # RIFERIMENTO_RSS=0 skips the criterion: the reference holds only on the TIAGo Pro (a baseline without
            # creation session of that machine); on the TIAGo and in simulation the memory guard and the comparison with the
            # previous block are read.
            if os.environ.get("RIFERIMENTO_RSS", "") == "0":
                crit("6. rss offset of the creation session (skipped: no reference without creation session on this machine)", True,
                     f"/twist_mux median {tm.median():.1f} MiB" if len(tm) else "/twist_mux missing")
            elif len(tm) == 0:
                crit("6. rss offset of the creation session", False, "/twist_mux without psutil in the baseline")
            else:
                off = float(tm.median()) - TWIST_MUX_RSS_REFERENCE
                crit(f"6. rss offset of the creation session on /twist_mux <= +{RSS_OFFSET_MAX_MIB:.0f} MiB", off <= RSS_OFFSET_MAX_MIB,
                     f"median {tm.median():.1f} MiB, reference without creation session {TWIST_MUX_RSS_REFERENCE}, offset {off:+.1f} (expected +30)")

    # memory and sentinel on every run
    verdicts = []
    for r in rows:
        d = os.path.join(block, r[6]) if len(r) > 6 else None
        if d and os.path.isdir(d):
            m = read_json(os.path.join(d, "memoria.json"))
            c = read_json(os.path.join(d, "coabitazione.json"))
            verdicts.append((r[6], m.get("verdetto", "?"), c.get("verdetto", "?")))
    mem_ok = all(v[1] == "ok" for v in verdicts) and verdicts
    sentinel_ok = all(v[2] != "CONTAMINATA" for v in verdicts) and verdicts
    crit("7. memory guard ok and sentinel not CONTAMINATA in every run", bool(mem_ok and sentinel_ok),
         "; ".join(f"{v[0]}: memory {v[1]}, sentinel {v[2]}" for v in verdicts))

    # 8. State of the stack run by run. After a crisis of statsdcc a block can go on with eleven nodes silent and
    # the callbacks halved from one run on, with `ros2 node list` unchanged. In the clean prefix of every run (the
    # first PREFISSO_FIN windows) the total of the callbacks per window must stay within TOLL_CB of the median of
    # the baseline, and the nodes with callbacks must be at least QUOTA_NODI of those of the baseline. A run that
    # fails leaves by itself; the ones after are judged one by one.
    try:
        import pandas as pd
        PREFIX_WINDOWS = int(os.environ.get("PREFISSO_FIN", "6"))
        CB_TOLERANCE = float(os.environ.get("TOLL_CB", "0.30"))
        NODE_SHARE = float(os.environ.get("QUOTA_NODI", "0.90"))
        # Nodes that go silent because of a DECLARED fault of the robot and not because of a defect of the
        # recording. They are passed by name separated by commas (NODI_MUTI_ATTESI=/pb27_publisher_node,
        # /battery_diagnostic), leave the count of the share and stay written in the report as a warning. It serves
        # the pb27 of the TIAGo Pro: on one block it shuts itself down together with eight subscribers, and without
        # this declaration criterion 8 would reject a block accepted with the declared fault.
        SILENT_EXPECTED = {n.strip() for n in os.environ.get("NODI_MUTI_ATTESI", "").split(",") if n.strip()}
        def state(csvp, first=None):
            df = pd.read_csv(csvp, low_memory=False)
            if first:
                win = sorted(df["window_id"].unique())[:first]
                df = df[df["window_id"].isin(win)]
            named = df[~df["node_name"].astype(str).str.startswith("unknown_")]
            per_win = named.groupby("window_id")["cb_count"].sum()
            cb = float(per_win.median()) if len(per_win) else 0.0
            # "stable" nodes: with callbacks in at least half of the windows looked at (the diagnostics that speak
            # now and then do not count)
            share = named.groupby("node_name")["cb_count"].apply(lambda x: (x.fillna(0) > 0).mean())
            nodes = set(share[share >= 0.5].index)
            return cb, nodes
        # The baseline is compared on its PREFIX, not on the whole recording. With the long clean baseline (720
        # windows) the set of the nodes seen at least once is larger than that of any single minute (sporadic
        # nodes: eulero_db_client_impl_*, hri, ...), and the comparison with the first PREFISSO_FIN windows of a run
        # rejected healthy blocks (102 against 83 on one block, while the end of the baseline and the start of the
        # sham were identical at 83).
        cb_base, nodes_base = state(os.path.join(s, "aggregated_000.csv"), PREFIX_WINDOWS)
        det, all_ok = [], True
        for r in rows:
            if r[6] == "00_baseline":
                continue
            sr = sorted(glob.glob(os.path.join(block, r[6], "traces", "session_*", "aggregated_000.csv")))
            if not sr:
                det.append(f"{r[6]}: not decoded"); continue
            cb_r, nodes_r = state(sr[-1], PREFIX_WINDOWS)
            counted = nodes_base - SILENT_EXPECTED
            share = len(nodes_r & counted) / max(1, len(counted))
            ok_r = abs(cb_r - cb_base) <= CB_TOLERANCE * cb_base and share >= NODE_SHARE
            all_ok = all_ok and ok_r
            missing = sorted(counted - nodes_r)
            declared = sorted((nodes_base & SILENT_EXPECTED) - nodes_r)
            det.append(f"{r[6]}: cb/win {cb_r:.0f} ({cb_r / cb_base * 100:.0f}% of the baseline {cb_base:.0f}), nodes with callbacks {len(nodes_r & counted)}/{len(counted)}"
                       + (f" [declared silent: {len(declared)}]" if declared else "")
                       + (f", silent: {missing[:6]}" if missing and not ok_r else "") + (" OK" if ok_r else " OUT"))
        # On a block of baseline only, the loop skips 00_baseline and no run is left: bool(all_ok and det) would be
        # bool(True and []) = False, a rejection because there is nothing to say. The guard `and det` catches «runs
        # declared and none decoded», which stays NO-GO: that case is told apart from this one because the INDEX
        # declares runs beyond the baseline and det fills with «not decoded». Without declared runs the criterion
        # does NOT APPLY.
        if not [r for r in rows if len(r) > 6 and r[6] != "00_baseline"]:
            crit("8. state of the stack run by run (NOT APPLICABLE: block of baseline only)", "NA",
                 f"the INDEX declares {len(rows)} row(s) and they are all 00_baseline: no run to compare with the reference")
        else:
            crit("8. state of the stack run by run (clean prefix against the baseline)", bool(all_ok and det), "; ".join(det))
    except Exception as e:
        crit("8. state of the stack run by run", False, f"cannot be computed: {e}")

    # 9. CTF streams per cpu. A ros2channel_N stream stopped halfway through a run lowers all the counts by 1/16 and
    #    no counter of lttng says so (0 discarded). A stream below half the median of the streams of the same
    #    session is stopped.
    try:
        import statistics
        det = []; all_ok = True
        for rd in sorted(glob.glob(os.path.join(block, "[0-9][0-9]_*"))):
            files = glob.glob(os.path.join(rd, "traces", "session_*", "ctf", "ust", "uid", "*", "64-bit", "ros2channel_*"))
            if not files:
                continue
            sizes = {os.path.basename(f): os.path.getsize(f) for f in files}
            med = statistics.median(sizes.values())
            stopped = [k for k, v in sizes.items() if v < 0.5 * med]
            if stopped:
                all_ok = False
                det.append(f"{os.path.basename(rd)}: STOPPED {stopped} (median {med/1e6:.0f} MB)")
            else:
                det.append(f"{os.path.basename(rd)}: {len(sizes)} streams ok")
        crit("9. CTF streams per cpu complete in every run (none below half the median)", all_ok and bool(det), "; ".join(det))
    except Exception as e:
        crit("9. CTF streams per cpu", False, f"cannot be computed: {e}")

    # 10. Nodes that go silent inside the baseline. A node can change regime minutes after the restart of the stack
    #     and leave its subscribers at zero callbacks for almost all the baseline; criterion 8 compares the runs
    #     with the baseline and does not see it. Here: a node active in the first 10 windows of the baseline
    #     (median of cb_count > 0) that stays at zero in more than half of the following windows is a change of
    #     regime inside the reference. Our nodes (collector_, degrading, orchestrator) are left out.
    try:
        import statistics
        base = sorted(glob.glob(os.path.join(block, "00_baseline", "traces", "session_*", "aggregated_000.csv")))
        silent = []; n_active = 0
        if base:
            series = {}
            with open(base[0]) as fh:
                for r in csv.DictReader(fh):
                    n = r["node_name"]
                    if any(x in n for x in ("collector_", "degrading", "orchestrator", "hri_memory")):
                        continue
                    try:
                        series.setdefault(n, {})[int(r["window_id"])] = float(r["cb_count"] or 0)
                    except ValueError:
                        pass
            for n, d in series.items():
                ws = sorted(d)
                if len(ws) < 30:
                    continue
                first = [d[w] for w in ws[:10]]
                if statistics.median(first) <= 0:
                    continue
                n_active += 1
                rest = [d[w] for w in ws[10:]]
                zeros = sum(1 for v in rest if v == 0)
                if zeros > 0.5 * len(rest):
                    first_zero = next((w for w in ws[10:] if d[w] == 0), None)
                    silent.append(f"{n} (zero from w{first_zero}, {zeros}/{len(rest)} windows)")
        # The criterion is a WARNING (it passes, and prints the silent nodes): the decision is taken block by block.
        # CRITERIO_10_BOCCIA=1 makes it blocking.
        reject = os.environ.get("CRITERIO_10_BOCCIA", "0") == "1"
        crit("10. no node active at the start of the baseline goes silent inside the baseline" + ("" if reject else " (WARNING, does not reject)"),
             bool(base) and (not silent or not reject),
             (f"{n_active} nodes active in the first 10 windows; SILENT: {silent[:10]}" if silent else f"{n_active} nodes active in the first 10 windows, none goes silent") if base else "baseline not decoded")
    except Exception as e:
        crit("10. nodes that go silent in the baseline", False, f"cannot be computed: {e}")

    applicable = [e for e in outcomes if e[1] != "NA"]
    n_na = len(outcomes) - len(applicable)
    n_ok = sum(1 for e in applicable if e[1])
    tail = "" if not n_na else f", {n_na} not applicable" if n_na == 1 else f", {n_na} not applicable"
    print(f"OUTCOME: {'GO' if n_ok == len(applicable) else 'NO-GO'} ({n_ok}/{len(applicable)} criteria{tail})")
    if n_na:
        for e in outcomes:
            if e[1] == "NA":
                print(f"  not applicable: {e[0]}")
    return 0 if n_ok == len(applicable) else 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: admission_gate.py <folder of the decoded block>")
        sys.exit(2)
    sys.exit(main(sys.argv[1]))
