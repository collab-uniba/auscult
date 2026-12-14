#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M4: the jump with respect to the parent, on the ROS 2 graph.

Mechanism: the culprit is not the node with the highest score, it is the node with the largest POSITIVE jump with respect to the parent with the highest score.
Source of the mechanism: SMOOTH TRAVERSAL, Algorithm 1 of Orchard, Okati, Garrido Mejia, Blobaum, Janzing, NeurIPS 2025, arXiv:2406.05014.

No training. One pass on the graph over the scores of the canonical model.

Two variants, to be reported ALWAYS side by side:
  M4-A  faithful to the paper: a node without live parents takes maximum-of-parents equal to zero, so jump = score. For root nodes M4-A IS the ordering by score.
  M4-B  COUNTED abstention: a node without live parents cannot be judged by the mechanism and is excluded from the ranking. The count of abstentions is a result, not a discard.

The difference between A and B is the whole point of this file. On our target M4-A returns a number that is the ordering by score with a graph hat on; M4-B says so instead of hiding it.

No names: the node name serves only to group the rows of that node and to join the CSV to the graph. No learned parameter, no stored reference, no edge crosses machines. The graph is read on the current machine.

Usage:
  python -m ros2_anomaly.detectors.name_free.mechanisms.M4_graph_jump --dataset C2_robot --arm stack_node
  python -m ros2_anomaly.detectors.name_free.mechanisms.M4_graph_jump --dataset C2_robot --rename-only
"""

import argparse
import bisect
import collections
import csv
import datetime
import hashlib
import json
import math
import os
import random
import statistics
import struct
import sys

from ros2_anomaly.config import CAMPAIGN_DATASETS_DIR, RAW_ARCHIVE_DIR
from ros2_anomaly.orchestration.launch import perimeter_names as PN

# ---------------------------------------------------------------------------
# CONSTANTS DECLARED BEFORE MEASURING. None of these is touched after having
# seen a number. Whoever changes one redoes the declaration and writes it in the .md.
# ---------------------------------------------------------------------------

ROOT_DATA = str(CAMPAIGN_DATASETS_DIR)
ARCHIVES = {
    "C2_robot": str(RAW_ARCHIVE_DIR / "tiago"),
    "C1_sim": str(RAW_ARCHIVE_DIR / "simulation"),
}

# The sealed boots: they are the confirmation, they enter no
# summary statistic nor any calibration. The perimeter says
# which they are for (machine, block): PN.is_sealed(run, dataset). SEALED stays
# for whoever indexes it by dataset (the M4_metro and M4_rinomina_forte scripts):
# the sealed blocks PRESENT in the manifest of each dataset, with its machine;
# on C2_robot and C1_sim they are the four and the two of before.
SEALED = {ds: tuple(f"block{b}" for b in PN.forbidden_blocks(os.path.join(ROOT_DATA, ds), PN.SEALED))
          for ds in ("C2_robot", "C1_sim")}

SEEDS = (0, 1, 7, 42, 101, 555, 2024, 8888)   # eight frozen seeds
PHI_DECLARED = (0.50, 0.20)                # primary and secondary pruning
NMIN_REF = 20                                # minimum reference windows per column
NMIN_COL = 5                                 # minimum judgeable columns per node
ZMAX = 1.0e3                                 # declared ceiling of the standardised deviation
TOLL_FIN = (1, 3)                            # tolerance in windows at the edges of the degradation
REL_SCALE_FLOOR = 1.0e-3                     # relative floor of the robust scale
ABS_SCALE_FLOOR = 1.0e-9                     # absolute floor of the robust scale
NON_DEGENERATE_SHARE = 0.50                  # G3: minimum share of nodes with jump != score
MIN_ROLE_CARD = 10                           # G7: minimum cardinality of the structural class
RENAMING_SEED = 20261017                     # seed of the permutation of the names

# Columns that are not a quantity. They do not enter the score.
# attribution_source, generation, psutil_owner are labels; node_name and pid
# are identity; window_* is time. V09 forbids the d30_*, V10 forbids
# io_write_kbs, V12 forbids cpu_freq_ghz.
EXCLUDED = {
    "window_start", "window_end", "window_id", "node_name", "pid",
    "attribution_source", "generation", "psutil_owner",
    "io_write_kbs", "cpu_freq_ghz",
    "d30_rss_mb_mean", "d30_cpu_pct_mean", "d30_num_threads_mean",
    "d30_vol_ctx_per_s", "d30_invol_ctx_per_s",
}

MISSING = ("", "nan", "NaN", "NA", "None", None)


# ---------------------------------------------------------------------------
# GRAPH
# ---------------------------------------------------------------------------

def graph_path(archive, run):
    """graph.json of the run. A single snapshot per run, taken before the injection."""
    block, rest = run.split("__", 1)
    for sub in ("second_pass_blocks", "blocks"):
        p = os.path.join(archive, sub, block, rest, "graph.json")
        if os.path.exists(p):
            return p
    return None


def load_graph(path, phi):
    """Nodes and directed edges, with pruning by CARDINALITY only.

    A topic is discarded if its publishers or its subscribers exceed phi times the nodes of the graph. No topic name in input: the rule transfers to a new machine.
    """
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    topics = d.get("topics", [])
    nodes = set()
    for t in topics:
        for p in t.get("publisher", []):
            nodes.add(p["node"])
        for s in t.get("subscriber", []):
            nodes.add(s["node"])
    # The limit depends on the SIZE of the graph. V11 forbids features derived
    # from the size of the graph without verification: here the size enters only as
    # the denominator of a threshold, and the snapshot is a single one per run, so it cannot
    # separate reference from degradation. The counter is in diag and must be looked at.
    lim = int(phi * len(nodes)) if phi else None
    edges = set()
    discarded = 0
    for t in topics:
        pub = [p["node"] for p in t.get("publisher", [])]
        sub = [s["node"] for s in t.get("subscriber", [])]
        if lim is not None and (len(pub) > lim or len(sub) > lim):
            discarded += 1
            continue
        for p in pub:
            for s in sub:
                if p != s:
                    edges.add((p, s))
    diag = {
        "n_topic": len(topics),
        "n_discarded_topic": discarded,
        "n_graph_nodes": len(nodes),
        "cardinality_limit": lim,
        "n_edges": len(edges),
        "when_ns": d.get("when_ns"),
    }
    return nodes, edges, diag


def strong_components(nodes, edges):
    """Iterative Tarjan. It serves the DECLARATION: the ROS graph is not a polytree."""
    succ = collections.defaultdict(list)
    for p, s in edges:
        succ[p].append(s)
    index = {}
    low = {}
    on_stack = set()
    stack = []
    counter = [0]
    comp = []
    for root in sorted(nodes):
        if root in index:
            continue
        work = [(root, iter(succ.get(root, ())))]
        index[root] = low[root] = counter[0]
        counter[0] += 1
        stack.append(root)
        on_stack.add(root)
        while work:
            node, it = work[-1]
            advanced = False
            for v in it:
                if v not in index:
                    index[v] = low[v] = counter[0]
                    counter[0] += 1
                    stack.append(v)
                    on_stack.add(v)
                    work.append((v, iter(succ.get(v, ()))))
                    advanced = True
                    break
                if v in on_stack:
                    low[node] = min(low[node], index[v])
            if advanced:
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[node])
            if low[node] == index[node]:
                c = []
                while True:
                    w = stack.pop()
                    on_stack.discard(w)
                    c.append(w)
                    if w == node:
                        break
                comp.append(c)
    non_trivial = [c for c in comp if len(c) > 1]
    undirected_edges = len({(min(p, s), max(p, s)) for p, s in edges})
    return {
        "scc_not_trivial": len(non_trivial),
        "scc_max": max((len(c) for c in non_trivial), default=1),
        "edges_not_oriented": undirected_edges,
        "excess_over_tree": undirected_edges - max(0, len(nodes) - 1),
        "e_polytree": len(non_trivial) == 0 and undirected_edges <= max(0, len(nodes) - 1),
    }


# ---------------------------------------------------------------------------
# SCORE PER NODE: variation INSIDE the node, never absolute value (V22)
# ---------------------------------------------------------------------------

def read_session(path, mapping=None):
    """{node: {column: {window: value}}} and the sorted list of windows.

    `mapping` renames the nodes: it serves the renaming invariance check.
    """
    per = collections.defaultdict(lambda: collections.defaultdict(dict))
    windows = set()
    with open(path, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        columns = tuple(sorted(c for c in rd.fieldnames if c not in EXCLUDED))
        for row in rd:
            w = row["window_start"]
            windows.add(w)
            n = row["node_name"]
            if mapping is not None:
                n = mapping.get(n, n)
            dn = per[n]
            for c in columns:
                v = row.get(c)
                if v in MISSING:
                    continue
                try:
                    x = float(v)
                except (TypeError, ValueError):
                    continue
                if math.isnan(x) or math.isinf(x):
                    continue
                dn[c][w] = x
    return per, sorted(windows), columns


def robust_scale(values):
    """Median and robust scale with a DECLARED FLOOR.

    MAD times 1.4826; if null, IQR over 1.349; if null, the range; and under all a relative floor plus an absolute one. Without a floor freezing produces scores of the order of 1e9, which are not a result but a division by zero in disguise.
    """
    m = statistics.median(values)
    mad = statistics.median([abs(x - m) for x in values]) * 1.4826
    if mad > 0.0:
        s, route = mad, "mad"
    else:
        ordered = sorted(values)
        n = len(ordered)
        q1 = ordered[n // 4]
        q3 = ordered[(3 * n) // 4]
        iqr = (q3 - q1) / 1.349
        if iqr > 0.0:
            s, route = iqr, "iqr"
        else:
            rng = ordered[-1] - ordered[0]
            s, route = (rng, "width") if rng > 0.0 else (0.0, "floor")
    floor = REL_SCALE_FLOOR * abs(m) + ABS_SCALE_FLOOR
    if s < floor:
        s, route = floor, "floor"
    return m, s, route


def node_scores(ref, tst, test_windows, columns, start_s, end_s, toll_fin, win_len=10.0):
    """Score per node and series per window.

    S(n) = maximum over judgeable columns and over degradation windows of the standardised deviation IN THE NODE'S OWN UNITS, with ceiling ZMAX.
    """
    if not test_windows:
        return None
    t0 = datetime.datetime.fromisoformat(test_windows[0])
    sec = {w: (datetime.datetime.fromisoformat(w) - t0).total_seconds() for w in test_windows}
    margin = toll_fin * win_len
    degraded = [w for w in test_windows if start_s - margin <= sec[w] <= end_s + margin]
    if not degraded:
        return None
    degraded_set = set(degraded)

    S = {}
    z_per_window = collections.defaultdict(dict)   # node -> window -> max z
    counters = collections.Counter()
    for n in sorted(tst):
        best = 0.0
        n_col = 0
        local = {}
        for c in columns:                       # canonical order, does not depend on the names
            series_t = tst[n].get(c)
            if not series_t:
                continue
            vr = list(ref.get(n, {}).get(c, {}).values())
            if len(vr) < NMIN_REF:
                counters["columns_without_reference"] += 1
                continue
            m, s, route = robust_scale(vr)
            counters["scale_" + route] += 1
            n_col += 1
            for w, x in series_t.items():
                z = abs(x - m) / s
                if z > ZMAX:
                    z = ZMAX
                    counters["cells_to_ceiling"] += 1
                if z > local.get(w, -1.0):
                    local[w] = z
                if w in degraded_set and z > best:
                    best = z
        if n_col >= NMIN_COL:
            S[n] = best
            z_per_window[n] = local
            counters["judgeable_nodes"] += 1
        else:
            counters["column_few_discarded_nodes"] += 1
    return {
        "S": S,
        "z_window": dict(z_per_window),
        "degradation": degraded,
        "windows": test_windows,
        "seconds": sec,
        "counters": counters,
    }


# ---------------------------------------------------------------------------
# THE JUMP, AND THE ABSTENTION
# ---------------------------------------------------------------------------

def live_parents(edges, alive):
    g = collections.defaultdict(set)
    for p, s in edges:
        if p in alive and s in alive:
            g[s].add(p)
    return g


def jump(S, alive, par, variant):
    """M4-A: root -> jump = score. M4-B: root -> abstention.

    The maximum over the parents is a max over non-NaN floats, so it does not depend on the iteration order and survives renaming bit for bit.
    """
    values = {}
    abstained = set()
    for n in alive:
        parents = par.get(n)
        if parents:
            mx = max(S[p] for p in parents)
            d = S[n] - mx
            values[n] = d if d > 0.0 else 0.0
        elif variant == "A":
            values[n] = S[n]
        else:
            abstained.add(n)
    return values, abstained


def cardinality_null(S, alive, par, seeds=SEEDS):
    """MANDATORY NULL: the maximum over a RANDOM set of the
    SAME cardinality as the neighbourhood is subtracted. It measures how much of the gain comes from
    subtracting a high order statistic over k peers, and how much from the true edges.

    INDICES are sampled over a sorted list of scores, not names: so the
    null itself is invariant to renaming. Sampling from `sorted(alive)`
    would depend on the name.
    """
    points = sorted(S[n] for n in alive)
    tables = []
    for sm in seeds:
        rnd = random.Random(sm)
        fin = {}
        for n in sorted(alive):
            k = len(par.get(n, ()))
            if k == 0:
                fin[n] = S[n]
                continue
            i = bisect.bisect_left(points, S[n])
            available = points[:i] + points[i + 1:]
            if not available:
                fin[n] = S[n]
                continue
            idx = rnd.sample(range(len(available)), min(k, len(available)))
            d = S[n] - max(available[j] for j in idx)
            fin[n] = d if d > 0.0 else 0.0
        tables.append(fin)
    return tables


def degree_expectation(S, alive, par):
    """The control that uses ONLY the degree and no edge: the expectation of the
    maximum of k draws from the population of scores is subtracted. If this ties the
    true jump, the identity of the edges is worth nothing.
    """
    points = sorted(S[n] for n in alive)
    M = len(points)

    def expected(k):
        if k <= 0 or M == 0:
            return 0.0
        return points[min(M - 1, int(k / (k + 1.0) * M))]

    return {n: S[n] - expected(len(par.get(n, ()))) for n in alive}


def rank(values, target):
    """Rank with explicit ties. NEVER broken by name: breaking a tie with
    `sorted(..., key=name)` is identity through the back door.
    """
    if target not in values:
        return None
    v = values[target]
    above = sum(1 for x in values.values() if x > v)
    ties = sum(1 for x in values.values() if x == v)
    n = len(values)
    return {
        "rank": above + 1,
        "tied": ties,
        "candidates": n,
        "rank_norm": (above / (n - 1)) if n > 1 else 0.0,
        "first_single": above == 0 and ties == 1,
        "tie_at_first": above == 0 and ties > 1,
    }


# ---------------------------------------------------------------------------
# ONE RUN
# ---------------------------------------------------------------------------

def target_of(run, manifest):
    """The target declared by the bench. It is not a feature: it is the label.

    The manifest writes it in two forms: with the path for the real nodes (`/move_group`) and bare for the probes (`creep_probe`). The declared normalisation is ONE: the leading slash is added if missing. No hooking by substring and none by suffix, which V13 forbids, and the comparison with the CSV stays by EQUALITY.

    No fallback guessed from the run name. If the manifest does not declare the target, the cell is NOT JUDGEABLE: guessing `/move_group` because the run is called `stack_node` would be the target written by hand, and in 3 runs out of 25 of that arm it would also be wrong.
    """
    v = manifest.get(run)
    if not isinstance(v, dict):
        return None
    b = v.get("target_name") or v.get("target_node") or v.get("target_node")
    if not b:
        return None
    return b if b.startswith("/") else "/" + b


def evaluate_run(dataset, run, manifest, phi, toll_fin, mapping=None):
    base = os.path.join(ROOT_DATA, dataset)
    archive = ARCHIVES[dataset]
    outcome = {"run": run, "phi": phi, "toll_fin": toll_fin, "outcome": None, "reason": None}

    pre = os.path.join(base, "sessions", run + "__pre", "aggregated_000.csv")
    tst = os.path.join(base, "sessions", run + "__test", "aggregated_000.csv")
    meta_p = os.path.join(base, "P0", run, "meta.json")
    if not (os.path.exists(pre) and os.path.exists(tst) and os.path.exists(meta_p)):
        outcome.update(outcome="NOT_JUDGEABLE", reason="sessioni o meta mancanti")
        return outcome
    gp = graph_path(archive, run)
    if gp is None:
        outcome.update(outcome="NOT_JUDGEABLE", reason="graph.json missing")
        return outcome

    with open(meta_p, encoding="utf-8") as f:
        meta = json.load(f)
    a, b = (float(x) for x in meta["anomaly"]["time_range_seconds"].split("-"))

    ref, _, columns = read_session(pre, mapping)
    tt, windows, columns_t = read_session(tst, mapping)
    columns = tuple(sorted(set(columns) & set(columns_t)))
    pn = node_scores(ref, tt, windows, columns, a, b, toll_fin)
    if pn is None:
        outcome.update(outcome="NOT_JUDGEABLE", reason="no degradation window")
        return outcome
    S = pn["S"]

    nodes_g, edges, diag = load_graph(gp, phi)
    if mapping is not None:
        nodes_g = {mapping.get(n, n) for n in nodes_g}
        edges = {(mapping.get(p, p), mapping.get(s, s)) for p, s in edges}
    diag.update(strong_components(nodes_g, edges))

    alive = set(S) & nodes_g
    par = live_parents(edges, alive)
    diag["marked_nodes"] = len(S)
    diag["alive_nodes_in_graph"] = len(alive)
    diag["marked_outside_graph"] = len(set(S) - nodes_g)
    diag["with_at_least_one_parent"] = sum(1 for n in alive if par.get(n))
    diag["share_with_parent"] = (diag["with_at_least_one_parent"] / len(alive)) if alive else 0.0

    target = target_of(run, manifest)
    if mapping is not None and target is not None:
        target = mapping.get(target, target)
    outcome["target_name"] = target
    # The declared defect: first_window_id is not zero on the robot, the labels
    # of the sequential bench are shifted by 1-3 windows. The manifest carries it,
    # so it is printed next to the number instead of being discovered afterwards.
    vm = manifest.get(run) if isinstance(manifest.get(run), dict) else {}
    diag["first_window_id"] = vm.get("first_window_id")
    diag["n_pre_windows"] = vm.get("n_pre_windows")
    diag["n_degradation_windows"] = len(pn["degradation"])
    outcome["diag"] = diag

    # ----- G1 coverage of the target -----
    if target is None:
        outcome.update(outcome="NOT_JUDGEABLE", reason="G1: the manifest does not declare the target")
        return outcome
    outcome["target_in_csv"] = target in S
    outcome["target_in_graph"] = target in nodes_g
    if target not in S:
        outcome.update(outcome="NOT_JUDGEABLE",
                       reason=("G1: target without a judgeable row in the CSV (in the graph: %s)"
                               % ("si" if target in nodes_g else "no")))
        return outcome
    if target not in nodes_g:
        outcome.update(outcome="NOT_JUDGEABLE",
                       reason="G1: target missing from graph.json, the snapshot was taken before the node existed")
        outcome["ord_rank"] = rank(S, target)
        return outcome

    ordering = rank(S, target)
    outcome["ord_rank"] = ordering
    outcome["target_parents"] = len(par.get(target, ()))

    sa, _ = jump(S, alive, par, "A")
    sb, abstained = jump(S, alive, par, "B")
    outcome["m4a_rank"] = rank(sa, target)
    outcome["m4b_rank"] = rank(sb, target)
    outcome["abstained"] = len(abstained)
    outcome["abstained_share"] = len(abstained) / len(alive) if alive else 0.0

    # ----- MANDATORY NULL, and the control with the degree only -----
    null_ranks = []
    for tab in cardinality_null(S, alive, par):
        r = rank(tab, target)
        if r:
            null_ranks.append(r["rank"])
    outcome["null"] = {
        "min": min(null_ranks) if null_ranks else None,
        "median": int(statistics.median(null_ranks)) if null_ranks else None,
        "max": max(null_ranks) if null_ranks else None,
    }
    rg = rank(degree_expectation(S, alive, par), target)
    outcome["only_rank_degree"] = rg["rank"] if rg else None

    # ----- MANDATORY FLOOR: the constant node -----
    # An attributor that always answers with the target of the arm has accuracy
    # 1.000 on that arm. It goes in the same row as every number.
    outcome["constant_node_floor"] = 1 if target == "/move_group" else 0

    # ----- THE GATES -----
    reasons = []
    if outcome["target_parents"] == 0:
        reasons.append("G2: the target has no live parents, M4-B abstains and M4-A degenerates "
                       "into the ranking by score")
    different = sum(1 for n in alive if sa.get(n) != S.get(n))
    outcome["different_jump_share"] = different / len(alive) if alive else 0.0
    if outcome["different_jump_share"] < NON_DEGENERATE_SHARE:
        reasons.append("G3: the jump coincides with the score on %.0f%% of the nodes, the graph is "
                       "doing nothing" % (100 * (1 - outcome["different_jump_share"])))
    if null_ranks and outcome["m4a_rank"] and outcome["m4a_rank"]["rank"] >= min(null_ranks):
        reasons.append("G4: the rank of M4-A (%d) does not beat the minimum of the cardinality null (%d)"
                       % (outcome["m4a_rank"]["rank"], min(null_ranks)))
    at_ceiling = sum(1 for n in alive if S[n] >= ZMAX)
    outcome["nodes_to_ceiling"] = at_ceiling
    if S.get(target, 0.0) >= ZMAX and at_ceiling > 1:
        reasons.append("G5: the target and %d other nodes are tied at the ZMAX ceiling, the comparison "
                       "does not exist" % (at_ceiling - 1))
    klass = diag["with_at_least_one_parent"] if par.get(target) else len(abstained)
    outcome["class_cardinality"] = klass
    if klass < MIN_ROLE_CARD:
        reasons.append("G7: the structural class of the target has cardinality %d, under the declared "
                       "threshold %d: the predicate is a hash of the name" % (klass, MIN_ROLE_CARD))

    outcome["gate_reasons"] = reasons
    outcome["outcome"] = "VALID" if not reasons else "FAILED"
    outcome["reason"] = "; ".join(reasons) if reasons else None

    # fingerprint for the renaming invariance check, bit for bit
    outcome["_fingerprint"] = fingerprint({n: (S[n], sa.get(n), sb.get(n)) for n in alive})
    outcome["_S"] = S
    outcome["_series"] = (pn, alive, par)
    return outcome


def write_series(outcome, path):
    """Series per window, for the DETECTION side.

    Two window scores: the maximum of the score over the nodes, which is the one of the canonical model, and the maximum of the JUMP over the nodes, which is M4 used as a detector. The VUS-PR of this second column is NOT computed here: it must be computed inside the real runner, with the per-fold threshold, the 30-window embargo and the eight seeds. Here only the series is emitted, so that measurement is possible without rewriting the mechanism.
    """
    pn, alive, par = outcome["_series"]
    S = outcome["_S"]
    sa, _ = jump(S, alive, par, "A")
    sb, abstained = jump(S, alive, par, "B")
    degraded = set(pn["degradation"])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["window_start", "seconds", "in_degradation", "max_score",
                    "max_jump_A", "max_jump_B", "n_nodes"])
        for fin in pn["windows"]:
            zs = [(n, pn["z_window"].get(n, {}).get(fin)) for n in alive]
            zs = [(n, z) for n, z in zs if z is not None]
            if not zs:
                continue
            # the window jump uses the same deviation at the denominator of the node:
            # the overall jump of the node is rescaled by its window z,
            # so the column is comparable with max_score window by window
            mp = max(z for _, z in zs)
            ma = max((z * (sa[n] / S[n]) if S[n] > 0 else 0.0) for n, z in zs)
            mb = max(((z * (sb[n] / S[n]) if S[n] > 0 else 0.0)
                      for n, z in zs if n not in abstained), default=0.0)
            w.writerow([fin, "%.3f" % pn["seconds"][fin], int(fin in degraded),
                        "%.6f" % mp, "%.6f" % ma, "%.6f" % mb, len(zs)])


def fingerprint(table):
    """BIT-FOR-BIT fingerprint, not with a tolerance: the floats enter as their
    eight bytes. Two passes that differ by one ulp give different fingerprints, and
    that is exactly what the gate must see.
    """
    h = hashlib.sha256()
    for key in sorted(table):
        h.update(key.encode("utf-8"))
        h.update(b"\x00")
        for v in table[key]:
            h.update(b"\xff" if v is None else struct.pack("<d", v))
    return h.hexdigest()


# ---------------------------------------------------------------------------
# RENAMING INVARIANCE
# ---------------------------------------------------------------------------

def rename_check(dataset, run, manifest, phi, toll_fin):
    """ALL nodes are renamed in the CSV and in the graph, and the matrix must come out
    identical. The fingerprint is compared after mapping the names back.
    """
    base = os.path.join(ROOT_DATA, dataset)
    tst = os.path.join(base, "sessions", run + "__test", "aggregated_000.csv")
    pre = os.path.join(base, "sessions", run + "__pre", "aggregated_000.csv")
    names = set()
    for p in (pre, tst):
        with open(p, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                names.add(row["node_name"])
    gp = graph_path(ARCHIVES[dataset], run)
    if gp:
        ng, _, _ = load_graph(gp, None)
        names |= ng
    ordered = sorted(names)
    permuted = list(ordered)
    random.Random(RENAMING_SEED).shuffle(permuted)
    mapping = {v: "/op_%06d" % i for i, v in enumerate(permuted)}
    inverse = {v: k for k, v in mapping.items()}

    a = evaluate_run(dataset, run, manifest, phi, toll_fin, mapping=None)
    b = evaluate_run(dataset, run, manifest, phi, toll_fin, mapping=mapping)
    if "_S" not in a or "_S" not in b:
        return {"run": run, "verdict": "NOT_COMPARABLE",
                "note": "one of the two passes does not reach the matrix"}
    # map the renamed pass back and recompute the fingerprint
    sb = {inverse.get(n, n): v for n, v in b["_S"].items()}
    same_S = fingerprint({n: (v,) for n, v in a["_S"].items()}) == \
             fingerprint({n: (v,) for n, v in sb.items()})
    ra = a.get("m4a_rank") or {}
    rb = b.get("m4a_rank") or {}
    return {
        "run": run,
        "verdict": "IDENTICAL" if (same_S and ra.get("rank") == rb.get("rank")
                                   and ra.get("tied") == rb.get("tied")) else "DIFFERENT",
        "identical_scores": same_S,
        "rank_a": ra.get("rank"),
        "rank_b": rb.get("rank"),
        "tied_a": ra.get("tied"),
        "tied_b": rb.get("tied"),
    }


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def load_manifest(dataset):
    """The per-run entries of the manifest. The key is `run`, NOT `runs`.

    The first round of this file looked for `runs`, did not find it, returned the top-level dictionary and so `target_of` never found anything: the target came entirely from the fallback guessed from the run name. The result was right for 19 runs and silently wrong for the others.
    """
    p = os.path.join(ROOT_DATA, dataset, "manifest.json")
    if not os.path.exists(p):
        return {}
    with open(p, encoding="utf-8") as f:
        d = json.load(f)
    if not isinstance(d, dict):
        return {}
    for key in ("run", "runs"):
        v = d.get(key)
        if isinstance(v, dict):
            return v
    return {}


def main():
    ap = argparse.ArgumentParser(description="M4: the jump with respect to the parent on the ROS graph")
    ap.add_argument("--dataset", default="C2_robot", choices=sorted(ARCHIVES))
    ap.add_argument("--arm", default="stack_node",
                    help="substring of the run name; 'all' not to filter")
    ap.add_argument("--phi", type=float, default=None,
                    help="a single pruning; by default all the declared ones are run")
    ap.add_argument("--toll-fin", type=int, default=None)
    ap.add_argument("--limit", type=int, default=0, help="first N runs, 0 for all")
    ap.add_argument("--with-sealed", action="store_true",
                    help="includes the sealed boots. NOT used for the numbers to cite")
    ap.add_argument("--rename-only", action="store_true",
                    help="runs only the renaming invariance gate")
    ap.add_argument("--out", default=None, help="JSON file with all the outcomes")
    ap.add_argument("--window-series", default=None, metavar="FOLDER",
                    help="emits the per-window series of each run, for the detection side")
    arg = ap.parse_args()

    base = os.path.join(ROOT_DATA, arg.dataset)
    manifest = load_manifest(arg.dataset)
    runs = sorted(os.listdir(os.path.join(base, "P0")))
    if arg.arm != "all":
        runs = [r for r in runs if arg.arm in r]
    sealed = [r for r in runs if PN.is_sealed(r, base)]
    if not arg.with_sealed:
        runs = [r for r in runs if r not in sealed]
    if arg.limit:
        runs = runs[:arg.limit]

    print("M4 jump on the graph. dataset %s, arm '%s'" % (arg.dataset, arg.arm))
    print("runs considered %d, sealed excluded %d (%s)"
          % (len(runs), len(sealed),
             ", ".join(f"block{b}" for b in PN.forbidden_blocks(base, PN.SEALED))))
    print("seeds %s, phi %s, window tolerance %s, ZMAX %g, NMIN_REF %d, NMIN_COL %d"
          % (list(SEEDS), list(PHI_DECLARED), list(TOLL_FIN), ZMAX, NMIN_REF, NMIN_COL))
    print()

    phis = [arg.phi] if arg.phi is not None else list(PHI_DECLARED)
    tolls = [arg.toll_fin] if arg.toll_fin is not None else list(TOLL_FIN)

    # ---- gate G6: renaming invariance, bit for bit ----
    print("=== G6 renaming invariance, bit for bit ===")
    g6 = []
    for run in runs[:3] if not arg.rename_only else runs:
        r = rename_check(arg.dataset, run, manifest, phis[0], tolls[0])
        g6.append(r)
        print("  %-52s %-16s scores %s rank %s/%s"
              % (run[:52], r["verdict"], r.get("identical_scores"),
                 r.get("rank_a"), r.get("rank_b")))
    different = [r for r in g6 if r["verdict"] == "DIFFERENT"]
    if different:
        print("  G6 FAILED on %d runs: the WHOLE table is void." % len(different))
        if arg.rename_only:
            return 1
    else:
        print("  G6 passed on %d runs tried." % len(g6))
    print()
    if arg.rename_only:
        return 0

    all_outcomes = []
    for phi in phis:
        for toll in tolls:
            print("=== pruning phi=%.2f, tolerance %d windows ===" % (phi, toll))
            print("%-46s %-14s %5s %5s %5s %6s %6s %5s %5s %4s"
                  % ("run", "outcome", "ord", "M4A", "M4B", "nulloM", "degree", "gen", "cand", "pav"))
            rows = []
            for run in runs:
                e = evaluate_run(arg.dataset, run, manifest, phi, toll)
                if arg.window_series and "_series" in e:
                    os.makedirs(arg.window_series, exist_ok=True)
                    write_series(e, os.path.join(
                        arg.window_series,
                        "%s__phi%03d_toll%d.csv" % (run, int(phi * 100), toll)))
                all_outcomes.append(e)
                rows.append(e)
                def r(k):
                    v = e.get(k)
                    return str(v["rank"]) if isinstance(v, dict) and v.get("rank") else "-"
                print("%-46s %-14s %5s %5s %5s %6s %6s %5s %5s %4s"
                      % (run[:46], e["outcome"] or "-", r("ord_rank"), r("m4a_rank"),
                         r("m4b_rank"),
                         (e.get("null") or {}).get("min", "-"),
                         e.get("only_rank_degree", "-"),
                         e.get("target_parents", "-"),
                         (e.get("ord_rank") or {}).get("candidates", "-"),
                         e.get("constant_node_floor", "-")))
            summary(rows)
            print()

    if arg.out:
        with open(arg.out, "w", encoding="utf-8") as f:
            json.dump([{k: v for k, v in e.items() if not k.startswith("_")} for e in all_outcomes],
                      f, indent=1, ensure_ascii=False)
        print("outcomes in %s" % arg.out)
    return 0


def summary(rows):
    tot = len(rows)
    counts = collections.Counter(e["outcome"] for e in rows)
    print("  outcomes: " + ", ".join("%s %d/%d" % (k, v, tot) for k, v in sorted(counts.items())))
    for e in rows:
        if e.get("gate_reasons"):
            print("    %-44s %s" % (e["run"][:44], e["gate_reasons"][0]))
    valid = [e for e in rows if e["outcome"] == "VALID"]
    print("  VALID cells: %d out of %d. An attribution number is cited only on these."
          % (len(valid), tot))
    print("  constant-node FLOOR: %d/%d (an attributor that always answers with the target)"
          % (sum(e.get("constant_node_floor", 0) for e in rows), tot))
    for name, key in (("ordering by score", "ord_rank"),
                      ("M4-A faithful to the paper", "m4a_rank"),
                      ("M4-B counted abstention", "m4b_rank")):
        rr = [e[key]["rank"] for e in rows
              if isinstance(e.get(key), dict) and e[key].get("rank")]
        un = [e[key] for e in rows
              if isinstance(e.get(key), dict) and e[key].get("first_single")]
        pa = [e[key] for e in rows
              if isinstance(e.get(key), dict) and e[key].get("tie_at_first")]
        rn = [e[key]["rank_norm"] for e in rows
              if isinstance(e.get(key), dict) and e[key].get("rank")]
        if not rr:
            print("  %-26s no judgeable run" % name)
            continue
        print("  %-26s sole first %d/%d, ties at first %d, top3 %d, median rank %.0f, "
              "median normalised rank %.3f"
              % (name, len(un), tot, len(pa), sum(1 for x in rr if x <= 3),
                 statistics.median(rr), statistics.median(rn)))
    nm = [e["null"]["min"] for e in rows if (e.get("null") or {}).get("min")]
    if nm:
        print("  %-26s median minimum rank %.0f (the jump must BEAT it, not tie it)"
              % ("cardinality NULL", statistics.median(nm)))
    sg = [e["only_rank_degree"] for e in rows if e.get("only_rank_degree")]
    if sg:
        print("  %-26s median rank %.0f (no edge used)" % ("DEGREE ONLY", statistics.median(sg)))
    ab = [e["abstained_share"] for e in rows if e.get("abstained_share") is not None]
    if ab:
        print("  abstention: median share of nodes without live parents %.3f" % statistics.median(ab))
    nb = [e for e in rows if e.get("target_parents") == 0]
    print("  target WITHOUT live parents in %d runs out of %d" % (len(nb), tot))
    pt = [e["diag"]["e_polytree"] for e in rows if e.get("diag")]
    if pt:
        sc = [e["diag"]["scc_max"] for e in rows if e.get("diag")]
        ec = [e["diag"]["excess_over_tree"] for e in rows if e.get("diag")]
        print("  DECLARATION: the graph is a polytree in %d runs out of %d. Median largest SCC %.0f, "
              "median excess of edges over a tree %.0f"
              % (sum(1 for x in pt if x), len(pt), statistics.median(sc), statistics.median(ec)))


if __name__ == "__main__":
    sys.exit(main())
