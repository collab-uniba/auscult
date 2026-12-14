"""Topic-graph relations: a Broken Correlation detector that learns, from the clean windows of the training boots, the relations along the links of the ROS topic graph and inside each node, and scores how far each window moves from them.

A relation (an edge) is y = a + b x between two quantities of one node or of two linked nodes. Seven edges stay inside a node v: S1 log(1+pub) on log(1+take), S2 log(1+cb) on log(1+take), S3 cpu on cb, S4 cpu on take, S5 cpu on threads, S6 log(p95) on log(mean) of the callback duration, S7 the level of log(take latency p95). Three edges come from the graph: A1 log(1+take(S)) on log(1+sum of the pub of the publishers upstream of S), given to S; A2 log(1+sum of the take of the subscribers downstream of P) on log(1+pub(P)), given to P; A3 log(latency(S)) on the median log latency of the siblings of S (nodes that subscribe to a same topic), given to S. Nodes that the graph snapshot misses get extra A1 and A2 links from the recording itself: a pair (s, p) is linked when the Spearman correlation between take of s and pub of p over the first 24 windows is at least 0.9.

Training, per machine and canonical node name (the name without the hexadecimal or numeric suffix of six or more digits that changes at every start). The slope b is a Theil-Sen slope on at most 400 clean samples (fixed seed), pooled over the three machines when the machine alone has fewer than 60 samples or fewer than 2 recordings. The level and the spread are moving: at window w the residual is y - b x minus its median over the windows [w - 36, w - 12) of the same recording ([0, 24) before window 36), divided by the larger of the robust spread of that moving residual on the clean training windows (from window 24) and the local spread of the reference windows, then by its 99th percentile on the same clean windows. The score of a node is its worst edge, the score of a window its worst node.

The functions are pure: they take arrays and return arrays. Reading the sessions and the graph snapshots, choosing the training boots and writing the outputs belong to ros2_anomaly/reproduce/correlation.py.
"""
from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

MACHINES = ("tiago", "tiago_pro", "simulation")
EDGES_INSIDE = ("S1", "S2", "S3", "S4", "S5", "S6", "S7")
EDGES_ACROSS = ("A1", "A2", "A3")
EDGES = EDGES_INSIDE + EDGES_ACROSS
SCALE_FLOOR = {"S1": 0.01, "S2": 0.01, "S3": 0.5, "S4": 0.5, "S5": 0.5, "S6": 0.01, "S7": 0.05, "A1": 0.01, "A2": 0.01,
               "A3": 0.05}
LEVEL_EDGES = {"S7"}                     # edges without x: a level
EXCLUDED_TOPICS = {"/rosout", "/parameter_events"}
CROWDED_SHARE = 0.5                      # a topic with more publishers or subscribers than this share of the graph nodes gives no A1 or A2 link
MIN_SAMPLES, MIN_RECORDINGS = 60, 2
THEIL_SEN_POINTS = 400
SCORE_CAP = 1e4
SKIPPED_FIRST_WINDOWS = 3                # first windows of every recording left out of training
COMPLETION_WINDOWS = 24
COMPLETION_SPEARMAN = 0.9
SEED = 20261126
WINDOW_SECONDS = 10.0
REFERENCE_START, REFERENCE_END, EARLY_REFERENCE = 36, 12, 24
MIN_REFERENCE_ROWS = 6
SCALE_FROM_WINDOW = 24                   # the moving scales use clean training windows from this one on
QUANTILE = 0.99
METRICS = ("take_count", "pub_count", "cb_count", "cpu_pct_mean", "num_threads_mean", "cb_mean_us", "cb_p95_us",
           "take_lat_p95_us")
_SUFFIX = re.compile(r"_[0-9a-f]{6,}$|_[0-9]{6,}$")


def canonical_name(node: str) -> str:
    """The node name without the hexadecimal or numeric suffix of six or more digits (instances of the same code)."""
    m = _SUFFIX.search(node)
    return node[:m.start()] + "_*" if m else node


def training_windows(windows: np.ndarray, long_clean: bool | None, fault_start_s: float | None) -> np.ndarray:
    """Clean windows for training: before the fault starts (all of them in a long clean recording), from the fourth.
    `long_clean` None marks a recording that never enters training (a sham run)."""
    t1 = (windows + 1) * WINDOW_SECONDS
    if long_clean is None:
        return np.zeros(len(windows), bool)
    if long_clean:
        return windows >= SKIPPED_FIRST_WINDOWS
    return (t1 <= float(fault_start_s)) & (windows >= SKIPPED_FIRST_WINDOWS)


def session_arrays(rows: pd.DataFrame, metrics: Sequence[str] = METRICS):
    """(windows, nodes, values) of a session: windows counted from the first window_id, nodes sorted, values float32
    [windows, nodes, metrics] with NaN where a node has no row; a repeated (window, node) keeps its last row."""
    df = rows.copy()
    w0 = int(df.window_id.min())
    df["w"] = df.window_id.astype(int) - w0
    df = df.drop_duplicates(["w", "node_name"], keep="last")
    windows = np.array(sorted(df.w.unique()), int)
    nodes = sorted(df.node_name.astype(str).unique())
    iw = {w: i for i, w in enumerate(windows)}
    jn = {n: j for j, n in enumerate(nodes)}
    values = np.full((len(windows), len(nodes), len(metrics)), np.nan, np.float32)
    ii = df.w.map(iw).to_numpy()
    jj = df.node_name.astype(str).map(jn).to_numpy()
    for k, m in enumerate(metrics):
        if m in df.columns:
            values[ii, jj, k] = pd.to_numeric(df[m], errors="coerce").to_numpy(np.float32)
    return windows, nodes, values


def graph_topics(graph: dict) -> list[dict]:
    """The topics of a graph snapshot (graph.json of the deposit) with their sorted publisher and subscriber nodes."""
    return [dict(name=t["name"], publishers=sorted({p["node"] for p in t.get("publisher", [])}),
                 subscribers=sorted({s["node"] for s in t.get("subscriber", [])})) for t in graph.get("topics", [])]


class Recording:
    """One recording: windows, nodes, the metrics of the edges, the topic graph, the fold and the training windows."""

    def __init__(self, run: str, machine: str, windows: np.ndarray, nodes: Sequence[str], values: np.ndarray,
                 topics: list[dict], fold: int | None, training: np.ndarray, metrics: Sequence[str] = METRICS):
        self.run = run
        self.machine = machine
        self.windows = np.asarray(windows).astype(int)
        self.nodes = [str(x) for x in nodes]
        self.metrics = list(metrics)
        self.values = values
        self.topics = topics
        self.canonical = [canonical_name(n) for n in self.nodes]
        self.index = {n: j for j, n in enumerate(self.nodes)}
        in_graph = {n for t in topics for n in t["publishers"] + t["subscribers"]}
        self.in_graph = np.array([n in in_graph for n in self.nodes], bool)
        self.training = np.asarray(training, bool)
        self.fold = fold

    def metric(self, name: str) -> np.ndarray:
        return self.values[:, :, self.metrics.index(name)].astype(float)

    def adjacency(self):
        """U[s, p] true when p publishes a topic that s subscribes to (crowded topics left out); F[s, q] true when q is a
        sibling of s (both subscribe to a same topic, every topic but /rosout and /parameter_events)."""
        n = len(self.nodes)
        in_graph = {x for t in self.topics for x in t["publishers"] + t["subscribers"]}
        limit = CROWDED_SHARE * len(in_graph)
        U = np.zeros((n, n), bool)
        F = np.zeros((n, n), bool)
        for t in self.topics:
            if t["name"] in EXCLUDED_TOPICS:
                continue
            pub = [self.index[x] for x in t["publishers"] if x in self.index]
            sub = [self.index[x] for x in t["subscribers"] if x in self.index]
            for s in sub:
                for q in sub:
                    if q != s:
                        F[s, q] = True
            if len(t["publishers"]) > limit or len(t["subscribers"]) > limit:
                continue
            for s in sub:
                for p in pub:
                    if p != s:
                        U[s, p] = True
        return U, F

    def completion(self, take: np.ndarray, pub: np.ndarray) -> np.ndarray:
        """Extra links for the nodes missing from the graph: (s, p) with Spearman(take_s, pub_p) >= 0.9 over the first
        24 windows."""
        first = self.windows < COMPLETION_WINDOWS
        n = len(self.nodes)
        C = np.zeros((n, n), bool)
        if first.sum() < 10:
            return C
        T, P = take[first], pub[first]

        def ranks(x):
            ok = np.isfinite(x)
            r = np.full(len(x), np.nan)
            if ok.sum() >= 10 and np.nanstd(x[ok]) > 0:
                from scipy.stats import rankdata
                r[ok] = rankdata(x[ok])
            return r

        RT = [ranks(T[:, j]) for j in range(n)]
        RP = [ranks(P[:, j]) for j in range(n)]
        for s in range(n):
            if np.all(np.isnan(RT[s])) or np.nanmax(T[:, s]) <= 0:
                continue
            for p in range(n):
                if p == s or (self.in_graph[s] and self.in_graph[p]) or np.all(np.isnan(RP[p])):
                    continue
                ok = np.isfinite(RT[s]) & np.isfinite(RP[p])
                if ok.sum() < 10:
                    continue
                a, b = RT[s][ok], RP[p][ok]
                if a.std() == 0 or b.std() == 0:
                    continue
                if np.corrcoef(a, b)[0, 1] >= COMPLETION_SPEARMAN:
                    C[s, p] = True
        return C

    def edges(self, completed: bool = True) -> dict:
        """{edge: (y, x)} with matrices [windows, nodes]; x is None for a level. NaN where the edge cannot be computed."""
        take, pub, cb = self.metric("take_count"), self.metric("pub_count"), self.metric("cb_count")
        cpu, thr = self.metric("cpu_pct_mean"), self.metric("num_threads_mean")
        mean, p95, lat = self.metric("cb_mean_us"), self.metric("cb_p95_us"), self.metric("take_lat_p95_us")
        L = np.log1p
        with np.errstate(divide="ignore", invalid="ignore"):
            out = {}
            out["S1"] = (L(pub), L(take))
            out["S2"] = (L(cb), L(take))
            out["S3"] = (cpu, cb)
            out["S4"] = (cpu, take)
            out["S5"] = (cpu, thr)
            ok6 = (cb > 0) & (mean > 0) & (p95 > 0)
            out["S6"] = (np.where(ok6, np.log(p95), np.nan), np.where(ok6, np.log(mean), np.nan))
            ok7 = (take > 0) & (lat > 0)
            llat = np.where(ok7, np.log(lat), np.nan)
            out["S7"] = (llat, None)
            U, F = self.adjacency()
            if completed:
                U = U | self.completion(take, pub)
            pub0 = np.where(np.isfinite(pub), pub, 0.0)
            take0 = np.where(np.isfinite(take), take, 0.0)
            has_pub = np.isfinite(pub).astype(float)
            has_take = np.isfinite(take).astype(float)
            Uf = U.astype(float)
            up = pub0 @ Uf.T                         # [windows, s]: sum of the pub upstream of s
            n_up = has_pub @ Uf.T
            out["A1"] = (np.where(np.isfinite(take) & (n_up > 0), L(take0), np.nan), np.where(n_up > 0, L(up), np.nan))
            down = take0 @ Uf                        # [windows, p]: sum of the take downstream of p
            n_down = has_take @ Uf
            out["A2"] = (np.where(n_down > 0, L(down), np.nan), np.where(np.isfinite(pub) & (n_down > 0), L(pub0), np.nan))
            a3 = np.full_like(llat, np.nan)
            for s in range(len(self.nodes)):
                q = np.flatnonzero(F[s])
                if len(q) == 0:
                    continue
                v = llat[:, q]
                cnt = np.isfinite(v).sum(1)
                med = np.full(len(self.windows), np.nan)
                ok = cnt > 0
                if ok.any():
                    med[ok] = np.nanmedian(v[ok], axis=1)
                a3[:, s] = med
            out["A3"] = (np.where(np.isfinite(a3), llat, np.nan), a3)
        return out


# ---------------------------------------------------------------- training of the slopes
def _theil_sen(x, y, rng):
    n = len(x)
    if n > THEIL_SEN_POINTS:
        i = rng.choice(n, THEIL_SEN_POINTS, replace=False)
        x, y = x[i], y[i]
    dx = x[:, None] - x[None, :]
    dy = y[:, None] - y[None, :]
    m = np.abs(dx) > 1e-12
    iu = np.triu(np.ones_like(m, bool), 1) & m
    if iu.sum() < 10:
        return 0.0
    return float(np.median(dy[iu] / dx[iu]))


def fit_relation(x, y, edge: str, seed: int = SEED):
    """(a, b, scale, q99) of one relation; None when the edge is degenerate."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, float)
    level = edge in LEVEL_EDGES or x is None
    if not level:
        x = np.asarray(x, float)
    if not level and np.nanstd(y) == 0 and np.nanstd(x) == 0:
        return None
    if level or (np.median(np.abs(x - np.median(x))) < 1e-9 and np.std(x) < 1e-9):
        b = 0.0
        a = float(np.median(y))
        r = y - a
    else:
        b = _theil_sen(x, y, rng)
        a = float(np.median(y - b * x))
        r = y - a - b * x
    sc = max(1.4826 * float(np.median(np.abs(r - np.median(r)))), SCALE_FLOOR[edge])
    q99 = float(np.quantile(np.abs(r) / sc, QUANTILE))
    return a, b, sc, q99


def training_samples(recordings: Sequence[Recording], edges_of: dict) -> dict:
    """Per machine, the clean samples of every edge: dicts of canonical names, edge, recording index, fold, x and y.
    `edges_of` maps the run of a recording to its edges (Recording.edges)."""
    out = {m: [] for m in MACHINES}
    for ir, r in enumerate(recordings):
        if r.fold is None or not r.training.any():
            continue
        p = r.training
        for edge, (y, x) in edges_of[r.run].items():
            Y = y[p]
            Xv = np.zeros_like(Y) if x is None else x[p]
            ok = np.isfinite(Y) & np.isfinite(Xv)
            ii, jj = np.nonzero(ok)
            if not len(ii):
                continue
            out[r.machine].append(dict(canonical=np.array([r.canonical[j] for j in jj]), edge=edge, recording=ir,
                                       fold=r.fold, x=Xv[ii, jj].astype(np.float32), y=Y[ii, jj].astype(np.float32)))
    return out


def sample_table(samples: dict) -> dict:
    """From the samples to a table per machine: {(canonical, edge): (x, y, recording, fold)} concatenated."""
    T = {}
    for m, chunks in samples.items():
        d = {}
        for c in chunks:
            for can in np.unique(c["canonical"]):
                sel = c["canonical"] == can
                d.setdefault((can, c["edge"]), []).append((c["x"][sel], c["y"][sel], np.full(sel.sum(), c["recording"]),
                                                           np.full(sel.sum(), c["fold"])))
        T[m] = {k: tuple(np.concatenate([v[i] for v in parts]) for i in range(4)) for k, parts in d.items()}
    return T


def fit_relations(table: dict, excluded: Iterable[int], seed: int = SEED) -> dict:
    """Parameters per (machine, canonical, edge) from the samples of the folds outside `excluded`: (a, b, scale, q99,
    source), source "machine" or "all" (pooled over the three machines when the machine alone has too few samples, and
    for nodes the machine never saw)."""
    excluded = list(excluded)
    par = {}
    pool = {}
    for m in MACHINES:
        for (can, edge), (x, y, rg, fd) in table[m].items():
            sel = ~np.isin(fd, excluded)
            if sel.any():
                pool.setdefault((can, edge), []).append((x[sel], y[sel], rg[sel]))
    for m in MACHINES:
        for (can, edge), (x, y, rg, fd) in table[m].items():
            sel = ~np.isin(fd, excluded)
            if sel.sum() >= MIN_SAMPLES and len(np.unique(rg[sel])) >= MIN_RECORDINGS:
                p = fit_relation(None if edge in LEVEL_EDGES else x[sel], y[sel], edge, seed)
                if p is not None:
                    par[(m, can, edge)] = p + ("machine",)
                continue
            parts = pool.get((can, edge))
            if not parts:
                continue
            xx = np.concatenate([a[0] for a in parts])
            yy = np.concatenate([a[1] for a in parts])
            rr = np.concatenate([a[2] for a in parts])
            if len(xx) >= MIN_SAMPLES and len(np.unique(rr)) >= MIN_RECORDINGS:
                p = fit_relation(None if edge in LEVEL_EDGES else xx, yy, edge, seed)
                if p is not None:
                    par[(m, can, edge)] = p + ("all",)
    for (can, edge), parts in pool.items():
        for m in MACHINES:
            if (m, can, edge) in par:
                continue
            xx = np.concatenate([a[0] for a in parts])
            yy = np.concatenate([a[1] for a in parts])
            rr = np.concatenate([a[2] for a in parts])
            if len(xx) >= MIN_SAMPLES and len(np.unique(rr)) >= MIN_RECORDINGS:
                p = fit_relation(None if edge in LEVEL_EDGES else xx, yy, edge, seed)
                if p is not None:
                    par[(m, can, edge)] = p + ("all",)
    return par


# ---------------------------------------------------------------- the moving level and spread
def reference_rows(windows: np.ndarray):
    """For every window the row indices [lo, hi) of its moving reference."""
    lo = np.where(windows >= REFERENCE_START, np.searchsorted(windows, windows - REFERENCE_START), 0)
    hi = np.where(windows >= REFERENCE_START, np.searchsorted(windows, windows - REFERENCE_END),
                  np.searchsorted(windows, EARLY_REFERENCE))
    hi = np.minimum(hi, np.arange(len(windows)))     # never the window itself or a later one
    return lo, hi


def moving_residual(windows: np.ndarray, y: np.ndarray, x, b: np.ndarray):
    """(moving residual, local spread) [windows, nodes] of an edge with slope b per node."""
    base = y - (0.0 if x is None else b[None, :] * x)
    lo, hi = reference_rows(windows)
    res = np.full_like(base, np.nan)
    dv = np.full_like(base, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(len(windows)):
            if hi[i] - lo[i] < MIN_REFERENCE_ROWS:
                continue
            B = base[lo[i]:hi[i]]
            lv = np.nanmedian(B, axis=0)
            n = np.isfinite(B).sum(0)
            lv[n < MIN_REFERENCE_ROWS] = np.nan
            res[i] = base[i] - lv
            dv[i] = 1.4826 * np.nanmedian(np.abs(B - lv[None, :]), axis=0)
    return res, dv


def slopes(r: Recording, relations: dict, edge: str) -> np.ndarray:
    b = np.full(len(r.nodes), np.nan)
    for j, c in enumerate(r.canonical):
        p = relations.get((r.machine, c, edge))
        if p is not None:
            b[j] = p[1]
    return b


def moving_scales(recordings: Sequence[Recording], edges_of: dict, relations: dict, excluded: Iterable[int]) -> dict:
    """{(machine, canonical, edge): (scale, q99, source)}: robust spread of the moving residual and 99th percentile of
    the standardised moving residual on the clean training windows (from window 24) of the folds outside `excluded`."""
    excluded = set(excluded)
    collected = {}
    for r in recordings:
        if r.fold is None or r.fold in excluded or not r.training.any():
            continue
        p = r.training & (r.windows >= SCALE_FROM_WINDOW)
        for edge, (y, x) in edges_of[r.run].items():
            b = slopes(r, relations, edge)
            if np.all(np.isnan(b)):
                continue
            res, dv = moving_residual(r.windows, y, x, np.nan_to_num(b))
            res[:, np.isnan(b)] = np.nan
            for j in np.flatnonzero(np.isfinite(b)):
                v = res[p, j]
                d = dv[p, j]
                ok = np.isfinite(v)
                if ok.any():
                    collected.setdefault((r.machine, r.canonical[j], edge), []).append((v[ok], d[ok], r.run))
    out = {}
    pool = {}
    for (m, c, a), parts in collected.items():
        pool.setdefault((c, a), []).extend(parts)
    for key in relations:
        m, c, a = key
        parts = collected.get((m, c, a))
        source = "machine"
        if not parts or sum(len(v) for v, _, _ in parts) < MIN_SAMPLES or len({q for _, _, q in parts}) < MIN_RECORDINGS:
            parts = pool.get((c, a))
            source = "all"
            if not parts or sum(len(v) for v, _, _ in parts) < MIN_SAMPLES or len({q for _, _, q in parts}) < MIN_RECORDINGS:
                continue
        v = np.concatenate([x for x, _, _ in parts])
        d = np.concatenate([x for _, x, _ in parts])
        sc = max(1.4826 * float(np.median(np.abs(v - np.median(v)))), SCALE_FLOOR[a])
        z = np.abs(v) / np.fmax(sc, np.where(np.isfinite(d), d, 0.0))
        out[key] = (sc, float(np.quantile(z, QUANTILE)), source)
    return out


# ---------------------------------------------------------------- scores
def edge_scores(r: Recording, edges: dict, relations: dict, scales: dict, which: Sequence[str] = EDGES) -> dict:
    """{edge: [windows, nodes] scores}; NaN where the edge is not judged."""
    out = {}
    for edge in which:
        y, x = edges[edge]
        b = slopes(r, relations, edge)
        sc = np.full(len(r.nodes), np.nan)
        q = np.ones(len(r.nodes))
        for j, c in enumerate(r.canonical):
            p = scales.get((r.machine, c, edge))
            if p is not None and np.isfinite(b[j]):
                sc[j], q[j] = p[0], max(p[1], 1.0)
        res, dv = moving_residual(r.windows, y, x, np.nan_to_num(b))
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.abs(res) / np.fmax(sc[None, :], np.where(np.isfinite(dv), dv, 0.0)) / q[None, :]
        s[:, ~np.isfinite(sc)] = np.nan
        out[edge] = np.where(np.isfinite(s), np.minimum(s, SCORE_CAP), np.nan)
    return out


def node_and_window_scores(per_edge: dict):
    """From the edge scores to the node score (worst edge) and the window score (worst node)."""
    stacked = np.stack(list(per_edge.values()), axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        M = np.nanmax(stacked, axis=0)
        s = np.nanmax(M, axis=1)
    return M, s


def score(r: Recording, edges: dict, relations: dict, scales: dict):
    """(node scores float32 [windows, nodes], window scores float64 [windows]) of a recording."""
    M, s = node_and_window_scores(edge_scores(r, edges, relations, scales, EDGES))
    return M.astype(np.float32), s.astype(np.float64)


# ---------------------------------------------------------------- the variants
# The adopted detector (topic_graph_relations) is one of twelve variants written and judged on the development boots;
# variant_choice.py chooses among them inside the folds. A variant says which edges a recording has (with or without the
# completed links), how an edge is scored, which edges count, and two optional filters.
LINK_EDGES = ("A1", "A2", "A3", "S7")
NODE_EDGES = ("S1", "S2", "S3", "S4", "S5", "S6")
REFERENCES = ("population", "moving_level", "moving")
START_WINDOWS = 24                       # the start screen looks at the windows before this one
START_MIN_WINDOWS = 6
START_LIMIT = 3.0
EDGE_MEMORY = 6


@dataclass(frozen=True)
class Variant:
    """One variant of the topic-graph relations.

    completed     the extra A1 and A2 links for the nodes missing from the graph (training and scoring)
    reference     population: level a, slope b, scale and 99th percentile all fitted on the clean training windows;
                  moving_level: slope, scale and percentile of the population, level and local spread from the moving
                  reference of the recording; moving: slope of the population, level and spread from the moving
                  reference, scale and percentile from the moving residual of the training windows (the adopted one)
    edges         the edges that score a node
    memory        when not zero, every edge score is the median of its last `memory` windows
    start_screen  an edge of a node whose median score over the first 24 windows is above 3 is not judged in the
                  recording
    """
    completed: bool = True
    reference: str = "moving"
    edges: tuple = EDGES
    memory: int = 0
    start_screen: bool = False

    def __post_init__(self):
        if self.reference not in REFERENCES:
            raise ValueError(f"unknown reference {self.reference!r}")
        if not set(self.edges) <= set(EDGES):
            raise ValueError(f"unknown edges {sorted(set(self.edges) - set(EDGES))}")


ADOPTED = "topic_graph_relations"
VARIANTS = {
    "topic_graph_population": Variant(completed=False, reference="population"),
    "topic_graph_population_median6": Variant(completed=False, reference="population", memory=EDGE_MEMORY),
    "topic_graph_moving_level": Variant(completed=False, reference="moving_level"),
    "topic_graph_links_only": Variant(completed=False, reference="population", edges=LINK_EDGES),
    "topic_graph_inside_nodes_only": Variant(completed=False, reference="population", edges=NODE_EDGES),
    "topic_graph_population_completed": Variant(completed=True, reference="population"),
    "topic_graph_moving": Variant(completed=False, reference="moving"),
    ADOPTED: Variant(),
    "topic_graph_moving_median6": Variant(completed=False, reference="moving", memory=EDGE_MEMORY),
    "topic_graph_population_start_screen": Variant(completed=False, reference="population", start_screen=True),
    "topic_graph_links_only_moving": Variant(completed=False, reference="moving", edges=LINK_EDGES),
    "topic_graph_links_only_moving_completed": Variant(completed=True, reference="moving", edges=LINK_EDGES),
}


def population_edge_scores(r: Recording, edges: dict, relations: dict, which: Sequence[str] = EDGES,
                           moving_level: bool = False) -> dict:
    """{edge: [windows, nodes] scores} with the relations of the population: |y - a - b x| / scale / q99; with
    `moving_level` the level and the local spread come from the moving reference of the recording (the windows
    [w - 36, w - 12) before w, [0, 24) before window 36, at least six of them) and the scale is the larger of the two."""
    out = {}
    nW, nN = len(r.windows), len(r.nodes)
    for edge in which:
        y, x = edges[edge]
        a = np.full(nN, np.nan)
        b = np.zeros(nN)
        sc = np.full(nN, np.nan)
        q = np.ones(nN)
        for j, c in enumerate(r.canonical):
            p = relations.get((r.machine, c, edge))
            if p is not None:
                a[j], b[j], sc[j], q[j] = p[0], p[1], p[2], max(p[3], 1.0)
        Xv = np.zeros_like(y) if x is None else x
        if not moving_level:
            with np.errstate(divide="ignore", invalid="ignore"):
                res = y - a[None, :] - b[None, :] * Xv
                s = np.abs(res) / sc[None, :] / q[None, :]
        else:
            base = y - b[None, :] * Xv
            s = np.full((nW, nN), np.nan)
            for i, w in enumerate(r.windows):
                lo, hi = (w - REFERENCE_START, w - REFERENCE_END) if w >= REFERENCE_START else (0, EARLY_REFERENCE)
                ref = (r.windows >= lo) & (r.windows < hi) & (r.windows < w)
                if ref.sum() < MIN_REFERENCE_ROWS:
                    continue
                B = base[ref]
                with np.errstate(all="ignore"), warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    lv = np.nanmedian(B, axis=0)
                    dv = 1.4826 * np.nanmedian(np.abs(B - lv[None, :]), axis=0)
                    scm = np.fmax(sc, np.where(np.isfinite(dv), dv, -np.inf))
                    s[i] = np.abs(base[i] - lv) / scm / q
        s = np.where(np.isfinite(s), np.minimum(s, SCORE_CAP), np.nan)
        s[:, ~np.isfinite(sc)] = np.nan
        out[edge] = s
    return out


def edge_memory(s: np.ndarray, k: int = EDGE_MEMORY) -> np.ndarray:
    """Causal median of the last k rows (NaN left out)."""
    out = np.full_like(s, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(len(s)):
            out[i] = np.nanmedian(s[max(0, i - k + 1):i + 1], axis=0)
    return out


def start_screen(windows: np.ndarray, per_edge: dict) -> dict:
    """The edges of a node whose median score over the first 24 windows is above 3 are not judged in the recording."""
    start = windows < START_WINDOWS
    out = {}
    for edge, s in per_edge.items():
        s = s.copy()
        if start.sum() >= START_MIN_WINDOWS:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                med = np.nanmedian(s[start], axis=0)
            s[:, np.isfinite(med) & (med > START_LIMIT)] = np.nan
        out[edge] = s
    return out


def variant_edge_scores(r: Recording, edges: dict, relations: dict, scales: dict | None, variant: Variant) -> dict:
    """{edge: scores} of a variant; `edges` must be those of r.edges(variant.completed), `relations` and `scales` fitted
    on the same edges (scales only for the moving reference)."""
    if variant.reference == "moving":
        per_edge = edge_scores(r, edges, relations, scales, EDGES)
    else:
        per_edge = population_edge_scores(r, edges, relations, EDGES, moving_level=variant.reference == "moving_level")
    if variant.start_screen:
        per_edge = start_screen(r.windows, per_edge)
    if variant.memory:
        per_edge = {e: edge_memory(s, variant.memory) for e, s in per_edge.items()}
    return {e: per_edge[e] for e in variant.edges}


def variant_score(r: Recording, edges: dict, relations: dict, scales: dict | None, variant: Variant):
    """(node scores float32 [windows, nodes], window scores float64 [windows]) of a recording under a variant."""
    M, s = node_and_window_scores(variant_edge_scores(r, edges, relations, scales, variant))
    return M.astype(np.float32), s.astype(np.float64)
