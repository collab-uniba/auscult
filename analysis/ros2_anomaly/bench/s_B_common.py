"""Family B: the part shared by the five supervised models.

Prediction unit: the pair (node, window). The features do not carry the name of the node; for every metric family, in a fixed order (FAMILIES), the node has at most one column; a family absent in the node is NaN.

Features of a row (window t, node n), written before the numbers (the names are the column names of the importance tables):
  z_<fam>         the z on the reference of the run (r.z, clipped at +-50);
  d1_, d3_, d6_   z[t] - z[t-k] for k = 1, 3, 6;
  max_abs, mean_abs, n_above3   maximum and mean of |z| over the node, number of metrics with |z| > 3;
  rel_max         largest residual of theil_sen_pair_residual (strong pairs, |rho| >= 0.5, fitted on the reference of the run as in theil_sen_strong_pairs) over the pairs of the node; NaN if the node has no pairs;
  rank, fraction_rank    rank of the node in the window by maximum |z| (1 = the highest) and the same divided by the number of nodes (the fraction is for B5, where C1 has 30 nodes and C2 148).

Label: 1 if the window is a fault window (measurement_bench.labels == 1) AND the node is the target; 0 if the window is clean (labels == 0), for any node; the rest is out. Target rule: r.target_name is compared with the node name without the leading slash ("/move_group" and "move_group" are the same node, "creep_probe" is "/creep_probe"); exact equality, never by substring (/move_group_private_* and /play_motion2_executor/_move_group_node are NOT the target). The target is checked to exist in every pool run.
Runs without a culprit node: if the manifest says route="shadow" (shadow saturation, target "saturate_shadow"), no node is the culprit: the (node, window) rows of the fault are -1 (out of the training), the clean ones 0 as always. A non-shadow run with an empty target, or with a target outside the graph, is a defect of the data and stops the cell (STOP with the run and the reason).
A per-node supervised model therefore does not learn the shadow saturation (this is declared). The runs labelled this way are counted per reason in NO_NODE[ds] and printed; in the launch the count goes into the info of the file.

Folds: the pool boots in name order, fold = position modulo 4. Training uses only the rows of r.idx (the windows outside the reference), the same that are scored.

The per-run feature dicts returned by prepare have the keys r, rel, X, t, node, nodes, y (and optionally fold).
"""
import time

import numpy as np
import pandas as pd

from ros2_anomaly.bench import measurement_bench as B
from ros2_anomaly.bench import j_relations as J
from ros2_anomaly.bench import o_pool as O

# Restricted to the active metric set (BENCH_SET); under v1 the full list, under v1_launch without io_write_kbs
FAMILIES = B.families(['cb_count', 'cb_max_us', 'cb_mean_us', 'cb_p95_us', 'cb_p99_us', 'cb_std_us', 'cpu_pct_max',
                       'cpu_pct_mean', 'invol_ctx_per_s', 'io_write_kbs', 'num_threads_mean', 'pub_count', 'rss_mb_mean',
                       'vol_ctx_per_s'] + B.I.extra_active())  # the columns outside V1 of a wider set, none under v1_launch
LAGS = (1, 3, 6)
FEATURE_NAMES = ([f"z_{f}" for f in FAMILIES] + [f"d{k}_{f}" for k in LAGS for f in FAMILIES]
                 + ["max_abs", "mean_abs", "n_above3", "rel_max", "rank", "fraction_rank"])
N_FOLDS = 4
CLASSES = ("Step", "Broken Correlation", "Slow Drift")
# written into the npz info (key `folds`)
FOLDS_PHRASE = ("pool out of sample: crossed training by boot, 4 folds on the boots of the "
                "pool (in name order, fold = position modulo 4); every pool run is scored by the "
                "model trained on the other three folds, the judged ones by the model trained on the whole "
                "pool; labels read only on the pool")


def target_name(r):
    return "/" + r.target_name.lstrip("/") if r.target_name else ""


def structure(r):
    """Nodes of the run (in order) and the map column -> (node, family)."""
    nodes = sorted(set(r.node))
    node_id = {n: i for i, n in enumerate(nodes)}
    fam_id = {f: j for j, f in enumerate(FAMILIES)}
    ni = np.array([node_id[n] for n in r.node])
    fj = np.array([fam_id.get(m, -1) for m in r.metric])
    return nodes, ni, fj


def rel_model(r):
    """theil_sen_pair_residual with the strong pairs only, fitted on the reference of the run (as theil_sen_strong_pairs)."""
    zp = pd.DataFrame(r.z[1:r.n_ref].astype(float), columns=r.columns)
    return O.rel(zp)


def run_features(r, z=None, rel=None, rows=None):
    """Feature matrix for the rows of r.idx (or `rows`) and all the nodes. Returns (X, t, node, nodes)."""
    z = r.z if z is None else z
    rel = rel_model(r) if rel is None else rel
    t_rows = r.idx if rows is None else np.asarray(rows)
    nodes, ni, fj = structure(r)
    N, F = len(nodes), len(FAMILIES)
    T = len(z)
    cube = np.full((T, N, F), np.nan, np.float32)
    ok = fj >= 0
    cube[:, ni[ok], fj[ok]] = z[:, ok]
    cur = cube[t_rows]                                     # (R, N, F)
    diffs = [cur - cube[t_rows - k] for k in LAGS]
    az = np.abs(cur)
    with np.errstate(all="ignore"):
        mx = np.nanmax(np.where(np.isnan(az), -np.inf, az), axis=2)
        mx[~np.isfinite(mx)] = np.nan
        me = np.nanmean(az, axis=2)
    n3 = (az > 3).sum(axis=2).astype(np.float32)
    # residual of theil_sen_pair_residual per node
    relm = np.full((len(t_rows), N), np.nan, np.float32)
    _, per_node = J.score(rel, z[t_rows].astype(float))
    if per_node is not None:
        for k, n in enumerate(rel._nodes):
            if n in nodes:
                relm[:, nodes.index(n)] = per_node[:, k]
    # rank by maximum |z| (1 = the highest), the nodes without metrics at the bottom
    key = np.where(np.isnan(mx), -np.inf, mx)
    rank = (np.argsort(np.argsort(-key, axis=1, kind="stable"), axis=1) + 1).astype(np.float32)
    R = len(t_rows)
    X = np.concatenate([cur] + diffs + [mx[..., None], me[..., None], n3[..., None], relm[..., None],
                                       rank[..., None], (rank / N)[..., None]], axis=2)
    X = X.reshape(R * N, X.shape[2]).astype(np.float32)
    t = np.repeat(t_rows, N)
    node = np.tile(np.arange(N), R)
    return X, t, node, nodes


# {ds: {run: (reason, fault rows set to -1)}} of the pool runs without a culprit node
NO_NODE = {}
# written into the npz info (key `rule` of `labels_without_node`)
NO_NODE_RULE = ("shadow saturation runs (route=shadow), without a culprit node: fault rows "
                "-1 (outside the training), clean rows 0; the other runs without a target in the graph "
                "stop the cell")


def routes(ds):
    """{run: via} from the manifest of the dataset ({} if the manifest is missing or carries no via)."""
    f = B.DATASETS_DIR / ds / "manifest.json"
    if not f.exists():
        return {}
    import json
    return {k: v.get("route") for k, v in json.loads(f.read_text())["runs"].items()}


def is_long_clean(r):
    """Rule "long clean runs in the trained models": a long clean run (type none, fault at a = b = infinity, as measurement_bench reads it from the manifest) is all clean, label 0 on every window, without a target node, and it is not a shadow run (it has no fault windows to exclude)."""
    return str(getattr(r, "type", "")) == "none" and not np.isfinite(float(getattr(r, "a", np.nan)))


def pieces_of(r, t_max):
    """Rule "long clean runs in the trained models": for the training of the networks with maximum length t_max, a long clean run longer than t_max is cut into consecutive non-overlapping pieces of almost equal length (at most t_max), without dropping windows; every piece is a series with the same n_ref as the

    A run of at most t_max windows comes back as it is, the same object: for the other runs nothing changes. A run with a fault longer than t_max stops (the fault labels do not move into the pieces)."""
    import copy  # noqa: PLC0415
    T = len(r.z)
    if T <= t_max:
        return [r]
    if not is_long_clean(r):
        raise SystemExit(f"STOP: run {r.name}: {T} windows beyond the {t_max} of the network and it is not a long clean run")
    k = -(-T // t_max)
    cuts = np.linspace(0, T, k + 1).round().astype(int)
    out = []
    for i0, i1 in zip(cuts[:-1], cuts[1:]):
        p = copy.copy(r)
        p.z, p.x = r.z[i0:i1], r.x[i0:i1]
        p.idx = np.arange(min(r.n_ref, i1 - i0 - 1), i1 - i0 - 1)
        out.append(p)
    return out


def no_node_reason(r, nodes, route=None):
    """None if the run has a culprit node in the graph, "shadow_via" for the shadow saturation. A non-shadow run with an empty target or a target outside the graph is a defect of the data: STOP (the cell writes it as failed, with the run and the reason). The returned reasons are written into the info of the launch files."""
    if route == "shadow":
        return "shadow_via"
    if is_long_clean(r):            # All clean, no culprit required, not a shadow run
        return None
    b = target_name(r)
    if not b:
        raise SystemExit(f"STOP: run {r.name} (via={route!r}, type {r.type}): empty target in a non-shadow run")
    if b not in nodes and B.PB.protocol() != "P0":
        # On P1 the graph is the one of the baseline in the P1 meta, and a probe of the injector (creep_probe, ...) that lives only in the run is not there: no node of the reference is the culprit, the fault rows stay out of the training as for the shadow runs, counted apart
        return "target_absent_from_reference_P1"
    if b not in nodes:
        raise SystemExit(f"STOP: run {r.name} (via={route!r}, type {r.type}): target {r.target_name!r} outside the "
                         f"graph of the run in a non-shadow run")
    return None


def row_labels(r, t, node, nodes, route=None, count=None):
    """1 fault on the target, 0 clean for every node, -1 out. Pool only (measurement_bench.labels).

    Without a culprit node (no_node_reason) the fault rows stay -1; count: dict where {run: (reason, fault rows at -1)} is written."""
    y_win = B.labels(r)[t]
    y = np.full(len(t), -1, np.int8)
    y[y_win == 0] = 0
    reason = no_node_reason(r, nodes, route)
    if reason is not None:
        if count is not None:
            count[r.name] = (reason, int((y_win == 1).sum()))
        return y
    is_b = np.array(nodes)[node] == target_name(r)
    y[(y_win == 1) & is_b] = 1
    return y


def no_node_summary(ds):
    """Count per reason of the pool runs without a culprit node in the last prepare(ds). The keys are info keys of the launch files."""
    c = NO_NODE.get(ds, {})
    per_reason = {}
    for m, n in c.values():
        x = per_reason.setdefault(m, dict(run=0, rows_with_fault_minus_one=0))
        x["run"] += 1
        x["rows_with_fault_minus_one"] += n
    return dict(rule=NO_NODE_RULE, run=len(c), per_reason=per_reason, list=sorted(c))


def _print_no_node(ds, log):
    c = NO_NODE.get(ds, {})
    if c:
        rs = no_node_summary(ds)
        log(f"{ds}: {rs['run']} pool runs without a culprit node, fault rows at -1: "
            + ", ".join(f"{m} {x['run']} runs and {x['rows_with_fault_minus_one']} rows" for m, x in sorted(rs["per_reason"].items())))


def folds(data):
    boots = sorted({r.boot for r in data.values() if r.role == "calibration_pool"})
    return {a: i % N_FOLDS for i, a in enumerate(boots)}


def prepare(ds, log=print):
    """Features and labels of all the runs of the dataset. Returns one dict per run."""
    if B.launch(ds):                     # Launch dataset, features once, labels per fold
        return _prepare_launch(ds, log)
    t0 = time.time()
    data = B.load(ds)
    route_of = routes(ds)
    NO_NODE[ds] = {}
    out = {}
    for name, r in data.items():
        rel = rel_model(r)
        X, t, node, nodes = run_features(r, rel=rel)
        y = row_labels(r, t, node, nodes, route_of.get(name), NO_NODE[ds]) if r.role == "calibration_pool" else None
        out[name] = dict(r=r, rel=rel, X=X, t=t, node=node, nodes=nodes, y=y)
    log(f"{ds}: features of {len(out)} runs in {time.time() - t0:.0f} s, "
        f"{sum(len(v['X']) for v in out.values())} rows x {len(FEATURE_NAMES)} features")
    _print_no_node(ds, log)
    return out


# node that gives the maximum in every window, per run: used by the circularity check (s_B_detail.py)
TOP_NODE = {}
# attribution: the whole matrix (rows of r.idx, nodes) of the row logit and the names, per run
ROW_NODES = {}
# written into the npz info: the text stays as it is
NODE_SCORE_DESCRIPTION = "logit of the classifier on the row (node, window); the window is the odds of the maximum over the nodes"


def window_score(v, s, idx):
    """Maximum over the nodes of the row score, aligned to r.idx; the node of the maximum goes into TOP_NODE, the whole matrix into ROW_NODES."""
    R = len(idx)
    M = np.asarray(s, float).reshape(R, -1)
    TOP_NODE[v["r"].name] = np.array(v["nodes"])[M.argmax(axis=1)]
    ROW_NODES[v["r"].name] = (M, list(v["nodes"]))
    return M.max(axis=1)


def attribution(runs):
    """Keyword arguments of B.write for the attribution of B1 on the given runs (after cross_fit)."""
    return dict(nodes={k: ROW_NODES[k] for k in runs}, attribution="node", how=NODE_SCORE_DESCRIPTION,
                check=B.check_max(f=odds))


def save_top_node(model, ds, runs):
    rows = [(k, int(w), n) for k in runs for w, n in zip(B.load(ds)[k].idx, TOP_NODE[k])]
    pd.DataFrame(rows, columns=["run", "window_id", "node_top"]).to_csv(
        B.TABLES_DIR / f"node_top_{model}_{ds}.csv", index=False)


def cross_fit(F, train, score, log=print, synthetic=None, choose=None):
    """Cross training per boot.

    F: {run: features}; train(X, y) -> model; score(model, X) -> row score.
    synthetic: {run: (X, y)} extra rows to add ONLY to the training when the run is in training. choose: indices of the columns to use (None = all).
    Returns {run: scores aligned to r.idx} and the final model (the whole calibration pool).
    """
    data = {k: v["r"] for k, v in F.items()}
    if B.is_launch_data(data):            # In the launch the folds by name would mix the folds of the assignment
        raise SystemExit("STOP: cross_fit() does not apply to the launch datasets: use cross_fit_launch (s_B_lgbm "
                         "launch_main) and write with supervised=True")
    fold_of_boot = folds(data) if not isinstance(next(iter(F.values())).get("fold"), int) else None
    col = slice(None) if choose is None else choose

    def fold_of(k):
        return F[k]["fold"] if fold_of_boot is None else fold_of_boot[F[k]["r"].boot]

    # the runs with the calibration_pool role are the clean runs of the training folds: the models learn from them here, and out of sample the meter calibrates its threshold on the same runs
    training_pool = [k for k, v in F.items() if v["r"].role == "calibration_pool"]
    judged = [k for k, v in F.items() if v["r"].role != "calibration_pool"]

    def stack(runs):
        Xs, ys = [], []
        for k in runs:
            m = F[k]["y"] >= 0
            Xs.append(F[k]["X"][m][:, col])
            ys.append(F[k]["y"][m])
            if synthetic and k in synthetic:
                Xs.append(synthetic[k][0][:, col])
                ys.append(synthetic[k][1])
        return np.concatenate(Xs), np.concatenate(ys)

    out = {}
    for p in range(N_FOLDS):
        inside = [k for k in training_pool if fold_of(k) == p]
        if not inside:
            continue
        X, y = stack([k for k in training_pool if fold_of(k) != p])
        t0 = time.time()
        m = train(X, y)
        for k in inside:
            out[k] = window_score(F[k], score(m, F[k]["X"][:, col]), F[k]["r"].idx)
        log(f"  fold {p}: {len(y)} rows ({int(y.sum())} positive), {len(inside)} pool runs scored, "
            f"{time.time() - t0:.0f} s")
    X, y = stack(training_pool)
    t0 = time.time()
    m = train(X, y)
    for k in judged:
        out[k] = window_score(F[k], score(m, F[k]["X"][:, col]), F[k]["r"].idx)
    log(f"  final: {len(y)} rows ({int(y.sum())} positive), {len(judged)} judged, {time.time() - t0:.0f} s")
    return out, m


# ---------------------------------------------------------------- launch (C3)
_FEATURES = {}


def _prepare_launch(ds, log=print):
    """In the launch the features do not depend on the fold and are computed once per dataset; the labels are redone for every set of folds (B.set_folds): only for the pool runs, as always."""
    data = B.load(ds)
    k_f = (ds, B.cell_references(ds)[1])    # On P1 in simulation the features depend on the cell
    if k_f not in _FEATURES:
        t0 = time.time()
        out = {}
        for name, r in data.items():
            rel = rel_model(r)
            X, t, node, nodes = run_features(r, rel=rel)
            out[name] = dict(r=r, rel=rel, X=X, t=t, node=node, nodes=nodes, y=None)
        _FEATURES[k_f] = out
        log(f"{ds}: features of {len(out)} runs in {time.time() - t0:.0f} s, "
            f"{sum(len(v['X']) for v in out.values())} rows x {len(FEATURE_NAMES)} features")
    out = _FEATURES[k_f]
    route_of = routes(ds)
    NO_NODE[ds] = {}
    for name, v in out.items():
        v["y"] = (row_labels(v["r"], v["t"], v["node"], v["nodes"], route_of.get(name), NO_NODE[ds])
                  if v["r"].role == "calibration_pool" else None)
    _print_no_node(ds, log)
    return out


# written into the npz info (key `folds` of the launch files)
LAUNCH_PHRASE = ("launch: training once on all the runs of the training folds "
                 "(training_folds in the info), scores of the judged runs only; no inner fold: the "
                 "calibration of launch_meter comes from the nested files; labels read only on the pool")


def cross_fit_launch(F, train, score, log=print, choose=None):
    """In the launch: one training on the pool runs (the active training folds), scores of the judged runs only. Returns ({judged run: scores aligned to r.idx}, model)."""
    col = slice(None) if choose is None else choose
    # the runs with the calibration_pool role are the clean runs of the training folds: the models learn from them here, and out of sample the meter calibrates its threshold on the same runs
    training_pool = [k for k, v in F.items() if v["r"].role == "calibration_pool"]
    judged = [k for k, v in F.items() if v["r"].role != "calibration_pool"]
    if not training_pool or not judged:
        raise SystemExit(f"STOP: {len(training_pool)} runs in the pool and {len(judged)} judged with the folds {B.FOLD}")
    Xs, ys = [], []
    for k in training_pool:
        m = F[k]["y"] >= 0
        Xs.append(F[k]["X"][m][:, col])
        ys.append(F[k]["y"][m])
    X, y = np.concatenate(Xs), np.concatenate(ys)
    t0 = time.time()
    m = train(X, y)
    out = {k: window_score(F[k], score(m, F[k]["X"][:, col]), F[k]["r"].idx) for k in judged}
    log(f"  fold {B.fold_label()}: {len(y)} rows ({int(y.sum())} positive), {len(training_pool)} runs in the pool, "
        f"{len(judged)} judged, {time.time() - t0:.0f} s")
    return out, m


def odds(logit):
    """Score positive and monotone in the logit: with CU the meter sums log1p(score) = softplus(logit)."""
    return np.exp(np.clip(logit, -30, 30))


def hgb_importance(m, names):
    """Total gain per feature over the trees of a HistGradientBoostingClassifier (as the gain of LightGBM)."""
    g = np.zeros(len(names))
    for tree in m._predictors:
        for pr in tree:
            nd = pr.nodes
            sel = nd["is_leaf"] == 0
            np.add.at(g, nd["feature_idx"][sel], nd["gain"][sel])
    return pd.Series(g / g.sum(), index=names).sort_values(ascending=False)
