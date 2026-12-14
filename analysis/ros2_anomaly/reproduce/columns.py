"""The columns left out of the metric set, measured on the development boots with statistics and no model.

The step and broken-correlation detectors read thirteen columns per node and six ratios of them (the metric set).
This module measures what the other columns of the rows would bring, on the development boots alone: on every
fault run and its clean windows, and on the clean baselines. Nothing here fits a model or reads a closed boot.

What it measures, and which number of the paper each measurement gives:

- the response of every column on the process of the target, run by run, and the class of each run by the
  strongest group that responds there: a column of the metric set, the six ratios alone, a column outside the set
  alone, or none (`blind_spots`); this gives how many broken-correlation runs only the ratios show, and that no
  development fault is shown only by a column outside the set;
- the disk write rate on our dummy nodes: zero in every clean window and on inside the fault (`disk_write_oracle`);
- the cost of a wider set on the clean windows: the series outside the band of the step detector in a clean
  window, per column and per set of columns (`clean_exceedances`, `exceedances_per_set`);
- redundancy within a node: the median over nodes of the Spearman correlation of two columns along the clean
  windows (`within_node_spearman`); callback busy time against callback count times mean duration
  (`busy_time_identity`); the share of zeros of the major page faults on clean prologues (`page_fault_zeros`).

Labels follow the meter of the launch: window i = window_id - first_window_id covers [10 i, 10 i + 10) seconds
from the first window of the recording; a window is a fault window when the injection covers at least half of it,
clean when it ends before the onset, a tail window from 60 s after the end (after the end of the release, for a
saturation), grey otherwise; the reference R is windows 1 to ceil(0.6 n_pre) - 1 and the judged clean windows are
the clean windows from ceil(0.6 n_pre) on; the first and the last window of every recording are dropped.

A strong response, fixed before any response was computed: at least one fault value and five values in R and in
the judged clean windows, an area under the ROC curve of the fault windows against the judged clean ones of at least
0.9 or at most 0.1, a robust z of the fault median of at least 3, and at least half of the fault values outside the
band of the step detector (median of R plus or minus 1.5 raw median absolute deviations, strict inequalities).

Process columns are read only on the row of the process owner (`psutil_owner` empty or equal to the node name),
and for the target from the owner row of its process.

The functions take the rows of a session as a data frame with the column names of the deposit and run descriptors
with the fields of the launch datasets: run, machine, anomaly_type, route (stack_node, dummy_node, shadow or unknown),
target_name, start_seconds, end_seconds, release (saturations), n_pre_windows, first_window_id, long_clean, sham.
"""

from __future__ import annotations

import io
import math
import random
import re

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- columns
CALLBACK = ["cb_count", "cb_mean_us", "cb_std_us", "cb_min_us", "cb_max_us", "cb_p95_us", "cb_p99_us", "cb_cpu_time_us"]
PUBLICATION = ["pub_count"]
TAKE = ["take_count", "take_lat_mean_us", "take_lat_p95_us", "take_lat_max_us"]
PROCESS = ["cpu_pct_mean", "cpu_pct_max", "rss_mb_mean", "rss_mb_max", "vms_mb_mean", "num_threads_mean",
           "io_write_kbs", "vol_ctx_per_s", "invol_ctx_per_s", "majflt_per_s", "minflt_per_s"]
MACHINE = ["global_cpu_pct", "global_ram_pct", "global_ram_avail_mb", "load_avg_1m", "load_avg_5m"]
RATIOS = ["r_pub_cb", "r_cpu_cb", "r_p95_mean", "r_std_mean", "r_max_p95", "r_ictx_vctx"]
D30 = ["d30_rss_mb_mean", "d30_cpu_pct_mean", "d30_num_threads_mean", "d30_vol_ctx_per_s", "d30_invol_ctx_per_s"]
NODE = CALLBACK + PUBLICATION + TAKE
MEASURED = NODE + PROCESS + MACHINE                  # the 29 measured columns of the launch datasets
ALL = MEASURED + RATIOS + D30                        # with the ratios and the derived d30 columns
METRIC_SET = ["cb_count", "cb_max_us", "cb_mean_us", "cb_p95_us", "cb_p99_us", "cb_std_us", "cpu_pct_max",
              "cpu_pct_mean", "invol_ctx_per_s", "num_threads_mean", "pub_count", "rss_mb_mean", "vol_ctx_per_s"]
TWENTY_ADDED = ["majflt_per_s", "minflt_per_s", "vms_mb_mean", "take_count", "take_lat_mean_us", "take_lat_p95_us",
                "take_lat_max_us"]
LEFT_OUT = [c for c in NODE + PROCESS if c not in METRIC_SET and c != "io_write_kbs"]   # the ten columns left out
FORBIDDEN = ["io_write_kbs"] + D30                   # instrument signatures, never read by a detector
TAKE_LATENCY = ["take_lat_mean_us", "take_lat_p95_us", "take_lat_max_us"]
OWNER_ONLY = PROCESS + ["r_cpu_cb", "r_ictx_vctx"] + D30
# the sets of columns compared on the clean windows (each read with the six ratios)
SETS = {
    "metric_set": METRIC_SET,
    "twenty": METRIC_SET + TWENTY_ADDED,
    "all_twenty_three": METRIC_SET + TWENTY_ADDED + ["cb_min_us", "cb_cpu_time_us", "rss_mb_max"],
    "metric_set_take_latency": METRIC_SET + TAKE_LATENCY,
    "metric_set_p95_take_min": METRIC_SET + ["take_lat_p95_us", "cb_min_us"],
}
DUMMY_NODES = {"/corr_cpumsg", "/corr_link", "/corr_link_sink", "/corr_probe", "/corr_pubratio", "/corr_thrleak",
               "/creep_probe", "/perception_logic", "/slow_processor"}
TEXT_COLUMNS = {"node_name", "attribution_source", "psutil_owner", "window_start", "window_end"}
INTEGER_COLUMNS = ("window_id", "pid", "generation")

assert len(MEASURED) == 29 and len(METRIC_SET) == 13 and len(LEFT_OUT) == 10

# fault groups of the catalogue: label, class, route of the target
GROUPS = {
    "freeze": ("Freeze", "Step", "stack_node"),
    "cpu_impulse": ("CPU quota impulse", "Step", "stack_node"),
    "cpu_step": ("CPU quota step", "Step", "stack_node"),
    "active_loop": ("Active loop", "Step", "dummy_node"),
    "callback_sleep": ("Sleep in the callback", "Step", "dummy_node"),
    "creep_stack": ("Quota creep", "Slow Drift", "stack_node"),
    "creep_dummy": ("Creep", "Slow Drift", "dummy_node"),
    "message_delay": ("Message delay", "Broken Correlation", "stack_node"),
    "callback_stall": ("Callback stall", "Broken Correlation", "dummy_node"),
    "publish_ratio": ("Publication ratio", "Broken Correlation", "dummy_node"),
    "cpu_per_message": ("CPU per message", "Broken Correlation", "dummy_node"),
    "thread_leak": ("Thread leak", "Broken Correlation", "dummy_node"),
    "broken_link": ("Broken link", "Broken Correlation", "dummy_node"),
    "saturate_cpu": ("Visible CPU saturation", "Slow Drift", "dummy_node"),
    "saturate_mem": ("Visible memory saturation", "Slow Drift", "dummy_node"),
    "saturate_cpu_shadow": ("Shadow CPU saturation", "Slow Drift", "shadow"),
    "saturate_mem_shadow": ("Shadow memory saturation", "Slow Drift", "shadow"),
}
_GROUP_OF_TYPE = {"freeze_stack_node": "freeze", "cpu_impulse_stack_node": "cpu_impulse",
                  "cpu_step_stack_node": "cpu_step", "node_cpu_runaway": "active_loop",
                  "callback_slowdown": "callback_sleep", "callback_correlation": "callback_stall",
                  "corr_publish_ratio": "publish_ratio", "corr_cpu_per_message": "cpu_per_message",
                  "corr_thread_leak": "thread_leak", "saturate_cpu": "saturate_cpu", "saturate_mem": "saturate_mem",
                  "saturate_cpu_shadow": "saturate_cpu_shadow", "saturate_mem_shadow": "saturate_mem_shadow"}
CORRELATION_TYPES = {"callback_correlation", "corr_publish_ratio", "corr_cpu_per_message", "corr_thread_leak",
                     "corr_broken_link", "corr_link_stack_node"}
SATURATION_TYPES = {"saturate_cpu", "saturate_mem", "saturate_cpu_shadow", "saturate_mem_shadow"}


def group(run: dict) -> str:
    t = run["anomaly_type"]
    if t == "cpu_creep":
        return "creep_stack" if run.get("route") == "stack_node" else "creep_dummy"
    if t == "corr_broken_link":
        return "message_delay" if run.get("route") == "stack_node" else "broken_link"
    return _GROUP_OF_TYPE[t]


def fault_class(anomaly_type: str) -> str:
    """The class the meter of the launch gives an anomaly type."""
    if anomaly_type == "cpu_creep" or anomaly_type in SATURATION_TYPES:
        return "Slow Drift"
    return "Broken Correlation" if anomaly_type in CORRELATION_TYPES else "Step"


def stable_name(node: str) -> str:
    """The node name without the address suffix that changes at every start (`/move_group_private_9491...`)."""
    return re.sub(r"_(?:[0-9a-f]{10,16}|\d{10,20})$", "", node)


# ---------------------------------------------------------------- reading
def read_session(data: bytes) -> pd.DataFrame:
    """The rows of one aggregated CSV as the measurements read them: every measured column as float32 (window
    id, pid and generation as integers), the text columns as categories, the window bounds dropped."""
    d = pd.read_csv(io.BytesIO(data), low_memory=False)
    for c in d.columns:
        if c in TEXT_COLUMNS:
            continue
        d[c] = pd.to_numeric(d[c], errors="raise")
        if c not in INTEGER_COLUMNS:
            d[c] = d[c].astype(np.float32)
    d = d.drop(columns=["window_start", "window_end"])
    for c in ("node_name", "attribution_source", "psutil_owner"):
        d[c] = d[c].astype("category")
    return d


def cube(d: pd.DataFrame, columns):
    """(windows, nodes, values [W, N, C] as float64 with NaN, rows present [W, N], pid [W, N], owner [W, N])."""
    w = np.sort(d["window_id"].unique())
    nodes = np.array(sorted(d["node_name"].astype(str).unique()))
    wi = np.searchsorted(w, d["window_id"].to_numpy())
    ni = np.searchsorted(nodes, d["node_name"].astype(str).to_numpy())
    key = wi.astype(np.int64) * len(nodes) + ni
    assert len(np.unique(key)) == len(key), "two rows for one (window, node)"
    X = np.full((len(w), len(nodes), len(columns)), np.nan)
    X[wi, ni, :] = d[columns].to_numpy(np.float64)
    present = np.zeros((len(w), len(nodes)), bool)
    present[wi, ni] = True
    pid = np.full((len(w), len(nodes)), np.nan)
    pid[wi, ni] = d["pid"].to_numpy(np.float64)
    own = d["psutil_owner"].astype(str).to_numpy()
    nn = d["node_name"].astype(str).to_numpy()
    owner = np.zeros((len(w), len(nodes)), bool)
    owner[wi, ni] = (own == "nan") | (own == "") | (own == nn)
    return w, nodes, X, present, pid, owner


def mask_owner(X, owner, index):
    """Process columns valid only on the row of the process owner."""
    Y = X.copy()
    for k in index:
        Y[:, :, k] = np.where(owner, Y[:, :, k], np.nan)
    return Y


# ---------------------------------------------------------------- labels and statistics
def labels(run: dict, w):
    """The masks of the meter for a fault recording; w = sorted contiguous window ids."""
    fw = int(run["first_window_id"])
    i = w - fw
    assert i.min() == 0, ("first_window_id is not the first window", fw, w.min())
    assert np.all(np.diff(w) == 1), "windows of the recording are not contiguous"
    t0 = 10.0 * i
    t1 = t0 + 10.0
    a, b = float(run["start_seconds"]), float(run["end_seconds"])
    cov = np.clip(np.minimum(t1, b) - np.maximum(t0, a), 0, None) / 10.0
    fault = cov >= 0.5
    clean = (cov == 0) & (t1 <= a)
    rel = run.get("release")
    if rel is not None and np.isfinite(float(rel)):
        tail = (~fault) & (t0 >= max(float(rel), b) + 60.0)
    else:
        tail = (cov == 0) & (t0 >= b + 60.0)
    edge = (i == i.min()) | (i == i.max())
    n_pre = int(run["n_pre_windows"])
    n_ref = int(math.ceil(0.6 * n_pre))
    ref = (i >= 1) & (i < n_ref) & ~edge
    judged = clean & (i >= n_ref) & ~edge
    prologue = (i >= 1) & (i < n_pre) & ~edge
    assert np.all(clean[prologue]), "a window of the prologue is not clean"
    grey = ~(fault | clean | tail)
    return dict(i=i, t0=t0, t1=t1, fault=fault & ~edge, clean=clean & ~edge, tail=tail & ~edge, grey=grey & ~edge,
                ref=ref, judged=judged, prologue=prologue, edge=edge, n_ref=n_ref, n_pre=n_pre, a=a, b=b)


def robust_scale(xR):
    """Median, raw median absolute deviation (that of the band of the step detector) and the scale of the effect:
    1.4826 MAD, else 1.2533 times the mean absolute deviation, else zero (constant reference)."""
    with np.errstate(all="ignore"):
        med = np.nanmedian(xR, axis=0)
        dev = np.abs(xR - med)
        mad = np.nanmedian(dev, axis=0)
        mead = np.nanmean(dev, axis=0)
    s = np.where(mad > 0, 1.4826 * mad, np.where(mead > 0, 1.2533 * mead, 0.0))
    return med, mad, s


def effect(medF, med, s):
    """Robust z of the median of the fault windows; with a constant reference 0 if equal, plus or minus inf if not."""
    with np.errstate(all="ignore"):
        z = (medF - med) / s
    z = np.where(s > 0, z, np.where(medF == med, 0.0, np.sign(medF - med) * np.inf))
    return np.where(np.isnan(medF) | np.isnan(med), np.nan, z)


def auc(F, C):
    """P(F > C) + 0.5 P(F = C) over all valid pairs; F [nF, ...], C [nC, ...]."""
    vf = ~np.isnan(F)
    vc = ~np.isnan(C)
    gt = np.zeros(F.shape[1:])
    eq = np.zeros(F.shape[1:])
    nv = np.zeros(F.shape[1:])
    for k in range(F.shape[0]):
        f = F[k][None]
        ok = vf[k][None] & vc
        gt += np.sum((f > C) & ok, axis=0)
        eq += np.sum((f == C) & ok, axis=0)
        nv += np.sum(ok, axis=0)
    with np.errstate(all="ignore"):
        return np.where(nv > 0, (gt + 0.5 * eq) / nv, np.nan)


def outside_band(X, med, mad):
    """Share of the values strictly outside median plus or minus 1.5 MAD."""
    lo, hi = med - 1.5 * mad, med + 1.5 * mad
    v = ~np.isnan(X)
    out = ((X < lo) | (X > hi)) & v
    with np.errstate(all="ignore"):
        return np.where(v.sum(0) > 0, out.sum(0) / v.sum(0), np.nan)


STRONG_AUC, STRONG_Z = 0.90, 3.0
WEAK_AUC, WEAK_Z = 0.75, 1.5


def response(F, C, R, presF, presC):
    """Statistics and response flags, [n, N, K] to [N, K]."""
    med, mad, s = robust_scale(R)
    with np.errstate(all="ignore"):
        medF = np.nanmedian(F, axis=0) if F.shape[0] else np.full(F.shape[1:], np.nan)
    z = effect(medF, med, s)
    A = auc(F, C) if F.shape[0] else np.full(F.shape[1:], np.nan)
    oF = outside_band(F, med, mad) if F.shape[0] else np.full(F.shape[1:], np.nan)
    oC = outside_band(C, med, mad)
    nF = (~np.isnan(F)).sum(0)
    nC = (~np.isnan(C)).sum(0)
    nR = (~np.isnan(R)).sum(0)
    az = np.abs(z)
    sep = np.abs(A - 0.5) * 2
    strong = (nF >= 1) & (nC >= 5) & (nR >= 5) & (sep >= 2 * (STRONG_AUC - 0.5)) & (az >= STRONG_Z) & (oF >= 0.5)
    weak = (nF >= 1) & (nC >= 5) & (nR >= 5) & (sep >= 2 * (WEAK_AUC - 0.5)) & (az >= WEAK_Z)
    with np.errstate(all="ignore"):
        dpres = presF - presC
    pres_resp = np.abs(dpres) >= 0.5
    return dict(medR=med, madR=mad, sR=s, medF=medF, z=z, auc=A, sep=sep, outsideF=oF, outsideC=oC, nF=nF, nC=nC,
                nR=nR, strong=strong, weak=weak | strong, dpres=dpres, pres_resp=pres_resp)


def presence(X, present, mask):
    """Share of the windows (among those with a row of the node) in which the column is filled: [N, K]."""
    P = present[mask]
    V = ~np.isnan(X[mask])
    den = P.sum(0)[:, None]
    with np.errstate(all="ignore"):
        return np.where(den > 0, V.sum(0) / den, np.nan)


def measure(X, present, E):
    F, C, R = X[E["fault"]], X[E["judged"]], X[E["ref"]]
    return response(F, C, R, presence(X, present, E["fault"]), presence(X, present, E["judged"]))


_IX = {c: k for k, c in enumerate(ALL)}
_OWNER_IX = [_IX[c] for c in OWNER_ONLY]
_MACHINE_IX = [_IX[c] for c in MACHINE]


def _target_row(Xm, present, pid, owner, j):
    """Node columns from the row of the target, process columns from the owner row of its pid."""
    T = Xm[:, j, :].copy()
    presT = present[:, j].copy()
    from_others = 0
    for wi in np.where(present[:, j] & ~owner[:, j])[0]:
        q = pid[wi, j]
        cand = np.where(present[wi] & owner[wi] & (pid[wi] == q))[0]
        if len(cand) == 1:
            T[wi, _OWNER_IX] = Xm[wi, cand[0], _OWNER_IX]
            from_others += 1
    return T, presT, from_others


# ---------------------------------------------------------------- response on the process of the target
def target_response(d: pd.DataFrame, run: dict) -> dict:
    """The response of every column on the process of the target of one fault run: on the target row (and, in a
    broken link, on its sink), on the other nodes of the target's process, and on the machine columns."""
    w, nodes, X0, present, pid, owner = cube(d, ALL)
    Xm = mask_owner(X0, owner, _OWNER_IX)
    E = labels(run, w)
    g = group(run)
    tgt = "/" + str(run.get("target_name") or "").lstrip("/")
    names = list(nodes)
    j = names.index(tgt) if tgt in names else None
    sinks = [names.index("/corr_link_sink")] if g == "broken_link" and "/corr_link_sink" in names else []
    out = dict(run=run["run"], machine=run["machine"], group=g, anomaly_type=run["anomaly_type"], route=GROUPS[g][2],
               fault_class=fault_class(run["anomaly_type"]), target_name=tgt, target_in_graph=j is not None,
               windows=len(w), n_ref=int(E["ref"].sum()), n_judged=int(E["judged"].sum()),
               n_fault=int(E["fault"].sum()), roles={})
    for role, jj in ([("target", j)] if j is not None else []) + [("sink", s) for s in sinks]:
        T, presT, from_others = _target_row(Xm, present, pid, owner, jj)
        res = measure(T[:, None, :], presT[:, None], E)
        out["roles"][role] = {"node": str(nodes[jj]), "process_windows_from_another_row": from_others,
                              "stats": {key: res[key][0] for key in ("medR", "madR", "medF", "z", "auc", "sep",
                                                                     "outsideF", "outsideC", "nF", "nC", "nR",
                                                                     "strong", "weak", "dpres", "pres_resp")}}
    Mc = np.full((len(w), len(_MACHINE_IX)), np.nan)
    for wi in range(len(w)):
        ok = np.where(present[wi])[0]
        if len(ok):
            Mc[wi] = X0[wi, ok[0], _MACHINE_IX]
    resm = measure(Mc[:, None, :], present.any(1)[:, None], E)
    out["machine_strong"] = resm["strong"][0]
    resa = measure(Xm, present, E)
    if j is not None:
        mates = np.mean(pid == pid[:, [j]], axis=0) >= 0.5
        mates &= np.any(present & present[:, [j]], axis=0)
        mates[j] = False
    else:
        mates = np.zeros(len(nodes), bool)
    out["process_mates"] = int(mates.sum())
    out["mates_strong"] = np.sum(resa["strong"][mates, :], axis=0).astype(int)
    return out


def _category(in_set, left_out, forbidden, machine):
    if in_set:
        return "metric_set"
    if left_out:
        return "only_left_out"
    if forbidden:
        return "only_forbidden"
    if machine:
        return "only_machine"
    return "no_column"


def blind_spot(r: dict) -> dict:
    """The class of one run by the strongest group of columns that responds on the process of its target."""
    rec = dict(run=r["run"], machine=r["machine"], group=r["group"], fault_class=GROUPS[r["group"]][1],
               route=GROUPS[r["group"]][2])
    if not r["target_in_graph"]:
        rec.update(category="target_outside_graph", process_category="target_outside_graph",
                   final="target_outside_graph")
        return rec
    strong = np.zeros(len(ALL), bool)
    for role in r["roles"].values():
        strong |= np.asarray(role["stats"]["strong"], bool)
    f = {c: bool(strong[_IX[c]]) for c in ALL}
    fp = {c: f[c] or bool(r["mates_strong"][_IX[c]] > 0) for c in ALL}
    machine = bool(np.any(r["machine_strong"]))
    in_set = METRIC_SET + RATIOS
    rec["set_strong"] = any(f[c] for c in METRIC_SET)
    rec["ratios_strong"] = any(f[c] for c in RATIOS)
    rec["left_out_strong"] = any(f[c] for c in LEFT_OUT)
    rec["category"] = _category(any(f[c] for c in in_set), rec["left_out_strong"], any(f[c] for c in FORBIDDEN),
                                machine)
    rec["process_set_strong"] = any(fp[c] for c in METRIC_SET)
    rec["process_ratios_strong"] = any(fp[c] for c in RATIOS)
    rec["process_left_out_strong"] = any(fp[c] for c in LEFT_OUT)
    rec["process_left_out_columns"] = " ".join(c for c in LEFT_OUT if fp[c])
    rec["process_category"] = _category(any(fp[c] for c in in_set), rec["process_left_out_strong"],
                                        any(fp[c] for c in FORBIDDEN), machine)
    # columns only: a relation between two columns is not measured here
    if rec["process_set_strong"]:
        rec["final"] = "metric_set"
    elif rec["process_ratios_strong"]:
        rec["final"] = "only_ratios"
    elif rec["process_category"] == "only_left_out":
        rec["final"] = "only_left_out"
    else:
        rec["final"] = "no_column"
    return rec


# ---------------------------------------------------------------- the disk write rate on the dummy nodes
def disk_write_oracle(d: pd.DataFrame, run: dict, column: str = "io_write_kbs") -> dict:
    """Whether `column` is on (filled and not zero) on the target inside the fault or the grey windows and off in
    every clean window (reference and judged) of the same run."""
    w, nodes, X0, present, pid, owner = cube(d, ALL)
    X = mask_owner(X0, owner, _OWNER_IX)
    E = labels(run, w)
    k = _IX[column]
    on = ~np.isnan(X) & (X != 0)
    clean = E["ref"] | E["judged"]
    inside = E["fault"] | E["grey"]
    oracle = on[inside][:, :, k].any(0) & ~on[clean][:, :, k].any(0) & present[clean].any(0)
    tgt = "/" + str(run.get("target_name") or "").lstrip("/")
    return dict(run=run["run"], machine=run["machine"], group=group(run), target_name=tgt,
                target_is_dummy=tgt in DUMMY_NODES, oracle_nodes=int(oracle.sum()),
                oracle_on_target=bool(oracle[nodes == tgt].any()),
                oracle_on_dummy_nodes=int(np.sum(oracle & np.isin(nodes, list(DUMMY_NODES)))))


# ---------------------------------------------------------------- the cost of more columns on the clean windows
def clean_exceedances(d: pd.DataFrame, run: dict) -> list[dict]:
    """Per column, on one fault run: the band of the step detector on R, the series outside it in a judged clean
    window summed over the nodes with at least 20 values in R; page faults also as written on every row of a
    shared process."""
    w, nodes, X0, present, pid, owner = cube(d, ALL)
    X = mask_owner(X0, owner, _OWNER_IX)
    E = labels(run, w)
    R, C = X[E["ref"]], X[E["judged"]]
    nR = (~np.isnan(R)).sum(0)
    with np.errstate(all="ignore"):
        med = np.nanmedian(R, axis=0)
        mad = np.nanmedian(np.abs(R - med), axis=0)
    vC = ~np.isnan(C)
    out = ((C < med - 1.5 * mad) | (C > med + 1.5 * mad)) & vC
    judged = nR >= 20
    with np.errstate(all="ignore"):
        share = np.where(judged & (vC.sum(0) > 0), out.sum(0) / np.maximum(vC.sum(0), 1), np.nan)
    Rc, Cc = X0[E["ref"]], X0[E["judged"]]
    rows = []
    for c in ALL:
        k = _IX[c]
        q = share[:, k]
        row = dict(run=run["run"], machine=run["machine"], column=c, series_judged=int(np.sum(judged[:, k])),
                   exceedances_per_window=float(np.nansum(q)),
                   mean_share_outside=float(np.nanmean(q)) if np.any(~np.isnan(q)) else np.nan,
                   series_mad_zero=int(np.sum(judged[:, k] & (mad[:, k] == 0))))
        if c in ("majflt_per_s", "minflt_per_s"):
            nRc = (~np.isnan(Rc[:, :, k])).sum(0)
            with np.errstate(all="ignore"):
                mc = np.nanmedian(Rc[:, :, k], axis=0)
                ac = np.nanmedian(np.abs(Rc[:, :, k] - mc), axis=0)
            vc = ~np.isnan(Cc[:, :, k])
            fc = ((Cc[:, :, k] < mc - 1.5 * ac) | (Cc[:, :, k] > mc + 1.5 * ac)) & vc
            with np.errstate(all="ignore"):
                qc = np.where((nRc >= 20) & (vc.sum(0) > 0), fc.sum(0) / np.maximum(vc.sum(0), 1), np.nan)
            row["series_judged_with_copies"] = int(np.sum(nRc >= 20))
            row["exceedances_per_window_with_copies"] = float(np.nansum(qc))
        rows.append(row)
    return rows


def exceedances_per_set(per_run: pd.DataFrame) -> pd.DataFrame:
    """Per machine and set of columns (each with the six ratios): the series judged and the series outside the band
    in a judged clean window, summed over the columns of the set in each run, median over the runs; the share
    outside is the median over the runs of the ratio of the two sums; page faults on the owner row, and with the
    copies on every row of a shared process."""
    rows = []
    for machine, g in per_run.groupby("machine", sort=False):
        for name, cols in SETS.items():
            cols = cols + RATIOS
            x = g[g.column.isin(cols)]
            series = x.groupby("run").series_judged.sum()
            exceed = x.groupby("run").exceedances_per_window.sum()
            withc = x.assign(
                s=x.series_judged_with_copies.fillna(x.series_judged) if "series_judged_with_copies" in x else x.series_judged,
                e=x.exceedances_per_window_with_copies.fillna(x.exceedances_per_window)
                if "exceedances_per_window_with_copies" in x else x.exceedances_per_window)
            rows.append(dict(machine=machine, set=name, columns=len(cols), series_judged_median=float(series.median()),
                             exceedances_per_window_median=float(exceed.median()),
                             share_outside=float((exceed / series).median()),
                             series_with_copies=float(withc.groupby("run").s.sum().median()),
                             exceedances_with_copies=float(withc.groupby("run").e.sum().median())))
    out = pd.DataFrame(rows)
    base = out[out.set == "metric_set"].set_index("machine").exceedances_per_window_median
    out["growth_over_metric_set"] = out.exceedances_per_window_median / out.machine.map(base) - 1.0
    return out


# ---------------------------------------------------------------- redundancy
def clean_windows_of_session(d: pd.DataFrame, run: dict | None):
    """The owner-masked cube of the clean windows of a session: the prologue of a fault run, every window but the
    first and the last of a baseline or a long clean recording."""
    w, nodes, X0, present, pid, owner = cube(d, ALL)
    X = mask_owner(X0, owner, _OWNER_IX)
    if run is not None and not run.get("long_clean"):
        return nodes, X[labels(run, w)["prologue"]]
    i = w - w.min()
    return nodes, X[(i > 0) & (i < i.max())]


def spearman_matrices(nodes, Xc) -> list:
    """The Spearman matrix of every node of one session along its clean windows (at least 30 pairs; nodes with fewer
    than 30 callback and publication values left out; constant columns left out)."""
    out = []
    for j in range(len(nodes)):
        Y = Xc[:, j, :]
        if np.sum(~np.isnan(Y[:, _IX["cb_count"]])) < 30 and np.sum(~np.isnan(Y[:, _IX["pub_count"]])) < 30:
            continue
        df = pd.DataFrame(Y, columns=ALL)
        df = df.loc[:, df.nunique() > 1]
        if df.shape[1] < 2:
            continue
        cm = df.corr(method="spearman", min_periods=30)
        out.append(cm.reindex(index=ALL, columns=ALL).to_numpy())
    return out


def within_node_spearman(matrices) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Median over (session, node) of the Spearman correlation of every pair of columns within a node, and the
    number of (session, node) pairs behind each median."""
    S = np.stack(matrices)
    with np.errstate(all="ignore"):
        med = np.nanmedian(S, axis=0)
    return pd.DataFrame(med, index=ALL, columns=ALL), pd.DataFrame(np.sum(~np.isnan(S), axis=0), index=ALL, columns=ALL)


def busy_time_identity(d: pd.DataFrame) -> tuple[int, int]:
    """(rows within 1%, rows compared) of callback busy time against callback count times mean duration, on the
    rows with at least one callback."""
    ok = d.cb_count.notna() & (d.cb_count > 0) & d.cb_mean_us.notna()
    prod = d.loc[ok, "cb_count"].astype(float) * d.loc[ok, "cb_mean_us"].astype(float)
    rel = (d.loc[ok, "cb_cpu_time_us"].astype(float) - prod).abs() / prod
    return int((rel <= 0.01).sum()), int(ok.sum())


PAGE_FAULT_SAMPLE = 25
PAGE_FAULT_SEED = 42


def page_fault_sample(prologues: dict[str, list[str]]) -> dict[str, list[str]]:
    """The clean prologues read for the share of zeros of the page faults: 25 per machine drawn with seed 42 from
    the sorted names of the development prologues, the machines in the order given."""
    random.seed(PAGE_FAULT_SEED)
    return {m: random.sample(sorted(names), min(PAGE_FAULT_SAMPLE, len(names))) for m, names in prologues.items()}


def page_fault_zeros(frames) -> dict:
    """Share of zero values, over the filled rows, of the major and minor page faults of the clean prologues."""
    d = pd.concat(frames, ignore_index=True)
    out = {}
    for c in ("majflt_per_s", "minflt_per_s"):
        x = d[c].dropna()
        out[c + "_zero_share"] = float((x == 0).mean())
        out[c + "_rows"] = int(len(x))
    return out


# ---------------------------------------------------------------- every measurement, one reading per session
def measure_sessions(sessions, prologues=None) -> dict:
    """Every measurement of this module on the development sessions.

    `sessions`: one dict per session with `machine`, `session`, `kind` (`fault` for the recording of a fault run,
    `long_clean` for a long clean recording, `baseline` for the baseline of a block without a long clean recording,
    whose baseline is the long clean recording itself), `run` (the run descriptor, for the first two kinds) and
    `load` (a callable that returns the rows, see `read_session`). Each session is read once.
    `prologues`: {machine: list of frames} of the clean prologues for the share of zeros of the page faults.
    """
    targets, spots, oracles, exceed, matrices, identity = [], [], [], [], {}, {}
    for s in sessions:
        d = s["load"]()
        m = s["machine"]
        run = s.get("run")
        if s["kind"] == "fault":
            r = target_response(d, run)
            targets.append(r)
            spots.append(blind_spot(r))
            oracles.append(disk_write_oracle(d, run))
            exceed += clean_exceedances(d, run)
        nodes, Xc = clean_windows_of_session(d, run if s["kind"] != "baseline" else None)
        matrices.setdefault(m, []).extend(spearman_matrices(nodes, Xc))
        ok, n = busy_time_identity(d)
        a, b = identity.get(m, (0, 0))
        identity[m] = (a + ok, b + n)
    per_run = pd.DataFrame(exceed)
    out = {"targets": targets, "blind_spots": pd.DataFrame(spots), "disk_write_oracle": pd.DataFrame(oracles),
           "exceedances_per_run": per_run, "exceedances_per_set": exceedances_per_set(per_run),
           "spearman": {m: within_node_spearman(v) for m, v in matrices.items()},
           "busy_time_identity": {m: {"within_1pct": a, "rows": b} for m, (a, b) in identity.items()}}
    if prologues:
        out["page_fault_zeros"] = {m: page_fault_zeros(frames) for m, frames in prologues.items()}
    return out


REDUNDANT_PAIRS = [("rss_mb_max", "rss_mb_mean"), ("take_count", "cb_count"), ("num_threads_mean", "vms_mb_mean")]


def summary(res: dict) -> dict:
    """The figures of the paper that these measurements give, per machine where they are per machine."""
    bs = res["blind_spots"]
    fault = bs[bs.final != "target_outside_graph"]
    out = {"fault_runs": int(len(bs)), "fault_runs_per_class": bs.fault_class.value_counts().sort_index().to_dict(),
           "target_in_graph": int(len(fault)),
           "broken_correlation_only_ratios": int(((bs.fault_class == "Broken Correlation") & (bs.final == "only_ratios")).sum()),
           "only_left_out_column": int((fault.process_category == "only_left_out").sum()),
           "step_seen_by_the_metric_set": int(((bs.fault_class == "Step") & (bs.final == "metric_set")).sum()),
           "final_per_class": {k: v.final.value_counts().sort_index().to_dict() for k, v in bs.groupby("fault_class")}}
    o = res["disk_write_oracle"]
    dummy = o[o.target_is_dummy]
    out["dummy_node_runs"] = int(len(dummy))
    out["dummy_node_runs_with_the_disk_write_oracle"] = int(dummy.oracle_on_target.sum())
    ps = res["exceedances_per_set"].set_index(["machine", "set"])
    out["growth_over_metric_set"] = {f"{m}/{s}": float(v) for (m, s), v in ps.growth_over_metric_set.items()
                                     if s in ("twenty", "all_twenty_three")}
    out["within_node_spearman"] = {m: {f"{a}/{b}": float(med.loc[a, b]) for a, b in REDUNDANT_PAIRS}
                                   for m, (med, _) in res["spearman"].items()}
    out["busy_time_identity_share"] = {m: v["within_1pct"] / v["rows"] for m, v in res["busy_time_identity"].items()}
    if "page_fault_zeros" in res:
        out["major_page_faults_zero_share"] = {m: v["majflt_per_s_zero_share"] for m, v in res["page_fault_zeros"].items()}
    return out


def main(argv=None) -> int:
    """python -m ros2_anomaly.reproduce.columns --index INDEX.json --out FOLDER

    INDEX.json: {"sessions": [{"machine", "session", "kind", "run", "csv"}], "prologues": {machine: [csv, ...]}},
    the development sessions of the launch datasets with the run descriptors of this module."""
    import argparse
    import json
    import sys
    from pathlib import Path

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--index", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    idx = json.loads(Path(a.index).read_text(encoding="utf-8"))
    sessions = [dict(s, load=(lambda p=s["csv"]: read_session(Path(p).read_bytes()))) for s in idx["sessions"]]
    prologues = {m: [pd.read_csv(p) for p in paths] for m, paths in idx.get("prologues", {}).items()}
    res = measure_sessions(sessions, prologues)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("blind_spots", "disk_write_oracle", "exceedances_per_run", "exceedances_per_set"):
        res[name].to_csv(out / f"{name}.csv", index=False)
    for m, (med, n) in res["spearman"].items():
        med.to_csv(out / f"within_node_spearman_{m}.csv")
        n.to_csv(out / f"within_node_spearman_pairs_{m}.csv")
    s = summary(res)
    (out / "summary.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    sys.stdout.write(json.dumps(s, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
