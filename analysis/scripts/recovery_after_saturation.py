#!/usr/bin/env python3
"""Recovery after a saturation: descriptive check on the published deposit aggregates.

Reads only descriptive columns of aggregated_000.csv, t0_ns of session_info.json, start_ns of anomaly_log.json,
runs.tsv and blocks.tsv. No detector score, no model, no detector threshold.

(A) Recount of criterion 8 of the admission gate (robot/admission_gate.py), copied from the code:
    first 6 windows of the baseline and of each run in window_id order; per window the sum of cb_count over named
    nodes (not unknown_*); median over the 6 windows; ratio run / baseline. Stable nodes: cb_count > 0 in at least
    half of the 6 windows; share of the stable nodes of the baseline that are stable in the run.

(B) The minute before each onset against the baseline of its block. Pre-onset windows: the last 6 windows that end
    by start_ns, that is window_id k-6 .. k-1 with k = floor((start_ns - t0_ns) / 10 s), never the first window of
    the recording.
    Reference: the 00_baseline of the same block, its first 15 minutes without the first and the last window of
    the recording (window_id from first+1 to first+89). Quantities: callbacks per window per named node
    (cb_count); processor (cpu_pct_mean) and resident memory (rss_mb_mean) per process (pid); machine:
    global_cpu_pct and global_ram_avail_mb (median over the rows of a window). Ratio of means, empty cells left
    out. A node or process enters with values in >= 4 of the 6 windows and in >= half of the reference windows,
    and with a reference mean >= 10 callbacks per window (callbacks) or >= 1.0 (processor); memory always enters.

Usage: python scripts/recovery_after_saturation.py <unpacked deposit root> <output folder>
(see docs/analysis/recovery_after_saturation.md)
"""
import glob
import json
import math
import os
import sys

import numpy as np
import pandas as pd

WIN_S = 10
PRE_WINDOWS = 6
REF_WINDOWS = 89          # window_id first+1 .. first+89: the first 15 minutes minus the first window
MIN_PRE = 4
MIN_CB_REF = 10.0
MIN_CPU_REF = 1.0
FAR = {"cb": (0.5, 2.0), "cpu": (0.5, 2.0), "rss": (0.9, 1.1)}
RUN_FAR = (0.9, 1.1)
COLS = ["window_id", "node_name", "pid", "cb_count", "cpu_pct_mean", "rss_mb_mean", "global_cpu_pct",
        "global_ram_avail_mb"]


def session_dir(run_dir):
    s = sorted(glob.glob(os.path.join(run_dir, "traces", "session_*")))
    return s[-1] if s else None


def load(run_dir):
    s = session_dir(run_dir)
    if not s or not os.path.exists(os.path.join(s, "aggregated_000.csv")):
        return None, None
    df = pd.read_csv(os.path.join(s, "aggregated_000.csv"), usecols=COLS, low_memory=False)
    info = json.load(open(os.path.join(s, "session_info.json")))
    return df, info


def gate_state(df, first=PRE_WINDOWS):
    """Criterion 8 of the admission gate, as in the code."""
    win = sorted(df["window_id"].unique())[:first]
    d = df[df["window_id"].isin(win)]
    named = d[~d["node_name"].astype(str).str.startswith("unknown_")]
    per_win = named.groupby("window_id")["cb_count"].sum()
    cb = float(per_win.median()) if len(per_win) else 0.0
    share = named.groupby("node_name")["cb_count"].apply(lambda x: (x.fillna(0) > 0).mean())
    return cb, set(share[share >= 0.5].index)


def per_entity(d, key, col):
    """Value per (entity, window): callbacks summed over the rows of a node, process columns taken once per pid."""
    if key == "node_name":
        g = d.groupby([key, "window_id"])[col].sum(min_count=1)
    else:
        g = d.groupby([key, "window_id"])[col].first()
    return g.unstack("window_id")


def host_series(d, col):
    return d.groupby("window_id")[col].median()


def ratios(ref, pre, ref_n, kind):
    """Ratio of means per entity, with the entry rules. ref, pre: DataFrame entity x window."""
    out = []
    for ent in ref.index.intersection(pre.index):
        r = ref.loc[ent].dropna()
        p = pre.loc[ent].dropna()
        if len(p) < MIN_PRE or len(r) < 0.5 * ref_n:
            continue
        rm, pm = float(r.mean()), float(p.mean())
        if kind == "cb" and rm < MIN_CB_REF:
            continue
        if kind == "cpu" and rm < MIN_CPU_REF:
            continue
        if rm <= 0:
            continue
        out.append((ent, rm, pm, pm / rm))
    return out


def main(root, outdir):
    os.makedirs(outdir, exist_ok=True)
    runs = pd.read_csv(os.path.join(root, "runs.tsv"), sep="\t", dtype=str)
    blocks = pd.read_csv(os.path.join(root, "blocks.tsv"), sep="\t", dtype=str)
    folder = {(r.machine, r.block): r.folder for r in blocks.itertuples()}
    gate_rows, run_rows, ent_rows = [], [], []
    for (machine, block), grp in runs.groupby(["machine", "block"], sort=False):
        bdir = os.path.join(root, folder[(machine, block)])
        grp = grp.sort_values("run")
        base_dir = os.path.join(bdir, "00_baseline")
        bdf, binfo = load(base_dir)
        if bdf is None:
            print(f"{machine} {block}: no baseline aggregate", file=sys.stderr)
            continue
        role = grp["role"].iloc[0]
        # (A) gate recount
        cb_base, nodes_base = gate_state(bdf)
        # (B) reference
        w0 = int(bdf["window_id"].min())
        wl = int(bdf["window_id"].max())
        ref_w = [w for w in range(w0 + 1, w0 + REF_WINDOWS + 1) if w < wl]
        bref = bdf[bdf["window_id"].isin(ref_w)]
        bref_named = bref[~bref["node_name"].astype(str).str.startswith("unknown_")]
        ref_cb = per_entity(bref_named, "node_name", "cb_count")
        ref_cpu = per_entity(bref, "pid", "cpu_pct_mean")
        ref_rss = per_entity(bref, "pid", "rss_mb_mean")
        ref_host = {c: host_series(bref, c) for c in ("global_cpu_pct", "global_ram_avail_mb")}
        pid_names = bdf.groupby("pid")["node_name"].apply(lambda x: " ".join(sorted(set(map(str, x)))[:3]))
        types = dict(zip(grp["run"], grp["type"]))
        order = sorted(types)
        for run in order:
            if run == "00_baseline":
                continue
            row = grp[grp["run"] == run].iloc[0]
            rdir = os.path.join(bdir, run)
            df, info = load(rdir)
            idx = order.index(run)
            prev = order[idx - 1] if idx > 0 else None
            prev_type = types.get(prev, "")
            after_sat = prev_type.startswith("saturate")
            after_sat_any = any(types[o].startswith("saturate") for o in order[:idx])
            common = dict(machine=machine, block=block, role=role, run=run, type=row["type"],
                          kept=row["kept_by_analysis"], reason_not_kept=row.get("reason_not_kept", ""),
                          previous_run=prev, previous_type=prev_type, after_saturation=after_sat,
                          after_saturation_anywhere_before=after_sat_any)
            if df is None:
                gate_rows.append(dict(common, gate_note="no aggregate"))
                run_rows.append(dict(common, note="no aggregate"))
                continue
            cb_r, nodes_r = gate_state(df)
            share = len(nodes_r & nodes_base) / max(1, len(nodes_base))
            gate_rows.append(dict(common, gate_cb_base=cb_base, gate_cb_run=cb_r,
                                  gate_ratio=cb_r / cb_base if cb_base else math.nan,
                                  gate_nodes_base=len(nodes_base), gate_nodes_run=len(nodes_r & nodes_base),
                                  gate_node_share=share,
                                  gate_pass=(abs(cb_r - cb_base) <= 0.30 * cb_base and share >= 0.90)))
            alog = os.path.join(rdir, "anomaly_log.json")
            if not os.path.exists(alog):
                continue
            an = json.load(open(alog)).get("anomalies") or []
            if not an or an[0].get("start_ns") is None:
                run_rows.append(dict(common, note="no onset in anomaly_log.json"))
                continue
            start_ns = int(an[0]["start_ns"])
            t0 = int(info["t0_ns"])
            k = (start_ns - t0) // (WIN_S * 10**9)
            first_w = int(df["window_id"].min())
            pre_w = [w for w in range(k - PRE_WINDOWS, k) if w > first_w]
            pre = df[df["window_id"].isin(pre_w)]
            pre_named = pre[~pre["node_name"].astype(str).str.startswith("unknown_")]
            rec = dict(common, onset_s=(start_ns - t0) / 1e9, pre_windows=len(pre_w),
                       pre_first_window=min(pre_w) if pre_w else None, ref_windows=len(ref_w))
            for c in ("global_cpu_pct", "global_ram_avail_mb"):
                hp = host_series(pre, c)
                hr = ref_host[c]
                rec[f"host_{c}_ref"] = float(hr.mean()) if len(hr) else math.nan
                rec[f"host_{c}_pre"] = float(hp.mean()) if len(hp) else math.nan
                rec[f"host_{c}_ratio"] = rec[f"host_{c}_pre"] / rec[f"host_{c}_ref"] if len(hr) else math.nan
            for kind, ref, prem in (("cb", ref_cb, per_entity(pre_named, "node_name", "cb_count")),
                                    ("cpu", ref_cpu, per_entity(pre, "pid", "cpu_pct_mean")),
                                    ("rss", ref_rss, per_entity(pre, "pid", "rss_mb_mean"))):
                rs = ratios(ref, prem, len(ref_w), kind)
                lo, hi = FAR[kind]
                for ent, rm, pm, q in rs:
                    label = ent if kind == "cb" else pid_names.get(ent, "")
                    ent_rows.append(dict(machine=machine, block=block, role=role, run=run, type=row["type"],
                                         kept=row["kept_by_analysis"], after_saturation=after_sat,
                                         quantity=kind, entity=ent, label=label, ref_mean=rm, pre_mean=pm,
                                         ratio=q, far=(q < lo or q > hi)))
                if not rs:
                    rec[f"{kind}_n"] = 0
                    continue
                q = np.array([x[3] for x in rs])
                rec[f"{kind}_n"] = len(rs)
                rec[f"{kind}_total_ratio"] = sum(x[2] for x in rs) / sum(x[1] for x in rs)
                rec[f"{kind}_median"] = float(np.median(q))
                rec[f"{kind}_p05"] = float(np.percentile(q, 5))
                rec[f"{kind}_p95"] = float(np.percentile(q, 95))
                imin, imax = int(q.argmin()), int(q.argmax())
                lab = (lambda e: e if kind == "cb" else f"{e} ({pid_names.get(e, '')})")
                rec[f"{kind}_min"] = float(q[imin])
                rec[f"{kind}_min_entity"] = lab(rs[imin][0])
                rec[f"{kind}_max"] = float(q[imax])
                rec[f"{kind}_max_entity"] = lab(rs[imax][0])
                rec[f"{kind}_far"] = int(((q < lo) | (q > hi)).sum())
            tot = [rec.get(f"{k}_total_ratio") for k in ("cb", "cpu", "rss")]
            rec["run_far"] = any(t is not None and not (RUN_FAR[0] <= t <= RUN_FAR[1]) for t in tot)
            run_rows.append(rec)
        print(f"{machine} {block} done", file=sys.stderr, flush=True)
    pd.DataFrame(gate_rows).to_csv(os.path.join(outdir, "gate_recount.csv"), index=False)
    pd.DataFrame(run_rows).to_csv(os.path.join(outdir, "per_run.csv"), index=False)
    pd.DataFrame(ent_rows).to_csv(os.path.join(outdir, "per_node.csv"), index=False)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    main(sys.argv[1], sys.argv[2])
