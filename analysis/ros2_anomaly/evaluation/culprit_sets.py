"""The culprit set of every development fault run, from the telemetry of the run.

The target of the fault is the node named in the telemetry; for a broken link whose target is a probe, its companions
too (the same name, or the name followed by an underscore). The culprit process is the set of the nodes that, in the
same window, have the pid of one of those names. A shadow run has no culprit in the graph. Whether the target is a node
of the stack is read from the name of the run, which ends with stack_node: the telemetry does not say it.
"""
from __future__ import annotations

import json
from typing import Callable

import pandas as pd

SHADOW_SUFFIX = "_shadow"
STACK_NODE_SUFFIX = "stack_node"
BROKEN_LINK = "corr_broken_link"
NOT_IN_CACHE = "telemetry not in the cache"


def culprit_set(run: str, run_type: str, target: str, telemetry: pd.DataFrame) -> dict:
    """The culprit set of one fault run: telemetry has window_id, node_name and pid."""
    d = telemetry[["window_id", "node_name", "pid"]]
    b = "/" + str(target).lstrip("/")
    stack_node = run.endswith(STACK_NODE_SUFFIX)
    present = set(d["node_name"].astype(str).unique())
    if run_type == BROKEN_LINK and not stack_node:
        names = {n for n in present if n == b or n.startswith(b + "_")} | {b}
    else:
        names = {b}
    keys = d.loc[d["node_name"].astype(str).isin(names), ["window_id", "pid"]].dropna().drop_duplicates()
    same = d.merge(keys, on=["window_id", "pid"])
    process = set(same["node_name"].astype(str)) | names
    return dict(run_type=run_type, outside_the_graph=False, target=b, stack_node=stack_node, names=sorted(names), process=sorted(process),
                present=b in present, n_telemetry_nodes=len(present), first_window=int(d["window_id"].min()), last_window=int(d["window_id"].max()))


def culprit_sets(meta: dict, targets: dict, telemetry: Callable[[str], pd.DataFrame | None]) -> dict:
    """run -> culprit set, for every fault run of meta (run -> run_type, long_clean), in the order of the run names.
    targets: run -> target node; telemetry(run): the telemetry of the run, or None when it is not there."""
    out = {}
    for run in sorted(meta):
        m = meta[run]
        if m["long_clean"]:
            continue
        if m["run_type"].endswith(SHADOW_SUFFIX):
            out[run] = dict(run_type=m["run_type"], outside_the_graph=True)
            continue
        d = telemetry(run)
        if d is None:
            out[run] = dict(run_type=m["run_type"], error=NOT_IN_CACHE)
            continue
        out[run] = culprit_set(run, m["run_type"], targets[run], d)
    return out


def write(sets: dict, path) -> None:
    with open(path, "w") as f:
        json.dump(sets, f, indent=1, ensure_ascii=False)
