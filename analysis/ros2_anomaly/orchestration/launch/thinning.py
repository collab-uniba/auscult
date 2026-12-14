#!/usr/bin/env python3
"""Lazy thinning of the npz files of the cells (decision 3, point 45).

Once meter and metrics of a dataset and protocol are finished, the matrix `node_score` (rows x nodes) of an npz can be reduced to the first 5 nodes per window: `top5_idx` (indices into `nodes`), `vote_top5`. The summary score `score` and every other column stay byte for byte. The matrix is not thrown away because space is needed at random: only the pass below does it, only with the free GB below LAUNCH_THIN_BELOW_GB (400), from the finished datasets, the oldest first, until back above the threshold. After the selection on P0 nothing more is thinned: that decision is manual.

Conditions per dataset and protocol (checks()): meter and metrics FINISHED rc 0 in the state of the launch; tables of the meter present; every file that carries the matrix has attribution «node» and att_proc_K5 on all the per-run rows; every configuration of the listing is complete (same judgements as the fullest one) or has the error row that discards it. Otherwise nothing is touched and the reason goes into THINNED.jsonl (row «refusal»).

Safety per file: a .tmp is written alongside and read back, score and columns must be identical byte for byte and the first 5 identical to those recomputed from the matrix; then a row «start» in the registry (sha before, sha after), then os.replace, then a row «done». A kill at any point leaves the old file whole or the new one whole: reconcile() puts the registry back in order and removes the .tmp files. Never on sealed boots, pilot, failed cells, old attempts: only the files of the FINISHED cells of the plan are worked on, and every run of the file must be a development run.

The meter and every reader of the matrix stop on a thinned file with a clear error (the launch meter): never zeros.

The reasons written into the registry (the reasons of the «refusal» rows) are compared by refuse() with the rows already in the registry, so that a pass that comes back every ten minutes does not repeat a refusal.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from datetime import datetime
from pathlib import Path

import numpy as np

K = 5
REGISTRY = "THINNED.jsonl"
# who wrote a row of the registry (field chi): written into the rows, it stays as it was
WHO = f"thinning.py pid {os.getpid()} on {os.uname().nodename}"


DO_NOT_THIN = ("C5_tcn_", "C_tcn_")


def sha256_file(f) -> str:
    h = hashlib.sha256()
    with open(f, "rb") as x:
        for b in iter(lambda: x.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def first_k(M: np.ndarray, k: int = K) -> tuple:
    """(indices, votes) of the first k nodes per row, in vote order; on a tie the lowest index. NaN last (vote NaN, index -1: node absent from the run), so that a row with fewer than k live nodes does not invent nodes."""
    n, m = M.shape
    k = min(k, m)
    if k == 0:                                                 # the zero null: no node
        return np.zeros((n, 0), np.int32), np.zeros((n, 0), np.float32)
    A = np.where(np.isnan(M), -np.inf, M.astype(np.float64))
    o = np.argsort(-A, axis=1, kind="stable")[:, :k]
    v = np.take_along_axis(M, o, axis=1).astype(np.float32)
    o = np.where(np.isnan(v), -1, o).astype(np.int32)
    return o, v


def take_lock(f) -> bool:
    """One pass at a time. O_EXCL is atomic on NFS too. The lock of a dead process is taken back; an empty one (kill between open and write) only after a minute; the lock of another machine is not touched."""
    f = Path(f)
    body = json.dumps(dict(pid=os.getpid(), host=os.uname().nodename, data=datetime.now().isoformat(timespec="seconds")))
    for _ in range(2):
        try:
            fd = os.open(f, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            try:
                d = json.loads(f.read_text())
            except ValueError:
                d = {}
            except OSError:
                continue
            if not d:
                if time.time() - f.stat().st_mtime < 60:
                    return False
            elif d.get("host") != os.uname().nodename:
                return False
            else:
                try:
                    os.kill(int(d["pid"]), 0)
                    return False
                except ProcessLookupError:
                    pass
                except PermissionError:
                    return False
            f.unlink(missing_ok=True)
            continue
        os.write(fd, body.encode())
        os.fsync(fd)
        os.close(fd)
        return True
    return False


def is_thinned(f) -> bool:
    with np.load(f, allow_pickle=False) as z:
        return "thinned" in z.files


def thin_file(f, registry, who=WHO, after_check=None) -> dict | None:
    """One file. None if it does not carry the matrix or is already thinned. after_check: for the kill tests.

    The STOP messages below become, through refuse(), the reasons of a «refusal» row of the registry."""
    f = Path(f)
    with np.load(f, allow_pickle=False) as z:
        if "thinned" in z.files or "node_score" not in z.files or "nodes" not in z.files:
            return None
        data = {k: z[k] for k in z.files}
    M = data["node_score"]
    if M.ndim == 2 and M.shape[1] == 0:                  # zero columns: nothing to remove, the file stays as it is
        return None
    if M.ndim != 2 or len(M) != len(data["score"]) or M.shape[1] != len(data["nodes"]):
        raise SystemExit(f"STOP: {f}: matrix {M.shape} with {len(data['score'])} rows and {len(data['nodes'])} nodes")
    idx, votes = first_k(M)
    before, size_before = sha256_file(f), f.stat().st_size
    new = {k: v for k, v in data.items() if k != "node_score"}
    new.update(top5_idx=idx, vote_top5=votes, thinned=np.asarray(json.dumps(dict(
        sha256_before=before, size_before=size_before, when=datetime.now().isoformat(timespec="seconds"), chi=who,
        k=K, matrix_shape=list(M.shape)))))
    tmp = f.with_name(f"{f.name}.{os.getpid()}.thin_tmp")
    with open(tmp, "xb") as h:                           # never over the .tmp of another process
        np.savez_compressed(h, **new)
        h.flush()
        os.fsync(h.fileno())
    with np.load(tmp, allow_pickle=False) as z:          # the new file, read back, before touching the old one
        for k, v in data.items():
            if k != "node_score" and (z[k].dtype != v.dtype or z[k].tobytes() != v.tobytes()):
                tmp.unlink(missing_ok=True)
                raise SystemExit(f"STOP: {f}: the column {k} read back is not identical")
        i2, v2 = first_k(M)
        if not (np.array_equal(z["top5_idx"], i2) and z["vote_top5"].tobytes() == v2.tobytes()):
            tmp.unlink(missing_ok=True)
            raise SystemExit(f"STOP: {f}: the first {K} read back are not those of the matrix")
    after, size_after = sha256_file(tmp), tmp.stat().st_size
    if after_check:
        after_check("verified")
    row = dict(type="start", file=str(f), sha256_before=before, sha256_after=after, size_before=size_before,
               size_after=size_after, data=datetime.now().isoformat(timespec="seconds"), chi=who)
    write_row(registry, row)
    if after_check:
        after_check("start")
    os.replace(tmp, f)
    d = os.open(f.parent, os.O_RDONLY)
    os.fsync(d)
    os.close(d)
    if after_check:
        after_check("replaced")
    write_row(registry, dict(row, type="done", data=datetime.now().isoformat(timespec="seconds")))
    return row


def write_row(registry, row: dict) -> None:
    with open(registry, "ab+") as h:
        if h.seek(0, 2):                                 # a row truncated by a kill does not swallow the next row
            h.seek(-1, 2)
            if h.read(1) != b"\n":
                h.write(b"\n")
        h.write((json.dumps(row) + "\n").encode())
        h.flush()
        os.fsync(h.fileno())


def read_registry(registry) -> list:
    if not Path(registry).is_file():
        return []
    out = []
    for r in open(registry, errors="replace"):
        r = r.strip()
        if r:
            try:
                out.append(json.loads(r))
            except ValueError:                                 # a row truncated by a kill: counted, not used
                out.append(dict(type="truncate", raw=r[:200]))
    return out


def reconcile(registry, roots=()) -> dict:
    """After an interruption: every «start» without «done» is closed by looking at the file; the orphan .tmp files are removed. A file that is neither the before nor the after is an error that is reported (STOP), never touched."""
    rows = read_registry(registry)
    closed = {(r["file"], r["sha256_after"]) for r in rows if r.get("type") in ("done", "cancelled", "vanished")}
    still_open = [r for r in rows if r.get("type") == "start" and (r["file"], r["sha256_after"]) not in closed]
    count = dict(open=len(still_open), completed=0, cancelled=0, vanished=0, tmp_removed=0, truncated_rows=sum(
        r.get("type") == "truncate" for r in rows))
    for r in still_open:
        f = Path(r["file"])
        s = sha256_file(f) if f.is_file() else None
        if s is None:      # reported and closed: a cell redone with a new plan must not stop every pass
            write_row(registry, dict(r, type="vanished", data=datetime.now().isoformat(timespec="seconds"), chi=f"reconcile {WHO}"))
            count["vanished"] += 1
        elif s == r["sha256_after"]:
            write_row(registry, dict(r, type="done", data=datetime.now().isoformat(timespec="seconds"), chi=f"reconcile {WHO}"))
            count["completed"] += 1
        elif s == r["sha256_before"]:
            write_row(registry, dict(r, type="cancelled", data=datetime.now().isoformat(timespec="seconds"), chi=f"reconcile {WHO}"))
            count["cancelled"] += 1
        else:
            raise SystemExit(f"STOP: {f}: sha {s} is neither the before nor the after of the registry: not touched")
    for root in roots:
        for t in Path(root).rglob("*.thin_tmp"):
            t.unlink()
            count["tmp_removed"] += 1
    return count


def valid_shas(registry) -> dict:
    """{file: {valid shas}} from the registry: for the MLflow verification, a thinned file has a sha before and a sha after."""
    out = {}
    for r in read_registry(registry):
        if r.get("type") == "done":
            out[r["file"]] = dict(sha256_before=r["sha256_before"], sha256_after=r["sha256_after"])
    return out


# ------------------------------------------------------------------ dataset and protocol
def _outcomes(U) -> dict:
    out = {}
    f = Path(U) / "state" / "launch_outcomes.jsonl"
    if f.is_file():
        for r in open(f):
            r = json.loads(r)
            out.setdefault(r["id"], []).append(r)
    return out


def _sfx(pr):
    return "" if pr == "P0" else f"__{pr}"


def files_of(U, plan, ds, pr, LP) -> list:
    """The npz files of the FINISHED cells of dataset and protocol: folder of the bench cell, folder of the wave for the orchestrator (only the signatures with outcome ok); never the .tentativo_ ones, never other trees. LP is the launch plan module."""
    U = Path(U)
    found = []
    for c in plan["cells"]:
        if c["dataset"] != ds or c.get("protocol", "P0") != pr or not c["output_npz"]:
            continue
        if c["family"] in LP.ORCHESTRATOR:
            wave = LP.orchestrator_waves(U) / (f"single_launch_{c['family']}_{ds}" + (f"_{pr}" if pr != "P0" else ""))
            ok = set()
            for g in (wave / "outcomes").glob("worker_*.jsonl"):
                for r in open(g):
                    r = json.loads(r)
                    if r.get("outcome") == "ok" and r.get("signature"):
                        ok.add(r["signature"])
            for sig in ok:
                d = wave / "outcomes" / "launch" / sig
                if d.is_dir():
                    found += [p for p in d.rglob("*.npz") if ".attempt_" not in str(p)]
        else:
            d = LP.cell_dir(U, c)
            if d.is_dir():
                found += [p for p in d.glob("*.npz")]
    return sorted(set(found))


def checks(U, V, plan, ds, pr, LP) -> list:
    """The reasons NOT to thin dataset and protocol; an empty list: it can be done. The reasons go into the registry and stay as they were written."""
    import pandas as pd                                        # noqa: PLC0415
    no = []
    es = _outcomes(U)
    sf = f"|{pr}" if pr != "P0" else ""
    for phase in ("meter", "metrics"):
        i = f"downstream|{ds}|{phase}|r0{sf}"
        last = (es.get(i) or [{}])[-1]
        if last.get("outcome") != "FINISHED" or last.get("rc") != 0 or last.get("plan_sha256") != plan["sha256"]:
            no.append(f"{i} not FINISHED rc 0 in this plan ({last.get('outcome')}, rc {last.get('rc')})")
    d = Path(V) / "meter" / f"{ds}{_sfx(pr)}"
    fe = Path(V) / f"list_{ds}{_sfx(pr)}.json"
    fr, fg = d / "launch_meter_per_run.csv", d / "launch_meter_per_judgement.csv"
    if not (fr.is_file() and fg.is_file() and fe.is_file()):
        return no + [f"tables of the meter or listing missing in {d}"]
    el = json.loads(fe.read_text())
    from ros2_anomaly.orchestration.launch.meter import read_table      # noqa: PLC0415
    g = read_table(fg, low_memory=False, usecols=lambda c: c in ("configuration", "error", "repetition", "rule"))
    r = read_table(fr, low_memory=False, usecols=lambda c: c in ("configuration", "repetition", "attribution", "att_proc_K5",
                                                                  "judgement_file"))
    if not {"attribution", "att_proc_K5"} <= set(r.columns):
        return no + ["attribution columns missing from launch_meter_per_run.csv"]
    # complete: for every rule the configuration uses, the judgements of the fullest one (the Slow Drift has the G rule only)
    counts = g.groupby(["configuration", "repetition", "rule"]).size()
    full = counts.groupby(level="rule").max().to_dict()
    errors = set(map(tuple, g.loc[g.error.notna(), ["configuration", "repetition"]].values.tolist()))
    seen = set(counts.index.droplevel("rule"))
    short = {(c, r) for (c, r, reg), n in counts.items() if n != full[reg]}
    for v in el:
        k = (v["configuration"], v["repetition"])
        if k not in seen:
            no.append(f"{k}: in the listing and not in the meter")
        elif k in short and k not in errors:
            no.append(f"{k}: judgements missing, and no error row that discards it")
        has_matrix = False
        for f in v["file"]:
            with np.load(f, allow_pickle=False) as z:
                if ("node_score" in z.files and z["node_score"].size
                        and float(np.ptp(np.nan_to_num(z["node_score"]))) > 0):
                    has_matrix = True        # a constant matrix (the zero null) does not attribute by construction
                    break
        rr = r[(r.configuration == k[0]) & (r.repetition == k[1])]
        if has_matrix and k not in errors:
            bad = int(((rr.attribution.astype(str) != "node") | rr.att_proc_K5.isna()).sum())
            if not len(rr):
                no.append(f"{k}: the file carries the matrix and the meter has no rows per run")
            elif bad:
                no.append(f"{k}: {bad} rows per run without attribution out of {len(rr)}, and the file carries the matrix")
    return no


def selection_finished(U, plan) -> bool:
    return any(r.get("outcome") == "FINISHED" and r.get("plan_sha256") == plan["sha256"]
               for r in _outcomes(U).get("downstream|all|selection|r0", []))


def refuse(registry, already, **fields) -> None:
    """One row per reason: the pass comes back every ten minutes."""
    k = json.dumps(fields, sort_keys=True, default=str)
    if k not in already:
        already.add(k)
        write_row(registry, dict(fields, type="refusal", data=datetime.now().isoformat(timespec="seconds"), chi=WHO))


def thinning_pass(U, plan_file, threshold_gb=None, LP=None, disk=shutil.disk_usage, stop_after=None) -> dict:
    """One pass at a time: the lock lives in state/ and covers reconcile(), which removes the .tmp files. LP is the launch plan module."""
    lock = Path(U) / "state" / "thin.lock"
    if not take_lock(lock):
        return dict(stop=f"another pass holds the lock {lock}", done=0, freed_gb=0.0)
    try:
        return _thinning_pass(U, plan_file, threshold_gb, LP, disk, stop_after)
    finally:
        lock.unlink(missing_ok=True)


def _thinning_pass(U, plan_file, threshold_gb, LP, disk, stop_after) -> dict:
    """The finished datasets and protocols, the oldest first, until back above the threshold."""
    U = Path(U)
    plan = json.loads(Path(plan_file).read_text())
    V = U / "downstream" / plan["sha256"][:12]
    reg = U / "state" / REGISTRY
    threshold = float(os.environ.get("LAUNCH_THIN_BELOW_GB", 400) if threshold_gb is None else threshold_gb)
    es = _outcomes(U)
    state = dict(reconcile=reconcile(reg, [U / "npz", U / "orchestrator_waves"]), done=0, freed_gb=0.0)
    if selection_finished(U, plan):
        state["stop"] = "selection on P0 finished: no automatic deletion, the decision is manual"
        return state
    free = lambda: disk(U).free / 2**30                      # noqa: E731
    if free() >= threshold:
        state["stop"] = f"{free():.0f} GB free, threshold {threshold:.0f}: nothing to do"
        return state
    already = {json.dumps({k: v for k, v in r.items() if k not in ("type", "data", "chi")}, sort_keys=True, default=str)
               for r in read_registry(reg) if r.get("type") == "refusal"}
    finished = []
    for i, rr in es.items():
        p = i.split("|")
        if p[0] != "downstream" or p[2] != "metrics":
            continue
        ds, pr = p[1], "P1" if i.endswith("|P1") else "P0"
        if rr[-1].get("outcome") == "FINISHED":
            finished.append((rr[-1]["end"], ds, pr))
        else:                                                  # never skip silently: it is the disk that fills up
            refuse(reg, already, dataset=ds, protocol=pr, reasons=[f"{i}: {rr[-1].get('outcome')} rc {rr[-1].get('rc')}"], n_reasons=1)
            state.setdefault("refusals", []).append(f"{ds} {pr}: metrics {rr[-1].get('outcome')}")
    for _, ds, pr in sorted(finished):
        if selection_finished(U, plan):
            state["stop"] = "selection on P0 finished during the pass: stopping here"
            return state
        try:
            no = checks(U, V, plan, ds, pr, LP)
            dev_runs = _development_runs(ds, plan, LP) if not no else set()
            files = files_of(U, plan, ds, pr, LP) if not no else []
        except (Exception, SystemExit) as e:                   # noqa: BLE001
            no = [f"checks failed: {type(e).__name__}: {e}"[:300]]
        if no:
            refuse(reg, already, dataset=ds, protocol=pr, reasons=no[:20], n_reasons=len(no))
            state.setdefault("refusals", []).append(f"{ds} {pr}: {no[0]}")
            continue
        for f in files:
            if f.name.startswith(DO_NOT_THIN):      # Regenerated, they do not come back identical byte for byte; kept whole
                continue
            if free() >= threshold:
                state["stop"] = "back above the threshold"
                return state
            try:
                with np.load(f, allow_pickle=False) as z:
                    if "run" in z.files and not set(z["run"].astype(str)) <= dev_runs:
                        refuse(reg, already, file=str(f), reasons=["run outside the development set in the file"])
                        continue
                r = thin_file(f, reg, after_check=stop_after)
            except (Exception, SystemExit) as e:               # noqa: BLE001
                refuse(reg, already, file=str(f), reasons=[f"{type(e).__name__}: {e}"[:300]])
                state.setdefault("refusals", []).append(f"{f.name}: {type(e).__name__}")
                continue
            if r:
                state["done"] += 1
                state["freed_gb"] += (r["size_before"] - r["size_after"]) / 2**30
    state["stop"] = "nothing else to thin"
    return state


def _development_runs(ds, plan, LP) -> set:
    from ros2_anomaly.orchestration import protocol as core                 # noqa: PLC0415
    from ros2_anomaly.orchestration.launch import perimeter as P            # noqa: PLC0415
    c = P.location(P.read_registry()["dataset"][ds]["folder"])
    from ros2_anomaly.orchestration.launch import p1_reference as R1        # noqa: PLC0415
    # the development baselines are in the files of the Slow Drift (role pool_base) and of P0: never a sealed boot
    return set(core.launch_development(c, LP.assignment_file())["run"]) | set(R1.table(c, LP.assignment_file())["boot_of"])
