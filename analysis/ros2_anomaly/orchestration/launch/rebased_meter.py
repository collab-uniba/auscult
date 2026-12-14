"""The meter of the launch with the scores rebased after a regime change (the arm G2 of the launch), in four steps.

changes  The regime changes of the development recordings of the three machines (alarms/regime_change.py, with the
         reference of the launch: the first ceil(0.6 * n_pre_windows) windows of the __test), one row per recording:
         the window of the first change, the node, the count that moved, the ratio, and where the change falls.
meter    The meter of the launch (meter.py) with one point replaced in memory: for every run with a change at window c,
         on the rows of the run only (not on the baseline of the block), from window c + 36 on the window score becomes
         the score minus its median over the windows c + 6 to c + 35, and every node score (the matrix of the
         attribution) becomes itself minus its median over the same windows (a node with no finite value there is not
         moved). The Slow Drift files (info arm slow_drift) are not touched. Same arguments as meter.py.
run      The downstream listing of every dataset split into balanced pieces by number of files (the largest entries first,
         each to the lightest piece), one meter process per piece with the environment of the downstream meter cell of
         the dataset, at most --parallel at a time; then merge.
merge    The pieces of a dataset joined into one output of the meter, in the form the selection and its checks accept: the
         per-run and per-judgement tables one after the other (header once; a piece whose columns come in another
         order, because the meter puts the sat_* columns last when the first runs of a piece do not have them, is
         rewritten field by field in the order of the first piece, by column name, the text of the fields unchanged,
         and checked row by row), and input_launch_meter.json with the whole listing (file and sha256), the union of
         scores, runs outside the perimeter and saturations without near death, the outputs with the sha256 of the
         joined files, and under rebased the pieces with the sha256 of their inputs.

The checks and the selection of the arm are selection_checks.py on the joined tables of the five datasets.

Usage:
  python -m ros2_anomaly.orchestration.launch.rebased_meter changes --out changes.csv [--datasets ROOT]
  python -m ros2_anomaly.orchestration.launch.rebased_meter meter --changes changes.csv <arguments of meter.py>
  python -m ros2_anomaly.orchestration.launch.rebased_meter run --changes changes.csv --out DIR [--output LAUNCH]
                                                              [--datasets tiago,...] [--pieces 8] [--parallel 24]
  python -m ros2_anomaly.orchestration.launch.rebased_meter merge DIR/<dataset> <listing>
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

GUARD, NEW = 6, 30          # the new reference: windows c + GUARD .. c + GUARD + NEW - 1; rebased from c + GUARD + NEW on
SINGLE_MACHINES = ("tiago", "tiago_pro", "simulation")
CHANGE_COLUMNS = ("dataset", "session", "outcome", "run_type", "long_clean", "target", "windows", "reference_windows",
                  "start_window", "end_window", "change_window", "node", "count", "ratio", "where", "minutes_after_start")


def sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ changes
def changes(datasets_root, out, datasets=SINGLE_MACHINES) -> int:
    """The table of the regime changes of the development recordings (the __test sessions in the dataset folders)."""
    import pandas as pd                                         # noqa: PLC0415
    from ros2_anomaly.alarms import regime_change as RC         # noqa: PLC0415
    rows = []
    for ds in datasets:
        d = Path(datasets_root) / ds
        man = json.loads((d / "manifest.json").read_text())["runs"]
        for s in sorted(x for x in (d / "sessions").iterdir() if x.name.endswith("__test")):
            name = s.name[:-len("__test")]
            run = man.get(name)
            if run is None:
                rows.append(dict(dataset=ds, session=name, outcome="not in the manifest"))
                continue
            ref = RC.launch_reference_windows(int(run.get("n_pre_windows") or 0))
            rows.append(dict(dataset=ds, session=name, **RC.change_row(RC.read_counts(s), name, run, ref)))
    t = pd.DataFrame(rows, columns=[c for c in CHANGE_COLUMNS if any(c in r for r in rows)])
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(out, index=False)
    print(f"sessions read: {len(t)}, with a change: {int(t['change_window'].notna().sum())}")
    return 0


def read_changes(f) -> dict:
    """{session: window of the change} of the rows with a change."""
    out = {}
    for r in csv.DictReader(open(f)):
        if r.get("change_window") not in (None, "", "nan"):
            out[r["session"]] = int(float(r["change_window"]))
    return out


# ------------------------------------------------------------------ the meter with the rebased scores
def windows(d, run, c):
    """(rows of the new reference, rows to rebase) of a run, by position, or (None, None)."""
    m = (d["run"] == run) & ~np.char.endswith(d["role"].astype(str), "_baseline")
    if not m.any():
        return None, None
    idx = np.flatnonzero(m)
    w = d["window_id"][m].astype(int)
    ref = idx[(w >= c + GUARD) & (w < c + GUARD + NEW)]
    after = idx[w >= c + GUARD + NEW]
    return (ref, after) if len(ref) and len(after) else (None, None)


def install(table: dict) -> None:
    """Replace event_metrics.read and attribution.Cell.__init__ in memory, as the arm wants."""
    from ros2_anomaly.evaluation import attribution as ATT          # noqa: PLC0415
    from ros2_anomaly.evaluation import event_metrics as EM         # noqa: PLC0415
    _read = EM.read

    def read_rebased(f):
        d, info = _read(f)
        if str(info.get("arm")) == "slow_drift":
            return d, info
        s = d["score"].astype(float).copy()
        for run, c in table.items():
            ref, after = windows(d, run, c)
            if ref is None:
                continue
            med = np.nanmedian(s[ref])
            if np.isfinite(med):
                s[after] = s[after] - med
        d["score"] = s
        return d, info

    _init = ATT.Cell.__init__

    def init_rebased(self, *a, **k):
        _init(self, *a, **k)
        if self.M is None or str(self.info.get("arm")) == "slow_drift":
            return
        for run, c in table.items():
            ref, after = windows(self.d, run, c)
            if ref is None:
                continue
            med = np.nanmedian(self.M[ref], axis=0)
            self.M[after] = self.M[after] - np.where(np.isfinite(med), med, 0.0)

    EM.read = read_rebased
    ATT.Cell.__init__ = init_rebased


def meter(argv) -> int:
    if os.environ.get("MLFLOW_LAUNCH") == "1":
        raise SystemExit("REFUSED: the rebased meter is not logged into MLflow (unset MLFLOW_LAUNCH)")
    argv = list(argv)
    if "--changes" not in argv:
        raise SystemExit("REFUSED: --changes is needed")
    i = argv.index("--changes")
    table = read_changes(argv[i + 1])
    del argv[i:i + 2]
    install(table)
    from ros2_anomaly.orchestration.launch import meter as LM      # noqa: PLC0415
    return LM.main(argv)


# ------------------------------------------------------------------ pieces
def pieces(entries: list, n: int) -> list:
    """Balanced pieces by number of files: the largest entries first, each to the lightest piece (ties: the first)."""
    tot = [0] * n
    out = [[] for _ in range(n)]
    for v in sorted(entries, key=lambda x: -len(x["file"])):
        i = tot.index(min(tot))
        out[i].append(v)
        tot[i] += len(v["file"])
    return [p for p in out if p]


def merge(folder, ds, listing) -> dict:
    """The pieces part_0 ... part_N of <folder> joined into <folder>/joined (see the module docstring)."""
    folder = Path(folder)
    parts = sorted(folder.glob("part_*"), key=lambda p: int(p.name.rsplit("_", 1)[1]))
    if not parts:
        raise SystemExit(f"{folder}: no piece")
    out = folder / "joined"
    out.mkdir(exist_ok=False)
    rows, reordered = {}, {}
    for name in ("launch_meter_per_run.csv", "launch_meter_per_judgement.csv"):
        head, n = None, 0
        with open(out / name, "wb") as w:
            for p in parts:
                with open(p / name, "rb") as r:
                    h = r.readline()
                    if head is None:
                        head = h
                        w.write(h)
                        cols0 = next(csv.reader([h.decode()]))
                    elif h != head:
                        cols = next(csv.reader([h.decode()]))
                        if sorted(cols) != sorted(cols0) or len(set(cols)) != len(cols):
                            raise SystemExit(f"{p}/{name}: columns differ from the first piece")
                        pos = [cols.index(c) for c in cols0]
                        reordered.setdefault(name, []).append(str(p))
                        tw = io.TextIOWrapper(w, encoding="utf-8", newline="", write_through=True)
                        cw = csv.writer(tw, lineterminator="\n")
                        for fields in csv.reader(io.TextIOWrapper(r, encoding="utf-8", newline="")):
                            cw.writerow([fields[i] for i in pos])
                            n += 1
                        tw.detach()
                        continue
                    for row in r:
                        w.write(row)
                        n += 1
        rows[name] = n
    ins = [json.loads((p / "input_launch_meter.json").read_text()) for p in parts]
    doc = dict(ins[0])
    doc["list"] = {"file": str(listing), "sha256": sha256(listing)}
    for k in ("scores", "run_outside_perimeter", "saturations_without_near_death"):
        if isinstance(doc.get(k), dict):
            u = {}
            for d in ins:
                u.update(d.get(k) or {})
            doc[k] = u
        elif isinstance(doc.get(k), list):
            u = []
            for d in ins:
                u += [x for x in (d.get(k) or []) if x not in u]
            doc[k] = u
    doc["outputs"] = {n: sha256(out / n) for n in ("launch_meter_per_judgement.csv", "launch_meter_per_run.csv")}
    # the reordered pieces, checked in a stream: every row of a reordered piece must have, column by column by name,
    # the same text in the matching row of the joined file
    for name, ps in reordered.items():
        with open(out / name, newline="", encoding="utf-8") as fu:
            ru = csv.reader(fu)
            hu = next(ru)
            total = 0
            for p in parts:
                with open(p / name, newline="", encoding="utf-8") as fp:
                    rp = csv.reader(fp)
                    hp = next(rp)
                    pos = [hu.index(c) for c in hp]
                    for k, fields in enumerate(rp):
                        u = next(ru)
                        if str(p) in ps and any(u[pos[i]] != fields[i] for i in range(len(hp))):
                            raise SystemExit(f"{p}/{name}: row {k} differs after the reordering")
                        total += 1
            if next(ru, None) is not None or total != rows[name]:
                raise SystemExit(f"{name}: joined rows and rows of the pieces do not match")
    doc["rebased"] = dict(folder=str(folder), rows=rows, reordered=reordered,
                          pieces={str(p): sha256(p / "input_launch_meter.json") for p in parts})
    (out / "input_launch_meter.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False))
    print(f"{folder.name}: {len(parts)} pieces joined, rows {rows}")
    return doc


def run(a) -> int:
    """Every dataset: the downstream listing in pieces, the rebased meter per piece, the pieces joined."""
    from ros2_anomaly.orchestration.launch import plan as LP       # noqa: PLC0415
    U = Path(os.environ.get("LAUNCH_OUTPUT") or a.output)
    pf = Path(os.environ.get("LAUNCH_PLAN") or (U / "plans" / "active_plan.txt").read_text().strip())
    doc = json.loads(pf.read_text())
    V = U / "downstream" / doc["sha256"][:12]
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"REFUSED: {out} exists already")
    cells = {c["id"]: c for c in doc["cells"]}
    jobs = []
    for ds in a.datasets.split(","):
        listing = V / f"list_{ds}.json"
        meter_in = V / "meter" / ds / "input_launch_meter.json"
        if not meter_in.is_file() or json.loads(meter_in.read_text())["list"]["sha256"] != sha256(listing):
            raise SystemExit(f"REFUSED: {ds}: the downstream meter has not finished or its listing changed")
        cell = cells[f"downstream|{ds}|meter|r0"]
        for i, p in enumerate(pieces(json.loads(listing.read_text()), a.pieces)):
            jobs.append(dict(id=f"{ds}|{i}", dataset=ds, listing=listing, entries=p, cell=cell,
                             part=out / ds / f"part_{i}", piece_list=out / "lists" / f"{ds}_part_{i}.json"))
    (out / "lists").mkdir(parents=True)
    (out / "log").mkdir()
    for j in jobs:
        j["piece_list"].write_text(json.dumps(j["entries"], indent=1))
    (out / "provenance.json").write_text(json.dumps(dict(
        what="the meter with the scores rebased after a regime change", pieces=a.pieces, parallel=a.parallel,
        changes=dict(file=str(a.changes), sha256=sha256(a.changes)), plan_sha256=doc["sha256"],
        listings={ds: sha256(V / f"list_{ds}.json") for ds in a.datasets.split(",")}), indent=1))
    assignment = str(LP.assignment_file())
    wait, live, rc_of = list(jobs), {}, {}
    while wait or live:
        for i, (p, j, h) in list(live.items()):
            rc = p.poll()
            if rc is None:
                continue
            h.close()
            del live[i]
            rc_of[i] = rc
            print(f"{LP.now()} DONE {i} rc={rc} ({len(rc_of)}/{len(jobs)})", flush=True)
        while wait and len(live) < a.parallel:
            j = wait.pop(0)
            env = LP.environment(U, j["cell"], None, pf)
            env.update(MLFLOW_LAUNCH="0", OPENBLAS_NUM_THREADS="1")
            cmd = [LP.PY, "-m", "ros2_anomaly.orchestration.launch.rebased_meter", "meter", "--changes", str(a.changes),
                   "--assignment", assignment, "--list", str(j["piece_list"]), "--out", str(j["part"]),
                   "--dataset", j["dataset"], "--attribution"]
            h = open(out / "log" / (j["id"].replace("|", "__") + ".log"), "w")
            live[j["id"]] = (subprocess.Popen(cmd, cwd=j["cell"]["cwd"], env=env, stdout=h, stderr=subprocess.STDOUT), j, h)
        time.sleep(a.poll_s)
    bad = {i: rc for i, rc in rc_of.items() if rc != 0}
    if bad:
        print(f"pieces failed: {bad}")
        return 1
    for ds in a.datasets.split(","):
        merge(out / ds, ds, V / f"list_{ds}.json")
    return 0


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == "meter":
        return meter(argv[1:])
    if argv and argv[0] == "merge":
        merge(Path(argv[1]), Path(argv[1]).name, Path(argv[2]))
        return 0
    ap = argparse.ArgumentParser(description="The meter with the scores rebased after a regime change")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("changes")
    c.add_argument("--out", required=True)
    c.add_argument("--datasets", default=None, help="root of the launch datasets (default: from the registry)")
    r = sub.add_parser("run")
    r.add_argument("--changes", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--output", default=os.environ.get("LAUNCH_OUTPUT"))
    r.add_argument("--datasets", default="tiago,tiago_pro,simulation,two_robots,all_three")
    r.add_argument("--pieces", type=int, default=8)
    r.add_argument("--parallel", type=int, default=24)
    r.add_argument("--poll-s", type=float, default=20.0, dest="poll_s")
    a = ap.parse_args(argv)
    if a.cmd == "changes":
        root = a.datasets
        if root is None:
            from ros2_anomaly.orchestration.launch import perimeter as P    # noqa: PLC0415
            root = P.launch_root(P.read_registry())
        return changes(root, a.out)
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
