"""The downstream steps of the launch once its cells are finished: the Slow Drift renumbering, then the meters and the
metrics of every dataset and protocol, the meter of the transfer lane and the transfer trace, without the selections.

The steps are the downstream cells of the plan (plan.build_cells: downstream|<ds>|meter|r0 and its metrics, one pair
per dataset and protocol, downstream|transfer|transfer_meter|r0, downstream|all|transfer_trace|r0), each run with the
command the plan writes for it and with the environment the executor gives a cell (plan.environment), in the order of
the plan and after its downstream dependencies; the meters may run side by side (--parallel). The two selections (P0
and P1) do not run by default: the selection is made on the tables that selection_checks.py checks and filters, and
--with-selections runs them too. The metrics steps only log the tables of the meter into MLflow: with MLflow off (the
default, MLFLOW_LAUNCH not 1) they are skipped. Each step moves its previous outputs aside (.attempt_<time>), as
plan.downstream does.

Why the step exists. The executor runs the same downstream cells as soon as the cells of a dataset are finished, but
the Slow Drift lanes write raw window_id (slow_drift_renumbering.py): with Slow Drift lanes in the plan those tables
are provisional. So this step renumbers the Slow Drift files of the output first, checks that none is left raw (the
same check the transfer meter needs), and only then runs the meters. A plan without Slow Drift lanes gives the same
tables as the executor.

If a step fails, only the steps that depend on it stay put; at the end the failed ones are listed with the --steps line
that redoes them and the exit is 1. A step that exits 0 counts as done only if its outputs are there. --steps id1,id2
runs only the named steps, in the order of the plan; a dependency that is not named must have its outputs already.
One row per step goes into <output>/downstream/<plan sha12>/downstream_steps.jsonl (start, end, rc, outcome and, for a
meter, the sha256 of its input_launch_meter.json); the log of every step into the same folder, under steps_log/.

Usage:
  python -m ros2_anomaly.orchestration.launch.downstream_steps [--output DIR] [--parallel N] [--steps ID,...]
                                                              [--with-selections] [--dry]
Exit: 0 every step asked for is done; 1 a step failed or stayed put; 2 refused before starting (plan touched after it
was written, a downstream cell of an unexpected form, a dependency without its outputs, Slow Drift files left raw).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from ros2_anomaly.orchestration.launch import plan as LP
from ros2_anomaly.orchestration.launch import slow_drift_renumbering as SDR

PHASES = ("meter", "metrics", "transfer_meter", "selection", "transfer_trace")
RECORD = "downstream_steps.jsonl"


def say(msg: str) -> None:
    print(f"{datetime.now():%d/%m %H:%M:%S} {msg}", flush=True)


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_plan(U: Path) -> tuple:
    """(plan, plan file). The sha256 the plan declares is the one of its core (plan.write_plan); it is computed again
    here: if it does not match, the commands are not those of the plan."""
    pf = Path(os.environ.get("LAUNCH_PLAN") or (U / "plans" / "active_plan.txt").read_text().strip())
    doc = json.loads(pf.read_text())
    core = dict(cells=[dict({k: c[k] for k in ("id", "command", "depends", "resource", "cwd")},
                            **({"depends_terminal": c["depends_terminal"]} if c.get("depends_terminal") else {}))
                       for c in doc["cells"]], **LP.core_meta(doc))
    sha = hashlib.sha256(json.dumps(core, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if sha != doc["sha256"]:
        raise SystemExit(f"REFUSED: {pf} declares the sha256 {doc['sha256'][:12]} but its core gives {sha[:12]}: the "
                         "plan was touched after it was written")
    return doc, pf


def outputs_of(V: Path, phase: str, ds: str, proto: str) -> list:
    """The files a step must leave (the names of plan.downstream); the first is the one the record follows."""
    name = ds + (f"__{proto}" if proto != "P0" else "")
    if phase == "meter":
        return [V / "meter" / name / f for f in ("input_launch_meter.json", "launch_meter_per_run.csv",
                                                 "launch_meter_per_judgement.csv")]
    if phase == "metrics":
        return [V / "metrics" / name / "metrics_mlflow_outcomes.csv"]
    if phase == "transfer_meter":
        return [V / "transfer" / f for f in ("transfer_per_run.csv", "transfer_per_judgement.csv", "input_transfer.json")]
    if phase == "selection":
        return [V / "selection" / ("proposed_selection.json" if proto == "P0" else f"proposed_selection_{proto}_alongside.json")]
    return [V / "selection" / "transfer_trace.json"]


def steps_of(doc: dict, U: Path, with_selections: bool = False) -> list:
    """The downstream cells of the plan, in its order. Every command must be «-m <plan module> downstream ...»: any
    other form stops the step. Only the dependencies on other downstream cells are kept: the others are the cells,
    finished by now."""
    V = U / "downstream" / doc["sha256"][:12]
    cells = [c for c in doc["cells"] if c["family"] == "downstream"]
    ids = {c["id"] for c in cells}
    out = []
    for c in cells:
        cmd = [str(x) for x in c["command"]]
        dep = [d for d in c["depends"] if d in ids]
        if cmd[:3] != ["-m", LP.PLAN_MODULE, "downstream"] or c["phase"] not in PHASES:
            raise SystemExit(f"REFUSED: unexpected downstream cell in the plan: {c['id']}, command {cmd[:4]}")
        proto = c.get("protocol", "P0")
        out.append(dict(id=c["id"], phase=c["phase"], dataset=c["dataset"], protocol=proto, cell=c, depends=dep,
                        outputs=outputs_of(V, c["phase"], c["dataset"], proto)))
    if not with_selections:
        out = [s for s in out if s["phase"] != "selection"]
    open_deps = sorted({d for s in out for d in s["depends"]} - {s["id"] for s in out})
    if open_deps:
        raise SystemExit(f"REFUSED: without the selections some dependencies are left open: {open_deps} "
                         "(--with-selections)")
    return out


def choose(steps: list, named: str | None) -> list:
    """--steps: the named steps only, in the order of the plan; a dependency not named must have its outputs."""
    if named is None:
        return steps
    ids = [x.strip() for x in named.split(",") if x.strip()]
    known = {s["id"]: s for s in steps}
    strange = [x for x in ids if x not in known] + sorted({x for x in ids if ids.count(x) > 1})
    if strange or not ids:
        raise SystemExit("REFUSED: --steps names unknown or repeated steps: " + ", ".join(strange) + ". The steps are:\n  "
                         + "\n  ".join(known))
    chosen = [s for s in steps if s["id"] in ids]
    for s in chosen:
        for d in s["depends"]:
            if d not in ids and not all(f.exists() for f in known[d]["outputs"]):
                raise SystemExit(f"REFUSED: {s['id']} depends on {d}, which is not named and has no outputs")
    return chosen


def append(rec: Path, row: dict) -> None:
    with open(rec, "a") as h:
        h.write(json.dumps(dict(row, when=LP.now()), default=str) + "\n")
        h.flush()
        os.fsync(h.fileno())


def run(a) -> int:
    U = Path(os.environ.get("LAUNCH_OUTPUT") or a.output)
    doc, pf = read_plan(U)
    steps = choose(steps_of(doc, U, a.with_selections), a.steps)
    V = U / "downstream" / doc["sha256"][:12]
    if not LP.mlflow_on():          # the metrics step only logs the meter tables into MLflow: nothing to do with it off
        skipped = [s["id"] for s in steps if s["phase"] == "metrics"]
        steps = [s for s in steps if s["phase"] != "metrics"]
        if skipped:
            say(f"MLflow off (MLFLOW_LAUNCH is not 1): the {len(skipped)} metrics steps are skipped")
    say(f"plan {doc['sha256'][:12]}: {len(steps)} downstream steps: " + ", ".join(s["id"] for s in steps))
    if a.dry:
        rc = SDR.run(U, a.datasets, check=True)
        say("dry run: nothing started" + ("" if rc == 0 else "; the Slow Drift files still have to be renumbered"))
        return 0
    if SDR.run(U, a.datasets) != 0 or SDR.run(U, a.datasets, check=True) != 0:
        say("REFUSED: Slow Drift files left raw or wrong (slow_drift_renumbering): no meter starts")
        return 2
    V.mkdir(parents=True, exist_ok=True)
    (V / "steps_log").mkdir(exist_ok=True)
    rec = V / RECORD
    wait = list(steps)
    live, done, failed = {}, {}, {}
    names = {s["id"] for s in steps}
    while wait or live:
        for i, (p, s, t0, h) in list(live.items()):
            rc = p.poll()
            if rc is None:
                continue
            h.close()
            del live[i]
            missing = [str(f) for f in s["outputs"] if not f.exists()]
            outcome = "done" if rc == 0 and not missing else "failed"
            row = dict(kind="end", id=i, rc=rc, outcome=outcome, seconds=round(time.time() - t0, 1), pid=p.pid,
                       missing=missing)
            if s["phase"] == "meter" and outcome == "done":
                row["input_sha256"] = sha256_file(s["outputs"][0])
            append(rec, row)
            (done if outcome == "done" else failed)[i] = rc
            say(f"{'DONE  ' if outcome == 'done' else 'FAILED'} {i} rc={rc}" + (f", missing {missing}" if missing else ""))
        blocked = [s for s in wait if any(d in failed for d in s["depends"])]
        for s in blocked:
            wait.remove(s)
            failed[s["id"]] = None
            append(rec, dict(kind="end", id=s["id"], rc=None, outcome="blocked",
                             reason=f"depends on {[d for d in s['depends'] if d in failed]}"))
            say(f"BLOCKED {s['id']}")
        ready = [s for s in wait if all(d in done or d not in names for d in s["depends"])]
        for s in ready:
            if len(live) >= a.parallel:
                break
            wait.remove(s)
            c = s["cell"]
            logf = V / "steps_log" / (s["id"].replace("|", "__") + ".log")
            h = open(logf, "a")
            cmd = [LP.PY] + [str(x) for x in c["command"]]
            h.write(f"# {LP.now()} {' '.join(cmd)}\n# cwd {c['cwd']}\n")
            h.flush()
            p = subprocess.Popen(cmd, cwd=c["cwd"], env=LP.environment(U, c, None, pf), stdout=h,
                                 stderr=subprocess.STDOUT, start_new_session=True)
            live[s["id"]] = (p, s, time.time(), h)
            append(rec, dict(kind="start", id=s["id"], pid=p.pid, command=cmd))
            say(f"STARTED {s['id']} pid={p.pid}")
        if wait and not live and not ready:
            for s in wait:
                failed[s["id"]] = None
                append(rec, dict(kind="end", id=s["id"], rc=None, outcome="not_started", reason="dependencies not done"))
            wait = []
        time.sleep(a.poll_s if live else 0)
    if failed:
        say(f"{len(failed)} steps not done: " + ", ".join(sorted(failed)))
        say("to redo them: --steps '" + ",".join(s["id"] for s in steps if s["id"] in failed) + "'")
        return 1
    say(f"all {len(done)} downstream steps done")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="The downstream steps of the launch: renumbering, meters, metrics, "
                                             "transfer meter and trace, without the selections")
    ap.add_argument("--output", default=os.environ.get("LAUNCH_OUTPUT") or str(LP.REAL_OUTPUT))
    ap.add_argument("--datasets", default=None, help="root of the launch datasets for the renumbering "
                                                     "(default: from the registry)")
    ap.add_argument("--parallel", type=int, default=5, help="steps side by side")
    ap.add_argument("--steps", default=None, help="only these steps (ids of the plan, comma separated)")
    ap.add_argument("--with-selections", action="store_true", dest="with_selections")
    ap.add_argument("--dry", action="store_true", help="list the steps and check the renumbering; start nothing")
    ap.add_argument("--poll-s", type=float, default=5.0, dest="poll_s")
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
