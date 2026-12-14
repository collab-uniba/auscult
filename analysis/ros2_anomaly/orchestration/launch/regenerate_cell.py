#!/usr/bin/env python3
"""The retrieval of a cell (point 45, test E): from dataset, configuration, seed, code and saved weights it redoes the cell in a new folder and compares it with the original file. Never over the originals, never on the real archives.

Usage (with the environment of the launch, or that of the trial):
  python -m ros2_anomaly.orchestration.launch.regenerate_cell <cell id of the plan> --dest FOLDER [--output U] [--plan FILE] [--gpu 0|1]
  python -m ros2_anomaly.orchestration.launch.regenerate_cell <id of the lane|engine|...> --signature <signature of the inner cell> --dest FOLDER [--cache-fit]
Bench: the same command as the cell, BENCH_OUTPUT and BENCH_ROOT in the new folder. Network A and Network B: the saved weights are copied into the new root and the scoring of the pool (weights_p0) and the write phase are redone. Orchestrator: the worker with the cell saved in <wave>/cells/<signature>.json; --cache-fit reuses the saved fits of the Slow Drift, without retraining.
Comparison (comparison.json): column by column, identical byte for byte or else the largest difference; attribution: share of rows with the same first node, mean share of the first 5 in common. A thinned original is compared on score and first 5.
The strings of the info with the paths do not count: the content counts.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from ros2_anomaly import config
from ros2_anomaly.orchestration.launch import plan as LP
from ros2_anomaly.orchestration.launch import thinning


def compare_npz(orig: Path, new: Path) -> dict:
    o, n = np.load(orig, allow_pickle=False), np.load(new, allow_pickle=False)
    k_o, k_n = set(o.files) - {"info", "thinned"}, set(n.files) - {"info", "thinned"}
    out = dict(file=orig.name, identical=True, columns={}, thinned="thinned" in o.files)
    if "thinned" in o.files:
        k_o -= {"top5_idx", "vote_top5"}
        k_n -= {"node_score"}
        if "node_score" not in n.files:              # review, defect 4: the first 5 are really compared
            out.update(identical=False)
            out["columns"]["top5"] = "matrix not redone"
        else:
            i5, v5 = thinning.first_k(n["node_score"])
            if not np.array_equal(o["top5_idx"], i5) or o["vote_top5"].tobytes() != v5.tobytes():
                out["identical"] = False
                out["columns"]["top5"] = dict(different_indices=int((o["top5_idx"] != i5).sum()), out_of=int(i5.size))
    if k_o != k_n:
        out.update(identical=False, different_columns=sorted(k_o ^ k_n))
    for k in sorted(k_o & k_n):
        a, b = o[k], n[k]
        if a.shape != b.shape:
            out["identical"] = False
            out["columns"][k] = f"shape {a.shape} against {b.shape}"
        elif a.dtype == b.dtype and a.tobytes() == b.tobytes():
            continue
        elif a.dtype.kind in "fi":
            d = np.abs(a.astype(float) - b.astype(float))
            out["identical"] = False
            out["columns"][k] = dict(max=float(np.nanmax(d)) if np.isfinite(d).any() else None,
                                     different_rows=int(np.nansum(d > 0)), out_of=int(d.size))
        else:
            out["identical"] = False
            out["columns"][k] = "different"
    if "node_score" in n.files:
        i_n, _ = thinning.first_k(n["node_score"])
        if "thinned" in o.files:
            i_o = o["top5_idx"]
        elif "node_score" in o.files:
            i_o, _ = thinning.first_k(o["node_score"])
        else:
            i_o = None
        if i_o is not None and i_o.shape == i_n.shape and i_o.shape[1]:
            same = np.array_equal(o["nodes"], n["nodes"])
            out["attribution"] = dict(equal_nodes=bool(same),
                                       same_first_node=float(np.mean(i_o[:, 0] == i_n[:, 0])),
                                       first5_in_common=float(np.mean([len(set(x) & set(y)) / max(len(set(x)), 1)
                                                                       for x, y in zip(i_o, i_n)])))
    return out


def cell_environment(env, dest):
    env = dict(env, BENCH_ROOT=str(dest / "bench_cache"), LAUNCH_OUTPUT=str(dest), MLFLOW_LAUNCH="0",
               LAUNCH_REGENERATE="1")
    env.pop("MLFLOW_EXPERIMENT", None)
    return env


def regenerate_bench(c, U, pf, dest, gpu, a) -> tuple:
    env = cell_environment(LP.environment(U, c, gpu, pf), dest)
    env["CUDA_VISIBLE_DEVICES"] = "" if gpu is None else str(gpu)
    orig = LP.cell_dir(U, c) if c["output_npz"] else None
    out = dest / "npz"
    out.mkdir(parents=True, exist_ok=True)
    env["BENCH_OUTPUT"] = str(out)
    if c["family"] in LP.TL.TRANSFER_FAMILIES:        # the saved weights of the source, into the new folder
        orig, out = U / "transfer", dest / "transfer"
        env.update(TRANSFER_OUTPUT=str(out), TRANSFER_BENCH_SD=str(orig / "launch_sd_bench"))
        cmd = c["command"]
        model, source, seed = (cmd[cmd.index(k) + 1] for k in ("--model", "--source", "--seed"))
        if "source" not in c["phase"]:
            shutil.copytree(orig / model / f"source_{source}" / f"seed{seed}", out / model / f"source_{source}" / f"seed{seed}")
    if c["family"] == "a2":                        # A2 reads the caches of A1 and A3
        src = Path(os.environ["BENCH_ROOT"]) / "cache_measures_A"
        (dest / "bench_cache").mkdir(parents=True, exist_ok=True)
        os.symlink(src, dest / "bench_cache" / "cache_measures_A")
    if c["family"] in ("network_a", "network_b") and c["phase"] == "write":
        # the saved weights into the new root, in the folder named after P0 and the fold set
        root = Path(os.environ["BENCH_ROOT"])
        name = "network_a" if c["family"] == "network_a" else "network_b"
        tag = "__" + LP.fold_tag(c["fold"]) + "_"
        n = 0
        for d in root.glob(f"{name}__*{tag}*"):
            for pt in d.rglob("network_*.pt"):
                q = dest / "bench_cache" / pt.relative_to(root)
                q.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(pt, q)
                n += 1
        if not n:
            raise SystemExit(f"STOP: no saved weights {name}{tag} under {root}")
        seeds = LP.REPEATS[c["repetition"]]
        # the cell runs its bench program as a module (python -m <module> ...): the pool scoring runs the same module
        module = c["command"][1]
        tail = c["command"][c["command"].index("--dataset"):]
        for s in seeds:
            cmd = [LP.PY, "-m", module, "weights_p0", str(s)] + [x if x != str(seeds[0]) or tail[tail.index(x) - 1] != "--seed"
                                                              else str(s) for x in tail]
            r = subprocess.run(cmd, cwd=c["cwd"], env=env, capture_output=True, text=True)
            (dest / f"weights_p0_s{s}.log").write_text(r.stdout + r.stderr)
            if r.returncode:
                raise SystemExit(f"STOP: weights_p0 seed {s} rc {r.returncode}: {(r.stdout + r.stderr)[-400:]}")
    cmd = (["bash"] + c["command"]) if c["command"][0] == "-c" else [LP.PY] + c["command"]
    t0 = time.time()
    r = subprocess.run(cmd, cwd=c["cwd"], env=env, capture_output=True, text=True)
    (dest / "cell.log").write_text(r.stdout + r.stderr)
    return r.returncode, time.time() - t0, orig, out


def regenerate_inner(c, U, a, dest, gpu) -> tuple:
    pr = c.get("protocol", "P0")
    wave = LP.orchestrator_waves(U) / (f"single_launch_{c['family']}_{c['dataset']}" + (f"_{pr}" if pr != "P0" else ""))
    fc = wave / "cells" / f"{a.signature}.json"
    if not fc.is_file():
        raise SystemExit(f"STOP: {fc} missing")
    root = dest / "waves" / wave.name
    (root / "outcomes").mkdir(parents=True, exist_ok=True)
    if a.cache_fit:
        src = wave.parent / "cache_sd_trained"
        if src.is_dir():
            shutil.copytree(src, root.parent / "cache_sd_trained", dirs_exist_ok=True)
    env = dict(os.environ, MLFLOW_LAUNCH="0", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2",
               NUMEXPR_NUM_THREADS="2", VECLIB_MAXIMUM_THREADS="2", PYTHONUNBUFFERED="1", WAVES_ROOT=str(dest / "waves"),
               CUDA_VISIBLE_DEVICES="" if gpu is None else str(gpu))
    if pr != "P0":
        env["LAUNCH_PROTOCOL"] = pr
    cell = json.loads(fc.read_text())
    if cell.get("lane") == "gpu" and gpu is None:
        env["CUDA_VISIBLE_DEVICES"] = "0"
    t0 = time.time()
    # the worker runs as the scheduler runs it: a module of the package, from the root of the checkout
    r = subprocess.run([LP.PY, "-u", "-m", "ros2_anomaly.orchestration.worker", "--cell", str(fc), "--outcomes",
                        str(root / "outcomes" / "worker_r.jsonl"), "--heartbeat", str(root / "heartbeat.json"), "--tokens", "2",
                        "--signature", a.signature], cwd=str(config.REPO_ROOT), env=env,
                       capture_output=True, text=True)
    (dest / "cell.log").write_text(r.stdout + r.stderr)
    return r.returncode, time.time() - t0, wave / "outcomes" / "launch" / a.signature, root / "outcomes" / "launch" / a.signature


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Redo one cell of the launch in a new folder and compare it with the original.")
    ap.add_argument("id", help="id of the cell in the plan")
    ap.add_argument("--signature", dest="signature", help="signature of the inner cell of an orchestrator wave")
    ap.add_argument("--dest", required=True, help="new folder (must not exist)")
    ap.add_argument("--output", dest="output", default=os.environ.get("LAUNCH_OUTPUT"), help="output folder of the launch")
    ap.add_argument("--plan", dest="plan", help="plan file (default: the active plan of the output)")
    ap.add_argument("--gpu", type=int, default=None)
    ap.add_argument("--cache-fit", action="store_true", dest="cache_fit", help="reuse the saved fits of the Slow Drift")
    a = ap.parse_args(argv)
    U = Path(a.output)
    dest = Path(a.dest).resolve()
    dest.mkdir(parents=True, exist_ok=False)
    pf = Path(a.plan or (U / "plans" / "active_plan.txt").read_text().strip())
    plan = json.loads(pf.read_text())
    c = next((x for x in plan["cells"] if x["id"] == a.id), None)
    if c is None:
        raise SystemExit(f"STOP: cell {a.id} not in the plan {pf}")
    gpu = a.gpu if a.gpu is not None else (None if c["resource"] == "cpu" else (0 if c["resource"] == "gpu0" else 1))
    rc, dur, orig, new = (regenerate_inner(c, U, a, dest, gpu) if c["family"] in LP.ORCHESTRATOR
                          else regenerate_bench(c, U, pf, dest, gpu, a))
    outcome = dict(id=a.id, signature=a.signature, rc=rc, seconds=round(dur), original=str(orig), new=str(new), file=[])
    if rc == 0 and c["family"] in LP.TL.TRANSFER_FAMILIES:     # only what the cell redoes is compared
        for q in sorted(Path(new).rglob("*.npz")):
            outcome["file"].append(compare_npz(Path(orig) / q.relative_to(new), q))
    elif rc == 0 and orig is not None:
        for f in sorted(p for p in Path(orig).rglob("*.npz")):
            q = Path(new) / f.relative_to(orig)
            if not q.is_file():
                alt = sorted(Path(new).rglob(f.name))
                q = alt[0] if alt else None
            if q is None:
                outcome["file"].append(dict(file=f.name, identical=False, columns="not redone"))
            else:
                outcome["file"].append(compare_npz(f, q))
    outcome["identical"] = bool(outcome["file"]) and all(x.get("identical") for x in outcome["file"])
    (dest / "comparison.json").write_text(json.dumps(outcome, indent=1))
    print(json.dumps({k: v for k, v in outcome.items() if k != "file"}))
    return rc if rc else (0 if outcome["identical"] else 2)


if __name__ == "__main__":
    sys.exit(main())
