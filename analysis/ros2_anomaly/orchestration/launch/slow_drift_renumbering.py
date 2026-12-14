"""Renumbering of the window_id of the Slow Drift score files of the orchestrator lanes, before the meters read them.

The Slow Drift lanes of the orchestrator (orc_slow_drift, orc_sd_g2, orc_sd_deep_g2) and the Slow Drift models of the
transfer lane (transfer_sd) write the window_id of the CSV as it is (pipeline/evaluate_slow_drift.py), while the meter
and the attribution count the windows from the first window of the __test. This step brings every row to that count:
new = window_id - first_window_id of its run, read from manifest.json of the dataset. Only the window_id key changes;
the key renumbered is added, with the rule, the offset checked, the sha256 of the file before and the first_window_id
subtracted for every run. On the simulation every run starts at window 0 and only the key is added; on the robots the
first window_id is 1, 2 or 3, and without this step rows, catches and lead of the Slow Drift move by 10 to 30 seconds.
Every other writer of score files already counts from the first window of the __test.

The check before touching a file: for every run of the file, min(window_id) - first_window_id must equal the expected
offset (30: the first segment of a Slow Drift lane ends at window 30 counted from the first window of the __test). A
file with a run outside the manifest or with another offset is left as it is and the step exits with an error. A file
that already carries the key is checked again (window_id, offset and first_window_id of its runs) and left alone, so the
step can be run again after a lane cell is redone.

Which files. The score files of the "ok" rows of outcomes/launch_outcomes.jsonl of the Slow Drift waves under
<output>/orchestrator_waves (the rows the downstream listing reads, plan.listing); in the transfer lane under
<output>/transfer, for every cell.json of <model>/<s>_on_<t>/g<g>/<arm>/seed<x>/ of a Slow Drift model, judged_sd.npz
and calibration_sd.npz, and <model>/source_<s>/seed<x>/source_sd.npz (the files the transfer meter reads). The working
files of the lanes (sd_cell.npz and the files under sd/) are read by no downstream step and stay as they are. The
transfer lane is judged on the pool of the three machines, so its files take the manifest of all_three.

Every file is rewritten atomically (a new file next to it, read back and compared key by key, then os.replace) and a
row goes into <output>/renumbering/renumbered.jsonl with the sha256 before and after.

Usage:
  python -m ros2_anomaly.orchestration.launch.slow_drift_renumbering [--output DIR] [--datasets DIR] [--check]
--check changes nothing: exit 0 only if every Slow Drift file of the output already carries the key and passes the
check (the gate that downstream_steps runs before the meters).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

KEY = "renumbered"
RULE = "window_id - first_window_id of the run (manifest)"
EXPECTED_OFFSET = 30
WAVE_LANES = ("orc_slow_drift", "orc_sd_g2", "orc_sd_deep_g2")
DATASETS = ("simulation", "tiago", "tiago_pro", "two_robots", "all_three")
RE_WAVE = re.compile(r"^single_launch_(" + "|".join(WAVE_LANES) + r")_(" + "|".join(DATASETS) + r")(_P1)?$")
TRANSFER_ARMS = ("A0_cold", "A1_recalibration", "A3_fine_tuning")     # transfer.ARMS_RUN: never the folder sd
TRANSFER_DATASET = "all_three"
THINNED = "thinned"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def keys_and_info(path) -> tuple:
    """The keys and the info of an npz, without reading the scores."""
    with np.load(path, allow_pickle=False) as z:
        return set(z.files), (json.loads(str(z["info"])) if "info" in z.files else None)


def sd_models() -> tuple:
    from ros2_anomaly.orchestration.launch import transfer    # noqa: PLC0415
    return transfer.SD_MODELS


def must_be_renumbered(path, keys=None, info=None) -> bool:
    """True if `path` is a Slow Drift file that must carry the key: a score file whose info says arm slow_drift (only
    evaluate_slow_drift writes it, and the worker keeps it), or one of the three files without info of the transfer
    lane under a Slow Drift model. False for the working files (sd_cell.npz and those under sd/)."""
    p = Path(path)
    q = p.parts
    if p.name == "sd_cell.npz" or "sd" in q[-3:-1]:
        return False
    if p.name == "source_sd.npz":
        return len(q) >= 4 and q[-2].startswith("seed") and q[-3].startswith("source_") and q[-4] in sd_models()
    if p.name in ("judged_sd.npz", "calibration_sd.npz"):
        return (len(q) >= 6 and q[-2].startswith("seed") and q[-3] in TRANSFER_ARMS and q[-4].startswith("g")
                and "_on_" in q[-5] and q[-6] in sd_models())
    if keys is None or (info is None and "info" in keys):
        keys, info = keys_and_info(p)
    return isinstance(info, dict) and info.get("arm") == "slow_drift"


def still_raw(path, keys=None, info=None) -> bool:
    """True if the file must carry the key and does not: the gate before a meter."""
    if keys is None or info is None:
        keys, info = keys_and_info(path)
    return must_be_renumbered(path, keys, info) and KEY not in keys


def load(raw: bytes) -> dict:
    """Every key of an npz already read into memory, read-only."""
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    for x in data.values():
        x.flags.writeable = False
    return data


def first_difference(x: dict, y: dict, skip=()) -> str | None:
    """The first difference between two npz read into memory (same keys in the same order, then dtype, shape and
    bytes), or None. By bytes and not with np.array_equal: the node matrices are full of NaN."""
    if list(x) != list(y):
        return f"keys {list(x)} against {list(y)}"
    for k in x:
        if k not in skip and not (x[k].dtype == y[k].dtype and x[k].shape == y[k].shape
                                  and x[k].tobytes() == y[k].tobytes()):
            return f"key {k} differs"
    return None


def manifest_first_windows(dataset_dir) -> dict:
    """{run: first_window_id} from manifest.json of a dataset; every value must be an integer."""
    f = Path(dataset_dir) / "manifest.json"
    try:
        fw = {r: v["first_window_id"] for r, v in json.loads(f.read_bytes())["runs"].items()}
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        raise SystemExit(f"STOP: {f}: no runs, or a run without first_window_id ({type(e).__name__}: {e})") from None
    bad = [r for r, x in fw.items() if type(x) is not int]
    if bad:
        raise SystemExit(f"STOP: {f}: first_window_id not an integer for {len(bad)} runs, for example {bad[0]}")
    return fw


def bare_runs(data: dict) -> list:
    return [r.split("/")[0] for r in np.asarray(data["run"]).astype(str).tolist()]


def offsets(data: dict, fw: dict) -> tuple:
    """({run: min(window_id) - first_window_id}, runs outside the manifest) of the rows of a file."""
    w = np.asarray(data["window_id"])
    bare = np.array(bare_runs(data), dtype=str)
    names = sorted(set(bare.tolist()))
    missing = [r for r in names if r not in fw]
    return {r: int(w[bare == r].min()) - fw[r] for r in names if r in fw}, missing


def renumber(data: dict, fw: dict, offset: int = EXPECTED_OFFSET, mark: dict | None = None):
    """(new data, detail) or (None, reason). `data`: the keys of an npz already read. The check first: for every run of
    the file min(window_id) - first_window_id must be `offset`. Then the rule: new = old - first_window_id. `mark`:
    what the key renumbered carries in addition (the sha256 of the file before)."""
    if KEY in data:
        return None, "already renumbered"
    if THINNED in data:
        return None, "thinned: the whole file is needed (regenerate the cell), then run this step again"
    if "run" not in data or "window_id" not in data:
        return None, "without run or window_id"
    w = np.asarray(data["window_id"])
    if w.dtype.kind != "i" or w.ndim != 1 or np.asarray(data["run"]).shape != w.shape:
        return None, f"window_id {w.dtype} {w.shape} and run {np.asarray(data['run']).shape}: integers expected, one per row"
    off, missing = offsets(data, fw)
    if missing:
        return None, f"{len(missing)} runs outside the manifest, for example {missing[:3]}"
    wrong = {r: s for r, s in off.items() if s != offset}
    if wrong:
        return None, (f"unexpected offset (expected {offset}) in {len(wrong)} runs out of {len(off)}, for example "
                      f"{dict(list(wrong.items())[:3])}")
    bare = bare_runs(data)
    new = dict(data)
    new["window_id"] = (w - np.array([fw[r] for r in bare], dtype=w.dtype)).astype(w.dtype)
    new[KEY] = np.array(json.dumps(dict(rule=RULE, offset=offset, **(mark or {}),
                                        first_window_id={r: fw[r] for r in sorted(off)})))
    return new, dict(n_rows=int(len(w)), n_runs=len(off))


def check_renumbered(orig: dict, new: dict, fw: dict) -> str | None:
    """By another road: `new` must be `orig` with the key renumbered added and only window_id changed, row by row, by
    the first_window_id of its run."""
    d = first_difference({**orig, KEY: None}, new, skip=("window_id", KEY))
    if d:
        return d
    taken = np.asarray(orig["window_id"], np.int64) - np.asarray(new["window_id"], np.int64)
    if new["window_id"].dtype != orig["window_id"].dtype or taken.tolist() != [fw[r] for r in bare_runs(orig)]:
        return "window_id is not the previous one minus the first_window_id of the run"
    return None


def check_already(data: dict, fw: dict) -> str | None:
    """A file that carries the key: its rows must start at the offset counted from 0, and the first_window_id it says
    it subtracted must be those of the manifest."""
    try:
        said = json.loads(str(data[KEY]))
    except ValueError as e:
        return f"key {KEY} unreadable ({e})"
    off, missing = offsets(data, {r: 0 for r in bare_runs(data)})
    if missing or any(s != said.get("offset", EXPECTED_OFFSET) for s in off.values()):
        return f"renumbered rows do not start at the offset: {dict(list(off.items())[:3])}"
    wrong = {r: v for r, v in (said.get("first_window_id") or {}).items() if fw.get(r) != v}
    if set(said.get("first_window_id") or {}) != set(off) or wrong:
        return f"first_window_id of the key differ from the manifest, for example {dict(list(wrong.items())[:3])}"
    return None


# ------------------------------------------------------------------ which files
def wave_files(waves: Path) -> tuple:
    """([(file, dataset)], problems): one entry per score file of the "ok" rows of the Slow Drift waves whose dataset is
    the dataset of the wave, as plan.listing reads them. A file outside <wave>/outcomes/launch stops the step."""
    out, problems = [], []
    if not Path(waves).is_dir():
        return out, problems
    for w in sorted(os.listdir(waves)):
        m = RE_WAVE.match(w)
        if not m:
            continue
        ds = m.group(2)
        f = Path(waves) / w / "outcomes" / "launch_outcomes.jsonl"
        root = (Path(waves) / w / "outcomes" / "launch").resolve()
        if not f.is_file():
            problems.append(f"{f}: missing")
            continue
        for i, line in enumerate(f.read_text().splitlines(), 1):
            if not line.strip():
                continue
            r = json.loads(line)
            fp = r.get("score_file")
            names = [fp] if isinstance(fp, str) else list(fp or [])
            if r.get("outcome") != "ok" or not names or r.get("dataset") != ds:
                continue
            for x in names:
                p = Path(x).resolve()
                if not p.is_relative_to(root):
                    raise SystemExit(f"STOP: {x} ({f}, row {i}) is not under {root}")
                out.append((p, ds))
    return out, problems


def transfer_files(transfer: Path) -> tuple:
    """([(file, dataset)], problems) as the transfer meter reads them: the two files of every cell.json of the three
    arms and source_sd.npz, for the Slow Drift models only."""
    out, problems = [], []
    t = Path(transfer)
    if not t.is_dir():
        return out, problems

    def under(d: Path, pattern: str) -> list:
        return sorted(x.name for x in d.glob(pattern) if x.is_dir()) if d.is_dir() else []

    for mod in [m for m in sd_models() if (t / m).is_dir()]:
        for pair in under(t / mod, "*_on_*"):
            for g in under(t / mod / pair, "g*"):
                for arm in TRANSFER_ARMS:
                    d = t / mod / pair / g / arm
                    for seed in under(d, "seed*"):
                        if (d / seed / "cell.json").is_file():
                            out += [(d / seed / n, TRANSFER_DATASET) for n in ("judged_sd.npz", "calibration_sd.npz")]
                        else:
                            problems.append(f"{d / seed}: no cell.json (the transfer meter does not read it)")
        for s in under(t / mod, "source_*"):
            for seed in under(t / mod / s, "seed*"):
                f = t / mod / s / seed / "source_sd.npz"
                if f.is_file():
                    out.append((f, TRANSFER_DATASET))
                else:
                    problems.append(f"{f.parent}: no source_sd.npz")
    return out, problems


def dataset_folder(ds: str, datasets=None) -> Path:
    """The folder of a dataset: <datasets>/<ds> if a root is given, otherwise the folder the launch registry names."""
    if datasets:
        return Path(datasets) / ds
    from ros2_anomaly.orchestration.launch import perimeter as P    # noqa: PLC0415
    return Path(P.location(P.read_registry()["dataset"][ds]["folder"]))


# ------------------------------------------------------------------ the step
def rewrite(f: Path, fw: dict, offset: int) -> dict:
    """One file: renumbered next to itself, read back, compared, then replaced. Returns the row of the record."""
    raw = f.read_bytes()
    data = load(raw)
    if KEY in data:
        why = check_already(data, fw)
        return dict(file=str(f), outcome="already" if why is None else "wrong", reason=why,
                    sha256_after=sha256_bytes(raw))
    new, detail = renumber(data, fw, offset, dict(sha256_before=sha256_bytes(raw)))
    if new is None:
        return dict(file=str(f), outcome="left_raw", reason=detail, sha256_before=sha256_bytes(raw))
    tmp = f.with_name(f".{f.name}.renumbering_{os.getpid()}.npz")
    np.savez_compressed(tmp, **new)
    back = load(tmp.read_bytes())
    why = first_difference(new, back) or check_renumbered(data, back, fw)
    if why or f.read_bytes() != raw:
        tmp.unlink(missing_ok=True)
        return dict(file=str(f), outcome="wrong", reason=why or "the file changed while it was renumbered")
    os.replace(tmp, f)
    return dict(file=str(f), outcome="renumbered", sha256_before=sha256_bytes(raw),
                sha256_after=sha256_bytes(f.read_bytes()), **detail)


def files_of(output: Path) -> tuple:
    w, pw = wave_files(Path(output) / "orchestrator_waves")
    t, pt = transfer_files(Path(output) / "transfer")
    return w + t, pw + pt


def run(output, datasets=None, offset: int = EXPECTED_OFFSET, check: bool = False) -> int:
    """The step on the output of a launch. 0: every file renumbered (or already); 1: a file left raw or wrong; with
    check, 1 also if a file still has to be renumbered. The record goes into <output>/renumbering/renumbered.jsonl."""
    output = Path(output)
    files, problems = files_of(output)
    for p in problems:
        print(f"WARNING {p}", flush=True)
    fws, rows, counts = {}, [], {}
    for f, ds in files:
        if ds not in fws:
            fws[ds] = manifest_first_windows(dataset_folder(ds, datasets))
        keys, info = keys_and_info(f)
        if not must_be_renumbered(f, keys, info):
            row = dict(file=str(f), outcome="not_slow_drift")
        elif check:
            data = load(f.read_bytes())
            why = check_already(data, fws[ds]) if KEY in data else "still raw"
            row = dict(file=str(f), outcome="already" if why is None else "to_do", reason=why)
        else:
            row = rewrite(f, fws[ds], offset)
        row["dataset"] = ds
        counts[row["outcome"]] = counts.get(row["outcome"], 0) + 1
        rows.append(row)
    if not check and rows:
        d = output / "renumbering"
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "renumbered.jsonl", "a") as h:
            for r in rows:
                h.write(json.dumps(r, sort_keys=True) + "\n")
    bad = sum(n for k, n in counts.items() if k in ("left_raw", "wrong", "to_do"))
    print(f"Slow Drift renumbering{' (check)' if check else ''}: {len(rows)} files, {dict(sorted(counts.items()))}",
          flush=True)
    for r in rows:
        if r["outcome"] in ("left_raw", "wrong", "to_do"):
            print(f"  {r['outcome'].upper()} {r['file']}: {r.get('reason')}", flush=True)
    return 1 if bad else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Renumbering of the window_id of the Slow Drift files of the lanes")
    ap.add_argument("--output", default=os.environ.get("LAUNCH_OUTPUT"), help="output folder of the launch")
    ap.add_argument("--datasets", default=None, help="root of the launch datasets (default: from the registry)")
    ap.add_argument("--offset", type=int, default=EXPECTED_OFFSET)
    ap.add_argument("--check", action="store_true", help="change nothing: exit 0 only if every file is renumbered")
    a = ap.parse_args(argv)
    if not a.output:
        ap.error("--output (or LAUNCH_OUTPUT) is needed")
    return run(a.output, a.datasets, a.offset, a.check)


if __name__ == "__main__":
    sys.exit(main())
