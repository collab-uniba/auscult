#!/usr/bin/env python3
"""Five folds per machine for the final launch (the written rule of the launch).

The rule, to the letter: for every machine `random.Random(42)`, development boots sorted by number and split into
strata (Step only, with Broken Correlation, Slow Drift that is creep or saturation, long clean recording), every
stratum shuffled and dealt round robin over the 5 folds. Pool of several machines: fold k is the union of the folds
k of the machines. The assignment is written with its fingerprint (sha256) before any training and is not
rewritten.

The perimeter file (assumed format, the whole reading is in `read_perimeter`, to be adapted there only):
  {"machines": {"simulation": {"development": [{"block": 120, "boot": "...", "stratum": "step"}, ...],
                               "sealed": [128, 129], "division_test": [123, 164], "reserved": [],
                               "pilot": [222], "mai": []}, ...},
   "sealed": [...], ...,                      (optional also at the top, valid for all machines)
   "pool": {"two_robots": ["tiago", "tiago_pro"], "all_three": ["simulation", "tiago", "tiago_pro"]}}   (optional)
The entries of the five forbidden lists may be block numbers or dictionaries with "block" and/or "boot". It
refuses if a development boot (by block or by name) is in a forbidden list of ANY machine, and as a safety belt if
its block is among the sealed ones of attribution.py and sealed.json.

CHOICE 1 (order of the strata): step, bc, slow_drift, long_clean, the order in which the rule lists them.
CHOICE 2 (continuous round): the round does NOT restart from zero at every stratum, it continues from the fold where
  the previous stratum stopped (as protocol.stratified_folds, which documents why): so every stratum stays balanced
  within one AND the total per fold stays balanced within one.
CHOICE 3 (unit): the unit is the boot. If several development entries have the same boot they are in the same fold;
  number = the minimum block; stratum = the first by priority long_clean > slow_drift > bc > step (a boot with a
  Broken Correlation is not «Step only»).
CHOICE 4 (shuffling): a single new `random.Random(42)` per machine, used stratum after stratum in the order of
  choice 1, `shuffle` on the list sorted by (number, name).
CHOICE 5 (fingerprint): sha256 of the canonical JSON (sorted keys, compact separators) without the fields `created`
  and `content_sha256`, written inside the file; next to it a `<file>.sha256` in the sha256sum format of the bytes
  of the file. The same assignment gives the same fingerprint on any day.
CHOICE 6: a machine with fewer boots than folds is refused (an empty fold judges nothing).
The five forbidden lists (by block and by boot, union of all the machines) enter
  the document, under the fingerprint, so that the meter receives them with the assignment; a string of digits
  only is the name of a boot, never a block; the write is exclusive and atomic (temporary file and os.link), and
  the .sha256 is recreated if missing.
After the dress rehearsal: the assignment carries `perimeter_sha256`, the sha256 of the bytes of the
  real perimeter (perimeter.sha256(), the same as in the registry), copied from the input that
  `perimeter.py fold --out FILE` writes; from the command line an input without perimeter_sha256, or with one
  different from the perimeter in use, or with a content different from the conversion of the perimeter in use, is
  refused (verify_input). `perimetro.sha256` inside «perimetro» stays the sha256 of the converted dictionary.

Usage (the normal way is `perimeter.py fold --out launch_fold_registry.json`, which writes the input and calls this):
  python -m ros2_anomaly.orchestration.launch.fold_assignment --perimeter ingresso.json --out launch_fold_registry.json
"""
import argparse
import hashlib
import json
import os
import random
import tempfile
import sys
from datetime import datetime, timezone
from pathlib import Path

from ros2_anomaly.config import RUNS_DIR

SEED = 42
K = 5
STRATA = ("step", "broken_correlation", "slow_drift", "long_clean")
STRATUM_PRIORITY = ("long_clean", "slow_drift", "broken_correlation", "step")
FORBIDDEN = ("sealed", "division_test", "reserved", "pilot", "mai")
SCHEMA = "launch_fold_assignment/1"


# ---------------------------------------------------------------- reading the perimeter (to be adapted here)
def _forbidden_entry(v):
    """(block or None, boot or None). Explicit fields: an integer is a block, a string is ALWAYS the name of a boot
    (even if made of digits only), a dictionary uses "block" and "boot"."""
    if isinstance(v, dict):
        b = v.get("block")
        return (int(b) if b is not None else None), (str(v["boot"]) if v.get("boot") else None)
    if isinstance(v, bool):
        raise SystemExit(f"perimeter: forbidden entry {v!r} not valid")
    if isinstance(v, int):
        return v, None
    return None, str(v)


def read_perimeter(data):
    """From the JSON of the perimeter to {"machines": {m: [development entries]}, "forbidden": {cat: {"blocks": {b: m},
    "boots": {a: m}}}, "pool": {name: [m...]}}. The whole format of the file is in this function."""
    if "machines" not in data or not isinstance(data["machines"], dict):
        raise SystemExit("perimeter: the key «machines» is missing")
    forbidden = {c: {"blocks": {}, "boots": {}} for c in FORBIDDEN}

    def add(cat, entries, where):
        for v in entries or []:
            b, a = _forbidden_entry(v)
            if b is not None:
                forbidden[cat]["blocks"][b] = where
            if a is not None:
                forbidden[cat]["boots"][a] = where

    for cat in FORBIDDEN:
        add(cat, data.get(cat), "*")
    from ros2_anomaly.orchestration.launch.perimeter import machine_key  # noqa: PLC0415
    machines = {}
    for m, md in sorted(data["machines"].items(), key=lambda kv: machine_key(kv[0])):
        for cat in FORBIDDEN:
            add(cat, md.get(cat), m)
        entries = []
        for v in md.get("development") or []:
            if "block" not in v or "boot" not in v or "stratum" not in v:
                raise SystemExit(f"perimeter, {m}: development entry without block, boot or stratum: {v}")
            if v["stratum"] not in STRATA:
                raise SystemExit(f"perimeter, {m}: stratum {v['stratum']!r} not in {STRATA}")
            entries.append({"block": int(v["block"]), "boot": str(v["boot"]), "stratum": v["stratum"]})
        machines[m] = entries
    pool = {str(k): [str(x) for x in v] for k, v in (data.get("pool") or {}).items()}
    for name, ms in pool.items():
        unknown = set(ms) - set(machines)
        if unknown:
            raise SystemExit(f"perimeter: the pool {name} names unknown machines {sorted(unknown)}")
    return {"machines": machines, "forbidden": forbidden, "pool": pool}


# ---------------------------------------------------------------- checks
def safety_belt_sealed():
    """Sealed, split-test, reserved and pilot blocks that the code already knows. The pilot list is the one of
    attribution.PILOT_BLOCKS, a single one for the two modules."""
    from ros2_anomaly.evaluation import attribution  # noqa: PLC0415  (only the constant and the file, no CSV)
    out = set(attribution.SEALED_BLOCKS) | set(attribution.PILOT_BLOCKS)
    f = RUNS_DIR / "sealed.json"
    if f.exists():
        for c in json.loads(f.read_text())["configurations"].values():
            out |= {int(str(b).replace("block", "")) for b in c["blocks"]}
    return out


def check(per, safety_belt=None):
    """Raises SystemExit if a development boot is forbidden, duplicated across machines, or if the perimeter is not
    enough for K folds."""
    safety_belt = safety_belt_sealed() if safety_belt is None else set(safety_belt)
    errors, seen = [], {}
    for m, entries in per["machines"].items():
        for v in entries:
            for cat, ins in per["forbidden"].items():
                if v["block"] in ins["blocks"]:
                    errors.append(f"{m}: development block {v['block']} is among «{cat}» "
                                  f"(list of {ins['blocks'][v['block']]})")
                if v["boot"] in ins["boots"]:
                    errors.append(f"{m}: development boot {v['boot']} is among «{cat}»")
            if v["block"] in safety_belt:
                errors.append(f"{m}: block {v['block']} is sealed for attribution.py or sealed.json")
            other = seen.setdefault(v["boot"], m)
            if other != m:
                errors.append(f"boot {v['boot']} on two machines: {other} and {m}")
    if errors:
        raise SystemExit("perimeter refused:\n  " + "\n  ".join(errors))


# ---------------------------------------------------------------- the rule
def boots_of(entries):
    """Groups the entries by boot (CHOICE 3): {boot: {"number", "blocks", "stratum"}}."""
    boot = {}
    for v in entries:
        a = boot.setdefault(v["boot"], {"blocks": [], "strata": set()})
        a["blocks"].append(v["block"])
        a["strata"].add(v["stratum"])
    for a in boot.values():
        a["blocks"] = sorted(set(a["blocks"]))
        a["number"] = a["blocks"][0]
        strata = a.pop("strata")
        a["stratum"] = next(s for s in STRATUM_PRIORITY if s in strata)
    return boot


def assign_machine(entries, k=K, seed=SEED):
    """{boot: fold} for one machine, with the written rule and choices 1, 2 and 4."""
    boot = boots_of(entries)
    if len(boot) < k:
        raise SystemExit(f"{len(boot)} boots for {k} folds: at least one fold would stay empty")
    rng = random.Random(seed)
    fold, pos = {}, 0
    for s in STRATA:
        stratum = sorted((a for a in boot if boot[a]["stratum"] == s), key=lambda a: (boot[a]["number"], a))
        rng.shuffle(stratum)
        for a in stratum:
            fold[a] = pos % k
            pos += 1
    return fold, boot


def assign(per, k=K, seed=SEED):
    out = {}
    for m, entries in sorted(per["machines"].items()):
        fold, boot = assign_machine(entries, k, seed)
        per_fold = [sorted(a for a in fold if fold[a] == f) for f in range(k)]
        out[m] = {"fold": dict(sorted(fold.items())),
                  "stratum": {a: boot[a]["stratum"] for a in sorted(boot)},
                  "blocks": {a: boot[a]["blocks"] for a in sorted(boot)},
                  "per_fold": per_fold,
                  "counts": {s: [sum(boot[a]["stratum"] == s for a in pf) for pf in per_fold] for s in STRATA}}
    pool = {"all": sorted(out)}
    pool.update(per["pool"])
    pools = {name: [sorted(f"{m}:{a}" for m in ms for a in out[m]["per_fold"][f]) for f in range(k)]
             for name, ms in sorted(pool.items())}
    return out, pools, pool


# ---------------------------------------------------------------- fingerprint and writing
def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fingerprint(doc):
    """CHOICE 5: sha256 of the canonical JSON without `created` and `content_sha256`."""
    d = {k: v for k, v in doc.items() if k not in ("created", "content_sha256")}
    return hashlib.sha256(json.dumps(d, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
                          .encode()).hexdigest()


def verify(doc):
    """Raises if the written fingerprint does not match the content."""
    if doc.get("content_sha256") != fingerprint(doc):
        raise SystemExit("fold assignment: content_sha256 does not match the content")
    return doc


def require_rule(k, seed):
    """For the launch only the written rule: 5 folds and random.Random(42)."""
    if k != K or seed != SEED:
        raise SystemExit(f"assignment with k={k} and seed={seed}: the launch wants k={K} and seed={SEED} (the "
                         "written rule)")


def verify_input(perimeter_json):
    """The input comes from the perimeter in use: perimeter_sha256 = perimeter.sha256() and the rest equal to
    perimeter.assignment_input() (the same conversion). SystemExit if not."""
    from ros2_anomaly.orchestration.launch import perimeter as P  # noqa: PLC0415
    sp = perimeter_json.get("perimeter_sha256")
    if not sp:
        raise SystemExit("input without perimeter_sha256: it is written with `perimeter.py fold --out FILE`")
    if sp != P.sha256():
        raise SystemExit(f"input made on the perimeter {sp}, in use {P.sha256()} ({P.perimeter_file()})")
    expected = json.loads(json.dumps(P.assignment_input()))
    drop = ("perimeter_file",)
    if {k: v for k, v in perimeter_json.items() if k not in drop} != {k: v for k, v in expected.items() if k not in drop}:
        raise SystemExit("input different from the conversion of the perimeter in use (perimeter.assignment_input)")
    return perimeter_json


def build(perimeter_json, perimeter_path="", k=K, seed=SEED, safety_belt=None):
    from ros2_anomaly.orchestration.launch import perimeter as P  # noqa: PLC0415
    per = read_perimeter(perimeter_json)
    check(per, safety_belt)
    machines, pools, composition = assign(per, k, seed)
    # The string values and the keys below are written into the assignment, under its fingerprint; "code" is the
    # fingerprint of this file, so any change to this file changes the content_sha256 of the assignment and the
    # anchors that point to it.
    doc = {"schema": SCHEMA, "seed": seed, "k": k, "rule": "registry 3.19; choices 1-6 at the head of the code",
           "strata": list(STRATA),
           "perimeter": {"file": P.as_location(perimeter_path) if perimeter_path else "",
                         "sha256": hashlib.sha256(json.dumps(perimeter_json, sort_keys=True).encode()).hexdigest()},
           "code": {"file": P.as_location(Path(__file__)), "sha256": sha256_file(__file__)},
           "machines": machines, "pool": pools, "pool_composition": composition,
           "forbidden": {c: {"blocks": sorted(per["forbidden"][c]["blocks"]),
                           "boots": sorted(per["forbidden"][c]["boots"])} for c in FORBIDDEN},
           "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    if perimeter_path:
        doc["perimeter"]["sha256_file"] = sha256_file(perimeter_path)
    if perimeter_json.get("perimeter_sha256"):          # The anchor to the real perimeter, under the fingerprint
        doc["perimeter_sha256"] = str(perimeter_json["perimeter_sha256"])
        doc["perimeter"]["perimeter_file"] = P.as_location(perimeter_json["perimeter_file"]) if perimeter_json.get("perimeter_file") else ""
    doc["content_sha256"] = fingerprint(doc)
    return doc


def write_exclusive(out, text):
    """Writes `text` into `out` only if `out` does not exist: a temporary file in the same folder, then os.link,
    which fails if `out` is already there (no window between the check and the write). False if it existed."""
    out = Path(out)
    fd, tmp = tempfile.mkstemp(prefix=f".{out.name}.", dir=out.parent)
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        try:
            os.link(tmp, out)
        except FileExistsError:
            return False
        return True
    finally:
        os.unlink(tmp)


def write_sha256(out):
    """The .sha256 next to the file (sha256sum format); recreated if missing, checked if present."""
    out = Path(out)
    line = f"{sha256_file(out)}  {out.name}\n"
    s = Path(str(out) + ".sha256")
    if not write_exclusive(s, line) and s.read_text() != line:
        raise SystemExit(f"{s} does not match {out}")


def write_document(doc, out, what):
    """Exclusive write of a document with `content_sha256`; an identical one already written: nothing to do."""
    out = Path(out)
    text = json.dumps(doc, indent=1, sort_keys=True, ensure_ascii=False) + "\n"
    if not write_exclusive(out, text):
        old = json.loads(out.read_text())
        if old.get("content_sha256") != doc["content_sha256"]:
            raise SystemExit(f"{out} exists with another fingerprint ({old.get('content_sha256')}): "
                             f"{what} is not rewritten")
        print(f"{out}: already written and identical ({doc['content_sha256']}), nothing to do")
    write_sha256(out)
    return out


def write(doc, out):
    return write_document(doc, out, "the assignment")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--perimeter", dest="perimeter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", dest="seed", type=int, default=SEED)
    ap.add_argument("--k", type=int, default=K)
    a = ap.parse_args(argv)
    require_rule(a.k, a.seed)
    perimeter_input = verify_input(json.loads(Path(a.perimeter).read_text()))
    doc = build(perimeter_input, a.perimeter, a.k, a.seed)
    write(doc, a.out)
    for m, d in doc["machines"].items():
        print(m, "boots per fold:", [len(x) for x in d["per_fold"]], "per stratum:", d["counts"])
    print("perimeter_sha256", doc["perimeter_sha256"])
    print("content_sha256", doc["content_sha256"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
