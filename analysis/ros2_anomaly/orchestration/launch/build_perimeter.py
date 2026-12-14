#!/usr/bin/env python3
"""Writes boot_perimeter.json once. Refuses if the file exists.

The lists of the roles are the written decisions (the source next to every entry); from the manifests of the launch
datasets (only manifest, folds and provenance of the baseline, no CSV) it reads the boot of every block
(build_campaign_bench.boot_map, the same as the protocol module) and the development stratum from the type of the
runs, discarded runs included (the removed runs do not change the stratum of the block). The stratum follows the
priority long_clean > slow_drift > bc > step; the classes are those of event_metrics.fault_class.

--root chooses the folder of the launch datasets from which boots and strata are read (default: the
active root of the registry, perimeter.launch_root()); the blocks of DECLARED_DEVELOPMENT enter the development even
before being recorded: absent from the datasets of the root they are «declared_not_recorded» with a null boot
(out of the folds), present they take boot and stratum from the dataset, and the stratum must be the declared one.
Block 230 of the TIAGo (second long clean recording, seed 18, sham_stack_node) is thus in the perimeter, and the
rebuild with the root that contains it picks it up by itself.

Usage: python -m ros2_anomaly.orchestration.launch.build_perimeter [--out FILE] [--root FOLDER]
       [--replace SUFFIX]
"""
import argparse
import json
import random
import re
from pathlib import Path

from ros2_anomaly.config import REPO_ROOT
from ros2_anomaly.data import build_campaign_bench as bcb
from ros2_anomaly.evaluation import event_metrics
from ros2_anomaly.orchestration.launch import perimeter as P


def _pilot_blocks():
    """attribution.PILOT_BLOCKS read from the source (ast), without importing the module: attribution reads the
    perimeter at import, and the builder must run even when the perimeter in use is not valid. The constant is
    looked up by its name in the source of the package."""
    import ast
    for n in ast.parse((REPO_ROOT / "ros2_anomaly" / "evaluation" / "attribution.py").read_text()).body:
        if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "PILOT_BLOCKS" for t in n.targets):
            return frozenset(ast.literal_eval(n.value.args[0]))
    raise SystemExit("PILOT_BLOCKS not found in attribution.py")


PILOT_BLOCKS = _pilot_blocks()


def _pilot_seeds():
    import ast
    for n in ast.parse((REPO_ROOT / "ros2_anomaly" / "evaluation" / "attribution.py").read_text()).body:
        if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "PILOT_SEEDS" for t in n.targets):
            return sorted(ast.literal_eval(n.value.args[0]))
    raise SystemExit("PILOT_SEEDS not found in attribution.py")

DATASET_OF = {"simulation": "simulation", "tiago": "tiago", "tiago_pro": "tiago_pro"}
# the file of the launch decisions, cited in the sources written into the perimeter
F_EM = "AMENDMENT_20261024_DECISIONS.md"

# The groups, sources, notes and reasons below are written into the perimeter.
SEALED = {
    "simulation": [
        {"group": "campaign_17ott", "state": "fixed", "blocks": [128, 129],
         "source": "AMENDMENT_20261017.md point 2; protocol.SEALED_BLOCKS; contract D09"},
        {"group": "saturation", "state": "fixed", "blocks": [231, 232],
         "source": f"{F_EM} point 28 (recorded and sealed: 231 seed 7 saturate_cpu + saturate_mem_shadow, 232 seed 8)",
         "note": "not yet in the archive when the perimeter was written: boot to be written when recorded"}],
    "tiago": [
        {"group": "campaign_17ott", "state": "fixed", "blocks": [149, 150, 163, 166],
         "source": "AMENDMENT_20261017.md point 2; amendments 172 and 232 (163, 166 Broken Correlation)"},
        {"group": "saturation", "state": "extracted", "blocks": [217, 220], "extraction": "extraction.outcomes[2:4]",
         "source": f"{F_EM} points 4, 29 (216 not a candidate: CPU failed) and 32 (one block per composition)"}],
    "tiago_pro": [
        {"group": "step", "state": "extracted", "blocks": [179, 182], "extraction": "extraction.outcomes[0]",
         "source": f"{F_EM} point 30"},
        {"group": "broken_correlation", "state": "extracted", "blocks": [180, 196], "extraction": "extraction.outcomes[1]",
         "source": f"{F_EM} point 30"},
        {"group": "saturation", "state": "extracted", "blocks": [204, 206], "extraction": "extraction.outcomes[4:6]",
         "source": f"{F_EM} points 3 and 32 (one block per composition)"}],
}
# development blocks declared by number on their machine before being recorded (block, stratum, source)
DECLARED_DEVELOPMENT = {
    "tiago": [(230, "long_clean", f"{F_EM} point 34 (second long clean recording of the TIAGo, seed 18, "
                                               "sham_stack_node); method register 3.21")],
}
SPLIT_TEST = {"simulation": [123, 164], "tiago": [140, 168]}
RESERVED = {"tiago": [173, 174, 175]}
PILOT = {"tiago": sorted(PILOT_BLOCKS)}
OLD_CAMPAIGNS = "campaign before the second pass: outside the launch datasets"
NEVER = {
    "tiago_pro":
        [(203, f"{F_EM} point 33: spontaneous regime change of the nodes tied to pb27 inside run 01, run 02 in a "
               "different regime; not even as a row of Fig. 3"),
        ]
        + [(b, "excluded: excluded_blocks/block176_STACK_PARTIAL") for b in (176,)]
        + [(b, f"excluded: excluded_blocks/block{b}") for b in (177, 178)]
        + [(185, "excluded: STACK_PARTIAL"), (191, "excluded: STACK_PARTIAL"),
           (201, "excluded: CHANGED_STACK, redone in 202"), (205, "excluded: CHANGED_STACK, redone in 206")]
        + [(b, OLD_CAMPAIGNS) for b in (0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 21, 22, 23,
                                        24, 25, 26, 27, 28, 101, 102, 103, 104, 105)],
    "tiago":
        [(148, "excluded: excluded_blocks/block148_STACK_PARTIAL, redone in 151"),
         (209, "excluded: ACCEPTANCE_TEMPERATURE and three attempts"),
         (70, "first pass of the TIAGo (statsdcc alive), INDEX_BLOCKS"), (71, "first pass of the TIAGo"),
         (73, "first pass of the TIAGo"),
         (216, "its only development run 216/02 saturate_mem_shadow has seed 5 like the sealed 220, that is the "
               "same draws (run_seed 410359607); decision (a)")],
    "simulation":
        [(b, OLD_CAMPAIGNS) for b in (15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32,
                                      40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55)],
}
# blocks 130 and 131: never in training, validation or the paper (a role of their own)
NEVER_IN_PAPER = {"tiago_pro": [(130, f"{F_EM} point 1: never in training, validation or the paper"),
                                          (131, f"{F_EM} point 1: never in training, validation or the paper")]}
NEVER_ALL = [(b, "excluded, tar in excluded_blocks/block{}.tar.zst; machine not resolved in the perimeter, number "
              "forbidden on all the machines".format(b)) for b in (155, 162, 165, 172)]
REMOVED_RUNS = {
    "2026-10-05_block163__03_corr_link_stack_node": ("tiago", "folded injection", f"{F_EM} point 7"),
    "2026-10-20_block180__01_corr_link_stack_node": ("tiago_pro", "folded injection", f"{F_EM} point 7"),
    "2026-10-23_block197__03_node_cpu_runaway": ("tiago_pro", "emergency stop before the onset",
                                                  "PLAN_PRO_20261019.md:80"),
    "2026-10-27_block203__01_saturate_mem": ("tiago_pro", "spontaneous regime change of the nodes tied to "
                                            "pb27 inside the run (window 108)", f"{F_EM} point 33"),
    "2026-10-27_block203__02_saturate_cpu_shadow": ("tiago_pro", "starts in a regime different from the one of the "
                                                  "baseline (change inside run 01)", f"{F_EM} point 33"),
    **{k: (m, f"same type and run_seed as the sealed {sig}: same draws of wait, fault and tail",
           f"{F_EM} point 35") for k, m, sig in (
        ("2026-10-02_block157__01_corr_thread_leak", "tiago", "163"),
        ("2026-10-02_block157__02_corr_broken_link", "tiago", "163"),
        ("2026-10-02_block157__03_corr_link_stack_node", "tiago", "163"),
        ("2026-10-22_block190__01_cpu_impulse_stack_node", "tiago_pro", "179"),
        ("2026-10-21_block194__01_cpu_impulse_stack_node", "tiago_pro", "179"),
        ("2026-10-21_block184__01_corr_broken_link", "tiago_pro", "180"),
        ("2026-10-21_block183__01_callback_correlation", "tiago_pro", "196"))},
    "2026-10-30_block216__02_saturate_mem_shadow": ("tiago", "seed 5 like the sealed 220 (block outside the launch)",
                                                  f"{F_EM} points 34 and 35"),
    "2026-10-30_block216__01_saturate_cpu": ("tiago", "CPU saturation failed for verify_run", f"{F_EM} point 29"),
    "2026-10-28_block210__01_saturate_cpu": ("simulation", "CPU saturation failed for verify_run", f"{F_EM} point 29"),
    "2026-10-28_block211__02_saturate_cpu_shadow": ("simulation", "CPU saturation failed for verify_run", f"{F_EM} point 29"),
    "2026-10-29_block218__01_saturate_cpu": ("simulation", "CPU saturation failed for verify_run", f"{F_EM} point 29"),
}


def stratum(types):
    # the runs without a fault of the long clean recordings (anomaly_type "none") do not decide the stratum
    cl = {event_metrics.fault_class(t) for t in types if t not in ("sham_stack_node", "freeze_node_30s", "none")}
    if not cl:
        return "long_clean"
    if "Slow Drift" in cl:
        return "slow_drift"
    return "broken_correlation" if "Broken Correlation" in cl else "step"


def blocks_of_dataset(m, root):
    ds_dir = Path(root) / DATASET_OF[m]
    man = json.loads((ds_dir / "manifest.json").read_text())
    fr, fb, _ = bcb.boot_map(ds_dir)
    boot, types = {}, {}
    for k, f in list(fr.items()) + list(fb.items()):
        b = int(re.search(r"block(\d+)", k).group(1))
        boot.setdefault(b, set()).add(f)
    for k, r in man["runs"].items():
        types.setdefault(int(re.search(r"block(\d+)", k).group(1)), []).append(r["anomaly_type"])
    for k in man["discarded"]:
        mm = re.search(r"block(\d+)__\d+_(.+)$", k)
        if mm:
            types.setdefault(int(mm.group(1)), []).append(mm.group(2))
    for b, a in boot.items():
        if len(a) != 1:
            raise SystemExit(f"{m}/{b}: more than one boot {a}")
    return {b: next(iter(a)) for b, a in boot.items()}, types


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(P.PERIMETER_FILE))
    ap.add_argument("--replace", dest="replace", metavar="BACKUP_SUFFIX",
                    help="if the file exists: copies it with this suffix and replaces it atomically")
    ap.add_argument("--root", dest="root", default=None,
                    help="folder of the launch datasets (simulation, tiago, tiago_pro); default: the active root of the registry")
    a = ap.parse_args()
    out = Path(a.out)
    root = Path(a.root).absolute() if a.root else P.launch_root()
    if out.exists() and not a.replace:
        raise SystemExit(f"{out} exists: it is not rewritten (--replace SUFFIX to copy and replace it)")
    machines = {}
    for m in P.MACHINES:
        boot, types = blocks_of_dataset(m, root)
        def v(b, **kw):
            d = {"block": b, "boot": boot.get(b)}
            d.update(kw)
            return d
        forbidden = set()
        md = {"dataset_of_origin": str(root / DATASET_OF[m])}
        grs = []
        for g in SEALED[m]:
            g = dict(g)
            if g.get("state") == P.TO_EXTRACT:
                forbidden |= set(g["candidates"])
            else:
                g["blocks"] = [v(b, stratum=stratum(types[b]) if b in types else None) for b in g["blocks"]]
                forbidden |= {x["block"] for x in g["blocks"]}
            grs.append(g)
        md["division_test"] = [v(b) for b in SPLIT_TEST.get(m, [])]
        md["reserved"] = [v(b) for b in RESERVED.get(m, [])]
        md["pilot"] = [v(b, source="attribution.PILOT_BLOCKS; pre-registration of the pilot, sections 5 and 13.7")
                        for b in PILOT.get(m, [])]
        md["outside_launch"] = [v(b, reason=mot) for b, mot in NEVER.get(m, [])]
        md["never_in_paper"] = [v(b, reason=mot) for b, mot in NEVER_IN_PAPER.get(m, [])]
        for r in ("division_test", "reserved", "pilot", "outside_launch", "never_in_paper"):
            forbidden |= {x["block"] for x in md[r]}
        md["development"] = [v(b, stratum=stratum(types.get(b, []))) for b in sorted(boot) if b not in forbidden]
        for b, st, source in DECLARED_DEVELOPMENT.get(m, []):
            if b in forbidden:
                raise SystemExit(f"{m}/{b}: declared development but also in a forbidden role")
            present = next((x for x in md["development"] if x["block"] == b), None)
            if present is None:
                md["development"].append({"block": b, "boot": None, "stratum": st, "state": P.DECLARED,
                                       "source": source, "note": f"not in the datasets of {root}: out of the folds until "
                                                                "a rebuild with --root finds it"})
            elif present["stratum"] != st:
                raise SystemExit(f"{m}/{b}: stratum from the dataset {present['stratum']!r}, declared {st!r}: stop")
            else:
                present["source"] = source
            md["development"].sort(key=lambda x: x["block"])
        md["sealed"] = grs
        order = ("dataset_of_origin", "development", "sealed", "division_test", "reserved", "pilot",
                 "outside_launch", "never_in_paper")
        machines[m] = {k: md[k] for k in order}
    # 153 and 154 are a single boot (development, same fold): check
    s = {x["block"]: x["boot"] for x in machines["simulation"]["development"]}
    assert s[153] == s[154], "153 and 154 should be a single boot"
    outcomes = []
    for mac, stratum_, cand, n, res, rule in (
            ("tiago_pro", "step", [179, 182, 186, 189, 192, 193, 194, 195, 197, 198], 2, [179, 182],
             f"{F_EM} point 30"),
            ("tiago_pro", "broken_correlation", [180, 183, 184, 187, 190, 196], 2, [180, 196], f"{F_EM} point 30"),
            ("tiago", "saturation/cpu_visible_mem_shadow", [212, 214, 220], 1, [220], f"{F_EM} point 32"),
            ("tiago", "saturation/cpu_shadow_mem_visible", [213, 215, 217], 1, [217], f"{F_EM} point 32"),
            ("tiago_pro", "saturation/cpu_visible_mem_shadow", [199, 202, 204], 1, [204], f"{F_EM} point 32"),
            ("tiago_pro", "saturation/cpu_shadow_mem_visible", [200, 203, 206], 1, [206], f"{F_EM} point 32")):
        drawn = sorted(random.Random(42).sample(sorted(cand), n))
        assert drawn == res, (mac, stratum_, drawn, res)
        outcomes.append({"machine": mac, "stratum": stratum_, "candidates": cand, "how_many": n, "result": res,
                         "source": rule,
                         "recheck": f"sorted(random.Random(42).sample(sorted(candidates), {n})) = {drawn}"})
    doc = {
        "schema": P.SCHEMA,
        "written": "written by build_perimeter.py"
                   + ("" if root == P.LAUNCH_ROOT_20261102 else f"; root {root}"),
        "sources": [f"{F_EM} points 1-30", "method register 3.8, 3.10, 3.15, 3.19, 3.20",
                  "pre-registration of the pilot, section 13.7", "maps A2 (sections 1, 3, 4) and A3 (C1)",
                  "datasets_launch_20261102/README.md"],
        "key": "(machine, block); machine = field «machine» of the manifests; boot = boot_id of "
                  "folds.json or of cbc.boot_map for the blocks without runs",
        "reader": "perimeter.py (the only one); the fold assignment receives it from perimeter.for_fold_assignment",
        "note": ["167 is development (decision 6)", "153 and 154 are a single boot (development)",
                 "216 is outside the launch: its run 02 has the same seed as the sealed 220 (decision a)",
                 "the removed runs do not change the stratum of the block (180 stays BC, 197 Step)",
                 "the test of the split enters the final test declared as read (point 5)",
                 "230 of the TIAGo declared development (long clean) before being recorded (point 34): "
                 "without a boot it stays out of the folds"],
        "machines": machines,
        P.ALL: [{"block": b, "reason": mot} for b, mot in NEVER_ALL],
        "pilot_seeds": {"seeds": _pilot_seeds(), "source": "attribution.SEEDS_PILOT (pre-registration of the pilot, sections 9 "
                        "and 12): a block with this block_master_seed belongs to the pilot even before it has a number"},
        "removed_runs": {k: {"machine": m, "reason": mot, "source": f} for k, (m, mot, f) in REMOVED_RUNS.items()},
        "pool": {"two_robots": ["tiago", "tiago_pro"],
                 "all_three": ["tiago", "tiago_pro", "simulation"]},
        "extraction": {
            "rule": "method register 3.8 read to the letter: a new random.Random(42) per stratum, "
                      "sorted(sample(sorted(valid), 2)); for the saturation (point 32, choice «b») "
                      "two sub-strata per composition, visible CPU and shadow memory (odd seeds) and shadow CPU "
                      "and visible memory (even seeds), each with a new random.Random(42) and sample(..., 1)",
            "seed": 42, "source": f"{F_EM} points 30 and 32", "outcomes": outcomes,
            "simulation": "231 (seed 7) and 232 (seed 8), balanced by construction (point 28), no extraction",
            "pending": [],
            "note": "203 was among the candidates of the sub-stratum cpu_shadow_mem_visible when the extraction was made "
                    "(point 32) and moved to the excluded ones afterwards (point 33): the extraction stays the written one"},
    }
    P._validate(doc)
    # end-of-build check: no development run with the type and the run_seed of a sealed one
    doubles = P.shared_seeds([root / n for n in ("simulation", "tiago", "tiago_pro")], doc=doc)
    if doubles:
        raise SystemExit(f"perimeter NOT written: {len(doubles)} development runs with the type and the seed of a "
                         f"sealed one: {doubles[:4]}")
    if out.exists():
        P.backup_copy(out, a.replace)
    P.write_json_exclusive(out, doc, overwrite=True)      # atomic: the file is never missing
    print(f"written {out}")


if __name__ == "__main__":
    main()
