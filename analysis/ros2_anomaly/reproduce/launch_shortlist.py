"""The launch shortlist judged on the held-out boots with the meter of the launch.

The shortlist of the launch has eighteen entries, six per fault class (Step, Broken Correlation, Slow Drift), in the order
of the shortlist (configs/alarms/launch_shortlist.yaml). This module judges them on the held-out boots (the sealed boots
on group S and the boots of the division test on group D) at the four operating points of the launch, with the meter of
the launch as it is (orchestration/launch/meter.py: choose_sources, judge_scheme, attribute). Only two things change,
and only here:

- the index of the boots: next to the development boots of the fold assignment, the sealed boots of every machine go to
  the group "S" and the boots of the division test to the group "D", with their blocks out of the forbidden lists;
- the scheme: ("test_S" or "test_D", -1, -1, G, (0, 1, 2, 3, 4)). With it choose_sources takes, for an unsupervised
  model, the file trained on all the folds (it excludes G), and for a supervised model the file trained exactly on all
  the folds for the judgement and the five "all but t" files for the calibration. The thresholds come only from the
  development boots.

Two rounds. The official round judges all the eighteen entries on the scores of the files. The round G2 judges the
entries of Step and Broken Correlation on the scores rebased after a regime change (orchestration/launch/rebased_meter.py,
with the table of the changes of the development and held-out sessions); the Slow Drift of G2 is the official round.

Three steps, three commands:

entries   The table of the eighteen entries, from the shortlist and from the downstream listings of the launch (one per
          dataset, with the inputs of their meter): for every entry its number, class, rule, the rounds that judge it and
          the forms it can take in a listing. The "shortlist" form is the configuration of the shortlist on its datasets
          (every machine alone: tiago, tiago_pro, simulation; the three machines together: all_three; the two robots:
          two_robots); the "pool_all_three" form, only for the entries adapted on the run and trained per machine, is the
          same configuration with the suffix @all_three on all_three. Every form carries, per dataset, the rows of the
          downstream listing of its configuration with their score files and what the info of every file says. No Slow
          Drift file without the renumbered key, and no thinned file, is admitted.
listing   The listing of a judgement with the score files of the development launch (the files of the entries, as the
          downstream listings give them): one row per configuration, dataset and repetition.
judge     The judgement of one round. On the held-out boots it needs the seal of the launch (perimeter.verify_seal),
          the attribution, a listing with the score files that carry the held-out runs (trained on all the folds),
          and every entry of the round in it, in one form, with all the repetitions of its downstream listing. To try the
          code without any held-out boot, --trial-fold K makes the development fold K the held-out group (S, or D
          with --trial-group D) and calibrates on the other four folds: the numbers must be those of the outer loop of
          the meter for e = K, attribution columns included, and the judgement compares them and says so.

Before the judgement: the score file of the judgement of every entry, machine and group must be trained on all the
folds of the machine (except the models adapted on the run) and must hold every held-out run that the manifest, the
boot table and the perimeter expect; after it every expected run must have its row at every point and no judgement row
an error; on the held-out boots a run row without attribution stops the judgement. Runs excluded by name (--exclude, for
a sensitivity check; --without-changes, a held-out run without the regime changes of G2) leave the kept segments and
the expected runs; a held-out run that the lane of a score file could not score (--not-scored) leaves only the expected
runs of the entry of that file, and only if the file does not hold it.

The criterion of the caught culprit is the limit of configs/alarms/culprit_rank.yaml: a caught run of a model that
attributes must carry the attributed process column of that limit (att_proc_K<limit>, which the attribution writes for
the limits 1 and 5).

Outputs: held_out_per_judgement.csv and held_out_per_run.csv (the rows of the meter, plus round, judgement, entry_number,
entry_class and entry_form; a row that serves two entries carries both numbers separated by a space and both classes
separated by |), and held_out_inputs.json (listing, assignment, perimeter, seal, score files, changes, code, with their
sha256; the coverage of the entries; the comparison with the outer loop in a trial).

Usage:
  python -m ros2_anomaly.reproduce.launch_shortlist entries --shortlist configs/alarms/launch_shortlist.yaml \
      --downstream DIR --out entries.json
  python -m ros2_anomaly.reproduce.launch_shortlist listing --entries entries.json --round official --out listing.json
  python -m ros2_anomaly.reproduce.launch_shortlist judge --round official --entries entries.json --listing L.json \
      --assignment fold_assignment.json --perimeter boot_perimeter.json --attribution --seal SEAL.json --out DIR
  python -m ros2_anomaly.reproduce.launch_shortlist judge --round G2 --changes changes.csv ... (as above)
  trial: --trial-fold K [--trial-group S|D] in place of --seal (no held-out boot).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ros2_anomaly.evaluation import attribution as ATT
from ros2_anomaly.evaluation import culprit_rank
from ros2_anomaly.evaluation import event_metrics
from ros2_anomaly.orchestration.launch import meter as LM
from ros2_anomaly.orchestration.launch import perimeter as PER
from ros2_anomaly.orchestration.launch.perimeter import dataset_key, machine_key

SHORTLIST_FILE = Path(__file__).resolve().parents[2] / "configs" / "alarms" / "launch_shortlist.yaml"
ENTRIES_SCHEMA = "launch_shortlist_entries/1"
CLASSES = ("Step", "Broken Correlation", "Slow Drift")
ENTRIES_PER_CLASS = 6                     # five detectors with node names and the best without names, per class
G2_CLASSES = ("Step", "Broken Correlation")
ROUNDS = ("G2", "official")
JUDGEMENT_OF_ROUND = {"G2": "rebased", "official": "not_rebased"}
MACHINES = ("tiago", "tiago_pro", "simulation")
DATASETS_OF = {"each_machine": ("tiago", "tiago_pro", "simulation"), "three_machines": ("all_three",),
               "two_robots": ("two_robots",)}
MACHINES_OF = {"tiago": ("tiago",), "tiago_pro": ("tiago_pro",), "simulation": ("simulation",),
               "two_robots": ("tiago", "tiago_pro"), "all_three": MACHINES}
SUFFIX_OF = {"each_machine": "", "three_machines": "@all_three", "two_robots": "@two_robots"}
SHORTLIST_FORM, POOL_FORM = "shortlist", "pool_all_three"
POOL_CONDITION = ("this form enters a judgement only if the equivalence between the pool and the machines alone holds "
                  "bit for bit for this entry")
PROCESSES = 8
GROUPS = ("S", "D")
POINT_VALUES = tuple(LM.OPERATING_POINTS)
if POINT_VALUES != (1 / 6, 1 / 3, 1.0, 6.0):
    raise SystemExit(f"meter.OPERATING_POINTS = {POINT_VALUES}: expected 1/6, 1/3, 1, 6")
RULE = ("the held-out boots in place of the judged fold and the five development folds in place of the four of the "
        "calibration; the meter of the launch unchanged; four operating points; the entries of the launch shortlist")
JUDGEMENT_FIELDS = ("ep", "ore", "false_alarms", "shams", "stretches", "sham_catch", "n_run", "theta",
                    "calibration_lam", "calibration_hours", "ep_tail", "tail_hours")
RUN_FIELDS = ("catch", "delay_s", "chance", "A10", "chance_A10", "lead_s")
# compared with the outer loop on top of the two lists above: the file chosen by choose_sources must be the same
EXTRA_JUDGEMENT_FIELDS = ("error", "judgement_file", "calibration_on_training", "threshold", "k_cu",
                          "calibration_admitted_false_alarms", "sham_duration_s", "n_long_cleans", "ep_long_cleans",
                          "long_cleans_hours", "clean_rows", "clean_rows_in_alarm", "long_cleans_rows",
                          "rows_long_cleans_in_alarm")
EXTRA_RUN_FIELDS = ("role", "boot", "fault_class", "type", "threshold", "t_near_death", "without_near_death", "A5",
                    "chance_A5", "A15", "chance_A15", "vus_pr", "judgement_file")
OUTPUTS = ("held_out_per_judgement.csv", "held_out_per_run.csv", "held_out_inputs.json")
REFUSED_ENVIRONMENT = (PER.ENV_SEAL,)


def sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _json(f):
    return json.loads(Path(f).read_text())


# ================================================================ the table of the entries
def file_info(f) -> dict:
    """From a score file: the info key and the names of the keys (no score is read)."""
    with np.load(f, allow_pickle=False) as z:
        keys = sorted(z.files)
        info = json.loads(str(z["info"]))
    tf = info.get("training_folds")
    return dict(arm=info.get("arm"), renumbered="renumbered" in keys, thinned="thinned" in keys,
                supervised=bool(info.get("supervised")), adapted_on_run=info.get("adapted_on_run"),
                training_folds=(None if tf is None else [x if isinstance(x, int) else str(x) for x in tf]),
                dataset=Path(str(info.get("dataset"))).name, protocol=info.get("protocol"),
                model=info.get("model"), attribution=info.get("attribution"),
                with_nodes=("nodes" in keys and "node_score" in keys),
                sha256_assignment=info.get("sha256_assignment"))


class Downstream:
    """The downstream listings of the launch, one per dataset (list_<dataset>.json), each with the inputs of its meter
    (meter/<dataset>/input_launch_meter.json): the listing must be the one the meter read, with no run outside the
    perimeter; a meter in test mode is admitted only with test_mode=True."""

    def __init__(self, folder, test_mode=False):
        self.folder, self.test_mode, self._cache = Path(folder), bool(test_mode), {}

    def listing(self, ds):
        if ds not in self._cache:
            f_list = self.folder / f"list_{ds}.json"
            f_in = self.folder / "meter" / ds / "input_launch_meter.json"
            inputs = _json(f_in)
            sha_list = sha256(f_list)
            if inputs["list"]["sha256"] != sha_list:
                raise SystemExit(f"{f_list}: sha256 {sha_list}, the inputs of the downstream meter say "
                                 f"{inputs['list']['sha256']}")
            if inputs.get("run_outside_perimeter"):
                raise SystemExit(f"{f_in}: inputs with runs outside the perimeter: not those of the downstream meter")
            if inputs.get("test_mode") and not self.test_mode:
                raise SystemExit(f"{f_in}: inputs of a meter in test mode (accepted only with --test-mode)")
            self._cache[ds] = dict(rows=_json(f_list), file_listing=str(f_list), sha256_listing=sha_list,
                                   file_inputs=str(f_in), sha256_inputs=sha256(f_in), scores=inputs["scores"],
                                   sha256_assignment=(inputs.get("assignment") or {}).get("content_sha256"))
        return self._cache[ds]

    def files_of(self, pairs):
        """Every score file of the given (configuration, dataset), without duplicates."""
        out = []
        for conf, ds in pairs:
            for v in self.listing(ds)["rows"]:
                if v["configuration"] == conf:
                    out += list(v["file"])
        return sorted(set(out))


def form(name, configuration, datasets, downstream: Downstream, infos) -> dict:
    """One form of an entry: for every dataset the rows of the downstream listing of that configuration."""
    out = dict(form=name, configuration=configuration, datasets=list(datasets), downstream_listing={})
    for ds in datasets:
        e = downstream.listing(ds)
        rows = sorted((v for v in e["rows"] if v["configuration"] == configuration),
                      key=lambda v: int(v.get("repetition", 0)))
        if not rows:
            raise SystemExit(f"{configuration}: no row in {e['file_listing']}")
        reps = [int(v.get("repetition", 0)) for v in rows]
        if reps != list(range(len(reps))):
            raise SystemExit(f"{configuration} on {ds}: repetitions {reps}, expected 0..n-1 without duplicates")
        out_rows = []
        for v in rows:
            files = []
            for f in v["file"]:
                sha = e["scores"].get(f)
                if sha is None:
                    raise SystemExit(f"{f} is not among the scores of the downstream meter ({e['file_inputs']})")
                files.append(dict(file=f, sha256_from_the_downstream_inputs=sha, info=infos[f]))
            out_rows.append(dict(repetition=int(v.get("repetition", 0)), model=v.get("model"),
                                 adapted_on_run=bool(v.get("adapted_on_run", False)), role=v.get("role"),
                                 leak=bool(v.get("leak", False)), n_files=len(files), files=files))
        out["downstream_listing"][ds] = dict(file=e["file_listing"], sha256=e["sha256_listing"],
                                             meter_inputs=e["file_inputs"], sha256_meter_inputs=e["sha256_inputs"],
                                             machines=list(MACHINES_OF[ds]), repetitions=len(out_rows),
                                             rows=out_rows)
    return out


def read_shortlist(f=SHORTLIST_FILE) -> dict:
    """The shortlist: {class: [entry, ...]} in the order of the classes, six entries per class."""
    doc = yaml.safe_load(Path(f).read_text())
    classes = doc["classes"]
    if tuple(classes) != CLASSES:
        raise SystemExit(f"{f}: classes {list(classes)}, expected {list(CLASSES)}")
    many = {cl: len(classes[cl]) for cl in CLASSES}
    if set(many.values()) != {ENTRIES_PER_CLASS}:
        raise SystemExit(f"{f}: {many} entries per class, expected {ENTRIES_PER_CLASS} for each")
    return doc


def build_entries(shortlist=SHORTLIST_FILE, downstream=None, processes=PROCESSES, without_files=False,
                  test_mode=False) -> dict:
    """The whole table of the entries (dict). without_files: the score files are not opened (the infos stay empty)."""
    doc = read_shortlist(shortlist)
    ds_obj = downstream if isinstance(downstream, Downstream) else Downstream(downstream, test_mode)
    raw = [(cl, v) for cl in CLASSES for v in doc["classes"][cl]]
    units = [(cl, v["configuration"], v["rule"]) for cl, v in raw]
    if len(set(units)) != len(units):
        raise SystemExit("the shortlist has the same unit twice in the same class")
    pairs = []
    for cl, v in raw:
        if v["training"] not in DATASETS_OF:
            raise SystemExit(f"{v['configuration']}: training {v['training']!r} unknown")
        pairs += [(v["configuration"], ds) for ds in DATASETS_OF[v["training"]]]
        if v["adapted_on_run"] and v["training"] == "each_machine":
            pairs.append((v["configuration"] + "@all_three", "all_three"))
    every = ds_obj.files_of(pairs)
    if without_files:
        infos = {f: None for f in every}
    else:
        with ThreadPoolExecutor(max_workers=max(1, min(int(processes), PROCESSES))) as ex:
            infos = dict(zip(every, ex.map(file_info, every)))
    entries, first_of_class = [], {}
    for n, (cl, v) in enumerate(raw, start=1):
        conf, rule, training = v["configuration"], v["rule"], v["training"]
        suffix = "@" + conf.split("@", 1)[1] if "@" in conf else ""
        if suffix != SUFFIX_OF[training]:
            raise SystemExit(f"entry {n}: the configuration {conf} does not carry the suffix of the training {training}")
        datasets = DATASETS_OF[training]
        machines = sorted({m for ds in datasets for m in MACHINES_OF[ds]}, key=machine_key)
        areas = v.get("development_area") or {}
        per_machine = {m: (areas.get("per_machine") or {}).get(m) for m in MACHINES}
        with_area = sorted((m for m in MACHINES if per_machine[m] is not None), key=machine_key)
        if areas and (with_area != machines or int(areas["judged_machines"]) != len(machines)):
            raise SystemExit(f"entry {n}: the shortlist gives the area on {with_area}, the datasets of {training} "
                             f"cover {machines}")
        forms = [form(SHORTLIST_FORM, conf, datasets, ds_obj, infos)]
        adapted_list = bool(v["adapted_on_run"])
        if adapted_list and training == "each_machine":
            forms.append(form(POOL_FORM, conf + "@all_three", ("all_three",), ds_obj, infos))
            forms[-1]["condition"] = POOL_CONDITION
        rows = [r for ds in datasets for r in forms[0]["downstream_listing"][ds]["rows"]]
        adapted = {r["adapted_on_run"] for r in rows}
        if len(adapted) != 1:
            raise SystemExit(f"entry {n}: adapted_on_run differs among the rows of the downstream listing")
        adapted = adapted.pop()
        if adapted != adapted_list:        # the two sources must agree: the downstream listing and the shortlist
            raise SystemExit(f"entry {n}: adapted on the run according to the downstream listing {adapted}, "
                             f"according to the shortlist {adapted_list}")
        reps = {ds: forms[0]["downstream_listing"][ds]["repetitions"] for ds in datasets}
        if len(set(reps.values())) != 1:
            raise SystemExit(f"entry {n}: different repetitions among the datasets {reps}")
        file_infos = [x["info"] for r in rows for x in r["files"] if x["info"] is not None]
        sup = {i["supervised"] for i in file_infos}
        if len(sup) > 1:
            raise SystemExit(f"entry {n}: supervised and unsupervised files in the same entry")
        supervised = sup.pop() if sup else None
        kind = ("adapted_on_run" if adapted else "not_checked" if supervised is None else
                "trained_supervised" if supervised else "trained_unsupervised")
        specialist = cl not in first_of_class
        first_of_class.setdefault(cl, n)
        rounds = [g for g in ROUNDS if g == "official" or cl in G2_CLASSES]
        entries.append(dict(
            entry_number=n, entry_class=cl, specialist_of_class=specialist, model=v["model"],
            name_free=bool(v["name_free"]), configuration=conf, rule=rule, training=training, kind=kind,
            adapted_on_run=adapted, supervised=supervised, repetitions=next(iter(reps.values())),
            datasets=list(datasets), machines=machines, rounds=rounds,
            judgement_per_round={g: JUDGEMENT_OF_ROUND[g] for g in rounds},
            judgement_adopted=JUDGEMENT_OF_ROUND["G2" if cl in G2_CLASSES else "official"],
            development_area=(dict(per_machine=per_machine, harmonic_mean=areas.get("harmonic_mean"),
                                   worst_machine=areas.get("worst_machine")) if areas else None),
            arm_of_the_files=sorted({str(i["arm"]) for i in file_infos}),
            attribution_of_the_files=sorted({str(i["attribution"]) for i in file_infos}),
            files_with_nodes=sorted({bool(i["with_nodes"]) for i in file_infos}),
            forms=forms))
    slow_without, thinned, protocols = [], [], set()
    for f, i in sorted(infos.items()):
        if i is None:
            continue
        protocols.add(str(i["protocol"]))
        if i["arm"] == "slow_drift" and not i["renumbered"]:
            slow_without.append(f)
        if i["thinned"]:
            thinned.append(f)
    checked = [i for i in infos.values() if i is not None]
    check = dict(what="no score file of the entries with info arm slow_drift without the renumbered key; no thinned "
                      "file",
                 files_checked=len(checked), files_listed=len(infos),
                 arm={b: sum(1 for i in checked if str(i["arm"]) == b) for b in sorted({str(i["arm"]) for i in checked})},
                 slow_drift_files=sum(1 for i in checked if i["arm"] == "slow_drift"),
                 slow_drift_without_renumbered=slow_without, thinned=thinned, protocols=sorted(protocols),
                 outcome=("not_checked" if without_files else "ok" if not slow_without and not thinned else "STOP"))
    return dict(schema=ENTRIES_SCHEMA,
                what="the eighteen entries of the launch shortlist judged on the held-out boots",
                shortlist=dict(file=str(shortlist), sha256=sha256(shortlist)),
                adapted_on_run=[e["entry_number"] for e in entries if e["adapted_on_run"]],
                downstream=str(ds_obj.folder),
                rounds={g: [e["entry_number"] for e in entries if g in e["rounds"]] for g in ROUNDS},
                judgement_of_round=JUDGEMENT_OF_ROUND, specialists=dict(first_of_class),
                file_check=check, entries=entries)


def entries_text(doc) -> str:
    return json.dumps(doc, indent=1, ensure_ascii=False, sort_keys=False) + "\n"


def read_entries(f, shortlist_sha256=None) -> dict:
    """The table, with its schema, entries and shortlist checked (shortlist_sha256: the one expected, if given)."""
    doc = _json(f)
    if doc.get("schema") != ENTRIES_SCHEMA:
        raise SystemExit(f"{f}: schema {doc.get('schema')!r}, expected {ENTRIES_SCHEMA!r}")
    if shortlist_sha256 is not None and (doc.get("shortlist") or {}).get("sha256") != shortlist_sha256:
        raise SystemExit(f"{f}: written from the shortlist {(doc.get('shortlist') or {}).get('sha256')}, the fixed "
                         f"shortlist is {shortlist_sha256}")
    entries = doc.get("entries") or []
    n_entries = len(CLASSES) * ENTRIES_PER_CLASS
    if [v.get("entry_number") for v in entries] != list(range(1, n_entries + 1)):
        raise SystemExit(f"{f}: the entries are not numbered from 1 to {n_entries}")
    if [v["entry_class"] for v in entries] != [cl for cl in CLASSES for _ in range(ENTRIES_PER_CLASS)]:
        raise SystemExit(f"{f}: the entries are not {ENTRIES_PER_CLASS} per class in the order {list(CLASSES)}")
    if [(doc.get("specialists") or {}).get(cl) for cl in CLASSES] != \
            [min(v["entry_number"] for v in entries if v["entry_class"] == cl) for cl in CLASSES]:
        raise SystemExit(f"{f}: the specialists are not the first entry of every class")
    if (doc.get("file_check") or {}).get("outcome") != "ok":
        raise SystemExit(f"{f}: the check of the arm of the score files is not ok")
    for v in entries:
        if v["rounds"] != [g for g in ROUNDS if g == "official" or v["entry_class"] in G2_CLASSES]:
            raise SystemExit(f"{f}: entry {v['entry_number']} with rounds {v['rounds']}")
    return doc


def entries_of_round(table, round_):
    if round_ not in ROUNDS:
        raise SystemExit(f"round {round_!r} unknown: {ROUNDS}")
    return [v for v in table["entries"] if round_ in v["rounds"]]


def entries_of_a_row(table, round_, configuration, dataset):
    """The entries of the round that a row of the listing serves: [(entry, form)] for (configuration, dataset). A row
    can serve several entries (one of the Step and one of the Broken Correlation, or three entries with two rules)."""
    out = []
    for v in entries_of_round(table, round_):
        for fo in v["forms"]:
            if fo["configuration"] == configuration and dataset in fo["datasets"]:
                out.append((v, fo))
    return out


def choices(table, round_):
    """{configuration: {rule: [entry_number, ...]}} for the round, over all the admitted forms."""
    out = {}
    for v in entries_of_round(table, round_):
        for fo in v["forms"]:
            out.setdefault(fo["configuration"], {}).setdefault(v["rule"], [])
            if v["entry_number"] not in out[fo["configuration"]][v["rule"]]:
                out[fo["configuration"]][v["rule"]].append(v["entry_number"])
    return out


def development_listing(table, round_, only_entries=None, form_name=SHORTLIST_FORM):
    """The listing of a judgement with the score files of the development launch: one row per configuration, dataset
    and repetition, as the rows of the downstream listing. The rows do not carry the protocol: the info of the files
    says it. A configuration that serves two entries comes out once."""
    rows, seen = [], set()
    for v in entries_of_round(table, round_):
        if only_entries is not None and v["entry_number"] not in only_entries:
            continue
        fo = [x for x in v["forms"] if x["form"] == form_name]
        if not fo:
            raise SystemExit(f"entry {v['entry_number']}: no form {form_name!r}")
        fo = fo[0]
        for ds in fo["datasets"]:
            for r in fo["downstream_listing"][ds]["rows"]:
                key = (fo["configuration"], ds, r["repetition"])
                if key in seen:
                    continue
                seen.add(key)
                rows.append(dict(configuration=fo["configuration"], repetition=r["repetition"], model=r["model"],
                                 adapted_on_run=r["adapted_on_run"], role=r["role"], leak=r["leak"],
                                 file=[x["file"] for x in r["files"]]))
    return rows


def listing_row(table, entry_number, dataset, repetition, files, form_name=SHORTLIST_FORM):
    """One row of the listing of the held-out judgement: the configuration of the chosen form of the entry, with the
    score files of the held-out boots given by the caller (for a model adapted on the run or trained without labels
    the one file; for a supervised model the file trained on all the folds plus the five "all but t"). Model,
    adapted_on_run, role and leak come from the row of the downstream listing of that dataset and repetition; the
    protocol is P0."""
    v = [x for x in table["entries"] if x["entry_number"] == int(entry_number)]
    if not v:
        raise SystemExit(f"entry {entry_number}: not in the table")
    fo = [x for x in v[0]["forms"] if x["form"] == form_name]
    if not fo:
        raise SystemExit(f"entry {entry_number}: no form {form_name!r} (admitted {[x['form'] for x in v[0]['forms']]})")
    fo = fo[0]
    if dataset not in fo["datasets"]:
        raise SystemExit(f"entry {entry_number}, form {form_name}: dataset {dataset!r} not among {fo['datasets']}")
    r = [x for x in fo["downstream_listing"][dataset]["rows"] if x["repetition"] == int(repetition)]
    if not r:
        raise SystemExit(f"entry {entry_number} on {dataset}: repetition {repetition} not in the downstream listing")
    files = [str(f) for f in ([files] if isinstance(files, (str, Path)) else files)]
    if not files:
        raise SystemExit(f"entry {entry_number} on {dataset}: no file")
    return dict(configuration=fo["configuration"], repetition=int(repetition), model=r[0]["model"],
                adapted_on_run=r[0]["adapted_on_run"], role=r[0]["role"], leak=r[0]["leak"], protocol="P0",
                file=files)


def held_out_listings(table, adapted_files, trained_files, entries_out=()):
    """The two listings of the held-out judgement, (G2 rows, official rows, provenance): one row per configuration,
    dataset and repetition, a configuration that serves several entries once, in the order of the entries. An entry
    adapted on the run takes the pool form (one row on all_three with the final file of its lane: adapted_files =
    {pool configuration: file}); a trained entry takes the form of the shortlist with every repetition (trained_files
    = {(configuration, dataset, repetition): [file trained on all the folds, then for a supervised model the five
    "all but t" files]})."""
    rows, provenance, per_round = {}, {}, {"G2": [], "official": []}
    for v in table["entries"]:
        n = int(v["entry_number"])
        if n in set(entries_out):
            continue
        if v.get("adapted_on_run"):
            form_name = POOL_FORM
            fo = [x for x in v["forms"] if x["form"] == form_name][0]
            keys = [(fo["configuration"], "all_three", 0)]
        else:
            form_name = SHORTLIST_FORM
            fo = [x for x in v["forms"] if x["form"] == form_name][0]
            keys = [(fo["configuration"], ds, int(r["repetition"])) for ds in fo["datasets"]
                    for r in fo["downstream_listing"][ds]["rows"]]
        for key in keys:
            conf, ds, rep = key
            if key not in rows:
                files = [adapted_files[conf]] if v.get("adapted_on_run") else list(trained_files[key])
                rows[key] = listing_row(table, n, ds, rep, files, form_name)
                provenance[f"{conf}|{ds}|r{rep}"] = dict(
                    provenance=("lane adapted on the run" if v.get("adapted_on_run") else
                                "model trained on all the development" + (" plus the five all but t" if len(files) > 1
                                                                          else "")), file=files)
            for g in v["rounds"]:
                if key not in per_round[g]:
                    per_round[g].append(key)
    return [rows[k] for k in per_round["G2"]], [rows[k] for k in per_round["official"]], provenance


# ================================================================ the judgement
def held_out_boots(perimeter) -> dict:
    """{machine: {"S": {boot: {blocks}}, "D": {...}}} from the perimeter: the sealed boots and the division test."""
    out = {}
    for m, d in perimeter["machines"].items():
        out[m] = {"S": {}, "D": {}}
        for key, g in (("sealed", "S"), ("division_test", "D")):
            for v in d.get(key, []):
                for b in (v.get("blocks") or [v]):
                    if "boot" in b and "block" in b:
                        out[m][g].setdefault(str(b["boot"]), set()).add(int(b["block"]))
    return out


def _copy_index(idx, items):
    new = LM.Index(items)
    new.blocks, new.sha, new.forbidden = dict(idx.blocks), idx.sha, dict(idx.forbidden)
    return new


def held_out_index(idx, perimeter):
    """The index of the launch plus the sealed boots on "S" and the division test on "D"; their blocks leave the
    forbidden lists."""
    new = _copy_index(idx, idx)
    for m, groups in held_out_boots(perimeter).items():
        for g, boots in groups.items():
            for a, blocks in boots.items():
                if a in new:
                    raise SystemExit(f"boot {a} both of development and held-out ({g}): the perimeter is inconsistent")
                new[a] = (m, g)
                new.blocks[a] = set(blocks)
                for b in blocks:
                    new.forbidden.pop(b, None)
    return new


def trial_index(idx, k, group="S"):
    """Trial: the development fold k becomes the held-out group."""
    return _copy_index(idx, {a: ((m, group) if f == k else (m, f)) for a, (m, f) in idx.items()})


def scheme_of_group(G, T):
    """One scheme name per group, so that S and D do not overwrite each other in the calibrations."""
    return (f"test_{G}", -1, -1, G, T)


def protocol_of_entry(row, sources):
    protocol = row.get("protocol", sources[0].info.get("protocol"))
    if not protocol or str(protocol).lower() == "nan":
        raise SystemExit(f"{row['configuration']}: missing protocol")
    if str(protocol) == "-":   # the Slow Drift on P0 carries «-»: as in the meter of the launch it is P0
        protocol = "P0"
    return str(protocol)


def check_file(f):
    """Never a thinned file (the meter refuses it) and never a Slow Drift file with the raw window_id (they are
    corrected in the files by orchestration/launch/slow_drift_renumbering.py; here nothing is corrected)."""
    with np.load(f, allow_pickle=False) as z:
        keys = set(z.files)
        info = json.loads(str(z["info"])) if "info" in keys else {}
    if "thinned" in keys:
        raise SystemExit(f"STOP: {f} is thinned: the meter wants the whole matrix "
                         "(python -m ros2_anomaly.orchestration.launch.regenerate_cell)")
    if info.get("arm") == "slow_drift" and "renumbered" not in keys:
        raise SystemExit(f"STOP: {f} is a Slow Drift file without the renumbered key: raw window_id, renumber it first "
                         "(python -m ros2_anomaly.orchestration.launch.slow_drift_renumbering)")


class Judge:
    """The state of one judgement: the runs excluded by name and the runs not scored by the lane of a file."""

    def __init__(self, excluded=None, not_scored=None, trial=False):
        self.excluded = dict(excluded or {})             # {run: reason}
        self.not_scored = dict(not_scored or {})         # {resolved file: {run: reason}}
        self.trial = bool(trial)
        self.removed_from_expected = {}                  # {file: {run: reason}}
        self.declared_but_present = {}                   # {file: [run]}

    # ---------------------------------------------------------------- sources
    def exclude(self, src, dropped):
        """The excluded runs leave the kept segments of a source, with their reason among the runs outside."""
        if not self.excluded:
            return src, dropped
        kept = []
        for r in src.segs:
            if r["run"] in self.excluded:
                dropped[r["run"]] = self.excluded[r["run"]]
            else:
                kept.append(r)
        out = copy.copy(src)
        out.segs = kept
        return out, dropped

    def source(self, f, idx, adapted, safety_belt):
        d, info = event_metrics.read(Path(f))
        man = event_metrics.manifest(info["dataset"])
        src, dropped = LM.source_from_data(str(f), d, info, man, ATT.boots(info["dataset"]), idx,
                                           safety_belt=safety_belt, fitted_on_run=adapted)
        return self.exclude(src, dropped)

    def source_from_file(self, f, idx, adapted):
        src, dropped = LM.source_from_file(f, idx, None, adapted)
        return self.exclude(src, dropped)[0]

    # ---------------------------------------------------------------- one entry
    def prepare(self, row, idx, k_fold, trial_k=None, rules=None, test_mode=False):
        """The sources, schemes and rules of a row of the listing, without judging anything."""
        adapted = bool(row.get("adapted_on_run", False))
        for f in row["file"]:
            check_file(f)
        sources, dropped = [], {}
        for f in row["file"]:
            src, dr = self.source(f, idx, adapted, safety_belt=False)
            dropped.update(dr)
            sources.append(src)
        datasets = sorted({Path(str(s.info.get("dataset"))).name for s in sources})
        if len(datasets) != 1:
            raise SystemExit(f"{row['configuration']}: the files of a row of the listing are of different datasets "
                             f"{datasets}")
        if trial_k is not None:
            # in a trial a file trained on fold k has seen the "held-out" runs: out, as it would be on the real ones
            sources = [s for s in sources if s.trained is None or not any(x == trial_k for _, x in s.trained)]
            if not sources:
                raise SystemExit(f"{row['configuration']}: no file that excludes the fold {trial_k}")
        T = tuple(range(k_fold)) if trial_k is None else tuple(x for x in range(k_fold) if x != trial_k)
        ids = dict(configuration=row["configuration"], repetition=int(row.get("repetition", 0)),
                   model=row.get("model"), protocol=protocol_of_entry(row, sources), dataset=datasets[0],
                   test_mode=int(bool(test_mode)))
        possible = LM.rules_of(sources)
        rules = tuple(rules) if rules else tuple(possible)
        outside = [r for r in rules if r not in possible]
        if outside:
            raise SystemExit(f"{row['configuration']}: the entries choose the rule {outside}, the files carry "
                             f"{list(possible)}")
        machines = sorted({r["machine"] for s in sources for r in s.segs}, key=machine_key)
        return dict(row=row, sources=sources, dropped=dropped, T=T, ids=ids, rules=rules, machines=machines)

    @staticmethod
    def judge_entry(p, groups):
        """The judgements of a prepared entry: only its rules, S and D apart (one scheme name per group), at every
        operating point (key of the calibrations as in meter.evaluate)."""
        judgements, per_run, calibrations = [], [], {}
        for m in p["machines"]:
            for rule in p["rules"]:
                for G in groups:
                    scheme = scheme_of_group(G, p["T"])
                    for pv in POINT_VALUES:
                        g, rr, cal = LM.judge_scheme(p["sources"], m, scheme, rule, pv, p["ids"])
                        judgements.append(g)
                        per_run += rr
                        if cal is not None:
                            calibrations[(g["judgement_file"], m, scheme[0], scheme[1], scheme[2], rule, pv)] = cal
        return judgements, per_run, calibrations

    # ---------------------------------------------------------------- the expected runs
    def expected_runs(self, sources, idx_t, groups):
        """{(machine, G): {run: long_clean}} from the manifest and the boots of the datasets of the entry: the runs of
        the boots that the index puts in S and D, with the blocks of the perimeter only; the sham runs never (the
        meter skips them). Then without the excluded runs, without the runs not scored by the lane of a file of the
        entry that the file does not hold, and in a trial without the runs that do not have the leg of the protocol."""
        out = {}
        for ds in sorted({str(s.info["dataset"]) for s in sources}, key=lambda x: dataset_key(Path(x).name)):
            man, boot = event_metrics.manifest(ds), ATT.boots(ds)
            for run, v in man.items():
                a = boot.get(run)
                if a not in idx_t or idx_t[a][1] not in groups or ATT.block(run) not in idx_t.blocks[a]:
                    continue
                if (v or {}).get("sham"):
                    continue
                out.setdefault(idx_t[a], {})[run] = bool((v or {}).get("long_clean"))
        removed = {}
        for s in sources:
            declared = self.not_scored.get(str(Path(s.name).resolve()), {})
            present = {r["run"] for r in s.segs}
            for r, why in declared.items():
                if r in present:
                    self.declared_but_present.setdefault(s.name, []).append(r)
                else:
                    removed[r] = why
                    self.removed_from_expected.setdefault(s.name, {})[r] = why
        protocol = str(sources[0].info.get("protocol") or "P0") if sources else "P0"
        folder = Path(str(sources[0].info.get("dataset"))) if sources else None

        def keep(r):
            if r in self.excluded or r in removed:
                return False
            return not (self.trial and protocol != "P0" and not (folder / protocol / r / "meta.json").is_file())
        return {k: {r: v for r, v in runs.items() if keep(r)} for k, runs in out.items()}

    def coverage_before(self, p, idx_t, k_fold, groups, trial_k=None):
        """Before the judgement: the file of the judgement trained on all the folds (in a trial: all but the trial
        fold) and every expected run inside. Returns the problems (no number: only the choice of the files and the
        names of the runs)."""
        problems, expected = [], self.expected_runs(p["sources"], idx_t, groups)
        p["expected"] = expected
        conf = p["ids"]["configuration"]
        for (m, G), runs in sorted(expected.items(), key=lambda kv: (machine_key(kv[0][0]), kv[0][1])):
            sel, err = LM.choose_sources(p["sources"], m, scheme_of_group(G, p["T"]))
            if err:
                problems.append(f"{conf} {m} {G}: {err}")
                continue
            judged, _cal, fg, _flags = sel
            if fg.trained is not None:
                missing = [f for f in range(k_fold) if (m, f) not in fg.trained and f != trial_k]
                if missing:
                    problems.append(f"{conf} {m} {G}: the file of the judgement {fg.name} is not trained on the folds "
                                    f"{missing} (it must be the file trained on all the folds"
                                    + (f" but the trial fold {trial_k})" if trial_k is not None else ")"))
            inside = {r["run"] for r in judged}
            absent = sorted(set(runs) - inside)
            if absent:
                problems.append(f"{conf} {m} {G}: {len(absent)} expected runs are not in the file {fg.name}: "
                                f"{absent[:4]}")
        return problems

    @staticmethod
    def coverage_after(p, judgements, per_run):
        """After the judgement: every expected run (not long clean) has its row at every point, no judgement with an
        error."""
        problems, conf = [], p["ids"]["configuration"]
        for g in judgements:
            if g.get("error"):
                problems.append(f"{conf} {g['machine']} {g['judged_fold']} {g['rule']} {g.get('point')}: "
                                f"error «{g['error']}»")
        for (m, G), runs in sorted(p.get("expected", {}).items(), key=lambda kv: (machine_key(kv[0][0]), kv[0][1])):
            real = {r for r, lc in runs.items() if not lc}
            for rule in p["rules"]:
                for pv in POINT_VALUES:
                    done = {r["run"] for r in per_run if r["machine"] == m and r["fold"] == G and r["rule"] == rule
                            and r["point_value"] == pv}
                    if real - done:
                        problems.append(f"{conf} {m} {G} {rule} {LM.point_label(pv)}: {len(real - done)} expected "
                                        f"runs without a row, for example {sorted(real - done)[:3]}")
        return problems


def _empty(pr, c):
    if c not in pr:
        return pd.Series(True, index=pr.index)
    return pr[c].isna() | pr[c].astype(str).str.strip().isin(("", "nan", "None"))


def missing_attribution(pr, limit=None):
    """The run rows without attribution: attribution or arm empty, or a catch without the attributed process of the
    culprit limit for a model that attributes."""
    if not len(pr):
        return pr
    k = culprit_rank.limit() if limit is None else limit
    if k not in ATT.KAPPA:
        raise SystemExit(f"culprit rank limit {k}: the attribution writes the attributed process only for {ATT.KAPPA}")
    caught = pr["catch"].astype(str).str.lower().isin(("true", "1", "1.0"))
    attributes = pr["attribution"].astype(str) != ATT.NOT_ATTRIBUTED if "attribution" in pr else caught
    missing = _empty(pr, "attribution") | _empty(pr, "arm") | (caught & attributes & _empty(pr, f"att_proc_K{k}"))
    return pr[missing]


_TRUE, _FALSE = ("true", "1", "1.0"), ("false", "0", "0.0")


def _null(x):
    if x is None:
        return True
    try:
        if pd.isna(x):
            return True
    except (TypeError, ValueError):
        return False
    return str(x).strip() in ("", "nan", "None")


def _same(a, b):
    """Equality of two cells (bool, number, text or empty) for the trial against the outer loop."""
    if _null(a) or _null(b):
        return _null(a) and _null(b)
    sa, sb = str(a).strip().lower(), str(b).strip().lower()
    if isinstance(a, (bool, np.bool_)) or isinstance(b, (bool, np.bool_)):
        if sa in _TRUE + _FALSE and sb in _TRUE + _FALSE:
            return (sa in _TRUE) == (sb in _TRUE)
    try:
        return math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-12) or float(a) == float(b)
    except (TypeError, ValueError):
        return sa == sb


def compare_with_outer_loop(judge: Judge, p, idx_orig, k_fold, trial_k, judgements, per_run, attribution=False):
    """Trial: the same numbers from the outer loop of the meter for e = trial_k (with the attribution, the attribution
    columns too), at every operating point, on the fields above, counting also the runs that the trial has and the
    outer loop has not."""
    row = p["row"]
    adapted = bool(row.get("adapted_on_run", False))
    sources = [judge.source_from_file(f, idx_orig, adapted) for f in row["file"]]
    ids = dict(configuration=row["configuration"], repetition=int(row.get("repetition", 0)))
    scheme = [s for s in LM.schemes(k_fold, inner=False) if s[1] == trial_k][0]
    different, rows_all, calibrations = [], {}, {}
    fields_g = JUDGEMENT_FIELDS + tuple(c for c in EXTRA_JUDGEMENT_FIELDS if c not in JUDGEMENT_FIELDS)
    compared_g = 0
    for g in judgements:
        pv = g["point_value"]
        ge, rr, cal = LM.judge_scheme(sources, g["machine"], scheme, g["rule"], pv, ids)
        for c in fields_g:
            a, b = g.get(c), ge.get(c)
            compared_g += 1
            if not (a == b or (isinstance(a, float) and isinstance(b, float)
                               and (math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12) or (math.isnan(a) and math.isnan(b))))):
                different.append(dict(machine=g["machine"], rule=g["rule"], point_value=pv, field=c, trial=a,
                                      outer=b))
        if (g["machine"], g["rule"], pv) in rows_all:
            raise SystemExit(f"{row['configuration']}: two judgements for {g['machine']} {g['rule']} {pv}: the "
                             "comparison with the outer loop wants one group only")
        rows_all[(g["machine"], g["rule"], pv)] = rr
        if cal is not None:
            calibrations[(ge["judgement_file"], g["machine"], scheme[0], scheme[1], scheme[2], g["rule"], pv)] = cal
    fields = RUN_FIELDS + tuple(c for c in EXTRA_RUN_FIELDS if c not in RUN_FIELDS)
    if attribution and any(rows_all.values()):
        ds = sources[0].info.get("dataset")
        attr = LM.attribute(calibrations, None, LM.declared_probes(ds, set(idx_orig)))
        every = pd.DataFrame([r for rr in rows_all.values() for r in rr])
        every = LM.merge_attribution(every, attr)
        rows_all = {k: every[(every.machine == k[0]) & (every.rule == k[1]) & (every.point_value == k[2])]
                    .to_dict("records") for k in rows_all}
        fields = fields + tuple(LM.ATTRIBUTION_COLUMNS)
    pr_test = pd.DataFrame(per_run)
    compared = 0
    for (m, rule, pv), rr in rows_all.items():
        sub = pr_test[(pr_test.machine == m) & (pr_test.rule == rule) & (pr_test.point_value == pv)].set_index("run") \
            if len(pr_test) else pd.DataFrame()
        if len(sub) and not sub.index.is_unique:
            raise SystemExit(f"{row['configuration']}: duplicated runs in the trial rows for {m} {rule} {pv}")
        for r in rr:
            if r["run"] not in sub.index:
                different.append(dict(machine=m, rule=rule, point_value=pv, run=r["run"], field="run missing"))
                continue
            for c in fields:
                if c not in sub.columns and c not in r:
                    continue
                a, b = (sub.loc[r["run"], c] if c in sub.columns else None), r.get(c)
                compared += 1
                if not _same(a, b):
                    different.append(dict(machine=m, rule=rule, point_value=pv, run=r["run"], field=c, trial=a,
                                          outer=b))
        more = sorted(set(sub.index) - {r["run"] for r in rr}) if len(sub) else []
        for run in more:                       # a run judged by the trial and not by the outer loop
            different.append(dict(machine=m, rule=rule, point_value=pv, run=run, field="run more in the trial"))
    return different, dict(fields=list(fields), judgement_fields=list(fields_g), comparisons=compared,
                           judgement_comparisons=compared_g, judgements=len(judgements),
                           outer_run_rows=sum(len(rr) for rr in rows_all.values()))


def entries_of_a_rule(table, round_, configuration, dataset, rule):
    """The entries of the round served by a row of the judgement: [(entry_number, class, form)] for configuration,
    dataset and rule."""
    return [(v["entry_number"], v["entry_class"], fo["form"])
            for v, fo in entries_of_a_row(table, round_, configuration, dataset) if v["rule"] == rule]


def entries_coverage(table, round_, prepared, entries_out):
    """Every entry of the round must be in the listing in one form only, on all the datasets of the form and with all
    the repetitions of the downstream listing (one repetition less would silently change the mean over the
    repetitions). Returns (problems, gaps, state per entry): the problems always stop; the gaps stop on the held-out
    boots, because the judgement is one only, and in a trial are reported (a trial can judge a part of the entries)."""
    problems, gaps, state, rows = [], [], {}, set()
    for p in prepared:
        key = (p["ids"]["configuration"], p["ids"]["dataset"], p["ids"]["repetition"])
        if key in rows:
            problems.append(f"duplicated row in the listing: {key}")
        rows.add(key)
    for v in entries_of_round(table, round_):
        n, present = v["entry_number"], []
        for fo in v["forms"]:
            reps = {ds: sorted(r for c, d, r in rows if c == fo["configuration"] and d == ds) for ds in fo["datasets"]}
            if any(reps.values()):
                present.append((fo, reps))
        if n in entries_out:
            if present:
                problems.append(f"entry {n}: declared out of the judgement (--entry-out) but present in the listing")
            state[n] = dict(state="out", reason=entries_out[n])
            continue
        if not present:
            gaps.append(f"entry {n} ({v['configuration']}|{v['rule']}): no row in the listing")
            state[n] = dict(state="absent")
            continue
        if len(present) > 1:
            problems.append(f"entry {n}: in the listing in several forms {[fo['form'] for fo, _ in present]}: an entry "
                            "is judged in one form only")
            state[n] = dict(state="double")
            continue
        fo, reps = present[0]
        incomplete = False
        for ds in fo["datasets"]:
            expected = list(range(int(fo["downstream_listing"][ds]["repetitions"])))
            more, missing = sorted(set(reps[ds]) - set(expected)), sorted(set(expected) - set(reps[ds]))
            if more:
                problems.append(f"entry {n} on {ds}: repetitions {more} that the downstream listing does not have")
            if missing:
                incomplete = True
                gaps.append(f"entry {n} on {ds}: the repetitions {missing} are missing (expected {expected})")
        state[n] = dict(state="incomplete" if incomplete else "judged", form=fo["form"],
                        configuration=fo["configuration"], rule=v["rule"], entry_class=v["entry_class"],
                        repetitions=reps)
    return problems, gaps, state


def entry_columns(table, round_, t):
    """entry_number, entry_class and entry_form of every row, from the table of the entries by (configuration,
    dataset, rule). A row that serves two entries carries both, in the order of the entries."""
    if not len(t):
        return t
    cache = {}

    def of(c, d, r):
        if (c, d, r) not in cache:
            vv = entries_of_a_rule(table, round_, c, d, r)
            cache[(c, d, r)] = (" ".join(str(n) for n, _, _ in vv), "|".join(cl for _, cl, _ in vv),
                                "|".join(sorted({f for _, _, f in vv})))
        return cache[(c, d, r)]

    three = [of(c, d, r) for c, d, r in zip(t["configuration"].astype(str), t["dataset"].astype(str),
                                             t["rule"].astype(str))]
    t["entry_number"] = [x[0] for x in three]
    t["entry_class"] = [x[1] for x in three]
    t["entry_form"] = [x[2] for x in three]
    return t


def write_csv(f, df):
    with open(f, "x") as h:
        df.to_csv(h, index=False)
    return sha256(f)


def _parse_reasons(values, what):
    out = {}
    for x in values:
        run, _, reason = x.partition("=")
        out[run] = f"{what}: {reason or 'reason not given'}"
    return out


def judge(a) -> int:
    """The judgement of one round (arguments of the judge command)."""
    out = Path(a.out).resolve()
    if out.exists():
        raise SystemExit(f"{out} exists already: it is not rewritten")
    t0 = time.time()
    seal_given = a.seal is not None
    if not seal_given and os.environ.get(PER.ENV_SEAL):
        raise SystemExit(f"in a trial {PER.ENV_SEAL} must not be set")
    changes = None
    if a.round == "G2":
        if not a.changes:
            raise SystemExit("the round G2 wants --changes")
        from ros2_anomaly.orchestration.launch import rebased_meter    # noqa: PLC0415
        changes = rebased_meter.read_changes(a.changes)
        rebased_meter.install(changes)
    LM.check_event_metrics()
    if a.culprit_rank_limit is not None:
        culprit_rank.use(a.culprit_rank_limit)
    excluded = {r: f"excluded for a sensitivity check: {why}" if why else "excluded for a sensitivity check"
                for r, _, why in (x.partition("=") for x in a.exclude)}
    excluded.update(_parse_reasons(a.without_changes, "held-out run without the regime changes of G2"))
    not_scored = {}
    for f_, r, reason in a.not_scored:
        not_scored.setdefault(str(Path(f_).resolve()), {})[r] = (
            f"held-out run not scored by the lane of this file: {reason or 'reason not given'}")
    jd = Judge(excluded, not_scored, trial=not seal_given)
    table = read_entries(a.entries, a.shortlist_sha256)
    chosen = choices(table, a.round)
    entries_out = {}
    for x in a.entry_out:
        n, _, why = x.partition("=")
        if not n.strip().isdigit() or not 1 <= int(n) <= len(table["entries"]) or not why.strip():
            raise SystemExit(f"--entry-out {x!r}: N=REASON with N between 1 and {len(table['entries'])} and a reason")
        entries_out[int(n)] = why.strip()
    assignment = _json(a.assignment)
    idx, k = LM.build_index(assignment)
    test_mode = (not seal_given) or PER.in_test_mode()
    perimeter_used, seal_info = None, None
    if seal_given:
        if PER.in_test_mode():
            raise SystemExit(f"with the seal {PER.ENV_TEST_MODE} must not be set: a trial uses --trial-fold")
        if not a.attribution:
            raise SystemExit("on the held-out boots the judgement wants --attribution")
        seal_info = PER.verify_seal(a.seal)
        os.environ[PER.ENV_SEAL] = str(Path(a.seal).resolve())
        sp = PER.sha256_file(a.perimeter)
        if sp != seal_info["perimeter"]:
            raise SystemExit(f"--perimeter {a.perimeter} has sha256 {sp}, the seal {seal_info['perimeter']}")
        idx_t, groups = held_out_index(idx, PER.read(a.perimeter)), GROUPS
        perimeter_used = {"file": str(a.perimeter), "sha256": sp}
    else:
        idx_t, groups = trial_index(idx, a.trial_fold, a.trial_group), (a.trial_group,)
    listing = _json(a.listing)

    prepared, dropped = [], {}
    for row in listing:
        if row["configuration"] not in chosen:
            raise SystemExit(f"{row['configuration']}: not among the entries of the round {a.round} in {a.entries}")
        rules = tuple(sorted(chosen[row["configuration"]]))
        p = jd.prepare(row, idx_t, k, a.trial_fold, rules, test_mode)
        protocols = {str(s.info.get("protocol")) for s in p["sources"]} | {p["ids"]["protocol"]}
        if protocols - {"P0", "-"}:                  # the held-out judgement is on P0 only
            raise SystemExit(f"{row['configuration']}: protocol {sorted(protocols)}, the held-out judgement is on P0 "
                             "only")
        without = [r for r in rules if not entries_of_a_rule(table, a.round, row["configuration"],
                                                              p["ids"]["dataset"], r)]
        if without:
            raise SystemExit(f"{row['configuration']} on {p['ids']['dataset']}: no entry of the round {a.round} for "
                             f"the rules {without} on this dataset")
        dropped.update(p["dropped"])
        prepared.append(p)
    problems_entries, gaps_entries, state_entries = entries_coverage(table, a.round, prepared, entries_out)
    if problems_entries or (seal_given and gaps_entries):
        raise SystemExit("STOP before the judgement (entries of the listing against the table of the entries):\n  "
                         + "\n  ".join(problems_entries + (gaps_entries if seal_given else [])))
    files_of_entries = {str(Path(f).resolve()) for p in prepared for f in p["row"]["file"]}
    foreign = sorted(set(not_scored) - files_of_entries)
    if foreign:
        raise SystemExit(f"--not-scored names files that are not in the listing: {foreign}")
    coverage_trial = None
    if not seal_given:
        coverage_trial = [x for p in prepared for x in jd.coverage_before(p, idx_t, k, groups, a.trial_fold)]
    else:
        problems = [x for p in prepared for x in jd.coverage_before(p, idx_t, k, groups)]
        if problems:
            print("STOP before the judgement (coverage):", *problems, sep="\n  ", file=sys.stderr)
            return 1

    all_g, all_r, different, comparisons, problems = [], [], [], [], []
    for p in prepared:
        g, rr, cal = jd.judge_entry(p, groups)
        if a.attribution and rr:
            ds = p["sources"][0].info.get("dataset")
            attr = LM.attribute(cal, None, LM.declared_probes(ds, set(idx)))
            rr = LM.merge_attribution(pd.DataFrame(rr), attr).to_dict("records")
        if not seal_given:
            dd, cc = compare_with_outer_loop(jd, p, idx, k, a.trial_fold, g, rr, a.attribution)
            different += [dict(d, configuration=p["ids"]["configuration"]) for d in dd]
            comparisons.append(dict(cc, configuration=p["ids"]["configuration"]))
            coverage_trial += jd.coverage_after(p, g, rr)
        else:
            problems += jd.coverage_after(p, g, rr)
        all_g += g
        all_r += rr
    tab_g, tab_r = pd.DataFrame(all_g), pd.DataFrame(all_r)
    for t in (tab_g, tab_r):
        if len(t):
            t["round"] = a.round
            t["judgement"] = JUDGEMENT_OF_ROUND[a.round]
            entry_columns(table, a.round, t)
    if not seal_given and a.attribution:     # what would stop the judgement on the held-out boots, counted in a trial
        without = missing_attribution(tab_r)
        if len(without):
            coverage_trial.append(f"{len(without)} run rows without attribution (on the held-out boots they would stop "
                                  "the judgement)")
    if seal_given:
        without = missing_attribution(tab_r)
        if len(without):
            problems.append(f"{len(without)} run rows without attribution")
        if problems:
            raise SystemExit("STOP after the judgement, tables not written:\n  " + "\n  ".join(problems))
    out.mkdir(parents=True)
    outputs = {OUTPUTS[0]: write_csv(out / OUTPUTS[0], tab_g), OUTPUTS[1]: write_csv(out / OUTPUTS[1], tab_r)}
    score_files = sorted({f for p in prepared for f in p["row"]["file"]})
    doc = dict(
        rule=RULE, round=a.round, judgement=JUDGEMENT_OF_ROUND[a.round], test_mode=bool(test_mode),
        perimeter_test_mode=PER.in_test_mode(), trial_fold=a.trial_fold, trial_group=(a.trial_group if not seal_given else None),
        seal=({kk: vv for kk, vv in seal_info.items()} if seal_info else None),
        shortlist=dict(table["shortlist"]), entries_table={"file": a.entries, "sha256": sha256(a.entries)},
        entries_of_the_round=[v["entry_number"] for v in entries_of_round(table, a.round)],
        entries_coverage={str(n): s for n, s in sorted(state_entries.items())},
        entries_missing_or_incomplete=gaps_entries, entries_out={str(n): m for n, m in sorted(entries_out.items())},
        groups=list(groups), point_values=list(POINT_VALUES), points=[LM.point_label(x) for x in POINT_VALUES],
        choices=chosen, culprit_rank_limit=culprit_rank.limit(), excluded=sorted(x.partition("=")[0] for x in a.exclude),
        excluded_runs_with_reason=dict(sorted(excluded.items())), coverage_in_trial=coverage_trial,
        not_scored={f: dict(sorted(v.items())) for f, v in sorted(not_scored.items())},
        not_scored_removed_from_expected_per_file={f: dict(sorted(v.items()))
                                                   for f, v in sorted(jd.removed_from_expected.items()) if v},
        not_scored_but_in_the_file={f: sorted(set(v)) for f, v in sorted(jd.declared_but_present.items())},
        changes=({"file": a.changes, "sha256": sha256(a.changes), "sessions_with_a_change": len(changes)}
                 if a.round == "G2" else None),
        rows=[dict(configuration=p["ids"]["configuration"], repetition=p["ids"]["repetition"],
                   dataset=p["ids"]["dataset"], machines=list(p["machines"]), file=list(p["row"]["file"]),
                   entry_number=sorted({n for r in p["rules"] for n, _, _ in entries_of_a_rule(
                       table, a.round, p["ids"]["configuration"], p["ids"]["dataset"], r)}),
                   protocol=p["ids"]["protocol"], rules=list(p["rules"]),
                   expected_runs={f"{m} {G}": len(r) for (m, G), r in
                                  sorted(p.get("expected", {}).items(), key=lambda kv: (machine_key(kv[0][0]), kv[0][1]))})
              for p in prepared],
        attribution_mode="five_folds" if a.attribution else "none",
        listing={"file": a.listing, "sha256": sha256(a.listing)},
        scores={f: sha256(f) for f in score_files},
        assignment={"file": a.assignment, "sha256": sha256(a.assignment),
                    "content_sha256": assignment["content_sha256"]},
        perimeter=perimeter_used,
        code={"launch_shortlist.py": sha256(__file__), "launch_meter.py": sha256(LM.__file__),
              "meter.py_md5": LM.md5(event_metrics.__file__), "attribution.py": sha256(ATT.__file__)},
        outputs=outputs, n_judgements=len(all_g), n_run_rows=len(all_r),
        run_outside_perimeter=dict(sorted(dropped.items())),
        comparison_with_outer_loop=dict(differences=different, comparisons=comparisons) if not seal_given else None,
        duration_s=round(time.time() - t0, 1))
    with open(out / OUTPUTS[2], "x") as h:
        json.dump(doc, h, indent=1, default=str)
    print(f"written {out}: {len(all_g)} judgements, {len(all_r)} run rows"
          + (f"; comparison with the outer loop: {len(different)} differences over "
             f"{sum(c['comparisons'] + c['judgement_comparisons'] for c in comparisons)} values; coverage in the trial: "
             f"{len(coverage_trial)} problems; entries missing or incomplete: {len(gaps_entries)}"
             if not seal_given else ""), flush=True)
    if coverage_trial:
        print("COVERAGE (trial):", *coverage_trial, sep="\n  ", flush=True)
    return 1 if (different or coverage_trial) else 0


# ================================================================ command line
def _parser():
    ap = argparse.ArgumentParser(prog="python -m ros2_anomaly.reproduce.launch_shortlist",
                                 description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    e = sub.add_parser("entries", help="write the table of the entries")
    e.add_argument("--shortlist", default=str(SHORTLIST_FILE))
    e.add_argument("--downstream", required=True, help="folder of the downstream listings and of their meter")
    g = e.add_mutually_exclusive_group(required=True)
    g.add_argument("--out", help="write the table (the file must not exist)")
    g.add_argument("--check", help="build the table again and compare it byte for byte with this file")
    e.add_argument("--processes", type=int, default=PROCESSES)
    e.add_argument("--test-mode", action="store_true", help="accept downstream meters in test mode")
    li = sub.add_parser("listing", help="write the listing of a judgement with the score files of the development")
    li.add_argument("--entries", required=True)
    li.add_argument("--round", required=True, choices=ROUNDS)
    li.add_argument("--only", help="entry numbers, comma separated")
    li.add_argument("--form", default=SHORTLIST_FORM, choices=(SHORTLIST_FORM, POOL_FORM))
    li.add_argument("--out", required=True)
    j = sub.add_parser("judge", help="judge one round")
    j.add_argument("--round", required=True, choices=ROUNDS)
    j.add_argument("--listing", required=True)
    j.add_argument("--out", required=True)
    j.add_argument("--entries", required=True, help="the table of the entries (entries command)")
    j.add_argument("--shortlist-sha256", help="the sha256 the table of the entries must have been written from")
    j.add_argument("--assignment", required=True, help="the fold assignment (configs/launch/fold_assignment.json)")
    j.add_argument("--perimeter", default=str(PER.PERIMETER_FILE))
    j.add_argument("--attribution", action="store_true")
    j.add_argument("--changes", help="G2: the table of the regime changes (rebased_meter changes)")
    j.add_argument("--exclude", action="append", default=[], metavar="RUN[=REASON]",
                   help="a run excluded for a sensitivity check: it leaves the segments and the expected runs")
    j.add_argument("--not-scored", action="append", default=[], nargs=3, metavar=("FILE", "RUN", "REASON"),
                   help="a held-out run that the lane of FILE could not score: it leaves the expected runs of the "
                        "entry of that file only, if the file does not hold it")
    j.add_argument("--without-changes", action="append", default=[], metavar="RUN=REASON",
                   help="G2: a held-out run without the regime changes: it leaves the segments and the expected runs")
    j.add_argument("--entry-out", action="append", default=[], metavar="N=REASON",
                   help="an entry that does not enter the judgement: it must not be in the listing")
    j.add_argument("--trial-group", default="S", choices=GROUPS, help="in a trial: the group of the trial fold")
    j.add_argument("--culprit-rank-limit", type=int, help="override configs/alarms/culprit_rank.yaml")
    w = j.add_mutually_exclusive_group(required=True)
    w.add_argument("--seal", help="the seal of the launch: judge the held-out boots")
    w.add_argument("--trial-fold", type=int, help="judge the development fold K as the held-out group")
    return ap


def main(argv=None) -> int:
    a = _parser().parse_args(argv)
    if a.command == "entries":
        doc = build_entries(a.shortlist, a.downstream, a.processes, test_mode=a.test_mode)
        c = doc["file_check"]
        print(f"entries {len(doc['entries'])}; score files checked {c['files_checked']}; arm {c['arm']}; slow_drift "
              f"without renumbered {len(c['slow_drift_without_renumbered'])}; thinned {len(c['thinned'])}; protocols "
              f"{c['protocols']}", flush=True)
        if c["outcome"] != "ok":
            print("STOP: Slow Drift files without renumbered, or thinned files:",
                  *(c["slow_drift_without_renumbered"] + c["thinned"]), sep="\n  ", file=sys.stderr)
            return 1
        t = entries_text(doc)
        if a.check:
            same = Path(a.check).read_text() == t
            print(f"{a.check}: {'the same as' if same else 'DIFFERENT from'} the table built again (sha256 "
                  f"{hashlib.sha256(t.encode()).hexdigest()})", flush=True)
            return 0 if same else 1
        with open(a.out, "x") as h:
            h.write(t)
        print(f"written {a.out} (sha256 {sha256(a.out)})", flush=True)
        return 0
    if a.command == "listing":
        table = read_entries(a.entries)
        only = None if not a.only else {int(x) for x in a.only.split(",")}
        rows = development_listing(table, a.round, only, a.form)
        with open(a.out, "x") as h:
            json.dump(rows, h, indent=1)
        print(f"written {a.out}: {len(rows)} rows", flush=True)
        return 0
    return judge(a)


if __name__ == "__main__":
    sys.exit(main())
