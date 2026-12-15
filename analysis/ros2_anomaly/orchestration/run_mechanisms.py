#!/usr/bin/env python3
"""The single executor of the name-free mechanisms.

One file, with `main(argv)`, that the scheduler's worker imports and calls as it does with the other arms. Every mechanism runs through it with the same command line, the same argument names and the same output files, so its numbers are in the same table as the others and can be compared.

WHAT THIS FILE DOES NOT DO, and it is the rule that keeps it honest.
It rewrites no mechanism. It imports the mechanism modules (`M1_*.py` .. `M16_*.py`, now in `ros2_anomaly/detectors/name_free/mechanisms/`) and calls their functions. Where a mechanism has a per-run function with a clean signature it calls it (M4, M5, M6, M7, M7b, M8). Where it only has a command-line `main()` it builds the command line and passes it (M1, M2, M3): that is called the wrapper, it is written in the registry below under `route`, and it shows in every output row. A mechanism run through the wrapper is not measured worse, but its condition is read from the files it writes instead of from its state in memory, and the difference must be visible: for the three wrapped mechanisms the reading is done by `_condition_m1`, `_condition_m2` and `_condition_m3`, which open the CSV the mechanism has just written and take the verdict column and the column with the number.

WHAT THE EXECUTOR GUARDS AGAINST.
Each of these is a way to make an invalid cell look valid, and whoever reads the numbers must know the way exists.
 1. The constant-node floor must come out with its value and not as `None`: in `floors.py` the first-name accuracy is defined only in the `with_ranking` form, and the form without it is a NOMINATOR, so both are requested. Measured on six runs: the floor is 0.5000 and the mechanism 0.1667, that is below.
 2. M8's `number_that_fails` asks for the keys that M8 really writes: keys that do not exist (`r`, `n_cal`, `barra_rango1`, `pavimento_fisher`, `c3_canale_identico`) come out `null` precisely on the FAILED cells.
 3. Copying the mechanism's fields must not overwrite the executor's `outcome` column: M4 emits `NOT_JUDGEABLE`, and the verdict column would carry three vocabularies. The executor's fields are protected and the mechanism's word goes in `outcome_mechanism`.
 4. M4's `reason` is kept, because it holds the numbers of the seven gates; a filter on the keys starting with `g` would give `{"target_parents": 0}` as the failing number.
 5. M4's `_series`, the score of every node of every variant, stays out of the CSV cells: 5.2 MB for six rows against 5.5 KB.
 6. A condition that does not find its number fails the cell: M5's condition C2 looking for a key that does not exist would otherwise PASS, and three cells out of three would come out `ok` on a mechanism declared failed.
 7. M2's `--out` is a CSV file and not a folder (`cmd_cells` would die with IsADirectoryError after doing all the work), and the wrapper emits one row per cell instead of a single row with the exit code of the main, which is not a condition: on M1 such a row says «1 cell ok, 0 FAILED» while M1 prints «FAILED cells 1 of 3».
There is also a guard because M1 and M3 choose the runs themselves and none of the three modules knows the RESERVED blocks: what they judged is compared with what was requested, and a sealed or reserved run that comes back in through that door comes out FAILED.

THE THREE MANDATORY THINGS, and where they are.
1. THE SIX PROVENANCE LINES: `provenance_lines()`. Dataset with its fingerprint, protocol, folds (training, calibration, judged) with the embargo, threshold policy with the proof that `pooled_pot` is not involved, seeds with the determinism statement, repository commit with how many files are dirty. They go into `provenance.json`, at the top of `outcome.json` and into every row of `cells.csv`.
2. THE VERIFIABLE CONDITION. None is invented here. Each mechanism declares it in its own card and computes it in its own code: M7 and M7b in `gate()`, M8 in `arithmetic_gate()` and its `FAILED_*`, M6 in `one_run(...).conditions`, M3 in its `FAILED_C*`, M4 in the seven gates, M5 in C2 and C3, M1 in C1-C5, M2 in C2, C6 and C7. This file calls them after fitting, takes the verdict with THE NUMBER THAT FAILS IT, and the cell comes out `FAILED`.
3. THE FLOORS: `floors_alongside()`, which calls the floors module and rewrites nothing. Next to every attribution number there are the CONSTANT NODE and the BLIND PRIOR, because on this bench whoever always answers `/move_group` has accuracy 1.000 on the runs with that target.

THE EXIT-CODE RULE, to be read before reading the numbers.
A FAILED cell is not an executor error: it is a result. So the executor exits 0 even when all cells are FAILED, and the verdict is in the rows. It exits 2 if the arguments do not hold together and 1 if it really breaks. The opposite would make the scheduler mark the cell as `failed`, and resuming would redo it forever.

THREE REFUSALS, before any computation.
The TIAGo Pro: any dataset whose name contains `pro` is refused, because in the screening it is the never-seen machine, kept out of every wave. The SIX sealed boots: out of training, validation and calibration, listed in `sealed.json` of the runs folder. The dataset is classified by the boot perimeter, not by its name (see `prepare`). RESERVED: blocks 173, 174 and 175 are in a separate bench and do not enter training, and on `C2_robot/P0` they are THREE real runs inside the dataset, not a note of principle.

HOW TO RUN IT, two ways.
Inside the campaign, because the worker imports it and calls `main(argv)`: the command line is the one the scheduler builds for the `name_free` arm, that is `--dataset --protocols --models --out --seeds`. This is why `--models` is accepted as a synonym of `--mechanism`: so the catalogue entries go into the model catalogue without touching a line of the scheduler or of the plan.
By hand, for a trial:
  python -m ros2_anomaly.orchestration.run_mechanisms \
      --dataset <campaign datasets>/C2_robot \
      --protocols P0 --mechanism M7b --out <output folder> --how-many 3 \
      --judged-fold <validation boots> \
      --training-folds <training boots>
  python -m ros2_anomaly.orchestration.run_mechanisms --check-catalogue

THE SCREENING. Six more things, each closing a way in which a cell could look valid without being so:
 1. THE CATALOGUE NAMES are resolved in one place, the `CATALOGUE_NAMES` table, bare and with the `mech_` prefix; `--check-catalogue` checks that every entry of the model catalogue with this executor resolves, because a name that does not resolve kills the cell in all its runs.
 2. THE SPLIT IS CHECKED HERE. Judged folds must be validation folds and training folds must be training folds, according to `configs/splits/screening_20261021.json`; without judged folds the cell is refused, instead of judging everything that is left.
 3. EVERY READ IS WATCHED. Judged runs whose reference breaks the rule come out FAILED without opening anything; reads made through `M7` go through the `M7.WATCH` hook, which refuses the sessions the phase does not admit; and every cell writes into `outcome.json` the TRACE of what it read to judge, to learn and to calibrate.
 4. THE POOL OF M12 AND M13 IS A WHITELIST: only the runs of the `--training-folds` boots. They are passed by the GENERIC ADAPTER (`_run_adapter`), the same for M12, M13 and the new mechanisms.
 5. THE OPERATING POINT: threshold at one alarm per system hour, calibrated on clean windows of training boots that the model did not use to learn (rule 2 of the screening), applied to the judged runs and to the baselines of the judged boots.
 6. THE EXIT CODES TELL THE TRUTH: a protocol the mechanism does not accept, a lever of the classic lane (min_tied, max_rows_fit, role) or a mechanism that chooses its runs itself exit with 2, not with 0 and no rows.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import os
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from ros2_anomaly import compat
from ros2_anomaly.config import CAMPAIGN_DIR, CONFIGS_DIR, REPO_ROOT, RUNS_DIR

DATASET_SIGNATURES = CAMPAIGN_DIR / "_signatures_dataset.json"
# Sealed.json of the runs folder is DERIVED from the boot perimeter (perimeter.sealed_json, written by the perimeter command line), with the historical configurations C1-C3 identical to those of the screening and one configuration per launch dataset. The copy in configs/splits/sealed.json holds the historical configurations only, without the launch datasets.
SEALED_JSON = RUNS_DIR / "sealed.json"

VERSION = "run_mechanisms 1.2  2026-10-21, screening"

# screening. The single screening split and the catalogue.
# The split is read from here and not from the command line: the command line is written by the plan, and the check exists precisely so as not to trust the plan.
SCREENING_SPLIT = CONFIGS_DIR / "splits" / "screening_20261021.json"
CATALOGUE = CONFIGS_DIR / "models" / "catalogue.yaml"

# The eight frozen seeds and the embargo come from the protocol module, which is where they are written: rewriting them here would mean two lists that can diverge.
from ros2_anomaly.orchestration import protocol as core  # noqa: E402
from ros2_anomaly.orchestration.launch import perimeter  # noqa: E402  (the single reader of the boot perimeter)

FROZEN_SEEDS = core.DECLARED_SEEDS
EMBARGO_PER_SIDE = core.EMBARGO_WINDOWS_PER_SIDE

# Reserved: three boots, in a separate bench. Block 173 is an orphan and carries no runs; 174 and 175 carry three, and they are inside `C2_robot/P0`, so without this filter they would get in.
# From the perimeter (block173, block174, block175)
RESERVED_BLOCKS = tuple(f"block{n}" for n in sorted(perimeter.numbers("reserved")))


# The mechanism modules, imported by full name: `module` in the registry is the bare file name.
MECHANISMS_PACKAGE = "ros2_anomaly.detectors.name_free.mechanisms"


def mechanism_module(name: str) -> str:
    """Dotted module of a mechanism named as in the catalogue, that is by the name of its file; a module name of the launch goes through compat."""
    new = compat.new_module_name(name)
    return new if new != name else f"{MECHANISMS_PACKAGE}.{name}"


def _mechanism_source(mech: Mechanism) -> Path:
    """The source file of a mechanism module, found without importing it (importing may load torch)."""
    spec = importlib.util.find_spec(mechanism_module(mech.module))
    if spec is None or not spec.origin:
        return Path(f"{mech.module}.py")
    return Path(spec.origin)


M7_MODULE = mechanism_module("M7_per_entity_quantiles")
M14_MODULE = mechanism_module("M14_shared_network")

if TYPE_CHECKING:
    import pandas as pd


# ===========================================================================
# THE REGISTRY. One entry per mechanism, and every field is something read in its code or in its card, not something assumed.
# ===========================================================================

@dataclass(frozen=True)
class Mechanism:
    id: str
    module: str                      # the file in the mechanisms package, without .py
    title: str
    route: str                         # "function" or "wrapper" (function or wrapper)
    call: str                        # the function or the main that is called
    deterministic: bool
    determinism_source: str
    condition: str                   # the name of the declared condition
    computed_where: str              # where the mechanism itself computes it
    primary_field: str | None        # the per-seed number, from its rows
    protocols: tuple[str, ...]      # which protocols it REALLY accepts (name read by the screening plan)
    hyperparameters: tuple[str, ...]
    note: str = ""
    # screening. How it chooses the runs: "exact" if it runs the list it receives, "first_n" if it takes the first N of ITS OWN list. M1 (`--limit`) and M3 (`--only`, and it reads the meta of all P0 runs) are the second case: with the validation runs of C1, the first nine by name are four of block 120, three of the training block 122 and two of the TEST block 123. Such a mechanism is refused before starting.
    run_selection: str = "exact"
    # How the operating point is computed: "adapter" (M12, M13 and the new ones), "m7" (M7 and M7b, with the window scorer below), or "not_computed", and then `operating_point_note` says why.
    operating_point: str = "not_computed"
    operating_point_note: str = ""


REGISTRY: dict[str, Mechanism] = {
    "M1": Mechanism(
        id="M1", module="M1_canonical_variation",
        title="name-free canonical model plus ranking by variation",
        route="wrapper", call="main(argv) with --output",
        deterministic=True,
        determinism_source="verdict of the eight, par. 2.1, column `det.`",
        condition="C1-C5, and C5 falls (invariance to renaming bit for bit) "
                  "plus C4 on 4 runs",
        computed_where="check_inner_state() and rename_check() inside "
                       "its main, written in the CSV files it leaves in --output",
        primary_field=None,
        protocols=("P0", "P1", "P3"),
        hyperparameters=("min_windows", "no_derived", "without_unseen",
                         "expected_bar"),
        note="it calls os.chdir(REPO) inside its main: this executor saves "
             "and restores the working folder, or the next cell would run "
             "elsewhere",
        run_selection="first_n",
        operating_point_note="REFUSED beforehand: it chooses the runs itself (`--limit` takes "
                             "the first N of its list) and would read the test"),
    "M2": Mechanism(
        id="M2", module="M2_local_density",
        title="normalisation by local density",
        route="wrapper", call="main(['cells', ...])",
        deterministic=False,
        determinism_source="it takes --seed and the DECISION changes in 3-5 runs out of "
                           "8 (verdict of the eight, par. 3)",
        condition="C2 independence from the missingness vector, C6, C7 invariance",
        computed_where="verify_C2(), verify_C6(), verify_C7() in its "
                       "own module",
        primary_field=None,
        protocols=("P0", "P1", "P3"),
        hyperparameters=("K", "alpha", "anchor", "anchors", "embargo"),
        note="its main has SUBCOMMANDS: it is called with 'cells' in front",
        operating_point_note="wrapper: the scores are in the files it writes, there is "
                             "no window score per (node, window) to "
                             "calibrate on a baseline"),
    "M3": Mechanism(
        id="M3", module="M3_shared_conformal",
        title="conformal calibration pooled across nodes",
        route="wrapper", call="main() without argv, through sys.argv",
        deterministic=False,
        determinism_source="the eight seeds are the cut points of the "
                           "calibration, not a generator",
        condition="C1 nodes of the pool, C3 CovGap of the calibration, C4 coverage "
                  "in the binomial interval",
        computed_where="gate_C2(), gate_C5() and the outcomes FAILED_C* "
                       "of one_cell()",
        primary_field=None,
        protocols=("P0",),
        hyperparameters=("alpha", "tf", "embargoes", "variants", "nodes_min"),
        note="its main does NOT take argv and the dataset is a positional "
             "argument: the wrapper sets sys.argv for it and puts it back",
        run_selection="first_n",
        operating_point_note="REFUSED beforehand: it reads the meta of all the P0 runs and "
                             "judges the first N (`--only`), so it would read the test"),
    "M4": Mechanism(
        id="M4", module="M4_graph_jump",
        title="jump with respect to the parent on the ROS graph",
        route="function", call="evaluate_run(dataset, run, manifest, phi, toll)",
        deterministic=True,
        determinism_source="verdict of the eight, par. 2.1, column `det.`",
        condition="seven gates, G1-G7",
        computed_where="evaluate_run() puts the outcome and the gates in the row",
        primary_field="rank_norm",
        protocols=("P0",),
        hyperparameters=("phi", "toll_fin"),
        note="its `dataset` is a NAME, not a path, and it resolves it under "
             "ROOT_DATA: if the dataset is elsewhere the cell declares itself not "
             "portable instead of running on other data",
        operating_point_note="attribution per run on the graph: no score per "
                             "(node, window) that could be calibrated on a baseline"),
    "M5": Mechanism(
        id="M5", module="M5_borrowed_correlation",
        title="borrowing the correlation only",
        route="function", call="run_scores(ds, meta_file, seeds)",
        deterministic=True,
        determinism_source="verdict of the eight, par. 2.1 `det.`; it sweeps the eight seeds "
                           "INSIDE, as cut points in two halves",
        condition="C2 stability of the calibration, C3 no degeneracy",
        computed_where="run_scores() returns the band of d2/p across the seeds and "
                       "the median weight",
        primary_field=None,
        protocols=("P0",),
        hyperparameters=("only_structure",),
        note="it also writes a CSV next to its own file, and that one is not "
             "moved: the cell carries the path",
        operating_point_note="run_scores reads the meta of the run and cannot score "
                             "a baseline against a support: it would need a function "
                             "in its module"),
    "M6": Mechanism(
        id="M6", module="M6_self_history",
        title="the node against its own history",
        route="function",
        call="one_run(dataset, protocol, run, manifest, run_fold, seed, "
             "pretext, symmetry, cache, min_columns)",
        deterministic=False,
        determinism_source="it takes --seeds and the verdict of the eight reports min/med/max "
                           "over eight",
        condition="C1 live pretext, C2 distinct ablation, C3 the null of the "
                  "node exists (share of judged nodes above 60%)",
        computed_where="one_run(...).conditions, field `outcome`",
        primary_field="judged_node_share",
        protocols=("P0", "P1", "P3"),
        hyperparameters=("without_pretext", "symmetry", "min_columns",
                         "without_embargo"),
        note="",
        operating_point_note="one_run has the window scores of the judged run, but "
                             "a baseline would need a fake meta: it would take a "
                             "function in its module"),
    "M7": Mechanism(
        id="M7", module="M7_per_entity_quantiles",
        title="quantiles inside the node, aggregator `max`",
        route="function",
        call="run_run(dataset, protocol, run, aggregator='max')",
        deterministic=True,
        determinism_source="mode `seeds` of its main: band across the eight seeds "
                           "zero, proved (card of M7, par. 3)",
        condition="gate() with five checks: G1 regime, G2 resolution "
                  "of the reference, G3 judged nodes and valid rows, G4 "
                  "no parameter tied to a name",
        computed_where="gate(diag), called inside run_run()",
        primary_field="normalized_rank",
        protocols=("P0", "P1", "P3"),
        hyperparameters=("aggregator", "with_gate_regime"),
        note="",
        operating_point="m7"),
    "M13": Mechanism(
        id="M13", module="M13_deep_few_shot",
        title="deep few shot: the network learns the space, the prototype does not",
        route="function",
        call="adapter: prepare_cell once, score_run per run, "
             "score_session for the threshold and the negatives",
        deterministic=True,
        determinism_source="torch.manual_seed plus an explicit generator for the "
                           "batches; the seed comes from the cell",
        condition="invariance to renaming, plus the selectivity of the "
                  "mask of absences under 0.5",
        computed_where="M12.gate() and rename_check() in M13",
        primary_field="auc_pr",
        # P4 is dropped. The robot_sim pool does not declare the blocks it comes from, so the surveillance cannot admit it.
        protocols=("P0", "P1"),
        hyperparameters=("approach", "alpha", "dim", "strata", "output",
                         "epochs", "lotto", "lr", "column_dropout",
                         "temperature", "margin", "exclude_target"),
        note="it is M12 with the deep embedding in place of the 43 weights: "
             "everything else is identical on purpose, so the difference between the "
             "two numbers is THE PRICE OF THE NETWORK and not the sum of ten "
             "differences. GPU lane.",
        operating_point="adapter"),
    "M12": Mechanism(
        id="M12", module="M12_few_shot",
        title="few shot: five approaches on a single frame",
        route="function",
        call="adapter: prepare_cell once, score_run per run, "
             "score_session for the threshold and the negatives",
        deterministic=True,
        determinism_source="explicit seed on all the learnt approaches; "
                           "the other two have no source of randomness",
        condition="invariance to renaming bit for bit, plus the selectivity "
                  "of the mask of absences under 0.5",
        computed_where="gate() and rename_check() inside M12_few_shot",
        primary_field="auc_pr",
        protocols=("P0", "P1"),
        hyperparameters=("approach", "alpha", "threshold", "hard_share", "k",
                         "steps", "lr", "margin", "exclude_target"),
        note="it comes from the two-phase scheme of the Dyson paper "
             "(DOI 10.1016/j.eswa.2026.131232). The purpose is BINARY: "
             "the node is anomalous, never which fault it is.",
        operating_point="adapter"),
    "M7b": Mechanism(
        id="M7b", module="M7_per_entity_quantiles",
        title="quantiles inside the node, aggregator `share_outside`",
        route="function",
        call="run_run(dataset, protocol, run, "
             "aggregator='share_outside')",
        deterministic=True,
        determinism_source="as M7: same module, same mode `seeds`",
        condition="the same gate() as M7, and gate G1 ALWAYS uses "
                  "the maximum aggregator here too, by a measured choice",
        computed_where="gate(diag), called inside run_run()",
        primary_field="normalized_rank",
        protocols=("P0", "P1", "P3"),
        hyperparameters=("aggregator", "with_gate_regime"),
        note="it is the mechanism recommended by the verdict of the eight: +0.1203 paired, "
             "30 runs out of 43, and 0.605 per process against 0.395 of the constant "
             "node",
        operating_point="m7"),
    "M8": Mechanism(
        id="M8", module="M8_guaranteed_ensemble",
        title="set output with a guarantee on the FDR",
        route="function",
        call="evaluate_run(dataset, protocol, run_id, alpha=..., "
             "procedure=..., train_fraction=..., r_max=..., "
             "episode_from=..., target=...)",
        deterministic=True,
        determinism_source="determinism_check() in its own module",
        condition="C1 arithmetic gate (rank 1 must be "
                  "reachable), C2 dependence, C3 the host channel comes out "
                  "intact",
        computed_where="arithmetic_gate() and the FAILED_* of evaluate_run()",
        primary_field="normalized_rank",
        protocols=("P0", "P1", "P3"),
        hyperparameters=("alpha", "procedure", "train_fraction", "r_max",
                         "episode_from"),
        note="it has no VUS-PR and must not have one: it sits downstream of the "
             "detection",
        operating_point_note="it emits a SET with a guarantee on the FDR, downstream of the "
                             "detection: it has no window score to calibrate"),
}

# The aliases: so `--models m7b`, `--models agn_M7b` and `--mechanism M7B` all reach the same entry. The `name_free_` prefix is added by the scheduler when it strips the catalogue id, and a name that is not recognised does NOT become a default: the cell is refused and says why.
ALIASES: dict[str, str] = {}
for _k in REGISTRY:
    for _a in (_k, _k.lower(), _k.upper(), f"name_free_{_k}", f"name_free_{_k.lower()}",
               f"m{_k[1:]}", f"m{_k[1:].lower()}"):
        ALIASES[_a.lower()] = _k
# THE CATALOGUE NAMES MUST RESOLVE, OR THE CELL DIES WITH CODE 2.
# Measured: the scheduler strips the `name_free_` prefix and passes `M12_hard_negative`, which was not in the table, and 193 cells came out «unknown mechanism». The mechanism is the same for all variants: what changes is the `approach` hyperparameter, which arrives through --hyper.
for _v in ("floor", "two_phase", "hard_negative", "siamese", "contrastive",
           "target_ablation"):
    ALIASES[f"m12_{_v}"] = "M12"
    ALIASES[f"name_free_m12_{_v}"] = "M12"
for _v in ("prototypical", "siamese", "contrastive", "target_ablation"):
    ALIASES[f"m13_{_v}"] = "M13"
    ALIASES[f"name_free_m13_{_v}"] = "M13"
ALIASES.update({"m12_few_shot": "M12", "few_shot": "M12",
                "m13_deep_few_shot": "M13", "deep_few_shot": "M13",
                "m7_quantiles": "M7", "m7b_quota": "M7b", "max": "M7"})

# screening. THE CATALOGUE NAMES, IN ONE PLACE.
# The scheduler strips the prefix with its `bare_name` (catalogue prefixes), so `share_outside` arrives from the plan, not `name_free_quantile_depth_share_outside`. A table that knows only the prefixed names kills the cells on the name: eight `mech_` out of nine would die in all their cells. Here every name goes in bare and prefixed, once, and `check_catalogue_names` checks that every entry of `models.yaml` with this executor resolves to the mechanism the entry declares (the model catalogue).
CATALOGUE_NAMES: dict[str, str] = {
    "share_outside": "M7b",
    "quantiles_max": "M7",
    "set_with_guarantee": "M8",
    "variation_canonical": "M1",
    "local_density": "M2",
    "conformal_in_common": "M3",
    "jump_on_graph": "M4",
    "correlation_borrowed": "M5",
    "self_history": "M6",
}
for _n, _k in CATALOGUE_NAMES.items():
    ALIASES[_n] = _k
    ALIASES[f"mech_{_n}"] = _k


# The public names of the models of the mechanism lanes (configs/models/catalogue.yaml), bare as the scheduler passes
# them: they are not built from the mechanism and its variant, so each one is listed with its mechanism.
PUBLIC_MODEL_NAMES: dict[str, str] = {
    "quantile_depth_share_outside": "M7b", "quantile_depth_max": "M7",
    "prototype_distance": "M12", "two_phase_prototypes": "M12", "two_phase_prototypes_hard_negatives": "M12",
    "two_phase_prototypes_triplet_weights": "M12", "two_phase_prototypes_contrastive_weights": "M12",
    "two_phase_prototypes_without_target_rows": "M12",
    "prototypical_network": "M13", "siamese_network": "M13", "contrastive_network": "M13",
    "siamese_without_target_rows": "M13",
    "masked_autoencoder_shared": "M14", "masked_autoencoder_rescaled": "M15", "masked_autoencoder_two_phase": "M16",
}


def resolve_name(name: str) -> str | None:
    """The registry key for a catalogue name, bare or prefixed."""
    n = str(name).strip()
    return ALIASES.get(n.lower()) or PUBLIC_MODEL_NAMES.get(n.removeprefix("name_free_"))


# ===========================================================================
# THE SIX PROVENANCE LINES
# ===========================================================================

def _git(*git_args: str) -> str:
    try:
        return subprocess.run(["git", *git_args], cwd=REPO_ROOT, capture_output=True,
                              text=True, timeout=60).stdout.strip()
    except Exception as err:                                # noqa: BLE001
        return f"not readable: {err}"


def _md5_file(p: Path) -> str:
    try:
        return hashlib.md5(p.read_bytes()).hexdigest()
    except Exception as err:                                # noqa: BLE001
        return f"not readable: {err}"


def _dataset_signature(ds: Path) -> dict:
    """The dataset fingerprint, from the file the campaign has already written.

    It is not recomputed: `_signatures_dataset.json` is where it lives, and two fingerprints computed in two different ways in the same table are exactly the trouble the fingerprint was meant to avoid.
    """
    try:
        all_signatures = json.loads(DATASET_SIGNATURES.read_text())
    except Exception as err:                                # noqa: BLE001
        return {"state": f"_signatures_dataset.json not readable: {err}"}
    entry = all_signatures.get(str(ds))
    if entry is None:
        return {"state": f"{ds} is not in {DATASET_SIGNATURES.name}: dataset not "
                         "registered, the fingerprint is NOT invented"}
    return {"state": "read", **entry, "source": str(DATASET_SIGNATURES)}


def _pooled_pot_in_source(mech: Mechanism) -> dict:
    """`pooled_pot` is forbidden, so it is CHECKED, not declared.

    The check is textual on the mechanism's source: if the word is not there, the policy cannot be that one. If it is there, the count goes into the row and someone must look at it: a word in the source is not yet a stacked threshold, and calling it one would be a false alarm.
    """
    p = _mechanism_source(mech)
    try:
        text = p.read_text(errors="replace")
    except Exception as err:                                # noqa: BLE001
        return {"state": f"source not readable: {err}"}
    n = text.count("pooled_pot")
    return {"state": "absent" if n == 0 else "cited in the source",
            "occurrences": n, "file": str(p)}


def provenance_lines(ctx: "Ctx") -> dict:
    """The six provenance lines, one per name, in every output."""
    mech = ctx.mech
    return {
        "1_dataset": {
            "path": str(ctx.dataset),
            "name": ctx.dataset.name,
            "fingerprint": _dataset_signature(ctx.dataset),
            "run_in_protocol": ctx.counts["run_in_protocol"],
            "excluded_sealed_runs": ctx.counts["sealed"],
            "excluded_reserved_runs": ctx.counts["reserved"],
            "run_outside_judged_folds": ctx.counts["outside_fold"],
            "judged_runs": len(ctx.run),
        },
        "2_protocol": {
            "requested": ctx.requested_protocols,
            "run": ctx.protocol,
            "accepted_from_mechanism": list(mech.protocols),
            "warning": ("on P0 the reference is an exact prefix of the "
                           "test, measured: every false alarm rate on P0 is an "
                           "in-sample number"),
        },
        "3_fold": {
            "training_folds": ctx.training_folds,
            "calibration_fold": ctx.calibration_folds,
            "judged_folds": ctx.judged_folds,
            # Which boots make the pool and which the threshold, and the split they were checked against
            "training_pool_folds": ctx.training_pool_folds,
            "fold_of_threshold": ctx.threshold_folds,
            "training_pool_runs": len(ctx.training_pool_runs),
            "discarded_training_pool_runs": ctx.discarded_training_pool_runs,
            "judged_runs_refused_for_reference": ctx.rejected_runs,
            "split": str(SCREENING_SPLIT),
            "embargo_windows_per_side": EMBARGO_PER_SIDE,
            "fold_source": "folds.json via train_all.load_fold, the only "
                            "right source: the fold is not derived from the name of the "
                            "block",
            "sealed": ctx.sealed_folds,
        },
        "4_threshold": {
            "policy": ctx.threshold_policy,
            "pooled_pot": "FORBIDDEN",
            "check_on_source": _pooled_pot_in_source(mech),
            "calibration": ("rule 2 of the screening: the threshold "
                         "is fixed on clean windows of TRAINING boots "
                         "that the model did not use to "
                         "learn, never on the judged boots. P0: the "
                         "baselines of the boots of the threshold; P1: the "
                         "stretch of the __test before the fault of their runs"),
            "operating_point": mech.operating_point,
            "note_operating_point": mech.operating_point_note,
        },
        "5_seed": {
            "frozen_seeds": list(FROZEN_SEEDS),
            "run_seeds": ctx.seeds,
            "deterministic": mech.deterministic,
            "determinism_source": mech.determinism_source,
            "primary_statistic": [core.PRIMARY_SEED_STATISTIC,
                                    *core.SIDE_SEED_STATISTICS],
            "rule": ("a deterministic mechanism runs ONCE and "
                       "declares it: eight copies of the same number inflate the "
                       "count without measuring anything"),
        },
        "6_commit": {
            "repo": str(REPO_ROOT),
            "commit": _git("rev-parse", "HEAD"),
            "file_dirty_in_repo": len([r for r in _git(
                "status", "--porcelain").splitlines() if r.strip()]),
            # md5 of the English source files of the mechanism and of this executor: the values belong to the English code, not to the frozen launch
            "md5_of_mechanism": _md5_file(_mechanism_source(mech)),
            "executor_dell_md5": _md5_file(Path(__file__).resolve()),
            "executor_version": VERSION,
            "route": mech.route,
            "call": mech.call,
        },
    }


# ===========================================================================
# WHICH RUNS. The three refusals are applied here, before any computation.
# ===========================================================================

@dataclass
class Ctx:
    mech: Mechanism
    dataset: Path
    protocol: str
    requested_protocols: list[str]
    out: Path
    seeds: list[int]
    run: list[str]
    fold_of: dict[str, str]
    target_of: dict[str, str]
    training_folds: list[str]
    calibration_folds: list[str]
    judged_folds: list[str]
    sealed_folds: list[str]
    counts: dict
    hyper: dict
    threshold_policy: str = (
        "screening: one alarm per system hour; absolute threshold "
        "(fold_thresholds.calibrate, policy per_absolute_fold) on the clean windows of "
        "training boots that the model did not use to learn; "
        "window score = maximum over the nodes that do not abstain")
    note: list[str] = field(default_factory=list)
    # The split, the bench and what follows from them.
    split: dict = field(default_factory=dict)
    training_pool_folds: list[str] = field(default_factory=list)
    threshold_folds: list[str] = field(default_factory=list)
    training_pool_runs: list[str] = field(default_factory=list)
    discarded_training_pool_runs: dict = field(default_factory=dict)
    calibration_runs: list[str] = field(default_factory=list)
    rejected_runs: dict = field(default_factory=dict)
    reference_of: dict = field(default_factory=dict)
    test_of: dict = field(default_factory=dict)
    boot_of_session: dict = field(default_factory=dict)
    baselines_of_boot: dict = field(default_factory=dict)
    machine_of_boot: dict = field(default_factory=dict)
    admitted: dict = field(default_factory=dict)
    device: str = "auto"
    outputs: dict = field(default_factory=dict)
    # The placeholder of the new meter, None without it, and the model name as the scheduler passed it
    meter: str | None = None
    model_name: str = ""

    def role_of(self, boot: str | None) -> str:
        """The role of a boot in the screening split."""
        for role in ("training", "validation", "test"):
            if boot in set(self.split.get(role) or ()):
                return role
        return "outside the split"


def _sealed(dataset: Path) -> tuple[set[str], set[str]]:
    """The sealed runs and boots, from `sealed.json` and not from memory.

    Sealed.json is DERIVED from the boot perimeter file (perimeter.sealed_json), with the historical configurations C1-C3 identical to those of the screening. The sealed runs are ALWAYS returned, even with the seal: the caller checks that they never sit in training or calibration and judges them only with the seal verified (decision 5).
    """
    try:
        d = json.loads(SEALED_JSON.read_text())
    except Exception as err:                                # noqa: BLE001
        raise SystemExit(f"{SEALED_JSON} not readable: {err}. Without "
                         "the list of the sealed boots nothing runs, "
                         "because the risk is measuring the confirmation")
    cfg = (d.get("configurations") or {}).get(dataset.name)
    if cfg is None:
        raise SystemExit(f"{dataset.name} is not in {SEALED_JSON.name}: it is not "
                         "known which boots are sealed, and it is not guessed")
    return ({str(r["run_id"]) for r in cfg.get("run", ())},
            {str(f) for f in cfg.get("fold", ())})


def _read_split(dataset: Path) -> dict:
    """The screening split for this dataset, from the single file.

    The scheduler refuses only the cells labelled test and does not look at which boots the executor reads: the pool of M12 and M13 could contain the test of the split, with the cell labelled validation. Here the folds of the command line are compared with the file, and a misplaced fold stops the cell.
    """
    try:
        d = json.loads(SCREENING_SPLIT.read_text())
    except Exception as err:                                # noqa: BLE001
        raise SystemExit(f"{SCREENING_SPLIT} not readable: {err}. "
                         "Without the split it is not known what is test")
    entry = (d.get("dataset") or {}).get(dataset.name)
    if entry is None:
        raise SystemExit(f"{dataset.name} is not in {SCREENING_SPLIT.name}: "
                         "a split that is not there is not guessed")
    return {k: [str(x) for x in (entry.get(k) or ())]
            for k in ("training", "validation", "test")}


def _raw_meta(dataset: Path, protocol: str, run: str) -> dict:
    """The meta of a run, read without going through M7's hook.

    Only `prepare` reads it, and only for runs of the judged, pool and threshold boots: the meta of the test are not opened.
    """
    m = json.loads((dataset / protocol / run / "meta.json").read_text())
    # The reference of the cell, on P1. The worker imports the module only for the P1 cells of the launch, so it is looked up in sys.modules under the name it is imported with.
    if "ros2_anomaly.orchestration.launch.p1_reference" in sys.modules:
        m = sys.modules["ros2_anomaly.orchestration.launch.p1_reference"].apply(m, dataset, protocol, run)
    return m


def _name(session: str) -> str:
    """The session name as it appears in `datasets/<ds>/sessions`."""
    return Path(str(session)).name


def reference_admitted(ctx: Ctx, run: str, ref: str, role: str
                       ) -> tuple[bool, str]:
    """Whether the reference declared by a run's meta may be read.

    Rule 1 of the screening. On P0 the reference is the `__pre` of the run itself. On P1 in simulation it is the baseline of ANOTHER boot, which must be a training boot (leave-one-boot-out, contract T02 and T06); on the robot it is the baseline of the SAME boot. Anything else (a P3 or P4 pool, a sealed, reserved, test or validation baseline) is not read. Measured on the meta of C1/P1: of the 25 training runs 4 point to a sealed baseline, 3 to the test and 6 to validation; of the 9 validation runs 2 point to the test. `role` is "judged", "pool" or "threshold": for the pool the baseline must belong to a pool boot, because a baseline of the threshold boots read to learn would no longer be out of sample.
    """
    run_boot = ctx.fold_of.get(run)
    if ref == f"{run}__pre":
        return True, "the __pre of the run itself"
    ref_boot = ctx.boot_of_session.get(ref)
    if ref_boot is None:
        return False, (f"{ref} is not a session of the development boots "
                       "(a pool, a sealed boot or the reserved)")
    if not ref.endswith("__baseline"):
        return False, f"{ref} is neither the __pre of the run nor a baseline"
    if str(ctx.machine_of_boot.get(run_boot, "")).startswith("simulation"):
        if ref_boot == run_boot:
            return False, (f"{ref} is of the same boot: in simulation "
                           "P1 wants the baseline of ANOTHER boot")
        admitted = (set(ctx.training_pool_folds) if role == "calibration_pool"
                    else set(ctx.training_pool_folds) | set(ctx.threshold_folds))
        if ref_boot not in admitted:
            return False, (f"{ref} is of {ref_boot}, a boot of "
                           f"{ctx.role_of(ref_boot)}"
                           + (" and outside the pool" if role == "calibration_pool" else "")
                           + ": in simulation the reference must be a "
                           "training baseline")
        return True, f"baseline of {ref_boot}, a training boot"
    if ref_boot != run_boot:
        return False, (f"{ref} is of {ref_boot}: on the robot P1 is the baseline "
                       "of the same boot")
    return True, "baseline of the same boot (robot)"


def prepare(mech: Mechanism, dataset: Path, protocol: str,
            requested_protocols: list[str], out: Path, seeds: list[int],
            training_folds: list[str], calibration_folds: list[str],
            judged_folds: list[str], hyper: dict,
            single_run: str | None, how_many: int) -> Ctx:
    # Decision 4: no guard on the name. The dataset is classified by the perimeter: «rifiutato» (the Pro, or launch blocks outside the registry, or a registry superseded or changed) stops here.
    is_launch = perimeter.require_admitted(dataset, f"run_mechanisms {dataset.name}") == "launch"
    if is_launch:
        perimeter.require_complete(False, f"run_mechanisms on {dataset.name}")
    if not (dataset / protocol).is_dir():
        raise SystemExit(f"protocol missing: {dataset / protocol}")

    # WITHOUT JUDGED FOLDS THE CELL IS REFUSED. Otherwise everything left after removing sealed and reserved runs would be judged, that is also the training and the test of the split, and the row would merely write it down. A cell that does not say what it judges does not judge.
    if not judged_folds:
        raise SystemExit(
            "no judged fold (--judged-folds empty): what is left is not "
            "judged, it is refused. The plan must say which "
            "boots the cell judges")
    split = _read_split(dataset)
    judged_set, train_set, calib_set = set(judged_folds), set(training_folds), set(calibration_folds)
    outside_validation = sorted(judged_set - set(split["validation"]))
    if outside_validation:
        raise SystemExit(
            f"judged folds outside the validation of the split: "
            f"{outside_validation} ({', '.join(sorted({_role(split, f) for f in outside_validation}))}). "
            "The screening judges the validation only; the test is opened by the "
            "final launch, with its seal")
    outside_training = sorted((train_set | calib_set) - set(split["training"]))
    if outside_training:
        raise SystemExit(
            f"training or calibration folds outside the training "
            f"of the split: {outside_training}. The pool and the threshold come only "
            "from training boots (rule 2 of the screening)")
    if judged_set & (train_set | calib_set):
        raise SystemExit(f"boots both judged and of training: "
                         f"{sorted(judged_set & (train_set | calib_set))}")

    from ros2_anomaly.pipeline import train_all                                           # noqa: PLC0415
    fold_of = train_all.load_folds(dataset)
    # On the launch datasets a P1 cell that reads a run whose reference is the baseline of a boot outside development is refused (perimeter.p1_forbidden)
    if is_launch and protocol == "P1":
        perimeter.check_p1(dataset, run=[r for r, f in fold_of.items() if f in judged_set | train_set | calib_set])
    man = json.loads((dataset / "manifest.json").read_text())["runs"]
    target_of = {k: str(v.get("target_name", "")) for k, v in man.items()}

    all_runs = sorted(p.name for p in (dataset / protocol).iterdir()
                      if (p / "meta.json").is_file())
    sealed_runs, sealed_fold_set = _sealed(dataset)
    # decision 5: the sealed boots NEVER in training or calibration, and judged only with the seal verified
    if (train_set | calib_set) & sealed_fold_set:
        raise SystemExit(f"sealed boots in training or calibration: {sorted((train_set | calib_set) & sealed_fold_set)}")
    judged_sealed = judged_set & sealed_fold_set
    if judged_sealed:
        perimeter.require_seal(f"run_mechanisms: sealed boots judged {sorted(judged_sealed)}")
    sealed_inside = [r for r in all_runs if r in sealed_runs]
    reserved = [r for r in all_runs if any(b in r for b in RESERVED_BLOCKS)]
    rest = [r for r in all_runs if (r not in sealed_runs or fold_of.get(r) in judged_sealed) and r not in reserved]

    judged_list = list(judged_folds)
    requested_missing = [f for f in judged_list if f not in set(fold_of.values())]
    run = [r for r in rest if fold_of.get(r) in judged_set]
    outside_fold = len(rest) - len(run)

    if single_run:
        if single_run not in run:
            raise SystemExit(
                f"--run {single_run} is not among the {len(run)} judgeable runs: either "
                "it is sealed, or it is of the reserved, or it is in another fold. "
                "It is not run, so as not to measure what must not be measured")
        run = [single_run]
    if how_many:
        run = run[:how_many]

    # No sealed fold may end up in training or calibration: it is the constraint that keeps the confirmation standing, and it is checked here instead of trusting whoever wrote the command line.
    for name, fold_list in (("training", training_folds),
                            ("calibration", calibration_folds),
                            ("judged", judged_list)):
        bad = sorted(set(fold_list) & sealed_fold_set)
        if bad and name != "judged":
            raise SystemExit(
                f"the boots {bad} are SEALED and were put "
                f"in {name}: they are the confirmation and stay out of training, "
                "validation and calibration")
        if bad and name == "judged":
            raise SystemExit(
                f"the boots {bad} are SEALED: judging them "
                "needs the flag of the engine, the SEAL.json of the wave and the "
                "row in TEST_OPENINGS.txt, and they are not here")

    # THE BENCH OF THE DEVELOPMENT BOOTS, from the protocol module and not from the names: the baselines do not have their fold written in the dataset, and the boot map resolves them. Sealed and reserved boots stay out, which is the default of the contract: a session that is not here is never read.
    bench = core.load_boots(dataset)
    boot_of_session: dict[str, str] = {}
    sessions_of_boot: dict[str, set] = {}
    runs_of_boot: dict[str, set] = {}
    for a in bench.boots:
        sessions_of_boot[a.name] = set(a.sessions())
        runs_of_boot[a.name] = set(a.run)
        for s in a.sessions():
            boot_of_session[s] = a.name

    training_pool_folds = [f for f in training_folds if f not in calib_set]
    threshold_folds = list(calibration_folds) or list(training_folds)

    ctx = Ctx(mech=mech, dataset=dataset, protocol=protocol,
              requested_protocols=requested_protocols, out=out, seeds=seeds,
              run=run, fold_of=fold_of, target_of=target_of,
              training_folds=list(training_folds),
              calibration_folds=list(calibration_folds), judged_folds=judged_list,
              sealed_folds=sorted(sealed_fold_set),
              counts={"run_in_protocol": len(all_runs),
                      "sealed": len(sealed_inside),
                      "reserved": len(reserved),
                      "outside_fold": outside_fold},
              hyper=dict(hyper), split=split, training_pool_folds=training_pool_folds,
              threshold_folds=threshold_folds, boot_of_session=boot_of_session,
              baselines_of_boot={a.name: tuple(a.baseline)
                                 for a in bench.boots},
              machine_of_boot={a.name: a.machine for a in bench.boots})

    # THE REFERENCES OF THE JUDGED RUNS, from their meta. A run whose reference breaks rule 1 is not opened: it comes out FAILED with the reason, and the cell says so instead of reading a test session.
    for r in list(run):
        meta = _raw_meta(dataset, protocol, r)
        ref = _name(meta.get("baseline_session", ""))
        ctx.reference_of[r] = ref
        ctx.test_of[r] = _name(meta.get("input_session")
                               or meta.get("test_session") or "")
        ok, reason = reference_admitted(ctx, r, ref, "judged")
        if not ok:
            ctx.rejected_runs[r] = reason
    ctx.run = [r for r in run if r not in ctx.rejected_runs]
    if not ctx.run:
        raise SystemExit(
            "no judgeable run: "
            + (f"all the {len(run)} runs have their reference outside the rule "
               f"({'; '.join(f'{k}: {v}' for k, v in list(ctx.rejected_runs.items())[:3])})"
               if run else "the judged folds have no runs in this "
               "protocol"))

    # THE POOL WHITELIST and the threshold runs on P1: runs of the training boots, with sealed and reserved already out, whose reference is within the rule.
    for r in rest:
        f = fold_of.get(r)
        if f not in set(training_pool_folds) | set(threshold_folds):
            continue
        meta = _raw_meta(dataset, protocol, r)
        ref = _name(meta.get("baseline_session", ""))
        if f in set(training_pool_folds):
            ok, reason = reference_admitted(ctx, r, ref, "calibration_pool")
            if ok:
                ctx.training_pool_runs.append(r)
            else:
                ctx.discarded_training_pool_runs[r] = reason
        if f in set(threshold_folds):
            ok, _ = reference_admitted(ctx, r, ref, "threshold")
            if ok:
                ctx.calibration_runs.append(r)
                ctx.test_of[r] = _name(meta.get("input_session")
                                       or meta.get("test_session") or "")

    # THE SESSIONS AND RUNS ADMITTED PER PHASE, that is what the surveillance hook lets open. Adaptation: the pool boots. Threshold: the training boots (the support of a threshold baseline is the `__pre` of a run of its boot). Judgment: the judged boots, plus on P1 the training baselines that act as references in simulation.
    def _sessions(boots) -> set:
        return set().union(*(sessions_of_boot.get(a, set()) for a in boots)) \
            if boots else set()

    def _runs(boots) -> set:
        return set().union(*(runs_of_boot.get(a, set()) for a in boots)) \
            if boots else set()

    all_training = set(training_pool_folds) | set(threshold_folds)
    training_baselines = {b for a in all_training for b in ctx.baselines_of_boot.get(a, ())}
    ctx.admitted = {
        "adaptation": (_sessions(training_pool_folds), _runs(training_pool_folds)),
        "calibration": (_sessions(all_training), _runs(all_training)),
        "judgement": (_sessions(judged_set) | (training_baselines if protocol != "P0"
                                              else set()), _runs(judged_set)),
    }

    if reserved:
        ctx.note.append(
            f"RESERVED: {len(reserved)} runs of blocks 174 and 175 are inside "
            f"{dataset.name}/{protocol} and they are EXCLUDED ({', '.join(reserved)}). "
            "The measures of the screening wave that say 45 non-sealed "
            "runs contain all three of them: the comparison with those numbers "
            "must be made knowing it")
    if requested_missing:
        ctx.note.append(f"folds requested and missing from the dataset: "
                        f"{requested_missing}")
    if ctx.rejected_runs:
        ctx.note.append(
            f"{len(ctx.rejected_runs)} judged runs with the reference outside the "
            f"rule, FAILED without opening them: "
            + "; ".join(f"{k}: {v}" for k, v in ctx.rejected_runs.items()))
    if ctx.discarded_training_pool_runs:
        ctx.note.append(
            f"{len(ctx.discarded_training_pool_runs)} training runs outside the pool "
            "because of the reference: "
            + "; ".join(f"{k}: {v}" for k, v in
                        list(ctx.discarded_training_pool_runs.items())[:6]))
    if protocol not in mech.protocols:
        ctx.note.append(
            f"{mech.id} accepts {list(mech.protocols)} and the requested protocol "
            f"is {protocol}: the cell runs only if the mechanism "
            "supports it, and this is why it stops here")
    return ctx


def _role(split: dict, boot: str) -> str:
    for role in ("training", "validation", "test"):
        if boot in set(split.get(role) or ()):
            return role
    return "outside the split"


# ===========================================================================
# THE SURVEILLANCE OF READS.
# ===========================================================================

class _Surveillance:
    """Every session and every meta read through `M7` in a phase goes through here.

    It is put into the `M7.WATCH` hook for the duration of the phase and removed on exit, even if the phase breaks. What the phase does not admit raises PermissionError BEFORE the file is opened, and what it admits is counted: the cell's trace is this count, not a statement of the mechanism. The new mechanisms (M14, M15, M16) must read sessions with `M7.load_session` and meta with `M7.read_meta`, or their reads are not seen here.

    M7 calls the methods `session`, `run`, `admitted_session` and `admitted_run` on the hook by name, so these four keep their names.
    """

    def __init__(self, ctx: Ctx, phase: str):
        self.phase = phase
        self.admitted_sessions, self.admitted_runs = ctx.admitted[phase]
        self.read: set[str] = set()
        self.runs_read: set[str] = set()
        self.refused: list[str] = []
        self._m7 = None
        self._previous = None

    def admitted_session(self, name: str) -> bool:
        return name in self.admitted_sessions

    def admitted_run(self, name: str) -> bool:
        return name in self.admitted_runs

    def session(self, name: str) -> None:
        if name not in self.admitted_sessions:
            self.refused.append(name)
            raise PermissionError(
                f"phase {self.phase}: the session {name} is not admitted (test, "
                "sealed, reserved or outside the role of this phase)")
        self.read.add(name)

    def run(self, name: str) -> None:
        if name not in self.admitted_runs:
            self.refused.append(name)
            raise PermissionError(
                f"phase {self.phase}: the run {name} is not admitted")
        self.runs_read.add(name)

    def __enter__(self) -> "_Surveillance":
        self._m7 = importlib.import_module(M7_MODULE)
        self._previous = getattr(self._m7, "WATCH", None)
        self._m7.WATCH = self
        return self

    def __exit__(self, *_exc) -> bool:
        self._m7.WATCH = self._previous
        return False


# ===========================================================================
# THE EXECUTORS. Each one returns (rows, cases): the rows go into cells.csv, the cases feed the attribution floors.
# ===========================================================================

@dataclass
class Case:
    """An attribution case: one run, the true culprit, the ranking."""
    run: str
    raw_target: str
    named: str | None
    abstained: bool
    scores: dict[str, float] | None
    candidates: list[str] | None


def _module(mech: Mechanism):
    return importlib.import_module(mechanism_module(mech.module))


# THE SIX FIELDS THAT BELONG TO THE EXECUTOR, and no mechanism may overwrite them.
# Measured on the six runs of C2_robot: M4 emits `outcome='NOT_JUDGEABLE'` and the copy wrote it over the normalised verdict, so the `outcome` column of cells.csv carried three different vocabularies (`ok`, `FAILED`, `NOT_JUDGEABLE`) and the count of ok cells held up by luck. The same was true for M5 and M6, which also have their own `outcome`. M7 did not suffer from it (explicit list of fields) and neither did M8 (it excluded `outcome` by hand). The mechanism's word is NOT thrown away: it goes into `outcome_mechanism`, which is where its vocabulary is read.
OWN_FIELDS = ("run", "outcome", "condition", "reason", "number_that_fails",
              "seconds")
# The mechanism's fields that carry its vocabulary are kept with the `_mechanism` suffix: its word and its explanation are where the gate numbers are, and M4 writes them inside `reason` as text. Dropping them to protect the executor's columns meant losing the failing number, which is the opposite of the obligation.
KEEP_WITH_SUFFIX = ("outcome", "reason", "condition", "number_that_fails")
# The cap on the value: M4 emits `_series`, a tuple with the score of every node of every variant. Inside a CSV cell that is 90 KB per row and the file becomes unreadable. Its fingerprint is kept, not its content, and the row says it was truncated instead of truncating silently.
VALUE_CAP_CHARS = 600


def _copy_fields(row: dict, source: dict) -> dict:
    truncated = []
    for k, v in source.items():
        if isinstance(v, (list, dict, tuple, set)):
            continue
        if k in OWN_FIELDS:
            if k in KEEP_WITH_SUFFIX:
                row[f"{k}_mechanism"] = v
            continue
        if len(str(v)) > VALUE_CAP_CHARS:
            truncated.append(k)
            row[k] = (f"[cut at {VALUE_CAP_CHARS} characters, "
                      f"md5 {hashlib.md5(str(v).encode()).hexdigest()[:12]}] "
                      + str(v)[:VALUE_CAP_CHARS])
            continue
        row[k] = v
    if truncated:
        row["truncated_fields"] = ",".join(sorted(truncated))
    return row


def _keep_cwd(fun, *a, **k):
    """M1 calls os.chdir inside its main. The working directory is always restored."""
    previous_cwd = Path.cwd()
    try:
        return fun(*a, **k)
    finally:
        try:
            os.chdir(previous_cwd)
        except Exception:                                      # noqa: BLE001
            pass


def _run_m7(ctx: Ctx, seed: int, aggregator: str):
    """M7 and M7b: per-run function, gate inside, deterministic."""
    M = _module(ctx.mech)
    rows, cases = [], []
    # M7's reads go through the surveillance, and what it opens to judge ends up in the trace.
    with _Surveillance(ctx, "judgement") as sv_g:
        for i, r in enumerate(ctx.run, 1):
            t0 = time.time()
            try:
                res = M.run_run(ctx.dataset, ctx.protocol, r,
                                   aggregator=aggregator)
            except Exception as e:                                 # noqa: BLE001
                rows.append({"run": r, "outcome": "FAILED",
                             "condition": ctx.mech.condition,
                             "reason": f"{type(e).__name__}: {e}",
                             "number_that_fails": "",
                             "seconds": round(time.time() - t0, 2)})
                print(f"  {i:3d}/{len(ctx.run)} {r[-44:]:46s} FAILED   "
                      f"{type(e).__name__}: {e}", flush=True)
                continue
            c = dict(res["cell"])
            tab = res["node"]
            row = {"run": r, "outcome": ("ok" if c["outcome"] == "ok" else "FAILED"),
                   "condition": ctx.mech.condition,
                   "reason": c.get("reason", ""),
                   # THE NUMBER THAT FAILS IT, not just the name of the gate: a FAILED cell without its number cannot be repaired.
                   "number_that_fails": json.dumps(
                       {k: c.get(k) for k in ("m_ref_windows", "n_judged_nodes",
                                              "valid_row_share",
                                              "share_outside_max_A",
                                              "parameters_bound_to_name")},
                       default=str),
                   "seconds": c.get("seconds")}
            for k in ("fold", "anomaly", "target_name", "present_target",
                      "judged_target", "n_test_nodes", "n_judged_nodes",
                      "target_rank", "n_tied", "top1",
                      "n_ref_windows", "n_test_windows", "n_anomalous_windows",
                      "n_columns", "version",
                      # THE GATE COUNTERS, as columns and not only inside `number_that_fails`. They are the fields that `CONDITIONS_MECHANISMS['M7b']` in the conditions module declares for G1-G4, and without them the second check comes out `internal_condition_not_verifiable` on every row: measured, 54 conditions without their counter on a cell of 9 runs. An independent gate that does not find its number is not a gate.
                      "share_outside_max_A", "m_ref_windows", "valid_row_share",
                      "parameters_bound_to_name", "resolution_p"):
                row[k] = c.get(k)
            m = c.get("n_judged_nodes") or 0
            row["normalized_rank"] = (float(c["target_rank"]) / m
                                         if m and c.get("target_rank") not in
                                         (None, "", float("nan")) and
                                         str(c.get("target_rank")) != "nan"
                                         else None)
            rows.append(row)
            if row["outcome"] == "ok" and len(tab):
                judged_rows = tab[tab["abstained"] == 0]
                scores = {str(n): float(p) for n, p in
                          zip(judged_rows["node"], judged_rows["score"])
                          if p == p}
                top = (max(scores, key=scores.get) if scores else None)
                cases.append(Case(run=r, raw_target=ctx.target_of.get(r, ""),
                                  named=top, abstained=not scores,
                                  scores=scores or None,
                                  candidates=sorted(scores) or None))
            print(f"  {i:3d}/{len(ctx.run)} {r[-44:]:46s} "
                  f"{row['outcome']:7s} judged {c.get('n_judged_nodes')}"
                  f"/{c.get('n_test_nodes')}  rank {c.get('target_rank')}  "
                  f"{c.get('seconds')} s  {row['reason']}", flush=True)

    # THE OPERATING POINT of M7 and M7b, with the same window operator and the same embargo as M12 (`_M7Scorer`). The rows above stay those of `M7.run_run`, with their rank and their gate; the `po_*` fields sit next to them.
    iface = _M7Scorer(aggregator)
    state = iface.prepare_cell(ctx.dataset, ctx.protocol,
                                training_run=None, seed=seed)
    results: dict = {}
    with _Surveillance(ctx, "judgement") as sv_p:
        for r in ctx.run:
            try:
                results[r] = iface.score_run(state, ctx.dataset,
                                                 ctx.protocol, r)
            except Exception as e:                             # noqa: BLE001
                results[r] = {"run": r, "outcome": f"{type(e).__name__}: {e}",
                              "table": None, "read_sessions": []}
    po = _operating_point(ctx, iface, state, results, set(), set())
    for row in rows:
        row.update(po["per_run"].get(row["run"], {}))
    judged_read = sorted({r.get("run") for r in rows
                          if r.get("run") in sv_g.runs_read})
    ctx.outputs[seed] = {
        "trace": {
            "judged_runs": judged_read,
            "adaptation_sessions": [],
            "calibration_sessions": sorted(po["calibration_sessions"]),
            "judged_sessions": sorted(sv_g.read | sv_p.read
                                         | po["sessions_negative"]),
        },
        "operating_point": po["synthesis"],
        "counters": {
            "n_judged_runs": len(ctx.run),
            "n_judged_runs_read": len(judged_read),
            "n_runs_refused_for_reference": len(ctx.rejected_runs),
            "reads_refused_from_watch": len(sv_g.refused)
            + len(sv_p.refused),
            "calibration_seconds": po["synthesis"]["calibration_seconds"],
            "seconds_negative": po["synthesis"]["seconds_negative"],
        },
    }
    # With the meter placeholder, the pool and the score file
    _meter_output(ctx, seed, iface, state, results)
    return rows, cases


def _run_m8(ctx: Ctx, seed: int):
    """M8: per-run function, arithmetic gate inside, deterministic."""
    M = _module(ctx.mech)
    targets = M.targets(ctx.dataset)
    kw = dict(alpha=float(ctx.hyper.get("alpha", 0.1)),
              procedure=str(ctx.hyper.get("procedure", "by")),
              train_fraction=float(ctx.hyper.get("train_fraction", 0.5)),
              r_max=int(ctx.hyper.get("r_max", 10 ** 6)),
              episode_from=str(ctx.hyper.get("episode_from", "detected")),
              only_gate=bool(ctx.hyper.get("only_gate", False)))
    rows, cases = [], []
    for i, r in enumerate(ctx.run, 1):
        t0 = time.time()
        try:
            row_m8 = M.evaluate_run(ctx.dataset, ctx.protocol, r,
                                  target_name=targets.get(r), **kw)
        except Exception as e:                                 # noqa: BLE001
            rows.append({"run": r, "outcome": "FAILED",
                         "condition": ctx.mech.condition,
                         "reason": f"{type(e).__name__}: {e}",
                         "number_that_fails": "",
                         "seconds": round(time.time() - t0, 2)})
            print(f"  {i:3d}/{len(ctx.run)} {r[-44:]:46s} FAILED   "
                  f"{type(e).__name__}: {e}", flush=True)
            continue
        outcome_m8 = str(row_m8.get("outcome", ""))
        # THE NAMES ARE THOSE M8 REALLY EMITS: in `evaluate_run` they are `r_episode`, `n_median_cal`, `c1_rank1_bar`, `c1_floor`, `c3_intact_channel`, not `r`, `n_cal`, `barra_rango1`, `pavimento_fisher`, `c3_canale_identico`. With the wrong names `number_that_fails` comes out all `null` precisely on the FAILED cells, and the obligation «FAILED with the number that fails it» is met only by the side columns and not by the field someone reads.
        # So: EVERY gate field the row carries is taken, plus the text with which the mechanism itself explains the failure.
        numbers = {k: v for k, v in row_m8.items()
                   if (str(k).startswith(("c1_", "c2_", "c3_"))
                       or k in ("r_episode", "n_median_cal",
                                "m_candidates_episode", "m_candidates",
                                "cardinality", "n_reference_windows"))
                   and not isinstance(v, (list, dict))}
        explanation = " | ".join(str(row_m8[k]) for k in
                                 ("c1_reason", "c2_reason", "reason_coverage")
                                 if str(row_m8.get(k) or "").strip())
        row = {"run": r,
               "outcome": ("ok" if outcome_m8 == "OK" else "FAILED"),
               "condition": ctx.mech.condition,
               "reason": ("" if outcome_m8 == "OK"
                          else f"{outcome_m8}: {explanation}" if explanation else outcome_m8),
               "number_that_fails": json.dumps(numbers, default=str),
               "seconds": round(time.time() - t0, 2)}
        _copy_fields(row, row_m8)
        row["fold"] = ctx.fold_of.get(r)
        rows.append(row)
        # M8 does not carry node names in the row: the ranking cannot be rebuilt from here, so the case is built with the minimal candidates only and the floor declares it. A ranking the mechanism did not emit is not invented.
        cases.append(Case(run=r, raw_target=str(targets.get(r) or ""),
                          named=None, abstained=True, scores=None,
                          candidates=None))
        print(f"  {i:3d}/{len(ctx.run)} {r[-44:]:46s} {row['outcome']:7s} "
              f"{outcome_m8:22s} cardinality {row_m8.get('cardinality')}"
              f"/{row_m8.get('m_candidates')} rank "
              f"{row_m8.get('normalized_rank')}"
              + (f"\n        {'fails' if row['outcome'] == 'FAILED' else 'note'}"
                 f": {explanation}" if explanation else ""), flush=True)
    return rows, cases


def _run_m6(ctx: Ctx, seed: int):
    """M6: per-run function, with the shared cache of pretexts."""
    M = _module(ctx.mech)
    manifest = json.loads((ctx.dataset / "manifest.json").read_text())
    folds = json.loads((ctx.dataset / "folds.json").read_text())
    run_fold = {r: f for f, rr in folds.items() for r in rr}
    cache: dict = {}
    rows, cases = [], []
    for i, r in enumerate(ctx.run, 1):
        t0 = time.time()
        try:
            e = M.one_run(ctx.dataset, ctx.protocol, r, manifest, run_fold,
                          seed, not bool(ctx.hyper.get("without_pretext", False)),
                          str(ctx.hyper.get("symmetry", "rotation")), cache,
                          int(ctx.hyper.get("min_columns", M.MIN_COLUMNS)))
        except Exception as exc:                               # noqa: BLE001
            rows.append({"run": r, "seed": seed, "outcome": "FAILED",
                         "condition": ctx.mech.condition,
                         "reason": f"{type(exc).__name__}: {exc}",
                         "number_that_fails": "",
                         "seconds": round(time.time() - t0, 2)})
            print(f"  [{seed}] {i:3d}/{len(ctx.run)} {r[-40:]:42s} FAILED  "
                  f"{exc}", flush=True)
            continue
        c = dict(e.conditions)
        row = {"run": r, "seed": seed,
               "outcome": ("ok" if str(c.get("outcome", "")).lower() in
                         ("ok", "valid") else "FAILED"),
               "condition": ctx.mech.condition,
               "reason": str(c.get("why", "") or c.get("outcome", "")),
               "number_that_fails": json.dumps(
                   {k: c.get(k) for k in
                    ("n_judged_nodes", "n_test_nodes", "r2_outside_fold",
                     "r_chosen", "c1_pretext")}, default=str),
               "seconds": round(time.time() - t0, 2)}
        _copy_fields(row, c)
        n_g, n_t = c.get("n_judged_nodes") or 0, c.get("n_test_nodes") or 0
        row["judged_node_share"] = (n_g / n_t) if n_t else None
        row["fold"] = ctx.fold_of.get(r)
        rows.append(row)
        tab = e.nodes
        if row["outcome"] == "ok" and len(tab) and "score" in tab:
            voting = tab[tab.get("abstained", 0) == 0] if "abstained" in tab else tab
            scores = {str(n): float(p) for n, p in
                      zip(voting["node"], voting["score"]) if p == p}
            top = max(scores, key=scores.get) if scores else None
            cases.append(Case(run=r,
                              raw_target=ctx.target_of.get(r, ""),
                              named=top, abstained=not scores,
                              scores=scores or None,
                              candidates=sorted(scores) or None))
        print(f"  [{seed}] {i:3d}/{len(ctx.run)} {r[-40:]:42s} "
              f"{row['outcome']:7s} judged {n_g}/{n_t} "
              f"{row['reason'][:60]}", flush=True)
    return rows, cases


def _run_m5(ctx: Ctx, seed: int):
    """M5: per-run function. It sweeps the eight seeds inside itself."""
    M = _module(ctx.mech)
    rows, cases = [], []
    for i, r in enumerate(ctx.run, 1):
        t0 = time.time()
        meta_file = ctx.dataset / ctx.protocol / r / "meta.json"
        try:
            res = M.run_scores(
                ctx.dataset, meta_file, seeds=tuple(FROZEN_SEEDS),
                only_structure=bool(ctx.hyper.get("only_structure", False)))
        except Exception as e:                                 # noqa: BLE001
            rows.append({"run": r, "outcome": "FAILED",
                         "condition": ctx.mech.condition,
                         "reason": f"{type(e).__name__}: {e}",
                         "number_that_fails": "",
                         "seconds": round(time.time() - t0, 2)})
            print(f"  {i:3d}/{len(ctx.run)} {r[-44:]:46s} FAILED  {e}",
                  flush=True)
            continue
        if res is None:
            rows.append({"run": r, "outcome": "FAILED",
                         "condition": ctx.mech.condition,
                         "reason": "run_scores returned None: the run "
                                   "carries no material for the mechanism",
                         "number_that_fails": "",
                         "seconds": round(time.time() - t0, 2)})
            print(f"  {i:3d}/{len(ctx.run)} {r[-44:]:46s} FAILED  None",
                  flush=True)
            continue
        row = {"run": r, "outcome": "ok", "condition": ctx.mech.condition,
               "reason": "", "seconds": round(time.time() - t0, 2)}
        _copy_fields(row, res)
        # THE CONDITIONS OF M5, AS ITS CARD DECLARES THEM, with the thresholds read from its module and not copied here: `C2_BAND` (0.50-1.50 on d2/p), `C2_BAND_SEEDS_MAX` (0.30 of width across the eight seeds), `C3_BAND` (0.10-0.90 on the shrinkage weight).
        #
        # THE KEY IS THE ONE M5 EMITS: `C2_seed_band_<arm>` for each of its four arms, not `banda_d2p`, `banda_d2_p` or `band`. A check that does not find it would leave `band = None` and pass silently: three cells out of three would come out `ok` on a mechanism that the verdict of the eight declares FAILED on C2. A condition that does not find its number must fail the cell, not approve it: silence is not a pass.
        #
        # The judged arm is `M5`, that is its own. The other three (`own_raw`, `own_LW`, `pool_corr`) stay in the row as context and do NOT decide.
        #
        # C1 does NOT fail the cell, and the reason is declared. The card, par. 5.2, diagnoses that `C1_scale_bias` comes out exactly 1.0 because of the floor `sd = max(std, 1e-6)` on constant columns, that the repaired condition C1' (mu and sd compared bit for bit) passes 57 runs out of 57 and 6,762 references out of 6,762, and that the number 1.0 is a defect of the condition, not of the mechanism. The conditions declared for M5 in the table of the verdict of the eight are C2 and C3. So C1 goes into the row with its number and does not decide.
        thresholds = {"C2_BAND": list(M.C2_BAND),
                      "C2_BAND_SEEDS_MAX": M.C2_BAND_SEEDS_MAX,
                      "C3_BAND": list(M.C3_BAND)}
        b = "M5"
        numbers = {"declared_thresholds_from_modulo": thresholds,
                   "C1_centre_bias": res.get("C1_centre_bias"),
                   "C1_scale_bias": res.get("C1_scale_bias"),
                   "C1_ok": res.get("C1_ok"),
                   "C1_non_decide": "card of M5 par. 5.2: defect of the "
                                    "condition, C1' passes 57/57 bit for bit",
                   "C3_median_lambda": res.get("C3_median_lambda"),
                   "C3_side": res.get("C3_side"),
                   "C3_ok": res.get("C3_ok")}
        for k in (f"C2_d2_on_p_{b}_min", f"C2_d2_on_p_{b}_med",
                  f"C2_d2_on_p_{b}_max", f"C2_seed_band_{b}",
                  f"C2_ok_{b}", f"C2_stable_{b}"):
            numbers[k] = res.get(k)
        numbers["C2_failed_cells_on_otto_seeds"] = res.get("failed_cells")
        numbers["C2_reasons"] = res.get("failure_reasons")
        row["number_that_fails"] = json.dumps(numbers, default=str)

        failed = []
        if f"C2_seed_band_{b}" not in res:
            failed.append(
                "C2 NOT COMPUTABLE: no usable seed for the arm "
                f"{b} (failed cells over the eight seeds: "
                f"{res.get('failed_cells')}; reasons: "
                f"{str(res.get('failure_reason') or res.get('failure_reasons'))[:160]}). "
                "The cell comes out FAILED, not ok: a condition without its "
                "number approves nothing")
        else:
            if not int(res.get(f"C2_ok_{b}") or 0):
                failed.append(
                    f"C2 calibration out of band: median d2/p "
                    f"{float(res[f'C2_d2_on_p_{b}_med']):.4f} outside "
                    f"{tuple(M.C2_BAND)}")
            if not int(res.get(f"C2_stable_{b}") or 0):
                failed.append(
                    f"C2 stability of the calibration: band of d2/p across the "
                    f"seeds {float(res[f'C2_seed_band_{b}']):.4f} beyond the "
                    f"declared threshold {M.C2_BAND_SEEDS_MAX}")
        if res.get("C3_ok") is None:
            failed.append("C3 not computable: the shrinkage weight does not "
                          "come out of the run")
        elif not int(res["C3_ok"]):
            failed.append(
                f"C3 degeneracy: median lambda "
                f"{float(res.get('C3_median_lambda') or float('nan')):.4f} "
                f"outside {tuple(M.C3_BAND)}, side "
                f"{res.get('C3_side')}")
        if failed:
            row["outcome"] = "FAILED"
            row["reason"] = "; ".join(failed)
        row["fold"] = ctx.fold_of.get(r)
        rows.append(row)
        print(f"  {i:3d}/{len(ctx.run)} {r[-44:]:46s} {row['outcome']:7s} "
              f"{row['reason'][:70]}", flush=True)
    return rows, cases


def _run_m4(ctx: Ctx, seed: int):
    """M4: per-run function. Its dataset is a NAME under its ROOT_DATA."""
    M = _module(ctx.mech)
    if str(ctx.dataset.parent) != str(M.ROOT_DATA):
        raise SystemExit(
            f"M4 resolves the dataset as a NAME under {M.ROOT_DATA} and the "
            f"requested dataset is in {ctx.dataset.parent}: the cell is NOT "
            "portable and it is not run on data different from the requested ones")
    if ctx.dataset.name not in M.ARCHIVES:
        raise SystemExit(f"M4 knows {sorted(M.ARCHIVES)} and not "
                         f"{ctx.dataset.name}")
    manifest = M.load_manifest(ctx.dataset.name)
    phi = float(ctx.hyper.get("phi", M.PHI_DECLARED[0]))
    tol = int(ctx.hyper.get("toll_fin", M.TOLL_FIN[0]))
    rows, cases = [], []
    for i, r in enumerate(ctx.run, 1):
        t0 = time.time()
        try:
            e = M.evaluate_run(ctx.dataset.name, r, manifest, phi, tol)
        except Exception as exc:                               # noqa: BLE001
            rows.append({"run": r, "outcome": "FAILED",
                         "condition": ctx.mech.condition,
                         "reason": f"{type(exc).__name__}: {exc}",
                         "number_that_fails": "",
                         "seconds": round(time.time() - t0, 2)})
            print(f"  {i:3d}/{len(ctx.run)} {r[-44:]:46s} FAILED  {exc}",
                  flush=True)
            continue
        outcome = str(e.get("outcome", ""))
        good = outcome.lower() in ("ok", "valid")
        row = {"run": r, "phi": phi, "toll_fin": tol,
               "outcome": ("ok" if good else "FAILED"),
               "condition": ctx.mech.condition,
               # The explanation with the numbers is in M4's `reason`, not in the word of `outcome`: the first version wrote «FAILED» here and the numbers of gates G2, G3, G4, G5 and G7 were lost.
               "reason": ("" if good
                          else str(e.get("reason") or "") or outcome),
               "seconds": round(time.time() - t0, 2)}
        _copy_fields(row, e)
        # THE SEVEN GATES, with the names M4 really uses. The previous filter took the keys starting with `g` and caught `target_parents` by chance, leaving out everything else.
        row["number_that_fails"] = json.dumps(
            {k: e.get(k) for k in
             ("target_in_csv", "target_in_graph",   # G1
              "target_parents",                         # G2
              "different_jump_share",                        # G3
              "only_rank_degree", "constant_node_floor",  # G4
              "nodes_to_ceiling",                              # G5
              "class_cardinality",                         # G7
              "abstained", "abstained_share")
             if k in e}, default=str)
        row["fold"] = ctx.fold_of.get(r)
        rows.append(row)
        print(f"  {i:3d}/{len(ctx.run)} {r[-44:]:46s} {row['outcome']:7s} "
              f"{outcome[:48]}", flush=True)
    return rows, cases


# ===========================================================================
# THE CONDITION OF THE THREE WRAPPED MECHANISMS: it is read from the files THEY write.
# None is invented and none is recomputed: the CSV the mechanism has just written is opened, its verdict column and the column with the number are taken, and the conditions this call did NOT compute are declared. An unverified condition is not a satisfied condition: the cell comes out FAILED and its number is not interpreted.
# ===========================================================================

def _read_csv(p: Path):
    import pandas as pd                                        # noqa: PLC0415
    return pd.read_csv(p)


def _true(v) -> bool:
    return str(v).strip().lower() in ("true", "1", "1.0", "si", "ok")


def _condition_m1(folder: Path) -> tuple[list[dict], str]:
    """M1: `checks.csv`, one row per run.

    `failed` is true if any check fell, `invalid` if C1 or C2 fell, that is if the arm is broken (M1 par. 503-506). `reasons` carries the text with the numbers. C5, the bit-for-bit renaming invariance that is the condition M1 fails in the verdict of the eight, is computed only by `--trial-rename` on one run: THIS call does not compute it, and says so.
    """
    f = folder / "checks.csv"
    if not f.is_file():
        return [], f"checks.csv not written in {folder}"
    d = _read_csv(f)
    rows = []
    for _, r in d.iterrows():
        failed = []
        if _true(r.get("invalid")):
            failed.append("C1 or C2: arm INVALID")
        if _true(r.get("failed")):
            failed.append(str(r.get("reasons") or "failed without a written reason"))
        failed.append("C5 invariance to renaming NOT computed by this "
                      "call: `--rename-check` computes it, and the verdict of the eight "
                      "par. 3 gives it fallen on 8 runs out of 8")
        rows.append({
            "run": str(r.get("run_id") or "(unknown)"),
            "outcome": "FAILED",
            "reason": "; ".join(failed),
            "number_that_fails": json.dumps(
                {k: r.get(k) for k in d.columns
                 if str(k).startswith(("c1_", "c2_", "c3_", "c4_", "c7_",
                                       "proc_"))}, default=str),
            "failed_per_mechanism": bool(_true(r.get("failed"))),
            "invalid_per_mechanism": bool(_true(r.get("invalid"))),
        })
    return rows, (f"read {len(rows)} condition rows from {f.name}")


def _condition_m2(folder: Path) -> tuple[list[dict], str]:
    """M2: the diagnostics CSV of `cells`, one row per (run, seed, cell).

    The `cells` subcommand computes C1 (`C1_cells_not_definite`, which passes ONLY at zero) and C4 (`C4_share_outside_cluster`, which has no declared threshold and so is reported and does not judge). The conditions that fail in the verdict of the eight, C7 invariance and C2 independence from the missingness vector, are computed by `rename` and `dummy_node`, not by `cells`.
    """
    f = folder / "M2_cells.csv"
    if not f.is_file():
        return [], f"M2_cells.csv not written in {folder}"
    d = _read_csv(f)
    rows = []
    for _, r in d.iterrows():
        c1 = r.get("C1_cells_not_definite")
        failed = []
        if c1 is None or float(c1) != 0.0:
            failed.append(f"C1 undefined cells {c1}, passes only at 0")
        failed.append("C2 independence from the missingness vector and C7 "
                      "invariance NOT computed by the subcommand `cells`: "
                      "`dummy_node` and `rename` compute them, and the verdict of the eight par. 3 "
                      "gives them fallen (the decision changes in 3-5 runs out of 8)")
        rows.append({
            "run": str(r.get("run") or "(unknown)"),
            "outcome": "FAILED",
            "reason": "; ".join(failed),
            "number_that_fails": json.dumps(
                {k: r.get(k) for k in d.columns
                 if str(k).startswith(("C1", "C2", "C3", "C4", "C5", "C6",
                                       "C7"))
                 or k in ("anchor", "K", "alpha", "seed", "seconds")},
                default=str),
        })
    return rows, f"read {len(rows)} condition rows from {f.name}"


def _condition_m3(folder: Path, ds: str = "") -> tuple[list[dict], str]:
    """M3: `_M3_cells_<dataset>.csv`, one row per (run, variant, embargo).

    The columns C1, C2, C3 and C4_<alpha> are the verdict, and the number that fails C3 is `covgap_cal_ratio` against the threshold 2.0 declared beforehand.
    """
    # THE FILE IS CHOSEN, NOT TAKEN AS THE FIRST IN ALPHABETICAL ORDER.
    # Taking the first in the alphabet would let into the table cells that the mechanism declared FAILED: it is enough to plant in the folder a `_M3_cells_AAA_old.csv` without the verdict columns, and `sorted(...)[0]` takes that one and, not finding the columns, approves. Here the file of THIS dataset is required, and among several candidates the most recent wins, not the first in the alphabet.
    # The dataset name comes from the context, not from folder.parent.name, which is the output folder and not the dataset: with that name the check would never fire and only the fallback on the date would stand, which a more recent file gets around.
    expected = f"_M3_cells_{ds}.csv" if ds else ""
    found = [c for c in folder.glob("_M3_cells_*.csv")]
    if not found:
        return [], f"no _M3_cells_*.csv in {folder}"
    exact = [c for c in found if expected and c.name == expected]
    if expected and not exact:
        # the file of THIS dataset is missing: there is no fallback on another file, because a verdict taken from a different dataset is not a verdict
        return ([{"run": "(all)", "outcome": "FAILED",
                  "reason": f"{expected} is missing: the files present are "
                            f"{[c.name for c in found][:4]}, and a verdict "
                            f"of another dataset is not a verdict",
                  "number_that_fails": json.dumps({"expected": expected})}],
                f"manca {expected}")
    chosen = exact[0] if exact else max(found, key=lambda c: c.stat().st_mtime)
    d = _read_csv(chosen)
    verdict_columns = [c for c in d.columns
                       if str(c) in ("C1", "C2", "C3") or str(c).startswith("C4_")]
    # A CONDITION THAT DOES NOT FIND ITS COLUMNS DOES NOT APPROVE: IT FAILS.
    # It is the project's rule, and this is the exact spot where it was reversed. An unverified condition is NOT satisfied.
    if not verdict_columns:
        return ([{"run": "(all)", "outcome": "FAILED",
                  "reason": f"in {chosen.name} there is no verdict "
                            f"column (C1, C2, C3, C4_*): the condition cannot be "
                            f"verified, so it is not satisfied",
                  "number_that_fails": json.dumps(
                      {"file_read": chosen.name, "expected": expected,
                       "seen_columns": [str(c) for c in d.columns][:12]})}],
                f"condition not verifiable on {chosen.name}")
    rows = []
    for _, r in d.iterrows():
        failed = [f"{c} false" for c in verdict_columns if not _true(r.get(c))]
        rows.append({
            "run": str(r.get("run") or "(unknown)"),
            "variant": r.get("variant"),
            "embargo": r.get("embargo"),
            "outcome": ("ok" if not failed else "FAILED"),
            "reason": "; ".join(failed),
            "number_that_fails": json.dumps(
                {**{c: r.get(c) for c in verdict_columns},
                 "covgap_cal": r.get("covgap_cal"),
                 "covgap_cal_ratio": r.get("covgap_cal_ratio"),
                 "threshold_C3_declared": 2.0,
                 "share_to_floor": r.get("share_to_floor"),
                 "pool_nodes": r.get("pool_nodes"),
                 "n_median_cal": r.get("n_median_cal")}, default=str),
        })
    return rows, (f"read {len(rows)} condition rows from "
                  f"{found[0].name}, verdict columns {verdict_columns}")


READERS = {"M1": _condition_m1, "M2": _condition_m2, "M3": _condition_m3}


def _wrapper(ctx: Ctx, seed: int, argv: list[str], subcommand: str = ""):
    """THE WRAPPER, declared: the mechanism's main is called.

    It is used for M1, M2 and M3, which have no per-run function with a signature that can be called from outside without rebuilding their state. What is lost is the condition in memory: here the cell carries the exit code of the main and the path of the files the mechanism wrote, and the condition is read in there. It is declared in every row with `route=wrapper`.
    """
    M = _module(ctx.mech)
    t0 = time.time()
    out_dir = ctx.out / f"{ctx.mech.id}_seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    full_argv = ([subcommand] if subcommand else []) + argv
    print(f"  wrapper: {ctx.mech.module}.main({full_argv})", flush=True)
    try:
        if ctx.mech.id == "M3":
            # M3 does not take argv: it goes through sys.argv, which is then restored.
            old_argv = sys.argv
            try:
                sys.argv = [ctx.mech.module, *full_argv]
                exit_code = _keep_cwd(M.main)
            finally:
                sys.argv = old_argv
        else:
            exit_code = _keep_cwd(M.main, full_argv)
    except SystemExit as e:
        exit_code = e.code if isinstance(e.code, int) else (0 if e.code is None
                                                            else 1)
    except Exception as e:                                     # noqa: BLE001
        return [{"run": "(all)", "outcome": "FAILED", "route": "wrapper",
                 "condition": ctx.mech.condition,
                 "reason": f"{type(e).__name__}: {e}",
                 "number_that_fails": "",
                 "error_trace": traceback.format_exc()[-1200:],
                 "seconds": round(time.time() - t0, 2)}], []
    exit_code = 0 if exit_code is None else int(exit_code)
    produced_files = sorted(str(p) for p in out_dir.rglob("*") if p.is_file())
    common = {"seed": seed, "route": "wrapper",
              "condition": ctx.mech.condition,
              "where_read_condition": ctx.mech.computed_where,
              "main_exit_code": exit_code,
              "folder_of_mechanism": str(out_dir),
              "seconds": round(time.time() - t0, 2)}

    # THE CONDITION, from the files it has just written. Without this read the wrapper emitted ONE row with only the exit code, and measured on M1 it said «1 cell ok, 0 FAILED» while M1 printed «FAILED cells 1 of 3»: two different verdicts on the same run, and the wrong one was the executor's. The exit code of a main is not a condition.
    reader = READERS.get(ctx.mech.id)
    condition_rows, note = ([], "no condition reader declared")
    if reader is not None:
        try:
            try:
                condition_rows, note = reader(out_dir, ctx.dataset.name)
            except TypeError:
                condition_rows, note = reader(out_dir)
        except Exception as e:                                 # noqa: BLE001
            condition_rows, note = [], (f"reading of the condition failed: "
                                        f"{type(e).__name__}: {e}")
    print(f"  condition: {note}", flush=True)
    if condition_rows:
        # THE GUARD ON THE RUNS, needed because M1 and M3 choose their runs themselves: M1 takes the first N of its own list with `--limit`, M3 with `--only`, and none of the three modules knows the RESERVED blocks 173, 174 and 175, which stay in a separate bench. M3 excludes the six sealed boots by itself (its list of the sealed boots, it prints how many it skips), M1 does it with `--without-sealed`, but nobody removes reserved. So what they judged is compared with what was requested and the difference is marked, instead of trusting the command line.
        requested = set(ctx.run)
        sealed_runs, _ = _sealed(ctx.dataset)
        extra_sealed, extra_reserved, extra_other = [], [], []
        for r in condition_rows:
            name = str(r.get("run") or "")
            if not name or name.startswith("(") or name in requested:
                continue
            if name in sealed_runs:
                extra_sealed.append(name)
            elif any(b in name for b in RESERVED_BLOCKS):
                extra_reserved.append(name)
            else:
                extra_other.append(name)
        # EVERY run not requested comes out FAILED, not only sealed and reserved ones. A training or test run judged in place of a validation run is the same defect.
        outside_bench = set(extra_sealed) | set(extra_reserved) | set(extra_other)
        if extra_sealed or extra_reserved or extra_other:
            print(f"  WARNING: {ctx.mech.id} judged runs that were not "
                  f"requested: sealed {len(set(extra_sealed))}, reserved "
                  f"{len(set(extra_reserved))}, other {len(set(extra_other))}. "
                  "The sealed and reserved ones come out FAILED: their "
                  "number is not interpreted", flush=True)

        out_rows = []
        for r in condition_rows:
            row = dict(common)
            row.update(r)
            row["condition_note"] = note
            name = str(r.get("run") or "")
            row["run_requested_from_this_executor"] = bool(name in requested)
            if name in outside_bench:
                why = ("SIGILLATA" if name in sealed_runs else
                       "RESERVED" if name in set(extra_reserved) else
                       "NOT REQUESTED")
                row["outcome"] = "FAILED"
                row["reason"] = (
                    f"run {why}, outside the bench of this cell: "
                    f"{ctx.mech.id} chooses it by itself and this executor cannot "
                    f"take it away from the command line. "
                    + str(row.get("reason") or ""))
            out_rows.append(row)
        if extra_sealed or extra_reserved or extra_other:
            out_rows.append(dict(common, **{
                "run": "(guard on the runs)",
                "outcome": "FAILED",
                "reason": (f"{ctx.mech.id} judged runs that were not requested: "
                           f"sealed {sorted(set(extra_sealed))}, reserved "
                           f"{sorted(set(extra_reserved))}, others "
                           f"{sorted(set(extra_other))[:6]}"),
                "number_that_fails": json.dumps(
                    {"requested_runs": len(requested),
                     "runs_judged_by_mechanism": len(condition_rows),
                     "extra_sealed": sorted(set(extra_sealed)),
                     "extra_reserved": sorted(set(extra_reserved)),
                     "extra_others": sorted(set(extra_other))}, default=str)}))
        for r in out_rows[:12]:
            print(f"    {str(r['run'])[-44:]:46s} {r['outcome']:7s} "
                  f"{str(r.get('reason', ''))[:150]}", flush=True)
        if len(out_rows) > 12:
            print(f"    ... and {len(out_rows) - 12} more rows in cells.csv",
                  flush=True)
        return out_rows, []

    # No condition file: the cell is NOT ok. The mechanism ran, but what validates it cannot be found, so the number is not read.
    row = dict(common)
    row.update({
        "run": "(all)",
        "outcome": "FAILED",
        "reason": (f"condition not readable: {note}. The main returned "
                   f"{exit_code}, and an exit code is not a condition"),
        "number_that_fails": json.dumps({"exit_code": exit_code,
                                         "read": note}),
        "produced_files": json.dumps(produced_files[:40]),
        "n_judged_runs": len(ctx.run)})
    return [row], []


def _run_m1(ctx: Ctx, seed: int):
    out_dir = ctx.out / f"M1_seed{seed}"
    argv = ["--dataset", str(ctx.dataset), "--protocol", ctx.protocol,
            "--output", str(out_dir), "--without-sealed"]
    if ctx.hyper.get("min_windows") is not None:
        argv += ["--min-windows", str(int(ctx.hyper["min_windows"]))]
    if ctx.hyper.get("no_derived"):
        argv += ["--no-derived"]
    if ctx.hyper.get("without_unseen", True):
        argv += ["--without-unseen"]
    if ctx.hyper.get("limit"):
        argv += ["--limit", str(int(ctx.hyper["limit"]))]
    elif len(ctx.run) < ctx.counts["run_in_protocol"]:
        argv += ["--limit", str(len(ctx.run))]
    return _wrapper(ctx, seed, argv)


def _run_m2(ctx: Ctx, seed: int):
    # ITS `--out` IS A CSV FILE, NOT A FOLDER. Measured: given the folder, `cmd_cells` died with IsADirectoryError after doing all the work, and the two computed cells were lost. The wrapper creates the folder, the file goes inside, and the reader knows the name.
    out_dir = ctx.out / f"M2_seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    argv = ["--dataset", str(ctx.dataset), "--protocol", ctx.protocol,
            "--seed", str(int(seed)),
            "--out", str(out_dir / "M2_cells.csv"),
            "--without-sealed"]
    for key, flag in (("K", "--K"), ("alpha", "--alpha"),
                      ("anchor", "--anchor"), ("anchors", "--anchors"),
                      ("embargo", "--embargo")):
        if ctx.hyper.get(key) is not None:
            argv += [flag, str(ctx.hyper[key])]
    # The EXACT LIST, ALWAYS. Before, it was passed only if the runs were fewer than all of them, and an empty `--run` for M2 means «all»: with zero judgeable runs it would have judged the whole protocol, test included.
    if not ctx.run:
        raise SystemExit("no run to judge: M2 without --run would judge "
                         "all of them")
    argv += ["--run", *ctx.run]
    return _wrapper(ctx, seed, argv, subcommand="cells")


def _run_m3(ctx: Ctx, seed: int):
    out_dir = ctx.out / f"M3_seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    argv = [str(ctx.dataset), "--out", str(out_dir),
            "--alpha", str(ctx.hyper.get("alpha", 0.1)),
            "--tf", str(ctx.hyper.get("tf", 0.5)),
            "--embargoes", str(ctx.hyper.get("embargoes", EMBARGO_PER_SIDE))]
    if ctx.hyper.get("variants"):
        argv += ["--variants", str(ctx.hyper["variants"])]
    if ctx.hyper.get("nodes_min") is not None:
        argv += ["--nodes-min", str(int(ctx.hyper["nodes_min"]))]
    if len(ctx.run) < ctx.counts["run_in_protocol"]:
        argv += ["--only", str(len(ctx.run))]
    return _wrapper(ctx, seed, argv)


# ===========================================================================
# screening. THE OPERATING POINT, the same for all mechanisms that have a score per (node, window).
#
# The computation is the one decided (rule 2): the scores of the clean windows of TRAINING boots that the model did not use to learn make the threshold, at one alarm per system hour; the threshold is applied to the judged runs (detected, latency, false alarms per hour) and to the baselines of the judged boots, which are all negatives. The window score is the maximum over the nodes that do not abstain, that is those with a finite score. The threshold is made by `operating_point` and `calibrate` of the fold-thresholds module, not by a copy: policy `per_absolute_fold`, because the scores of these mechanisms are already in node units (depths, fractions), and the quantile is applied as it is.
# ===========================================================================

POINT_POLICY = "per_absolute_fold"


def _windows(tab) -> "pd.DataFrame":
    """From (node, window) rows to the window score.

    `s` is the maximum over the nodes that do not abstain, `a` says whether the window is in the fault (it holds for all rows of the window), `n_nodes` how many nodes voted. A window where everybody abstains has no score and does not enter: it is counted separately.
    """
    import pandas as pd                                        # noqa: PLC0415
    import numpy as np                                         # noqa: PLC0415
    p = pd.to_numeric(tab["score"], errors="coerce").to_numpy(dtype=float)
    voting = tab[np.isfinite(p)]
    g = voting.groupby("window_id")
    out = g["score"].max().astype(float).to_frame("s")
    out["n_nodes"] = g["node_name"].nunique()
    if "anomalous" in tab.columns:
        a = tab.groupby("window_id")["anomalous"].max()
        out["a"] = a.reindex(out.index).fillna(False).astype(bool)
    else:
        out["a"] = False
    out.attrs["windows_without_score"] = int(
        tab["window_id"].nunique() - len(out))
    return out.sort_index()


def _window_nodes(tab, windows) -> "pd.DataFrame":
    """The NODE score.

    The same rows as `_windows` (finite score), and for each (window, node) the maximum: two processes with the same name give two rows, and the node takes the higher one. Rows aligned to `windows`, columns are the nodes, NaN where the node has no score: the row maximum is by construction the window score.
    """
    import pandas as pd                                        # noqa: PLC0415
    import numpy as np                                         # noqa: PLC0415
    p = pd.to_numeric(tab["score"], errors="coerce").to_numpy(dtype=float)
    voting = tab[np.isfinite(p)].assign(score=p[np.isfinite(p)])
    m = voting.groupby(["window_id", "node_name"])["score"].max().unstack(
        "node_name")
    m.index = m.index.astype(int)
    return m.reindex(np.asarray(windows, dtype=int)).astype(float)


def _measures_at_point(fin, threshold: float, window_s: float) -> dict:
    """Detected, latency and false alarms per hour on ONE run or ONE baseline."""
    import numpy as np                                         # noqa: PLC0415
    s = fin["s"].to_numpy(dtype=float)
    a = fin["a"].to_numpy(dtype=bool)
    w = fin.index.to_numpy(dtype=np.int64)
    alarm = s > threshold
    out = {"po_windows": int(len(fin)),
           "po_windows_without_score": int(
               fin.attrs.get("windows_without_score", 0)),
           "po_windows_fault": int(a.sum()),
           "po_clean_windows": int((~a).sum())}
    if a.any():
        inside = alarm & a
        out["po_detected"] = int(inside.any())
        out["po_latency_s"] = (float((w[inside].min() - w[a].min()) * window_s)
                               if inside.any() else None)
        before_fault = (~a) & (w < w[a].min())
    else:
        out["po_detected"] = None
        out["po_latency_s"] = None
        before_fault = ~a
    clean = ~a
    hours = float(clean.sum()) * window_s / 3600.0
    false_alarms = int((alarm & clean).sum())
    out.update(po_false_alarms=false_alarms,
               po_false_alarms_before_fault=int((alarm & before_fault).sum()),
               po_false_alarms_after_fault=int((alarm & clean & ~before_fault).sum()),
               po_clean_hours=round(hours, 6),
               po_false_alarms_per_hour=(round(false_alarms / hours, 6) if hours > 0 else None))
    return out


def _operating_point(ctx: Ctx, iface, state: dict, results: dict,
                     adaptation: set, anomaly_only: set) -> dict:
    """The threshold on the calibration windows, and the measures at the point.

    The threshold windows, by protocol and with no choices:
      P0  the baselines of the threshold boots, scored by `score_session` against the support that the protocol gives to the runs of the same block. On P0 no pool reads a baseline.
      P1  the stretch of the `__test` BEFORE THE FAULT of the threshold runs, scored by `score_run` with their reference. If the model learned from that `__test` (its injected windows are in the pool), the 30 windows before the fault are removed too, because they touch the positives; if it used its clean stretch, the run does not enter.
    A session the model read to learn never enters.
    """
    import numpy as np                                         # noqa: PLC0415
    from ros2_anomaly.evaluation import fold_thresholds                                           # noqa: PLC0415

    window_s = 10.0
    calib_detail: dict = {}
    calib_discarded: dict = {}
    references: list = []
    t0 = time.time()
    with _Surveillance(ctx, "calibration") as sv_t:
        if ctx.protocol == "P0":
            sources = [(b, boot) for boot in ctx.threshold_folds
                       for b in ctx.baselines_of_boot.get(boot, ())]
            for b, boot in sources:
                if b in adaptation:
                    calib_discarded[b] = "read by the model to learn"
                    continue
                try:
                    tab = iface.score_session(state, ctx.dataset, b)
                except Exception as e:                         # noqa: BLE001
                    calib_discarded[b] = f"{type(e).__name__}: {e}"[:300]
                    continue
                if tab.attrs.get("outcome", "ok") != "ok" or tab.empty:
                    calib_discarded[b] = str(tab.attrs.get("outcome") or "empty")
                    continue
                fin = _windows(tab)
                if fin.empty:
                    calib_discarded[b] = "no window with a score"
                    continue
                references.append(fold_thresholds.Reference(
                    run=b, boot=boot,
                    scores=fin["s"].to_numpy(dtype=float),
                    n_raw=int(len(fin)), removed_windows=0,
                    inner_boundary=False,
                    n_nodes=int(tab.loc[np.isfinite(pd_num(tab["score"])),
                                       "node_name"].nunique()),
                    reference_session=b, in_sample=False))
                calib_detail[b] = {"boot": boot, "windows": int(len(fin)),
                                   "support": tab.attrs.get("support")}
        else:
            for r in ctx.calibration_runs:
                test = ctx.test_of.get(r, "")
                if test in adaptation and test not in anomaly_only:
                    calib_discarded[r] = ("its whole __test was used to "
                                          "learn")
                    continue
                try:
                    res = iface.score_run(state, ctx.dataset,
                                              ctx.protocol, r)
                except Exception as e:                         # noqa: BLE001
                    calib_discarded[r] = f"{type(e).__name__}: {e}"[:300]
                    continue
                tab = res.get("table")
                if res.get("outcome") != "ok" or tab is None or tab.empty:
                    calib_discarded[r] = str(res.get("outcome") or "empty")
                    continue
                fin = _windows(tab)
                if not fin["a"].any():
                    calib_discarded[r] = "no fault window: the stretch before it is not defined"
                    continue
                onset = int(fin.index[fin["a"].to_numpy()].min())
                removed = (EMBARGO_PER_SIDE if test in adaptation else 0)
                before_fault = fin[fin.index < onset]
                clean = before_fault[before_fault.index < onset - removed]
                if clean.empty:
                    calib_discarded[r] = "no clean window before the fault"
                    continue
                boot = ctx.fold_of.get(r, "")
                references.append(fold_thresholds.Reference(
                    run=r, boot=boot,
                    scores=clean["s"].to_numpy(dtype=float),
                    n_raw=int(len(before_fault)),
                    removed_windows=int(len(before_fault) - len(clean)),
                    inner_boundary=False,
                    n_nodes=int(tab.loc[np.isfinite(pd_num(tab["score"])),
                                       "node_name"].nunique()),
                    reference_session=test, in_sample=False))
                calib_detail[r] = {"boot": boot, "session": test,
                                   "windows": int(len(clean)),
                                   "removed_embargo": int(len(before_fault) - len(clean))}
    t_tar = time.time() - t0
    calib_read = sv_t.read

    # THE THRESHOLD. Without references, or with a pool that does not hold, the operating point does not exist and the row says so: «not measurable» is an outcome.
    point = calibration = None
    reason = ""
    try:
        point = fold_thresholds.operating_point(
            references, alarms_per_hour=fold_thresholds.MAIN_ALARMS_PER_HOUR,
            decision_unit="system", window_s=window_s,
            window_from_meta=True)
        calibration = fold_thresholds.calibrate(
            references, point, policy=POINT_POLICY,
            judged_boots=tuple(ctx.judged_folds),
            judged_runs=tuple(ctx.run))
    except Exception as e:                                     # noqa: BLE001
        reason = f"{type(e).__name__}: {e}"

    # THE JUDGED RUNS AT THE POINT
    per_run: dict = {}
    threshold = float(calibration.absolute_threshold) if calibration is not None else None
    for r, res in results.items():
        tab = res.get("table")
        if threshold is None or res.get("outcome") != "ok" or tab is None or tab.empty:
            continue
        fin = _windows(tab)
        per_run[r] = {"po_threshold": round(threshold, 8),
                      **_measures_at_point(fin, threshold, window_s)}

    # THE NEGATIVES: the baselines of the judged boots. A baseline that is the reference of a judged run (robot P1) is material on which that run was adapted, and is not a negative.
    negatives: dict = {}
    neg_discarded: dict = {}
    t1 = time.time()
    judged_references = set(ctx.reference_of.values())
    with _Surveillance(ctx, "judgement") as sv_n:
        for boot in ctx.judged_folds:
            for b in ctx.baselines_of_boot.get(boot, ()):
                if b in judged_references:
                    neg_discarded[b] = "it is the reference of a judged run"
                    continue
                if threshold is None:
                    neg_discarded[b] = "no threshold"
                    continue
                try:
                    tab = iface.score_session(state, ctx.dataset, b)
                except Exception as e:                         # noqa: BLE001
                    neg_discarded[b] = f"{type(e).__name__}: {e}"[:300]
                    continue
                if tab.attrs.get("outcome", "ok") != "ok" or tab.empty:
                    neg_discarded[b] = str(tab.attrs.get("outcome") or "empty")
                    continue
                negatives[b] = {"boot": boot,
                                "support": tab.attrs.get("support"),
                                **_measures_at_point(_windows(tab), threshold,
                                                     window_s)}
    t_neg = time.time() - t1

    def _total(rows: list[dict]) -> dict:
        false_alarms = sum(int(x.get("po_false_alarms") or 0) for x in rows)
        hours = sum(float(x.get("po_clean_hours") or 0.0) for x in rows)
        return {"n": len(rows), "false_alarms": false_alarms, "clean_hours": round(hours, 4),
                "false_alarms_per_hour": (round(false_alarms / hours, 6) if hours > 0 else None)}

    with_fault = [x for x in per_run.values() if x.get("po_detected") is not None]
    latencies = [x["po_latency_s"] for x in with_fault
                 if x.get("po_latency_s") is not None]
    summary = {
        "state": "computed" if calibration is not None else "not computable",
        "reason": reason,
        "policy": POINT_POLICY,
        "system_alarms_per_hour": fold_thresholds.MAIN_ALARMS_PER_HOUR,
        "score_of_window": "maximum over the nodes that do not abstain",
        "threshold": threshold,
        # The calibration's `riga()` writes calibration_in_sample=True by construction, because Broken Correlation calibrates on the fitting scores. Here the pool is out of sample by construction, and the row says so.
        "calibration": ({**calibration.riga(), "calibration_in_sample": False}
                     if calibration is not None else None),
        "sources_calibration": calib_detail,
        "discarded_calibration": calib_discarded,
        "judged": {"n_with_score": len(per_run),
                      "n_with_fault": len(with_fault),
                      "n_detected": sum(int(x["po_detected"]) for x in with_fault),
                      "median_latency_s": (float(np.median(latencies))
                                            if latencies else None),
                      **{f"false_alarms_{k}": v for k, v in
                         _total(list(per_run.values())).items() if k != "n"}},
        "negative": {**_total(list(negatives.values())),
                     "per_baseline": negatives, "discarded": neg_discarded},
        "calibration_seconds": round(t_tar, 2),
        "seconds_negative": round(t_neg, 2),
    }
    return {"per_run": per_run, "synthesis": summary,
            "calibration_sessions": calib_read,
            "sessions_negative": sv_n.read}


# ===========================================================================
# THE METER. With the `__meter` placeholder the cell writes the window score (the maximum over the nodes that do not abstain, `_windows`) for the POOL runs (training boots, scored after fitting as in the protocol) and for the JUDGED runs, and the threshold is set downstream by the event-metrics module. The threshold, the alarms and the false alarms of `_operating_point` are still computed, so the outcome of the cell stays readable.
# ===========================================================================

METER_ALLOWED = ("v2",)
METER_WINDOW_S = 10.0
METER_SCALAR = ("maximum over the nodes that do not abstain of the "
                "(node, window) score of the mechanism, before the threshold "
                "(`_windows`, the same one `_operating_point` decides on); "
                "NaN where the mechanism scores no node, including "
                "the prefix on P0 for the mechanisms that judge only after "
                "the __pre")


def meter_file_name(ctx: Ctx, seed: int) -> str:
    """`meter_scores.npz`, or with protocol and seed if the cell has more than one."""
    if len(ctx.requested_protocols) * len(ctx.seeds) <= 1:
        return "meter_scores.npz"
    return f"meter_scores__{ctx.protocol}__s{int(seed)}.npz"


MODULES_ON_M14 = ("M14_shared_network", "M15_light_adaptation", "M16_two_phase")


def _score_baseline(ctx: Ctx, iface, state: dict, r: str) -> tuple[dict | None, str]:
    """Point 3 of the meter contract. On P0, the baseline of the run's block, scored WITH THE SAME MODEL fitted on the run's `__pre` (held to 60% and without edges).

    Returns (result in the form of `score_run`, name of the baseline), or (None, reason). The model is the cell's; only the support changes: for M7, M7b, M12 and M13 the scoring goes through `score_session` with `M7.session_support` answering the run's `__pre` instead of that of the first run of the block; for M14, M15 and M16 it goes through `score_run` with `M14.open_run` opening the pair (run `__pre`, baseline) instead of (`__pre`, `__test`). Both hooks are restored even if the scoring breaks.
    """
    import numpy as np                                         # noqa: PLC0415
    M7 = importlib.import_module(M7_MODULE)
    meta = M7.read_meta(ctx.dataset, ctx.protocol, r)
    ref = M7.session_of(meta, "ref")
    if M7.session_name(ref) != f"{r}__pre":
        return None, "the reference is not the __pre of the run: it is not P0"
    base = f"{r.split('__', 1)[0]}__baseline"
    if ctx.boot_of_session.get(base) != ctx.fold_of.get(r):
        return None, f"{base} is not a baseline of the boot of the run"
    if ctx.mech.module in MODULES_ON_M14:
        M14 = sys.modules[M14_MODULE]
        original = M14.open_run

        def open_baseline(state_, dataset, protocol, run):
            read_sessions = [M7.session_name(ref), base]
            df_ref = M14.load(dataset, M7.session_name(ref))
            df_b = M14.load(dataset, base)
            g = M14.judgment(state_, df_ref, df_b, False)
            common_fields = {"run": run, "target_name": "", "read_sessions": read_sessions}
            if g["outcome"] != "ok":
                return {**common_fields, "outcome": g["outcome"]}
            if not len(g["X"]):
                return {**common_fields, "outcome": "empty_test: no row that can be scored"}
            g["anomalous"] = np.zeros(len(g["window_id"]), dtype=bool)
            return {**common_fields, "outcome": "ok", "judgement": g}

        M14.open_run = open_baseline
        try:
            return iface.score_run(state, ctx.dataset, ctx.protocol, r), base
        finally:
            M14.open_run = original
    original = M7.session_support
    M7.session_support = (lambda dataset, protocol, session:
                          (ref, r, f"__pre of {r}, meter"))
    try:
        tab = iface.score_session(state, ctx.dataset, base)
    finally:
        M7.session_support = original
    outcome = tab.attrs.get("outcome", "ok") if len(tab) else (
        tab.attrs.get("outcome") or "empty")
    return {"outcome": outcome, "table": tab}, base


def calibration_pool_in_sample(ctx: Ctx, state: dict) -> tuple[bool, str]:
    """Whether the model learned from windows of the `__test` of the pool runs, that is whether the pool is even partly in sample: downstream these cells are flagged and not admitted."""
    mid = ctx.mech.id
    if mid == "M12":
        M12m = _module(REGISTRY["M12"])
        if M12m.needs_training_pool(state.get("hyper") or {}):
            return True, ("the anomalous branch of M12 is the prototype of the "
                          "fault windows of the __test of the training "
                          "runs (pool_of_cell), the same runs "
                          "as the training_pool")
        return False, ("approach without an anomalous branch: the model of every run "
                       "comes only from its support")
    if mid == "M13":
        return True, ("the network of M13 trains on the fault windows of the "
                      "__test of the training runs and on their supports, "
                      "the same runs as the pool")
    if mid == "M16":
        if float((state.get("m16") or {}).get("alpha", 0.0)) > 0.0:
            return True, ("the anomalous branch of M16 takes prototypes from the "
                          "fault windows and statistics of the fusion from the "
                          "clean windows far from the fault of the __test of the "
                          "training runs, the same runs as the pool")
        return False, "alpha 0: it is M14, which learns from the references only"
    if mid in ("M14", "M15"):
        return False, ("the network learns from the references of the training "
                       "runs only (on P0 the __pre held to 60%, that is "
                       "the prefix that the meter does not judge); the __test after "
                       "the prefix never enters the weights")
    return False, "no learning outside the reference of the run"


def _meter_calibration_pool_and_file(ctx: Ctx, seed: int, iface, state: dict,
                         results: dict) -> dict:
    """The meter pool and the score file, for M7, M7b and the adapter.

    The pool is the runs of the `--training-folds` boots whose reference is within the rule (`ctx.pool_runs` and `ctx.calibration_runs`, already filtered by `prepare`), not fake in the manifest, scored with the same `score_run` as the judged runs under the calibration surveillance. The judged runs are those already scored in `results`. For every run ALL the `__test` windows left after the edges are written (read from `M7.READ_WINDOWS`), with the window score where there is one and NaN where the mechanism gives none. A run that is neither in the pool nor among the judged ones stops the cell.
    """
    import numpy as np                                         # noqa: PLC0415
    M7 = importlib.import_module(M7_MODULE)
    M14 = sys.modules.get(M14_MODULE)
    man = json.loads((ctx.dataset / "manifest.json").read_text())["runs"]
    train_set, judged_set = set(ctx.training_folds), set(ctx.judged_folds)
    calibration_pool = sorted(r for r in set(ctx.training_pool_runs) | set(ctx.calibration_runs)
                  if ctx.fold_of.get(r) in train_set
                  and not (man.get(r) or {}).get("sham"))
    t0 = time.time()
    calibration_pool_results: dict = {}
    # On P0 also the baseline of the block, (run, role) -> (result, baseline session)
    base_results: dict = {}
    missing_baselines: dict = {}
    on_p0 = ctx.protocol == "P0"

    def _baseline(r: str, role: str) -> None:
        try:
            res, which = _score_baseline(ctx, iface, state, r)
        except Exception as e:                                 # noqa: BLE001
            res, which = None, f"{type(e).__name__}: {e}"[:300]
        if res is None:
            missing_baselines[f"{r}/{role}"] = which
        else:
            base_results[(r, role)] = (res, which)

    if M14 is not None:
        M14.METER_CALIBRATION_POOL = True
    try:
        with _Surveillance(ctx, "calibration") as sv:
            for r in calibration_pool:
                try:
                    calibration_pool_results[r] = iface.score_run(state, ctx.dataset,
                                                          ctx.protocol, r)
                except Exception as e:                         # noqa: BLE001
                    calibration_pool_results[r] = {"run": r, "outcome": f"{type(e).__name__}: {e}",
                                       "table": None}
                if on_p0:
                    _baseline(r, "calibration_pool")
        if on_p0:
            with _Surveillance(ctx, "judgement") as sv_gb:
                for r in ctx.run:
                    if r in results:
                        _baseline(r, "judged")
    finally:
        if M14 is not None:
            M14.METER_CALIBRATION_POOL = False
    t_calibration_pool = time.time() - t0

    pieces = {k: [] for k in ("run", "role", "window_id", "score",
                              "time_s", "n_prefix")}
    counts = {"calibration_pool": 0, "judged": 0, "calibration_pool_baseline": 0, "judged_baseline": 0}
    without_windows: dict = {}
    unscored: dict = {}
    # (rows, table windows x nodes or None) per run, in the order of the pieces
    node_blocks: list = []
    entries = ([(r, "judged", results[r], None) for r in ctx.run
                if r in results and not (man.get(r) or {}).get("sham")]
               + [(r, "calibration_pool", calibration_pool_results[r], None) for r in calibration_pool]
               + [(r, f"{q}_baseline", res, which)
                  for (r, q), (res, which) in sorted(base_results.items())
                  if not (man.get(r) or {}).get("sham")])
    for r, role, res, session in entries:
        boot = ctx.fold_of.get(r)
        if (role.startswith("calibration_pool") and boot not in train_set) or \
                (role.startswith("judged") and boot not in judged_set):
            raise RuntimeError(f"meter: the run {r} ({boot}) is neither of the pool "
                               "nor of the judged ones and reaches the scoring")
        test = session or ctx.test_of.get(r)
        if not test:
            meta = _raw_meta(ctx.dataset, ctx.protocol, r)
            test = _name(meta.get("input_session") or meta.get("test_session") or "")
        read_windows = M7.READ_WINDOWS.get(test)
        if read_windows is None:
            without_windows[f"{r}/{role}"] = (f"{test} not read with the edges: "
                                              f"{res.get('outcome')}")
            continue
        w0, windows = read_windows
        s = np.full(len(windows), np.nan)
        tab = res.get("table")
        if res.get("outcome") == "ok" and tab is not None and len(tab):
            fin = _windows(tab)
            outside = sorted(set(fin.index.astype(int)) - set(windows.tolist()))
            if outside:
                raise RuntimeError(f"meter: {r} has scores on {len(outside)} "
                                   f"windows outside the __test without edges "
                                   f"(the first {outside[0]}): the edges were not "
                                   "removed")
            s = fin["s"].reindex(windows).to_numpy(dtype=np.float64)
            tn = _window_nodes(tab, windows)
        else:
            tn = None
            unscored[f"{r}/{role}"] = str(res.get("outcome"))[:300]
        wid = (windows - int(w0)).astype(np.int64)
        n_pre = (int((man.get(r) or {}).get("n_pre_windows", -1))
                 if not role.endswith("_baseline") else -1)
        pieces["run"].append(np.full(len(wid), r, dtype=object))
        pieces["role"].append(np.full(len(wid), role, dtype=object))
        pieces["window_id"].append(wid)
        pieces["score"].append(s)
        pieces["time_s"].append(wid.astype(np.float64) * METER_WINDOW_S)
        pieces["n_prefix"].append(np.full(len(wid), n_pre, dtype=np.int64))
        node_blocks.append((len(wid), tn))
        counts[role] += 1

    if not counts["calibration_pool"] or not counts["judged"]:
        raise RuntimeError(f"meter: pool {counts['calibration_pool']} runs and judged "
                           f"{counts['judged']}: the file cannot be used "
                           f"(without windows: {list(without_windows.items())[:3]})")
    arr = {k: np.concatenate(v) for k, v in pieces.items()}
    arr["run"] = arr["run"].astype(str)
    arr["role"] = arr["role"].astype(str)
    # `nodes` (str, sorted union) and `node_score` (float32, rows x nodes, NaN where the node is absent or has no score)
    node_names = sorted({str(c) for _, tn in node_blocks if tn is not None
                         for c in tn.columns})
    node_col = {c: j for j, c in enumerate(node_names)}
    pn = np.full((len(arr["window_id"]), len(node_names)), np.nan, dtype=np.float32)
    i0 = 0
    for n, tn in node_blocks:
        if tn is not None and tn.shape[1]:
            if len(tn) != n:
                raise RuntimeError(f"ATTRIBUTION: {len(tn)} node rows "
                                   f"against {n} windows")
            pn[i0:i0 + n, [node_col[str(c)] for c in tn.columns]] = (
                tn.to_numpy(dtype=np.float64).astype(np.float32))
        i0 += n
    arr["nodes"] = np.asarray(node_names, dtype=str)
    arr["node_score"] = pn
    in_sample, in_sample_why = calibration_pool_in_sample(ctx, state)
    info = {"signature": ctx.out.name, "arm": "name_free",
            "executor": "run_mechanisms", "model": ctx.model_name,
            "mechanism": ctx.mech.id, "protocol": ctx.protocol,
            "seed": int(seed), "dataset": str(ctx.dataset), "meter": ctx.meter,
            "scalar": METER_SCALAR, "window_s": METER_WINDOW_S,
            "edges": "removed the first window of every session and the last one "
                     "except for the __pre (M7.load_session)",
            "window_id": "window of the __test minus its first window "
                         "before the edges, the coordinates of the labels",
            "n_run": dict(counts), "runs_without_windows": without_windows,
            "runs_without_score": unscored,
            "missing_baselines": missing_baselines,
            "calibration_pool_in_sample": in_sample,
            "calibration_pool_in_sample_why": in_sample_why,
            "holdout": ("on P0 the reference is the first 60% of the __pre "
                       "(window_id < ceil(0.6 * n_pre_windows)), without the "
                       "first window and without the embargo of 30, which the hold-out "
                       "replaces" if on_p0 else "does not apply (P1)"),
            "baseline_rows": ("roles *_baseline: the baseline of the block with the model "
                           "adapted on the __pre of the run, window_id of the "
                           "baseline minus its first window"
                           if on_p0 else "none (P1)"),
            "training_folds": sorted(train_set), "judged_folds": sorted(judged_set),
            "calibration_pool_seconds": round(t_calibration_pool, 2),
            # attribution rule, section 1
            "attribution": "node",
            "node_score": ("maximum of the (node, window) score of the "
                               "mechanism over the rows of the node (two processes "
                               "with the same name: the higher), the same "
                               "rows as `_windows`: the maximum over the nodes is the "
                               "window score; NaN where the node has no "
                               "score"),
            "exact_node_score": True,
            "attribution_version": "attribution_20261026 v1"}
    arr["info"] = np.array(json.dumps(info, default=str))
    name = meter_file_name(ctx, seed)
    final = ctx.out / name
    tmp = ctx.out / f".{name}.{os.getpid()}.tmp"
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **arr)  # lossless: the per-node scores are heavy (register 3.16)
    os.replace(tmp, final)
    print(f"  meter: {final.name}, calibration pool {counts['calibration_pool']} runs, judged "
          f"{counts['judged']}, {len(arr['window_id'])} rows, "
          f"{int(np.isfinite(arr['score']).sum())} with a score, pool "
          f"{t_calibration_pool:.1f} s", flush=True)
    return {"file": str(final), "n_run": dict(counts),
            "rows": int(len(arr["window_id"])),
            "runs_without_windows": without_windows,
            "runs_without_score": unscored,
            "missing_baselines": missing_baselines,
            "calibration_pool_seconds": round(t_calibration_pool, 2),
            "calibration_pool_sessions": sorted(sv.read),
            "judged_baseline_sessions": sorted(sv_gb.read) if on_p0 else []}


def _meter_output(ctx: Ctx, seed: int, iface, state: dict,
                  results: dict) -> None:
    """With the placeholder: writes the file and puts the pool into the seed's trace."""
    if not ctx.meter:
        return
    m = _meter_calibration_pool_and_file(ctx, seed, iface, state, results)
    u = ctx.outputs[seed]
    u["trace"]["calibration_sessions"] = sorted(
        set(u["trace"]["calibration_sessions"]) | set(m.pop("calibration_pool_sessions")))
    u["trace"]["judged_sessions"] = sorted(
        set(u["trace"]["judged_sessions"]) | set(m.pop("judged_baseline_sessions")))
    u["meter"] = m


def pd_num(series):
    """The column as numbers, with NaN where it is not one."""
    import pandas as pd                                        # noqa: PLC0415
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)


def _scalars(d: dict) -> dict:
    """Only the scalar fields, that is those that fit in a CSV column."""
    return {k: v for k, v in (d or {}).items()
            if v is None or isinstance(v, (int, float, str, bool))}


class _M7Scorer:
    """M7 and M7b in the adapter's shape, for the operating point only.

    `M7.run_run` stays what makes the rows, the rank and the gate: here the window score is built with the same operators (`build_state`, `score`, the entry's aggregator), plus M12's embargo: on P0 the support loses the last 30 windows of the `__pre` and judging starts where the `__pre` ends, so the windows on which false alarms are counted are not those of the support. Nothing is learned from other recordings: the state has no adaptation sessions.

    `prepare_cell`, `score_run` and `score_session` are the adapter interface shared with the mechanism modules, and keep their names; so do the keyword parameters of `prepare_cell`.
    """

    def __init__(self, aggregator: str):
        self.aggregator = aggregator

    @staticmethod
    def _m7():
        return importlib.import_module(M7_MODULE)

    def prepare_cell(self, dataset: Path, protocol: str, *,
                      training_run: list[str] | None, seed: int,
                      device: str = "auto", **hyper) -> dict:
        return {"mechanism": f"M7 {self.aggregator}", "protocol": protocol,
                "adaptation_sessions": [], "anomalous_only_sessions": [],
                "outcome": "ok", "counters": {}}

    def _score_tables(self, df_ref, ref_cols, ref_name, df_t, test_cols, meta, run):
        import numpy as np                                     # noqa: PLC0415
        import pandas as pd                                    # noqa: PLC0415
        M7 = self._m7()
        cols = [c for c in ref_cols if c in test_cols]
        # The origin before the meter's edges, if they were removed (M7.w0_of)
        w0 = M7.w0_of(df_t)
        support, removed, limit = M7.trim_support(df_ref, ref_name,
                                                  EMBARGO_PER_SIDE)
        judged = df_t
        if limit is not None and M7.internal_boundary(ref_name, run):
            judged = df_t[df_t["window_id"].to_numpy(dtype=np.int64) >= limit]
        state7, _ = M7.build_state(support, cols)
        if not state7:
            return None, "without_state"
        p = M7.score(judged, cols, state7, loo=False,
                         aggregator=self.aggregator)
        tab = pd.DataFrame({"node_name": p["node_name"],
                            "window_id": p["window_id"].astype(np.int64),
                            "score": p["d"].astype(float)})
        if meta is not None:
            tab["anomalous"] = M7.anomalous_windows_by_row(
                tab["window_id"].to_numpy(), meta,
                float(meta.get("window_size_s", 10.0)), w0)
        return tab, "ok"

    def score_run(self, state: dict, dataset: Path, protocol: str,
                      run: str) -> dict:
        M7 = self._m7()
        meta = M7.read_meta(dataset, protocol, run)
        ref, test = M7.session_of(meta, "ref"), M7.session_of(meta, "test")
        df_ref, ref_cols = M7.load_session(dataset, ref)
        df_t, test_cols = M7.load_session(dataset, test)
        tab, outcome = self._score_tables(df_ref, ref_cols, ref, df_t, test_cols,
                                          meta, run)
        return {"run": run, "outcome": outcome, "target_name": M7.target_of(meta),
                "table": tab, "counters": {},
                "read_sessions": [M7.session_name(ref), M7.session_name(test)]}

    def score_session(self, state: dict, dataset: Path, session: str):
        import pandas as pd                                    # noqa: PLC0415
        M7 = self._m7()
        ref, _host, reason = M7.session_support(
            dataset, state["protocol"], session)
        empty = pd.DataFrame(columns=["node_name", "window_id", "score"])
        if ref is None:
            empty.attrs.update(outcome=reason, read_sessions=[])
            return empty
        df_ref, ref_cols = M7.load_session(dataset, ref)
        df_t, test_cols = M7.load_session(dataset, M7.session_path(session))
        tab, outcome = self._score_tables(df_ref, ref_cols, ref, df_t, test_cols,
                                          None, None)
        read_sessions = [M7.session_name(ref), M7.session_name(session)]
        if tab is None:
            empty.attrs.update(outcome=outcome, read_sessions=read_sessions)
            return empty
        tab.attrs.update(outcome="ok", read_sessions=read_sessions,
                         support=M7.session_name(ref))
        return tab


def _run_adapter(ctx: Ctx, seed: int):
    """THE GENERIC ADAPTER of the mechanisms that learn from several boots.

    It is used by M12, M13 and the new mechanisms (M14, M15, M16), with the interface written in M12 and M13:
        prepare_cell(dataset, protocol, *, training_run, seed, device="auto", **hyper) -> state
            with state["adaptation_sessions"] (list) and, if present, state["anomalous_only_sessions"];
        score_run(state, dataset, protocol, run) -> dict with run, outcome ("ok" or the reason), target_name, table (node_name, window_id, score, anomalous), counters, read_sessions;
        score_session(state, dataset, session) -> DataFrame with node_name, window_id, score (reason and outcome in `attrs`).
    The order is fixed: `prepare_cell` ONCE on the whitelist, the judged runs, the threshold on the unused training windows, the negatives. Each phase is under its own surveillance, and the trace is what the surveillance counted. The per-run measures are the module's `measures` if it has one, otherwise M12's (AP and target rank); the gate is the module's `gate` if it has one, and for M13 it is M12's.
    """
    M = _module(ctx.mech)
    M12m = _module(REGISTRY["M12"])
    for f in ("prepare_cell", "score_run", "score_session"):
        if not callable(getattr(M, f, None)):
            raise SystemExit(f"{ctx.mech.module} has no {f}: it does not have the interface "
                             "of the adapter, and it is not invented")
    if int(getattr(M12m, "EMBARGO_WINDOWS", -1)) != int(EMBARGO_PER_SIDE):
        raise SystemExit(
            f"M12.EMBARGO_WINDOWS={getattr(M12m, 'EMBARGO_WINDOWS', None)} and "
            f"core.EMBARGO_WINDOWS_PER_SIDE={EMBARGO_PER_SIDE}: one constant, "
            "one name, and here they are two and different")
    if not ctx.training_pool_runs:
        raise SystemExit(
            "the whitelist of the pool is empty: the training boots are needed "
            "in --training-folds, and the plan must pass them. "
            "Without them, the pool is not «everything that is not judged»"
            + (f" (discarded because of the reference: {len(ctx.discarded_training_pool_runs)})"
               if ctx.discarded_training_pool_runs else ""))
    measures = getattr(M, "measures", None) or M12m.measures
    gate = getattr(M, "gate", None)
    if gate is None and ctx.mech.id == "M13":
        gate = M12m.gate
    hyper = {k: v for k, v in ctx.hyper.items() if k in ctx.mech.hyperparameters}

    t0 = time.time()
    with _Surveillance(ctx, "adaptation") as sv_a:
        state = M.prepare_cell(ctx.dataset, ctx.protocol,
                                training_run=list(ctx.training_pool_runs),
                                seed=int(seed), device=ctx.device,
                                **hyper)
    t_prepare = time.time() - t0
    declared = {_name(s) for s in (state.get("adaptation_sessions") or [])}
    outside = sorted(declared - ctx.admitted["adaptation"][0])
    if outside:
        raise SystemExit(f"{ctx.mech.id} declares that it learned from sessions "
                         f"outside the whitelist: {outside[:6]}")
    adaptation = declared | sv_a.read
    anomaly_only = {_name(s) for s in (state.get("anomalous_only_sessions") or [])}

    results: dict = {}
    t1 = time.time()
    with _Surveillance(ctx, "judgement") as sv_g:
        for r in ctx.run:
            try:
                results[r] = M.score_run(state, ctx.dataset,
                                             ctx.protocol, r)
            except Exception as e:                             # noqa: BLE001
                results[r] = {"run": r, "outcome": f"{type(e).__name__}: {e}",
                              "table": None, "counters": {},
                              "read_sessions": []}
    t_judge = time.time() - t1

    po = _operating_point(ctx, M, state, results, adaptation, anomaly_only)

    rows, cases = [], []
    for i, r in enumerate(ctx.run, 1):
        res = results[r]
        cont = _scalars(res.get("counters") or {})
        row = {"run": r, "seed": seed, "fold": ctx.fold_of.get(r),
               "condition": ctx.mech.condition,
               "reference": ctx.reference_of.get(r)}
        tab = res.get("table")
        if res.get("outcome") != "ok" or tab is None:
            row.update(cont)
            row.update(outcome="FAILED", reason=str(res.get("outcome")),
                       number_that_fails=json.dumps(
                           {k: cont.get(k) for k in
                            ("n_test_rows", "medians_votes",
                             "mask_selectivity", "n_anomalous_rows")
                            if k in cont}, default=str))
            rows.append(row)
            print(f"  {i:3d}/{len(ctx.run)} {r[-44:]:46s} FAILED   "
                  f"{row['reason']}", flush=True)
            continue
        e = dict(cont)
        e["target_name"] = str(res.get("target_name") or "")
        e.update(measures(tab, e["target_name"]))
        scores = e.pop("node_scores", None)
        named = e.pop("indicated", None)
        if gate is not None:
            verdict, reason = gate(e)
        else:
            verdict, reason = "OK", ("the module has no gate of its own: "
                                     "conditions.py reads the condition again")
        row.update(e)
        row.update(po["per_run"].get(r, {}))
        row.update(outcome=("ok" if verdict == "OK" else "FAILED"),
                   reason=reason,
                   number_that_fails=json.dumps(
                       {k: e.get(k) for k in ("n_test_rows", "medians_votes",
                                              "mask_selectivity")},
                       default=str))
        rows.append(row)
        cases.append(Case(run=r, raw_target=e["target_name"],
                          named=named, abstained=named is None,
                          scores=scores,
                          candidates=list(scores) if scores else None))
        print(f"  {i:3d}/{len(ctx.run)} {r[-44:]:46s} {row['outcome']:7s}"
              + (f"  fails: {reason}" if row["outcome"] != "ok" else ""),
              flush=True)

    runs_read = sorted(r for r, res in results.items()
                       if res.get("read_sessions"))
    ctx.outputs[seed] = {
        "trace": {
            "judged_runs": runs_read,
            "adaptation_sessions": sorted(adaptation),
            "calibration_sessions": sorted(po["calibration_sessions"]),
            "judged_sessions": sorted(sv_g.read | po["sessions_negative"]),
        },
        "operating_point": po["synthesis"],
        "counters": {
            **_scalars(state.get("counters") or {}),
            "n_allowlist_runs": len(ctx.training_pool_runs),
            "n_training_pool_boots": len({ctx.fold_of.get(r) for r in ctx.training_pool_runs}),
            "n_judged_runs": len(ctx.run),
            "n_judged_runs_read": len(runs_read),
            "n_runs_refused_for_reference": len(ctx.rejected_runs),
            "reads_refused_from_watch": len(sv_a.refused)
            + len(sv_g.refused),
            "seconds_prepare_cell": round(t_prepare, 2),
            "judgement_seconds": round(t_judge, 2),
            "calibration_seconds": po["synthesis"]["calibration_seconds"],
            "seconds_negative": po["synthesis"]["seconds_negative"],
        },
        "calibration_pool": {"fold": list(ctx.training_pool_folds), "run": list(ctx.training_pool_runs),
                  "discarded": dict(ctx.discarded_training_pool_runs)},
    }
    print(f"  calibration pool {len(ctx.training_pool_runs)} runs in {t_prepare:.1f} s, judgment "
          f"{t_judge:.1f} s, threshold {po['synthesis']['calibration_seconds']} s, "
          f"negatives {po['synthesis']['seconds_negative']} s", flush=True)
    # With the meter placeholder, the pool and the score file
    _meter_output(ctx, seed, M, state, results)
    return rows, cases


EXECUTORS = {
    "M13": _run_adapter,
    "M12": _run_adapter,
    "M1": _run_m1,
    "M2": _run_m2,
    "M3": _run_m3,
    "M4": _run_m4,
    "M5": _run_m5,
    "M6": _run_m6,
    "M7": lambda ctx, seed: _run_m7(ctx, seed, "max"),
    "M7b": lambda ctx, seed: _run_m7(ctx, seed, "share_outside"),
    "M8": _run_m8,
}


# ===========================================================================
# THE REGISTRATION OF THE ADAPTER MECHANISMS.
# A new mechanism that has `prepare_cell`, `score_run` and `score_session` comes in with ONE call: entry in REGISTRY, aliases bare, with the `name_free_` prefix and per variant (the scheduler strips `name_free_` and passes `M14_<variant>`), executor = the adapter. Three places to keep aligned by hand are the way they get misaligned: with `M12_hard_negative` missing from ALIASES, 193 cells died on the name.
# ===========================================================================

def register_adapter_mechanism(mech: Mechanism,
                               variants: tuple[str, ...] = ()) -> None:
    """Puts an adapter mechanism into REGISTRY, ALIASES and EXECUTORS."""
    if mech.operating_point != "adapter":
        raise ValueError(f"{mech.id}: operating_point must be 'adattatore'")
    if mech.id in REGISTRY:
        raise ValueError(f"{mech.id} is already registered")
    REGISTRY[mech.id] = mech
    k = mech.id
    for a in (k, f"name_free_{k}", f"m{k[1:]}"):
        ALIASES[a.lower()] = k
    for v in variants:
        ALIASES[f"{k}_{v}".lower()] = k
        ALIASES[f"name_free_{k}_{v}".lower()] = k
    EXECUTORS[k] = _run_adapter


# screening. M14, M15 AND M16 ARE REGISTERED HERE, one call per mechanism. The three modules have the three adapter functions, and `_run_adapter` checks it again before calling them. The variants are the names the scheduler passes after stripping `name_free_` (name_free_masked_autoencoder_affine_map -> M15_affine): the real variant of M15 and the branch of M16 arrive through --hyper, like M12's `approach`.
# THE HYPERPARAMETERS ARE THE KEYS OF THE MODULES' `DEFAULT`, written here and not imported: importing the modules would mean loading torch at every `--check-catalogue`. The adapter passes only these keys (`_run_adapter`, the line filtering on mech.hyperparameters) and the module dies on a key it does not know (M14's hyperparameter resolution), so a misalignment shows at the first cell instead of running silently. M15 passes to M14 the keys that are not its own, M16 to M14 or M15: this is why the tuples add up.
# deterministic=True holds as for M13: reproducible given the seed, which comes from the cell; the catalogue declares them stochastic, that is eight seeds.
_HYPER_M14 = ("architecture", "L", "latent", "hidden", "lr", "epochs",
              "lotto", "column_dropout")
_HYPER_M15 = ("variant", "steps_affine", "lr_affine", "affine_penalty") + _HYPER_M14
_HYPER_M16 = ("alpha", "n_negatives", "normal_branch") + _HYPER_M15
_CONDITION_AS_M12 = ("invariance to renaming, plus the selectivity of the "
                     "mask of absences under 0.5 (the conditions of M12, "
                     "copied in conditions.CONDITIONS_MECHANISMS)")
register_adapter_mechanism(Mechanism(
    id="M14", module="M14_shared_network",
    title="a small network shared by all the nodes",
    route="function",
    call="adapter: prepare_cell once, score_run per run, "
         "score_session for the threshold and the negatives",
    deterministic=True,
    determinism_source="explicit seed on torch and numpy; early stopping "
                       "on the most recent boot per machine",
    condition=_CONDITION_AS_M12,
    computed_where="gate and selectivity of the mask of M12 on the rows "
                   "of the adapter",
    primary_field="auc_pr",
    protocols=("P0", "P1"),
    hyperparameters=_HYPER_M14,
    note="it learns from the __pre of the whitelist only, that is from the training "
         "boots of the split. GPU lane.",
    operating_point="adapter"), variants=("shared_network",))
register_adapter_mechanism(Mechanism(
    id="M15", module="M15_light_adaptation",
    title="M14 plus the light adaptation on the clean stretch of the run",
    route="function",
    call="adapter: prepare_cell once, score_run per run, "
         "score_session for the threshold and the negatives",
    deterministic=True,
    determinism_source="that of M14; the adaptation is deterministic given "
                       "the stretch",
    condition=_CONDITION_AS_M12,
    computed_where="gate and selectivity of the mask of M12 on the rows "
                   "of the adapter",
    primary_field="auc_pr",
    protocols=("P0", "P1"),
    hyperparameters=_HYPER_M15,
    note="recalibration of the scale per node or affine per column, on the 30 "
         "reference windows of the run and never beyond. GPU lane.",
    operating_point="adapter"), variants=("recalibration", "affine"))
register_adapter_mechanism(Mechanism(
    id="M16", module="M16_two_phase",
    title="the two-phase scheme on top of the shared network",
    route="function",
    call="adapter: prepare_cell once, score_run per run, "
         "score_session for the threshold and the negatives",
    deterministic=True,
    determinism_source="that of the normal branch, M14 or M15",
    condition=_CONDITION_AS_M12,
    computed_where="gate and selectivity of the mask of M12 on the rows "
                   "of the adapter",
    primary_field="auc_pr",
    protocols=("P0", "P1"),
    hyperparameters=_HYPER_M16,
    note="a prototype of the degradation per type from the pool of the training "
         "boots, statistics of the fusion on clean windows never "
         "trained on. Alpha 0 is exactly M14. GPU lane.",
    operating_point="adapter"), variants=("two_phase",))


def check_catalogue_names(path: Path = CATALOGUE) -> dict:
    """Every catalogue entry with this executor must resolve here.

    screening. The name is resolved as the scheduler passes it, that is stripped by the scheduler's `bare_name` (imported, not copied: the prefixes live in one place, the scheduler's catalogue prefixes). For every entry it checks that the bare name resolves, that it resolves to the mechanism the entry declares, that its executor exists, and it lists next to it the protocols the catalogue declares and this executor does not accept.
    """
    problems: list[str] = []
    try:
        import yaml                                            # noqa: PLC0415
        cat = yaml.load(path.read_text(),
                        Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    except Exception as e:                                     # noqa: BLE001
        return {"state": "catalogue not readable",
                "reason": f"{type(e).__name__}: {e}",
                "problems": [f"{path} not read"]}
    try:
        from ros2_anomaly.orchestration.scheduler import bare_name                           # noqa: PLC0415
    except Exception as e:                                     # noqa: BLE001
        bare_name = None
        problems.append(f"scheduler.bare_name cannot be imported ({type(e).__name__}: "
                        f"{e}): the name is checked as it is")
    # The catalogue names this executor by the path the launch read (`orchestratore/esegui_meccanismi.py`).
    entries = [v for v in (cat.get("models") or [])
               if str(v.get("executor") or "").split(",")[0].strip()
               .endswith("run_mechanisms.py")]
    resolved: dict[str, str | None] = {}
    extra_protocols: dict[str, list] = {}
    for v in entries:
        ident = str(v.get("id"))
        bare = bare_name(ident) if bare_name else ident
        key = resolve_name(bare)
        resolved[ident] = key
        if key is None:
            problems.append(f"{ident}: the scheduler passes {bare!r} and here it does not "
                            "resolve")
            continue
        if key not in EXECUTORS:
            problems.append(f"{ident}: it resolves to {key}, which has no "
                            "executor")
        declared = v.get("mechanism")
        if declared and str(declared) != key:
            problems.append(f"{ident}: it resolves to {key} and the entry declares "
                            f"mechanism {declared}")
        executable = v.get("runnable_name")
        if executable and resolve_name(str(executable)) != key:
            problems.append(f"{ident}: runnable_name {executable!r} resolves "
                            f"to {resolve_name(str(executable))}, not to {key}")
        extra = (sorted(set(map(str, v.get("accepted_protocols") or ()))
                        - set(REGISTRY[key].protocols))
                 if key in REGISTRY else [])
        if extra:
            extra_protocols[ident] = extra
    return {"state": "ok" if not problems else "PROBLEMS",
            "catalogue": str(path), "entries": len(entries), "resolved": resolved,
            "problems": problems,
            "protocols_declared_and_not_accepted": extra_protocols}


# ===========================================================================
# THE FLOORS. The floors module is CALLED, not rewritten.
# ===========================================================================

def _mechanism_floors(rows: list[dict]) -> dict:
    """The floors the mechanism emits BY ITSELF, in its own rows.

    It avoids saying «floor missing» where the floor is there and the mechanism wrote it: M5 emits `constant_numerator_floor` and `random_rank_floor`, M8 `constant_node_floor`, `floor_set_a_draw` and `constant_node_clean_floor`, M4 `constant_node_floor`. The distinct values that appear are reported, because a floor that is 1.000 on every row is the finding to read.
    """
    found: dict[str, list] = {}
    for r in rows:
        for k, v in r.items():
            if "floor" in str(k).lower() and not isinstance(v, (list, dict)):
                found.setdefault(str(k), [])
                if v not in found[str(k)]:
                    found[str(k)].append(v)
    return {k: (v[0] if len(v) == 1 else v) for k, v in sorted(found.items())}


def floors_alongside(ctx: Ctx, cases: list[Case],
                     rows: list[dict] | None = None) -> dict:
    """The constant node and the blind prior, next to the attribution number.

    Why they are mandatory: the target is `/move_group` in all runs of the real-node arm, so whoever always answers that name has accuracy 1.000 on that subset and 0.377-0.400 on all of them. An attribution number without that row next to it cannot be read.
    """
    if not cases:
        own = _mechanism_floors(rows or [])
        return {"state": ("the mechanism itself emits the floors"
                          if own else "MISSING"),
                "reason": ("this executor has no ranking of nodes from "
                           "which to compute the floor of the constant node, "
                           "because the mechanism does not emit one per run. The "
                           "floors of its number are in its own "
                           "rows, below, and they are the ones it "
                           "measured" if own else
                           "the mechanism emitted no ranking of "
                           "nodes on any run and no floor of its own: "
                           "an attribution floor without candidates is not "
                           "defined, and it is not invented"),
                "floors_in_rows_of_mechanism": own,
                "n_rows": len(rows or [])}
    from ros2_anomaly.orchestration import floors as P                                      # noqa: PLC0415
    from ros2_anomaly.evaluation.localization import LocalizationCase, localization_metrics

    minimal = 0
    ours = []
    for c in cases:
        culprit = P.exact_node(c.raw_target) if c.raw_target \
            else None
        cand = c.candidates
        if cand is None:
            # Minimal candidates: the culprit and the constant node. With these the first-name accuracy is exact and EVERYTHING else cannot be read, and the row says so.
            cand = sorted({x for x in (culprit, P.DECLARED_CONSTANT_NODE)
                           if x})
            minimal += 1
        ours.append(LocalizationCase(
            window=c.run, culprit=culprit, named=c.named,
            abstained=bool(c.abstained), detected=True,
            scores=(c.scores if c.scores else None),
            candidates=(None if c.scores else cand),
            target=c.raw_target or None))

    mine = localization_metrics(ours)
    # THE CONSTANT NODE IN TWO FORMS, and both are needed because a single one does not compare with the mechanism's number. Without a ranking the floor is a NOMINATOR: precision, recall and false attribution are defined and the first-name accuracy is NOT, it comes out `None`. With the ranking (declared node first, the others tied below) the first-name accuracy is defined, and it is the one that goes next to the mechanism's `a@1`. Asking only for the first form printed `None` in place of the mandatory floor, that is it made disappear the row that the verdict of the eight, par. 7, imposes. Inside the ranked form the normalised margin is 1.0 by construction and is not read: the floors module itself declares it.
    constant = P.constant_node_floor(ours)
    try:
        constant_ranked = P.constant_node_floor(
            ours, with_ranking=True).riga()
    except Exception as e:                                     # noqa: BLE001
        constant_ranked = {"floor": "constant_node_with_ranking",
                           "state": "MISSING",
                           "reason": f"{type(e).__name__}: {e}"}
    try:
        probes = P.declared_probes(ctx.dataset)
        blind = P.blind_prior_floor(ours, probes).riga()
    except Exception as e:                                     # noqa: BLE001
        blind = {"floor": "blind_prior", "state": "MISSING",
                 "reason": f"{type(e).__name__}: {e}"}
    return {
        "state": "computed",
        "unit": "one run, one case: the attribution of these mechanisms is "
                 "per run and not per window",
        "n_cases": len(ours),
        "cases_with_min_candidates": minimal,
        "min_candidate_warning": (
            # Two different cases, and the first version merged them into one. If the mechanism names nobody (M8, which emits a SET) not even the first-name accuracy is defined, and saying «only a@1 can be read» sent the reader to a field that is not there.
            ("this mechanism names no node: it emits a set, "
             "so NO first-name metric is defined for it. The "
             "floor of the constant node below is the floor "
             "of the EVALUATION SET, not a comparison with the mechanism: it "
             "emits the floors of its number itself in the columns "
             "`constant_node_floor` and `random_draw_ensemble_floor` of "
             "cells.csv, and its coverage is in `coverage`"
             if all(c.named is None for c in cases) else
             "where the candidates are minimal ONLY accuracy_at_1 is read: the "
             "rank and the recall are not defined") if minimal else ""),
        "mechanism": {"accuracy_at_1": mine.accuracy_at_k.get(1),
                       "accuracy_at_3": mine.accuracy_at_k.get(3),
                       "abstention_rate": mine.abstention_rate,
                       "n_evaluable": mine.n_evaluable},
        "constant_node_floor": constant.riga(),
        "floor_constant_node_with_ranking": constant_ranked,
        "blind_prior_floor": blind,
        "note": ("the other seven mandatory floors are NOT computed here: "
                 "the `floors` cell of the scheduler computes them, once per "
                 "evaluation set and with the same aggregation as the "
                 "models"),
    }


# ===========================================================================
# THE SUMMARY ACROSS SEEDS, with the determinism rule
# ===========================================================================

def across_seeds(mech: Mechanism, per_seed: dict[int, float | None]) -> dict:
    clean_values = {s: v for s, v in per_seed.items() if v is not None and v == v}
    if not clean_values:
        return {"state": "not computable",
                "reason": f"no value of {mech.primary_field} on any "
                          "seed: the cells are either FAILED or the field is not there"}
    try:
        return {"state": "ok", "field": mech.primary_field,
                **core.statistic_across_seeds(
                    clean_values, deterministic=mech.deterministic)}
    except Exception as e:                                     # noqa: BLE001
        return {"state": "refused by core.statistic_across_seeds",
                "reason": f"{type(e).__name__}: {e}",
                "values": {str(k): v for k, v in clean_values.items()}}


# ===========================================================================
# main
# ===========================================================================

def _as_list(value, cast=str) -> list:
    """'a,b c' and ['a','b'] become the same list."""
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    items = []
    for v in value:
        for piece in str(v).replace(",", " ").split():
            items.append(cast(piece))
    return items


EMPTY_TRACE = {"judged_runs": [], "adaptation_sessions": [],
               "calibration_sessions": [], "judged_sessions": []}


def _trace_from_meta(ctx: Ctx, rows: list[dict]) -> dict:
    """The trace of the mechanisms that read with their own readers (M2, M4-M6, M8).

    screening. These do not go through M7's hook, so the trace is built from the meta of the runs they judged: their reference and their test. A judged run that was not requested appears by name even if its meta cannot be opened: the downstream check must see it.
    """
    judged_runs = sorted({str(r.get("run")) for r in rows
                          if r.get("run") and not str(r["run"]).startswith("(")
                          and str(r["run"]) not in ctx.rejected_runs})
    sessions = set()
    for r in judged_runs:
        for s in (ctx.reference_of.get(r), ctx.test_of.get(r)):
            if s:
                sessions.add(s)
    return {"judged_runs": judged_runs, "adaptation_sessions": [],
            "calibration_sessions": [], "judged_sessions": sorted(sessions)}


def _merge_traces(traces: list[dict]) -> dict:
    merged = {k: set() for k in EMPTY_TRACE}
    for t in traces:
        for k in merged:
            merged[k] |= set(t.get(k) or ())
    return {k: sorted(v) for k, v in merged.items()}


def _refusal(out: Path, result: dict, reason: str) -> int:
    """A cell refused before starting: code 2, and the outcome says so."""
    print(f"REFUSED: {reason}", file=sys.stderr)
    out.mkdir(parents=True, exist_ok=True)
    result.update(state="refused", reason=reason,
                  trace=dict(EMPTY_TRACE), counters={})
    (out / "outcome.json").write_text(json.dumps(result, indent=1, default=str))
    return 2


def main(argv: list[str] | None = None) -> int:
    """The command line; the meter hooks are removed on exit in any case.

    The worker calls this main in the same process cell after cell, so `M7.EDGES`, `M7.READ_WINDOWS` and `M14.POOL_METER` go back to their previous state even when the cell breaks: a cell without the placeholder after one with it must read without edges.
    """
    try:
        return _main(argv)
    finally:
        m7 = sys.modules.get(M7_MODULE)
        if m7 is not None:
            m7.EDGES = False
            getattr(m7, "READ_WINDOWS", {}).clear()
        m14 = sys.modules.get(M14_MODULE)
        if m14 is not None and hasattr(m14, "METER_CALIBRATION_POOL"):
            m14.METER_CALIBRATION_POOL = False


def _main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    # The check of the catalogue names, on its own.
    if "--check-catalogue" in argv:
        outcome = check_catalogue_names()
        print(json.dumps(outcome, indent=1, default=str))
        return 0 if outcome.get("state") == "ok" else 2

    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, type=Path)
    ap.add_argument("--protocols", nargs="*", default=["P0"],
                    help="one or more protocols; synonym --protocol")
    ap.add_argument("--protocol", dest="protocols", nargs="*",
                    help=argparse.SUPPRESS)
    ap.add_argument("--mechanism", default=None,
                    help=f"one of {sorted(REGISTRY)}")
    ap.add_argument("--models", nargs="*", default=None,
                    help="synonym of --mechanism: it is the name the scheduler "
                         "passes to the name_free arm")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seeds", nargs="*", default=None,
                    help=f"by default the eight frozen seeds {list(FROZEN_SEEDS)}; "
                         "a deterministic mechanism runs only once")
    ap.add_argument("--training-folds", nargs="*", default=None,
                    dest="training_folds")
    ap.add_argument("--calibration-fold", nargs="*", default=None,
                    dest="calibration_fold")
    ap.add_argument("--judged-folds", nargs="*", default=None)
    ap.add_argument("--run", default=None, help="a single run, for a smoke test")
    ap.add_argument("--how-many", type=int, default=0,
                    help="first N judgeable runs, 0 = all")
    ap.add_argument("--hyper", nargs="*", default=None, metavar="KEY=VALUE",
                    help="the hyperparameters of the chosen mechanism")
    ap.add_argument("--without-floors", action="store_true",
                    dest="without_floors",
                    help="NOT for numbers to be quoted: an attribution number "
                         "without its floor is not published")
    # The four levers of the name_free arm. Three of them STOP the cell with 2, below: accepted «so as not to kill the cell» they would do nothing, and multiply the cells (16,640 cells for 4,160 computations).
    for b in ("--min-peers", "--max-rows-fit", "--representation", "--role"):
        ap.add_argument(b, default=None, dest=b[2:].replace("-", "_"))
    a = ap.parse_args(argv)

    result: dict = {"version": VERSION, "protocols": {}}
    name = a.mechanism or (a.models[0] if a.models else None)
    if not name:
        return _refusal(a.out, result, "--mechanism (or --models) is needed, with "
                        f"one of {sorted(REGISTRY)}")
    key = resolve_name(name)
    if key is None:
        catalogue = check_catalogue_names()
        result["catalogue"] = catalogue
        return _refusal(
            a.out, result,
            f"unknown mechanism {name!r}: this executor runs {sorted(REGISTRY)}. "
            "A name that is not recognised does NOT become a default, because a "
            "cell that runs on the wrong model produces a plausible "
            f"number. The catalogue: {catalogue.get('problems')}")
    mech = REGISTRY[key]
    result.update(mechanism=mech.id, title=mech.title, route=mech.route)

    if a.representation not in (None, "-", "canonical_without_names",
                                  "without_names"):
        return _refusal(
            a.out, result,
            f"--representation {a.representation!r}: these mechanisms "
            "ARE the name-free lane by construction, and they cannot run in "
            "the by-name one. Refused instead of running and making people believe the "
            "opposite")
    # THE INERT LEVERS STOP THE CELL.
    inert = {k: v for k, v in (("min_peers", a.min_peers),
                               ("max_rows_fit", a.max_rows_fit),
                               ("role", a.role)) if v is not None}
    if inert:
        return _refusal(
            a.out, result,
            f"levers of the classic lane {inert}: these mechanisms do not "
            "use them, and cells that differ only by them are copies with "
            "different signatures and the same number. The plan must not pass them "
            "(tied_values=[None] for run_mechanisms)")
    # A PROTOCOL THAT IS NOT ACCEPTED EXITS WITH 2. Exiting 0 without cells.csv gives «ok» cells without any output (1,616 of them on P3).
    protocols = _as_list(a.protocols) or ["P0"]
    not_accepted = [p for p in protocols if p not in mech.protocols]
    if not_accepted:
        return _refusal(
            a.out, result,
            f"{mech.id} accepts {list(mech.protocols)} and the cell asks for "
            f"{not_accepted}: the plan must not generate this cell")
    # A mechanism that chooses its runs itself is refused, because it would read the test of the split.
    if mech.run_selection != "exact":
        return _refusal(a.out, result, f"{mech.id}: {mech.operating_point_note}")

    hyper = {}
    for piece in (a.hyper or []):
        if "=" not in piece:
            return _refusal(a.out, result,
                            f"--hyper wants KEY=VALUE, received {piece!r}")
        k, v = piece.split("=", 1)
        try:
            hyper[k] = json.loads(v)
        except json.JSONDecodeError:
            hyper[k] = v
    # The meter placeholder arrives among the hyperparameters (scheduler, mechanisms branch, «--hyper») and is removed here, before anything else: it is not a hyperparameter and does not reach the mechanism. Without the placeholder nothing changes.
    meter = hyper.pop("__meter", None)
    if meter is not None:
        meter = str(meter)
        if meter not in METER_ALLOWED:
            return _refusal(a.out, result, f"__metro={meter!r}: so scrivere solo "
                            f"{list(METER_ALLOWED)}")
        if mech.operating_point not in ("m7", "adapter"):
            return _refusal(
                a.out, result,
                f"__meter={meter}: {mech.id} has no window score "
                f"({mech.operating_point_note or mech.operating_point}), so it has "
                "nothing to write for the meter. The plan must not generate "
                "this cell with the placeholder")
    if meter:
        result["meter"] = meter
    ignored = sorted(set(hyper) - set(mech.hyperparameters), key=perimeter.hyperparameter_key(name))
    if ignored:
        print(f"# WARNING: {ignored} are not hyperparameters of {mech.id} "
              f"({list(mech.hyperparameters)}): they are written into the provenance and "
              f"NOT passed, instead of pretending they act")

    seeds = _as_list(a.seeds, int) or list(FROZEN_SEEDS)
    if mech.deterministic:
        seeds = [seeds[0]]
    a.out.mkdir(parents=True, exist_ok=True)
    # The meter files of a previous attempt are removed, as the classic lane does with its CSVs: an old file read by the event-metrics module would say something this execution did not compute.
    for old_file in a.out.glob("meter_scores*.npz"):
        old_file.unlink(missing_ok=True)
    if meter:
        M7m = importlib.import_module(M7_MODULE)
        M7m.EDGES = True
        M7m.READ_WINDOWS.clear()
    catalogue = check_catalogue_names()

    print("=" * 78)
    print(f"{VERSION}")
    print(f"mechanism    : {mech.id}  {mech.title}")
    print(f"via          : {mech.route}   {mech.call}")
    print(f"module       : {_mechanism_source(mech)}")
    print(f"condition    : {mech.condition}")
    print(f"computed in  : {mech.computed_where}")
    print(f"seeds        : {seeds}"
          + ("   DETERMINISTIC, run once: " + mech.determinism_source
             if mech.deterministic else ""))
    print(f"oper. point  : {mech.operating_point}"
          + (f"  ({mech.operating_point_note})" if mech.operating_point_note else ""))
    if catalogue.get("problems"):
        print(f"catalogue    : {len(catalogue['problems'])} name problems: "
              f"{catalogue['problems'][:3]}")
    if mech.note:
        print(f"note         : {mech.note}")
    print("=" * 78)

    result.update({"passed_hyperparameters": hyper,
                   "ignored_hyperparameters": ignored,
                   "catalogue": {k: catalogue.get(k) for k in
                                ("state", "entries", "problems",
                                 "protocols_declared_and_not_accepted")}})
    all_rows: list[dict] = []
    traces: list[dict] = []
    counters: dict = {}
    exit_code = 0

    for proto in protocols:
        print(f"\n### protocol {proto}")
        try:
            ctx = prepare(mech, a.dataset, proto, protocols, a.out, seeds,
                          _as_list(a.training_folds),
                          _as_list(a.calibration_fold),
                          _as_list(a.judged_folds), hyper, a.run, a.how_many)
        except SystemExit as e:
            print(f"REFUSED: {e}", file=sys.stderr)
            result["protocols"][proto] = {"state": "refused",
                                           "reason": str(e),
                                           "trace": dict(EMPTY_TRACE)}
            exit_code = 2
            continue
        ctx.meter = meter
        ctx.model_name = str(name)
        prov = provenance_lines(ctx)
        for n in ctx.note:
            print(f"# {n}")
        print(f"# judged runs {len(ctx.run)} of "
              f"{ctx.counts['run_in_protocol']}: sealed excluded "
              f"{ctx.counts['sealed']}, reserved excluded "
              f"{ctx.counts['reserved']}, outside the requested folds "
              f"{ctx.counts['outside_fold']}, refused for their reference "
              f"{len(ctx.rejected_runs)}; pool whitelist "
              f"{len(ctx.training_pool_runs)} runs from {len(ctx.training_pool_folds)} boots")

        per_seed_value: dict[int, float | None] = {}
        proto_rows: list[dict] = []
        proto_cases: list[Case] = []
        proto_outputs: dict = {}
        refused = False
        for seed in ctx.seeds:
            print(f"\n# {mech.id}  seed {seed}")
            t0 = time.time()
            try:
                rows, cases = EXECUTORS[mech.id](ctx, seed)
            except SystemExit as e:
                print(f"REFUSED: {e}", file=sys.stderr)
                result["protocols"][proto] = {"state": "refused",
                                               "reason": str(e),
                                               "provenance": prov,
                                               "trace": dict(EMPTY_TRACE)}
                exit_code = 2
                refused = True
                rows, cases = [], []
                break
            except Exception as e:                             # noqa: BLE001
                error_trace = traceback.format_exc()
                print(error_trace, file=sys.stderr)
                rows = [{"run": "(all)", "outcome": "FAILED",
                         "condition": mech.condition,
                         "reason": f"{type(e).__name__}: {e}",
                         "number_that_fails": "",
                         "error_trace": error_trace[-1200:]}]
                cases = []
                exit_code = 1
            # THE TRACE OF THIS SEED: the one counted by the surveillance if the executor wrote it, otherwise the one from the meta.
            seed_output = ctx.outputs.get(seed) or {
                "trace": _trace_from_meta(ctx, rows),
                "trace_source": ("from the meta of the judged runs: this "
                                  "mechanism reads with its own readers"),
                "operating_point": {"state": "not computed",
                                    "reason": mech.operating_point_note},
                "counters": {"n_judged_runs": len(ctx.run),
                              "n_runs_refused_for_reference":
                                  len(ctx.rejected_runs)}}
            seed_output["seed_seconds"] = round(time.time() - t0, 2)
            proto_outputs[str(seed)] = seed_output
            traces.append(seed_output["trace"])
            for r in rows:
                r.setdefault("seed", seed)
                r.setdefault("route", mech.route)
                r["mechanism"] = mech.id
                r["protocol"] = proto
                r["dataset"] = ctx.dataset.name
                r["commit"] = prov["6_commit"]["commit"][:12]
                r["mechanism_md5"] = prov["6_commit"]["md5_of_mechanism"][:12]
                r["threshold_policy"] = ctx.threshold_policy
            proto_rows += rows
            proto_cases += cases
            ok = sum(1 for r in rows if r.get("outcome") == "ok")
            print(f"# seed {seed}: ok cells {ok}/{len(rows)}, FAILED "
                  f"{len(rows) - ok}, {time.time() - t0:.1f} s")
            if mech.primary_field:
                vals = [r.get(mech.primary_field) for r in rows
                        if r.get("outcome") == "ok"
                        and r.get(mech.primary_field) is not None]
                vals = [float(v) for v in vals if str(v) not in ("nan", "")]
                import statistics as _st
                per_seed_value[seed] = (_st.median(vals) if vals else None)
            else:
                per_seed_value[seed] = None
        if refused:
            continue

        # THE JUDGED RUNS WITH THE REFERENCE OUTSIDE THE RULE, one FAILED row each and without opening them: the cell says how many it lost and why, instead of making them disappear.
        for r, reason in ctx.rejected_runs.items():
            proto_rows.append({
                "run": r, "seed": ctx.seeds[0], "outcome": "FAILED",
                "condition": mech.condition,
                "reason": f"reference outside the rule, not opened: {reason}",
                "number_that_fails": json.dumps(
                    {"reference": ctx.reference_of.get(r)}),
                "fold": ctx.fold_of.get(r), "route": mech.route,
                "mechanism": mech.id, "protocol": proto,
                "dataset": ctx.dataset.name,
                "threshold_policy": ctx.threshold_policy})

        pav = ({"state": "not requested", "reason": "--without-floors"}
               if a.without_floors
               else floors_alongside(ctx, proto_cases, proto_rows))
        summary = (across_seeds(mech, per_seed_value) if mech.primary_field
                   else {"state": "not declared",
                         "reason": f"{mech.id} emits no number per cell "
                                   "that this executor can aggregate: its "
                                   "number is in the files it writes"})
        ok = sum(1 for r in proto_rows if r.get("outcome") == "ok")
        proto_trace = _merge_traces([u["trace"]
                                     for u in proto_outputs.values()])
        counters[proto] = {s: u.get("counters")
                           for s, u in proto_outputs.items()}
        result["protocols"][proto] = {
            "state": "run", "provenance": prov, "note": ctx.note,
            "cells": len(proto_rows), "cells_ok": ok,
            "failed_cells": len(proto_rows) - ok,
            "judged_runs": ctx.run,
            "runs_refused_for_reference": ctx.rejected_runs,
            "trace": proto_trace,
            "operating_point": {s: u.get("operating_point")
                                for s, u in proto_outputs.items()},
            "outputs_per_seed": {s: {k: v for k, v in u.items()
                                    if k not in ("operating_point",)}
                                for s, u in proto_outputs.items()},
            f"median_per_seed_of_{mech.primary_field}": {
                str(k): v for k, v in per_seed_value.items()},
            "between_seeds": summary, "floors": pav,
        }
        all_rows += proto_rows

        print(f"\n# --- {mech.id} on {proto}: {ok} ok cells, "
              f"{len(proto_rows) - ok} FAILED")
        print(f"# trace: {len(proto_trace['judged_runs'])} judged runs, "
              f"{len(proto_trace['adaptation_sessions'])} adaptation "
              f"sessions, {len(proto_trace['calibration_sessions'])} calibration "
              f"sessions, {len(proto_trace['judged_sessions'])} read to "
              "judge")
        if summary.get("riga"):
            print(f"# across seeds ({mech.primary_field}): {summary['riga']}")
        if pav.get("state") == "computed":
            c = pav["constant_node_floor"]
            ccl = pav["floor_constant_node_with_ranking"]
            m = pav["mechanism"]

            def _n(v):
                return "undefined" if v is None else f"{float(v):.4f}"

            print(f"# attribution on {c['n_cases']} cases: mechanism a@1 "
                  f"{_n(m['accuracy_at_1'])}  against the CONSTANT NODE "
                  f"FLOOR {ccl.get('used_node')} a@1 "
                  f"{_n(ccl.get('accuracy_at_1'))}")
            print(f"#   constant node as a nominator: precision "
                  f"{_n(c['attribution_precision'])}, false attribution "
                  f"{_n(c['attribution_false_rate'])}, a@1 "
                  f"{_n(c['accuracy_at_1'])} because without a ranking it is NOT"
                  " defined")
            if ccl.get("accuracy_at_1") is not None and \
                    m.get("accuracy_at_1") is not None:
                d = float(m["accuracy_at_1"]) - float(ccl["accuracy_at_1"])
                print(f"#   gap from the floor {d:+.4f}: "
                      + ("BELOW the floor" if d < 0 else
                         "above the floor but WITHIN the 0.08 resolution, "
                         "so no winner" if d < 0.08 else
                         "above the floor and above the 0.08 resolution"))
            if pav.get("min_candidate_warning"):
                print(f"# {pav['min_candidate_warning']}")
        else:
            print(f"# floors: {pav.get('state')}  {pav.get('reason','')}")
            for k, vv in (pav.get("floors_in_rows_of_mechanism")
                          or {}).items():
                print(f"#   {k}: {vv}")

    # THE CELL'S TRACE, at the top of outcome.json: the union of what every protocol and every seed read, with the names of the P0/P1 folders and of datasets/<ds>/sessions. The downstream check fails the cell if it is missing or if it finds something out of place in it.
    result["trace"] = _merge_traces(traces)
    result["counters"] = counters
    if exit_code == 2 and not all_rows:
        result["state"] = "refused"
        result["reason"] = "; ".join(
            str(v.get("reason")) for v in result["protocols"].values()
            if v.get("state") == "refused")
    (a.out / "provenance.json").write_text(json.dumps(
        {p: v.get("provenance") for p, v in result["protocols"].items()},
        indent=1, default=str))
    (a.out / "outcome.json").write_text(json.dumps(result, indent=1, default=str))
    if all_rows:
        import pandas as pd                                    # noqa: PLC0415
        pd.DataFrame(all_rows).to_csv(a.out / "cells.csv", index=False)
    print(f"\n# written in {a.out}: outcome.json, provenance.json"
          + (", cells.csv" if all_rows else ""))
    print("# a FAILED cell is a result, not an error: the exit code "
          f"is {exit_code}")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
