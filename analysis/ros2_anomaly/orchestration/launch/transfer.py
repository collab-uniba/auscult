"""Transfer lane of the final launch: the source -> target matrix and the adaptation axis.

Design fixed, before any number: two repeats, 0 and 1, each the ensemble of two seeds; the minimum of the two is reported; Network B stays. The arms are those of the catalogue entry `adaptation_axes` (configs/models/catalogue.yaml), and every cell is checked with conditions.check_adaptation.

No leakage by construction (split()):
- source = the development boots of the source machines, ALL their folds (the target is never among the sources);
- adaptation = ONLY the training folds of the target (fold != judged fold g);
- judged = fold g of the target.
A3 is fine-tuned on the three training folds other than f_cal = (g + 1) mod 5 and calibrated on f_cal, which it has not seen: the threshold of A3 stays out of sample. A1 is calibrated on the four folds and, alongside, on f_cal alone (the same data as A3). A0 is calibrated on the source (copied threshold, in sample: flag calibration_in_sample) and, alongside, on the target.

Arms: A0_cold (source weights, nothing touched), A1_recalibration (source weights; the statistics outside the weights are re-estimated on the target: the meter threshold and, in the C models with a node score, the floor of the scale), A3_fine_tuning (gradients on everything, lr times 0.1, same steps). A2_refit = the in-machine specialist of the launch. A1p_only_structure does not apply (structure and statistics cannot be separated in the networks).

Executors: Network A (s_R_network_a), Network B (s_RB_network_b), family C (five scripts; s_C_r6 is out).
The orchestrator networks trained on the folds enter too, with executors of their own (SlowDrift, MechanismNetwork): the five deep Slow Drift networks, one seed and one repeat, judged with rule G; M14 with M15 (affine and recalibration) and M16 on top, two repeats of two seeds like the others.
Phases: source, adapt (A0+A1 in one cell, A3 in another), meter (a separate lane, tables per run and per judgement with the meter of the launch).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import math
import os
import re
import sys
import time
from pathlib import Path

from ros2_anomaly import compat
from ros2_anomaly.config import LAUNCH_DIR, LAUNCH_REGISTRY_FILE, RUNS_DIR
from ros2_anomaly.orchestration.launch import perimeter as _perimeter

MACHINES = {"simulation": "simulation", "tiago": "tiago", "tiago_pro": "tiago_pro"}
TARGET_DATASET = {"simulation": "simulation", "tiago": "tiago", "tiago_pro": "tiago_pro"}
# the nine pairs: for every target, the two single machines that are not the target and their union
PAIRS = [(s, t) for t in ("simulation", "tiago", "tiago_pro")
         for s in ([o for o in ("simulation", "tiago", "tiago_pro") if o != t] + ["+".join(o for o in ("simulation", "tiago", "tiago_pro") if o != t)])]
SOURCES = sorted({s for s, _ in PAIRS}, key=_perimeter.machine_key)    # six source sets, in the order of the launch
ARMS_RUN = ("A0_cold", "A1_recalibration", "A3_fine_tuning")
ARM_CELLS = ("A0+A1", "A3_fine_tuning")           # A0 and A1 in one process: same weights, same data
NOT_APPLICABLE = {"A1p_only_structure": "gradient networks: structure and statistics cannot be separated",
                  "A2_refit": "it is the in-machine specialist of the launch (same folds), it is read from there"}
A3_LR_REDUCTION = 0.1                               # ricetta_A3 of the catalogue: lr times 0.1, steps unchanged
TRANSFER_REPEATS = (0, 1)                           # Two repeats, the minimum of the two
REPEAT_SEEDS = {0: (0, 1), 1: (2, 3)}               # = REPEATS of the launch plan for 0 and 1 (tested)
# The C bench scripts under the names they had in the frozen layout: the model names (c_relazionale, ...) are built
# from them and stay; the code of each is the English module that compat.new_module_name gives for that name.
C_SCRIPTS = ("s_C_relational.py", "s_C_tcn.py", "s_C_svdd.py", "s_C_masked.py", "s_C_conditioned.py")
C_MODELS = tuple(f"c_{s[4:-3]}" for s in C_SCRIPTS)
TRANSFER_FAMILIES = {"transfer_network_a": ("network_a",), "transfer_network_b": ("network_b",), "transfer_c": C_MODELS}
RESOURCE = {"network_a": "gpu0", "network_b": "gpu", **{m: "gpu" for m in C_MODELS}}
PLAN_FAMILY = {"transfer_network_a": "network_a", "transfer_network_b": "network_b", "transfer_c": "c"}   # time and memory keys of the plan
# The networks of the orchestrator trained on the folds. The Slow Drift per
# representation (the launch plan generates one cell per representation), one seed and one repeat; M14, M15 and M16
# like the other networks, two repeats of two seeds
SD_NETWORKS = ("lstm_autoencoder", "gru_forecaster", "tcn_autoencoder", "transformer_encoder_masked_tail", "deep_svdd_segments")
SD_REPRESENTATIONS = ("raw", "peer_relative")          # campaign_axes of the catalogue, checked in orc_config
SD_MODELS = tuple(f"{m}__{r}" for m in SD_NETWORKS for r in SD_REPRESENTATIONS)
MECH_MODELS = ("name_free_masked_autoencoder_shared", "name_free_masked_autoencoder_rescaled", "name_free_masked_autoencoder_affine_map", "name_free_masked_autoencoder_two_phase")
TRANSFER_FAMILIES.update({"transfer_sd": SD_MODELS, "network_mech_transfer": MECH_MODELS})
RESOURCE.update({m: "gpu" for m in SD_MODELS + MECH_MODELS})
PLAN_FAMILY.update({"transfer_sd": "sd", "network_mech_transfer": "network_mech"})
FAMILY_SEEDS = {"transfer_sd": {0: (0,)}}             # Slow Drift: repeat 0, seed 0
# Written into the plan document as transfer_excluded:
# s_C_r6.py: R6banco is the fallback of the comparison (r_pretrained.train_r6 always starts from new weights): no
#   input to resume the weights, hence no A3, and out of the lane;
# M13: in the in-machine launch (lane orc_deep_few_shot, amendment point 39) but not in the transfer lane: a
#   supervised few shot that trains and scores inside the cell of the worker without saving the weights (no
#   torch.save in M13_deep_few_shot), hence no source to load for A0, A1 and A3; no transfer executor for M13;
# family A, B1, adapted on the run: no gradient weights (or adapted on the run): no A3, no cells.
EXCLUDED = {
    "s_C_r6.py": "R6banco is the fallback of the comparison (r_pretrained.train_r6 always starts from new weights): "
                 "no input to resume the weights, hence no A3, and out of the lane",
    "M13": "it is in the in-machine launch (lane orc_deep_few_shot, amendment point 39) but not in the transfer "
           "lane: a supervised few shot that trains and scores inside the cell of the worker without "
           "saving the weights (M13_deep_few_shot.train, no torch.save), hence no source to load "
           "for A0, A1 and A3; the transfer executor for M13 is not written",
    "family A, B1, adapted on the run": "without gradient weights (or adapted on the run): no A3, no cells",
}
K = 5


def f_cal(g: int) -> int:
    return (int(g) + 1) % K


def machines_of(source: str) -> list:
    return [MACHINES[x] for x in source.split("+")]


def assignment_file() -> Path:
    return Path(os.environ.get("BENCH_ASSIGNMENT") or RUNS_DIR / "launch_fold_registry.json")


def split(assignment: dict, source: str, target: str, judged_fold: int) -> dict:
    """The boots of every role. Stops on any overlap or empty set."""
    mac = assignment["machines"]
    if target in source.split("+"):
        raise SystemExit(f"STOP: the target {target} is among the sources {source}: that is an in-machine cell")
    k = int(assignment.get("k", K))
    g = int(judged_fold)
    if not 0 <= g < k:
        raise SystemExit(f"STOP: judged fold {g} outside 0..{k - 1}")
    src = sorted(a for m in machines_of(source) for a in mac[m]["fold"])
    fb = mac[MACHINES[target]]["fold"]
    judged = sorted(a for a, f in fb.items() if int(f) == g)
    adapt = sorted(a for a, f in fb.items() if int(f) != g)
    cal3 = sorted(a for a, f in fb.items() if int(f) == f_cal(g))
    adapt3 = sorted(a for a in adapt if a not in cal3)
    S, A, G = set(src), set(adapt), set(judged)
    if S & A or S & G or A & G or not G or not A or not S or not cal3 or not adapt3:
        raise SystemExit(f"STOP: split {source}->{target} g{g} not disjoint or empty")
    return {"source": src, "adaptation": adapt, "judged": judged, "adaptation_a3": adapt3,
            "calibration_a3": cal3, "calibration_fold": [f for f in range(k) if f != g], "fold_calibration_a3": [f_cal(g)]}


def counters(source_state: dict, after_state: dict, arm: str, identical_rows: int,
             reloaded_statistics: int = 0, reduced_optimisers: int = 0, loaded: bool = True) -> dict:
    """The four counts of the catalogue entry `adaptation_axes` plus total_tensors. For A0 modules and optimisers are
    zero; for A1 `loaded_modules` counts the statistics outside the weights re-estimated on the target and
    `reduced_optimizers` the estimators redone; for A3 the source body loaded and the optimiser with the reduced lr.
    `changed_tensors` is counted by comparing the weights, never declared."""
    import torch  # noqa: PLC0415
    changed = sum(int(not torch.equal(source_state[k].cpu(), after_state[k].cpu())) for k in source_state)
    if arm == "A0_cold":
        modules = 0
    elif arm == "A1_recalibration":
        modules = int(reloaded_statistics)
    else:
        modules = int(loaded)
    return {"loaded_modules": modules, "reduced_optimizers": int(reduced_optimisers),
            "changed_tensors": changed, "total_tensors": len(source_state),
            "identical_rows_to_cold": int(identical_rows)}


def verdict(counts: dict, arm: str, n_judged: int, identical_expected: bool = True) -> dict:
    """conditions.check_adaptation plus the mirror checks: A0 and A1 weights untouched; A0 rows all identical to the
    cold arm, A1 too when the model has no statistics outside the weights that touch the rows (Network A, Network B, C with
    an error per family); A3 weights changed and no identical row.

    The reasons are written into cell.json and read back by the meter of the lane: they stay as they are, like the
    reasons of conditions.py."""
    from ros2_anomaly.orchestration import conditions  # noqa: PLC0415
    cv = dict(counts)
    if arm == "A1_recalibration":     # A1 does not touch the weights: the zero of changed_tensors is the mirror check
        cv.pop("changed_tensors", None)   # below, not the August defect that check_adaptation looks for
        cv.pop("total_tensors", None)
    v = conditions.check_adaptation(cv, arm="A0" if arm == "A0_cold" else arm)
    outcome, reason = v.state, v.reason
    if arm in ("A0_cold", "A1_recalibration"):
        all_rows = counts["identical_rows_to_cold"] == n_judged
        if counts["changed_tensors"] != 0 or ((arm == "A0_cold" or identical_expected) and not all_rows):
            outcome, reason = conditions.FAILED, (f"{arm}: changed tensors {counts['changed_tensors']}, rows "
                                                  f"identical {counts['identical_rows_to_cold']} out of {n_judged}: "
                                                  "the mechanism touches something it should not")
    elif arm == "A3_fine_tuning" and counts["identical_rows_to_cold"] > 0:
        outcome, reason = conditions.FAILED, f"A3: {counts['identical_rows_to_cold']} rows identical to the cold arm"
    return {"outcome": outcome, "reason": reason}


# ------------------------------------------------------------------ plan (build_cells of the launch plan)
def plan_cells(a, cell, repeat_seeds: dict, module: str | None = None, downstream: str | None = None) -> list:
    """Per family and model: one source per set and seed; per pair, judged fold and seed one A0+A1 cell and one A3
    cell, depending on their source; at the end the downstream cell of the transfer meter, which depends on all of
    them. Under --max-cells (trial): one source (sim), one pair (sim->tiago), max_cells judged folds.

    The cells run modules (`python -m`): `module` is this module (the default), `downstream` the module of the launch
    plan, whose `downstream transfer` runs the meter of the lane. `a` is the parsed namespace of the launch plan and
    `cell` its cell factory: the attribute and keyword names used on them are those of the launch plan."""
    module = str(module or "ros2_anomaly.orchestration.launch.transfer")
    cells = []
    for fam, models in TRANSFER_FAMILIES.items():
        if fam not in a.families:
            continue
        fam_seeds = FAMILY_SEEDS.get(fam, repeat_seeds)     # Slow Drift one seed
        reps = [r for r in a.repeats if r in TRANSFER_REPEATS and r in fam_seeds]
        sources, pairs, folds = SOURCES, PAIRS, range(K)
        if getattr(a, "max_cells", 0):
            sources, pairs, folds = ["simulation"], [("simulation", "tiago")], range(min(K, int(a.max_cells)))
        for mod in models:
            res = RESOURCE[mod]
            for r in reps:
                for seed in fam_seeds[r]:
                    ids = {}
                    for s in sources:
                        c = cell(fam, "transfer", f"{mod}_source_{s}", ["-m", module, "source", "--model", mod,
                                 "--source", s, "--seed", str(seed)], res, repeat=r, seed=seed, cwd=RUNS_DIR,
                                 output=False)
                        cells.append(c)
                        ids[s] = c["id"]
                    for s, t in pairs:
                        for g in folds:
                            for br in ARM_CELLS:
                                cells.append(cell(fam, TARGET_DATASET[t], f"{mod}_{br}_{s}_on_{t}_g{g}",
                                                  ["-m", module, "adapt", "--model", mod, "--source", s,
                                                   "--target", t, "--judged-fold", str(g), "--arm", br,
                                                   "--seed", str(seed)], res, repeat=r, seed=seed, depends=[ids[s]],
                                                  cwd=RUNS_DIR, output=False))
    if cells and downstream is not None and not getattr(a, "no_downstream", False):
        cells.append(cell("downstream", "transfer", "transfer_meter", ["-m", str(downstream), "downstream", "transfer"],
                          "cpu", depends=[c["id"] for c in cells], cwd=RUNS_DIR, output=False))
        # The downstream cell starts when all the cells of the lane have finished, failed ones too
        # (a real crash); whatever is missing becomes an error written in its outputs (transfer_meter)
        cells[-1]["depends_terminal"] = list(cells[-1]["depends"])
    return cells


# ------------------------------------------------------------------ outputs
def output_root() -> Path:
    u = os.environ.get("TRANSFER_OUTPUT") or (Path(os.environ["LAUNCH_OUTPUT"]) / "transfer"
                                           if os.environ.get("LAUNCH_OUTPUT") else None)
    return Path(u or LAUNCH_DIR / "transfer")


def md5(p: Path) -> str:
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def source_dir(mod, s, seed, root=None) -> Path:
    return Path(root or output_root()) / mod / f"source_{s}" / f"seed{seed}"


def arm_dir(mod, s, t, g, arm, seed, root=None) -> Path:
    return Path(root or output_root()) / mod / f"{s}_on_{t}" / f"g{g}" / arm / f"seed{seed}"


def save_scores(f: Path, P: dict):
    """P: {run: (X (nodes, rows of idx), nodes, idx)}."""
    import numpy as np  # noqa: PLC0415
    z = {}
    for n, (X, nodes, idx) in P.items():
        z[f"{n}::X"] = np.asarray(X, np.float32)
        z[f"{n}::nodes"] = np.asarray([str(x) for x in nodes])
        z[f"{n}::idx"] = np.asarray(idx, np.int64)
    np.savez_compressed(f, **z)


def read_scores(f: Path) -> dict:
    import numpy as np  # noqa: PLC0415
    with np.load(f, allow_pickle=False) as z:
        runs = sorted({k.rsplit("::", 1)[0] for k in z.files})
        return {n: (z[f"{n}::X"], list(z[f"{n}::nodes"]), z[f"{n}::idx"]) for n in runs}


def seed_ensemble(per_seed: list) -> dict:
    """The ensemble of the seeds of a repeat, like Network A (mean of L over the seeds, then the window) and family C (the
    seed ensemble of s_C_common: mean of the node matrices): mean of the node matrices, then maximum over the nodes; a
    non-finite value counts as -50 as in the window of s_R_network_a. {run: window score aligned with idx}."""
    import numpy as np  # noqa: PLC0415
    out = {}
    for n in per_seed[0]:
        Xs = [p[n][0] for p in per_seed]
        if any(x.shape != Xs[0].shape for x in Xs) or any(p[n][1] != per_seed[0][n][1] for p in per_seed):
            raise SystemExit(f"STOP: {n}: different nodes across the seeds of the ensemble")
        M = np.mean(Xs, axis=0)
        M = np.where(np.isfinite(M), M, -50.0)
        out[n] = (M.max(axis=0) if M.shape[0] else np.full(M.shape[1], -50.0), per_seed[0][n][2])
    return out


# ------------------------------------------------------------------ executors
def _environment():
    os.environ.setdefault("BENCH_SET", "v1_launch")
    os.environ["BENCH_DATASET"] = "all_three"
    os.environ["BENCH_FOLD"] = "0,1,2,3"   # only for the import of the networks (N_FOLDS); select() fixes the roles


class _Base:
    """Selection of the runs, shared by all the executors."""
    a1_identical = True

    def __init__(self):
        _environment()
        from ros2_anomaly.bench import measurement_bench as B  # noqa: PLC0415
        from ros2_anomaly.bench import s_B_common as SB  # noqa: PLC0415
        self.B, self.SB = B, SB
        if not hasattr(B, "_load_real"):
            B._load_real = B.load
        # the long clean runs are handled by the shared code (s_B_common, which lets them in by
        # pieces); the temporary workaround of this file is gone

    def select(self, roles_by_boot: dict) -> dict:
        """The all_three runs of the given boots with the given role; the rest of the process sees only those."""
        self.B.set_folds(None)
        everything = self.B._load_real("all_three")
        sel = {n: r for n, r in everything.items() if r.boot in roles_by_boot}
        for r in sel.values():
            r.role = roles_by_boot[r.boot]
        self.B.load = lambda ds, metric_set=None: sel
        self.sel = sel
        return sel


class NetworkAB(_Base):
    """Network A and Network B: Bench, train, batch and node score of their scripts, imported and never copied."""

    def __init__(self, mod):
        super().__init__()
        self.mod = mod
        self.M = importlib.import_module("ros2_anomaly.bench.s_R_network_a" if mod == "network_a"
                                         else "ros2_anomaly.bench.s_RB_network_b")
        self.M.setup_gpu()   # GPU check, threads, memory cap and (Network B) TF32
        self.M.folds = lambda data: {r.boot: 0 for r in data.values() if r.role == "calibration_pool"}
        if os.environ.get("TRANSFER_STEPS"):        # trial ONLY: the rows are marked not valid for the launch
            self.M.STEPS = int(os.environ["TRANSFER_STEPS"])

    def bench(self):
        """The Bench of the script on the pool of this process; the long clean runs enter by pieces (s_B_common)."""
        self.M.BENCH = self.M.Bench()
        return self.M.BENCH

    def new_model(self):
        return self.M.Network().to(self.M.DEV)

    def train(self, seed, name):
        b = self.bench()
        return self.M.train(b.subset(None), seed, name, b.subset(None, only=True)), {}

    def score(self, m, runs, extra=None):
        import numpy as np  # noqa: PLC0415
        out = {}
        for n, r in sorted(runs.items()):
            if self.mod == "network_a":
                X, _, nodes = self.M.node_lse(self.M.column_s(m, r), r)
            else:
                X, _, nodes = self.M.node_s(m, r)
            out[n] = (np.asarray(X[:, r.idx], np.float32), list(nodes), np.asarray(r.idx))
        return out, {}

    def _loss(self, m, sub, g, step):
        import torch.nn.functional as F  # noqa: PLC0415
        if self.mod == "network_a":
            V, nr, fa, y, w = self.M.batch(sub, g)
            ft, rv = self.M.features(V, nr)
            s = m(ft, rv, fa)
        else:
            V, pr, ms, z0, nr, ln, y, w = self.M.batch(sub, g, step)
            s = self.M.forward_pass(m, V, pr, ms, z0, nr, ln)
        return (F.binary_cross_entropy_with_logits(s, y, reduction="none") * w).sum() / w.sum()

    def fine_tune(self, m, seed):
        """The A3 recipe: gradients on everything, reduced lr, same schedule shape and same steps as train."""
        import torch  # noqa: PLC0415
        sub = self.bench().subset(None)
        steps, lr = self.M.STEPS, self.M.LR * A3_LR_REDUCTION
        torch.manual_seed(seed)
        g = torch.Generator(device=self.M.DEV)
        g.manual_seed(seed)
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=self.M.WD)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda p: min(1.0, (p + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(p, steps) / steps)))
        m.train()
        for step in range(steps):
            loss = self._loss(m, sub, g, step)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            sched.step()
        reduced = sum(int(abs(pg["initial_lr"] - self.M.LR * A3_LR_REDUCTION) < 1e-12) for pg in opt.param_groups)
        return m.eval(), {"lr": lr, "steps": steps}, reduced


class FamilyC(_Base):
    """One script of family C: Pool, train (early stopping) and scores of s_C_common, imported."""

    def __init__(self, mod):
        super().__init__()
        self.mod = mod
        self.script = f"s_C_{mod[2:]}.py"
        self.M = importlib.import_module(compat.new_module_name(self.script[:-3]))
        self.C = self.M.C
        self.C.setup_gpu()   # GPU check, threads and memory cap, which the frozen import of s_C_comune did
        # name, t_min, lr and wd are those the script passes to s_C_common.main_driver, read from its source
        text = Path(self.M.__file__).read_text()
        call = text[text.index("C.main_driver("):]
        self.name = re.search(r'C\.main_driver\("([^"]+)"', call).group(1)
        self.t_min = int(re.search(r"t_min=(\d+)", call).group(1))
        lr, wd = re.search(r"\blr=([0-9.e-]+)", call), re.search(r"\bwd=([0-9.e-]+)", call)
        self.lr, self.wd = float(lr.group(1)) if lr else 1e-3, float(wd.group(1)) if wd else 1e-4
        self.build = getattr(self.M, "build", None) or (lambda pool: self.M.Network())
        if os.environ.get("TRANSFER_STEPS"):
            self.C.STEPS = int(os.environ["TRANSFER_STEPS"])
        self._pool = None

    def pool(self):
        if self._pool is None or self._pool.data is not self.sel:
            self._pool = self.C.Pool("all_three")
        return self._pool

    def new_model(self):
        return self.build(self.pool()).to(self.C.DEV)

    def _errors(self, m, pool, floor):
        import numpy as np  # noqa: PLC0415
        import torch  # noqa: PLC0415
        C = self.C
        kt = C.all_kt(pool, self.t_min)
        m.eval()
        with torch.no_grad():
            e = np.concatenate([self.M.errors(m, pool, kt[i:i + 4096]).float().cpu().numpy()
                                for i in range(0, len(kt), 4096)])
        kt = kt.cpu().numpy()
        if e.ndim == 2:
            E = np.full((pool.K, pool.Tmax, C.NF), np.nan, np.float32)
            E[kt[:, 0], kt[:, 1]] = e
            return C.scores_from_errors(pool, E, self.t_min), {"type": "errors"}
        D = np.full((pool.K, pool.Tmax), np.nan, np.float32)
        D[kt[:, 0], kt[:, 1]] = e
        if floor is None:                      # like main_driver(): from the reference of the pool of this process
            ref = np.concatenate([D[k, self.t_min:pool.nref_k[k]] for k in np.where(pool.calibration_pool_k)[0]])
            floor = 0.1 * float(np.median(ref))
        return C.scores_from_nodes(pool, D, self.t_min, floor=floor), {"type": "nodes", "pav": floor}

    def score(self, m, runs, extra=None):
        import numpy as np  # noqa: PLC0415
        pool = self.pool()
        p, ex = self._errors(m, pool, (extra or {}).get("pav"))
        self.a1_identical = ex["type"] == "errors"
        return {n: (np.asarray(p[n]["nodes"][0], np.float32).T, list(p[n]["nodes"][1]), pool.data[n].idx)
                for n in sorted(runs)}, ex

    def train(self, seed, name):
        import torch  # noqa: PLC0415
        pool = self.pool()
        tr, va = pool.reference_indices(self.t_min)
        torch.manual_seed(seed)
        m = self.build(pool).to(self.C.DEV)
        m, steps, val = self.C.train(m, self.M.loss_fn(pool), tr, va, seed, lr=self.lr, wd=self.wd, name=name)
        _, ex = self._errors(m, pool, None)
        return m, dict(ex, steps=steps, val=float(val))

    def fine_tune(self, m, seed):
        pool = self.pool()
        tr, va = pool.reference_indices(self.t_min)
        lr = self.lr * A3_LR_REDUCTION
        m, steps, val = self.C.train(m, self.M.loss_fn(pool), tr, va, seed, lr=lr, wd=self.wd,
                                     name=f"{self.name} A3")
        return m, {"lr": lr, "stopped_steps": steps, "val": float(val)}, int(abs(lr - self.lr * 0.1) < 1e-15)


def executor(mod):
    if mod in ("network_a", "network_b"):
        return NetworkAB(mod)
    if mod in C_MODELS:
        return FamilyC(mod)
    raise SystemExit(f"STOP: {mod}: no transfer executor ({EXCLUDED})")


def _identical(P, Q) -> int:
    import numpy as np  # noqa: PLC0415
    return sum(int(np.array_equal(P[n][0], Q[n][0])) for n in P)


def run_source(mod, s, seed) -> dict:
    import torch  # noqa: PLC0415
    if mod in SD_MODELS + MECH_MODELS:          # Executors of the orchestrator
        return run_source_orc(mod, s, seed)
    E = executor(mod)
    ass = json.loads(assignment_file().read_text())
    boots = sorted(a for m in machines_of(s) for a in ass["machines"][m]["fold"])
    sel = E.select({a: "calibration_pool" for a in boots})
    t0 = time.time()
    m, extra = E.train(seed, f"trasf {mod} source {s} seed {seed}")
    t_train = time.time() - t0
    P, _ = E.score(m, sel, extra)            # in sample: needed only for the copied threshold of A0
    d = source_dir(mod, s, seed)
    d.mkdir(parents=True, exist_ok=True)
    torch.save(m.state_dict(), d / "network.pt")
    save_scores(d / "source.npz", P)
    man = {"model": mod, "source": s, "machines": machines_of(s), "seed": seed, "boots": boots,
           "n_run": len(sel), "extra": extra, "valid_per_launch": not os.environ.get("TRANSFER_STEPS"),
           "training_seconds": round(t_train, 1), "weight_md5": md5(d / "network.pt"),
           "score_md5": md5(d / "source.npz"), "assignment": str(assignment_file()),
           "assignment_md5": md5(assignment_file())}
    (d / "manifest.json").write_text(json.dumps(man, indent=1))
    return man


def _write_arm(mod, s, t, g, arm, seed, P, T, counts, ver, sp, cal_folds, extra, man_s, identical_expected):
    d = arm_dir(mod, s, t, g, arm, seed)
    d.mkdir(parents=True, exist_ok=True)
    save_scores(d / "judged.npz", P)
    save_scores(d / "calibration.npz", T)
    row = {"model": mod, "source": s, "target": t, "judged_fold": g, "arm": arm, "seed": seed,
           "split": sp, "calibration_fold": cal_folds, "n_judged": len(P), "n_calibration": len(T), "counters": counts,
           **ver, "expected_identical": identical_expected, "extra": extra,
           "valid_per_launch": not os.environ.get("TRANSFER_STEPS"), "source_md5": man_s["weight_md5"],
           "judged_md5": md5(d / "judged.npz"), "calibration_md5": md5(d / "calibration.npz")}
    (d / "cell.json").write_text(json.dumps(row, indent=1, default=str))
    return row


def run_adapt(mod, s, t, g, arm, seed) -> list:
    import torch  # noqa: PLC0415
    if arm in NOT_APPLICABLE:
        raise SystemExit(f"STOP: {arm} is not run here: {NOT_APPLICABLE[arm]}")
    if mod in SD_MODELS + MECH_MODELS:          # Executors of the orchestrator
        return run_adapt_orc(mod, s, t, g, arm, seed)
    E = executor(mod)
    ass = json.loads(assignment_file().read_text())
    sp = split(ass, s, t, g)
    src_dir = source_dir(mod, s, seed)
    man_s = json.loads((src_dir / "manifest.json").read_text())
    if set(man_s["boots"]) & (set(sp["adaptation"]) | set(sp["judged"])):
        raise SystemExit("STOP: the saved source contains boots of the target")
    if md5(src_dir / "network.pt") != man_s["weight_md5"]:
        raise SystemExit("STOP: the weights of the source are not those of the manifest")
    if arm == "A0+A1":
        roles = {a: "judged" for a in sp["judged"]} | {a: "calibration_pool" for a in sp["adaptation"]}
        cal_boots = set(sp["adaptation"])
    else:
        roles = ({a: "judged" for a in sp["judged"] + sp["calibration_a3"]}
                 | {a: "calibration_pool" for a in sp["adaptation_a3"]})
        cal_boots = set(sp["calibration_a3"])
    sel = E.select(roles)
    judged = {n: r for n, r in sel.items() if r.boot in set(sp["judged"])}
    cal = {n: r for n, r in sel.items() if r.boot in cal_boots}
    state0 = torch.load(src_dir / "network.pt", map_location="cpu")
    m = E.new_model()
    m.load_state_dict(state0)
    m.eval()
    both = judged | cal
    F0, _ = E.score(m, both, man_s["extra"])      # the cold arm: statistics and weights of the source
    cold = {n: F0[n] for n in judged}
    rows = []
    if arm == "A0+A1":
        counts = counters(state0, m.state_dict(), "A0_cold", _identical(cold, cold))
        rows.append(_write_arm(mod, s, t, g, "A0_cold", seed, cold, {n: F0[n] for n in cal}, counts,
                               verdict(counts, "A0_cold", len(judged)), sp, sp["calibration_fold"],
                               man_s["extra"], man_s, True))
        P1, ex1 = E.score(m, both, None)            # statistics outside the weights from the target (pool)
        reloaded = 1 + int(ex1.get("type") == "nodes")  # meter threshold, and the floor of the scale in C with nodes
        expected = bool(E.a1_identical)
        counts = counters(state0, m.state_dict(), "A1_recalibration", _identical(cold, {n: P1[n] for n in judged}),
                          reloaded_statistics=reloaded, reduced_optimisers=reloaded)
        rows.append(_write_arm(mod, s, t, g, "A1_recalibration", seed, {n: P1[n] for n in judged},
                               {n: P1[n] for n in cal}, counts, verdict(counts, "A1_recalibration", len(judged), expected),
                               sp, sp["calibration_fold"], ex1, man_s, expected))
    elif arm == "A3_fine_tuning":
        m, info, reduced = E.fine_tune(m, seed)
        P3, ex3 = E.score(m, both, None)
        counts = counters(state0, m.state_dict(), "A3_fine_tuning", _identical(cold, {n: P3[n] for n in judged}),
                          reduced_optimisers=reduced)
        rows.append(_write_arm(mod, s, t, g, "A3_fine_tuning", seed, {n: P3[n] for n in judged},
                               {n: P3[n] for n in cal}, counts, verdict(counts, "A3_fine_tuning", len(judged)),
                               sp, sp["fold_calibration_a3"], dict(ex3, **info), man_s, False))
    else:
        raise SystemExit(f"STOP: arm {arm}: the cells are {ARM_CELLS}")
    return rows


# ------------------------------------------------------------------ networks of the orchestrator
# Two more executors, with their own flows: the Slow Drift (five deep networks of evaluate_slow_drift, judged with rule
# G on the e-process like the specialist) and M14 with M15 and M16 on top (run_mechanisms, rules S, K23, K36, CU on the
# window score like the specialist). All on all_three: source and target are boots of the same dataset, so the
# «cella_diversa» guard of M14.open_run (dataset and protocol of the state) passes by itself and is not touched. The
# method choices are fixed, written before the numbers.
def orc_config(mod) -> dict:
    """The transferred configuration: the one declared in the plan, that is the oat default of the catalogue
    (plan.oat_combinations(entry)[0], the first cell the launch plan generates for the model), without the «__» keys;
    for the Slow Drift the judgement of the launch (plan.LAUNCH_SLOW_DRIFT_JUDGEMENT) and the representation of the
    name."""
    import yaml  # noqa: PLC0415
    from ros2_anomaly.orchestration import plan  # noqa: PLC0415
    inv = yaml.safe_load(plan.MODELS_YAML.read_text())
    if tuple(inv["campaign_axes"]["representations_slow_drift"]) != SD_REPRESENTATIONS:
        raise SystemExit(f"STOP: Slow Drift representations in the catalogue "
                         f"{inv['campaign_axes']['representations_slow_drift']}, here {SD_REPRESENTATIONS}")
    name, representation = mod.rsplit("__", 1) if mod in SD_MODELS else (mod, None)
    entry = [v for v in inv["models"] if v["id"] == name]
    if len(entry) != 1:
        raise SystemExit(f"STOP: {name}: {len(entry)} entries in the catalogue")
    entry = entry[0]
    hyper = {k: v for k, v in plan.oat_combinations(entry)[0].items() if not str(k).startswith("__")}
    return {"name": name, "representation": representation, "hyper": hyper,
            "judgement": dict(plan.LAUNCH_SLOW_DRIFT_JUDGEMENT),
            "modulo": entry.get("modulo"), "stochastic": entry.get("stochastic")}


def sd_bench_dir() -> Path:
    """The Slow Drift bench of all_three (worker._launch_slow_drift_bench), once for the lane."""
    return Path(os.environ.get("TRANSFER_BENCH_SD") or output_root() / "launch_sd_bench")


def _runs_of(sv, boots) -> list:
    A = set(boots)
    return sorted(r for r, (a, _m, _f) in sv["run"].items() if a in A)


def _peak_gib() -> float:
    import torch  # noqa: PLC0415
    return round(torch.cuda.max_memory_allocated() / 2 ** 30, 3) if torch.cuda.is_available() else 0.0


class SlowDrift:
    """The deep Slow Drift networks: bench of all_three, model of evaluate_slow_drift with the oat default, judgement of
    the launch (V.evaluate, meter v2) redone per arm with the ECDF of the right baselines."""
    # the attribute that holds the network(s) of each model, as named in the English models
    NETS = {"lstm_ae": "net", "prevseq_gru": "net", "attn_tail_incr": "net", "tcn_ae": "networks", "svdd_seq": "networks"}
    # statistics buffers inside the network (estimated by the fit on the data, not by the gradient): not weights
    STATISTICS_IN_WEIGHTS = {"attn_tail_incr": ("centre", "scale")}

    def __init__(self, mod, seed):
        from ros2_anomaly.orchestration import protocol  # noqa: PLC0415
        from ros2_anomaly.orchestration import worker  # noqa: PLC0415
        from ros2_anomaly.pipeline import evaluate_slow_drift as V  # noqa: PLC0415
        self.worker, self.V, self.mod, self.seed = worker, V, mod, int(seed)
        self.cfg = orc_config(mod)
        self.bare = self.cfg["name"][3:]
        self.ds = l_three_dataset_dir()
        self.sv = protocol.launch_development(self.ds, str(assignment_file()))
        full, self.boot_of, self.bench_file = worker._launch_slow_drift_bench(self.ds, self.sv, sd_bench_dir())
        self.data = full[self.cfg["representation"]]
        self.man = json.loads((self.ds / "manifest.json").read_text())["runs"]
        self.Base = V.load_models([self.bare])[self.bare]
        if not V._accepts_seed(self.Base):
            raise SystemExit(f"STOP: {self.bare} does not accept a seed")
        self.kw = dict(self.cfg["hyper"], seed=self.seed)

    def new_model(self):
        return self.Base(**self.kw)

    def samples(self, which, boots=None, runs=None) -> list:
        if which == "eval":
            R = set(runs)
            return [c for c in self.data["eval"] if c.run in R]
        A, pre = set(boots), which + ":"
        return [c for c in self.data[which] if self.boot_of.get(c.run[len(pre):]) in A]

    @staticmethod
    def stack(cs):
        import numpy as np  # noqa: PLC0415
        return np.stack([c.x for c in cs])

    def _nets(self, o) -> list:
        v = getattr(o, self.NETS[self.bare])
        return list(v) if isinstance(v, list) else [v]

    def weights(self, o) -> dict:
        """The tensors of the network (or of the networks of the ensemble) for the counters, without the statistics
        buffers."""
        skip = self.STATISTICS_IN_WEIGHTS.get(self.bare, ())
        return {f"{i}.{k}": t.detach().cpu().clone() for i, r in enumerate(self._nets(o))
                for k, t in r.state_dict().items() if k not in skip}

    def states(self, o) -> list:
        return [{k: t.detach().cpu().clone() for k, t in r.state_dict().items()} for r in self._nets(o)]

    def save(self, o, shape, f: Path):
        """The complete state: state_dict of the networks plus all the other attributes (centre, scale, statistics,
        tail, references), the tensors moved to the CPU. The networks of lstm_ae, prevseq_gru and attn_tail_incr are
        local classes and cannot be serialised whole: load() rebuilds them with the functions of the module. The warm
        start (`warm_start`, the name the models look up) is not part of the state."""
        import torch  # noqa: PLC0415
        attr, attrs = self.NETS[self.bare], {}
        for k, v in o.__dict__.items():
            if k == attr or k == "warm_start":
                continue
            if isinstance(v, torch.Tensor):
                v = v.detach().cpu()
            elif isinstance(v, list) and v and all(isinstance(x, torch.Tensor) for x in v):
                v = [x.detach().cpu() for x in v]
            attrs[k] = v
        torch.save({"model": self.bare, "kw": self.kw, "shape": [int(x) for x in shape], "states": self.states(o),
                    "attributes": attrs}, f)

    def load(self, f: Path):
        import torch  # noqa: PLC0415
        z = torch.load(f, map_location="cpu", weights_only=False)
        if z["model"] != self.bare or z["kw"] != self.kw:
            raise SystemExit(f"STOP: {f}: state of {z['model']} {z['kw']}, here {self.bare} {self.kw}")
        o = self.Base(**z["kw"])
        for k, v in z["attributes"].items():
            setattr(o, k, v)
        M = sys.modules[type(o).__module__]
        w, m = z["shape"]
        n = self.bare
        if n == "lstm_ae":
            nets = [M._build(m, o.h, o.z, w if o.mode == "reconstruction" else o.horizon,
                             o.mode == "forecast_nll")]
            dev = o.device
        elif n == "prevseq_gru":
            nets, dev = [M._build(o.network, m, o.horizon, o.hidden)], M._device()
        elif n == "attn_tail_incr":
            nets, dev = [M._build_net(m, w, o.d_model)], o.device
        elif n == "tcn_ae":
            nets = [M._Net(m * (2 if o.input == "both" else 1), o.channels, o.latent, o.pool_factor)
                    for _ in z["states"]]
            dev = o.dev
        else:
            nets = [M._Encoder(m, o.channels, o.dim, o.compress, o.input, o.encoder) for _ in z["states"]]
            dev = o.device
        for r, s in zip(nets, z["states"]):
            r.load_state_dict(s)
            r.to(dev)
            r.eval()
        setattr(o, self.NETS[n], nets if n in ("tcn_ae", "svdd_seq") else nets[0])
        for k, v in list(o.__dict__.items()):
            if isinstance(v, torch.Tensor):
                setattr(o, k, v.to(dev))
            elif isinstance(v, list) and v and all(isinstance(x, torch.Tensor) for x in v):
                setattr(o, k, [x.to(dev) for x in v])
        return o

    def recalibrate(self, o, X) -> int:
        """A1: the statistics outside the weights re-estimated on X (the baselines of the target in f_cal) with the
        source weights frozen; the same code as the fit() of each model. Returns how many they are (0: lstm_ae has
        none, its A1 is the ECDF alone). svdd_seq: the centre stays that of the source, the median and the MAD of the
        distances (refs) are re-estimated."""
        import numpy as np  # noqa: PLC0415
        import torch  # noqa: PLC0415
        n = self.bare
        if n == "lstm_ae":
            return 0
        if n == "prevseq_gru":
            x = np.asarray(X, dtype=np.float32)
            c, f = o._split(x)
            o.sc_c = np.maximum(np.quantile(np.abs(c), 0.99, axis=(0, 1)), 1e-3).astype(np.float32)
            o.sc_f = np.maximum(np.quantile(np.abs(f), 0.99, axis=(0, 1)), 1e-3).astype(np.float32)
            o.tail = type(o.tail)(o.tail.q0).fit(o._residual(x))
            return 3
        if n == "tcn_ae":
            z = o._prepare(X)
            nz, m, _ = z.shape
            for k, net in enumerate(o.networks):
                with torch.no_grad():
                    boot = torch.zeros(m, device=o.dev)
                    cnt = 0
                    for i in range(0, nz, 4096):
                        b = z[i:i + 4096].to(o.dev)
                        r = net(b) - b
                        boot += (r ** 2).sum(dim=(0, 2))
                        cnt += r.shape[0] * r.shape[2]
                    o.rms_res[k] = torch.sqrt(boot / max(cnt, 1)).clamp_min(1e-6)
                s = o._score_net(z, k)
                med = float(np.median(s))
                mad = float(np.median(np.abs(s - med)))
                o.center[k], o.scale[k] = med, (mad if mad > 1e-12 else 1.0)
            return 3
        if n == "attn_tail_incr":
            xa = np.nan_to_num(np.asarray(X, dtype=np.float32))
            flat = xa.reshape(-1, xa.shape[2])
            centre = np.median(flat, axis=0)
            sc = flat.std(axis=0)
            sc = np.where(sc > 1e-3, sc, 1.0)
            with torch.no_grad():
                o.net.centre.copy_(torch.as_tensor(centre, dtype=torch.float32))
                o.net.scale.copy_(torch.as_tensor(sc, dtype=torch.float32))
            if o.calibration:
                r, weight = o._residuals(xa)
                s = np.sqrt((r ** 2).sum(axis=(0, 1)) / max(weight.sum() * len(r), 1.0))
                o.res_scale = np.where(s > 1e-6, s, 1.0).astype(np.float32)
            return 3
        data = o._tensor(X, o.device)
        for k, (net, c) in enumerate(zip(o.networks, o.centers)):
            d = o._distances(net, c, data)
            med = float(d.median())
            o.refs[k] = (med, max(float((d - med).abs().median()), 1e-12))
        return 1

    def judge(self, s_cal, s_ev, cal, ev, train, runs, train_boots, tag, folder) -> dict:
        """V.evaluate as worker._launch_slow_drift calls it (meter v2, given scores): the «judged» rows of the file,
        with the alarm grid of rule G. The ECDF is that of the baselines in `cal`."""
        import functools  # noqa: PLC0415
        import numpy as np  # noqa: PLC0415
        mb = dict(self.data["meter"])
        bases = {c.run[len("cal:"):] for c in cal}
        mb["role_of"] = {**{b: "calibration_pool_baseline" for b in bases}, **{r: "judged" for r in runs}}
        mb["boot_of"] = {k: self.boot_of[k] for k in mb["role_of"]}
        mb.update(training_folds=sorted(train_boots), judged_folds=sorted({self.boot_of[r] for r in runs}),
                  fold_test=[])
        data = dict(train=train, cal=cal, eval=ev, calibration_pool=[], meter=mb)
        scores = dict(s_cal=np.asarray(s_cal, float), s_ev=np.asarray(s_ev, float), s_calibration_pool=np.zeros(0), t_fit=0.0)
        g = self.cfg["judgement"]
        Path(folder).mkdir(parents=True, exist_ok=True)
        r = self.V.evaluate(self.bare, functools.partial(self.Base, **self.kw), data, self.man,
                            float(g.get("quantile", 0.999)), g.get("mode", "accumulated"),
                            float(g.get("accumulation_threshold", 20.0)), g.get("calibration", "historical"), scores,
                            threshold_per_series=g.get("threshold_per_series", 20.0), accumulation=g.get("accumulation", "historical"),
                            restarts=g.get("restarts"), step=g.get("step"),
                            k_calibrator=float(g.get("k_calibrator", 0.25)), detail_per_run=False, meter="v2",
                            scores_dir=str(folder), signature=f"transfer_{self.mod}", subcell=tag)
        d = self.worker._launch_read(r["meter"]["npz"])
        m = np.asarray(d["role"]).astype(str) == "judged"
        return {"run": np.asarray(d["run"]).astype(str)[m], "window_id": np.asarray(d["window_id"], np.int64)[m],
                "score": np.asarray(d["score"], float)[m],
                "grid_alarms": np.asarray(d["grid_alarms"]).astype(bool)[m],
                "grid_thresholds": np.asarray(d["grid_thresholds"], float), "stride": d["info"].get("stride")}


def save_sd(f: Path, d: dict, runs=None):
    import numpy as np  # noqa: PLC0415
    m = np.ones(len(d["run"]), bool) if runs is None else np.isin(d["run"], list(runs))
    np.savez_compressed(f, run=d["run"][m], window_id=d["window_id"][m], score=d["score"][m],
                        grid_alarms=d["grid_alarms"][m], grid_thresholds=d["grid_thresholds"],
                        stride=np.asarray(-1 if d["stride"] is None else int(d["stride"])))


def read_sd(f: Path) -> dict:
    import numpy as np  # noqa: PLC0415
    with np.load(f, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    d["stride"] = None if int(d["stride"]) < 0 else int(d["stride"])
    return d


def _identical_sd(ev, a, b) -> int:
    """Judged runs whose raw scores (sample by sample) are identical between two arms."""
    import numpy as np  # noqa: PLC0415
    runs = np.asarray([c.run for c in ev])
    return sum(int(np.array_equal(np.asarray(a)[runs == r], np.asarray(b)[runs == r])) for r in sorted(set(runs)))


class MechanismNetwork:
    """M14 (shared network) and M15, M16 on top: the name-free modules (the same as run_mechanisms), read with the
    edges of meter v2 (M7.EDGES) and the columns of the v1_launch set common to the three machines."""

    def __init__(self, mod):
        import torch  # noqa: PLC0415

        from ros2_anomaly.orchestration import protocol  # noqa: PLC0415
        from ros2_anomaly.orchestration import run_mechanisms as EM  # noqa: PLC0415
        self.EM, self.mod = EM, mod
        self.M7 = importlib.import_module("ros2_anomaly.detectors.name_free.mechanisms.M7_per_entity_quantiles")
        self.M14 = importlib.import_module("ros2_anomaly.detectors.name_free.mechanisms.M14_shared_network")
        self.M15 = importlib.import_module("ros2_anomaly.detectors.name_free.mechanisms.M15_light_adaptation")
        self.M16 = importlib.import_module("ros2_anomaly.detectors.name_free.mechanisms.M16_two_phase")
        self.cfg = orc_config(mod)
        # the catalogue names the module as it was named before the restructure: run_mechanisms maps it
        self.M = importlib.import_module(EM.mechanism_module(self.cfg["modulo"]))
        self.hyper = dict(self.cfg["hyper"])
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.ds = l_three_dataset_dir()
        self.sv = protocol.launch_development(self.ds, str(assignment_file()))
        self.M7.EDGES = True                          # like run_mechanisms with meter v2
        self.M7.READ_WINDOWS.clear()
        self.cols = self.common_columns()
        real, cols = self.M7.load_session, list(self.cols)

        def load_v1(dataset, name, _real=real):     # ONLY in this process: the common columns, in this order
            df, c = _real(dataset, name)
            return df, [x for x in cols if x in set(c)]
        self.M7.load_session = load_v1

    def common_columns(self) -> list:
        """The columns of v1_launch present in every development session (__pre and __test) of the three machines,
        in the order of v1_launch; headers only."""
        import pandas as pd  # noqa: PLC0415

        from ros2_anomaly.bench import i_input_variants as I  # noqa: PLC0415
        per_machine = {}
        for r, (_a, m, _f) in sorted(self.sv["run"].items()):
            for suf in ("__pre", "__test"):
                fs = sorted((self.ds / "sessions" / f"{r}{suf}").glob("aggregated_*.csv"))
                if not fs:
                    raise SystemExit(f"STOP: {r}{suf} without aggregated_*.csv")
                c = set(pd.read_csv(fs[0], nrows=0).columns)
                per_machine[m] = c if m not in per_machine else per_machine[m] & c
        if sorted(per_machine) != sorted(MACHINES.values()):
            raise SystemExit(f"STOP: machines of the development runs {sorted(per_machine)}")
        common = set.intersection(*per_machine.values())
        useful = set(self.M7.useful_columns(sorted(common)))
        cols = [c for c in I.LAUNCH_METRIC_SETS["v1_launch"] if c in common and c in useful]
        if not cols:
            raise SystemExit("STOP: no column of v1_launch common to the three machines")
        return cols

    def prepare(self, runs, seed, warm=None, source=None) -> dict:
        """prepare_cell of the module; with `warm` (A3) the network of M14 starts from the source weights
        (M14.START_WARM). M16 in A3: the normal branch is fine-tuned on the target and the anomalous branch is redone
        from the runs of the SOURCE with the fine-tuned network (prototypes of the source, never the labels of the
        target)."""
        self.M14.START_WARM = warm
        try:
            if self.cfg["name"] == "name_free_masked_autoencoder_two_phase" and warm is not None:
                M16 = self.M16
                q = M16.resolve({k: v for k, v in self.hyper.items() if k in M16.DEFAULT})
                rest = {k: v for k, v in self.hyper.items() if k not in M16.DEFAULT}
                if q["normal_branch"] == "M14":
                    st = self.M14.prepare_cell(self.ds, "P0", training_run=list(runs), seed=int(seed),
                                                device=self.dev, **rest)
                else:
                    rest["variant"] = q["normal_branch"].split("_", 1)[1]
                    st = self.M15.prepare_cell(self.ds, "P0", training_run=list(runs), seed=int(seed),
                                                device=self.dev, **rest)
                st.update(mechanism="M16", version=f"{M16.VERSION} on {self.M14.VERSION}", m16=dict(q))
                if q["alpha"] > 0.0:
                    view = dict(st, training_run=source["training_run"],
                                stop_boots=source["stop_boots"],
                                seen_windows=source["seen_windows"], adaptation_sessions=[])
                    anomalous = M16.anomalous_branch(view, self.ds, "P0")
                    read = anomalous.pop("read_sessions")
                    st["m16"].update(anomalous)
                    st["adaptation_sessions"] = sorted(set(st["adaptation_sessions"]) | set(read))
            else:
                st = self.M.prepare_cell(self.ds, "P0", training_run=list(runs), seed=int(seed),
                                          device=self.dev, **self.hyper)
        finally:
            self.M14.START_WARM = None
        if list(st["columns"]) != list(self.cols):
            raise SystemExit(f"STOP: columns of the state {len(st['columns'])} differ from the {len(self.cols)} "
                             "common ones")
        return st

    def weights(self, state) -> dict:
        return {k: t.detach().cpu().clone() for k, t in state["network"].state_dict().items()}

    def save(self, state, f: Path):
        import torch  # noqa: PLC0415
        r = state["network"]
        torch.save({"model": self.mod, "hyper": self.hyper, "columns": list(self.cols),
                    "arch": [r.L, r.C, state["hyper"]["architecture"], state["hyper"]["hidden"], r.latent],
                    "network": {k: v.detach().cpu() for k, v in r.state_dict().items()},
                    "state": {k: v for k, v in state.items() if k != "network"}}, f)

    def load(self, f: Path) -> dict:
        import torch  # noqa: PLC0415
        z = torch.load(f, map_location="cpu", weights_only=False)
        if z["model"] != self.mod or z["hyper"] != self.hyper or z["columns"] != list(self.cols):
            raise SystemExit(f"STOP: {f}: state of {z['model']} with other columns or other hyperparameters")
        net = self.M14.MaskedAutoencoder(*z["arch"]).to(self.dev)
        net.load_state_dict(z["network"])
        net.eval()
        net.requires_grad_(False)
        return dict(z["state"], network=net, device=self.dev)

    def floors(self, runs):
        """A1: the absolute floors from the references (__pre) of the given runs, with the function of M14."""
        stats = []
        for r in runs:
            meta = self.M7.read_meta(self.ds, "P0", r)
            st = self.M14.reference_stats(self.M14.load(self.ds, self.M14.session_name(
                self.M7.session_of(meta, "ref"))), list(self.cols))
            if st is not None:
                stats.append(st)
        if not stats:
            raise SystemExit("STOP: A1 without references of the target")
        return self.M14.absolute_floors(stats, len(self.cols))

    def score(self, state, runs, in_calibration_pool=False):
        """{run: (node scores (nodes, windows), nodes, window_id of the meter)}, like _meter_pool_and_file of
        run_mechanisms: windows of the __test after the edges, window_id = window - w0, node score = maximum per
        (window, node) (EM._window_nodes). A run the module does not score has the empty matrix (windows at -50)."""
        import numpy as np  # noqa: PLC0415
        out, outcomes = {}, {}
        self.M14.METER_CALIBRATION_POOL = bool(in_calibration_pool)       # in sample (copied threshold of A0): the runs of the source
        try:
            for r in sorted(runs):
                res = self.M.score_run(state, self.ds, "P0", r)
                meta = self.M7.read_meta(self.ds, "P0", r)
                test = self.M14.session_name(self.M7.session_of(meta, "test"))
                if test not in self.M7.READ_WINDOWS:
                    self.M7.load_session(self.ds, f"sessions/{test}")
                w0, fin = self.M7.READ_WINDOWS[test]
                tab = res.get("table")
                if res.get("outcome") == "ok" and tab is not None and len(tab):
                    tn = self.EM._window_nodes(tab, fin)
                    X, nodes = tn.to_numpy(dtype=np.float32).T, [str(c) for c in tn.columns]
                else:
                    X, nodes = np.zeros((0, len(fin)), np.float32), []
                    outcomes[r] = str(res.get("outcome"))[:200]
                out[r] = (X, nodes, (np.asarray(fin) - int(w0)).astype(np.int64))
        finally:
            self.M14.METER_CALIBRATION_POOL = False
        return out, outcomes


def _check_source(man_s, sp, src_dir):
    if set(man_s["boots"]) & (set(sp["adaptation"]) | set(sp["judged"])):
        raise SystemExit("STOP: the saved source contains boots of the target")
    if md5(src_dir / "network.pt") != man_s["weight_md5"]:
        raise SystemExit("STOP: the weights of the source are not those of the manifest")


def _source_manifest(mod, s, seed, boots, d, n_run, extra, t_train, more):
    man = {"model": mod, "source": s, "machines": machines_of(s), "seed": seed, "boots": boots,
           "n_run": n_run, "extra": extra, "valid_per_launch": not os.environ.get("TRANSFER_STEPS"),
           "training_seconds": round(t_train, 1), "weight_md5": md5(d / "network.pt"),
           "assignment": str(assignment_file()), "assignment_md5": md5(assignment_file()),
           "peak_gib": _peak_gib(), **more}
    (d / "manifest.json").write_text(json.dumps(man, indent=1, default=str))
    return man


def run_source_orc(mod, s, seed) -> dict:
    import numpy as np  # noqa: PLC0415
    ass = json.loads(assignment_file().read_text())
    boots = sorted(a for m in machines_of(s) for a in ass["machines"][m]["fold"])
    d = source_dir(mod, s, seed)
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if mod in SD_MODELS:
        E = SlowDrift(mod, seed)
        runs = _runs_of(E.sv, boots)
        tr, cal, ev = E.samples("train", boots), E.samples("cal", boots), E.samples("eval", runs=runs)
        X = E.stack(tr)
        o = E.new_model()
        o.fit(X)
        t_train = time.time() - t0
        E.save(o, X.shape[1:], d / "network.pt")
        s_cal, s_ev = o.score(E.stack(cal)), o.score(E.stack(ev))
        o2 = E.load(d / "network.pt")                 # the reloaded state must give the same scores, byte for byte
        reload_ok = (o2.score(E.stack(cal)).tobytes() == s_cal.tobytes()
                     and o2.score(E.stack(ev)).tobytes() == s_ev.tobytes())
        if not reload_ok:
            raise SystemExit(f"STOP: {mod}: the reloaded state does not give the same scores")
        np.savez_compressed(d / "source_calibration.npz", s_cal=s_cal)
        G = E.judge(s_cal, s_ev, cal, ev, tr, runs, boots, "source", d / "sd")
        save_sd(d / "source_sd.npz", G)           # in sample: needed only for the copied threshold of A0
        return _source_manifest(mod, s, seed, boots, d, len(runs), {"configuration": E.cfg, "shape": X.shape[1:],
                                "n_train": len(tr), "n_cal": len(cal)}, t_train,
                                {"identical_reload": reload_ok, "bench": str(E.bench_file),
                                 "md5_ecdf": md5(d / "source_calibration.npz"),
                                 "score_md5": md5(d / "source_sd.npz")})
    E = MechanismNetwork(mod)
    runs = _runs_of(E.sv, boots)
    state = E.prepare(runs, seed)
    t_train = time.time() - t0
    E.save(state, d / "network.pt")
    P, outcomes = E.score(state, runs, in_calibration_pool=True)  # in sample: needed only for the copied threshold of A0
    P2, _ = E.score(E.load(d / "network.pt"), runs[:3], in_calibration_pool=True)
    reload_ok = all(np.array_equal(P[r][0], P2[r][0], equal_nan=True) and P[r][1] == P2[r][1] for r in P2)
    if not reload_ok:
        raise SystemExit(f"STOP: {mod}: the reloaded state does not give the same scores")
    save_scores(d / "source.npz", P)
    return _source_manifest(mod, s, seed, boots, d, len(runs), {"configuration": E.cfg, "columns": E.cols,
                            "journal": state.get("journal")}, t_train,
                            {"identical_reload": reload_ok, "runs_without_score": outcomes,
                             "score_md5": md5(d / "source.npz")})


def _write_arm_sd(mod, s, t, g, arm, seed, D, runs_g, runs_t, counts, ver, sp, cal_folds, extra, man_s, expected):
    d = arm_dir(mod, s, t, g, arm, seed)
    d.mkdir(parents=True, exist_ok=True)
    save_sd(d / "judged_sd.npz", D, runs_g)
    save_sd(d / "calibration_sd.npz", D, runs_t)
    row = {"model": mod, "source": s, "target": t, "judged_fold": g, "arm": arm, "seed": seed,
           "split": sp, "calibration_fold": cal_folds, "n_judged": len(runs_g), "n_calibration": len(runs_t),
           "counters": counts, **ver, "expected_identical": expected, "extra": extra, "format": "slow_drift_G",
           "valid_per_launch": not os.environ.get("TRANSFER_STEPS"), "source_md5": man_s["weight_md5"],
           "judged_md5": md5(d / "judged_sd.npz"), "calibration_md5": md5(d / "calibration_sd.npz"),
           "peak_gib": _peak_gib()}
    (d / "cell.json").write_text(json.dumps(row, indent=1, default=str))
    return row


def run_adapt_orc(mod, s, t, g, arm, seed) -> list:
    ass = json.loads(assignment_file().read_text())
    sp = split(ass, s, t, g)
    src_dir = source_dir(mod, s, seed)
    man_s = json.loads((src_dir / "manifest.json").read_text())
    _check_source(man_s, sp, src_dir)
    if mod in SD_MODELS:
        return _adapt_sd(mod, s, t, g, arm, seed, sp, src_dir, man_s)
    return _mech_adapt(mod, s, t, g, arm, seed, sp, src_dir, man_s)


# The texts in the `extra` of the cells below are written into cell.json and stay as they are.
def _adapt_sd(mod, s, t, g, arm, seed, sp, src_dir, man_s) -> list:
    import numpy as np  # noqa: PLC0415
    E = SlowDrift(mod, seed)
    o0 = E.load(src_dir / "network.pt")
    weights0 = E.weights(o0)
    runs_g, runs_a = _runs_of(E.sv, sp["judged"]), _runs_of(E.sv, sp["adaptation"])
    runs_f = _runs_of(E.sv, sp["calibration_a3"])
    folder = arm_dir(mod, s, t, g, "sd", seed)
    rows = []
    if arm == "A0+A1":
        ev = E.samples("eval", runs=runs_g + runs_a)
        X_ev = E.stack(ev)
        s_ev0 = o0.score(X_ev)                                     # the cold arm: weights and statistics of the source
        cal_s = E.samples("cal", man_s["boots"])
        s_cal0 = np.load(src_dir / "source_calibration.npz")["s_cal"]
        if len(s_cal0) != len(cal_s):
            raise SystemExit("STOP: the baselines of the source are not those of the saved ECDF")
        D0 = E.judge(s_cal0, s_ev0, cal_s, ev, [], runs_g + runs_a, man_s["boots"], f"A0_{s}_on_{t}_g{g}",
                     folder)
        counts = counters(weights0, E.weights(o0), "A0_cold", len(runs_g))
        rows.append(_write_arm_sd(mod, s, t, g, "A0_cold", seed, D0, runs_g, runs_a, counts,
                                  verdict(counts, "A0_cold", len(runs_g)), sp, sp["calibration_fold"],
                                  {"ecdf": "baselines of the source", "n_cal": len(cal_s)}, man_s, True))
        cal_t = E.samples("cal", sp["calibration_a3"])               # the baselines of the target in f_cal
        X_cal = E.stack(cal_t)
        n_stat = E.recalibrate(o0, X_cal)
        s_cal1, s_ev1 = o0.score(X_cal), o0.score(X_ev)
        D1 = E.judge(s_cal1, s_ev1, cal_t, ev, [], runs_g + runs_a, sp["calibration_a3"], f"A1_{s}_on_{t}_g{g}", folder)
        ev_g = [i for i, c in enumerate(ev) if c.run in set(runs_g)]
        ident = _identical_sd([ev[i] for i in ev_g], s_ev0[ev_g], s_ev1[ev_g])
        expected = n_stat == 0
        counts = counters(weights0, E.weights(o0), "A1_recalibration", ident, reloaded_statistics=1 + n_stat,
                          reduced_optimisers=1 + n_stat)
        rows.append(_write_arm_sd(mod, s, t, g, "A1_recalibration", seed, D1, runs_g, runs_a, counts,
                                  verdict(counts, "A1_recalibration", len(runs_g), expected), sp, sp["calibration_fold"],
                                  {"ecdf": "baselines of the target in f_cal", "reestimated_statistics": n_stat,
                                   "n_cal": len(cal_t), "fold_cal": sp["fold_calibration_a3"]}, man_s, expected))
    elif arm == "A3_fine_tuning":
        ev = E.samples("eval", runs=runs_g + runs_f)
        X_ev = E.stack(ev)
        ev_g = [i for i, c in enumerate(ev) if c.run in set(runs_g)]
        s_ev0 = o0.score(X_ev)
        tr3 = E.samples("train", sp["adaptation_a3"])
        o3 = E.new_model()
        o3.warm_start = {"states": E.states(o0), "lr_factor": A3_LR_REDUCTION}
        t0 = time.time()
        o3.fit(E.stack(tr3))
        t_fit = time.time() - t0
        cal_t = E.samples("cal", sp["calibration_a3"])
        s_cal3, s_ev3 = o3.score(E.stack(cal_t)), o3.score(X_ev)
        D3 = E.judge(s_cal3, s_ev3, cal_t, ev, tr3, runs_g + runs_f, sp["adaptation_a3"] + sp["calibration_a3"],
                     f"A3_{s}_on_{t}_g{g}",
                     folder)
        counts = counters(weights0, E.weights(o3), "A3_fine_tuning", _identical_sd([ev[i] for i in ev_g], s_ev0[ev_g],
                          s_ev3[ev_g]), reduced_optimisers=int(o3.warm_start["lr_factor"] == A3_LR_REDUCTION))
        rows.append(_write_arm_sd(mod, s, t, g, "A3_fine_tuning", seed, D3, runs_g, runs_f, counts,
                                  verdict(counts, "A3_fine_tuning", len(runs_g)), sp, sp["fold_calibration_a3"],
                                  {"lr": f"lr of the catalogue times {A3_LR_REDUCTION}", "epochs": "those of the catalogue",
                                   "n_train": len(tr3), "seconds_fit": round(t_fit, 1),
                                   "ecdf": "baselines of the target in f_cal"}, man_s, False))
    else:
        raise SystemExit(f"STOP: arm {arm}: the cells are {ARM_CELLS}")
    return rows


def _mech_identical(F, Q) -> tuple:
    """(identical runs, runs that can be assessed) between the cold arm F and an arm Q. The node matrices of M14 have
    NaN where a node is missing (equal if NaN in the same places); a run the module does not score in the cold arm
    (short reference: empty matrix) cannot be assessed and enters neither count."""
    import numpy as np  # noqa: PLC0415
    val = [r for r in F if F[r][0].size and np.isfinite(F[r][0]).any()]
    return sum(int(F[r][1] == Q[r][1] and np.array_equal(F[r][0], Q[r][0], equal_nan=True)) for r in val), len(val)


def _mech_adapt(mod, s, t, g, arm, seed, sp, src_dir, man_s) -> list:
    E = MechanismNetwork(mod)
    state0 = E.load(src_dir / "network.pt")
    weights0 = E.weights(state0)
    runs_g, runs_a = _runs_of(E.sv, sp["judged"]), _runs_of(E.sv, sp["adaptation"])
    runs_f, runs_a3 = _runs_of(E.sv, sp["calibration_a3"]), _runs_of(E.sv, sp["adaptation_a3"])
    rows = []
    if arm == "A0+A1":
        F0, outcomes0 = E.score(state0, runs_g + runs_a)
        cold = {r: F0[r] for r in runs_g}
        ident, n_val = _mech_identical(cold, cold)
        counts = counters(weights0, E.weights(state0), "A0_cold", ident)
        rows.append(_write_arm(mod, s, t, g, "A0_cold", seed, cold, {r: F0[r] for r in runs_a}, counts,
                               verdict(counts, "A0_cold", n_val), sp, sp["calibration_fold"],
                               {"runs_without_score": outcomes0, "evaluable_judged": n_val}, man_s, True))
        state1 = dict(state0, absolute_floors=E.floors(runs_a).tolist())   # A1: weights frozen
        P1, outcomes1 = E.score(state1, runs_g + runs_a)
        ident, n_val = _mech_identical(cold, {r: P1[r] for r in runs_g})
        counts = counters(weights0, E.weights(state1), "A1_recalibration", ident, reloaded_statistics=2,
                          reduced_optimisers=2)
        rows.append(_write_arm(mod, s, t, g, "A1_recalibration", seed, {r: P1[r] for r in runs_g},
                               {r: P1[r] for r in runs_a}, counts,
                               verdict(counts, "A1_recalibration", n_val, False), sp, sp["calibration_fold"],
                               {"reestimated": "threshold of the meter and absolute floors from the __pre of the target",
                                "runs_without_score": outcomes1, "evaluable_judged": n_val}, man_s, False))
    elif arm == "A3_fine_tuning":
        F0, _ = E.score(state0, runs_g)
        warm = {"state": {k: v.detach().clone() for k, v in state0["network"].state_dict().items()},
                "lr_factor": A3_LR_REDUCTION}
        t0 = time.time()
        state3 = E.prepare(runs_a3, seed, warm=warm, source=state0)
        t_fit = time.time() - t0
        P3, outcomes3 = E.score(state3, runs_g + runs_f)
        ident, n_val = _mech_identical(F0, {r: P3[r] for r in runs_g})
        counts = counters(weights0, E.weights(state3), "A3_fine_tuning", ident,
                          reduced_optimisers=int(warm["lr_factor"] == A3_LR_REDUCTION))
        rows.append(_write_arm(mod, s, t, g, "A3_fine_tuning", seed, {r: P3[r] for r in runs_g},
                               {r: P3[r] for r in runs_f}, counts, verdict(counts, "A3_fine_tuning", n_val),
                               sp, sp["fold_calibration_a3"],
                               {"lr": f"lr of the catalogue times {A3_LR_REDUCTION}", "seconds_fit": round(t_fit, 1),
                                "journal": state3.get("journal"), "runs_without_score": outcomes3,
                                "evaluable_judged": n_val}, man_s, False))
    else:
        raise SystemExit(f"STOP: arm {arm}: the cells are {ARM_CELLS}")
    return rows


def _judge_sd(name, mod, s, t, g, br, rep, x, cell_dir, root, idx, k, man, run_boot, ds_dir, with_vus, point_values):
    """The meter of the lane for the Slow Drift: rule G on the alarm grid of the e-process, like the specialist; one
    seed, hence no ensemble. Calibration according to CAL_SOURCES, like the other networks."""
    import numpy as np  # noqa: PLC0415

    from ros2_anomaly.orchestration.launch import meter  # noqa: PLC0415
    Gd, Td = read_sd(cell_dir / "judged_sd.npz"), read_sd(cell_dir / "calibration_sd.npz")
    judgements, per_run = [], []
    for cal_from in CAL_SOURCES[br]:
        band = dict(judged_in_training=False, calibration_in_sample=cal_from == "source",
                    calibration_sees_judged=False)
        if cal_from == "source":
            Tv, fold_t = read_sd(source_dir(mod, s, x, root) / "source_sd.npz"), []
        elif cal_from == "target_fcal":
            keep = np.array([run_boot.get(r) in idx and idx[run_boot[r]][1] == f_cal(g) for r in Td["run"]], bool)
            Tv, fold_t = {**Td, **{c: Td[c][keep] for c in ("run", "window_id", "score", "grid_alarms")}}, \
                [f_cal(g)]
        else:
            Tv, fold_t = Td, [f for f in range(k) if f != g]
        if set(Tv["run"]) & set(Gd["run"]):
            raise SystemExit(f"STOP: {name}: calibration runs among the judged ones")
        if not np.array_equal(Tv["grid_thresholds"], Gd["grid_thresholds"]) or Tv["stride"] != Gd["stride"]:
            raise SystemExit(f"STOP: {name}: grid or stride differ between judged and calibration")
        d = {"run": np.concatenate([Gd["run"], Tv["run"]]),
             "role": np.array(["judged"] * (len(Gd["run"]) + len(Tv["run"]))),
             "window_id": np.concatenate([Gd["window_id"], Tv["window_id"]]),
             "score": np.concatenate([Gd["score"], Tv["score"]]),
             "G": np.concatenate([Gd["grid_alarms"], Tv["grid_alarms"]]),
             "grid_thresholds": Gd["grid_thresholds"]}
        conf = f"transfer|{mod}|{s}_on_{t}|{br}|{cal_from}"
        info = dict(protocol="-", holdout=True, dataset=str(ds_dir), model=conf, arm="slow_drift",
                    stride=Gd["stride"])
        fo, _outside = meter.source_from_data(conf, d, info, man, run_boot, idx, fitted_on_run=True)
        G, T = set(Gd["run"]), set(Tv["run"])
        judged_segs = [z for z in fo.segs if z["run"] in G and z["machine"] == MACHINES[t] and z["fold"] == g]
        cal_segs = [z for z in fo.segs if z["run"] in T]
        ids = dict(configuration=conf, repetition=rep, protocol="P0", model=mod, source=s, target=t,
                   arm=br, calibration_from=cal_from, specialist=specialist(mod))
        for point_value in (point_values or meter.OPERATING_POINTS):
            jd, rr, _ = meter.judge_scheme([fo], MACHINES[t], ("transfer", g, -1, g, tuple(fold_t)), "G", point_value,
                                           ids, with_vus, choice=((judged_segs, cal_segs, fo, band), None))
            judgements.append(jd)
            per_run += rr
    return judgements, per_run


# ------------------------------------------------------------------ meter of the lane (separate)
CAL_SOURCES = {"A0_cold": ("source", "target"), "A1_recalibration": ("target", "target_fcal"),
               "A3_fine_tuning": ("target_fcal",)}


def l_three_dataset_dir() -> Path:
    reg = Path(os.environ.get("LAUNCH_REGISTRY") or LAUNCH_REGISTRY_FILE)
    from ros2_anomaly.orchestration.launch import perimeter as P   # noqa: PLC0415
    return P.location(json.loads(reg.read_text())["dataset"]["all_three"]["folder"])


def transfer_meter(root: Path, assignment: Path, out: Path, test_mode: bool = False, with_vus: bool = True,
                   point_values=None) -> dict:
    """The meter of the launch on the cells of the lane. Per (model, pair, fold, arm, repeat): ensemble of the two
    seeds, then meter.judge_scheme with the choice of the runs made here (judged = fold g of the target; calibration
    according to CAL_SOURCES). The rows do not compete with the specialists: tables of their own.

    The texts of «errors» and «discarded» are written into input_transfer.json."""
    import numpy as np  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415

    from ros2_anomaly.evaluation import attribution, event_metrics  # noqa: PLC0415
    from ros2_anomaly.orchestration.launch import meter  # noqa: PLC0415
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    f_run, f_jud = out / "transfer_per_run.csv", out / "transfer_per_judgement.csv"
    if f_run.exists() or f_jud.exists():
        raise SystemExit(f"{out}: tables already written, they are not rewritten")
    ass = json.loads(Path(assignment).read_text())
    idx, k = meter.build_index(ass)
    ds_dir = l_three_dataset_dir()
    man = event_metrics.manifest(str(ds_dir))
    run_boot = attribution.boots(str(ds_dir))
    groups, discarded, errors = {}, {}, {}
    for f in sorted(Path(root).glob("*/*_on_*/g*/*/seed*/cell.json")):
        c = json.loads(f.read_text())
        key = (c["model"], c["source"], c["target"], int(c["judged_fold"]), c["arm"])
        groups.setdefault(key, {})[int(c["seed"])] = (f.parent, c)
    # A repeat, a seed, an arm (or, outside a trial, a fold or a pair) that is missing is an ERROR
    # written in the outputs, never skipped in silence. A FAILED cell is not an error: it is an outcome, counted in
    # «scartate» with its reason
    seen = {}
    for (mod, s, t, g, br) in groups:
        seen.setdefault(mod, {}).setdefault((s, t), {}).setdefault(g, set()).add(br)
    for mod, pairs in sorted(seen.items()):
        for (s, t) in (sorted(pairs) if test_mode else PAIRS):
            for g in (sorted(pairs.get((s, t), {})) if test_mode else range(K)):
                for br in ARMS_RUN:
                    if br not in pairs.get((s, t), {}).get(g, set()):
                        for rep, seeds in seeds_of(mod).items():
                            errors[f"transfer|{mod}|{s}_on_{t}|g{g}|{br}|r{rep}"] = (
                                f"no cell.json of the arm {br} for the seeds {list(seeds)}: cell never written "
                                "(crash or cell not run)")
    judgements, per_run = [], []
    for (mod, s, t, g, br), per_seed in sorted(groups.items()):
        for rep, seeds in seeds_of(mod).items():
            name = f"transfer|{mod}|{s}_on_{t}|g{g}|{br}|r{rep}"
            if not all(x in per_seed for x in seeds):
                errors[name] = (f"the seeds {[x for x in seeds if x not in per_seed]} of the set {list(seeds)} are missing "
                                f"for the repetition {rep}: the repetition is not judged")
                continue
            cells = [per_seed[x][1] for x in seeds]
            bad = [c for c in cells if c["outcome"] != "valid" or (not test_mode and not c["valid_per_launch"])]
            if bad:
                discarded[name] = "; ".join(f"seed {c['seed']}: {c['outcome']} {c['reason']}" for c in bad)
                continue
            if mod in SD_MODELS:                  # Rule G, one seed, no ensemble
                jd, rr = _judge_sd(name, mod, s, t, g, br, rep, seeds[0], per_seed[seeds[0]][0], root, idx, k,
                                   man, run_boot, ds_dir, with_vus, point_values)
                judgements += jd
                per_run += rr
                continue
            G = seed_ensemble([read_scores(per_seed[x][0] / "judged.npz") for x in seeds])
            T = seed_ensemble([read_scores(per_seed[x][0] / "calibration.npz") for x in seeds])
            for cal_from in CAL_SOURCES[br]:
                band = dict(judged_in_training=False, calibration_in_sample=cal_from == "source",
                            calibration_sees_judged=False)
                if cal_from == "source":
                    Tv = seed_ensemble([read_scores(source_dir(mod, s, x, root) / "source.npz")
                                        for x in seeds])
                    fold_t = []
                elif cal_from == "target_fcal":
                    Tv = {n: v for n, v in T.items() if run_boot.get(n) in idx and idx[run_boot[n]][1] == f_cal(g)}
                    fold_t = [f_cal(g)]
                else:
                    Tv, fold_t = T, [f for f in range(k) if f != g]
                if set(Tv) & set(G):
                    raise SystemExit(f"STOP: {name}: calibration runs among the judged ones")
                R, U, W, S = [], [], [], []
                for n, (v, ix) in list(G.items()) + list(Tv.items()):
                    R += [n] * len(v)
                    U += ["judged"] * len(v)
                    W += list(ix)
                    S += list(v)
                d = {"run": np.array(R), "role": np.array(U), "window_id": np.array(W), "score": np.array(S)}
                conf = f"transfer|{mod}|{s}_on_{t}|{br}|{cal_from}"
                info = dict(protocol="P0", holdout=True, dataset=str(ds_dir), model=conf, arm="transfer")
                fo, outside = meter.source_from_data(conf, d, info, man, run_boot, idx, fitted_on_run=True)
                judged_segs = [x for x in fo.segs if x["run"] in G and x["machine"] == MACHINES[t] and x["fold"] == g]
                cal_segs = [x for x in fo.segs if x["run"] in Tv]
                ids = dict(configuration=conf, repetition=rep, protocol="P0", model=mod, source=s,
                           target=t, arm=br, calibration_from=cal_from, specialist=specialist(mod))
                for rule in event_metrics.RULES:
                    for point_value in (point_values or meter.OPERATING_POINTS):
                        jd, rr, _ = meter.judge_scheme([fo], MACHINES[t], ("transfer", g, -1, g, tuple(fold_t)),
                                                       rule, point_value, ids, with_vus,
                                                       choice=((judged_segs, cal_segs, fo, band), None))
                        judgements.append(jd)
                        per_run += rr
    pd.DataFrame(per_run).to_csv(f_run, index=False)
    pd.DataFrame(judgements).to_csv(f_jud, index=False)
    doc = {"root": str(root), "assignment": str(assignment), "assignment_md5": md5(assignment),
           "n_judgements": len(judgements), "n_rows": len(per_run), "discarded": discarded, "test_mode": test_mode,
           "errors": errors, "n_errors": len(errors),
           "outputs": {f_run.name: md5(f_run), f_jud.name: md5(f_jud)}}
    (out / "input_transfer.json").write_text(json.dumps(doc, indent=1))
    return doc


_SPECIALIST_CONF = {}


def specialist_configuration(mod) -> str:
    """The name of the A2 configuration the arm is paired with, computed as the cell
    of the launch computes it (worker.launch_configuration): model#fingerprint of the transferred configuration (oat
    default of the catalogue) and, for the Slow Drift, of the representation."""
    if mod not in _SPECIALIST_CONF:
        from ros2_anomaly.orchestration import worker  # noqa: PLC0415
        cfg = orc_config(mod)
        _SPECIALIST_CONF[mod] = worker.launch_configuration(cfg["name"], cfg["hyper"], cfg["representation"] or "-")
    return _SPECIALIST_CONF[mod]


def check_specialists(a, orchestrator: dict) -> list:
    """For every orchestrator network in the lane, the A2 specialist of the SAME
    configuration must be in the in-machine plan: its lane among the families, the three datasets of the targets, and,
    among the cells that plan._launch_cells generates for those datasets (oat mode, like the scheduler), one with the
    same fingerprint (scheduler.call_from_fields and worker.launch_configuration, that is what the cell will write).
    Returns the errors; the plan stops if there is one."""
    fam_orc = [f for f in ("transfer_sd", "network_mech_transfer") if f in a.families]
    if not fam_orc:
        return []
    import yaml  # noqa: PLC0415

    from ros2_anomaly.orchestration import plan, scheduler, worker  # noqa: PLC0415
    inv = yaml.safe_load(plan.MODELS_YAML.read_text())
    errors, per_lane = [], {}
    for fam in fam_orc:
        for mod in TRANSFER_FAMILIES[fam]:
            name = orc_config(mod)["name"]
            lanes = [f for f, ms in orchestrator.items() if name in ms]
            if len(lanes) != 1:
                errors.append(f"{mod}: {name} in {len(lanes)} lanes of the orchestrator, one is needed")
                continue
            f = lanes[0]
            ds_f = (getattr(a, "dataset_of", {}) or {}).get(f, a.datasets)
            if f not in a.families or any(d not in ds_f for d in TARGET_DATASET.values()):
                errors.append(f"{mod}: the lane {f} does not run on {sorted(TARGET_DATASET.values())} in this "
                              "plan: no A2 specialist to pair with")
                continue
            per_lane.setdefault(name, []).append(mod)
    if per_lane:
        counts = plan.Counts.new()
        for ds in sorted(set(TARGET_DATASET.values())):
            seen = set()
            for c in plan._launch_cells(inv, mode="oat", dataset=[ds], arms=None, models=sorted(per_lane),
                                        data_md5={ds: "-"}, code_fingerprint="-", counts=counts):
                call = scheduler.call_from_fields(c)
                seen.add(worker.launch_configuration(call["model"], call["model_kwargs"],
                                                     call.get("representation")))
            for name, mods in per_lane.items():
                for mod in mods:
                    if specialist_configuration(mod) not in seen:
                        errors.append(f"{mod}: the transferred configuration {specialist_configuration(mod)} is not "
                                      f"among the in-machine cells of {ds}")
    return errors


def seeds_of(mod) -> dict:
    """The repeats and their seeds per model (the Slow Drift has one seed)."""
    return FAMILY_SEEDS["transfer_sd"] if mod in SD_MODELS else REPEAT_SEEDS


def specialist(mod) -> str:
    """The file name of the in-machine specialist (A2) the arm is paired with: the ensemble of the seeds."""
    if mod in SD_MODELS + MECH_MODELS:         # The SAME configuration in machine
        return specialist_configuration(mod)
    if mod == "network_a":
        return "R_A_cusum_max_ins"
    if mod == "network_b":
        return "RB_max_ins"
    text = Path(importlib.util.find_spec(compat.new_module_name(f"s_C_{mod[2:]}")).origin).read_text()
    return re.search(r'C\.main_driver\("([^"]+)"', text).group(1) + "_max_ins"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Transfer lane of the final launch: train a source, run an adaptation "
                                             "cell, or run the meter of the lane.")
    ap.add_argument("phase", choices=["source", "adapt", "meter"])
    ap.add_argument("--model", dest="model", choices=["network_a", "network_b", *C_MODELS, *SD_MODELS, *MECH_MODELS])
    ap.add_argument("--source", dest="source", choices=SOURCES)
    ap.add_argument("--target", choices=sorted(MACHINES))
    ap.add_argument("--judged-fold", dest="judged_fold", type=int)
    ap.add_argument("--arm", dest="arm", choices=list(ARM_CELLS) + list(NOT_APPLICABLE))
    ap.add_argument("--seed", dest="seed", type=int)
    ap.add_argument("--root", dest="root", help="metro: the folder of the cells (default: output_root())")
    ap.add_argument("--assignment", dest="assignment", help="meter")
    ap.add_argument("--out", help="meter")
    ap.add_argument("--test-mode", dest="test_mode", action="store_true",
                    help="metro: accept the cells run with TRANSFER_STEPS")
    a = ap.parse_args(argv)
    if a.phase == "meter":
        doc = transfer_meter(Path(a.root or output_root()), Path(a.assignment or assignment_file()),
                             Path(a.out), test_mode=a.test_mode)
        print(json.dumps({k: doc[k] for k in ("n_judgements", "n_rows", "discarded", "n_errors")}, default=str)[:2000])
        for k, v in sorted(doc["errors"].items()):          # The errors are shown and give rc 3
            print(f"ERROR {k}: {v}", file=sys.stderr)
        return 3 if doc["errors"] else 0
    if a.model is None or a.source is None or a.seed is None:
        raise SystemExit("STOP: source and adapt need --model, --source and --seed")
    if a.phase == "source":
        man = run_source(a.model, a.source, a.seed)
        print(json.dumps({k: man[k] for k in ("model", "source", "seed", "n_run", "weight_md5", "extra")}))
        return 0
    if a.target is None or a.judged_fold is None or a.arm is None:
        raise SystemExit("STOP: adapt needs --target, --judged-fold and --arm")
    if (a.source, a.target) not in PAIRS:
        raise SystemExit(f"STOP: {a.source}->{a.target} is not among the nine pairs")
    rows = run_adapt(a.model, a.source, a.target, a.judged_fold, a.arm, a.seed)
    for r in rows:
        print(json.dumps({k: r[k] for k in ("arm", "outcome", "reason", "counters", "n_judged",
                                            "n_calibration", "expected_identical")}))
    # A FAILED cell (divergence, return to the source weights, mirror check) is an outcome written
    # in cell.json and counted by the downstream cell: the cell exits 0. Only a real crash (exception, SystemExit
    # with STOP) exits non-zero
    return 0


if __name__ == "__main__":
    sys.exit(main())
