#!/usr/bin/env python3
"""The scheduler of the model campaign: it takes the plan and runs it.

Design: the design document of the scheduler of the launch (not published). This module implements its sections 3 (interface), 4 (view), 6.5 (resume), 7 (parallelism), 8 (robustness) and 10 (control from outside).

THE THREE THINGS IT DOES, AND THAT THE PIPELINE SCRIPTS DO NOT DO.
  1. It splits the grid into independent cells, one per process, so that a broken cell does not take the others down with it.
  2. It writes the result of each cell as soon as the cell ends, so that stopping costs nothing. train_all.py accumulates in memory and writes only at the end: a grid stopped after forty minutes loses everything.
  3. It counts THREAD TOKENS, not processes. Launchers that each look reasonable can together make a load of 138 on 32 cores, and then the same fit goes from 143.2 s to 855.5 s (measured).

WHAT IT DOES NOT DO. It rewrites no detector: the worker calls evaluate_all, leak_gate, train_and_score, evaluate and the main() of the scripts as they are. It does not create the three-set scheme, which does not exist in the pipeline and is not something an orchestrator can add from outside.

INTERFACE WITH plan.py.
The contract is a FILE, not an API: waves/<name>/plan.jsonl, one JSON object per line. The fields the scheduler reads are listed in FIELDS_CELL below. Choosing a file rather than an import is deliberate: the plan generator and the scheduler can change on their own, and a plan can be written by hand to test the scheduler. If plan.py exports generate_plan(plan_toml, wave) -> list[dict], the `plan` subcommand uses it; otherwise `plan` says so and stops.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from ros2_anomaly.compat import new_module_name, new_script_module
from ros2_anomaly.config import (CAMPAIGN_DATASETS_DIR, CAMPAIGN_DIR, CONFIGS_DIR,
                                 REPO_ROOT, RUNS_DIR)
from ros2_anomaly.orchestration.launch import perimeter  # launch registry and test seal

# The worker and the executors run as modules of the package, with the interpreter that runs the scheduler.
PYTHON = sys.executable
WORKER_MODULE = "ros2_anomaly.orchestration.worker"
RUN_STEP_MODULE = "ros2_anomaly.orchestration.run_step"
RUN_MECHANISMS_MODULE = "ros2_anomaly.orchestration.run_mechanisms"
RUN_NAME_FREE_MODULE = "ros2_anomaly.detectors.name_free.run_name_free"


def executor_module(executor) -> str:
    """The dotted module of an executor, whatever form the catalogue, the plan or an old cell gives it in.

    Plans and cells of the frozen launch name executors by their path in the frozen layout (`experiments/agnostica/esegui_agnostica.py`, `orchestratore/esegui_meccanismi.py`) or by a bare script name (`run_step.py`), and so does the catalogue, which keeps the paths the launch read; a path in the package (`ros2_anomaly/pipeline/train_all.py`) is accepted too. All of them become the module that runs today. Anything else is returned unchanged.
    """
    p = str(executor or "").strip()
    if not p:
        return p
    module = new_script_module(p)
    if module:
        return module
    if "/" in p or p.endswith(".py"):
        bare = p[:-3] if p.endswith(".py") else p
        if "/" not in bare:
            return new_module_name(bare)
        return bare.strip("/").replace("/", ".")
    return new_module_name(p)


# Version 2 of the scheduler: the Broken Correlation columns without io_write_kbs and d30_* (V09 and V10), the canonical threshold n_ref+1, the command line of the classic lane (--run, --hyper, the real --representation) and the data root. code_md5 covers neither the orchestrator nor the name-free mechanisms, so the only way not to confuse a number of this version with one of version 1 under the same signature is this constant, which enters the signature.
SCHEDULER_VERSION = 2

# The fields the scheduler reads from each line of plan.jsonl. It carries the others along without looking at them: the plan can add fields and the scheduler does not break.
FIELDS_CELL = """
  signature         sha256 of the canonical JSON of the signature fields (required)
  label             short readable name, for the screen and the logs
  arm               broken_correlation | slow_drift | step | name_free | cross_sectional | reserved | transfer
  cell_type         model | gate | floors | judgement | adaptation | launch
  lane              cpu | gpu          (whoever opens CUDA goes to gpu)
  estimated_cost_s  float, used for ordering and for the deadline
  max_time_s        float, optional: if missing it is max(1800, 6 x cost).
                    The floor of 1800 comes from a measurement: see the note in the code.
  depends_from      [signature, ...] prerequisites, typically the gate
  fields            {...} the signature fields in clear, they end up in the outcome row
  call              {...} what the worker needs to call the code
  subcells          [{signature, label, fields, judgement}] only for supercells
  serial            true if it must run alone (the scheduler sets it on retries
                    after a death by memory)
"""

# Watchdog thresholds. Measured: a cell of the correlation arm peaks at 1.16 GB and a Slow Drift worker at 1.69 GB, so twelve CPU plus two GPU cells make 17.3 GB in the worst case. The brake at 20 GB keeps a margin larger than the whole steady-state usage. The 8 GB level is where the kernel starts to swap, and on this machine swap is 3 GB with 2 already in use: going there does not slow down, it kills.
MEM_BRAKE_GB = 20.0
MEM_KILL_GB = 8.0
LOAD_MARGIN = 1.15        # the one-minute load average lags and is noisy
LOAD_SAMPLES = 3          # three samples in a row, so as not to brake on noise
WATCH_EVERY_S = 10.0
VIEW_EVERY_S = 5.0
RSS_MAX_GB = 8.0          # about seven times the measured peak of 1.16 GB
SIGKILL_GRACE_S = 30.0

# Below this CPU rate a cell is not computing. MEASURED with the test cell that sleeps: its CPU time goes from 1.02 to 1.15 s in 45 s of wall clock, i.e. 0.3 per cent of a core, and it is all spent by the heartbeat thread. A cell that works is at 93 per cent (52.2 s of CPU in 56 s). Between 0.3 and 93 there is room to be wrong by a lot, and 5 per cent also lets through a cell that reads from disk in bursts. Nothing is killed on this label: cells are killed only on deadline and on memory.
ALIVE_CPU_RATE = 0.05
# how much the deadline of a cell that is really working is extended
EXTENSION_S = 3600.0
# THE CAP ON EXTENSIONS. A working cell is not killed, but after this time it is no longer "slow": it is out of proportion, and holding a lane for half a day costs more than what the cell gives back. Measured: five dense_ae cells on P3 at 996 minutes each brought the campaign from 811 to 121 cells completed per hour. Six hours is generous: the median of a healthy cell is under ten minutes and the maximum measured on P0/P1 is 13.3.
EXTENSION_CAP_S = 21600.0
# how many cells of the same (model, protocol, threshold) can run together on the CPU lane. 0 removes the cap.
COMBINATION_CAP = 6
STILL_CPU_WINDOW_S = 45.0


# The root is the screening COPY, not the real datasets. On the copy only P1 is rewritten (48 simulation runs in C1 and 48 in C3): the reference is the baseline of the nearest training boot, never the run's own, while on the originals the runs of 127 pointed to the baseline of 128 (sealed) and two of 160 to that of 164 (test). P0 and the others are links to the originals, so the P0 numbers do not change. The originals stay intact in ORIGINAL_DATASETS: a wave that does not carry `dataset_root` runs on the copy, which on P0 is the same thing and on P1 is the right one.
DATASETS = CAMPAIGN_DIR / "datasets_screening_20261021"
ORIGINAL_DATASETS = CAMPAIGN_DATASETS_DIR
NAME_FREE_OUTPUTS = DATASETS.parent / "name_free_outputs"   # deterministic on the signature
# The output folder of the Step, deterministic on the cell signature like the name-free one: so a resume finds its place again, and `run_step` writes `outcome.json` there, which is the file the internal condition reads the verdict counters from.
STEP_OUTPUTS = DATASETS.parent / "step_outputs"
# The threshold that switches on the name-free lane: it lies between the 233 maximum windows of a recording and the 38,911 samples of the common model.
# A fixed 2,000 does not hold: on C1_sim P0 the common model has between 1,332 and 4,618 samples, so 2,000 would also kill the canonical model on part of the runs and the cell would return the null floor (the catalogue says so in the name-free arm). The catalogue formula holds, n_ref + 1, with n_ref the maximum of the reference windows over the runs the cell touches (judged runs and calibration pool), which the screening plan reads from the manifests and writes into the cell as `n_ref_max`: rows <= n_ref < threshold closes the by-name branch on every run. The number stays here only as the fallback of waves that do not carry `n_ref_max`.
CANONICAL_THRESHOLD = 2000
# The benches rebuilt for the screening, with the screening split, io_write out, the scale on the first 30 windows and the session trace inside the pkl. A bench built without the screening split puts validation 120 and test 123 of C1 into the fit (Slow Drift).
BENCHES_DIR = CAMPAIGN_DIR / "benches_20261021"
ORIGINAL_BENCHES_DIR = CAMPAIGN_DIR / "benches"
# The screening split and the cache of the out-of-sample calibrations of the Broken Correlation (fold_thresholds.read_calibration_cache, a folder). The split is read from a file and not recomputed: for C3 the protocol module would give a different one (16/5/5 instead of the union 16/6/4).
SCREENING_SPLIT = CONFIGS_DIR / "splits" / "screening_20261021.json"
CALIBRATION_CACHE = DATASETS.parent / "cache_calibrations_screening_20261021"

_GPU_CACHE: set[str] | None = None


# THE CATALOGUE PREFIXES, IN ONE PLACE.
# The catalogue puts a prefix per arm because `id` must be unique across all arms: `lstm_autoencoder`, `name_free_isolation_forest`, `name_free_quantile_depth_share_outside`, `zscore`, `median_mad_band`. Executors and registries know the BARE names.
# A prefix left on breaks three places: the name-free arm (368 failed cells), the registry of the Slow Drift arm (82 cells, and it would kill all 26,112), and the choice of the lane, where `lstm_autoencoder not in gpu_models()` sends every deep cell to the CPU (measured). So the prefix is stripped HERE, in one place.
CATALOGUE_PREFIXES = ("l3_", "name_free_", "mech_", "sota_", "l1_")

# THE MEMORY MEASURED PER MODEL, AND THE TOKENS DERIVED FROM IT.
# A parallelism chosen on a single number takes the machine to the limit: measured, 108 GB with the deep models on CPU and 115 GB with twenty kitnet_node cells. The cause is always the same: the cap is PER CELL and does not limit the sum, and models do not cost the same.
# Measured (private RSS, not shared):
#   kitnet_node on quantile   5.4-6.5 GB
#   lstm_autoencoder on GPU         3.0 GB
#   the other cells           0.8-0.9 GB
# So the cost in tokens is proportional to memory: with a budget of thirty tokens and one token every 1.5 GB, kitnet_node takes 5 and six run at a time, while a light cell takes 1 and thirty run. The lanes stay full on light work and throttle themselves on heavy work, without anyone having to pick a number that holds for everyone.
GB_PER_TOKEN = 1.5
MEASURED_MEMORY_GB = {
    "kitnet_node": 6.5,
    "lstm_ae": 3.0, "lstm_ae_forecast": 3.0, "lstm_ae_reconstruction": 3.0,
    "svdd_seq": 3.0, "tcn_ae": 3.0, "attn_tail_incr": 3.0,
    "prevseq_conv": 3.0, "prevseq_gru": 3.0, "prevseq_o1": 3.0, "prevseq_o15": 3.0,
    "dense_autoencoder": 3.0, "usad": 3.0,
}


def tokens_of(cell: dict, default: int) -> int:
    """How many tokens this cell costs, from the measured memory of the model.

    A cell whose memory we do not know pays the default of the command line: we do not guess high, because overestimating stops the machine, and we do not guess low, because underestimating fills it.
    """
    name = bare_name(cell.get("model")
                     or (cell.get("fields") or {}).get("model"))
    gb = MEASURED_MEMORY_GB.get(name)
    if not gb:
        return default
    return max(default, int(gb / GB_PER_TOKEN + 0.999))


def bare_name(name) -> str:
    """The model name as the executors and the registries know it."""
    n = str(name or "")
    for p in CATALOGUE_PREFIXES:
        if n.startswith(p):
            return n[len(p):]
    return n


_GPU_COUNT: int | None = None


def gpu_count() -> int:
    """How many GPUs there are, asked to nvidia-smi only once.

    The machine is asked rather than a number written by hand, because the number of GPUs of a machine can change and a fixed number in the code would then be wrong.
    """
    global _GPU_COUNT
    if _GPU_COUNT is not None:
        return _GPU_COUNT
    # GPU 0 only. With SCHEDULER_CARDS=1 every GPU cell gets CUDA_VISIBLE_DEVICES=0.
    if os.environ.get("SCHEDULER_CARDS"):
        _GPU_COUNT = max(int(os.environ["SCHEDULER_CARDS"]), 1)
        return _GPU_COUNT
    try:
        import subprocess
        r = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=10)
        _GPU_COUNT = max(len([x for x in r.stdout.splitlines() if x.strip()]), 1)
    except Exception:
        _GPU_COUNT = 1
    return _GPU_COUNT


def gpu_models() -> set[str]:
    """The models that open CUDA by themselves, asked to the registry, not written by hand.

    MEASURED, and it corrects section 7.2 of the scheduler design. That paragraph says the modules calling torch.cuda.is_available() are seven, among them dense_ae.py and usad.py of the correlation arm. grep finds FIVE, all of the Slow Drift arm: deep_tcn, deep_lstm_ae, deep_prevseq, deep_attention, deep_svdd_seq. dense_ae.py declares 'device: str = "cpu"' at line 163 and usad.py inherits that default from _MaskedAEBase: they go on the GPU only if someone passes device="cuda".

    WHY THE DIFFERENCE MATTERS. Putting dense_ae, usad and kitnet_node in the gpu lane would fill the two slots of the lane with cells that run on the CPU: the lane would stand still and the CPU work would queue behind two slots instead of the twelve it is entitled to.
    """
    global _GPU_CACHE
    if _GPU_CACHE is not None:
        return _GPU_CACHE
    found: set[str] = set()
    try:
        import inspect as _i
        from ros2_anomaly.pipeline import evaluate_slow_drift as _V
        for name, Cls in (_V.load_models(None) or {}).items():
            try:
                source = Path(_i.getfile(Cls))
                if "torch.cuda.is_available()" in source.read_text(errors="replace"):
                    found.add(name)
            except (TypeError, OSError):
                continue
    except Exception as e:
        print(f"[lanes] could not ask the registry ({e}): "
              f"every cell without a declared lane goes to cpu", file=sys.stderr)
    # THE NAME-FREE MECHANISMS ARE NOT IN THAT REGISTRY, and M13 must be there: its network opens CUDA by itself. This is checked with the same rule used above, i.e. by reading the source, instead of writing the name by hand: without it, the 13,216 cells of M13 leave the plan with a null lane, end up in the CPU lane and the network runs on the processor while the two GPUs stay at 5 per cent (measured).
    # THE ENTRIES THE CATALOGUE SENDS TO THE GPU, declared by `fixed.device`.
    # `dense_ae` and `usad` declare `device: cuda` in the catalogue, with the measurement next to it ("5.99 s on CPU against 0.35 s on GPU, i.e. 17 times"), and their source does not call `torch.cuda.is_available()`: the device is passed by the catalogue, so reading the source alone misses them. Measured without this rule: five cells ran SIXTEEN HOURS on the CPU with both GPUs idle, and the only success of that combination took 664 minutes against 1.9 for the same entry on P0.
    # The catalogue is read instead of writing the names by hand, so if an entry changes device the lane follows by itself.
    try:
        import yaml as _y
        _cat = _y.safe_load(open(CONFIGS_DIR / "models" / "catalogue.yaml"))
        for _v in (_cat.get("models") or []):
            _f = (_v.get("fixed") or {}).get("device")
            _val = _f.get("value") if isinstance(_f, dict) else _f
            # `device: cuda` at the top level of the entry also counts, which is the form of the M13, M14, M15 and M16 entries. Reading only the source of M13 below would leave a new mechanism on the CPU until someone added it to that tuple: M15 and M16 do not call torch.cuda.is_available() in their source, they use the M14 network.
            _top = str(_v.get("device") or "")
            if str(_val).lower().startswith("cuda") or _top.lower().startswith("cuda"):
                found.add(bare_name(str(_v.get("id"))))
    except Exception as _e:
        print(f"[lanes] catalogue not read for the device ({_e})", file=sys.stderr)

    # The mechanism sources live in the package (name_free_N of the campaign folder in the frozen layout); the M13 source is M13_deep_few_shot.py.
    mech = Path(__file__).resolve().parent.parent / "detectors" / "name_free" / "mechanisms"
    for f in ("M13_deep_few_shot.py",):
        try:
            if "torch.cuda.is_available()" in (mech / f).read_text(errors="replace"):
                base = f.split("_")[0]          # "M13"
                for v in ("prototypical", "siamese", "contrastive",
                          "target_ablation"):
                    found.add(f"{base}_{v}")
        except OSError:
            continue
    _GPU_CACHE = found
    return found


def normalize_cell(c: dict) -> dict:
    """Accepts the plan in the scheduler's form or in the form of plan.py.

    WHY IT EXISTS. The contract of the scheduler is declared here (FIELDS_CELL), and plan.py writes a different form: the signature fields are at the top of the line instead of inside 'fields', 'depends_from' is a single signature instead of a list, and there is neither 'lane' nor 'call'. The bridge is HERE, and it does not touch plan.py: so both forms run and neither piece has to be rewritten.

    Plans of the frozen launch name the executor in `call.modulo` by its path in the frozen layout: it is translated to the module that runs now (the plan file on disk is not touched).
    """
    if "call" in c and "lane" in c:
        # already in the scheduler's form
        call = c.get("call")
        if isinstance(call, dict) and call.get("modulo"):
            module = executor_module(call["modulo"])
            if module != call["modulo"]:
                c = dict(c, call=dict(call, modulo=module))
        return c
    d = dict(c)
    # the fields in clear: everything that is not a service field
    service = {"signature", "label", "lane", "call", "subcells",
               "depends_from", "estimated_cost_s", "max_time_s", "serial",
               "runnable", "reason_not_runnable", "harness", "executor",
               "source_cost", "boots", "schema", "judged_runs"}
    d.setdefault("fields", {k: v for k, v in c.items() if k not in service})

    # depends_from: one signature or a list, the scheduler wants a list
    dep = c.get("depends_from")
    d["depends_from"] = [] if not dep else ([dep] if isinstance(dep, str) else list(dep))

    # the lane: the model decides it, not the plan
    model = c.get("model") or (c.get("fields") or {}).get("model")
    kw = c.get("hyperparameters") or {}
    asks_cuda = str(kw.get("device", "")).startswith("cuda")
    # ON THE BARE NAME, not on the catalogue one: see the note of bare_name.
    d["lane"] = ("gpu" if (bare_name(model) in gpu_models() or asks_cuda)
                   else "cpu")

    if "call" not in d:
        try:
            d["call"] = call_from_fields(d)
        except KeyError as e:
            # no fallback on the default: the cell is declared and not run
            d["runnable"] = False
            d["reason_not_runnable"] = str(e)
            d["call"] = {}
    return d


_METRICS_CACHE: dict[str, tuple] = {}


def resolve_metrics(name, derived: bool = True):
    """From the NAME of the metric set to the real list, imported from the repo.

    WHY IT CANNOT BE DROPPED. The cells of plan.py declare metric_set='v1' and do not carry the list. Without resolving the name, the cell would run with the default allowlist of the harness and the row would say 'v1': two different things in the same column.

    MEASURED, importing from the repo:
      harness default         16 metrics, no derived ones
      v1 = DEFAULT + DERIVED  16 + 11 = 27
      v2 = V2      + DERIVED  21 + 11 = 32
    And 27 is the number the scheduler design attributes to the grid, 32 the one the log of the v2 run on C2_robot prints. The default of 16 is neither: it is the value you get by passing NOTHING, i.e. exactly the error this function prevents.

    A name that cannot be resolved does NOT become the default: the cell is declared not runnable and the reason is given.
    """
    key = f"{name}|{derived}"
    if key in _METRICS_CACHE:
        return _METRICS_CACHE[key]
    if name in (None, "-", "", "default_harness"):
        _METRICS_CACHE[key] = None       # None = the harness default
        return None
    from ros2_anomaly.detectors.broken_correlation.data import DEFAULT_METRIC_ALLOWLIST, METRIC_ALLOWLIST_V2
    from ros2_anomaly.pipeline import train_all as _T
    base = {"v1": tuple(DEFAULT_METRIC_ALLOWLIST),
            "v2": tuple(METRIC_ALLOWLIST_V2)}.get(str(name))
    wider = False
    if base is None:
        # the wider column sets by name (detectors/broken_correlation/column_sets.py), which plan puts in the launch
        # cell only with BENCH_SET equal to one of them; v1 and v2 stay the two rows above
        from ros2_anomaly.detectors.broken_correlation import column_sets as _CS
        base = _CS.column_sets().get(str(name))
        wider = base is not None
    if base is None:
        raise KeyError(f"unknown metric set: {name!r} "
                       f"(only v1, v2 and the column sets can be resolved)")
    out = base + (_T.DERIVED if derived else ())
    # io_write_kbs and the d30_* columns are out, in both sets (v1 from 27 to 21, v2 from 32 to 26). io_write switches on only in the probes and betrays the culprit: the 6/6 of the channel is that (V10). The d30_* are differences over 30 windows, i.e. they look 300 s back and inside __pre they carry the past of the run into every window (V09).
    # They are removed HERE, where the name becomes a list, so that no Broken Correlation cell and no floor receives them by another route.
    out = tuple(m for m in out if m not in FORBIDDEN_METRICS
                and not str(m).startswith(FORBIDDEN_METRIC_PREFIXES))
    if wider:                 # a column set that already holds the ratios does not repeat them
        out = tuple(dict.fromkeys(out))
    _METRICS_CACHE[key] = out
    return out


# The columns the screening gives to no model, in one place (V09, V10).
FORBIDDEN_METRICS = ("io_write_kbs",)
FORBIDDEN_METRIC_PREFIXES = ("d30_",)

_JUDGED_RUNS_CACHE: dict[tuple, tuple[str, ...]] = {}


def judged_runs_of(ds: Path, protocol: str, judged) -> tuple[str, ...]:
    """The runs of the judged boots, from disk.

    The boots come from `folds.json`, the dataset's declaration of which run belongs to which boot (the same one read by train_all.load_folds and run_step.which_runs), and the run must have its folder in the protocol. It is used to pass `--run` to the classic lane: without it, the name-free runner judges every non-sealed run, test included, and the fold written in the row does not act.
    No fallback: a boot unknown to folds.json is a KeyError, and the cell is declared not runnable with the reason.
    """
    key = (str(ds), str(protocol), tuple(sorted(str(x) for x in judged)))
    if key in _JUDGED_RUNS_CACHE:
        return _JUDGED_RUNS_CACHE[key]
    folds = json.loads((Path(ds) / "folds.json").read_text())
    unknown = [b for b in key[2] if b not in folds]
    if unknown:
        raise KeyError(f"judged boots missing from {ds}/folds.json: {unknown}")
    out = tuple(sorted(r for b in key[2] for r in folds[b]
                       if (Path(ds) / str(protocol) / r).is_dir()))
    _JUDGED_RUNS_CACHE[key] = out
    return out


LAUNCH_CALL_KEYS = ("launch_executor", "launch_mode", "launch_training_fold", "seeds", "repetition",
                    "sha256_assignment", "assignment_file", "supervised", "adapted_on_run",
                    "modulo", "executor", "seed")


def launch_call(c: dict, g) -> dict:
    """The call of a cell of the «launch» stage. The dataset is the folder of the launch registry (perimeter.registry_dataset must say True), never DATASETS; the worker reads the assignment again and anchors it (protocol.launch_development) before opening any data. A missing key is a KeyError, and the cell comes out not runnable with the reason (normalize_cell)."""
    folder = Path(str(g("dataset_folder") or ""))
    ok, why = perimeter.registry_dataset(folder)
    if ok is not True:
        raise KeyError(f"launch cell on {folder}: dataset not admitted ({why or 'not in the launch registry'})")
    if folder.name != str(g("dataset")):
        raise KeyError(f"launch cell: dataset {g('dataset')} and folder {folder} do not match")
    missing = [k for k in ("launch_executor", "launch_mode", "sha256_assignment", "assignment_file")
               if not g(k)]
    if missing:
        raise KeyError(f"launch cell without {missing}")
    hyper = {k: v for k, v in dict(g("hyperparameters") or {}).items() if not str(k).startswith("__")}
    out = {"dataset": str(folder), "protocol": g("protocol"), "model": g("model"),
           "model_kwargs": hyper, "metric_set": g("metric_set"),
           "metric_allowlist": resolve_metrics(g("metric_set"), True), "meter": "v2",
           "representation": g("representation"),
           "judgement": dict(g("hyperparameters") or {}).get("__judgement")}
    out.update({k: g(k) for k in LAUNCH_CALL_KEYS})
    return out


def call_from_fields(c: dict) -> dict:
    """Builds the call from the fields of the cell, for the plan of plan.py.

    Paths are written in full and the worker checks them before starting: a cell that runs on the wrong dataset produces a plausible number, and that is the worst failure of all.
    """
    fields = c.get("fields") or {}
    def g(k, d=None):
        return c.get(k, fields.get(k, d))
    # The «launch» stage (five-fold lane) has its own call and its own root, the one of the launch registry; the other kinds go through here
    if c.get("cell_type") == "launch":
        return launch_call(c, g)
    # The cell declares the root, and it must be the scheduler's. Two different roots in the same wave are two experiments in the same table: the cell is not run and says so.
    declared_root = g("dataset_root")
    if declared_root and Path(declared_root).resolve() != DATASETS.resolve():
        raise KeyError(f"the cell declares dataset_root={declared_root} and the "
                       f"scheduler reads {DATASETS}: two roots are not mixed")
    ds = DATASETS / str(g("dataset", ""))
    arm, kind = c.get("arm"), c.get("cell_type")
    # The two fields of the DOWNSTREAM CHECK, in every call of a cell that declares them. The worker compares what the cell read (the trace) with the split of the file, not with the one the protocol module would recompute, and with the root it reads from.
    common = {}
    if g("split_file"):
        common = {"split_file": str(g("split_file")),
                  "dataset_root": str(DATASETS)}
    # THE RESERVED ARM USES THE EXECUTOR OF THE MODEL'S ARM. The data is the same dataset and the same protocol: what changes is which boots are judged, and those are in judged_fold. That is why the call is built with the real arm, declared in the cell: a reserved cell that does not carry it is not runnable, and the worker says so instead of guessing.
    if arm == "reserved":
        arm = g("model_arm") or "absent_model_arm"
    if kind == "gate" or arm == "gate":
        # With the split file the gate runs on the training and validation runs only. train_all.leak_gate reads every run in the protocol folder, sealed and test included; the restriction is made by the worker (its gate adapter, a temporary view from the boots of the file), and without split_file the cell does not start. Here the dataset stays the real one: the view is built from there.
        return {"dataset": str(ds), "protocol": g("protocol"), **common}
    if kind == "floors":
        # The floors are computed ONCE per evaluation set, with the same aggregation as the models (P28). The call carries which runs are judged, because that is the set that defines the floor: «if the model is quoted on P1, the blind one must be measured on P1» (P29).
        return {"dataset": str(ds), "protocol": g("protocol"),
                "metric_set": g("metric_set"),
                "metric_allowlist": resolve_metrics(
                    g("metric_set"), not g("without_derived", False)),
                "judged_folds": g("judged_folds") or [],
                "training_folds": g("training_folds") or [],
                "list": (g("hyperparameters") or {}).get("list") or [],
                **common}
    if arm == "broken_correlation":
        # `canonical` IS A SYMBOL, NOT A NUMBER, AND IT IS RESOLVED HERE.
        # It means: a window threshold so high that NO per-node model fits, and only the common model in the canonical metric space is left, i.e. the name-free lane. Measured: the maximum windows of a recording are 233 and the samples of the common model 38,911, so the valid threshold lies in between and 2,000 satisfies it with margin on both sides.
        # Left as a string, `kitnet_node` calls int() on it and dies: six cells failed at launch with «invalid literal for int(): 'canonico'».
        # It is resolved for ANY parameter that carries it, because the models call it by different names: min_windows, min_node_windows.
        hyper = dict(g("hyperparameters") or {})
        canonical = False
        # The threshold is n_ref + 1 on the cell (see the note of CANONICAL_THRESHOLD). A screening cell that arrives without n_ref_max does not fall back on 2,000: it is not runnable.
        if g("n_ref_max") is not None:
            canonical_threshold = int(g("n_ref_max")) + 1
        elif common:
            canonical_threshold = None
        else:
            canonical_threshold = CANONICAL_THRESHOLD
        # THE SEED OF THE CELL REACHES THE MODEL. loda, dense_ae and usad have `seed: int = 0` in the constructor (loda.py:57, dense_ae.py:161, usad through **kwargs from _MaskedAEBase), and a call that does not pass it makes the eight seeds eight times seed 0, i.e. eight copies with eight signatures (the check of the call fingerprints of the screening plan finds them: 320 groups of identical calls).
        # The plan puts the seed only on the stochastic entries, and they are these three.
        if g("seed") is not None:
            if "seed" in hyper and int(hyper["seed"]) != int(g("seed")):
                raise KeyError(f"seed={hyper['seed']} in the hyperparameters and "
                               f"seed={g('seed')} in the cell: which one holds?")
            hyper["seed"] = int(g("seed"))
        for k2, v2 in list(hyper.items()):
            if str(v2) == "canonical":
                if canonical_threshold is None:
                    raise KeyError("canonical screening cell without n_ref_max: "
                                   "the n_ref+1 threshold cannot be computed")
                hyper[k2] = canonical_threshold
                canonical = True
        # THE USAD PAIR IS SPLIT HERE. The catalogue keeps alpha and beta in a single grid, `pair_alpha_beta` with values like "0.5-0.5", because the real lever is their ratio; the usad constructor wants the two arguments separately and rejects the whole key, and without the split all the 640 usad cells of the screening fail in the calibration pool.
        if "pair_alpha_beta" in hyper:
            a_, b_ = str(hyper.pop("pair_alpha_beta")).split("-")
            hyper["alpha"], hyper["beta"] = float(a_), float(b_)
        # THE OPERATING POINT OF THE CELL. The placeholder sits in the hyperparameters so that it enters the signature, and it leaves here before reaching the model constructor. Without a placeholder it stays at one alarm per hour, as before.
        cell_alarms = hyper.pop("__alarms_per_hour", None)
        # THE METER: placeholder in the signature, it leaves here like __alarms_per_hour.
        cell_meter = hyper.pop("__meter", None)
        out = {"dataset": str(ds), "protocol": g("protocol"),
               "model": g("model"), "threshold": g("threshold"),
               "model_kwargs": hyper,
               # The scale variant, which the worker applies to the normaliser of the harness ("-" means none)
               "representation": g("representation") or "-",
               "canonical_lane": canonical,
               # the name is RESOLVED into the real list: 'v1' in the row and the harness default in fact would be two different things in the same column
               "metric_allowlist": (g("metrics")
                                    or resolve_metrics(g("metric_set"),
                                                       not g("without_derived", False))),
               "exclude_folds": g("excluded_fold") or [],
               "perrun_csv": None,
               "meter": cell_meter}
        if common:
            # THE THRESHOLD IS SET OUTSIDE THE JUDGED SET (decision 3): on the clean stretches of the TRAINING boots only, at one system alarm per hour, with the out-of-sample stretches of fold_thresholds (THRESHOLDS_VERSION 2). The cache is the v2 one, with the dataset and code fingerprints inside the key. without_unseen: the never-seen channel leaves the model (V08): with that channel on, the pnf correlation goes from 0.231 to 0.737 as an artefact.
            out.update(calibration_source="only_training",
                       alarms_per_hour=(1.0 if cell_alarms is None
                                    else float(cell_alarms)),
                       decision_unit="system",
                       without_unseen=True,
                       reference_cache=str(CALIBRATION_CACHE),
                       canonical_threshold=canonical_threshold,
                       judged_folds=list(g("judged_folds") or []),
                       training_folds=list(g("training_folds") or []),
                       **common)
        return out
    if arm == "slow_drift":
        if not common:
            return {"bench": str(BENCHES_DIR / f"bench_{g('dataset')}.pkl"),
                    "dataset": str(ds), "representation": g("representation"),
                    "model": g("model"), "seed": g("seed"),
                    "quantile": g("quantile", 0.999)}
        # THE HYPERPARAMETERS REACH THE MODEL. A worker that builds the model with the seed only turns 25,728 cells into 384 computations (measured): the grid is in the row and not in the model. Here the call carries `model_kwargs`, i.e. the hyperparameters of the supercell WITHOUT the judgment (which is in the subcells, and whose `calibration` collides with the parameters of the same name of attn_tail_incr and lstm_ae) and without the __* keys, which are plan placeholders and not parameters. The quantile leaves: it is used only by the instantaneous mode, which the screening does not run, and it is 0.999 on every cell anyway.
        hyper = dict(g("hyperparameters") or {})
        kw = {k: v for k, v in hyper.items()
              if k != "judgement" and not str(k).startswith("__")}
        bench = BENCHES_DIR / f"bench_{g('dataset')}.pkl"
        # With the new meter the bench is a different one (edges removed, pool from the __test of the training boots), as the meter contract declares
        if hyper.get("__meter"):
            bench = BENCHES_DIR / f"bench_{g('dataset')}__meter_{hyper['__meter']}.pkl"
        if not bench.is_file():
            raise KeyError(f"screening bench missing: {bench}")
        return {"bench": str(bench),
                "dataset": str(ds), "representation": g("representation"),
                "model": g("model"), "seed": g("seed"),
                "model_kwargs": kw,
                "meter": hyper.get("__meter"),
                "judged_folds": list(g("judged_folds") or []),
                "training_folds": list(g("training_folds") or []),
                **common}
    # THE NAME-FREE LANE: the arguments are built here, because the plan does NOT carry them: without them 368 cells fail with code 2 (measured), i.e. argparse without its two required arguments `--dataset` and `--out`.
    # So they are built from the fields of the cell, and the output folder is DETERMINISTIC on the signature, so that a resume finds its place again.
    if arm == "name_free":
        out_dir = NAME_FREE_OUTPUTS / str(c.get("signature") or "without_signature")
        hyper = g("hyperparameters") or {}
        # THE MODEL NAME MUST BE STRIPPED OF THE CATALOGUE PREFIX.
        # The catalogue calls them `name_free_isolation_forest`, `name_free_pca`, because `id` must be unique across all arms; the script knows the bare names (MODELS_KNOWN in run_name_free). Measured: passing `name_free_null` the script exits with 1, i.e. it dies inside, after accepting the command line. The prefix is stripped here, in one place.
        bare = bare_name(g("model"))
        argv = ["--dataset", str(ds),
                "--protocols", str(g("protocol") or "P0"),
                "--models", bare,
                "--out", str(out_dir)]
        seed = g("seed")
        if seed is not None:
            argv += ["--seeds", str(int(seed))]
        for key, flag in (("min_peers", "--min-peers"),
                          ("max_rows_fit", "--max-rows-fit"),
                          ("representation", "--representation"),
                          ("role", "--role")):
            value = hyper.get(key, g(key))
            if value is not None and value != "-":
                argv += [flag, str(value)]

        # THE NINE NAME-FREE MECHANISMS WANT TWO MORE THINGS: the classic name-free runner has neither `--calibration-fold` nor `--judged-fold` and would die in argparse, and its `--hyper` is built in the classic lane below.
        #
        # 1. THE FOLDS. Without them the cell judges ALL the non-sealed runs, i.e. the fold the plan assigned to it stays written in the row and does not act: four cells differing only by `min_tied`, inert for these nine, come out with four different signatures and the same number. And without them there is nothing to check on the constraint of the sealed boots, because the check that rejects them in training and calibration lives in `run_mechanisms.prepare` and looks exactly at these three lists.
        # 2. THE HYPERPARAMETERS, which are the first block declared in the catalogue. Only the keys that do NOT already have their own flag above are passed, or `min_tied` would arrive twice and the executor would report it as «not a hyperparameter of M7b» on every cell.
        already_passed = {"min_peers", "max_rows_fit", "representation",
                          "role"}
        if executor_module(c.get("executor")) == RUN_MECHANISMS_MODULE:
            for key, flag in (
                    ("training_folds", "--training-folds"),
                    ("calibration_fold", "--calibration-fold"),
                    ("judged_folds", "--judged-folds")):
                items = [str(x) for x in (g(key) or []) if str(x) != "-"]
                if items:
                    argv += [flag] + items
            pairs = [f"{k}={json.dumps(v)}" for k, v in perimeter.hyperparameter_items(g("model"), hyper)
                     if k not in already_passed]
            if pairs:
                argv += ["--hyper"] + pairs
            # "out" too, like the classic lane and the Step: the worker reads <out>/outcome.json for the counters and for the trace of the downstream check, from an exact path.
            out = {"modulo": executor_module(c.get("executor") or c.get("harness")),
                   "arguments": argv,
                   "paths": {"dataset": str(ds)}, **common}
            if common:
                out["out"] = str(out_dir)
            return out

        if common and executor_module(c.get("executor")) == RUN_NAME_FREE_MODULE:
            # THE CLASSIC LANE, with its full command line.
            # --run: the runs of the judged boots present in the protocol. Without it, the script judges every non-sealed run, test included. The count must match the plan's: two different numbers mean that the disk or the split changed under the plan, and the cell is not run.
            # --training-folds: the threshold at one alarm per hour is set on the training boots, and the script checks that the references are there.
            # --hyper: the four real levers (MODEL_LEVERS of run_name_free): without them 960 cells out of 1,840 of a wave are copies (measured).
            # the real --representation: 'auto' can choose the fake one silently, and the catalogue declares it forced (name_free_lane_axes, fixed). It comes from the hyperparameters of the cell; here we only check that it is there.
            if str(hyper.get("representation")) != "real":
                raise KeyError("classic-lane cell without "
                               "representation=vera among the hyperparameters")
            runs = judged_runs_of(ds, str(g("protocol") or "P0"),
                                  g("judged_folds") or [])
            if not runs:
                raise KeyError(f"no run of the judged boots in "
                               f"{ds}/{g('protocol')}")
            expected = g("judged_runs")
            if expected is not None and int(expected) != len(runs):
                raise KeyError(f"{len(runs)} judged runs on disk against "
                               f"{expected} in the plan: the plan is old")
            argv += ["--run"] + list(runs)
            fa = [str(x) for x in (g("training_folds") or [])]
            if not fa:
                raise KeyError("classic-lane cell without training_folds")
            argv += ["--training-folds"] + fa
            pairs = [f"{k}={json.dumps(v)}" for k, v in perimeter.hyperparameter_items(g("model"), hyper)
                     if k not in already_passed]
            if pairs:
                argv += ["--hyper"] + pairs
            return {"modulo": executor_module(c.get("executor") or c.get("harness")),
                    "arguments": argv, "out": str(out_dir),
                    "paths": {"dataset": str(ds)}, **common}

        return {"modulo": executor_module(c.get("executor") or c.get("harness")),
                "arguments": argv,
                "paths": {"dataset": str(ds)}}

    # THE STEP: the arguments are built here, and the executor is the wrapper.
    #
    # WHY THE `executor` FIELD OF THE PLAN CANNOT BE PASSED. Measured: `median_mad_band` carries as module a sentence saying that a wrapper is needed, which is not a path, and `zscore` has empty arguments, i.e. argparse exits with 2 and the cell dies. They are 530 cells. Declaring them not launchable would declare a failure without repairing it: the repair is the wrapper `ros2_anomaly.orchestration.run_step`.
    #
    # WHY A WRAPPER AND NOT A NEW LEVER ON THE EXECUTORS. The model catalogue declares it above the Step arm: none of the three executors has a hyperparameter lever, and of the two routes, a new lever on the command line of valuta_l1.py or an orchestrator wrapper that instantiates L1StatGateDetector with its arguments and redoes the counts by importing the package, the second does not touch the repository and is the one to prefer.
    #
    # THE MODEL NAME IS A CATALOGUE id, not a name the executors know: `zscore`, `adaptive_window`, `peaks_over_threshold_interval_rule` carry the prefix because an `id` must be unique across all arms, and the real names of `make_detector` are the bare ones. The prefix is stripped inside `run_step.ENTRIES`, in one place, as is done above for `name_free_` of the name-free arm: the table is there because the translation is not just cutting a prefix, it also says which constructor receives the levers and which decision rule uses them.
    if arm == "step":
        out_dir = STEP_OUTPUTS / str(c.get("signature") or "without_signature")
        hyper = g("hyperparameters") or {}
        argv = ["--dataset", str(ds),
                "--protocol", str(g("protocol") or "P0"),
                "--model", str(g("model") or ""),
                "--out", str(out_dir)]
        # THE FOLDS ARE ALWAYS PASSED, even when the list is short: without them the wrapper would judge all the runs of the dataset, sealed included, and the fold written in the row would stay inert. It is the same reason why the nine mechanisms above receive them.
        for key, flag in (("judged_folds", "--judged-folds"),
                          ("excluded_fold", "--excluded-fold"),
                          ("training_folds", "--training-folds"),
                          ("calibration_fold", "--calibration-fold")):
            items = [str(x) for x in (g(key) or []) if str(x) != "-"]
            if items:
                argv += [flag] + items
        # THE COUNT OF THE REQUESTED RUNS, because the condition compares it with the count read: on C2_robot the plan declares 9 judged runs and the frozen taxonomy of `valuta_l1` would take 5, and without this number in the cell the difference is not visible.
        if g("judged_runs") is not None:
            argv += ["--judged-runs", str(int(g("judged_runs")))]
        seed = g("seed")
        if seed is not None:
            argv += ["--seed", str(seed)]
        pairs = [f"{k}={json.dumps(v)}" for k, v in perimeter.hyperparameter_items(g("model"), hyper)]
        if pairs:
            argv += ["--hyper"] + pairs
        # The worker imports the wrapper by its module name.
        # The two fields of the downstream check, which reads the trace written by the wrapper in outcome.json.
        return {"modulo": RUN_STEP_MODULE, "arguments": argv,
                "out": str(out_dir), "paths": {"dataset": str(ds)}, **common}

    module = executor_module(c.get("executor") or c.get("harness") or "")
    arguments = c.get("arguments") or []
    return {"modulo": module, "arguments": arguments,
            "paths": {"dataset": str(ds)}}


# ============================================================ paths of the wave

class Wave:
    """The paths of a wave. Everything under the runs folder (RUNS_DIR, by default under the configured campaign folder), never in the home.

    On the system disk a one-week campaign with one log per cell can fill the free space, so the runs folder stays on the data disk.
    """

    def __init__(self, name: str, root: Path = RUNS_DIR):
        if not name or "/" in name:
            raise SystemExit("the wave name cannot be empty nor contain /")
        self.name = name
        # The root of the waves can be moved with WAVES_ROOT (tests of the launch lane in a test folder, never in the waves of the runs folder); without the variable it is root/waves
        self.dir = (Path(os.environ["WAVES_ROOT"]) if os.environ.get("WAVES_ROOT") else root / "waves") / name
        self.plan_file = self.dir / "plan.jsonl"
        self.plan_signature_file = self.dir / "plan_signature.txt"
        self.outcomes = self.dir / "outcomes"
        self.traces = self.outcomes / "traces"
        self.perrun = self.outcomes / "perrun"
        self.state = self.dir / "state"
        self.log = self.dir / "log"
        self.cells_json = self.dir / "cells"
        self.tables = self.dir / "tables"
        self.stop_file = self.state / "STOP"
        self.now_file = self.state / "NOW.txt"
        self.campaign_file = self.state / "campaign.json"
        self.openings_file = self.dir / "TEST_OPENINGS.txt"

    def prepare(self) -> None:
        for d in (self.dir, self.outcomes, self.traces, self.perrun, self.state,
                  self.log, self.cells_json, self.tables):
            d.mkdir(parents=True, exist_ok=True)


# ================================================================ basic reads

def take_wave(wave: Wave) -> None:
    """One scheduler per wave, and we check that the other one is really alive.

    WHY IT EXISTS: if `run` is launched twice on the same wave, TWO schedulers run. Each assigns its own slots cpu-01, cpu-02 and writes to the same outcomes/worker_cpu-01.jsonl: the rows interleave and the cells are done twice. In a one-week campaign a second terminal is enough, and the failure shows only afterwards, when rereading the ledger.

    An old lock of a dead scheduler does NOT block: the PID is checked on /proc/<pid>/cmdline, the same discipline used to kill. A lock that blocks forever after a crash is worse than the trouble it avoids.
    """
    f = wave.state / "SCHEDULER_ALIVE.json"
    if f.exists():
        try:
            d = json.loads(f.read_text())
        except Exception:
            d = {}
        pid = d.get("pid")
        if pid and _alive(pid) and wave.name in cmdline(int(pid)):
            raise SystemExit(
                f"[scheduler] another scheduler is already running on this wave:\n"
                f"  pid {pid}, started at "
                f"{time.strftime('%H:%M:%S', time.localtime(d.get('t_start', 0)))}\n"
                f"Two schedulers on the same wave redo the cells and interleave\n"
                f"the rows. Stop it with `auscult-scheduler stop --wave {wave.name}`, "
                f"or use another wave.")
        if pid:
            print(f"[scheduler] old lock of pid {pid}, which is gone: "
                  f"taking it over")
    f.write_text(json.dumps(dict(pid=os.getpid(), t_start=time.time(),
                                 wave=wave.name, argv=sys.argv[1:])))


def release_wave(wave: Wave) -> None:
    """Removes the lock, but only if it is ours."""
    f = wave.state / "SCHEDULER_ALIVE.json"
    try:
        if json.loads(f.read_text()).get("pid") == os.getpid():
            f.unlink()
    except Exception:
        pass


def read_plan(wave: Wave) -> list[dict]:
    """Reads plan.jsonl. An unreadable line is skipped and reported."""
    if not wave.plan_file.exists():
        raise SystemExit(f"plan missing: {wave.plan_file}\n"
                         f"generate it with `auscult-scheduler plan --wave {wave.name}` "
                         f"or write it by hand (fields in FIELDS_CELL).")
    cells, skipped = [], 0
    for n, line in enumerate(wave.plan_file.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            c = json.loads(line)
        except json.JSONDecodeError:
            skipped += 1
            continue
        if "signature" not in c:
            raise SystemExit(f"{wave.plan_file}:{n}: cell without signature")
        cells.append(normalize_cell(c))
    if skipped:
        print(f"[plan] {skipped} unreadable lines skipped", file=sys.stderr)
    if not cells:
        raise SystemExit("the plan contains no cell")
    return cells


def read_ledger(wave: Wave) -> list[dict]:
    """The ledger is the union of the workers' files.

    A truncated line is not a failure: if a process died halfway through writing, the last line of its file is invalid JSON. It is skipped, the count is written, and nobody gets upset. It is criterion 2 of this design.
    """
    rows, truncated = [], 0
    if not wave.outcomes.exists():
        return rows
    for f in sorted(wave.outcomes.glob("*.jsonl")):
        try:
            text = f.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                truncated += 1
    if truncated:
        print(f"[ledger] {truncated} truncated lines skipped", file=sys.stderr)
    return rows


def last_per_signature(rows: list[dict]) -> dict[str, dict]:
    """The last outcome of each signature, by end time."""
    out: dict[str, dict] = {}
    for r in rows:
        f = r.get("signature")
        if not f:
            continue
        prev = out.get(f)
        if prev is None or (r.get("t_end") or 0) >= (prev.get("t_end") or 0):
            out[f] = r
    return out


def plan_signature(cells: list[dict]) -> str:
    """Signature of the set of signatures. Used to refuse an inconsistent resume."""
    h = hashlib.sha256()
    for f in sorted(c["signature"] for c in cells):
        h.update(f.encode())
    return h.hexdigest()


# The source trees whose code moves a number: the folders of this package where the code of experiments/pipeline, experiments/agnostica, shared and packages/*/src of the frozen launch lives. The md5 values belong to this code, not to the frozen launch.
CODE_TREES = ("ros2_anomaly/pipeline", "ros2_anomaly/data", "ros2_anomaly/evaluation",
              "ros2_anomaly/stats", "ros2_anomaly/detectors")


def code_md5() -> tuple[str, int, str]:
    """md5 of the source tree, plus commit and number of dirty files.

    WHY THE COMMIT IS NOT ENOUGH, and it was checked: the repo was at 50a5229 with 40 dirty paths, among them train_all.py and vus_pr.py, i.e. the primary metric of the campaign was NOT the one of the commit. A row that declares the commit and is silent on the forty files is false.

    DECLARED FALLBACK: this should live in a protocol-level signature module, which does not exist yet. Until it does, it is done here, and when it exists this function must be replaced by that one, not duplicated.
    """
    sources = []
    for tree in CODE_TREES:
        base = REPO_ROOT / tree
        if base.exists():
            sources += sorted(p for p in base.rglob("*.py") if "__pycache__" not in p.parts)
    h = hashlib.md5()
    for p in sorted(sources):
        h.update(str(p.relative_to(REPO_ROOT)).encode())
        try:
            h.update(p.read_bytes())
        except OSError:
            h.update(b"<illeggibile>")
    commit, dirty = "unknown", -1
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
                                capture_output=True, text=True, timeout=30
                                ).stdout.strip()[:40] or "unknown"
        out = subprocess.run(["git", "status", "--porcelain"], cwd=REPO_ROOT,
                             capture_output=True, text=True, timeout=60).stdout
        dirty = len([x for x in out.splitlines() if x.strip()])
    except Exception:
        pass
    return h.hexdigest(), dirty, commit


# =========================================================== machine and resources

def load_average() -> float:
    try:
        return float(open("/proc/loadavg").read().split()[0])
    except Exception:
        return 0.0


def mem_available_gb() -> float:
    """MemAvailable, not 'free'.

    The 119 GB available include 66 GB of cache that the kernel must free first: looking at 'free' would give a margin that is not there.
    """
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1_048_576
    except Exception:
        pass
    return 999.0


def cmdline(pid: int) -> str:
    try:
        return open(f"/proc/{pid}/cmdline", "rb").read().decode("utf-8", "replace")
    except OSError:
        return ""


# ============================================================ the running cell

@dataclass
class RunningCell:
    cell: dict
    proc: subprocess.Popen
    slot: str
    lane: str
    tokens: int
    t_start: float
    expires_at: float
    offset: int                  # bytes of its slot's outcome file before the launch
    load_at_start: float
    log: Path
    heartbeat_path: Path
    sigterm_at: float | None = None
    death_reason: str | None = None
    # The reference used to measure whether the CPU IS GROWING ENOUGH. It is not the last value seen: the heartbeat is a daemon thread and consumes CPU by itself, measured 0.13 s in 45 s on a sleeping cell, i.e. 0.3 per cent. Comparing with the last value, that thread of CPU is enough to make a stuck cell look alive, and for this reason the RATE is what is looked at.
    extensions: int = 0
    last_cpu: float = -1.0
    cpu_grew_at: float = field(default_factory=time.time)

    def heartbeat(self) -> dict:
        try:
            return json.loads(self.heartbeat_path.read_text())
        except Exception:
            return {}


def combination_key(c: dict) -> str:
    """What counts as «the same thing» for the cap: model, protocol and threshold. The seed and the variant do NOT enter, because they are exactly the cells we want to alternate between."""
    return " ".join(str(c.get(k) or "-") for k in
                    ("model", "protocol", "threshold"))


# ================================================================== the executor

class Scheduler:
    """The dispatcher. One round every 0.25 s: collect, watch, admit, show."""

    def __init__(self, wave: Wave, cells: list[dict], a: argparse.Namespace,
                 code: tuple[str, int, str] = ("", -1, "")):
        self.wave = wave
        self.a = a
        self.code = code
        self.total_tokens = max(1, a.total_cpus - a.reserve)
        self.tpc = max(1, a.tokens_per_cell)
        self.combination_cap = int(getattr(a, "combination_cap", COMBINATION_CAP))
        self.max_cpu = a.cpu
        self.max_gpu = a.gpu
        self.used_tokens = 0
        self.running: dict[str, RunningCell] = {}      # slot -> RunningCell
        self.free = {"cpu": [f"cpu-{i:02d}" for i in range(1, a.cpu + 1)],
                     "gpu": [f"gpu-{i:02d}" for i in range(1, a.gpu + 1)]}
        # a lane without slots and a queue that needs it is an idle loop that nobody notices for six days: it is refused at once
        for lane, slots in ((c, len(s)) for c, s in self.free.items()):
            n = sum(1 for c2 in cells if c2.get("lane", "cpu") == lane)
            if n and not slots:
                raise SystemExit(f"{n} cells want the {lane} lane but "
                                 f"--{lane} is 0: they would never start.")
            unknown = {c2.get("lane", "cpu") for c2 in cells} - set(self.free)
            if unknown:
                raise SystemExit(f"unknown lanes in the plan: {sorted(unknown)}")
        self.queue = self._order(cells)
        self.done_now = 0
        self.scheduler_outcomes = wave.outcomes / "scheduler.jsonl"
        # THE PREREQUISITES ALREADY CONCLUDED IN A PREVIOUS RUN MUST BE SEEDED HERE. On resume the successful gate does not go back into the queue, so its signature would never pass through collect() and its dependants would stay not ready forever: the resume would stop saying "prerequisites never concluded" with the gate already done.
        self.verdicts: dict[str, dict] = {}         # gate signature -> row
        self.concluded: set[str] = set()            # signatures already concluded (ok or not)
        # The gates REJECTED by the downstream check (outcome trace_failed of worker 3). Their verdict is not recorded, because it comes from a reading the check refused, and the cells that depend on them do not start: they are written `blocked_from_gate` (see _block). They are also seeded from the ledger, or on resume those cells would start with the verdict missing.
        self.rejected_gates: set[str] = set()
        for r in read_ledger(wave):
            # Concluded is every row that is not necessarily redone: a closed list of concluded outcomes would leave out a new outcome of the worker (the internal condition not satisfied, the downstream check rejected).
            if r.get("outcome") not in (None, "interrupted", "killed_per_memory"):
                self.concluded.add(r.get("signature"))
            if r.get("outcome") == "ok" and r.get("cell_type") == "gate":
                self.verdicts[r["signature"]] = r.get("result") or {}
            if r.get("outcome") == "trace_failed" and r.get("cell_type") == "gate":
                self.rejected_gates.add(r.get("signature"))
        self.durations: list[float] = []
        self.brake = ""
        self.high_load = 0
        self.t_begin = time.time()
        self.last_done = ""
        self.last_failed = ""
        self.n_failed = 0
        self.n_expired = 0
        self.n_killed = 0
        # Counted apart from the failed ones: an interrupted cell is not a verdict on the data and the resume always redoes it, so calling it "failed" on the screen makes people look for a failure that is not there.
        self.n_interrupted = 0
        # The TERMINAL VERDICTS that are not ok, counted by outcome (trace_failed, internal_condition_not_satisfied, and those the worker will add), and the cells blocked by a rejected gate. Without them, a rejected cell would disappear from the screen and from the denominator.
        self.terminals: collections.Counter = collections.Counter()
        self.n_blocked = 0
        self.last_rejected = ""

    # ---------------------------------------------------------------- the queue

    def _order(self, cells: list[dict]) -> list[dict]:
        """The longest first, within each lane.

        Cells go from 0.64 s to 856 s, i.e. three orders of magnitude. With a FIFO queue the last one taken can be the longest and the machine stays idle behind it. Prerequisites still come first, because admission checks them separately.
        """
        # SERIAL CELLS GO AT THE END, and this is the point.
        # A cell dead for memory goes back into the queue marked serial (see collect), and the rule says that while a serial cell runs NOTHING else starts. If a serial cell sits at the head, it stops the whole campaign: measured, three kitnet_node cells kept the scheduler still with 16,877 cells ready and only one running, for minutes, with both GPUs at zero.
        # The «alone» rule is right, its POSITION is not: at the end they are redone when the machine has emptied, which is exactly what they ask for, without blocking the others.
        # CELLS NAMED BY PREFIX GO BEFORE EVERYTHING.
        # Measured: the order by decreasing cost sends the CHEAPEST cells to the end, and few shot costs 48-57 s against the 94 minutes of kitnet_node. The first M12 cell was at line 15,064 of the plan, behind almost 50,000 cells: its numbers would have arrived in days. The order by cost stays right as a general rule, but a way to say «these first» was needed, and this is it.
        first = tuple(self.a.first or ())

        def key(c):
            n = str(c.get("model") or "")
            urgent = 0 if (first and n.startswith(first)) else 1
            return (urgent, bool(c.get("serial")),
                    -float(c.get("estimated_cost_s") or 0.0))
        return sorted(cells, key=key)

    def _ready(self, c: dict) -> bool:
        """A cell is ready if all its prerequisites are CONCLUDED.

        Concluded, not successful: if the gate fails its dependants start anyway, with leak_of_protocol=not_evaluable. A broken gate must not stop the campaign, it must mark it.
        """
        return all(d in self.concluded for d in (c.get("depends_from") or []))

    # ----------------------------------------------------------- admission

    def _admission_block(self, c: dict) -> str:
        if self.wave.stop_file.exists():
            return "stop requested"
        if self.brake:
            return self.brake
        lane = c.get("lane", "cpu")
        if lane not in self.free:
            return f"unknown lane {lane!r}"
        if not self.free[lane]:
            return "lane full"
        # TOKENS COUNT ONLY FOR THE CPU LANE.
        # Tokens exist so that cores are not contended. A GPU cell waits for the GPU and uses little CPU, so its limit is the number of slots in the GPU lane (--gpu), not the core budget.
        # Measured twice with a single budget: 24 kitnet_node cells at 5 tokens took all 120 tokens and the 11,532 GPU cells in the queue stayed still with six free lanes and two GPUs at 0%. The defect is the shared budget, not the cost.
        cost = 0 if lane == "gpu" else tokens_of(c, self.tpc)
        if self.used_tokens + cost > self.total_tokens:
            return (f"tokens exhausted: this cell costs {cost} and "
                    f"{self.total_tokens - self.used_tokens} are left")
        # THE CAP PER COMBINATION.
        # Measured: all 24 CPU lanes were on the same cell, `corr C2 P3 kitnet_node per_run_quantile`, with a median of 68 minutes, and the other 26,135 cells did not move. It is not chance: _order puts the most expensive first, and the most expensive are all of the same combination. The cap removes nothing from the plan, it only changes HOW MANY start together.
        if self.combination_cap > 0 and lane == "cpu":
            k = combination_key(c)
            n = sum(1 for x in self.running.values()
                    if x.cell.get("lane", "cpu") == "cpu"
                    and combination_key(x.cell) == k)
            if n >= self.combination_cap:
                return (f"already {n} cells of {k} running, cap "
                        f"{self.combination_cap}")
        if c.get("serial") and self.running:
            return "serial cell, waiting for the machine to be empty"
        if any(x.cell.get("serial") for x in self.running.values()):
            return "a serial cell is running alone"
        return ""

    # -------------------------------------------------------------- the launch

    def launch(self, c: dict) -> None:
        lane = c.get("lane", "cpu")
        slot = self.free[lane].pop(0)
        signature = c["signature"]

        # the gate verdict travels IN the row, not in a separate file: a P1 number read without that flag next to it is a number someone will quote
        fields = dict(c.get("fields") or {})
        for d in (c.get("depends_from") or []):
            v = self.verdicts.get(d)
            fields["leak_of_protocol"] = (v or {}).get("verdict", "not_evaluable")
        # the scheduler sets the three code fields if the plan does not have them already: the AVVISO says that a number without the six fields must be MARKED as not reproducible, and nobody remembers to mark it by hand
        md5, dirty, commit = self.code
        fields.setdefault("code_md5", md5)
        fields.setdefault("dirty_code", dirty)
        fields.setdefault("commit", commit)
        fields.setdefault("scheduler_version", SCHEDULER_VERSION)
        c = dict(c, fields=fields)

        cost = float(c.get("estimated_cost_s") or 0.0)
        # THE FLOOR OF THE CAP IS 1800 s, NOT 300, AND IT COMES FROM A MEASUREMENT.
        # In the test with two models, 13 cells out of 39 expired at 300 s: `name_free_mahalanobis` has a MEASURED median of 520 s and a maximum of 941 s among the successful cells, `name_free_null` 340 and 794, and `leak_gate` reaches 633 s. The cost estimated in the catalogue for a name-free cell was 2.97 s, i.e. wrong by a hundred times, and the cap derived from that cost killed a third of the arm.
        # 1800 covers the measured maximum with margin; a cell that GETS STUCK is recognised by the heartbeat, not by the cap, and the heartbeat is there.
        # THE FLOOR OF THE CAP GOES UP TO 7200 s, AND IT COMES FROM A MEASUREMENT.
        # With 38 cells on 32 cores, a cell lasted about 27 minutes against a cap of 30: 333 cells were killed while they were working, i.e. half an hour of computation thrown away each. The cap is there to recognise a STUCK cell, not a slow one, and a stuck one is recognised by the heartbeat, which is there. Two hours is generous for any measured cell (maximum 856 s on an idle machine) and lets only what is really still die.
        tmax = float(c.get("max_time_s") or max(7200.0, 6.0 * cost))
        # the factor 6 is measured, not chosen: the measured contention brought the same fit from 143.2 to 855.5 s, i.e. 5.98x. A timeout at 2x would have killed healthy cells.
        c["max_time_s"] = tmax
        c["load_at_start"] = round(load_average(), 2)
        c["device"] = "cuda" if lane == "gpu" else "cpu"

        # the per-run detail is not lost to a missing key: if the plan did not say where to write it, the scheduler decides. The ledger keeps ONE row per cell, and the 57 per-run rows go in the CSV.
        ch = dict(c.get("call") or {})
        if c.get("arm") == "broken_correlation" and not ch.get("perrun_csv"):
            ch["perrun_csv"] = str(self.wave.perrun / f"{signature}.csv")
            c["call"] = ch

        cell_f = self.wave.cells_json / f"{signature}.json"
        cell_f.write_text(json.dumps(c, ensure_ascii=False))
        outcomes_f = self.wave.outcomes / f"worker_{slot}.jsonl"
        outcomes_f.touch()
        offset = outcomes_f.stat().st_size
        heartbeat_f = self.wave.state / f"worker_{slot}.json"
        log_f = self.wave.log / f"{signature}.log"

        env = dict(os.environ)
        # TOKENS ARE IMPOSED, NOT HOPED FOR. Without this numpy with OpenBLAS opens one thread per core in EVERY process, which is the direct route to a load of 138 on 32.
        for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                  "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            env[v] = str(self.tpc)
        # the GPU only to whoever asks for it: whoever is in the cpu lane does not see it
        # TWO GPUS: the cell goes on the GPU of its slot, in turn. With one GPU this stays "0" and nothing changes; with two, even slots go on 0 and odd slots on 1, so the work is split without anyone having to say it cell by cell. The number of GPUs is asked to nvidia-smi once and kept.
        if lane == "gpu":
            n = gpu_count()
            # `slot` is a string, "gpu-01", not a number: its number is extracted. With slot % n Python did string formatting and raised TypeError at the first GPU launch.
            try:
                i_slot = int(str(slot).rsplit("-", 1)[-1])
            except ValueError:
                i_slot = 0
            env["CUDA_VISIBLE_DEVICES"] = str(i_slot % n) if n > 1 else "0"
            # GPU 0 stays free for other work, the meter wave goes entirely on GPU 1 (SCHEDULER_FIXED_CARD=1, with SCHEDULER_CARDS=1)
            if os.environ.get("SCHEDULER_FIXED_CARD"):
                env["CUDA_VISIBLE_DEVICES"] = os.environ["SCHEDULER_FIXED_CARD"]
        else:
            env["CUDA_VISIBLE_DEVICES"] = ""
        env["PYTHONUNBUFFERED"] = "1"

        arguments = [str(PYTHON), "-u", "-m", WORKER_MODULE,
                     "--cell", str(cell_f), "--outcomes", str(outcomes_f),
                     "--heartbeat", str(heartbeat_f), "--tokens", str(self.tpc),
                     "--signature", signature]
        if self.a.dry:
            arguments.append("--dry")

        log = open(log_f, "w")
        proc = subprocess.Popen(
            arguments, cwd=str(REPO_ROOT), env=env, stdout=log, stderr=subprocess.STDOUT,
            # the child leads its own group: at the deadline the GROUP is killed, because in this project a child has already been seen surviving SIGTERM, and torch opens children for loading
            start_new_session=True)
        log.close()

        # THE SAME NUMBER THAT IS GIVEN BACK IS ADDED, or the count drifts.
        # Measured: adding self.tpc (1) here and subtracting x.tokens (5 for kitnet_node) at the give-back takes the counter to -7565 out of 30 after a few cells, and admission then limits nothing: only the lanes protect the machine, not the tokens.
        self.used_tokens += (0 if lane == "gpu" else tokens_of(c, self.tpc))
        self.running[slot] = RunningCell(
            cell=c, proc=proc, slot=slot, lane=lane,
            tokens=(0 if lane == "gpu" else tokens_of(c, self.tpc)),
            t_start=time.time(), expires_at=time.time() + tmax, offset=offset,
            load_at_start=c["load_at_start"], log=log_f, heartbeat_path=heartbeat_f)

    # -------------------------------------------------------------- the kill

    def on_sigterm(self, *_) -> None:
        """The workers live in their own sessions (start_new_session): a SIGTERM to the scheduler's group (the stop of the launch, the run step of the launch plan) does not reach them, and they would stay behind as orphans on CPU and GPU, writing into the wave even after the resume. Here the signal is passed on to their groups, 5 s, then SIGKILL to whatever is left; the scheduler exits without writing rows: those cells stay to be done and the resume redoes them."""
        groups = []
        for x in list(self.running.values()):
            try:
                groups.append(os.getpgid(x.proc.pid))
                os.killpg(groups[-1], signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
        deadline = time.time() + 5
        while time.time() < deadline and any(x.proc.poll() is None for x in self.running.values()):
            time.sleep(0.2)
        for g in groups:
            try:
                os.killpg(g, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        os._exit(143)

    def kill(self, x: RunningCell, reason: str) -> None:
        """SIGTERM to the group, 30 s, then SIGKILL. Never pkill -f.

        A pkill -f also kills the shell that has that string in its own command line. Here processes are killed by PID, and FIRST we check that /proc/<pid>/cmdline contains the signature of this cell: if it does not, the PID has been recycled, it is not killed and this is written.
        """
        pid = x.proc.pid
        if x.cell["signature"] not in cmdline(pid):
            print(f"[kill] pid {pid} no longer carries the signature "
                  f"{x.cell['signature'][:12]}: recycled, NOT killing it", file=sys.stderr)
            x.death_reason = x.death_reason or reason
            return
        x.death_reason = reason
        try:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            return
        x.sigterm_at = time.time()

    def _force(self, x: RunningCell) -> None:
        try:
            os.killpg(os.getpgid(x.proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass

    # --------------------------------------------------------------- collection

    def _scheduler_row(self, c: dict, outcome: str, x: RunningCell, extra: dict) -> None:
        """The row only the parent can write.

        The worker writes the rows it sees finish. Expired, dead for memory or dead without writing anything, the worker cannot write them: the scheduler writes them, in a file of its own.
        """
        log_tail = ""
        try:
            log_tail = "\n".join(x.log.read_text(errors="replace").splitlines()[-40:])
        except OSError:
            pass
        r = dict(c.get("fields") or {})
        r.update(signature=c["signature"], label=c.get("label", c["signature"][:12]),
                 arm=c.get("arm"), cell_type=c.get("cell_type"),
                 lane=x.lane, tokens=x.tokens, device=c.get("device"),
                 load_at_start=x.load_at_start, estimated_cost_s=c.get("estimated_cost_s"),
                 max_time_s=c.get("max_time_s"), outcome=outcome,
                 t_start=x.t_start, t_end=time.time(),
                 duration_s=round(time.time() - x.t_start, 3),
                 scheduler_version=SCHEDULER_VERSION, written_from="scheduler",
                 tail_log=log_tail)
        r.update(extra)
        with open(self.scheduler_outcomes, "a", encoding="utf-8") as f:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def _block(self, c: dict, gate: str) -> None:
        """A cell whose gate was rejected.

        A FAILED gate lets the dependants start with leak_of_protocol=not_evaluable, and that is the standing rule: a broken gate marks the campaign, it does not stop it. A gate REJECTED by the downstream check is something else: it read runs it should not have (test, sealed, reserved) or did not say what it read, and its verdict does not exist. The cells that depend on it are written here as `blocked_from_gate`, one row per signature (subcells included), and they are concluded: `to_redo` treats them as terminal. To redo them, the gate is redone in a new wave, after understanding why.
        """
        now = time.time()
        subs = c.get("subcells") or [None]
        with open(self.scheduler_outcomes, "a", encoding="utf-8") as f:
            for s in subs:
                r = dict(c.get("fields") or {})
                if s:
                    r.update(s.get("fields") or {})
                signature = (s or c)["signature"]
                r.update(signature=signature, label=(s or c).get("label", signature[:12]),
                         arm=c.get("arm"), cell_type=c.get("cell_type"),
                         outcome="blocked_from_gate", failed_gate=gate,
                         error=(f"the gate {gate[:16]} was rejected by the "
                                 "downstream check: its verdict does not hold and the "
                                 "cell does not start"),
                         t_start=now, t_end=now, duration_s=0.0,
                         written_from="scheduler", scheduler_version=SCHEDULER_VERSION)
                f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
                self.concluded.add(signature)
                self.n_blocked += 1
            f.flush()
            os.fsync(f.fileno())
        self.concluded.add(c["signature"])

    def _is_working(self, x) -> bool:
        """True if the CPU of the cell grew recently. Uses the same counter as watch(), already measured and already tested: a stuck cell has a flat CPU, a slow one does not."""
        b = x.heartbeat()
        cpu = b.get("cpu_s", -1.0)
        if cpu < 0:
            return False
        now = time.time()
        if x.last_cpu < 0:
            x.last_cpu, x.cpu_grew_at = cpu, now
            return True
        if cpu - x.last_cpu > ALIVE_CPU_RATE * max(0.001, now - x.cpu_grew_at):
            x.last_cpu, x.cpu_grew_at = cpu, now
            return True
        return (now - x.cpu_grew_at) <= STILL_CPU_WINDOW_S

    def collect(self) -> None:
        for slot in list(self.running):
            x = self.running[slot]
            code = x.proc.poll()

            if code is None:
                # still alive: deadline, memory of the cell, SIGKILL grace
                if x.sigterm_at and time.time() - x.sigterm_at > SIGKILL_GRACE_S:
                    self._force(x)
                elif not x.sigterm_at:
                    if time.time() > x.expires_at:
                        # THE DEADLINE DOES NOT KILL A CELL THAT WORKS.
                        # The rule: if they die because time runs out, do not launch them together. Measured: of 179 expiries of kitnet_node P3, 157 died at the 30 min cap while the work needed 94, and the processes were at 95% CPU. The cap is there to recognise a STILL cell, and a still one is recognised by the CPU rate, which the scheduler already measures in watch(). So: if the CPU moves forward, the deadline MOVES instead of killing, and how many times is written, because an infinite silent extension is worse than a declared death.
                        if (self._is_working(x)
                                and time.time() - x.t_start < EXTENSION_CAP_S):
                            x.extensions += 1
                            x.expires_at = time.time() + EXTENSION_S
                            if x.extensions in (1, 5, 20, 50):
                                print(f"[scheduler] {x.cell.get('label','')}: "
                                      f"extension {x.extensions}, the CPU moves forward",
                                      flush=True)
                        else:
                            if self._is_working(x):
                                print(f"[scheduler] {x.cell.get('label','')}: "
                                      f"stopped after {EXTENSION_CAP_S/3600:.0f}h, "
                                      "it was still working but the cost is "
                                      "out of proportion", flush=True)
                            self.kill(x, "expired")
                    else:
                        b = x.heartbeat()
                        if b.get("rss_mb", 0) / 1000.0 > self.a.rss_max_gb:
                            self.kill(x, "killed_per_memory")
                continue

            # finished: read what the worker wrote after the launch
            outcomes_f = self.wave.outcomes / f"worker_{slot}.jsonl"
            new_rows = []
            try:
                with open(outcomes_f, "r", encoding="utf-8", errors="replace") as f:
                    f.seek(x.offset)
                    for line in f.read().splitlines():
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            new_rows.append(json.loads(line))
                        except json.JSONDecodeError:
                            pass        # truncated line: skipped, it is not a failure
            except OSError:
                pass

            expected = {s["signature"] for s in (x.cell.get("subcells") or [])} or {x.cell["signature"]}
            written = {r.get("signature") for r in new_rows}
            missing = expected - written

            if missing:
                # the worker did not write everything: the scheduler writes the row
                reason = x.death_reason
                if reason is None:
                    # A SIGNAL THE SCHEDULER DID NOT ASK FOR IS AN INTERRUPTION, NOT A FAILURE. `stop --immediately` sends SIGTERM to the worker's group from outside: the worker dies without writing and here death_reason is empty. Counting it as 'failed' is not a matter of words: 'interrupted' is always redone, 'failed' twice with the same trace gets PARKED, and the trace here is always the same string, so two --immediately stops in a row would park the whole flight.
                    # A cell that said nothing about the data is redone.
                    #
                    # ONLY THE SIGNALS SOMEONE SENDS, not all negative codes. SIGTERM and SIGINT come from `stop --immediately` or from a Ctrl-C, SIGKILL from the kernel that ran out of memory: none of the three says anything about the data. A SIGSEGV or a SIGABRT instead are a code failure, they are deterministic, and marking them 'interrupted' would retry them on every resume forever: those stay 'failed', where parking after two identical traces is exactly the right cure.
                    from_outside = {-signal.SIGTERM, -signal.SIGINT, -signal.SIGKILL}
                    reason = "interrupted" if code in from_outside else "failed"
                # The error texts are written into the ledger and hashed into trace_hash (two identical traces park a cell): they stay as they were.
                error = {"expired": f"TimeoutError: oltre {x.cell['max_time_s']:.0f} s",
                         "killed_per_memory": "MemoryError: RSS oltre il massimo",
                         "interrupted": f"Interrotta da fuori: segnale {abs(code or 0)}",
                         }.get(reason, f"ProcessoMorto: codice {code}")
                for f_missing in sorted(missing):
                    sub = next((s for s in (x.cell.get("subcells") or [])
                                if s["signature"] == f_missing), None)
                    c2 = dict(x.cell, signature=f_missing)
                    if sub:
                        c2["label"] = sub.get("label", f_missing[:12])
                        c2["fields"] = {**(x.cell.get("fields") or {}),
                                       **(sub.get("fields") or {})}
                    self._scheduler_row(c2, reason, x, {"error": error,
                                                        "trace_hash": hashlib.sha256(
                                                            error.encode()).hexdigest()[:16]})
                if reason == "expired":
                    self.n_expired += len(missing)
                elif reason == "killed_per_memory":
                    self.n_killed += len(missing)
                elif reason == "interrupted":
                    self.n_interrupted += len(missing)
                else:
                    self.n_failed += len(missing)
                self.last_failed = f"{x.cell.get('label','')} {error[:40]}"

            for r in new_rows:
                self.concluded.add(r.get("signature"))
                if r.get("outcome") in ("ok", "dry"):
                    self.done_now += 1
                    # dry cells do NOT enter the median: they did nothing, and an estimate that counted them would be false
                    if r.get("outcome") == "ok":
                        self.durations.append(float(r.get("duration_s") or 0.0))
                    self.last_done = (f"{r.get('label','')} "
                                      f"{float(r.get('duration_s') or 0):.1f}s "
                                      f"{r.get('outcome')}")
                    if x.cell.get("cell_type") == "gate":
                        self.verdicts[r["signature"]] = r.get("result") or {}
                elif r.get("outcome") not in OUTCOMES_TO_REDO:
                    # A terminal verdict that is not ok. It is counted by outcome and shown in NOW.txt. A rejected GATE does not record its verdict: its reading was refused, and the dependants are blocked at the next admission round (run, _block).
                    self.terminals[str(r.get("outcome"))] += 1
                    if r.get("outcome") == "trace_failed":
                        self.last_rejected = (f"{r.get('label','')} "
                                              f"{str(r.get('error') or r.get('downstream_check') or '')[:40]}")
                        if x.cell.get("cell_type") == "gate":
                            self.rejected_gates.add(r.get("signature"))
                elif r.get("outcome") == "failed":
                    self.n_failed += 1
                    self.last_failed = f"{r.get('label','')} {str(r.get('error'))[:40]}"
                    # the whole trace is in the cell's log: it is copied where people look for it
                    try:
                        shutil.copyfile(x.log, self.wave.traces / f"{r['signature']}.txt")
                    except OSError:
                        pass
            self.concluded |= expected

            self.used_tokens -= x.tokens
            self.free[x.lane].append(slot)
            self.free[x.lane].sort()
            del self.running[slot]

    # ------------------------------------------------------------ watching

    def watch(self) -> None:
        """Two brakes, and they NEVER kill a healthy cell: they stop giving out new ones.

        The load threshold is relative to the tokens granted and not absolute at 32, because the brake must notice FOREIGN load: the measured overload came not from the scheduler but from the other processes the scheduler did not see.
        """
        mem = mem_available_gb()
        load = load_average()
        # the threshold is on the GRANTED budget, not on the tokens in use now. On the tokens in use the brake would bite its own tail: with a single cell in flight the threshold would be 2.3 and the background load of the machine would exceed it, blocking admission forever.
        if load > LOAD_MARGIN * self.total_tokens:
            self.high_load += 1
        else:
            self.high_load = 0

        if mem < MEM_KILL_GB:
            # the BIGGEST is killed, not the most recent: the most recent can be a 0.6 s cell, the biggest is the one about to make all the others die
            alive = [x for x in self.running.values() if not x.sigterm_at]
            if alive:
                worst = max(alive, key=lambda x: x.heartbeat().get("rss_mb", 0.0))
                self.kill(worst, "killed_per_memory")
            self.brake = f"memory below {MEM_KILL_GB:.0f} GB"
        elif mem < MEM_BRAKE_GB:
            self.brake = f"memory {mem:.0f} GB below the brake"
        elif self.high_load >= LOAD_SAMPLES:
            self.brake = f"load {load:.0f} above the granted tokens"
        else:
            self.brake = ""

    # ----------------------------------------------------------------- the view

    def screen(self) -> str:
        width = 80
        rule = "-" * width
        elapsed = time.time() - self.t_begin
        to_do = len(self.queue)
        # CELLS KILLED FOR MEMORY ENTER THE COUNT. Without n_killed in the total and in a column, a cell dead for memory disappears from the screen and the denominator is smaller than the number of rows written. Measured in the acceptance test: eight ok, three failed, one expired and one killed make "8 / 12" with thirteen rows on disk.
        # The total also includes the terminal verdicts that are not ok and the cells blocked by a rejected gate, or the denominator lies.
        n_terminals = sum(self.terminals.values())
        tot = (self.done_now + self.n_failed + self.n_expired + self.n_killed
               + self.n_interrupted + n_terminals + self.n_blocked
               + to_do + len(self.running))
        # The state words of the screen, as NOW.txt shows them.
        state = "in progress" if not self.wave.stop_file.exists() else "STOP REQUESTED"
        others = n_terminals - self.terminals.get("trace_failed", 0)
        r = [rule,
             f"WAVE {self.wave.name[:20]:<20} {time.strftime('%H:%M:%S')}"
             f"      elapsed {duration(elapsed):<10} [{state}]",
             f"cells   {self.done_now} / {tot} done   {self.n_failed} failed   "
             f"{self.n_expired} expired   {self.n_killed} killed   "
             f"{self.n_interrupted} interrupted   {len(self.running)} running",
             f"verdicts  {self.terminals.get('trace_failed', 0)} rejected by the "
             f"downstream check   {others} other terminal   "
             f"{self.n_blocked} blocked by a rejected gate",
             f"lanes   cpu {self.max_cpu - len(self.free['cpu'])}/{self.max_cpu} "
             f"tokens {self.used_tokens}/{self.total_tokens}     "
             f"gpu {self.max_gpu - len(self.free['gpu'])}/{self.max_gpu}"
             f"        load {load_average():.1f}   mem {mem_available_gb():.0f} GB",
             rule,
             " # worker      cell                                      for     state"]
        for i, slot in enumerate(sorted(self.running), 1):
            x = self.running[slot]
            st, sign = self.judge(x)
            name = x.cell.get("label", x.cell["signature"][:12])
            name = (name[:39] + "…") if len(name) > 40 else name
            r.append(f"{i:2d} {slot:<11} {name:<40}  {duration(time.time()-x.t_start):<7} "
                     f"{st}{(' ' + sign) if sign else ''}")
        r.append(rule)
        r.append(f"last done       {self.last_done[:62]}")
        r.append(f"last failed     {self.last_failed[:62]}")
        if self.last_rejected:
            r.append(f"last rejected   {self.last_rejected[:62]}")
        if len(self.durations) >= 5:
            med = sorted(self.durations)[len(self.durations) // 2]
            left = med * to_do / max(1, self.max_cpu + self.max_gpu)
            r.append(f"left            {to_do} cells   estimate {duration(left)}  "
                     f"(measured median {med:.1f} s/cell)")
        else:
            # an estimate from one sample is not an estimate, and it is the kind of number that ends up in a speech
            r.append(f"left            {to_do} cells   estimate: not computable yet "
                     f"({len(self.durations)} finished)")
        if self.brake:
            r.append(f"BRAKE           {self.brake[:62]}")
        r.append(rule)
        return "\n".join(x[:width] for x in r) + "\n"

    def judge(self, x: RunningCell) -> tuple[str, str]:
        """running / SLOW / BLOCKED? (stuck?), and on which evidence. These words, KILLED and the evidence words (cpu=, cpu+, silent, over the estimate) are the ones the screen and NOW.txt show.

        A cell under 6x contention is slow but healthy, and killing it throws away good work. A cell with a flat CPU for two minutes will never end. Showing them the same way forces guessing.

        THE FLAT CPU RULES ON ITS OWN, whether the heartbeat is fresh or not, with the measurement next to it. Inside the branch 'heartbeat older than 30 s' BLOCKED? would never show while the process is alive: the heartbeat is written by a daemon thread every 5 s, and that thread runs even when the cell computes nothing. MEASURED on the test cell that sleeps with the CPU still: at 55 s and at 75 s the heartbeat has a fresh t_heartbeat and cpu_s nailed at 1.02, so under that branch the screen would say 'running', and the only case the column exists for would be the only one it cannot see.

        BLOCKED? STAYS A QUESTION AND NOT A VERDICT. A cell waiting for the disk has a flat CPU and is not stuck: that is why the scheduler kills nothing on this label, and kills only on deadline and memory. An old heartbeat is still shown separately, because it means the process no longer writes and that is not the same thing.
        """
        now = time.time()
        b = x.heartbeat()
        silent_for = now - (b.get("t_heartbeat") or x.t_start)
        cpu = b.get("cpu_s", -1.0)
        if x.last_cpu < 0 and cpu >= 0:
            x.last_cpu, x.cpu_grew_at = cpu, now
        # the reference moves only when the CPU grew ENOUGH: at least ALIVE_CPU_RATE seconds of CPU per second of wall clock
        elif cpu - x.last_cpu > ALIVE_CPU_RATE * max(0.001, now - x.cpu_grew_at):
            x.last_cpu, x.cpu_grew_at = cpu, now
        cpu_slow_for = now - x.cpu_grew_at
        elapsed = now - x.t_start
        if x.sigterm_at:
            return "KILLED", ""
        # the CPU that has not moved for half a minute: it is the case the orchestration docs describe as "it will not end by itself" (silent: the heartbeat is silent too)
        if x.last_cpu >= 0 and cpu_slow_for > STILL_CPU_WINDOW_S:
            return "BLOCKED?", ("cpu= silent" if silent_for > 30 else "cpu=")
        if silent_for > 30:
            # the heartbeat no longer arrives but the CPU goes up: it is computing
            return "SLOW", "cpu+ silent"
        if elapsed > 1.5 * float(x.cell.get("estimated_cost_s") or 1e9):
            return "SLOW", "over the estimate"
        return "running", ""

    def write_state(self) -> None:
        txt = self.screen()
        tmp = self.wave.now_file.with_suffix(".tmp")
        tmp.write_text(txt)
        os.replace(tmp, self.wave.now_file)
        d = dict(wave=self.wave.name, t=time.time(), done=self.done_now,
                 failed=self.n_failed, expired=self.n_expired,
                 killed=self.n_killed, interrupted=self.n_interrupted,
                 rejected=self.terminals.get("trace_failed", 0),
                 terminals=dict(self.terminals), blocked=self.n_blocked,
                 rejected_gates=sorted(self.rejected_gates),
                 in_progress=len(self.running),
                 queued=len(self.queue), brake=self.brake,
                 load=load_average(), mem_gb=mem_available_gb(),
                 used_tokens=self.used_tokens, total_tokens=self.total_tokens)
        tmp = self.wave.campaign_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, indent=1))
        os.replace(tmp, self.wave.campaign_file)

    # ------------------------------------------------------------- the loop

    def run(self) -> int:
        t_watch = t_view = 0.0
        interrupted = False
        try:
            while self.queue or self.running:
                self.collect()
                now = time.time()
                if now - t_watch > WATCH_EVERY_S:
                    self.watch()
                    t_watch = now
                if not self.wave.stop_file.exists():
                    remaining = []
                    for c in self.queue:
                        # It depends on a rejected gate, so it does not start and does not stay waiting
                        rejected = next((d for d in (c.get("depends_from") or [])
                                         if d in self.rejected_gates), None)
                        if rejected:
                            self._block(c, rejected)
                            continue
                        if not self._ready(c):
                            remaining.append(c)
                            continue
                        why = self._admission_block(c)
                        if why:
                            remaining.append(c)
                            continue
                        self.launch(c)
                    self.queue = remaining
                if now - t_view > VIEW_EVERY_S:
                    self.write_state()
                    t_view = now
                if self.queue and not self.running and self.wave.stop_file.exists():
                    break           # stop requested and nothing more in flight
                if self.queue and not self.running and not self.brake:
                    # nothing runs and nothing can start: the prerequisites will never arrive by themselves, better to say so than to loop idle
                    if all(not self._ready(c) for c in self.queue):
                        print("[scheduler] " + str(len(self.queue)) +
                              " cells with prerequisites never concluded: stopping",
                              file=sys.stderr)
                        break
                time.sleep(0.25)
        except KeyboardInterrupt:
            # Ctrl-C behaves like `stop`: no cell left halfway
            interrupted = True
            self.wave.stop_file.write_text(f"ctrl-c {time.strftime('%F %T')}\n")
            print("\n[scheduler] stop requested, waiting for the running cells "
                  "(Ctrl-C again to kill)", file=sys.stderr)
            try:
                while self.running:
                    self.collect()
                    self.write_state()
                    time.sleep(0.5)
            except KeyboardInterrupt:
                for x in list(self.running.values()):
                    self.kill(x, "interrupted")
                t0 = time.time()
                while self.running and time.time() - t0 < SIGKILL_GRACE_S + 5:
                    self.collect()
                    time.sleep(0.5)
        self.write_state()
        release_wave(self.wave)
        print(self.screen())
        if interrupted or self.wave.stop_file.exists():
            print(f"[scheduler] stopped. Resume with: "
                  f"auscult-scheduler riprendi --wave {self.wave.name}")
            try:
                self.wave.stop_file.unlink()
            except OSError:
                pass
        # A failed cell is NOT an error of the scheduler: the exit code is zero even with broken cells, because the requested behaviour is to always carry on, and a non-zero code would make a calling script believe that the campaign did not run.
        return 0


def duration(s: float) -> str:
    s = max(0.0, float(s))
    if s < 60:
        return f"{s:.0f}s"
    if s < 3600:
        return f"{int(s//60)}m{int(s%60):02d}s"
    return f"{int(s//3600)}h {int((s%3600)//60):02d}m"


# ================================================================== the resume

# The vocabulary of failures, i.e. the outcomes that say nothing about the data. None is the cell never run.
OUTCOMES_TO_REDO = ("failed", "parked", "expired", "killed_per_memory",
                    "interrupted", None)


def to_redo(cells: list[dict], ledger: list[dict], a: argparse.Namespace
            ) -> tuple[list[dict], dict[str, int]]:
    """Which cells the scheduler must (re)do, and the count of why.

    The table is the one of section 6.5 of the scheduler design, and the differences are deliberate: interrotta and killed_per_memory are ALWAYS redone because they are not a verdict on the data; parcheggiata is not, because a cell that fails deterministically and is retried at every resume eats the campaign.
    """
    per_signature: dict[str, list[dict]] = {}
    for r in ledger:
        per_signature.setdefault(r.get("signature"), []).append(r)
    last = last_per_signature(ledger)

    out, count = [], {}
    def mark(k):
        count[k] = count.get(k, 0) + 1

    for c in cells:
        # a supercell is done only if ALL its subcells are ok
        signatures = [s["signature"] for s in (c.get("subcells") or [])] or [c["signature"]]
        outcomes = [(last.get(f) or {}).get("outcome") for f in signatures]
        if all(e == "ok" for e in outcomes):
            mark("already done")
            continue
        if all(e == "dry" for e in outcomes):
            mark("already done (dry)")
            continue
        # A VERDICT ON THE DATA IS TERMINAL. Only the outcomes of the failure vocabulary (OUTCOMES_TO_REDO) and the cells never run are redone; everything else is a verdict written by the worker, and redoing it gives the same verdict. With the failures list alone the rest would fall into «never run»: the 513 internal_condition_not_satisfied of a wave would be redone at every resume, and so would every new outcome of the downstream check.
        # Terminal under this rule, among others: trace_failed (the downstream check of worker 3, also on a subcell still due of a supercell: it is not requeued below) and blocked_from_gate (Scheduler._block).
        if all(e not in OUTCOMES_TO_REDO for e in outcomes):
            mark("concluded with a terminal verdict")
            continue

        # INSIDE A SUPERCELL the judgments already successful are not redone: the supercell is requeued with only the subcells still due.
        # The score is redone (it is 143 s, an object of unknown weight is not cached) but rewriting an ok row would duplicate it in the ledger, and two rows with the same signature break every aggregation.
        if c.get("subcells"):
            two = [s for s in c["subcells"]
                   if (last.get(s["signature"]) or {}).get("outcome") in OUTCOMES_TO_REDO]
            if not two:
                # all concluded, perhaps mixing ok and dry: requeuing it without subcells would make the scheduler wait for a row the worker never writes
                mark("already done (ok and dry mixed)")
                continue
            c = dict(c, subcells=two)
            signatures = [s["signature"] for s in two]
            outcomes = [(last.get(f) or {}).get("outcome") for f in signatures]

        # the worst among the outcomes still due rules
        order = ["failed", "parked", "expired", "killed_per_memory",
                 "interrupted", None]
        worst = next((e for e in order if e in outcomes), None)

        if worst is None:
            mark("never run")
            out.append(c)
            continue
        if worst in ("interrupted",):
            mark("interrupted, always redone")
            out.append(c)
            continue
        if worst == "killed_per_memory":
            mark("dead for memory, in the serial queue")
            out.append(dict(c, serial=True))
            continue
        if worst == "expired":
            if a.redo_expired:
                mark("expired, redone on request")
                out.append(c)
            else:
                mark("expired, NOT redone (needs --redo-expired)")
            continue
        if worst == "parked":
            if a.redo_failed:
                mark("parked, redone on request")
                out.append(c)
            else:
                mark("parked, NOT redone (needs --failed-redo)")
            continue
        # failed: retried up to --retry, but two defeats with the SAME trace park it. Two different failures are not a repetition.
        traces = [r.get("trace_hash") for f in signatures for r in per_signature.get(f, [])
                  if r.get("outcome") == "failed" and r.get("trace_hash")]
        equal = max((traces.count(t) for t in set(traces)), default=0)
        if equal >= 2 and not a.redo_failed:
            mark("failed twice the same way: parked")
            continue
        n_attempts = len([r for f in signatures for r in per_signature.get(f, [])
                          if r.get("outcome") == "failed"])
        if n_attempts > a.retries and not a.redo_failed:
            mark(f"failed beyond --retry {a.retries}")
            continue
        mark("failed, retried")
        out.append(c)
    return out, count


# ================================================================ subcommands

def _common(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--wave", dest="wave", required=True, help="name of the wave, required")


def cmd_run(a: argparse.Namespace) -> int:
    wave = Wave(a.wave)
    wave.prepare()
    take_wave(wave)
    cells = read_plan(wave)

    # the plan must not change under a resume
    fp = plan_signature(cells)
    if wave.plan_signature_file.exists():
        old = wave.plan_signature_file.read_text().strip()
        if old != fp and not a.accept_new_plan:
            return bail(f"the plan changed under this wave.\n"
                        f"  recorded signature {old[:16]}\n"
                        f"  signature now      {fp[:16]}\n"
                        f"Open a new wave, or use --accept-new-plan.")
    else:
        wave.plan_signature_file.write_text(fp + "\n")

    # nor the code: resuming with the code changed underneath mixes two experiments
    md5, dirty, commit = code_md5()
    f_code = wave.state / "code_md5.txt"
    if f_code.exists():
        if f_code.read_text().split()[0] != md5 and not a.accept_new_code:
            return bail(f"the code changed since the wave started.\n"
                        f"  recorded md5 {f_code.read_text().split()[0][:16]}\n"
                        f"  md5 now      {md5[:16]}\n"
                        f"Open a new wave, or use --accept-new-code.")
    else:
        f_code.write_text(f"{md5} commit={commit} dirty={dirty}\n")

    # the TIAGo Pro: if even a single cell names it, the wave does not start
    for c in cells:
        where = names_the_pro(c)
        if where:
            return bail(f"a cell names the TIAGo Pro ({where}). It is the never-seen "
                        f"machine of the screening, kept out of every wave: refusing the wave.")

    # THE TEST SEAL. A test cell is recognised by the 'fold' field, not only by set=='test'.
    #
    # WHY, MEASURED. plan.py writes set='test' only for the arms whose harness is declared 'set_three', i.e. only Slow Drift; for Broken Correlation, Step and the name-free lane it writes set='per_run' and leaves the role in the 'fold' field. On the C1 plan of the final stage the set alone lets 14,616 test cells out of 14,616+3,612 pass the seal (in the acceptance test one of them ran without --open-test, without SEAL.json and without a line in TEST_OPENINGS.txt, with outcome ok). The 'fold' field ends in '/test' on all four, so that is the criterion.
    #
    # AND THE WHOLE WAVE IS NOT REFUSED: test cells are written as 'seal_refused' and the others go ahead, as the orchestration docs say. Exiting on a single test cell would stop a final-stage plan from starting at all.
    def is_test(c: dict) -> bool:
        fields = c.get("fields") or {}
        if fields.get("set") == "test" or c.get("set") == "test":
            return True
        fold = str(c.get("fold") or fields.get("fold") or "")
        return fold.endswith("/test")

    if a.open_test:
        seal = wave.dir / "SEAL.json"
        if not seal.exists():
            return bail(f"--open-test without {seal}: the frozen analysis must be named.")
        # The seal is verified (decision 1) against the launch REGISTRY (sha256 of the fixed selection and of the perimeter), every cell of the wave must be in the selection, a second opening of the same wave is refused, and the opening writes its line in TEST_OPENINGS.txt. The executors (worker and children) find the seal again in SEAL_LAUNCH.
        try:
            perimeter.open_test(wave.dir, wave.name, cells, seal)
        except SystemExit as e:
            return bail(f"--open-test: {e}")
        os.environ[perimeter.ENV_SEAL] = str(seal.resolve())
    else:
        sealed = [c for c in cells if is_test(c)]
        if sealed:
            cells = [c for c in cells if not is_test(c)]
            already = {r.get("signature") for r in read_ledger(wave)}
            with open(wave.outcomes / "scheduler.jsonl", "a", encoding="utf-8") as f:
                for c in sealed:
                    if c["signature"] in already:
                        continue
                    r = dict(c.get("fields") or {})
                    r.update(signature=c["signature"], label=c.get("label", ""),
                             arm=c.get("arm"), cell_type=c.get("cell_type"),
                             outcome="seal_refused", t_start=time.time(),
                             t_end=time.time(), duration_s=0.0,
                             error="judges on the test: it needs --open-test, "
                                    "SEAL.json and the row in TEST_OPENINGS.txt",
                             written_from="scheduler", scheduler_version=SCHEDULER_VERSION)
                    f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
                f.flush()
                os.fsync(f.fileno())
            print(f"[seal] {len(sealed)} cells judge on the TEST: written "
                  f"as seal_refused, not run. The test is opened only "
                  f"once, with --open-test and SEAL.json.")
        if not cells:
            print("[scheduler] the plan had only test cells: nothing to do.")
            return 0

    # the cells the plan declares not runnable are not run, but they are WRITTEN: a silent pruning is worse than no pruning, because an exclusion that stops firing without a warning lets a contaminated run back in
    not_runnable = [c for c in cells if c.get("runnable") is False]
    cells = [c for c in cells if c.get("runnable") is not False]
    if not_runnable:
        already = {r.get("signature") for r in read_ledger(wave)}
        with open(wave.outcomes / "scheduler.jsonl", "a", encoding="utf-8") as f:
            for c in not_runnable:
                if c["signature"] in already:
                    continue
                r = dict(c.get("fields") or {})
                r.update(signature=c["signature"], label=c.get("label", ""),
                         arm=c.get("arm"), cell_type=c.get("cell_type"),
                         outcome="not_runnable", t_start=time.time(),
                         t_end=time.time(), duration_s=0.0,
                         error=str(c.get("reason_not_runnable") or "not declared"),
                         written_from="scheduler", scheduler_version=SCHEDULER_VERSION)
                f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
            f.flush()
            os.fsync(f.fileno())
        print(f"[plan]   {len(not_runnable)} cells declared NOT runnable by the "
              f"plan: written with the reason, not run")

    ledger = read_ledger(wave)
    queue, count = to_redo(cells, ledger, a)
    print(f"[plan]   {len(cells)} cells in the plan, {len(queue)} to run")
    for k, v in sorted(count.items()):
        print(f"         {v:6d}  {k}")
    if a.only:
        n0 = len(queue)
        queue = [c for c in queue if matches_filter(c, a.only)]
        print(f"[filter] --only {a.only}: {len(queue)} cells out of {n0}")
    if not queue:
        print("[scheduler] nothing to do.")
        return 0
    if wave.stop_file.exists():
        wave.stop_file.unlink()

    estimated = sum(float(c.get("estimated_cost_s") or 0) for c in queue)
    print(f"[scheduler] estimated serial cost {duration(estimated)}, "
          f"tokens {a.total_cpus - a.reserve}, lanes cpu {a.cpu} gpu {a.gpu}")
    m = Scheduler(wave, queue, a, code=(md5, dirty, commit))
    signal.signal(signal.SIGTERM, m.on_sigterm)       # No orphan workers
    return m.run()


def matches_filter(c: dict, spec: str) -> bool:
    """--only arm=slow_drift,dataset=C2_robot"""
    for piece in spec.split(","):
        if "=" not in piece:
            continue
        k, v = piece.split("=", 1)
        fields = {**c, **(c.get("fields") or {})}
        if str(fields.get(k.strip(), "")) != v.strip():
            return False
    return True


def names_the_pro(c: dict) -> str:
    """Says why a cell cannot run because of its data, empty string if it can.

    No guard on the name of the dataset (decisions 4 and 6). The dataset of the cell (dataset_root/dataset) and EVERY call path, fields.path and fields.bench that lies inside a dataset folder (the one with manifest.json) are classified by the perimeter: «refused» stops the cell, even when the dataset of the cell is in the registry. A value that lies in no dataset and names the TIAGo Pro by segment ('pro', 'tiagopro...') stays a suspect, unless the dataset of the cell is a launch dataset (in the registry), the only place where the TIAGo Pro is admitted.
    """
    import re
    suspects = []
    fields = c.get("fields") or {}
    dataset_name = fields.get("dataset") or c.get("dataset")
    cell_class = None
    if dataset_name:
        root = fields.get("dataset_root") or c.get("dataset_root") or str(DATASETS)
        cell_class, reason = _class_of(Path(root) / str(dataset_name))
        if cell_class == "refused":
            return reason

    def check(v, where):
        folder = _dataset_folder_of(str(v)) if "/" in str(v) else None
        if folder is not None:
            cl, why = _class_of(folder)
            if cl == "refused":
                suspects.append(f"{where}={v}: {why}")
            return
        if cell_class == "launch":
            return
        for piece in re.split(r"[^A-Za-z0-9]+", str(v).lower()):
            if piece == "pro" or piece.startswith("tiagopro"):
                suspects.append(f"{where}={v}")
                return
    for k in ("machine", "bench", "path"):
        if fields.get(k):
            check(fields[k], k)
    if dataset_name and cell_class != "launch" and "/" not in str(dataset_name):
        check(dataset_name, "dataset")
    for k, v in (c.get("call") or {}).items():
        if isinstance(v, str) and ("/" in v or k in ("dataset", "bench", "machine")):
            check(v, f"call.{k}")
        elif isinstance(v, list):
            for x in v:
                if isinstance(x, str) and "/" in x:
                    check(x, f"call.{k}")
    return "; ".join(suspects)


_DATASET_FOLDERS: dict = {}
_DATASET_CLASSES: dict = {}


def _class_of(folder: Path):
    """perimeter.classify_dataset with a per-process memory: the scheduler looks at thousands of cells on the same folders, and on virtiofs every stat costs (the child processes classify again with their own protocol module)."""
    k = str(folder)
    if k not in _DATASET_CLASSES:
        _DATASET_CLASSES[k] = perimeter.classify_dataset(folder)
    return _DATASET_CLASSES[k]


def _dataset_folder_of(v: str):
    """The dataset folder (with manifest.json) that contains the path v, or None. Kept in memory for every folder visited, so the cells that share the parents do not redo the stat calls."""
    p = Path(v)
    if not p.is_absolute():
        return None
    seen, found = [], None
    for q in [p, *p.parents]:
        if str(q) in _DATASET_FOLDERS:
            found = _DATASET_FOLDERS[str(q)]
            break
        if q == q.parent or len(q.parts) <= 3:
            break
        seen.append(str(q))
        if (q / "manifest.json").is_file():
            found = q
            break
    for x in seen:
        _DATASET_FOLDERS[x] = found
    return found


def bail(msg: str) -> int:
    print("[scheduler] " + msg, file=sys.stderr)
    return 2


def cmd_status(a: argparse.Namespace) -> int:
    """Computed now from the ledger and the heartbeats, not read from the summary.

    So it is right even if the watchdog is dead.
    """
    wave = Wave(a.wave)
    cells = read_plan(wave) if wave.plan_file.exists() else []
    ledger = read_ledger(wave)
    last = last_per_signature(ledger)
    counts: dict[str, int] = {}
    for r in last.values():
        counts[r.get("outcome", "?")] = counts.get(r.get("outcome", "?"), 0) + 1
    expected = set()
    for c in cells:
        expected |= {s["signature"] for s in (c.get("subcells") or [])} or {c["signature"]}
    alive = []
    for b in sorted(wave.state.glob("worker_*.json")):
        try:
            d = json.loads(b.read_text())
        except Exception:
            continue
        # THE PID IS NOT ENOUGH, THE SIGNATURE IN THE COMMAND LINE IS NEEDED. Heartbeat files stay on disk after the cell ends, and a recycled PID would count a concluded cell as alive. It is the same discipline the scheduler kills with: /proc/<pid>/cmdline is checked.
        fresh = time.time() - d.get("t_heartbeat", 0) < 120
        if fresh and _alive(d.get("pid")) and str(d.get("signature", "")) in cmdline(d.get("pid")):
            alive.append(d)
    durations = [float(r.get("duration_s") or 0) for r in last.values() if r.get("outcome") == "ok"]
    med = sorted(durations)[len(durations) // 2] if len(durations) >= 5 else None
    d = dict(wave=a.wave, cells_in_plan=len(expected), outcomes=counts,
             in_progress=len(alive), median_s=med,
             remains=len(expected - set(last)),
             load=load_average(), mem_gb=round(mem_available_gb(), 1),
             requested_stop=wave.stop_file.exists())
    if a.json:
        print(json.dumps(d, indent=1, ensure_ascii=False))
        return 0
    print(f"WAVE {a.wave}")
    print(f"  plan          {len(expected)} cells")
    for k, v in sorted(counts.items()):
        print(f"  {k:<13} {v}")
    print(f"  never run     {len(expected - set(last))}")
    print(f"  running       {len(alive)}")
    # THE EVIDENCE NEXT TO THE NUMBER. The CPU history is not here, the scheduler keeps it in its own memory, so this command CANNOT say BLOCKED? and does not pretend to: it prints the CPU time and the age of the heartbeat, which are the two things the decision rests on, and points to the command that takes the two samples. With the stage alone, a cell with the CPU still for a minute would be indistinguishable from one that works.
    for v in alive:
        print(f"      {v.get('label','')[:38]:<38} "
              f"{duration(time.time()-v.get('t_start',0)):>7}  "
              f"cpu {float(v.get('cpu_s', 0)):8.1f}s  "
              f"heartbeat {time.time()-v.get('t_heartbeat', 0):4.0f}s  "
              f"{str(v.get('stage',''))[:18]}")
    if alive:
        print(f"      (running/SLOW/BLOCKED? only in `view` and in NOW.txt; "
              f"for the judgment from outside: cells --wave {a.wave} --blocked)")
    print(f"  median        " + (f"{med:.1f} s/cell (over {len(durations)})" if med
                                else f"not computable yet ({len(durations)} finished)"))
    print(f"  machine       load {load_average():.1f}   mem {mem_available_gb():.0f} GB")
    if wave.stop_file.exists():
        print("  STOP REQUESTED")
    return 0


def _alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except Exception:
        return False


def cmd_view(a: argparse.Namespace) -> int:
    wave = Wave(a.wave)
    try:
        while True:
            if wave.now_file.exists():
                os.system("clear")
                print(wave.now_file.read_text(), end="")
            else:
                print(f"no {wave.now_file}: the wave is not running")
            time.sleep(a.every)
    except KeyboardInterrupt:
        return 0


def cmd_cells(a: argparse.Namespace) -> int:
    wave = Wave(a.wave)
    ledger = read_ledger(wave)
    last = last_per_signature(ledger)

    if a.blocked:
        # TWO SAMPLES ARE TAKEN, NOT ONE. A rule that asks for a heartbeat older than 30 s never fires while the process is alive: a daemon thread writes it every 5 s even if the cell computes nothing. MEASURED on the test cell that sleeps with the CPU still: fresh heartbeat, cpu_s still at 1.02, and under that rule the command answers "none". From outside there is no CPU history, so it is built: two readings WAIT seconds apart, and the cell is suspect if its CPU time did not grow between the two.
        wait = 12.0
        print(f"reading the heartbeats, then again in {wait:.0f} s: a cell is "
              f"suspect if its CPU time does not grow.")

        def sample() -> dict:
            out = {}
            for b in sorted(wave.state.glob("worker_*.json")):
                try:
                    d = json.loads(b.read_text())
                except Exception:
                    continue
                if d.get("signature") and _alive(d.get("pid")):
                    out[d["signature"]] = d
            return out

        first = sample()
        if not first:
            print("  no worker alive.")
            return 0
        time.sleep(wait)
        second = sample()
        found = 0
        for signature, d2 in sorted(second.items(), key=lambda kv: kv[1].get("label", "")):
            d1 = first.get(signature)
            if d1 is None:
                continue        # started during the wait: not judged
            # the RATE, not the growth: the heartbeat thread consumes CPU by itself, and any growth would make a still cell look alive. Measured: 0.13 s of CPU in 45 s on a sleeping cell.
            dt = max(0.001, float(d2.get("t_heartbeat", 0)) - float(d1.get("t_heartbeat", 0)))
            rate = (float(d2.get("cpu_s", 0)) - float(d1.get("cpu_s", 0))) / dt
            grew = rate > ALIVE_CPU_RATE
            silent = time.time() - d2.get("t_heartbeat", 0)
            if grew and silent <= 30:
                continue
            found += 1
            why = []
            if not grew:
                why.append(f"cpu at {float(d2.get('cpu_s', 0)):.2f}s, "
                           f"rate {100*rate:.1f}% of a core")
            if silent > 30:
                why.append(f"heartbeat {silent:.0f}s old")
            print(f"  {str(d2.get('label',''))[:40]:<40} "
                  f"for {duration(time.time() - d2.get('t_start', 0)):>7}  "
                  f"stage {str(d2.get('stage',''))[:18]:<18} {', '.join(why)}")
        if not found:
            print("  none: all the live ones have a growing CPU.")
        else:
            print("  a cell waiting for the disk also has a still CPU: "
                  "this is a suspicion, not a verdict.")
        return 0

    ok = [r for r in last.values() if r.get("outcome") == "ok"]
    ok.sort(key=lambda r: -float(r.get("duration_s") or 0))
    print(f"the {min(a.slowest, len(ok))} slowest")
    print("   #  duration cell                                     lane    load    when")
    for i, r in enumerate(ok[:a.slowest], 1):
        q = time.strftime("%H:%M", time.localtime(r.get("t_start") or 0))
        print(f"  {i:2d}  {float(r.get('duration_s') or 0):6.1f}s  "
              f"{str(r.get('label',''))[:38]:<38}  {str(r.get('lane','')):<6}  "
              f"{float(r.get('load_at_start') or 0):5.1f}   {q}")
    print("   the 'load' column is the load at start: a slow cell under")
    print("   high load is contention, under low load it is real cost")

    bad = [r for r in last.values()
           if r.get("outcome") in ("failed", "expired", "killed_per_memory",
                                 "parked", "interrupted")]
    bad.sort(key=lambda r: -(r.get("t_end") or 0))
    print(f"\nthe {min(a.failed, len(bad))} latest unsuccessful")
    print("   #  when    outcome            cell                       error")
    for i, r in enumerate(bad[:a.failed], 1):
        q = time.strftime("%H:%M", time.localtime(r.get("t_end") or 0))
        print(f"  {i:2d}   {q}  {str(r.get('outcome','')):<17}  "
              f"{str(r.get('label',''))[:24]:<24}  {str(r.get('error',''))[:40]}")
        t = wave.traces / f"{r.get('signature')}.txt"
        if t.exists():
            print(f"        trace {t}")
    return 0


def cmd_stop(a: argparse.Namespace) -> int:
    """Writes the file and does NOTHING else.

    A file works from any terminal, it is visible with ls, and it leaves a trace of when the stop was requested. The running cells finish and write their row: no cell left halfway.
    """
    wave = Wave(a.wave)
    wave.state.mkdir(parents=True, exist_ok=True)
    wave.stop_file.write_text(f"{'immediately' if a.now else 'clean'} "
                              f"{time.strftime('%F %T')}\n")
    print(f"written {wave.stop_file}")
    if a.now:
        n = 0
        for b in sorted(wave.state.glob("worker_*.json")):
            try:
                d = json.loads(b.read_text())
            except Exception:
                continue
            pid = d.get("pid")
            # processes are killed by VERIFIED PID, never pkill -f
            if pid and d.get("signature", "x") in cmdline(pid):
                try:
                    os.killpg(os.getpgid(int(pid)), signal.SIGTERM)
                    n += 1
                except Exception:
                    pass
        print(f"SIGTERM to {n} running cells: they become 'interrotta', "
              f"which the resume always redoes")
    else:
        print("the running cells finish and write their row")
    return 0


def cmd_plan(a: argparse.Namespace) -> int:
    """Delegates to plan.py, which writes the plan into the wave folder.

    The contract between the two stays THE FILE, onde/<name>/plan.jsonl, and not an API: the generator and the scheduler can change on their own, and a plan can be written by hand to test the scheduler. Here the scheduler calls the main() of plan.py with --output on the wave folder, so that whoever launches has a single command to remember and the options stay those of plan.py, documented in its --help.
    """
    wave = Wave(a.wave)
    # The screening wave is written by plans/screening.py, not by plan.py. Regenerating it from here would rewrite it with the vaglio stage, P3 and per_run_quantile included, and with the new signature the resume would accept it as its own plan.
    header = wave.dir / "plan_header.json"
    if header.exists():
        try:
            stage = json.loads(header.read_text()).get("stage")
        except Exception:
            stage = None
        if stage == "screening_20261021":
            return bail(f"{wave.name} is the screening wave: it is regenerated "
                        "with plans/screening.py, not with plan.py")
    wave.prepare()
    try:
        from ros2_anomaly.orchestration import plan as plan_module          # noqa
    except ImportError as e:
        return bail(f"plan.py cannot be imported from {REPO_ROOT}: {e}")
    arguments = ["--stage", a.stage, "--mode", a.mode,
                 "--output", str(wave.dir)]
    if a.dataset:
        arguments += ["--dataset"] + list(a.dataset)
    if a.arms:
        arguments += ["--arms"] + list(a.arms)
    if a.models:
        arguments += ["--models"] + list(a.models)
    if a.no_md5:
        arguments += ["--without-md5"]
    if a.no_added_arms:
        arguments += ["--without-arms-added"]
    if a.accept_giants:
        arguments += ["--accept-giant"]
    outcome = plan_module.main(arguments)
    if outcome:
        return outcome
    # The plan signature is written by the scheduler, with its own function, because it is the scheduler that compares it on resume: two signature functions in two files diverge, and the resume would redo work already done.
    cells = read_plan(wave)
    wave.plan_signature_file.write_text(plan_signature(cells) + "\n")
    print(f"[plan] {len(cells)} cells in {wave.plan_file}")
    # The signature the scheduler compares on resume is ITS OWN, computed with its function on the file it read. plan.py prints another one, computed on the cell signatures: they are two fingerprints of the same object and serve two different purposes, and saying so avoids the question.
    print(f"[plan] scheduler signature {plan_signature(cells)[:16]} "
          f"(it is the one the resume compares)")
    return 0


def cmd_tables(a: argparse.Namespace) -> int:
    """Concatenates the per-run CSVs that the workers wrote for the cells of the ledger, one file per configuration."""
    import csv
    wave = Wave(a.wave)
    ledger = read_ledger(wave)
    groups: dict[tuple, list[str]] = {}
    for r in ledger:
        if r.get("outcome") != "ok" or r.get("arm") != "broken_correlation":
            continue
        p = (r.get("result") or {}).get("perrun_csv")
        if p and Path(p).exists():
            key = (r.get("metric_set", "v?"), r.get("dataset", "?"))
            groups.setdefault(key, []).append(p)
    if not groups:
        print("[tables] no per-run CSV of the Broken Correlation arm: "
              "nothing to project.")
        return 0
    for (allow, cfg), files in sorted(groups.items()):
        dest = wave.tables / "results" / f"corr_{allow}_{cfg}" / "results.csv"
        dest.parent.mkdir(parents=True, exist_ok=True)
        header, n = None, 0
        with open(dest, "w", newline="") as out:
            w = None
            for f in sorted(files):
                with open(f, newline="") as inp:
                    rd = csv.DictReader(inp)
                    for row in rd:
                        if w is None:
                            header = list(row)
                            w = csv.DictWriter(out, fieldnames=header)
                            w.writeheader()
                        w.writerow({k: row.get(k, "") for k in header})
                        n += 1
        print(f"[tables] {dest}  {n} rows from {len(files)} cells")
    return 0


def cmd_verdict(a: argparse.Namespace) -> int:
    """The ranking of the models, and the REFUSAL to crown one below resolution.

    WHY IT IS A SUBCOMMAND AND NOT A FOOTNOTE. A ranking without this check declared `pca_node_fusion` the best on the robot with 0.7636 against 0.7609 for `maha_node`, i.e. a gap of 0.0027. It is thirty times below the declared resolution of the instrument, 0.045 at G=8, and forty-six times below the spread of the random floor (charge E7). A gap like that is not an ordering, it is a digit of noise, and the rule was written before: «no claim from VUS-PR differences below a tenth is quotable» (P40) and «ndc < 2 no ranking, and the R&R itself becomes the result» (P42).

    Here the refusal is EXECUTABLE: `protocol.rank_models` ranks, compares the gap with the resolution at the G of the table, and if it is below it writes `indistinguishable` instead of the name of the first. The metrological verdict comes before everything: with the ndc measured on the bench, about 1, no ranking is published, and to publish one the R&R must first be measured again, which is itself a result. With `--ndc` the remeasured value is passed.

    BOTH AGGREGATIONS ARE PRINTED, because they swap the lead: with the median per recording `pca_node_fusion` won at 0.8738, with the fold mean `maha_node` won at 0.7932 (P21).
    """
    wave = Wave(a.wave)
    ledger = read_ledger(wave)
    from ros2_anomaly.orchestration import protocol

    # model -> run -> score, read from the per-run CSVs the workers wrote. The detail is read and not the mean of the row: the mean of the row is already an aggregation, and aggregating twice with two different statistics is the error P28 names.
    import csv as _csv
    values: dict[str, dict[str, float]] = {}
    fold_of_run: dict[str, str] = {}
    how_many = 0
    for r in ledger:
        if r.get("outcome") != "ok":
            continue
        if r.get("threshold") not in (None, "-", protocol.PRIMARY_AGGREGATION) \
                and r.get("not_comparable"):
            # The forbidden policy stays out of every ranking, by construction and not by reminder.
            continue
        p = (r.get("result") or {}).get("perrun_csv")
        if not p or not Path(p).exists():
            continue
        model = str(r.get("model") or "?")
        # THE HYPERPARAMETERS ARE IN THE KEY. Without them the grid cells of the same model collapse into one column and the last one read wins: measured, four maha_node cells with four different combinations became a single row. A grid that collapses is a ranking that compares a cell with itself.
        hyper = r.get("hyperparameters") or {}
        tag = hashlib.sha256(
            json.dumps(hyper, sort_keys=True, separators=(",", ":"),
                       default=str).encode()).hexdigest()[:8]
        key = (f"{model}|{r.get('protocol')}|"
               f"{r.get('metric_set')}|{tag}")
        with open(p, newline="") as fh:
            for row in _csv.DictReader(fh):
                rid = row.get("run_id") or row.get("run")
                v = row.get(a.metric)
                if not rid or v in (None, ""):
                    continue
                try:
                    values.setdefault(key, {})[str(rid)] = float(v)
                except ValueError:
                    continue
                if row.get("fold"):
                    fold_of_run[str(rid)] = str(row["fold"])
        how_many += 1
    if not values:
        print(f"[verdict] no per-run CSV with the metric {a.metric!r}: "
              "nothing to rank. A verdict without the per-run numbers is not "
              "written, because the mean of the row is already an aggregation.")
        return 0
    ndc = protocol.MEASURED_NDC if a.ndc is None else float(a.ndc)
    print(f"[verdict] {len(values)} columns from {how_many} cells, metric "
          f"{a.metric}, ndc {ndc}"
          f"{' (measured on the bench, not remeasured)' if a.ndc is None else ' (remeasured)'}")
    for statistic in (protocol.PRIMARY_AGGREGATION,
                      protocol.SECONDARY_AGGREGATION):
        outcome = protocol.rank_models(values, fold_of_run,
                                       statistic=statistic, ndc=ndc)
        print()
        print(f"--- aggregation {statistic}"
              f"{' (PRIMARY)' if statistic == protocol.PRIMARY_AGGREGATION else ' (declared secondary)'}")
        for i, row in enumerate(outcome["ranking"][:a.how_many], 1):
            print(f"  {i:2d}. {row['model'][:52]:52s} "
                  f"{row[statistic]:.4f}  G={row['G']}  n={row['n_run']}")
        print(f"  {outcome['riga']}")
    print()
    print("  The floors are rows of the same table and are NOT here: they are "
          "written by the 'floors' cell, one per evaluation set. A "
          "number without its floor next to it is not published (P27).")
    return 0


def cmd_calibration(a: argparse.Namespace) -> int:
    """One cell per (arm, model) pair, ALONE, to measure the cost.

    It runs with a single worker and no parallelism, because its product is an intrinsic cost and a cost measured under contention is worth nothing: contention on this machine was measured at 3.4x to 6.0x.
    """
    wave = Wave(a.wave)
    wave.prepare()
    take_wave(wave)
    cells = read_plan(wave)
    # the TIAGo Pro guard holds here too: calibration runs code on the data like everything else, and a guard that can be bypassed from a subcommand is not a guard
    for c in cells:
        where = names_the_pro(c)
        if where:
            return bail(f"a cell names the TIAGo Pro ({where}): refusing.")
    seen, chosen = set(), []
    for c in cells:
        k = (c.get("arm"), (c.get("fields") or {}).get("model"),
             (c.get("fields") or {}).get("dataset"))
        if k in seen:
            continue
        seen.add(k)
        chosen.append(dict(c, max_time_s=a.max_time))
    print(f"[calibration] {len(chosen)} cells, one per (arm, model, dataset), "
          f"one at a time")
    a.cpu, a.gpu, a.dry = 1, 1, a.dry
    m = Scheduler(wave, chosen, a, code=code_md5())
    rc = m.run()
    # the anchors go into measured_costs.json, which `plan` will use instead of the one-parameter model
    ledger = read_ledger(wave)
    costs: dict[str, float] = {}
    for r in ledger:
        if r.get("outcome") == "ok":
            k = f"{r.get('arm')}|{r.get('model','?')}|{r.get('dataset','?')}"
            costs[k] = float(r.get("duration_s") or 0)
    p = RUNS_DIR / "measured_costs.json"
    old = json.loads(p.read_text()) if p.exists() else {}
    old.update(costs)
    p.write_text(json.dumps(old, indent=1, sort_keys=True))
    print(f"[calibration] {len(costs)} anchors in {p}")
    return rc


# ======================================================================= main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="auscult-scheduler", description="the scheduler of the model campaign")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def run_options(p):
        p.add_argument("--cpu", type=int, default=12,
                       help="CPU cells at once (12 x 2 tokens = 24 out of 28)")
        p.add_argument("--gpu", type=int, default=2,
                       help="GPU cells at once: the GPU has memory for ~70 "
                            "deep cells but compute for 1-2")
        p.add_argument("--tokens-per-cell", type=int, default=2, dest="tokens_per_cell")
        p.add_argument("--before", nargs="*", default=None, dest="first",
                       help="model prefixes to put at the head of the "
                            "queue, e.g. name_free_M12 name_free_M13")
        p.add_argument("--combination-ceiling", type=int,
                       default=COMBINATION_CAP, dest="combination_cap",
                       help="how many cells of the same (model, protocol, "
                            "threshold) run together in the CPU lane; 0 removes the cap")
        p.add_argument("--total-cpu", type=int, default=os.cpu_count() or 32,
                       dest="total_cpus")
        p.add_argument("--reserve", type=int, default=4, dest="reserve",
                       help="tokens left to the system and to the interactive shell")
        p.add_argument("--rss-max-gb", type=float, default=RSS_MAX_GB,
                       dest="rss_max_gb")
        p.add_argument("--dry", action="store_true", dest="dry",
                       help="takes the tokens and writes the rows, calls "
                            "no model")
        p.add_argument("--retry", type=int, default=1, dest="retries")
        p.add_argument("--failed-redo", action="store_true", dest="redo_failed")
        p.add_argument("--redo-expired", action="store_true", dest="redo_expired")
        p.add_argument("--accept-new-plan", action="store_true",
                       dest="accept_new_plan")
        p.add_argument("--accept-new-code", action="store_true",
                       dest="accept_new_code")
        p.add_argument("--open-test", action="store_true", dest="open_test")
        p.add_argument("--only", default="", dest="only",
                       help="for example arm=slow_drift,dataset=C2_robot")

    p = sub.add_parser("plan", help="generates the cells, runs nothing")
    _common(p)
    # The options are those of plan.py and are passed to it. They are here only because whoever launches must remember ONE command, not two.
    p.add_argument("--stage", default="screening", dest="stage",
                   choices=["screening", "finale", "reserved", "transfer", "launch"])
    p.add_argument("--mode", default="oat", choices=["oat", "full"], dest="mode")
    p.add_argument("--dataset", nargs="*", default=None)
    p.add_argument("--arms", nargs="*", default=None, dest="arms")
    p.add_argument("--models", nargs="*", default=None, dest="models")
    p.add_argument("--without-md5", action="store_true", dest="no_md5")
    p.add_argument("--without-arms-added", action="store_true",
                   dest="no_added_arms")
    p.add_argument("--accept-giant", action="store_true",
                   dest="accept_giants")
    p.set_defaults(func=cmd_plan)

    p = sub.add_parser("run", help="runs the plan")
    _common(p); run_options(p); p.set_defaults(func=cmd_run)

    p = sub.add_parser("resume", help="starts again skipping the cells already done")
    _common(p); run_options(p); p.set_defaults(func=cmd_run)

    p = sub.add_parser("calibration", help="one cell per model, alone, for the cost")
    _common(p); run_options(p)
    p.add_argument("--max-time", type=float, default=7200.0, dest="max_time")
    p.set_defaults(func=cmd_calibration)

    p = sub.add_parser("verdict",
                       help="the ranking, and the refusal below resolution")
    _common(p)
    p.add_argument("--metric", default="vus_pr", dest="metric")
    p.add_argument("--ndc", type=float, default=None,
                   help="the number of distinct categories REMEASURED on the new "
                        "bench. Without it, the measured one holds, about 1, and below "
                        "2 no ranking is published")
    p.add_argument("--how-many", type=int, default=12, dest="how_many")
    p.set_defaults(func=cmd_verdict)

    p = sub.add_parser("state", help="where we are")
    _common(p); p.add_argument("--json", action="store_true"); p.set_defaults(func=cmd_status)

    p = sub.add_parser("view", help="the live view, it refreshes")
    _common(p); p.add_argument("--every", type=float, default=2.0, dest="every")
    p.set_defaults(func=cmd_view)

    p = sub.add_parser("cells", help="the slowest, the latest failed, the stuck ones")
    _common(p)
    p.add_argument("--slowest", type=int, default=10, dest="slowest")
    p.add_argument("--failed", type=int, default=10, dest="failed")
    p.add_argument("--blocked", action="store_true", dest="blocked")
    p.set_defaults(func=cmd_cells)

    p = sub.add_parser("stop", help="clean stop, no cell left halfway")
    _common(p); p.add_argument("--immediately", action="store_true", dest="now")
    p.set_defaults(func=cmd_stop)

    p = sub.add_parser("tables", help="concatenates the per-run CSVs of the cells of the ledger")
    _common(p)
    p.set_defaults(func=cmd_tables)

    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
