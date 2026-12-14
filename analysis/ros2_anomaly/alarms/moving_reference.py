"""Scores of the adapted launch models with a moving reference.

A model of the launch that is fitted on the recording it judges learns what is normal from a clean reference at the
start of the recording and then scores every 10-second window. Here the reference moves: the model is fitted again
every REFIT_ROWS windows on the REFERENCE_ROWS windows that end REFIT_ROWS windows before the block it scores, and the
first REFERENCE_ROWS windows of the test session are not judged. No model is rewritten: the ported launch code runs
unchanged and this module only hands it a different reference for every block, then puts the blocks back together.

Two engines. A bench script (family "bench") runs as its own main program on synthetic recordings, one per block, and
its scores are written by the launch writer of the bench. A lane of the launch worker (families "lane_*") runs the
launch cell of the configuration, taken from the launch plan, with the reference of every block read from the test
session.

    from ros2_anomaly.alarms import moving_reference as MR
    spec = MR.load_specs()["E3_media_max"]
    out = MR.score_model(spec, MR.launch_dataset("tiago_pro"), Path("out/E3_media_max/tiago_pro"))
    scores = MR.read_scores(out.file)          # {run: RunScores}

The column set. By default a model reads the metric set of the launch (S0, v1_launch). With column_set (S1-S4, or the
name of a set of detectors/broken_correlation/column_sets.py) a bench script runs with BENCH_SET set to the set, and a
lane cell runs with its metric set and its metric list replaced by the set and by scheduler.resolve_metrics of the set
(with the derived ratios when the cell has them), and with BENCH_SET set to the set; under S0 nothing changes.

The command line runs one computation: python -m ros2_anomaly.alarms.moving_reference --model NAME --dataset NAME
--out FOLDER [--datasets FOLDER] [--plan PLAN] [--column-set S0..S4] [--fixed-reference]; --datasets names the folder of
the per-machine datasets rebuilt from the deposit (otherwise the active root of the launch registry); a lane model needs
the launch plan, whose scheduler cell plans its launch cells again; --list prints the 68 adapted models of the Step with
their status.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import importlib
import importlib.util
import json
import os
import re
import runpy
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from ros2_anomaly import config

REFERENCE_ROWS = 24
REFIT_ROWS = 12
CONSTRUCTIONS = ("separate", "contiguous", "contiguous_tail")
FAMILIES = ("bench", "lane_bc", "lane_mechanisms", "lane_step", "lane_few_shot", "lane_name_free")
STATUSES = ("redone", "not_redone", "not_feasible")
SPECS_FILE = config.CONFIGS_DIR / "alarms" / "step_moving_reference.yaml"
OUTCOME = "outcome.json"
# keys of the score files written by the launch writers (bench and worker)
SCORE_FILE_KEYS = dict(run="run", role="role", window_id="window_id", score="score", nodes="nodes",
                       node_score="node_score", info="info")
BASE_ROLE_SUFFIX = "_baseline"     # rows of the baseline of the block, which the meter does not judge
BENCH_METRIC_SET = "v1_launch"     # the metric set of the launch
# keys of the launch cells and of the results the launch worker passes around
CELL_KEYS = dict(call="call", executor="launch_executor", dataset="dataset", perrun="perrun_dir",
                 scores_file="score_file", signature="signature", assignment="assignment_file",
                 assignment_sha256="sha256_assignment")
LANE_EXECUTOR = {"lane_bc": "broken_correlation", "lane_mechanisms": "mech", "lane_few_shot": "mech", "lane_step": "step"}
WORKER_NODE_KEYS = dict(names="nodes", matrix="matrix", error="error")
OUTER_FOLD_SETS = ("fa1-2-3-4", "fa0-2-3-4", "fa0-1-3-4", "fa0-1-2-4", "fa0-1-2-3")
LANE_PLAN_FAMILY = "orc_"           # the cells of the launch plan that run a lane of the scheduler
SCHEDULER = "ros2_anomaly.orchestration.scheduler"


# ---------------------------------------------------------------------------------------------- blocks and references
@dataclass(frozen=True)
class Block:
    start: int
    end: int
    reference_start: int
    reference_end: int


def reference_of_row(row: int, reference_rows: int = REFERENCE_ROWS) -> tuple[int, int]:
    """The reference that scores the test row `row`: the first reference_rows rows up to the second block, then the
    reference_rows rows that end REFIT_ROWS rows before the block of the row. Rows below reference_rows (never
    judged) use the first reference."""
    if row < reference_rows + 2 * REFIT_ROWS:
        return 0, reference_rows
    s = reference_rows + REFIT_ROWS * ((row - reference_rows) // REFIT_ROWS)
    return s - REFIT_ROWS - reference_rows, s - REFIT_ROWS


def blocks(n_rows: int, reference_rows: int = REFERENCE_ROWS, fixed: bool = False) -> list[Block]:
    """The blocks of judged rows [reference_rows, n_rows - 1) of a test session of n_rows rows (the last row stays
    out, as in the launch), each with its reference. fixed=True keeps the first reference for every block: with the
    reference of the launch it gives back the launch scores, which is how the engines are checked."""
    out = []
    for s in range(reference_rows, n_rows - 1, REFIT_ROWS):
        a0 = s - REFIT_ROWS - reference_rows
        ra, rb = (0, reference_rows) if (fixed or a0 <= 0) else (a0, a0 + reference_rows)
        out.append(Block(s, min(s + REFIT_ROWS, n_rows - 1), ra, rb))
    return out


@dataclass(frozen=True)
class SyntheticRecording:
    rows: np.ndarray            # rows of the test session that make the synthetic recording, in order
    reference_rows: int         # rows at its head that the model treats as head row and reference
    scored: np.ndarray          # indices of the rows the model scores
    kept: int | None            # how many scores at the tail are kept (None: all of them)


def synthetic_rows(block: Block, construction: str) -> SyntheticRecording:
    """The synthetic recording of one block. The row before the reference is a head row that every bench model drops
    (the first row of a session is dropped in the launch); with the first reference the head row is row 0.
    separate: head row, reference and block, side by side (models that judge every window alone);
    contiguous: everything from the head row to the end of the block (models with memory keep their history);
    contiguous_tail: as contiguous, but the model scores every row after the reference and only the rows of the block
    are kept (a cumulative sum that runs over the scored rows)."""
    s, e, ra, rb = block.start, block.end, block.reference_start, block.reference_end
    if construction == "separate":
        rows = np.r_[np.arange(0, rb), np.arange(s, e)] if ra == 0 else np.r_[[ra - 1], np.arange(ra, rb), np.arange(s, e)]
        n_ref = rb if ra == 0 else 1 + (rb - ra)
        return SyntheticRecording(rows.astype(np.int64), n_ref, np.arange(n_ref, len(rows)), None)
    if construction not in ("contiguous", "contiguous_tail"):
        raise ValueError(f"unknown construction {construction!r}")
    first = 0 if ra == 0 else ra - 1
    rows = np.arange(first, e)
    n_ref = rb if ra == 0 else 1 + (rb - ra)
    if construction == "contiguous":
        return SyntheticRecording(rows, n_ref, np.arange(s - first, e - first), None)
    return SyntheticRecording(rows, n_ref, np.arange(n_ref, len(rows)), e - s)


# ---------------------------------------------------------------------------------------------------- the model list
@dataclass(frozen=True)
class ModelSpec:
    name: str
    configuration: str
    rule: str
    family: str
    script: str | None = None
    script_models: tuple[str, ...] = ()
    script_arguments: tuple[str, ...] = ()
    construction: str | None = None
    threads: int = 1
    device: str = "cpu"
    status: str = "redone"
    reason: str | None = None
    note: str | None = None
    # a lane: the hyperparameters of its launch configuration as the cells of the plan carry them (the hash in the
    # configuration name is the one of the launch, made on the hyperparameters under the names of that code)
    hyperparameters: dict | None = None


def load_specs(path: Path | None = None) -> dict[str, ModelSpec]:
    """The adapted models of the Step, by name, from configs/alarms/step_moving_reference.yaml."""
    import yaml  # noqa: PLC0415
    d = yaml.safe_load(Path(path or SPECS_FILE).read_text(encoding="utf-8"))
    if int(d["reference_rows"]) != REFERENCE_ROWS or int(d["refit_rows"]) != REFIT_ROWS:
        raise ValueError(f"{path or SPECS_FILE}: reference_rows and refit_rows differ from the module")
    out = {}
    for m in d["models"]:
        m = dict(m)
        for k in ("script_models", "script_arguments"):
            m[k] = tuple(m.get(k) or ())
        spec = ModelSpec(**m)
        if spec.family not in FAMILIES or spec.status not in STATUSES:
            raise ValueError(f"{spec.name}: family {spec.family!r} or status {spec.status!r} unknown")
        if spec.family == "bench" and spec.status == "redone" and (spec.construction not in CONSTRUCTIONS or not spec.script):
            raise ValueError(f"{spec.name}: a bench model needs a script and a construction")
        if spec.name in out:
            raise ValueError(f"{spec.name} twice")
        out[spec.name] = spec
    return out


def redone_specs(path: Path | None = None) -> list[ModelSpec]:
    return [s for s in load_specs(path).values() if s.status == "redone"]


# ------------------------------------------------------------------------------------------------------- datasets
@dataclass(frozen=True)
class DatasetPaths:
    name: str
    root: Path
    fold_assignment: Path
    boot_perimeter: Path | None = None
    launch_registry: Path | None = None
    cell_dataset: str | None = None      # the launch dataset whose cells serve this one (None: the dataset itself)
    sealed_list: Path | None = None      # the list of sealed runs of the mechanisms lane for a dataset outside the launch


LAUNCH_DATASETS = ("tiago", "tiago_pro", "simulation")
# The fold assignment of the launch as published: the one the launch read (launch_fold_registry.json of the runs folder).
PUBLISHED_FOLD_ASSIGNMENT = config.CONFIGS_DIR / "launch" / "fold_assignment.json"


def launch_dataset(name: str, root: Path | None = None, fold_assignment: Path | None = None) -> DatasetPaths:
    """One of the three per-machine datasets of the launch. Without root, from the configured locations of the launch:
    the active root of the launch registry and the fold assignment in the runs folder. With root (the folder of the
    datasets rebuilt from the deposit, root/<name>), the published fold assignment unless another is given; the dataset
    is admitted when it is the launch dataset rebuilt from the deposit (perimeter.deposit_dataset)."""
    from ros2_anomaly.orchestration.launch import perimeter  # noqa: PLC0415
    if name not in LAUNCH_DATASETS:
        raise ValueError(f"{name}: not one of the per-machine launch datasets {LAUNCH_DATASETS}")
    if root is None:
        return DatasetPaths(name=name, root=perimeter.launch_root(),
                            fold_assignment=Path(fold_assignment or config.RUNS_DIR / "launch_fold_registry.json"))
    root = Path(root).resolve()
    if not (root / name / "manifest.json").is_file():
        raise FileNotFoundError(f"{root / name}: no dataset (manifest.json) there")
    return DatasetPaths(name=name, root=root, fold_assignment=Path(fold_assignment or PUBLISHED_FOLD_ASSIGNMENT).resolve())


# ------------------------------------------------------------------------------------------------------- extra runs
def _extra_runs(extra_runs: dict | None) -> dict:
    """{run: [boot, machine, group]} of the runs scored next to the development runs of the dataset: the runs of a test
    road (reproduce/test_road.py). A development run among them is taken out of the development runs and put back with
    its group; any other run (a sealed boot, the division test) is added. The runs are named, never searched."""
    out = {}
    for r, v in sorted((extra_runs or {}).items()):
        boot, machine, group = v
        out[str(r)] = [str(boot), str(machine), str(group)]
    return out


def _block_number(run: str) -> int | None:
    m = re.search(r"block(\d+)", run)
    return int(m.group(1)) if m else None


def _check_seal(request: dict) -> None:
    """In the child: the seal of the launch only with extra runs, and verified; an extra run of a sealed, division-test
    or reserved block only with the verified seal. Without extra runs the computation is on development data only."""
    from ros2_anomaly.orchestration.launch import perimeter  # noqa: PLC0415
    extra = request.get("extra_runs") or {}
    if os.environ.get(perimeter.ENV_SEAL):
        if not extra:
            raise SystemExit("moving reference: SEAL_LAUNCH is set without extra runs; development data only")
        perimeter.verify_seal(os.environ[perimeter.ENV_SEAL])
        return
    closed = {int(b) for b in perimeter.numbers(("sealed", "division_test", "reserved"), allow_to_extract=True)}
    named = [r for r in extra if _block_number(r) in closed]
    if named:
        raise SystemExit(f"moving reference: {len(named)} extra runs of closed blocks and no seal ({perimeter.ENV_SEAL})")


# ------------------------------------------------------------------------------------------------------- outcomes
@dataclass(frozen=True)
class ScoreOutcome:
    configuration: str
    dataset: str
    reference_rows: int
    file: Path
    sha256: str
    runs: int
    blocks: int
    calls: int
    seconds: float
    threads: int
    device: str


def _sha256(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def column_set_name(column_set: str | None) -> str:
    """The name of a column set from its label (S0-S4) or name; None is the set of the launch."""
    from ros2_anomaly.detectors.broken_correlation import column_sets as CS  # noqa: PLC0415
    return CS.name_of(column_set or "S0")


def _environment(dataset: DatasetPaths, out_dir: Path, threads: int, gpu: int | None, lane: bool = False,
                 seal: Path | None = None, column_set: str = BENCH_METRIC_SET) -> dict:
    """The variables of a bench or lane process, as in the launch cell, read by the launch code when it is
    imported: hence every computation runs in a process of its own."""
    env = dict(os.environ)
    if lane:        # a lane starts from the environment of the launch cell, without any variable of the bench
        for v in list(env):
            if v.startswith(("BENCH_", "LAUNCH_", "PERIMETER_", "BOOT_PERIMETER", "SEAL_", "RB_", "TEST_")) \
                    and v != "LAUNCH_WITHOUT_MLFLOW_SERVICES":
                env.pop(v)
    for v in ("BENCH_FOLD", "BENCH_SEED", "BENCH_REPETITION", "BENCH_PROTOCOL", "LAUNCH_PROTOCOL",
              "BOOT_PERIMETER", "LAUNCH_REGISTRY", "SEAL_LAUNCH"):
        env.pop(v, None)
    tmp = out_dir / "tmp"
    env.update(PERIMETER_TEST_MODE="1", MLFLOW_LAUNCH="0", TMPDIR=str(tmp), PYTHONUNBUFFERED="1",
               CUDA_VISIBLE_DEVICES="" if gpu is None else str(gpu))
    if gpu is not None:
        env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    if lane and column_set != BENCH_METRIC_SET:
        env["BENCH_SET"] = column_set
    if not lane:
        env.update(BENCH_SET=column_set, BENCH_DATASETS=str(dataset.root),
                   BENCH_ASSIGNMENT=str(dataset.fold_assignment), BENCH_DATASET=dataset.name,
                   BENCH_OUTPUT=str(out_dir / "npz"))
    if seal is not None:
        from ros2_anomaly.orchestration.launch import perimeter  # noqa: PLC0415
        env[perimeter.ENV_SEAL] = str(Path(seal).resolve())
    if dataset.boot_perimeter is not None:
        env["BOOT_PERIMETER"] = str(dataset.boot_perimeter)
    if dataset.launch_registry is not None:
        env["LAUNCH_REGISTRY"] = str(dataset.launch_registry)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS"):
        env[v] = str(threads)
    return env


def score_script(specs: Sequence[ModelSpec], dataset: DatasetPaths, out_dir: Path, *,
                 reference_rows: int = REFERENCE_ROWS, threads: int | None = None, fixed_reference: bool = False,
                 extra_runs: dict | None = None, seal: Path | None = None,
                 column_set: str | None = None) -> dict[str, ScoreOutcome]:
    """One run of a bench script for the given models (same script, same construction), in a process of its own.
    fixed_reference=True scores with the reference of the launch (for the checks). extra_runs: {run: (boot, machine,
    group)} scored next to the development runs (the runs of a test road: see _extra_runs); a run of a sealed block
    among them needs the seal of the launch (seal, verified in the child). column_set: the column set (S0 by default)."""
    specs = list(specs)
    if not specs or len({(s.family, s.script, s.construction, s.script_arguments) for s in specs}) != 1:
        raise ValueError("score_script: the models must share family, script, construction and arguments")
    if specs[0].family != "bench":
        raise ValueError("score_script is for bench scripts; use score_model for a lane")
    extra = _extra_runs(extra_runs)
    cs = column_set_name(column_set)
    out_dir = Path(out_dir).absolute()       # the bench writers resolve a relative folder elsewhere
    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "tmp").mkdir()
    th = threads or max(s.threads for s in specs)
    request = dict(engine="bench", script=specs[0].script, construction=specs[0].construction,
                   arguments=list(specs[0].script_arguments), models=[s.name for s in specs],
                   script_models=list(specs[0].script_models) or [s.name for s in specs],
                   dataset=dataset.name, reference_rows=reference_rows, fixed_reference=fixed_reference,
                   threads=th, out=str(out_dir), extra_runs=extra)
    if cs != BENCH_METRIC_SET:
        request["column_set"] = cs
    (out_dir / "request.json").write_text(json.dumps(request, indent=1))
    subprocess.run([sys.executable, "-m", "ros2_anomaly.alarms.moving_reference", "run", str(out_dir / "request.json")],
                   env=_environment(dataset, out_dir, th, None, seal=seal if extra else None, column_set=cs), check=True)
    d = json.loads((out_dir / OUTCOME).read_text())
    return {m: ScoreOutcome(configuration=d["models"][m]["configuration"], dataset=dataset.name,
                            reference_rows=reference_rows, file=Path(d["models"][m]["file"]),
                            sha256=d["models"][m]["sha256"], runs=d["runs"], blocks=d["blocks"], calls=d["calls"],
                            seconds=d["seconds"], threads=th, device="cpu") for m in request["models"]}


def score_model(spec: ModelSpec, dataset: DatasetPaths, out_dir: Path, *, reference_rows: int = REFERENCE_ROWS,
                extra_runs: dict | None = None, threads: int | None = None, gpu: int | None = None,
                plan: Path | None = None, seal: Path | None = None, column_set: str | None = None) -> ScoreOutcome:
    """One adapted model on one dataset: writes the score file and outcome.json into out_dir (a new folder). A lane
    model needs the launch plan (the plan file of python -m ros2_anomaly.orchestration.launch.plan plan), from which
    its cells are planned again into out_dir/waves. column_set: the column set (S0, the launch, by default)."""
    if spec.status != "redone":
        raise ValueError(f"{spec.name}: {spec.status} ({spec.reason})")
    if spec.family == "bench":
        return score_script([spec], dataset, out_dir, reference_rows=reference_rows, threads=threads,
                            extra_runs=extra_runs, seal=seal, column_set=column_set)[spec.name]
    if plan is None:
        raise ValueError(f"{spec.name}: a lane model needs the launch plan")
    out_dir = Path(out_dir).absolute()       # the bench writers resolve a relative folder elsewhere
    if out_dir.exists():
        raise FileExistsError(out_dir)
    cells = launch_cells(spec, dataset, plan, out_dir / "waves")
    return score_lane(spec, dataset, out_dir, cells, reference_rows=reference_rows, threads=threads, gpu=gpu,
                      extra_runs=extra_runs, seal=seal, column_set=column_set)


def _plan_models(cell: dict) -> list[str]:
    """The models of a lane cell of the launch plan (the --models of its scheduler plan step)."""
    import shlex  # noqa: PLC0415
    words = shlex.split(_scheduler_plan_step(cell)[1])
    return words[words.index("--models") + 1:] if "--models" in words else []


def _scheduler_plan_step(cell: dict) -> tuple[dict, str]:
    """The variables and the arguments of the scheduler plan step of a lane cell of the launch plan: its command is
    'export VARIABLES; python -m SCHEDULER plan ... && ... resume ... && ...'; only the plan step is kept."""
    import shlex  # noqa: PLC0415
    for part in str(cell["command"][-1]).split("&&"):
        head, _, step = part.rpartition(";")
        words = shlex.split(step)
        if SCHEDULER in words and words[words.index(SCHEDULER) + 1:words.index(SCHEDULER) + 2] == ["plan"]:
            variables = {}
            for w in shlex.split(head):
                if "=" in w and w != "export":
                    k, v = w.split("=", 1)
                    variables[k] = v
            return variables, shlex.join(words[words.index(SCHEDULER) + 1:])
    raise ValueError(f"{cell.get('id')}: no scheduler plan step in the command")


def plan_lane(spec: ModelSpec, dataset: DatasetPaths, plan: Path, waves_root: Path, repetition: int = 0,
              protocol: str = "P0") -> Path:
    """The wave of the launch plan that holds a lane model on a dataset, planned again into waves_root with the plan
    step of its scheduler cell (never the resume step: no cell runs here). Returns the folder of the wave."""
    import shlex  # noqa: PLC0415
    listed = dataset.cell_dataset or dataset.name
    cells = json.loads(Path(plan).read_text())["cells"]
    found = [c for c in cells if str(c.get("family", "")).startswith(LANE_PLAN_FAMILY) and c.get("dataset") == listed
             and int(c.get("repetition") or 0) == repetition and str(c.get("protocol") or "P0") == protocol
             and spec.name in _plan_models(c)]
    if len(found) != 1:
        raise ValueError(f"{spec.name} r{repetition} {protocol} on {listed}: {len(found)} lane cells in the plan")
    variables, step = _scheduler_plan_step(found[0])
    args = shlex.split(step)
    wave = args[args.index("--wave") + 1]
    waves_root = Path(waves_root).resolve()       # the scheduler step runs in the runs folder
    if (waves_root / wave).exists():
        return waves_root / wave
    waves_root.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update(variables)
    env["WAVES_ROOT"] = str(waves_root)
    # the scheduler step runs in the runs folder, as the lane cells of the launch plan do (their cwd is the runs
    # folder of the machine that made the plan)
    subprocess.run([sys.executable, "-m", SCHEDULER, *args], env=env, cwd=str(config.RUNS_DIR), check=True)
    return waves_root / wave


def launch_cells(spec: ModelSpec, dataset: DatasetPaths, plan: Path, waves_root: Path, repetition: int = 0) -> list[Path]:
    """The launch cells of a lane model on a dataset, from the wave of the launch plan (plan_lane): one cell, or for the
    few-shot lane one cell per outer set of training folds (each judges the runs of the fold it leaves out). A row of
    the wave is the model's if its call has the model and the configuration of the spec (launch_configuration of the
    worker); it becomes the cell file the scheduler would hand to the worker (normalize_cell), in the cells folder of
    the wave. With the hyperparameters of the spec the row must carry exactly those; without, the configuration
    computed from the row must be the one of the spec."""
    from ros2_anomaly.orchestration import protocol as PR  # noqa: PLC0415
    from ros2_anomaly.orchestration import scheduler as S  # noqa: PLC0415
    from ros2_anomaly.orchestration import worker as L  # noqa: PLC0415
    K = CELL_KEYS
    wave = plan_lane(spec, dataset, plan, waves_root, repetition)
    found = {}
    for line in (wave / "plan.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        cell = S.normalize_cell(json.loads(line))
        ch = cell.get(K["call"]) or {}
        if ch.get("model") != spec.name or int(ch.get("repetition") or 0) != repetition:
            continue
        if spec.hyperparameters is not None:
            if dict(ch.get("model_kwargs") or {}) != spec.hyperparameters or ch.get("representation") not in (None, "-"):
                continue
        elif L.launch_configuration(ch["model"], ch.get("model_kwargs"), ch.get("representation")) != spec.configuration:
            continue
        found.setdefault(PR.launch_fold_tag(ch.get("launch_training_fold")), []).append(cell)
    if spec.family == "lane_few_shot":
        if any(len(found.get(fa, [])) != 1 for fa in OUTER_FOLD_SETS):
            raise ValueError(f"{spec.configuration} on {dataset.name}: cells per outer set {({k: len(v) for k, v in found.items()})}")
        cells = [found[fa][0] for fa in OUTER_FOLD_SETS]
    else:
        cells = [c for v in found.values() for c in v]
        if len(cells) != 1:
            raise ValueError(f"{spec.configuration} on {dataset.name}: {len(cells)} cells in {wave}, one expected")
    (wave / "cells").mkdir(exist_ok=True)
    files = []
    for cell in cells:
        f = wave / "cells" / f"{cell[K['signature']]}.json"
        f.write_text(json.dumps(cell, ensure_ascii=False))
        files.append(f)
    return files


def score_lane(spec: ModelSpec, dataset: DatasetPaths, out_dir: Path, cells: Sequence[Path], *,
               reference_rows: int = REFERENCE_ROWS, threads: int | None = None, gpu: int | None = None,
               fixed_reference: bool = False, extra_runs: dict | None = None, seal: Path | None = None,
               column_set: str | None = None) -> ScoreOutcome:
    """One lane model: the launch cells run in a process of their own with the moving reference; for the few-shot
    lane the files of the cells are merged into one. extra_runs, seal and column_set as in score_script."""
    if spec.family not in LANE_EXECUTOR:
        raise ValueError(f"{spec.name}: {spec.family} is not a lane")
    extra = _extra_runs(extra_runs)
    cs = column_set_name(column_set)
    if spec.device == "gpu" and gpu is None:
        raise ValueError(f"{spec.name} runs on a graphics card: give gpu")
    out_dir = Path(out_dir).absolute()       # the bench writers resolve a relative folder elsewhere
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(p.name != "waves" for p in out_dir.iterdir()):        # only the waves planned for its cells
        raise FileExistsError(out_dir)
    th = threads or spec.threads
    t0 = time.time()
    files, totals = [], dict(runs=0, calls=0, calls_without_table=0)
    for k, cell in enumerate(cells):
        sub = out_dir / f"cell_{k}"
        sub.mkdir()
        (sub / "tmp").mkdir()
        request = dict(engine="lane", family=spec.family, model=spec.name, configuration=spec.configuration,
                       cell=str(cell), dataset=dataset.name, dataset_folder=str(dataset.root / dataset.name),
                       fold_assignment=str(dataset.fold_assignment), adapt_cell=dataset.cell_dataset is not None,
                       sealed_list=str(dataset.sealed_list) if dataset.sealed_list else None,
                       reference_rows=reference_rows, fixed_reference=fixed_reference, threads=th, gpu=gpu,
                       out=str(sub), extra_runs=extra)
        if cs != BENCH_METRIC_SET:
            request["column_set"] = cs
        (sub / "request.json").write_text(json.dumps(request, indent=1))
        subprocess.run([sys.executable, "-m", "ros2_anomaly.alarms.moving_reference", "run", str(sub / "request.json")],
                       env=_environment(dataset, sub, th, gpu, lane=True, seal=seal if extra else None, column_set=cs),
                       check=True)
        d = json.loads((sub / OUTCOME).read_text())
        files.append(Path(d["file"]))
        for c in totals:
            totals[c] += int(d[c])
    f = files[0] if len(files) == 1 else _merge_cell_files(files, out_dir / "merged" / files[0].name)
    outcome = dict(engine="lane", family=spec.family, dataset=dataset.name, reference_rows=reference_rows,
                   refit_rows=REFIT_ROWS, fixed_reference=fixed_reference, threads=th, gpu=gpu,
                   cells=[str(c) for c in cells], cell_files=[str(x) for x in files],
                   models={spec.name: dict(configuration=spec.configuration, file=str(f), sha256=_sha256(f))},
                   runs=totals["runs"], blocks=totals["calls"], calls=totals["calls"],
                   calls_without_table=totals["calls_without_table"], seconds=round(time.time() - t0, 1),
                   code={"moving_reference.py": _sha256(__file__)})
    (out_dir / OUTCOME).write_text(json.dumps(outcome, indent=1))
    return ScoreOutcome(configuration=spec.configuration, dataset=dataset.name, reference_rows=reference_rows,
                        file=f, sha256=_sha256(f), runs=totals["runs"], blocks=totals["calls"], calls=totals["calls"],
                        seconds=outcome["seconds"], threads=th, device="cpu" if gpu is None else "gpu")


# ------------------------------------------------------------------------------------------------------- reading
@dataclass(frozen=True)
class RunScores:
    run: str
    role: str
    window_id: np.ndarray
    score: np.ndarray
    node_names: tuple[str, ...] | None
    node_score: np.ndarray | None


def run_order_key():
    """The order of the runs of the launch code (configs/schema/order_runs.tsv); a run the table does not hold (a run
    added by the caller) comes after them, by its public name."""
    from ros2_anomaly.data import name_order  # noqa: PLC0415
    rank = name_order.ranks("runs")
    return lambda run: (0, rank[run], "") if run in rank else (1, 0, run)


def read_scores(path: Path) -> dict[str, RunScores]:
    """The runs of a score file, in the order of the runs of the launch code (run_order_key), with their rows in
    window order; the rows of the baseline of the block are skipped."""
    K = SCORE_FILE_KEYS
    with np.load(path, allow_pickle=False) as z:
        run = z[K["run"]].astype(str)
        role = z[K["role"]].astype(str)
        wid = z[K["window_id"]].astype(np.int64)
        s = z[K["score"]].astype(float)
        names = [str(n) for n in z[K["nodes"]]] if K["nodes"] in z.files else None
        M = z[K["node_score"]] if K["node_score"] in z.files else None
    out = {}
    judged = ~np.char.endswith(role, BASE_ROLE_SUFFIX)
    for r in sorted(np.unique(run[judged]).tolist(), key=run_order_key()):
        sel = np.flatnonzero((run == r) & judged)
        sel = sel[np.argsort(wid[sel], kind="stable")]
        roles = set(role[sel])
        if len(roles) != 1:
            raise ValueError(f"{path}: run {r} with roles {sorted(roles)}")
        out[str(r)] = RunScores(run=str(r), role=roles.pop(), window_id=wid[sel], score=s[sel],
                                node_names=tuple(names) if names is not None else None,
                                node_score=M[sel] if M is not None else None)
    return out


# ------------------------------------------------------------------------------------------------------ bench engine
def _reference_matrices(I, ds: str, run: str, allow, reference_rows: int):
    """The matrices of the bench (i_input_variants.matrices) with the columns and the medians of the imputation taken
    from the first reference_rows windows of the reference session instead of the whole of it: the launch reader
    runs unchanged, only its reading of the reference session is cut at reference_rows windows."""
    from ros2_anomaly.bench import bench_paths as PB  # noqa: PLC0415
    meta = json.loads((I.DATASETS_DIR / ds / PB.protocol() / run / "meta.json").read_text())
    reference_session = (I.DATASETS_DIR / ds / meta["baseline_session"])
    real = I.load_aggregated

    def head_only(path, *a, **k):
        df = real(path, *a, **k)
        if Path(path) == reference_session:
            df = df[df["window_id"] < reference_rows].reset_index(drop=True)
        return df

    I.load_aggregated = head_only
    try:
        return I.matrices(ds, run, allow)
    finally:
        I.load_aggregated = real


def _node_union(pieces: list[tuple[np.ndarray, list]]) -> tuple[np.ndarray, list]:
    """Node scores of the blocks of one run on the union of the node names (sorted), NaN where a node is missing."""
    if len(pieces) == 1:
        return pieces[0]
    names = sorted({x for _, nn in pieces for x in nn})
    pos = {x: j for j, x in enumerate(names)}
    M = np.full((sum(len(m) for m, _ in pieces), len(names)), np.nan)
    i0 = 0
    for m, nn in pieces:
        M[i0:i0 + len(m), [pos[x] for x in nn]] = m
        i0 += len(m)
    return M, names


def _refuse_writes_under(roots: Sequence[Path]):
    """An audit hook: a write, creation, rename or removal under the dataset folders stops the process (the data are
    only read)."""
    roots = [os.path.realpath(str(r)) for r in roots if r]

    def hook(event, args):
        try:
            if event == "open":
                path, mode, flags = args[0], args[1], args[2]
                writes = isinstance(mode, str) and any(c in mode for c in "wax+")
                if not writes and isinstance(flags, int):
                    writes = bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
            elif event in ("os.mkdir", "os.remove", "os.rmdir", "os.rename", "os.symlink", "os.link", "os.truncate",
                           "shutil.copyfile", "shutil.move", "shutil.rmtree", "os.chmod"):
                path, writes = args[0], True
            else:
                return
            if not writes or not isinstance(path, (str, bytes, os.PathLike)):
                return
            p = os.path.abspath(os.fsdecode(path))
            if any(p == a or p.startswith(a + os.sep) for a in roots):
                raise PermissionError(f"moving reference: write under the data refused ({event}): {p}")
        except PermissionError:
            raise
        except Exception:  # noqa: BLE001
            return

    sys.addaudithook(hook)


def _run_bench(request: dict) -> dict:
    """The bench engine, in its own process (the environment of score_script is already set)."""
    from ros2_anomaly.bench import i_input_variants as I  # noqa: PLC0415
    from ros2_anomaly.bench import measurement_bench as B  # noqa: PLC0415
    from ros2_anomaly.detectors.broken_correlation.normalize import RobustNormalizer  # noqa: PLC0415
    out = Path(request["out"])
    tmp = out / "tmp"
    ds, R = request["dataset"], int(request["reference_rows"])
    construction, fixed = request["construction"], bool(request["fixed_reference"])
    B.CACHE = tmp / "bench_cache"
    extra = {r: tuple(v) for r, v in (request.get("extra_runs") or {}).items()}
    if extra:                                            # the runs of the road taken out and put back with their group
        development_runs = B.launch_runs

        def launch_runs_with_extra(ds_):
            kept, dropped = development_runs(ds_)
            kept = {r: v for r, v in kept.items() if r not in extra}
            for r, v in extra.items():
                kept[r] = v
                dropped.pop(r, None)
            return dict(sorted(kept.items())), dropped
        B.launch_runs = launch_runs_with_extra
    script = Path(importlib.util.find_spec(request["script"]).origin)
    sys.argv[0] = str(script)
    t0 = time.time()
    data = B.load(ds)                                    # the runs of the dataset, with the reference of the launch
    allow = I.ALL_METRIC_SETS[B.METRIC_SET]

    def zeta(Tp, n_ref):
        norm = RobustNormalizer().fit(Tp.iloc[1:n_ref])
        return np.nan_to_num(np.asarray(norm.transform(Tp), float).clip(-B.CLIP, B.CLIP), nan=0.0).astype(np.float32)

    counts = dict(runs=0, blocks=0, columns_unlike_launch=0)
    synthetic, pieces, rows_of, kept = {}, {}, {}, {}
    for name, r in data.items():
        if fixed:
            P_, T, _a, _b = I.matrices(ds, name, allow)
            ref = r.n_ref
        else:
            P_, T, _a, _b = _reference_matrices(I, ds, name, allow, R)
            ref = R
        cols = list(P_.columns)
        n = len(T)
        if cols != list(r.columns):
            counts["columns_unlike_launch"] += 1
        node = [c.split("::")[0] for c in cols]
        metric = [c.split("::", 1)[1] for c in cols]
        pieces[name] = []
        for k, blk in enumerate(blocks(n, ref, fixed=fixed)):
            syn = synthetic_rows(blk, construction)
            Tp = T.iloc[list(syn.rows)]
            key = f"{name}@@{k:04d}"
            synthetic[key] = dataclasses.replace(r, name=key, z=zeta(Tp, syn.reference_rows),
                                                 x=np.asarray(Tp.to_numpy(), np.float32), columns=cols, node=node,
                                                 metric=metric, n_ref=syn.reference_rows, idx=syn.scored)
            rows_of[key] = (name, list(syn.rows))
            if syn.kept is not None:
                kept[key] = syn.kept
            pieces[name].append(key)
            counts["blocks"] += 1
        r.idx = np.arange(ref, n - 1)                    # the rows the writer aligns the scores to
        r.n_ref = ref
        counts["runs"] += 1
    # ---- the launch script, unchanged, on the synthetic recordings
    collected = {}
    real = dict(load=B.load, cell=B.cell, write=B.write, measure=B.measure, launch_runs=B.launch_runs, matrices=I.matrices)

    @contextlib.contextmanager
    def silent_cell(*_a, **_k):
        yield None

    def collect(model, _ds, scores, scalar=None, **kw):
        collected[model] = (dict(scores), scalar, dict(kw))

    def synthetic_matrices(ds_, name_, *a, **k):
        if name_ not in rows_of:
            return real["matrices"](ds_, name_, *a, **k)
        run_, rows_ = rows_of[name_]
        P_, T_, a_, b_ = real["matrices"](ds_, run_, *a, **k)
        return P_, T_.iloc[rows_], a_, b_

    B.load = lambda _ds, metric_set=None: synthetic
    B.cell, B.write, B.measure = silent_cell, collect, (lambda *_a, **_k: None)
    I.matrices = synthetic_matrices
    argv = list(sys.argv)
    sys.argv = [str(script)] + list(request["arguments"])
    t_script = time.time()
    try:
        if request["script"].endswith(".r_pretrained"):
            spec = importlib.util.spec_from_file_location(request["script"], str(script))
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            module.CACHE = tmp / "pretrained_cache"
            module.z_run = lambda _ds, run: dict(z=synthetic[run].z, n_ref=synthetic[run].n_ref,
                                                 n_pre=synthetic[run].n_pre, idx=synthetic[run].idx,
                                                 columns=list(synthetic[run].columns))
            B.launch_runs = lambda _ds: (dict.fromkeys(synthetic), None)
            module.main_launch(["SIMPLE"])
        else:
            try:
                runpy.run_path(str(script), run_name="__main__")
            except SystemExit as e:                      # a script that ends with sys.exit(0)
                if e.code not in (0, None):
                    raise
    finally:
        sys.argv = argv
        B.load, B.cell, B.write, B.measure, B.launch_runs = (real["load"], real["cell"], real["write"],
                                                             real["measure"], real["launch_runs"])
        I.matrices = real["matrices"]
    t_script = time.time() - t_script
    missing = [m for m in request["models"] if m not in collected]
    if missing:
        raise SystemExit(f"{request['script']}: the script did not write {missing}; it wrote {sorted(collected)}")
    # ---- the blocks of every real run put back together, written by the launch writer
    files = {}
    with B.cell(request["models"], ds, keep_going=False):
        for m in request["models"]:
            scores, scalar, kw = collected[m]
            nodes_synthetic = kw.pop("nodes", None)
            p, nd = {}, {}
            for name in data:
                p[name] = np.concatenate([np.asarray(scores[c], float)[-kept.get(c, 0):] for c in pieces[name]])
                if nodes_synthetic is not None:
                    nd[name] = _node_union([(np.asarray(nodes_synthetic[c][0], float)[-kept.get(c, 0):],
                                             list(nodes_synthetic[c][1])) for c in pieces[name]])
            if isinstance(kw.get("check"), dict):        # one check per run: the one of its first block
                kw["check"] = {name: kw["check"][pieces[name][0]] for name in data}
            f = B.write(m, ds, p, scalar, nodes=nd if nodes_synthetic is not None else None, **kw)
            files[m] = str(f)
    return dict(files=files, counts=counts, seconds=round(time.time() - t0, 1), script_seconds=round(t_script, 1),
                other_models_of_the_script=sorted(set(collected) - set(request["models"])),
                code={"moving_reference.py": _sha256(__file__), script.name: _sha256(script)})



# ------------------------------------------------------------------------------------------------------- lane engine
def _launch_reference_rows(dataset_folder: Path, run: str) -> int:
    """The reference rows of the launch for a run (the P0 rule of the ported bench), for the checks with
    fixed_reference."""
    from ros2_anomaly.bench import i_input_variants as I  # noqa: PLC0415
    man = json.loads((Path(dataset_folder) / "manifest.json").read_text())
    return int(I.n_reference(int(man["runs"][run]["n_pre_windows"])))


def _references(windows, reference_rows: int, fixed: bool) -> list[tuple[int, int]]:
    return sorted({(0, reference_rows) if fixed else reference_of_row(int(w), reference_rows) for w in windows})


def _install_bc(R: int, fixed: bool, folder: Path, counts: dict):
    """Broken Correlation lane: for a run fitted on its own __pre, the harness is called once per distinct reference
    with the reference read from the rows of the test session in [start, end); the test is read whole; every window
    keeps the score and the node scores of the call of its own reference."""
    from ros2_anomaly.detectors.broken_correlation import eval_harness as H  # noqa: PLC0415
    from ros2_anomaly.orchestration import worker as L  # noqa: PLC0415
    NK = WORKER_NODE_KEYS
    real_prep, real_nodes = H._prepare_run, L._safe_node_scores

    def prep_moving(run_dir, model_name, model_kwargs=None, repo_root=None, metric_allowlist=None):
        run_dir = Path(run_dir)
        meta = json.loads((run_dir / "meta.json").read_text())
        run = run_dir.name
        if Path(meta["baseline_session"]).name != f"{run}__pre":
            return real_prep(run_dir, model_name, model_kwargs=model_kwargs, repo_root=repo_root,
                             metric_allowlist=metric_allowlist)
        ref_rows = _launch_reference_rows(folder, run) if fixed else R
        root = Path(repo_root)
        f_pre = (root / meta["baseline_session"]).resolve()
        f_test = root / meta["input_session"]
        reading = H.load_aggregated                     # the reader of the cell, without the edge windows
        test_long = reading(f_test, metric_allowlist)
        refs = _references(sorted(set(int(x) for x in test_long["window_id"])), ref_rows, fixed)
        per_ref = {}
        for (ra, rb) in refs:
            def reading_ref(session_dir, metric_allowlist=None, renormalize_window_ids=True, _ra=ra, _rb=rb):
                if Path(session_dir).resolve() == f_pre:
                    w = test_long["window_id"].astype(int)
                    return test_long[(w >= _ra) & (w < _rb)].reset_index(drop=True)
                if metric_allowlist is None:
                    return reading(session_dir, renormalize_window_ids=renormalize_window_ids)
                return reading(session_dir, metric_allowlist, renormalize_window_ids=renormalize_window_ids)
            H.load_aggregated = reading_ref
            try:
                p = real_prep(run_dir, model_name, model_kwargs=model_kwargs, repo_root=repo_root,
                              metric_allowlist=metric_allowlist)
            finally:
                H.load_aggregated = reading
            counts["calls"] += 1
            per_ref[(ra, rb)] = (np.asarray(p["scores"], float).ravel(), np.asarray(p["window_ids"], int).ravel(),
                                 real_nodes(p))
        _s0, w0, _ = per_ref[refs[0]]
        score = np.full(len(w0), np.nan)
        names = sorted({n for _, _, nv in per_ref.values() if nv and NK["error"] not in nv for n in nv[NK["names"]]})
        col = {n: j for j, n in enumerate(names)}
        M = np.full((len(w0), len(names)), np.nan)
        for i, w in enumerate(w0):
            s, ww, nv = per_ref[(0, ref_rows) if fixed else reference_of_row(int(w), ref_rows)]
            if not np.array_equal(ww, w0):
                raise SystemExit(f"{run}: the windows of the test session differ between two calls")
            score[i] = s[i]
            if nv and NK["error"] not in nv:
                M[i, [col[n] for n in nv[NK["names"]]]] = np.asarray(nv[NK["matrix"]], float)[i]
        counts["runs"] += 1
        return {"scores": score, "window_ids": w0,
                "_moving_nodes": {NK["names"]: names, NK["matrix"]: M} if names else None}

    def nodes_moving(prep):
        if "_moving_nodes" in prep:
            return prep["_moving_nodes"]
        return real_nodes(prep)

    H._prepare_run, L._safe_node_scores = prep_moving, nodes_moving

    def restore():
        H._prepare_run, L._safe_node_scores = real_prep, real_nodes
    return restore


def _moving_table(score_with_support, M7, df_t, R: int, fixed: bool, counts: dict):
    """Mechanisms and few-shot lanes: the per-row table of a run put together from one call per distinct reference;
    the support of a call is made of the rows of the test session in [start, end), read as the launch reads it."""
    import pandas as pd  # noqa: PLC0415
    w0 = M7.w0_of(df_t)
    rel = df_t["window_id"].to_numpy(dtype=np.int64) - w0
    refs = _references(sorted(set(int(x) for x in rel)), R, fixed)
    pieces, outcomes, counters = [], [], []
    for (ra, rb) in refs:
        df_r = df_t[(rel >= ra) & (rel < rb)].reset_index(drop=True)
        df_r.attrs.update(dict(df_t.attrs), holdout=rb)
        tab, outcome, counter = score_with_support(df_r)
        counts["calls"] += 1
        outcomes.append(outcome)
        counters.append(counter)
        if tab is None:
            counts["calls_without_table"] += 1
            continue
        wr = tab["window_id"].to_numpy(dtype=np.int64) - w0
        keep = np.ones(len(wr), bool) if fixed else np.array([reference_of_row(int(x), R) == (ra, rb) for x in wr])
        pieces.append(tab[keep])
    counts["runs"] += 1
    tab = pd.concat(pieces, ignore_index=True) if pieces else None
    if tab is not None and not fixed:
        tab = tab.sort_values(["window_id", "node_name"], kind="stable").reset_index(drop=True)
    return tab, outcomes, counters


def _install_mechanisms(R: int, fixed: bool, folder: Path, counts: dict):
    """Mechanisms lane (M7): the scorer of a run fitted on its own __pre is called once per distinct reference."""
    from ros2_anomaly.orchestration import run_mechanisms as EM  # noqa: PLC0415
    real = EM._M7Scorer.score_run

    def score_run_moving(self, state, dataset, protocol, run):
        M7 = self._m7()
        meta = M7.read_meta(dataset, protocol, run)
        ref, test = M7.session_of(meta, "ref"), M7.session_of(meta, "test")
        if M7.session_name(ref) != f"{run}__pre":
            return real(self, state, dataset, protocol, run)
        ref_rows = _launch_reference_rows(folder, run) if fixed else R
        df_t, cols_t = M7.load_session(dataset, test)

        def with_support(df_r):
            tab, outcome = self._score_tables(df_r, cols_t, ref, df_t, cols_t, meta, run)
            return tab, outcome, {}
        tab, outcomes, _ = _moving_table(with_support, M7, df_t, ref_rows, fixed, counts)
        return {"run": run, "outcome": "ok" if tab is not None else outcomes[0], "target_name": M7.target_of(meta),
                "table": tab, "counters": {}, "read_sessions": [M7.session_name(ref), M7.session_name(test)]}

    EM._M7Scorer.score_run = score_run_moving

    def restore():
        EM._M7Scorer.score_run = real
    return restore


def _install_few_shot(R: int, fixed: bool, folder: Path, counts: dict):
    """Few-shot lane (M12 with the fixed prototype, which learns nothing from the training pool): as the mechanisms
    lane."""
    from ros2_anomaly.orchestration import run_mechanisms as EM  # noqa: PLC0415
    M12 = EM._module(EM.REGISTRY["M12"])
    M7 = M12.M7
    real = M12.score_run

    def score_run_moving(state, dataset, protocol, run):
        if M12.needs_training_pool(state["hyper"]):
            raise SystemExit(f"{state['hyper'].get('approach')}: this M12 learns from the training pool, it is not fitted on the run")
        meta = M7.read_meta(dataset, protocol, run)
        ref_name, test_name = M7.session_of(meta, "ref"), M7.session_of(meta, "test")
        if M7.session_name(ref_name) != f"{run}__pre":
            return real(state, dataset, protocol, run)
        ref_rows = _launch_reference_rows(folder, run) if fixed else R
        df_t, header = M7.load_session(dataset, test_name)

        def with_support(df_r):
            out = M12._score(state, df_r, header, ref_name, df_t, meta, run)
            tab = out.get("table") if out["outcome"] == "ok" else None
            return tab, out["outcome"], out.get("counters", {})
        tab, outcomes, counters = _moving_table(with_support, M7, df_t, ref_rows, fixed, counts)
        return {"run": run, "outcome": "ok" if tab is not None else outcomes[0], "target_name": M7.target_of(meta),
                "table": tab, "counters": dict(counters[0]) if counters else {},
                "read_sessions": [M7.session_name(ref_name), M7.session_name(test_name)],
                "approach": state["hyper"]["approach"]}

    M12.score_run = score_run_moving

    def restore():
        M12.score_run = real
    return restore


def _install_step(R: int, fixed: bool, folder: Path, counts: dict):
    """Step lane: the detectors have memory, so every call sees the contiguous slice of the test session from the
    start of its reference to the end of the last block that uses it; every window keeps the counts of the call of
    its own reference, and score and node scores are put back together window by window."""
    import math  # noqa: PLC0415
    from ros2_anomaly.orchestration import run_step as ES  # noqa: PLC0415
    L1 = ES.L1
    real = {n: getattr(ES, n) for n in ("material", "count_all", "meter_scalar", "step_node_scores", "decision",
                                         "drop_edges")}
    current = {}

    def material(ds, protocol, rid, reader, edges=False, n_pre=None):
        out = real["material"](ds, protocol, rid, reader, edges=edges, n_pre=n_pre)
        current.clear()
        m_ref, m_te, meta = out[0], out[1], out[2]
        if not edges or Path(str(meta["baseline_session"])).name != f"{rid}__pre":
            return out
        if n_pre is None:
            raise SystemExit(f"{rid}: n_pre_windows missing")
        test = reader.session(ds, meta["input_session"])
        d_te, _ = real["drop_edges"](L1.load_aggregated(test, ES.ALLOW), meta["input_session"])
        current.update(m_ref=m_ref, m_te=m_te, d_te=d_te, w=d_te["window_id"].astype(int).to_numpy(), rid=rid,
                       R=_launch_reference_rows(folder, rid) if fixed else R)
        return out

    def calls_of(wid, ref_rows):
        """(reference start, end, slice start, end or None for the whole test, rows kept) of every call."""
        wid = np.asarray(wid, dtype=int)
        if fixed:
            return [(0, ref_rows, None, None, np.ones(len(wid), bool))]
        refs = np.array([reference_of_row(int(w), ref_rows) for w in wid])
        out = []
        for ra, rb in sorted({(int(a), int(b)) for a, b in refs}):
            keep = (refs[:, 0] == ra) & (refs[:, 1] == rb)
            out.append((ra, rb, ra, int(wid[keep].max()) + 1, keep))
        return out

    def count_all(m_ref, m_te, names, levers_per_name, min_support, scale=False, per_member=False):
        if not current or m_ref is not current["m_ref"] or m_te is not current["m_te"]:
            return real["count_all"](m_ref, m_te, names, levers_per_name, min_support, scale=scale, per_member=per_member)
        d_te, w, ref_rows = current["d_te"], current["w"], current["R"]
        wid = np.asarray(m_te.values.index, dtype=int)
        if not np.array_equal(wid, np.unique(w)):
            raise SystemExit(f"{current['rid']}: the windows of the test matrix are not those of the reading")
        parts = []
        for ra, rb, ta, tb, keep in calls_of(wid, ref_rows):
            m_r = L1.build_matrix(d_te[(w >= ra) & (w < rb)].reset_index(drop=True))
            m_t = m_te if ta is None else L1.build_matrix(d_te[(w >= ta) & (w < tb)].reset_index(drop=True))
            res = real["count_all"](m_r, m_t, names, levers_per_name, min_support, scale=scale, per_member=per_member)
            counts["calls"] += 1
            pos = {int(x): i for i, x in enumerate(np.asarray(res["wid"], dtype=int))}
            parts.append((res, keep, np.array([pos[int(x)] for x in wid[keep]], dtype=int)))
        first = parts[0][0]
        out = {k: v for k, v in first.items() if k not in ("ratio", "member_ratios", "wid", "n_dirty", "n_obs")}
        out["wid"] = wid
        out["n_dirty"] = {n: np.zeros(len(wid), dtype=first["n_dirty"][n].dtype) for n in first["n_dirty"]}
        out["n_obs"] = np.zeros(len(wid), dtype=first["n_obs"].dtype)
        covered = np.zeros(len(wid), int)
        for res, keep, rows in parts:
            for n in out["n_dirty"]:
                out["n_dirty"][n][keep] = res["n_dirty"][n][rows]
            out["n_obs"][keep] = res["n_obs"][rows]
            covered += keep
        if not (covered == 1).all():
            raise SystemExit(f"{current['rid']}: windows not covered exactly once by the calls")
        for k in ("ratio_discrepancies", "far_discrepancies"):
            if k in first:
                out[k] = int(sum(int(p[0].get(k, 0)) for p in parts))
        out["_moving"] = parts
        counts["runs"] += 1
        return out

    def meter_scalar(res, model, levers, dec):
        if "_moving" not in res or ES.ENTRIES[model]["rule"] == "vote":       # the vote reads only the counts
            return real["meter_scalar"](res, model, levers, dec)
        s, rep = np.full(len(res["wid"]), np.nan), None
        for r_k, keep, rows in res["_moving"]:
            _, dec_k = real["decision"](r_k, model, levers)
            s_k, rep_k = real["meter_scalar"](r_k, model, levers, dec_k)
            s[keep] = np.asarray(s_k, float)[rows]
            rep = dict(rep_k) if rep is None else {k: (rep_k[k] if k == "threshold_of_scalar" else rep[k] + rep_k[k])
                                                   for k in rep_k}
        return s, rep

    def step_node_scores(res, model, levers):
        if "_moving" not in res:
            return real["step_node_scores"](res, model, levers)
        pieces = [(real["step_node_scores"](r_k, model, levers), keep, rows) for r_k, keep, rows in res["_moving"]]
        if all(p[0][0] is None for p in pieces):
            return None, None
        names = sorted({x for (nm, _pn), _k, _r in pieces if nm is not None for x in nm})
        col = {x: j for j, x in enumerate(names)}
        M = np.full((len(res["wid"]), len(names)), np.nan)
        for (nm, pn), keep, rows in pieces:
            if nm is None:
                continue
            M[np.ix_(np.flatnonzero(keep), [col[x] for x in nm])] = np.asarray(pn, float)[rows]
        return names, M

    _ = math
    ES.material, ES.count_all, ES.meter_scalar, ES.step_node_scores = material, count_all, meter_scalar, step_node_scores

    def restore():
        for n in ("material", "count_all", "meter_scalar", "step_node_scores"):
            setattr(ES, n, real[n])
    return restore


INSTALL = {"lane_bc": _install_bc, "lane_mechanisms": _install_mechanisms, "lane_few_shot": _install_few_shot,
           "lane_step": _install_step}


def _merge_cell_files(files: list[Path], target: Path) -> Path:
    """The files of the cells of one model (the few-shot lane: one cell per outer set of folds, different runs):
    rows one after the other, nodes on the union of the names (NaN where a node is missing in a file), the info of
    the first file. A run in two files stops everything."""
    K = SCORE_FILE_KEYS
    parts = []
    for f in files:
        with np.load(f, allow_pickle=False) as z:
            parts.append({k: z[k] for k in z.files})
    keys = set(parts[0])
    if any(set(p) != keys for p in parts):
        raise SystemExit("cell files with different keys")
    seen = set()
    for p in parts:
        r = set(p[K["run"]].astype(str))
        if r & seen:
            raise SystemExit(f"runs in two cell files: {sorted(r & seen)[:3]}")
        seen |= r
    names = sorted({str(n) for p in parts for n in p[K["nodes"]]})
    col = {n: j for j, n in enumerate(names)}
    out = {k: np.concatenate([p[k] for p in parts]) for k in keys - {K["info"], K["nodes"], K["node_score"]}}
    M = np.full((len(out[K["run"]]), len(names)), np.nan, dtype=parts[0][K["node_score"]].dtype)
    i = 0
    for p in parts:
        n = len(p[K["run"]])
        M[i:i + n, [col[str(x)] for x in p[K["nodes"]]]] = p[K["node_score"]]
        i += n
    out[K["nodes"]] = np.array(names, dtype=str)
    out[K["node_score"]] = M
    info = json.loads(str(parts[0][K["info"]]))
    info["merged_cell_files"] = [f.name for f in files]
    out[K["info"]] = json.dumps(info)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "xb") as h:
        np.savez_compressed(h, **out)
    return target


def _run_lane(request: dict) -> dict:
    """The lane engine, in its own process: the launch cell runs in-process with the moving reference installed."""
    from ros2_anomaly.orchestration import worker as L  # noqa: PLC0415
    K = CELL_KEYS
    out = Path(request["out"])
    folder = Path(request["dataset_folder"])
    if request.get("gpu") is not None:
        import torch  # noqa: PLC0415
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    counts = dict(runs=0, calls=0, calls_without_table=0)
    extra = {r: tuple(v) for r, v in (request.get("extra_runs") or {}).items()}
    if extra:                                  # the runs of the road taken out and put back with their group
        from ros2_anomaly.orchestration import protocol as PR  # noqa: PLC0415
        development = PR.launch_development

        def launch_development_with_extra(path, assignment_file):
            sv = development(path, assignment_file)
            if Path(path).resolve() != folder.resolve():
                return sv
            run = {r: v for r, v in sv["run"].items() if r not in extra}
            run.update(extra)
            run = dict(sorted(run.items()))
            return dict(sv, run=run, outside={r: v for r, v in sv["outside"].items() if r not in extra},
                        boots={a: (m, f) for a, m, f in sorted(run.values())})
        PR.launch_development = launch_development_with_extra
    restore = INSTALL[request["family"]](int(request["reference_rows"]), bool(request["fixed_reference"]), folder, counts)
    os.chdir(out)
    t0 = time.time()
    try:
        cell_file = request["cell"]
        cell = json.loads(Path(cell_file).read_text())
        ch = dict(cell.get(K["call"]) or {})
        if ch.get(K["executor"]) != LANE_EXECUTOR[request["family"]]:
            raise SystemExit(f"{cell_file}: executor {ch.get(K['executor'])!r}, {LANE_EXECUTOR[request['family']]!r} expected")
        if request["adapt_cell"]:       # the cell of another launch dataset, with the dataset and assignment of this one
            from ros2_anomaly.orchestration import protocol  # noqa: PLC0415
            sv = protocol.launch_development(folder, request["fold_assignment"])
            ch.update({K["dataset"]: str(folder), K["assignment"]: request["fold_assignment"],
                       K["assignment_sha256"]: sv[K["assignment_sha256"]]})
            cell = dict(cell, **{K["call"]: ch})
        elif Path(ch.get(K["dataset"], "")).resolve() != folder.resolve():
            raise SystemExit(f"{cell_file}: dataset {ch.get(K['dataset'])}, {folder} expected")
        if request.get("column_set", BENCH_METRIC_SET) != BENCH_METRIC_SET:
            ch, cell = _cell_with_column_set(ch, cell, request["column_set"], cell_file)
        ch[K["perrun"]] = str(out / "outcomes" / "perrun")
        if cell.get("arm") == "broken_correlation" and not ch.get("perrun_csv"):    # as the scheduler does
            ch["perrun_csv"] = str(out / "outcomes" / "perrun" / f"{cell[K['signature']]}.csv")
        results = []
        sealed = contextlib.nullcontext()
        if request.get("sealed_list"):
            from unittest import mock  # noqa: PLC0415
            from ros2_anomaly.orchestration import run_mechanisms as EM  # noqa: PLC0415
            sealed = mock.patch.object(EM, "SEALED_JSON", Path(request["sealed_list"]))
        with sealed:
            L.run_launch(ch, cell, lambda _sub, res: results.append(res))
        if len(results) != 1:
            raise SystemExit(f"{cell_file}: {len(results)} results, one expected")
    finally:
        restore()
    return dict(file=str(results[0][K["scores_file"]]), counts=counts, seconds=round(time.time() - t0, 1),
                code={"moving_reference.py": _sha256(__file__)})


def _cell_with_column_set(ch: dict, cell: dict, name: str, cell_file) -> tuple[dict, dict]:
    """The call of a launch cell with a wider column set: the cell of the launch carries the metric set v1 and the list
    that scheduler.resolve_metrics gives for it, with or without the derived ratios; the list must be that one, and it
    becomes the list of the set with the same choice of the ratios. BENCH_SET is already the set in this process."""
    from ros2_anomaly.orchestration import scheduler as S  # noqa: PLC0415
    if os.environ.get("BENCH_SET") != name:
        raise SystemExit(f"{cell_file}: BENCH_SET {os.environ.get('BENCH_SET')!r}, {name!r} expected")
    allow = tuple(ch.get("metric_allowlist") or ())
    derived = [d for d in (True, False) if tuple(S.resolve_metrics(ch.get("metric_set"), d) or ()) == allow]
    if ch.get("metric_set") != "v1" or len(derived) != 1:
        raise SystemExit(f"{cell_file}: metric set {ch.get('metric_set')!r}, a metric list that resolve_metrics does not "
                         f"give back ({derived})")
    ch = dict(ch, metric_set=name, metric_allowlist=list(S.resolve_metrics(name, derived[0])))
    return ch, dict(cell, **{CELL_KEYS["call"]: ch})


def _run(request_file: Path) -> None:
    request = json.loads(Path(request_file).read_text())
    out = Path(request["out"])
    _check_seal(request)
    if request["engine"] == "lane":
        _refuse_writes_under([Path(request["dataset_folder"]).parent])
    else:
        _refuse_writes_under([os.environ.get("BENCH_DATASETS"), Path(os.environ.get("BENCH_ASSIGNMENT", "")).parent
                              if os.environ.get("BENCH_ASSIGNMENT") else None])
    if request["engine"] == "lane":
        res = _run_lane(request)
        outcome = dict(engine="lane", family=request["family"], cell=request["cell"], dataset=request["dataset"],
                       reference_rows=request["reference_rows"], fixed_reference=request["fixed_reference"],
                       threads=request["threads"], gpu=request["gpu"], file=res["file"], sha256=_sha256(res["file"]),
                       seconds=res["seconds"], code=res["code"], **res["counts"])
        (out / OUTCOME).write_text(json.dumps(outcome, indent=1))
        return
    res = _run_bench(request)
    specs = load_specs()
    models = {m: dict(configuration=specs[m].configuration if m in specs else m, file=f, sha256=_sha256(f))
              for m, f in res["files"].items()}
    outcome = dict(engine="bench", script=request["script"], construction=request["construction"],
                   arguments=request["arguments"], dataset=request["dataset"],
                   reference_rows=request["reference_rows"], refit_rows=REFIT_ROWS,
                   fixed_reference=request["fixed_reference"], threads=request["threads"], models=models,
                   runs=res["counts"]["runs"], blocks=res["counts"]["blocks"], calls=res["counts"]["blocks"],
                   columns_unlike_launch=res["counts"]["columns_unlike_launch"], seconds=res["seconds"],
                   script_seconds=res["script_seconds"], other_models_of_the_script=res["other_models_of_the_script"],
                   code=res["code"])
    (out / OUTCOME).write_text(json.dumps(outcome, indent=1))


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["run"]:
        _run(Path(argv[1]))
        return 0
    ap = argparse.ArgumentParser(prog="python -m ros2_anomaly.alarms.moving_reference")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--model")
    ap.add_argument("--dataset", choices=sorted(LAUNCH_DATASETS))
    ap.add_argument("--out")
    ap.add_argument("--reference-rows", type=int, default=REFERENCE_ROWS)
    ap.add_argument("--threads", type=int)
    ap.add_argument("--plan", help="the launch plan (needed by the lane models)")
    ap.add_argument("--extra-runs", help="JSON {run: [boot, machine, group]}: the runs of a test road, scored with the "
                                         "development runs (reproduce/test_road.py runs)")
    ap.add_argument("--seal", help="the seal of the launch, for extra runs of closed blocks")
    ap.add_argument("--fixed-reference", action="store_true",
                    help="score with the reference of the launch (first reference protocol), a bench model only")
    ap.add_argument("--gpu", type=int, help="the graphics card of a lane that runs on one")
    ap.add_argument("--column-set", default="S0",
                    help="the column set: S0 (the 13 columns of the launch, the default), S1, S2, S3 or S4")
    ap.add_argument("--datasets", help="the folder of the per-machine datasets rebuilt from the deposit (<folder>/<dataset>); "
                                       "by default the active root of the launch registry")
    ap.add_argument("--fold-assignment", help="the fold assignment (default: configs/launch/fold_assignment.json with "
                                              "--datasets, the one of the runs folder of the launch without)")
    a = ap.parse_args(argv)
    if a.list:
        for s in load_specs().values():
            print(f"{s.name}\t{s.configuration}\t{s.family}\t{s.status}\t{s.reason or ''}")
        return 0
    if not (a.model and a.dataset and a.out):
        ap.error("--model, --dataset and --out are needed")
    extra = None
    if a.extra_runs:
        extra = {r: v for r, v in json.loads(Path(a.extra_runs).read_text()).items() if v[1] == a.dataset}
    spec = load_specs()[a.model]
    dataset = launch_dataset(a.dataset, Path(a.datasets) if a.datasets else None,
                             Path(a.fold_assignment) if a.fold_assignment else None)
    if a.fixed_reference:
        if spec.family != "bench":
            ap.error("--fixed-reference is for a bench model")
        o = score_script([spec], dataset, Path(a.out), reference_rows=a.reference_rows, threads=a.threads,
                         fixed_reference=True, extra_runs=extra, seal=Path(a.seal) if a.seal else None,
                         column_set=a.column_set)[spec.name]
    else:
        o = score_model(spec, dataset, Path(a.out), reference_rows=a.reference_rows, threads=a.threads,
                        gpu=a.gpu, plan=Path(a.plan) if a.plan else None, extra_runs=extra,
                        seal=Path(a.seal) if a.seal else None, column_set=a.column_set)
    print(json.dumps(dataclasses.asdict(o), default=str, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
