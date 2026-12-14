"""MLFLOW TRACKING OF THE FINAL LAUNCH: one MLflow run per cell, from the worker and from the bench.

It is used by orchestration/worker.py (after the cell has written its npz and its row) and by bench/measurement_bench.write (after the file). The metrics are added later, once the meter and the attribution are done, by tracking/mlflow_metrics.py, which finds the run again from the cell signature.

FOUR RULES, and they are the design:
1. OFF BY DEFAULT. On only with MLFLOW_LAUNCH=1 in the environment; when off, this module does not import mlflow and the worker runs exactly as without it.
2. AN MLFLOW ERROR NEVER STOPS A CELL. Every call is inside a try and inside a thread with a time limit (MLFLOW_LAUNCH_TIME_S, default MAX_TIME_S, 600 s): the error is written to stderr, which is the cell log, and the cell goes on. A wrong URI costs a message, not a cell.
3. MLFLOW TOUCHES NEITHER THE SCORE NOR THE FILE. It is called after the npz and the ledger row are written, and they are only read: the npz goes among the artifacts by reference (see log_run).
4. TRACKING ONLY, NO TRACING: explicit client (MlflowClient), no global mlflow state, telemetry off.

Where it writes: MLFLOW_TRACKING_URI, default config.MLFLOW_URI (in the launch http://127.0.0.1:5000, the SQLite server of mlflow_server.py). One experiment per wave ("wave/<wave>") or per bench script ("bench/<script>"); MLFLOW_EXPERIMENT overrides it (used by the tests).

What it puts in every run:
  params     model, full configuration (cell fields, hyperparameters, judgement, call), rule and point if
             present, protocol, dataset, folds and their assignment, seed or seeds, code_md5 (the
             plan/engine fingerprint written in the cell), md5_dataset
  tags       signature (the one of the ledger row, i.e. of the subcell when there is one), supercell_signature,
             wave, machine, outcome, score_file (the npz files, absolute paths), source, md5 of the
             worker or bench files that the cell fingerprints do not cover
  metrics    only the cost of the cell (duration, cpu, memory); the measurements are written by
             mlflow_metrics.py
  artifacts  the score npz files, the cell file (cell.json) and the fold assignment

The MLflow experiment, run, tag, parameter, metric and artifact names, the texts written into MLflow (experiment and run descriptions) and the file layout of the store are an interface, and so are the keyword parameters of from_worker and from_bench, which orchestration/worker.py and bench/measurement_bench.py pass by name.
"""
from __future__ import annotations

import hashlib
from urllib.parse import urlparse
import json
import math
import os
import re
import socket
import sys
import threading
import time
import traceback
from pathlib import Path

from ros2_anomaly.config import CAMPAIGN_DIR, LAUNCH_MLFLOW_DIR, LAUNCH_REGISTRY_FILE, MLFLOW_URI, RUNS_DIR

DEFAULT_URI = MLFLOW_URI
STORE_DIR = LAUNCH_MLFLOW_DIR
MAX_TIME_S = 600.0     # The server is local: the time limit only guards against a stopped server
VERSION = "trace_mlflow_20261102 v2"

# MLflow limits (mlflow/utils/validation.py): beyond them, the call fails
MAX_PARAM_VALUE = 6000
MAX_TAG_VALUE = 8000
MAX_KEY = 250
PARAMS_BATCH = 100
METRICS_BATCH = 1000

# the cell keys that are not configuration (output paths, load, cost estimate) or that are long lists
# already in the cell file among the artifacts
NON_PARAMS = {"call", "subcells", "fields", "boots", "judged_runs", "load_at_start",
              "estimated_cost_s", "source_cost", "max_time_s", "depends_from"}
CALL_NON_PARAMS = {"perrun_dir", "perrun_csv", "out"}

_CLIENT = None
_EXPERIMENTS: dict[str, str] = {}
_TIMED_OUT = False            # a call that timed out switches off the following ones of the same process


def enabled() -> bool:
    return os.environ.get("MLFLOW_LAUNCH") == "1"


def in_test_mode() -> bool:
    """PERIMETER_TEST_MODE=1 (perimeter.in_test_mode): every run then carries the tag trial=1."""
    return os.environ.get("PERIMETER_TEST_MODE", "") == "1"


def uri() -> str:
    return os.environ.get("MLFLOW_TRACKING_URI") or DEFAULT_URI


def warn(msg: str) -> None:
    """Into the cell log (stderr), never an exception."""
    try:
        print(f"MLFLOW: {msg}", file=sys.stderr, flush=True)
    except Exception:
        pass


# ------------------------------------------------------------------ client and experiments

def prepare_environment() -> None:
    """Before any import of mlflow: telemetry and hints off; for an http URI few and short retries, because the
    defaults (7 retries, 120 s) would hold the cell still; for a file URI the explicit permission, because since
    mlflow 3.x the file backend is «in maintenance» and without MLFLOW_ALLOW_FILE_STORE the FileStore refuses to
    start. The sqlite backend would need sqlalchemy, which mlflow-skinny does
    not ship."""
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    os.environ.setdefault("DO_NOT_TRACK", "true")
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    os.environ.setdefault("MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT", "true")
    u = uri()
    if u.startswith(("http:", "https:")):
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "4")     # The server is local: if it is slow we wait
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "30")
    if u.startswith("file:") or "://" not in u:
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")


def client():
    """The client, one per process."""
    global _CLIENT
    if _CLIENT is None:
        prepare_environment()
        from mlflow.tracking import MlflowClient                # noqa: PLC0415
        _CLIENT = MlflowClient(tracking_uri=uri())
    return _CLIENT


def experiment(name: str) -> str:
    """The id of the experiment, created if missing. Two workers creating it together: whoever loses the race
    reads it again."""
    if name in _EXPERIMENTS:
        return _EXPERIMENTS[name]
    c = client()
    e = c.get_experiment_by_name(name)
    if e is None:
        try:
            eid = c.create_experiment(name)
        except Exception:
            e = c.get_experiment_by_name(name)
            if e is None:
                raise
            eid = e.experiment_id
    else:
        eid = e.experiment_id
    try:
        c.set_experiment_tag(eid, "mlflow.note.content", experiment_description(name))   # Description column
    except Exception:                                           # noqa: BLE001
        pass
    _EXPERIMENTS[name] = eid
    return eid


def experiment_description(name: str) -> str:
    """What an experiment holds, in plain words. The texts are written into MLflow (the Description
    column of the experiment)."""
    fixed = {"launch/cells": "One run per cell of the plan: outcome, duration, log, training curves of Network A, Network B and family C.",
             "launch/plan": "The plan of the launch: all the cells and the sha256 that fixes them.",
             "launch/machine": "CPU, memory, GPU and disks of the server during the launch.",
             "launch/downstream": "The final steps of every dataset: meter, metrics, selection."}
    if name in fixed:
        return fixed[name]
    m = re.match(r"wave/single_launch_orc_(.+?)_(simulation|tiago_pro|tiago|two_robots|all_three)(_P1)?$", name)
    if m:
        pr = "P1, reference from the baseline" if m.group(3) else "P0, reference from the clean stretch of the run"
        return (f"Lane {m.group(1)} of the orchestrator on {m.group(2)}, {pr}. One parent row per model, with the folds and the "
                "repeats inside. The result metrics arrive after the meter of the dataset.")
    if name.startswith("bench/"):
        return f"Bench models, script {name[6:]}. One parent row per model and dataset, with the folds and the repetitions inside."
    return name


# ------------------------------------------------------------------ values

def _key(k) -> str:
    return re.sub(r"[^A-Za-z0-9_\-. /:]", "_", str(k))[:MAX_KEY]


def _text(v, limit: int) -> str:
    if isinstance(v, (dict, list, tuple, set)):
        s = json.dumps(v if not isinstance(v, set) else sorted(v), ensure_ascii=False, default=str,
                       sort_keys=isinstance(v, dict))
    else:
        s = str(v)
    if len(s) > limit:
        # The tail is part of the value written into MLflow, and its length decides where the value is cut: the English
        # tail has the length of the one the launch wrote, so the cut falls at the same character.
        tail = " ...[truncated: the whole value is kept in the cell file]"
        s = s[:limit - len(tail)] + tail
    return s


def _number(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    v = float(v)
    return v if math.isfinite(v) else None


def md5_file(p) -> str | None:
    try:
        return hashlib.md5(Path(p).read_bytes()).hexdigest()
    except Exception:
        return None


def md5_py_folder(d) -> str | None:
    """md5 of the *.py files of the folder only (not the .prima_* copies nor __pycache__), in name order."""
    try:
        h = hashlib.md5()
        for f in sorted(Path(d).glob("*.py")):
            h.update(f.name.encode())
            h.update(f.read_bytes())
        return h.hexdigest()
    except Exception:
        return None


def sha256_file(p) -> str | None:
    for attempt in range(6):             # errno 24 is transient: a null sha could not be checked any more
        try:
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for b in iter(lambda: f.read(1 << 20), b""):
                    h.update(b)
            return h.hexdigest()
        except FileNotFoundError:
            return None
        except OSError:
            time.sleep(2 * (attempt + 1))
        except Exception:
            return None
    return None


# ------------------------------------------------------------------ readable names of the points
# The operating point is a number of false alarms per hour. The four points of the launch have a fixed name (p1over6,
# p1over3, p1, p6); any other point is written p<point:g>. A key written as f"p{point:g}" (S.p0.333333 for 1/3) is
# unreadable and fragile, because 0.3333333333333333 and 0.333333 are the same thing only up to rounding: old_key and
# new_key translate between the two forms.
POINT_NAMES = ((1 / 6, "p1over6"), (1 / 3, "p1over3"), (1.0, "p1"), (6.0, "p6"))
POINT_TOLERANCE = 1e-4


def point_name(point_value) -> str:
    """1/6 -> p1over6, 1/3 -> p1over3, 1 -> p1, 6 -> p6; another point -> p<point:g>."""
    try:
        x = float(point_value)
    except (TypeError, ValueError):
        return f"p{point_value}"
    for v, n in POINT_NAMES:
        if abs(x - v) < POINT_TOLERANCE:
            return n
    return f"p{x:g}"


def point_from_name(name: str) -> float | None:
    """The inverse: p1over3 -> 0.333..., p0.333333 -> 0.333333, p1 -> 1.0."""
    n = str(name)
    for v, k in POINT_NAMES:
        if n == k:
            return v
    m = re.fullmatch(r"p(\d+(?:\.\d+)?(?:e-?\d+)?)", n)
    return float(m.group(1)) if m else None


_POINT_KEY_RE = re.compile(r"(^|\.)p(\d+\.\d+|\d+)(?=\.|$)")


def new_key(key: str) -> str:
    """A metric key written with the numeric name of the point (S.p0.333333.meter.catches) under the fixed name
    (S.p1over3.meter.catches). Keys with a fixed name, and p1 and p6, stay as they are. Only the first segment p<number>
    after the rule is translated."""
    m = _POINT_KEY_RE.search(key)
    if not m:
        return key
    return key[:m.start(2) - 1] + point_name(float(m.group(2))) + key[m.end(2):]


def old_key(key: str) -> str:
    """The inverse: S.p1over3.meter.catches -> S.p0.333333.meter.catches (the f"p{x:g}" form)."""
    for v, n in POINT_NAMES:
        key = re.sub(rf"(^|\.){n}(?=\.|$)", lambda m, v=v: f"{m.group(1)}p{v:g}", key, count=1)
    return key


def read_metric(metrics: dict, key: str):
    """The value of `key` (new name) from a dict of metrics of a run (run.data.metrics), old or new as it may be.
    None if it is not there."""
    for k in (key, new_key(key), old_key(key)):
        if k in metrics:
            return metrics[k]
    return None


def key_base(rule, point_value) -> str:
    return f"{rule}.{point_name(point_value)}"


# the columns of the meter table (E12, E13, event_metrics.evaluate_cell) with the name they have in the runs
SHORT_CLASS = {"Step": "step", "Broken Correlation": "broken_correlation", "Slow Drift": "slow_drift"}
MEASURE_RENAMES = {"crossed_false_alarms": "false_alarms_per_hour", "beyond": "catches_beyond_chance"}


def meter_measure_name(k: str) -> str:
    for cl, c in SHORT_CLASS.items():
        k = k.replace(cl, c)
    return MEASURE_RENAMES.get(k, k)


# ------------------------------------------------------------------ fields common to every run
# Every run (cell, bench, registry, selection, pass, history) carries the same fields, so that a search by fold,
# seed, repeat, dataset or registry finds everything. Empty ("") when the field is not known: an absent field and
# an empty field are told apart, and the empty one says that it was looked for.
# _PACKAGE_DIR, BENCH_CODE and NAME_FREE_CODE are code, never data: the code folders whose md5 goes into the tags
# (the bench runs and the test-mode fallback of code_fingerprint) and the root of CODE_FILES. The reference values
# of those md5 belong to the English code.
_PACKAGE_DIR = Path(__file__).resolve().parents[1]
BENCH_CODE = _PACKAGE_DIR / "bench"
NAME_FREE_CODE = _PACKAGE_DIR / "detectors" / "name_free"
DEFAULT_REGISTRY = LAUNCH_REGISTRY_FILE     # config location; LAUNCH_REGISTRY overrides it (registry_file)
ATTRIBUTION_MODES = ("five_folds", "boot")
_FINGERPRINT: dict = {}


def registry_file() -> Path:
    return Path(os.environ.get("LAUNCH_REGISTRY") or DEFAULT_REGISTRY)


def registry_fingerprint() -> dict:
    """sha256 of the launch registry file (LAUNCH_REGISTRY or config.LAUNCH_REGISTRY_FILE), "" if it is missing.
    If the registry declares a fingerprint of its own (key sha256 or fingerprint at the top), it goes alongside."""
    f = registry_file()
    sha = sha256_file(f) if f.is_file() else None
    declared = ""
    if sha:
        try:
            j = json.loads(f.read_text())
            if isinstance(j, dict):
                declared = str(j.get("sha256") or j.get("fingerprint") or "")
        except Exception:
            pass
    return {"launch_registry": sha or "", "launch_registry_file": str(f) if sha else "",
            "declared_launch_registry": declared}


class CodeFingerprintMismatch(SystemExit):
    """In the launch (without PERIMETER_TEST_MODE=1) the code fingerprint is not the one frozen in the registry."""


def frozen_fingerprint() -> str:
    """The only key of comparison: code_fingerprint.sha256 of the launch registry, if its state is frozen."""
    try:
        reg = json.loads(registry_file().read_text()) if registry_file().is_file() else {}
        c = (reg.get("code_fingerprint") or {}) if isinstance(reg, dict) else {}
    except Exception:                                             # noqa: BLE001
        return ""
    return str(c.get("sha256") or "") if c.get("state") == "frozen" else ""


class FingerprintNotFrozen(SystemExit):
    """In the launch (without PERIMETER_TEST_MODE=1) the launch registry has no frozen code fingerprint."""


def require_fingerprint() -> dict:
    """To be called at the start of every step of the launch (meter, selection, metrics), before any work.
    Outside test mode: a registry without a frozen fingerprint -> FingerprintNotFrozen; a different fingerprint ->
    CodeFingerprintMismatch. In test mode the same becomes a warning
    on stderr."""
    if not frozen_fingerprint():
        msg = (f"launch registry {registry_file()} without a frozen code fingerprint: the launch is valid only "
               "after `python -m ros2_anomaly.orchestration.launch.perimeter fingerprint --write`")
        if not in_test_mode():
            raise FingerprintNotFrozen(msg)
        print(f"TEST MODE WARNING: {msg}", file=sys.stderr, flush=True)
    return code_fingerprint()


class CodeFingerprintMissing(RuntimeError):
    """perimeter.code_fingerprint does not import and we are not in test mode (PERIMETER_TEST_MODE=1): in the launch
    there is no fallback to the non-recursive md5."""


def _recursive_fingerprint():
    """perimeter.code_fingerprint (recursive sha256 of the *.py files of the launch code, without the .prima_*
    copies and __pycache__): the same fingerprint that `perimeter fingerprint --write` freezes in the registry. Lazy
    import: with MLflow off this module does not read the perimeter."""
    try:
        from ros2_anomaly.orchestration.launch import perimeter as _P   # noqa: PLC0415
        f = _P.code_fingerprint
    except Exception as e:                                        # noqa: BLE001
        return None, f"{type(e).__name__}: {e}"
    if not callable(f):
        return None, "perimeter.code_fingerprint is not a function"
    return f, None


def code_fingerprint() -> dict:
    """Fingerprint of the code (once per process): the one of perimeter.code_fingerprint, the recursive sha256 of
    the *.py files of the launch code. The keys code_fingerprint and as_code_fingerprint are read by measurement_bench.
    Alongside: the fingerprint frozen in the launch registry, if there is one, and whether it matches. If
    perimeter.code_fingerprint is missing: in test mode (PERIMETER_TEST_MODE=1) the non-recursive md5 of the three code
    folders is used instead and the field as_code_fingerprint says so; in the launch it is an error
    (CodeFingerprintMissing). The values of as_code_fingerprint are written into MLflow."""
    if not _FINGERPRINT:
        f, why = _recursive_fingerprint()
        if f is not None:
            fp = f()
            parts = {f"sha256_{k}": v for k, v in sorted((fp.get("per_root") or {}).items())}
            _FINGERPRINT.update(parts, code_fingerprint=fp["sha256"], fingerprint_code_n_file=fp.get("n_file"),
                                as_code_fingerprint="recursive sha256 of perimeter.code_fingerprint (the *.py of the "
                                                     "orchestrator, the bench and name_free_N, without .prima_* and __pycache__)")
        elif os.environ.get("PERIMETER_TEST_MODE", "") == "1":
            parts = {"orchestrator_md5": md5_py_folder(_PACKAGE_DIR / "orchestration"), "bench_md5": md5_py_folder(BENCH_CODE),
                     "name_free_md5": md5_py_folder(NAME_FREE_CODE)}
            h = hashlib.md5()
            for k in sorted(parts):
                h.update(f"{k}={parts[k]};".encode())
            _FINGERPRINT.update(parts, code_fingerprint=h.hexdigest(),
                                as_code_fingerprint=f"TRIAL FALLBACK, perimeter.code_fingerprint missing ({why}): "
                                                     "non-recursive md5 of the *.py of the three folders")
        else:
            raise CodeFingerprintMissing(
                f"perimeter.code_fingerprint not available ({why}): in the launch the code fingerprint is the "
                "recursive sha256 of the perimeter, the md5 fallback is allowed only with PERIMETER_TEST_MODE=1")
        frozen = frozen_fingerprint()
        _FINGERPRINT.update(registry_code_fingerprint=frozen or "not frozen",
                            fingerprint_code_equal_to_registry=str(frozen == _FINGERPRINT["code_fingerprint"]) if frozen else "")
        if frozen and frozen != _FINGERPRINT["code_fingerprint"] and not in_test_mode():
            fp = dict(_FINGERPRINT)
            _FINGERPRINT.clear()
            raise CodeFingerprintMismatch(
                f"code fingerprint {fp['code_fingerprint']} differs from the one frozen in the launch registry "
                f"{frozen} ({registry_file()}): in the launch the cell does not start (refreeze with `python -m "
                "ros2_anomaly.orchestration.launch.perimeter fingerprint --write` only if the change is wanted)")
    return dict(_FINGERPRINT)


def md5_manifest(ds_dir) -> str:
    return (md5_file(Path(ds_dir) / "manifest.json") if ds_dir else None) or ""


def _first(sources, *names):
    for n in names:
        v = _find_key(sources, n)
        if v is not None:
            return v
    return ""


def common_fields(*, sources: list, ds_dir=None, attribution_mode: str | None = None) -> dict:
    """fold, seed, repeat, md5 of the manifest of the dataset, sha256 of the launch registry, code fingerprint,
    attribution mode. `sources` are dicts in order of precedence (subcell, cell, fields, info of the file...)."""
    fold = _first(sources, "fold", "judged_folds", "judged_fold")
    # The attribution mode is stated by whoever calibrated the threshold, that is the output of the launch meter
    # (mlflow_metrics --mode launch), never by the environment: MLFLOW_MODE_ATTRIBUTION stays only as the intention
    # declared when the cell ran, in the tag declared_attribution_mode.
    mode = attribution_mode or ""
    if mode and mode not in ATTRIBUTION_MODES:
        mode = f"unknown:{mode}"
    declared = os.environ.get("MLFLOW_MODE_ATTRIBUTION") or ""
    return dict(fold=fold, seed=_first(sources, "seed", "seed", "seeds"),
                repetition=_first(sources, "repetition", "repl", "rep", "replica"),
                md5_manifest_dataset=md5_manifest(ds_dir), attribution_mode=mode,
                declared_attribution_mode=declared,
                **registry_fingerprint(), **code_fingerprint())


def _with_common(par: dict, tag: dict, common: dict) -> None:
    """The common fields as tags (always) and as params (if the param is not already there with a value of the
    configuration: the configuration wins)."""
    for k, v in common.items():
        tag[k] = v
        if k in ("fold", "seed", "repetition", "md5_manifest_dataset", "launch_registry",
                 "code_fingerprint", "attribution_mode") and par.get(k) in (None, ""):
            par[k] = v


# ------------------------------------------------------------------ the protected write

def _protected(name: str, work, verbose: bool = True):
    """Run `work(outcome)` in a thread with a time limit and inside a try. Return the outcome dict (with "error"
    if it failed) or None if the thread timed out. After the first timeout the process stops trying (a breaker): a
    supercell with N subcells towards a stopped server would cost N times the time limit, and the second attempt
    has no reason to go better than the first."""
    global _TIMED_OUT
    if _TIMED_OUT:
        if verbose:
            warn(f"{name}: skipped, an earlier call of this process timed out towards {uri()}")
        return None
    outcome: dict = {}

    def body():
        try:
            work(outcome)
        except BaseException as e:                              # noqa: BLE001
            outcome["error"] = f"{type(e).__name__}: {e}"
            outcome["trace"] = traceback.format_exc(limit=4)

    try:
        limit = float(os.environ.get("MLFLOW_LAUNCH_TIME_S", MAX_TIME_S))
    except ValueError:
        limit = MAX_TIME_S
    thread = threading.Thread(target=body, name="trace_mlflow", daemon=True)
    thread.start()
    thread.join(limit)
    if thread.is_alive():
        _TIMED_OUT = True
        warn(f"{name} over {limit:.0f} s towards {uri()}: left behind, the cell goes on; "
             f"the following calls of this process are skipped")
        return None
    if "error" in outcome and verbose:
        warn(f"{name} not logged in {uri()} ({outcome['error'][:300]}); the cell goes on\n"
             f"{outcome.get('trace', '')}")
    return outcome


FINAL_STATES = ("FINISHED", "FAILED", "KILLED")


_DESCRIPTIONS: dict = {}


def model_description(model) -> dict:
    """Readable name from the catalogue (model_descriptions.json in the runs folder of the campaign),
    by key or by the longest prefix."""
    if not _DESCRIPTIONS:
        try:
            _DESCRIPTIONS.update(json.loads((RUNS_DIR / "model_descriptions.json").read_text()))
        except OSError:
            return {}
    m = str(model or "")
    while m:
        if m in _DESCRIPTIONS:
            return _DESCRIPTIONS[m]
        n = re.sub(r"[_#@][^_#@]*$", "", m)
        if n == m:                      # With no separator left to remove we stop (it looped forever)
            break
        m = n
    return {}


def _field(params, tags, *keys):
    for k in keys:
        for d in (params, tags):
            v = d.get(k)
            if v not in (None, "", "None", "[]", "-"):
                return v
    return None


def _short_fold(v) -> str | None:
    n = re.findall(r"\d+", str(v)) if v is not None else []
    return "-".join(n) if n else None


def readable_name(params, tags, name) -> str:
    """«model · dataset · protocol · fold 0-1-3-4 · r2»: it reads well in the list of the runs."""
    m, ds = _field(params, tags, "model"), _field(params, tags, "dataset")
    if not m or not ds:
        return name
    pieces = [str(m), str(ds), str(_field(params, tags, "protocol") or "P0")]
    fo = _short_fold(_field(params, tags, "training_folds", "fold"))
    if fo:
        pieces.append(f"fold {fo}")
    r = _field(params, tags, "repetition")
    if r is not None:
        pieces.append(f"r{r}")
    return " · ".join(pieces)


def run_note(params, tags, status) -> str:
    """The description of the run, in plain words (mlflow.note.content, Description tab). The text is
    written into MLflow."""
    m = _field(params, tags, "model")
    d = model_description(m)
    lines = [f"**{d.get('name') or m}** (`{m}`)", ""]
    for label, k in (("Class", d.get("fault_class")), ("How it learns", d.get("mode")),
                     ("Dataset", _field(params, tags, "dataset")), ("Protocol", _field(params, tags, "protocol")),
                     ("Training folds", _short_fold(_field(params, tags, "training_folds", "fold"))),
                     ("Judged folds", _short_fold(_field(params, tags, "judged_folds"))),
                     ("Repetition", _field(params, tags, "repetition")),
                     ("Semi", _field(params, tags, "seeds", "seed")),
                     ("Hyperparameters", str(_field(params, tags, "hyperparameters") or "")[:300] or None),
                     ("Script", _field(params, tags, "script", "modulo")), ("Outcome", status)):
        if k not in (None, ""):
            lines.append(f"- {label}: {k}")
    pr = str(_field(params, tags, "protocol") or "P0")
    lines += ["", {"P0": "P0: the reference is the initial clean stretch of the judged run.",
                   "P1": "P1: the reference is the baseline, a separate clean session."}.get(pr, pr),
              "", "**Metrics**, when the meter of the dataset is done, per rule (S, K23, K36, CU or G) and point "
              "(p1over3 = 1/3 false alarm per hour):",
              "- `step_catches`, `bc_catches`: faults caught beyond chance", "- `step_att`, `bc_att`: caught, with the right node among the first 5",
              "- `sd_A10`: saturations warned at least 10 minutes before", "- `false_alarms_per_hour`: false alarms per hour",
              "", "**Curves**: `curve/...` is the loss per epoch or per step, where the model trains."]
    return "\n".join(lines)


def plain_metrics(summary: dict) -> dict:
    """The same names for all the models, without the code of the configuration: they compare in a
    column and in the charts."""
    names = {"step.catches_beyond_chance": "step_catches", "broken_correlation.catches_beyond_chance": "bc_catches",
             "step.att_proc_K5_beyond_chance": "step_att", "broken_correlation.att_proc_K5_beyond_chance": "bc_att",
             "slow_drift.A10_beyond_chance": "sd_A10", "judgement.false_alarms_per_hour": "false_alarms_per_hour"}
    out = {}
    for k, v in summary.items():
        m = re.match(r"launch\..+?\.([A-Za-z0-9]+)\.(p[0-9a-z]+)\.all\.(.+)$", k)
        if m and m.group(3) in names and m.group(2) in ("p1over3", "p1"):
            out[f"{m.group(2)}/{m.group(1)}/{names[m.group(3)]}"] = v
    return out


def _parent(c, eid, params, tags) -> str | None:
    """Nested runs: the parent is (model, dataset, protocol), the children the folds and the repeats.
    Same experiment, as the nested view wants. One parent only across many processes: a lock and a file with its
    id (in the madri folder of the local MLflow store)."""
    m, ds = _field(params, tags, "model"), _field(params, tags, "dataset")
    if not m or not ds or not uri().startswith("http"):
        return None
    pr = _field(params, tags, "protocol") or "P0"
    import fcntl                                                # noqa: PLC0415
    k = hashlib.sha256(f"{eid}|{m}|{ds}|{pr}".encode()).hexdigest()[:32]
    d = Path(os.environ.get("LAUNCH_MLFLOW_DIR") or STORE_DIR) / "parents"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / f"{k}.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        f = d / f"{k}.txt"
        if f.is_file():
            return f.read_text().strip()
        x = model_description(m)
        r = c.create_run(eid, run_name=f"{m} · {ds} · {pr}", tags={
            "mlflow.note.content": f"**{x.get('name') or m}**: all the runs of this model on {ds}, {pr}. Open the row for the "
                                   "folds and the repetitions.", "parent": "1", "model": str(m), "dataset": str(ds), "protocol": str(pr)})
        c.set_terminated(r.info.run_id, "FINISHED")
        f.write_text(r.info.run_id)
        return r.info.run_id


def read_curves(folder, maximum=300) -> list:
    """The training curves (curve.jsonl of the cell, one line per step): [(key, value, step)]."""
    f = Path(folder) / "curve.jsonl"
    per, out = {}, []
    if f.is_file():
        for line in f.read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            for k, v in r.items():
                if k not in ("name", "step") and _number(v) is not None:
                    per.setdefault(_key(f"curve/{r['name']}/{k}"), []).append((int(r["step"]), float(v)))
    for k, v in per.items():
        stride = max(1, len(v) // maximum)
        out += [(k, x, p) for p, x in v[::stride]]
    return out


def log_run(*, experiment_name: str, run_name: str, params: dict, tags: dict,
            metrics: dict | None = None, artifacts: list | None = None,
            json_artifacts: dict | None = None, text_artifacts: dict | None = None,
            status: str = "FINISHED", verbose: bool = True, common=None, curves: list | None = None) -> str | None:
    """A complete run, closed with `status` (FINISHED, or FAILED and KILLED for the failed and interrupted cells).
    Return the run id or None; it never raises and never lasts more than MLFLOW_LAUNCH_TIME_S seconds (the thread
    is left behind and dies with the process). `text_artifacts` {name: text} go as text files (the text of the
    error of a failed cell). `common` is a function without arguments that returns the common fields
    (common_fields): it is called INSIDE the thread, because the code fingerprint reads a few hundred files and on
    a loaded disk can cost tens of seconds."""
    if status not in FINAL_STATES:
        status = "FAILED"
    outcome: dict = {}

    def work():
        rid = None
        try:
            if common is not None:
                try:
                    _with_common(params, tags, common() if callable(common) else dict(common))
                except Exception as e:                          # noqa: BLE001
                    tags["error_common_fields"] = f"{type(e).__name__}: {e}"
            if in_test_mode():
                tags["test_mode"] = "1"
            c = client()
            from mlflow.entities import Metric, Param, RunTag         # noqa: PLC0415
            eid = experiment(experiment_name)
            tg = {_key(k): _text(v, MAX_TAG_VALUE) for k, v in tags.items() if v is not None}
            tg["mlflow.note.content"] = _text(run_note(params, tags, status), MAX_TAG_VALUE)
            try:
                parent = _parent(c, eid, params, tags)
                if parent:
                    tg["mlflow.parentRunId"] = parent
            except Exception as e:                              # noqa: BLE001
                warn(f"parent run not created: {e!r}")
            r = c.create_run(eid, run_name=_text(readable_name(params, tags, run_name), 250))
            rid = r.info.run_id
            pp = [Param(_key(k), _text(v, MAX_PARAM_VALUE))
                  for k, v in params.items() if v is not None]
            # keys equal after cleaning: the first wins, MLflow would reject two values
            seen, unique = set(), []
            for p in pp:
                if p.key not in seen:
                    seen.add(p.key)
                    unique.append(p)
            for i in range(0, len(unique), PARAMS_BATCH):
                c.log_batch(rid, params=unique[i:i + PARAMS_BATCH])
            tt = [RunTag(k, v) for k, v in tg.items()]
            for i in range(0, len(tt), PARAMS_BATCH):
                c.log_batch(rid, tags=tt[i:i + PARAMS_BATCH])
            now = int(time.time() * 1000)
            mm = [Metric(_key(k), x, now, 0) for k, v in (metrics or {}).items()
                  if (x := _number(v)) is not None]
            for i in range(0, len(mm), METRICS_BATCH):
                c.log_batch(rid, metrics=mm[i:i + METRICS_BATCH])
            mc = [Metric(k, x, now, p) for k, x, p in (curves or ())]    # Epochs and losses in the chart
            for i in range(0, len(mc), METRICS_BATCH):
                c.log_batch(rid, metrics=mc[i:i + METRICS_BATCH])
            ds_name, ds_md5 = _field(params, tags, "dataset"), _field(params, tags, "md5_dataset", "manifest_md5")
            if ds_name and ds_md5:                                 # The dataset declared in the run
                try:
                    from mlflow.entities import Dataset, DatasetInput, InputTag         # noqa: PLC0415
                    # The configuration of the data in the name, «tiago_pro · v1_launch · P1 · grezzo»
                    conf = [str(ds_name), _field(params, tags, "set", "metric_set"),
                            _field(params, tags, "protocol") or "P0", _field(params, tags, "representation")]
                    ds = Dataset(name=" · ".join(str(x) for x in conf if x), digest=str(ds_md5)[:36], source_type="local",
                                 source=str(params.get("dataset_folder") or ds_name))
                    c.log_inputs(rid, datasets=[DatasetInput(ds, [InputTag("mlflow.data.context", "launch")])])
                except Exception as e:                          # noqa: BLE001
                    warn(f"dataset not declared: {e!r}")
            references = []                 # The npz by reference, never the copy
            for a in artifacts or ():
                if isinstance(a, tuple):
                    p, sub = a
                else:
                    p, sub = a, None
                if p and Path(p).is_file():
                    if sub == "scores" and str(p).endswith(".npz"):
                        q = Path(p).resolve()
                        references.append(dict(path=str(q), sha256=sha256_file(q), size=q.stat().st_size))
                    else:
                        c.log_artifact(rid, str(p), artifact_path=sub)
            if references:
                c.log_text(rid, json.dumps(references, indent=1), "scores/references.json")
            for name, obj in (json_artifacts or {}).items():
                c.log_text(rid, json.dumps(obj, ensure_ascii=False, default=str, indent=1), name)
            for name, text in (text_artifacts or {}).items():
                c.log_text(rid, str(text), name)
            c.set_terminated(rid, status)
            outcome["run_id"] = rid
        except BaseException as e:                              # noqa: BLE001
            outcome["error"] = f"{type(e).__name__}: {e}"
            outcome["trace"] = traceback.format_exc(limit=4)
            if rid is not None:
                try:
                    client().set_terminated(rid, "FAILED")
                except BaseException:                           # noqa: BLE001
                    pass

    t0 = time.time()
    result = _protected(f"run {run_name!r}", lambda _e: work(), verbose=verbose)
    if result is None or "error" in outcome:
        if result is not None and "error" in outcome and verbose:
            warn(f"run {run_name!r} not logged in {uri()} ({outcome['error'][:300]}); the cell goes "
                 f"on\n{outcome.get('trace', '')}")
        return None
    if verbose:
        warn(f"run {outcome['run_id']} ({status}) logged in {uri()} ({time.time() - t0:.1f} s)")
    return outcome["run_id"]


# ------------------------------------------------------------------ from the worker

# The code files whose md5 goes into the tags of the runs (md5_worker, md5_run_step, ..., meter_md5), each with the
# file of the package it fingerprints. Code, never data. mlflow_metrics uses it too.
CODE_FILES = {"worker.py": "orchestration/worker.py", "run_step.py": "orchestration/run_step.py",
              "run_mechanisms.py": "orchestration/run_mechanisms.py", "meter.py": "evaluation/event_metrics.py",
              "trace_check.py": "orchestration/trace_check.py",
              "trace_mlflow.py": "tracking/mlflow_tracking.py", "attribution.py": "evaluation/attribution.py",
              "launch_meter.py": "orchestration/launch/meter.py"}


def _find_key(dicts, name):
    for d in dicts:
        if isinstance(d, dict) and d.get(name) not in (None, "", "-"):
            return d[name]
    return None


def cell_npz(*, cell: dict, below: dict | None, riga: dict, call: dict, outcomes: Path) -> list:
    """The score files the cell has just written, without guessing:
    Broken Correlation  <outcomes>/scores/<signature>.npz (worker._bc_meter_scores), path also in
                        result.meter.file;
    Slow Drift          <outcomes>/scores/<supercell signature>__<subcell signature>.npz (pipeline.evaluate_slow_drift,
                        contract point 4), or <signature>__*.npz if the cell has no real subcells;
    Step and lanes      <out>/meter_scores*.npz (run_step, the name-free lane, run_mechanisms)."""
    found = []
    res = riga.get("result") or {}
    m = res.get("meter")
    if isinstance(m, dict) and str(m.get("file", "")).endswith(".npz"):
        found.append(Path(m["file"]))
    base = Path(call["perrun_csv"]).parent.parent if call.get("perrun_csv") else (
        Path(call["perrun_dir"]).parent if call.get("perrun_dir") else Path(outcomes).resolve().parent)
    pdir = base / "scores"
    signature = riga.get("signature") or cell.get("signature")
    if below is not None:
        found.append(pdir / f"{cell['signature']}__{below['signature']}.npz")
    else:
        found.append(pdir / f"{signature}.npz")
        if cell.get("arm") == "slow_drift":
            found += sorted(pdir.glob(f"{signature}__*.npz"))
    out = res.get("out") or call.get("out")
    if out:
        found += sorted(Path(out).glob("meter_scores*.npz"))
    seen, result = set(), []
    for p in found:
        try:
            q = p.resolve()
        except Exception:
            continue
        if q.is_file() and q not in seen:
            seen.add(q)
            result.append(q)
    return result


_WORKER_MD5 = {}


FAILED_OUTCOMES = {"failed": "FAILED", "interrupted": "KILLED"}


def from_worker(*, cell: dict, below: dict | None, riga: dict, call: dict, outcomes, cell_file,
                trace: str | None = None) -> str | None:
    """One run per ledger row (one per subcell). It never raises.

    Failed cell: the same run with the same params and tags, closed FAILED (KILLED if interrupted), the
    text of the error and the traceback (`trace`) in error/error.txt; the npz files are looked for all the same
    (a supercell may have written some before dying) and their absence is not a warning."""
    if not enabled():
        return None
    try:
        failed = trace is not None or riga.get("outcome") in FAILED_OUTCOMES
        status = FAILED_OUTCOMES.get(riga.get("outcome"), "FAILED") if failed else "FINISHED"
        outcomes = Path(outcomes)
        folder = outcomes.resolve().parent
        wave = os.environ.get("MLFLOW_WAVE") or (
            folder.parent.name if folder.name == "outcomes" else folder.name)
        signature = str(riga.get("signature") or cell.get("signature"))
        fields = dict(cell.get("fields") or {})
        sub_fields = dict((below or {}).get("fields") or {})
        hyper = cell.get("hyperparameters")
        if isinstance(hyper, str):
            try:
                import ast                                       # noqa: PLC0415
                hyper = ast.literal_eval(hyper)
            except Exception:
                hyper = {"text": hyper}
        judgement = dict((below or {}).get("judgement") or {})

        par = {}
        for k, v in cell.items():
            if k not in NON_PARAMS:
                par[k] = v
        for k, v in fields.items():
            par.setdefault(k, v)
        for k, v in sub_fields.items():
            par[f"subcell.{k}"] = v
        if isinstance(hyper, dict):
            for k, v in hyper.items():
                par[f"hyper.{k}"] = v
        for k, v in judgement.items():
            par[f"judgement.{k}"] = v
        for k, v in call.items():
            if k not in CALL_NON_PARAMS:
                par[f"call.{k}"] = v
        # rule and point, if the configuration carries them (the voting Step has voting_rule, the meter its own)
        sources = [judgement, sub_fields, hyper if isinstance(hyper, dict) else {}, fields, cell, call]
        for name, alias in (("rule", ("rule", "voting_rule")), ("point_value", ("point_value", "alarms_per_hour"))):
            for a in alias:
                v = _find_key(sources, a)
                if v is not None:
                    par[name] = v
                    break
        par["seeds"] = cell.get("seed") if cell.get("seed") not in (None, "") else fields.get("seed")

        npz = cell_npz(cell=cell, below=below, riga=riga, call=call, outcomes=outcomes)
        if not npz and not failed:
            warn(f"cell {signature[:12]}: no score npz found, the run goes without")
        if not _WORKER_MD5:
            for f in ("worker.py", "run_step.py", "run_mechanisms.py", "meter.py",
                      "trace_check.py", "trace_mlflow.py"):
                _WORKER_MD5[f"md5_{f[:-3]}"] = md5_file(_PACKAGE_DIR / CODE_FILES[f])
        tag = dict(
            source="worker", wave=wave, machine=socket.gethostname(), signature=signature,
            supercell_signature=riga.get("supercell_signature") or (cell["signature"] if below else None),
            label=riga.get("label"), arm=cell.get("arm"), cell_type=cell.get("cell_type"),
            outcome=riga.get("outcome"), enters_in_table=riga.get("enters_in_table"),
            trace_check=riga.get("trace_check"), internal_condition=riga.get("internal_condition"),
            code_md5=cell.get("code_md5") or fields.get("code_md5"),
            md5_dataset=cell.get("md5_dataset") or fields.get("md5_dataset"),
            commit=fields.get("commit"), dirty_code=fields.get("dirty_code"),
            scheduler_version=cell.get("scheduler_version"), worker_version=riga.get("worker_version"),
            trace_version=VERSION, score_file=";".join(str(p) for p in npz),
            cell_file=str(Path(cell_file).resolve()), ledger=str(outcomes.resolve()),
            **_WORKER_MD5)
        met = {k: riga.get(k) for k in ("duration_s", "cell_duration_s", "cpu_s", "rss_peak_mb", "tokens")}

        art = [(p, "scores") for p in npz] + [(Path(cell_file), "cell")]
        div = cell.get("split_file") or fields.get("split_file")
        if div:
            art.append((Path(div), "fold_assignment"))
        ds_root, ds = cell.get("dataset_root") or fields.get("dataset_root"), cell.get("dataset")
        if ds_root and ds and (Path(ds_root) / str(ds) / "folds.json").is_file():
            art.append((Path(ds_root) / str(ds) / "folds.json", "fold_assignment"))
        fold = {k: cell.get(k) for k in ("fold", "training_folds", "judged_folds", "excluded_fold",
                                          "boots", "judged_runs")}
        ds_dir = Path(ds_root) / str(ds) if ds_root and ds else None
        sources = [sub_fields, judgement, hyper if isinstance(hyper, dict) else {}, cell, fields]
        texts = None
        if failed:
            # the same tags as a successful cell: those that the failed row does not have stay empty
            for k in ("enters_in_table", "trace_check", "internal_condition", "supercell_signature"):
                if tag.get(k) is None and (k != "supercell_signature" or below is not None):
                    tag[k] = ""
            tag["error"] = riga.get("error")
            tag["trace_hash"] = riga.get("trace_hash")
            # the content of the artifact error/error.txt
            texts = {"error/error.txt": f"outcome: {riga.get('outcome')}\nerror: {riga.get('error')}\n"
                                          f"trace_hash: {riga.get('trace_hash')}\n\n{trace or ''}"}
        name = str(riga.get("label") or signature[:12])
        return log_run(experiment_name=os.environ.get("MLFLOW_EXPERIMENT") or f"wave/{wave}",
                       run_name=name, params=par, tags=tag, metrics=met, artifacts=art,
                       json_artifacts={"fold_assignment/fold_of_cell.json": fold},
                       text_artifacts=texts, status=status, curves=read_curves(Path(npz[0]).parent) if npz else None,
                       common=lambda: launch_fold(common_fields(sources=sources, ds_dir=ds_dir), cell, npz))
    except Exception as e:                                  # noqa: BLE001
        warn(f"preparing the run failed ({type(e).__name__}: {e}); the cell goes on\n"
             f"{traceback.format_exc(limit=4)}")
        return None


def launch_fold(common: dict, cell: dict, npz) -> dict:
    """ONE convention for the fold tag of the cells of the launch, the same as the files and the bench
    runs (from_bench, «[0, 1, 2, 3, 4]»): the JSON list of training_folds of the npz if the cell trains on chosen
    folds, otherwise (fitted on the run) of judged_fold of the npz, that is all the k folds. The name in the plan
    ("launch/run", "launch/fa0-1-2-3") stays in the tag launch_fold. mlflow_metrics looks the run up with
    find_run(fold=(training_folds, judged_fold) of the npz), so the tag fold carries the folds, not the name in the plan.
    Without npz (failed cell) the list comes from launch_training_fold, or "" if fitted on the run."""
    f = str(cell.get("fold") or "")
    if cell.get("cell_type") != "launch" and not f.startswith("launch/"):
        return common
    out = dict(common, launch_fold=f)
    v = None
    launch = [Path(p) for p in (npz or ()) if str(p).endswith("__launch.npz") and Path(p).is_file()]
    if len(launch) == 1:
        import numpy as np                                     # noqa: PLC0415
        with np.load(launch[0], allow_pickle=False) as z:
            info = json.loads(str(z["info"]))
        v = info["training_folds"] if "training_folds" in info else info.get("judged_folds")
        if info.get("seed") is not None:   # «ins:0,1» as in the npz; the tag with the
            out["seed"] = info["seed"]     # first seed of the cell made find_run(seed=) fail in the metrics step downstream
    else:
        v = cell.get("launch_training_fold")
    out["fold"] = json.dumps(sorted(int(x) for x in v)) if v is not None else ""
    return out


# ------------------------------------------------------------------ from the bench

def from_bench(*, model: str, dataset: str, file_npz, info: dict, root_dataset=None,
               blocks: dict | None = None, script: str | None = None, error: str | None = None) -> str | None:
    """One run per bench file (model x dataset). The signature is the one in the info of the file
    (`<model>_<dataset>`), the same that mlflow_metrics.py reads back from the npz. It never raises.
    With `error` (the text of the exception and the traceback, from the bench wrapper) the run is closed FAILED,
    outcome "failed", the text in error/error.txt; the npz may be missing."""
    if not enabled():
        return None
    try:
        f = Path(file_npz).resolve()
        script = script or (sys.argv[0] if sys.argv and sys.argv[0] else "interactive")
        script_name = Path(script).stem or "interactive"
        bench = f.parent.parent if f.parent.name.endswith("_npz") else f.parent
        # the bench code lives in ros2_anomaly/bench
        bench_code = BENCH_CODE
        ds_dir = Path(root_dataset) / dataset if root_dataset else Path(str(info.get("dataset", "")))
        md5_ds = None
        try:
            h = hashlib.md5()
            for n in ("manifest.json", "folds.json"):
                h.update((ds_dir / n).read_bytes())
            md5_ds = h.hexdigest()
        except Exception:
            pass
        par = {k: v for k, v in info.items() if k not in ("signature",)}
        par.update(model=model, dataset=dataset, script=script_name, argv=" ".join(sys.argv[1:]),
                   seeds=info.get("seed"), rule=info.get("rule"), point_value=info.get("point_value"),
                   output=str(f.parent))
        for k, v in (blocks or {}).items():
            par[f"blocks_{k}"] = sorted(v) if isinstance(v, (set, list, tuple)) else v
        signature = str(info.get("signature") or f"{model}_{dataset}")
        tag = dict(source="bench", wave=f"bench/{script_name}", machine=socket.gethostname(),
                   signature=signature, outcome="ok", score_file=str(f), trace_version=VERSION,
                   code_md5=md5_py_folder(bench_code), md5_script=md5_file(script) if Path(script).is_file()
                   else None, meter_md5=md5_file(_PACKAGE_DIR / CODE_FILES["meter.py"]),
                   md5_dataset=md5_ds, md5_dataset_basis="md5 of manifest.json and folds.json of the dataset",
                   attribution=info.get("attribution"))
        if error is not None:
            tag.update(outcome="failed", error=(str(error).strip().splitlines() or [""])[-1][:500])

        cell = dict(model=model, dataset=dataset, script=str(Path(script).resolve()) if Path(script).exists()
                    else script, argv=sys.argv, signature=signature, file=str(f), info=info, blocks=blocks,
                    machine_class={k: os.environ.get(k) for k in ("BENCH_OUTPUT", "PRETRAINED_OUTPUT",
                                                             "OMP_NUM_THREADS", "CUDA_VISIBLE_DEVICES")})
        art = [(f, "scores")]
        if (ds_dir / "folds.json").is_file():
            art.append((ds_dir / "folds.json", "fold_assignment"))
        return log_run(experiment_name=os.environ.get("MLFLOW_EXPERIMENT") or f"bench/{script_name}",
                       run_name=f"{model} {dataset}", params=par, tags=tag, artifacts=art,
                       json_artifacts={"cell/bench_cell.json": cell},
                       text_artifacts={"error/error.txt": str(error)} if error is not None else None,
                       status="FAILED" if error is not None else "FINISHED",
                       common=lambda: common_fields(sources=[info], ds_dir=ds_dir))
    except Exception as e:                                  # noqa: BLE001
        warn(f"preparing the bench run failed ({type(e).__name__}: {e}); going on\n"
             f"{traceback.format_exc(limit=4)}")
        return None


# ------------------------------------------------------------------ for mlflow_metrics.py

def npz_signatures(info: dict) -> list:
    """The signatures to look up the run of an npz with: the subcell first (the Slow Drift ledger row carries the
    subcell signature), then the signature of the file."""
    out = []
    for k in ("subcell", "signature"):
        v = info.get(k)
        if v and str(v) not in out:
            out.append(str(v))
    return out


class RunNotFound(LookupError):
    """No run, or more than one, matches signature, file, seed, repeat and fold."""


def _as_list(v):
    if v is None:
        return None
    if isinstance(v, str):
        try:
            v = json.loads(v)
        except ValueError:
            return v.strip()
    if isinstance(v, (list, tuple)) or type(v).__name__ == "ndarray":
        return sorted(str(x) for x in v)
    return str(v)


# The runs of the final launch carry their tags under the names the launch code wrote. With the private part of the
# name table (AUSCULT_LEGACY_NAMES) those runs are read under the public names: the legacy name of a tag comes from the
# table, never from this module. Without the private table only the public names are read.
TAG_KIND = "launch_key_or_value"
RUN_TAGS = ("signature", "score_file", "seed", "repetition", "fold")


def legacy_tag(name: str) -> str:
    """The name under which the launch wrote the tag `name` (the name itself without the private table)."""
    from ros2_anomaly.data import names  # noqa: PLC0415
    return names.legacy(TAG_KIND, name)


def public_tags(tags: dict) -> dict:
    """The tags of a run under their public names (a run of the launch store has them under their legacy names)."""
    out = dict(tags)
    for name in RUN_TAGS:
        old = legacy_tag(name)
        if name not in out and old != name and old in tags:
            out[name] = tags[old]
    return out


def run_index() -> dict:
    """{signature: [run]} of the whole store, one read per process. On the file
    store every search_runs reads all the runs (14.6 s with 3,222 runs, measured): with one search per file the
    metrics pass of the launch would never end. mlflow_metrics computes it once and passes it to find_run."""
    if uri().startswith("http"):       # On the database the search by signature is fast, no index needed
        return None
    c = client()
    eids = [e.experiment_id for e in c.search_experiments()]
    out, tok = {}, None
    while eids:
        batch = c.search_runs(eids, max_results=50000, page_token=tok)
        for r in batch:
            out.setdefault(public_tags(r.data.tags).get("signature"), []).append(r)
        tok = getattr(batch, "token", None)
        if not tok:
            break
    return out


def _reference_sha(run, file_npz) -> str | None:
    """The sha that the run recorded for that file (scores/references.json, file store)."""
    try:
        d = Path(urlparse(str(run.info.artifact_uri)).path)
        for x in json.loads((d / "scores" / "references.json").read_text()):
            if str(Path(x["path"]).resolve()) == str(file_npz):
                return x.get("sha256")
    except Exception:                                       # noqa: BLE001
        return None
    return None


def find_run(signatures: list, file_npz=None, *, seed=None, repeat=None, fold=None, index=None):
    """The run of a cell: only FINISHED runs, with the tag signature among `signatures` (in
    order of precedence: the subcell first), that name `file_npz` among their score_file and, if given, have the
    same seed, repeat and fold (fold: a list or a text, compared as sets; `fold` may be a tuple of alternatives).
    None: RunNotFound. More than one (a cell redone): the run whose reference has
    the sha of the file as it is now wins; with the same bytes the most recent; if none has it, RunNotFound."""
    c = client()
    eids = [e.experiment_id for e in c.search_experiments()]
    if not eids or not signatures:
        raise RunNotFound(f"no run: {'no experiment' if not eids else 'no signature'}")
    q = str(Path(file_npz).resolve()) if file_npz is not None else None
    fold_alternatives = None
    if fold is not None:
        fold_alternatives = [_as_list(x) for x in fold] if isinstance(fold, tuple) else [_as_list(fold)]

    def good(r):
        t = public_tags(r.data.tags)
        if getattr(r.info, "status", None) != "FINISHED":
            return False
        if q is not None and q not in (t.get("score_file") or "").split(";"):
            return False
        if seed is not None and str(t.get("seed", "")).strip() != str(seed).strip():
            return False
        if repeat is not None and str(t.get("repetition", "")).strip() != str(repeat).strip():
            return False
        if fold_alternatives is not None and _as_list(t.get("fold")) not in fold_alternatives:
            return False
        return True

    seen = 0
    for f in signatures:                  # tags allow neither IN nor OR: one search per signature
        runs, tok = list((index or {}).get(f, ())), None
        for tag in (dict.fromkeys(("signature", legacy_tag("signature"))) if index is None else ()):
            tok = None
            while True:
                batch = c.search_runs(eids, filter_string=f"tags.{tag} = '{f.replace(chr(39), '')}'",
                                      max_results=1000, page_token=tok)
                runs += [r for r in batch if public_tags(r.data.tags).get("signature") == f]
                tok = getattr(batch, "token", None)
                if not tok:
                    break
        seen += len(runs)
        candidates = [r for r in runs if good(r)]
        if len(candidates) == 1:
            return candidates[0]
        if len(candidates) > 1:
            current = sha256_file(q) if q is not None else None
            same = [r for r in candidates if current and _reference_sha(r, q) == current]
            if same:
                return max(same, key=lambda r: r.info.start_time or 0)
            raise RunNotFound(f"{len(candidates)} FINISHED runs with signature {f} and the same file, seed, repeat and "
                              f"fold ({[r.info.run_id for r in candidates][:4]}), and none with its sha: ambiguous, no "
                              "choice")
    raise RunNotFound(f"no FINISHED run with a signature in {signatures} that matches file, seed, repeat and fold "
                      f"({seen} runs with those signatures in all)")


# ------------------------------------------------------------------ the runs of the launch
# Launch registry, fixed selection, passes of the meter: one dated run each, in the experiment "launch/<what>", with
# the file among the artifacts and its sha256 among the tags. Like the cells: off without MLFLOW_LAUNCH=1 (unless
# force=True, for whoever calls them by hand), they never raise, with a time limit.

def _when() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _run_of_file(*, what: str, file, artifact_name: str, extra_tags: dict | None = None,
                 params: dict | None = None, force: bool = False, is_registry: bool = False) -> str | None:
    if not (enabled() or force):
        return None
    try:
        f = Path(file)
        if not f.is_file():
            warn(f"{what}: {f} is not there, no run")
            return None
        sha = sha256_file(f)
        par = dict(params or {})
        par.update(file=str(f.resolve()), sha256=sha)
        tag = dict(source=what, machine=socket.gethostname(), when=_when(), sha256=sha,
                   file=str(f.resolve()), trace_version=VERSION, signature=f"{what}:{sha}",
                   **(extra_tags or {}))
        return log_run(experiment_name=os.environ.get("MLFLOW_EXPERIMENT") or f"launch/{what}",
                       run_name=f"{what} {_when()} {sha[:12]}", params=par, tags=tag,
                       artifacts=[(f, artifact_name)], common=lambda: dict(
                           common_fields(sources=[par]),
                           **({"launch_registry": sha, "launch_registry_file": str(f.resolve())}
                              if is_registry else {})))
    except Exception as e:                                  # noqa: BLE001
        warn(f"{what}: preparation failed ({type(e).__name__}: {e}); going on")
        return None


def log_launch_registry(file=None, *, force: bool = False) -> str | None:
    """The launch registry (by default LAUNCH_REGISTRY or config.LAUNCH_REGISTRY_FILE) as a dated run: the file
    among the artifacts, the sha256 in the tag sha256 and in the tag launch_registry (the same one that every cell
    launched with that registry carries)."""
    f = Path(file) if file else registry_file()
    return _run_of_file(what="launch_registry", file=f, artifact_name="registry", force=force,
                        is_registry=True)


def log_selection(file, *, stage: str = "", force: bool = False) -> str | None:
    """The fixed selection (fixed_selection.json) as a dated run, to be logged BEFORE stage 2: its sha256 is the
    one that SEAL.json must contain (A3, C1 f)."""
    return _run_of_file(what="fixed_selection", file=file, artifact_name="selection",
                        extra_tags={"stage": stage}, force=force)


def log_meter_pass(name: str, pass_record, *, cells: list | None = None, metrics: dict | None = None,
                   force: bool = False, attribution_mode: str | None = None) -> str | None:
    """A pass of the meter (or of the selection) as a run of its own: `pass_record` is a dict or the path of a json,
    and goes as it is into passed/<name>.json; `cells` are the signatures of the judged cells (tag n_cells and
    artifact passed/cells.json, so that the pass points to the runs of the cells by signature); `metrics` are
    optional (summary numbers of the pass)."""
    if not (enabled() or force):
        return None
    try:
        if isinstance(pass_record, (str, Path)):
            text = Path(pass_record).read_text()
            obj = json.loads(text)
        else:
            obj = pass_record
            text = json.dumps(obj, ensure_ascii=False, default=str, sort_keys=True)
        sha = hashlib.sha256(text.encode()).hexdigest()
        signatures = sorted(str(x) for x in (cells or []))
        clean_name = re.sub(r"[^A-Za-z0-9_\-.]", "_", str(name))
        tag = {"source": "meter_pass", "pass": name, "machine": socket.gethostname(), "when": _when(),
               "sha256": sha, "n_cells": len(signatures), "trace_version": VERSION, "signature": f"pass:{name}:{sha}"}
        par = {"pass": name, "sha256": sha}
        return log_run(experiment_name=os.environ.get("MLFLOW_EXPERIMENT") or "launch/meter_passes",
                       run_name=f"pass {name} {_when()}", params=par, tags=tag, metrics=metrics,
                       json_artifacts={f"pass/{clean_name}.json": obj, "pass/cells.json": signatures},
                       common=lambda: common_fields(sources=[obj if isinstance(obj, dict) else {}],
                                                    attribution_mode=attribution_mode))
    except Exception as e:                                  # noqa: BLE001
        warn(f"pass {name}: preparation failed ({type(e).__name__}: {e}); going on")
        return None


def log_metrics(run_id: str, metrics: dict, tags: dict | None = None, *, force: bool = False) -> bool:
    """Metrics (and tags) added to a run that already exists. Protected like log_run. True if written."""
    if not (enabled() or force) or not run_id:
        return False

    def work(outcome):
        from mlflow.entities import Metric, RunTag             # noqa: PLC0415
        c = client()
        now = int(time.time() * 1000)
        mm = [Metric(_key(k), x, now, 0) for k, v in sorted(metrics.items())
              if (x := _number(v)) is not None]
        for i in range(0, len(mm), METRICS_BATCH):
            c.log_batch(run_id, metrics=mm[i:i + METRICS_BATCH])
        tg = dict(tags or {}, **({"test_mode": "1"} if in_test_mode() else {}))
        tt = [RunTag(_key(k), _text(v, MAX_TAG_VALUE)) for k, v in tg.items() if v is not None]
        if tt:
            c.log_batch(run_id, tags=tt)
        outcome["ok"] = True

    e = _protected(f"metrics of the run {run_id[:12]}", work)
    return bool(e and e.get("ok"))


def vus_pr_keys(vus_pr, *, rule: str | None = None) -> dict:
    """VUS-PR (secondary measure, without a threshold: no point). `vus_pr` is a number (all the classes) or {class:
    value}. Keys vus_pr.<class>, or <rule>.vus_pr.<class> if the score depends on the aggregation rule."""
    d = vus_pr if isinstance(vus_pr, dict) else {"all": vus_pr}
    pre = f"{rule}." if rule else ""
    return {f"{pre}vus_pr.{SHORT_CLASS.get(str(k), str(k))}": v for k, v in d.items()}


def lead_time_keys(values: dict, *, rule: str, point_value, variant: str = "all",
                   beyond_chance: dict | None = None) -> dict:
    """Lead time on the saturation A(x): {x in minutes: share of runs caught with at least x minutes of lead}. Keys
    <rule>.<point>.saturation.<variant>.lead_A<x>, and ..._beyond_chance if given. The definition belongs to
    whoever computes it (the launch meter); here only the names."""
    b = f"{key_base(rule, point_value)}.saturation.{variant}"
    out = {f"{b}.lead_A{float(x):g}": v for x, v in values.items()}
    out.update({f"{b}.lead_A{float(x):g}_beyond_chance": v for x, v in (beyond_chance or {}).items()})
    return out


def log_vus_pr(run_id: str, vus_pr, *, rule: str | None = None, force: bool = False) -> bool:
    return log_metrics(run_id, vus_pr_keys(vus_pr, rule=rule), force=force)


def log_lead_time(run_id: str, values: dict, *, rule: str, point_value, variant: str = "all",
                  beyond_chance: dict | None = None, force: bool = False) -> bool:
    return log_metrics(run_id, lead_time_keys(values, rule=rule, point_value=point_value, variant=variant,
                                              beyond_chance=beyond_chance), force=force)


def mark_attribution_mode(run_id: str, mode: str, *, force: bool = False) -> bool:
    """The tag attribution_mode: five_folds (threshold from the clean part of the other four folds) or boot
    (one boot left out at a time, the mode of E12)."""
    if mode not in ATTRIBUTION_MODES:
        warn(f"unknown attribution mode {mode!r} (allowed {ATTRIBUTION_MODES}): tag not written")
        return False
    return log_metrics(run_id, {}, {"attribution_mode": mode}, force=force)


# ------------------------------------------------------------------ E12 and E13 as runs
# The measurements of the single meter per class (E12 at the points 1 and 6, E13 at 1/6, 1/3 and 1) as runs in an
# experiment of their own ("historical/E12", "historical/E13"): they are not numbers of the launch and are not mixed
# up with its runs. Only the CSVs of the archive are read. One run per score file (group, file, seed, dataset,
# protocol), with the same keys as mlflow_metrics (<rule>.<point>.meter.<measure>); one per configuration (group,
# from the *_config.csv tables, keys <rule>.<point>.config.<measure>); one for the bars. Idempotent on the tag
# signature.
ARCHIVE_24 = CAMPAIGN_DIR / "archivio_scratchpad_20261024"
HISTORY = {
    "E12": dict(all=ARCHIVE_24 / "e12" / "e12_all.csv", config=ARCHIVE_24 / "e12" / "e12_config.csv",
                bars=ARCHIVE_24 / "e12" / "e12_bars.csv", script=BENCH_CODE / "s_E12_single_meter.py",
                note="single meter per class, points 1 and 6"),
    "E13": dict(all=ARCHIVE_24 / "e13" / "e13_all_complete.csv", config=ARCHIVE_24 / "e13" / "e13_config.csv",
                bars=ARCHIVE_24 / "e13" / "e13_bars.csv", script=BENCH_CODE / "s_E13_low_points.py",
                note="E13, points 1/6, 1/3 and 1; the bars at 1/3 and 1/6 come from code that was not "
                     "kept"),
}
# A3 D1: the bench groups of E12 and E13 that read io_write_kbs (or are trained with it); out of the
# paper without a note. Prefixes of the model name; the clean ones below; the waves "not_verified".
IO_WRITE_YES = ("A6_", "gradient_boosted_trees", "C1_masked", "C2_relational", "C3_conditioned", "C4_svdd", "C5_tcn",
                "E10_ks", "E2_", "E3_mean", "E5_mix", "R_A_cusum", "RB_", "mahalanobis_node_plain", "zscore_largest_column",
                "theil_sen_strong_pairs")
IO_WRITE_NO = ("E9_cost", "J1a_", "J1b_", "J2_", "robust_zscore_machine_margin", "time_to_exhaustion", "quantile_exceedance_share_of_nodes")
ID_COLUMNS = ("group", "file", "model", "seed", "dataset", "protocol", "rule", "point_value", "fam")


def group_io_write(group: str, model: str) -> str:
    if not str(group).startswith("bench:"):
        return "not_verified"
    if str(model).startswith(IO_WRITE_YES):
        return "si"
    if str(model).startswith(IO_WRITE_NO):
        return "no"
    return "not_verified"


def _read_csv(f) -> list:
    import csv                                                  # noqa: PLC0415
    with open(f, newline="") as fh:
        return list(csv.DictReader(fh))


def _row_metrics(rows: list, section: str) -> dict:
    out = {}
    for r in rows:
        b = f"{key_base(r['rule'], r['point_value'])}.{section}"
        for k, v in r.items():
            if k in ID_COLUMNS or k is None:
                continue
            if v in ("True", "False"):
                x = 1.0 if v == "True" else 0.0
            else:
                try:
                    x = float(v)
                except (TypeError, ValueError):
                    continue
            if math.isfinite(x):
                out[f"{b}.{meter_measure_name(k)}"] = x
    return out


def history_runs(measure: str) -> list:
    """The runs to write for E12 or E13: a list of dicts (esperimento, name, signature, parameters, tag, metrics,
    artefatti). It only reads."""
    d = HISTORY[measure]
    files = {k: str(d[k]) for k in ("all", "config", "bars")}
    md5s = {f"md5_{k}": md5_file(d[k]) for k in ("all", "config", "bars", "script")}
    common_tags = dict(source=f"historical_{measure}", measure=measure, note=d["note"], trace_version=VERSION,
                       script=str(d["script"]), **md5s, **{f"file_{k}": v for k, v in files.items()})
    exp = f"historical/{measure}"
    result = []
    per_file: dict = {}
    for r in _read_csv(d["all"]):
        per_file.setdefault((r["group"], r["file"], r["seed"], r["dataset"], r.get("protocol", "")),
                            []).append(r)
    for (group, f, seed, ds, prot), rr in per_file.items():
        mod = rr[0]["model"]
        signature = "historical:" + hashlib.sha256(f"{measure}|{group}|{f}|{seed}|{ds}|{prot}".encode()).hexdigest()[:32]
        par = dict(group=group, file=f, model=mod, seed=seed, dataset=ds, protocol=prot,
                   rules=",".join(sorted({r["rule"] for r in rr})),
                   points=",".join(point_name(p) for p in sorted({float(r["point_value"]) for r in rr})))
        tag = dict(common_tags, signature=signature, level="file", group=group, model=mod, dataset=ds,
                   seed=seed, fold="", repetition="", io_write=group_io_write(group, mod),
                   attribution_mode="boot", score_file=f)
        result.append(dict(experiment=exp, name=f"{measure} {mod} {ds} s{seed}", signature=signature, parameters=par,
                           tag=tag, metrics=_row_metrics(rr, "meter")))
    per_cfg: dict = {}
    for r in _read_csv(d["config"]):
        per_cfg.setdefault(r["group"], []).append(r)
    for group, rr in per_cfg.items():
        mod = rr[0].get("model") or rr[0].get("fam") or group
        ds = rr[0]["dataset"]
        signature = "historical:" + hashlib.sha256(f"{measure}|config|{group}".encode()).hexdigest()[:32]
        par = dict(group=group, model=mod, dataset=ds, replicas=rr[0].get("repl", ""))
        tag = dict(common_tags, signature=signature, level="configuration", group=group, model=mod, dataset=ds,
                   seed="", fold="", repetition="", io_write=group_io_write(group, mod),
                   attribution_mode="boot")
        result.append(dict(experiment=exp, name=f"{measure} config {mod} {ds}", signature=signature, parameters=par,
                           tag=tag, metrics=_row_metrics(rr, "config")))
    bar_metrics = {}
    for r in _read_csv(d["bars"]):
        key = r.get("") or next(iter(r.values()))
        value = r.get("0")
        try:
            ds, p, cl = str(key).split("|")
            bar_metrics[f"bar.{ds}.{point_name(p)}.{SHORT_CLASS.get(cl, cl)}"] = float(value)
        except (ValueError, TypeError):
            continue
    signature = "historical:" + hashlib.sha256(f"{measure}|bars".encode()).hexdigest()[:32]
    result.append(dict(experiment=exp, name=f"{measure} bars and tables", signature=signature,
                       parameters=dict(measure=measure), metrics=bar_metrics,
                       tag=dict(common_tags, signature=signature, level="bars"),
                       artifacts=[(Path(d[k]), "tables") for k in ("all", "config", "bars")]))
    return result


def upload_history(measures=("E12", "E13"), *, dry_run: bool = False, limit: int = 0) -> dict:
    """Write (or with dry_run only count) the runs of the history into the URI of MLFLOW_TRACKING_URI. Skip the
    signatures already present in the experiment. Return the counts per measure."""
    counts = {}
    for m in measures:
        rr = history_runs(m)
        c = dict(run=len(rr), metrics=sum(len(r["metrics"]) for r in rr), written=0, already_present=0,
                 failed=0)
        if not dry_run:
            cl = client()
            already = set()
            e = cl.get_experiment_by_name(f"historical/{m}")
            if e is not None:
                tok = None
                while True:
                    batch = cl.search_runs([e.experiment_id], max_results=1000, page_token=tok)
                    already |= {public_tags(x.data.tags).get("signature") for x in batch}
                    tok = getattr(batch, "token", None)
                    if not tok:
                        break
            for i, r in enumerate(rr):
                if limit and c["written"] >= limit:
                    break
                if r["signature"] in already:
                    c["already_present"] += 1
                    continue
                rid = log_run(experiment_name=r["experiment"], run_name=r["name"], params=r["parameters"],
                              tags=r["tag"], metrics=r["metrics"], artifacts=r.get("artifacts"), verbose=False,
                              common=lambda: {k: v for k, v in common_fields(sources=[]).items()
                                              if k not in ("fold", "seed", "repetition", "attribution_mode")})
                c["written" if rid else "failed"] += 1
                if (i + 1) % 200 == 0:
                    print(f"  {m}: {i + 1}/{len(rr)}", flush=True)
        counts[m] = c
        print(f"{m}: {c}", flush=True)
    return counts


# ------------------------------------------------------------------ command line

def main(argv=None) -> int:
    import argparse                                             # noqa: PLC0415
    ap = argparse.ArgumentParser(description="MLflow runs of the launch outside the cells")
    sub = ap.add_subparsers(dest="command", required=True)
    s = sub.add_parser("historical", help="E12 and E13 as runs in storico/E12 and storico/E13")
    s.add_argument("--measures", nargs="+", default=["E12", "E13"], choices=sorted(HISTORY), dest="measures",
                   help="measurements to write")
    s.add_argument("--dry", action="store_true", dest="dry_run", help="only count")
    s.add_argument("--limit", type=int, default=0, dest="limit", help="at most this many runs written (0: no limit)")
    r = sub.add_parser("registry", help="the launch registry as a dated run")
    r.add_argument("--file", default=None, help="registry file (default LAUNCH_REGISTRY or config.LAUNCH_REGISTRY_FILE)")
    z = sub.add_parser("selection", help="fixed_selection.json as a dated run")
    z.add_argument("--file", required=True, help="the fixed_selection.json file")
    z.add_argument("--stage", default="", dest="stage", help="stage of the launch (tag stage)")
    p = sub.add_parser("pass", help="a pass of the meter as a run (a json)")
    p.add_argument("--name", required=True, dest="name", help="name of the pass")
    p.add_argument("--file", required=True, help="the json of the pass")
    a = ap.parse_args(argv)
    print(f"MLflow {uri()}", flush=True)
    if a.command == "historical":
        upload_history(tuple(a.measures), dry_run=a.dry_run, limit=a.limit)
        return 0
    if a.command == "registry":
        return 0 if log_launch_registry(a.file, force=True) else 1
    if a.command == "selection":
        return 0 if log_selection(a.file, stage=a.stage, force=True) else 1
    if a.command == "pass":
        return 0 if log_meter_pass(a.name, a.file, force=True) else 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
