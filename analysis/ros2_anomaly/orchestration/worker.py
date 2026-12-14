#!/usr/bin/env python3
"""Runs ONE cell (or ONE supercell) in a process of its own, and writes the row.

WHY A SEPARATE FILE AND NOT A FUNCTION OF THE SCHEDULER.
A torch segfault would take the orchestrator down with it, a cell stuck inside a C call cannot be interrupted from Python, and train_and_score keeps objects on the GPU that a fork would inherit in an invalid state. A process can be killed, a thread cannot. Measured cost of the choice: importing train_all costs 0.17 s and valuta_l3 0.00 s (engine design, section 8.1).

WHY THE WORKER WRITES THE ROW AND NOT THE PARENT.
train_all.py accumulates rows in memory and writes results.csv only at the end of the loop: a grid stopped after forty minutes lost everything. Here the row goes out as soon as the cell finishes, with flush and fsync, to one file per worker: no lock, no shared file, no interleaved rows.

THIS FILE REWRITES NO DETECTOR.
It calls evaluate_all, leak_gate, train_and_score, evaluate and the main() of the Step scripts as they are. Where a piece does not exist, it raises an error that says so, instead of inventing a fallback.

EVERY ROW GOES THROUGH THE DOWNSTREAM CHECK.
Before it is written, every row that carries a result goes through trace_check.check, which rereads the arm's trace (what it judged, what it fitted on, what it calibrated on) against the split in the call's file and the protocol's boots. A missing or violated trace turns the outcome into `trace_failed`, which the scheduler treats as terminal. The reason: the verification before the screening found reads of the test set in four arms out of five, each with its own upstream guards.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import threading
import time
import traceback
from pathlib import Path

from ros2_anomaly import compat
from ros2_anomaly.config import CAMPAIGN_DIR

# 3: the row carries trace_check, the trace and validation_synthesis, with no mean fields over all runs, and the
# Slow Drift detail has its own shape (perrun/<signature>.json).
WORKER_VERSION = 3

# Module that runs the nine name-free mechanisms.
RUN_MECHANISMS_MODULE = "ros2_anomaly.orchestration.run_mechanisms"

# ---------------------------------------------------------------- self-measurements

_STAGE = "start"          # the last stage reached; the heartbeat reads it
_STAGE_LOCK = threading.Lock()


def stage(name: str) -> None:
    """Declares where we are. The heartbeat carries it out, and the live view shows it."""
    global _STAGE
    with _STAGE_LOCK:
        _STAGE = name
    print(f"[stage] {name}", flush=True)


def rss_mb() -> float:
    """RSS of the process in MB, read from /proc. The memory brake needs it."""
    try:
        with open("/proc/self/statm", "r") as f:
            pages = int(f.read().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE") / 1e6
    except Exception:
        return 0.0


def cpu_s() -> float:
    """CPU time of the process in seconds, from /proc/self/stat.

    It is the figure that tells a SLOW cell from a STUCK one: if the heartbeat is still but this number grows, the cell is computing and killing it throws good work away.
    """
    try:
        with open("/proc/self/stat", "r") as f:
            fields = f.read().rsplit(")", 1)[1].split()
        # after the parenthesis the first field is 'state': utime and stime are the twelfth and the thirteenth of
        # what is left
        ticks = int(fields[11]) + int(fields[12])
        return ticks / os.sysconf("SC_CLK_TCK")
    except Exception:
        return 0.0


class Heartbeat:
    """Writes the worker's state every 5 s, so that the scheduler knows it is alive.

    The file is rewritten whole every time to a temporary and then renamed: a reader must never see half a JSON.
    """

    def __init__(self, path: Path, signature: str, label: str, every: float = 5.0):
        self.path = Path(path)
        self.signature = signature
        self.label = label
        self.every = every
        self.t_start = time.time()
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._loop, daemon=True)

    def _write(self) -> None:
        with _STAGE_LOCK:
            current = _STAGE
        d = dict(pid=os.getpid(), signature=self.signature, label=self.label,
                 t_start=self.t_start, t_heartbeat=time.time(), stage=current,
                 rss_mb=round(rss_mb(), 1), cpu_s=round(cpu_s(), 2))
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(d))
        os.replace(tmp, self.path)

    def _loop(self) -> None:
        while not self._stop.wait(self.every):
            try:
                self._write()
            except Exception:
                pass   # a lost heartbeat is not a fault of the cell

    def __enter__(self):
        try:
            self._write()
        except Exception:
            pass
        self._th.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        try:
            self._write()
        except Exception:
            pass
        return False


# ------------------------------------------------------------- writing rows

class Outcomes:
    """Appends JSONL rows with flush and fsync on every row.

    The fsync costs, but it is the point of the whole design: if the process dies an instant later, the previous row is on disk. A truncated row stays truncated and the reader skips it: that is not a failure, it is criterion 2 of this project.
    """

    def __init__(self, path: Path):
        self.f = open(path, "a", encoding="utf-8")

    def row(self, d: dict) -> None:
        self.f.write(json.dumps(d, ensure_ascii=False, default=str) + "\n")
        self.f.flush()
        os.fsync(self.f.fileno())

    def close(self) -> None:
        try:
            self.f.close()
        except Exception:
            pass


def trace_hash(text: str) -> str:
    """Fingerprint of the traceback, to recognise TWO identical failures.

    The parking lot needs it: a cell that fails twice with the same traceback is not retried on its own, because retrying it at every resume eats the campaign. If the traceback changes it is another fault and the counter starts again.
    """
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:16]


# ------------------------------------------- helpers of the screening

def _write_json_atomic(p: Path, d) -> Path:
    """A JSON written to a temporary and then renamed: never half a file."""
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False, default=str))
    os.replace(tmp, p)
    return p


def _out_folder(ch: dict) -> Path | None:
    """The output folder of a script: `out` of the call or --out.

    The scheduler can put --out only among the arguments of the mechanisms: the trace in outcome.json is read in both cases (`out` and --out), or the cell goes out without a trace because of a field name.
    """
    if ch.get("out"):
        return Path(ch["out"])
    argv = [str(x) for x in (ch.get("arguments") or ())]
    for i, a in enumerate(argv):
        if a == "--out" and i + 1 < len(argv):
            return Path(argv[i + 1])
    return None


def _fold_mean(pairs) -> tuple[float | None, int]:
    """(mean of the per-boot means, how many boots).

    It is the declared statistic (protocol.PRIMARY_AGGREGATION, mean of folds): a mean over runs weighs the boots by the number of their runs, and in the screening a single boot per dataset carries the creep (report A).
    """
    import math                                                # noqa: PLC0415
    per: dict[str, list[float]] = {}
    for boot, v in pairs:
        if v is None or isinstance(v, str) and not v.strip():
            continue
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(f):
            per.setdefault(str(boot), []).append(f)
    means = [sum(x) / len(x) for x in per.values() if x]
    return (round(sum(means) / len(means), 6) if means else None), len(means)


def _summary(*, primary: tuple[str, list], detected: list, latency: list,
             false_alarms: tuple[str, list], rank: tuple[str, list], n_runs: int,
             note: str = "") -> dict:
    """The five columns the dashboard shows, all as a mean of folds.

    Every column carries the NAME of the quantity it comes from, because the arms do not measure the same thing: `rank_norm` of M12 grows with the culprit on top, `normalized_rank` of M7b falls, and putting them under one label would make a false comparison.
    """
    def col(name, pairs):
        v, n = _fold_mean(pairs)
        return {"name": name, "value": v, "n_boots": n}
    return {"aggregation": "fold_mean", "n_run": n_runs,
            "primary": col(*primary), "detected": col("detected_share", detected),
            "latency_s": col("latency_s", latency), "false_alarms": col(*false_alarms),
            "rank": col(*rank), "note": note}


# The columns of cells.csv that carry the five quantities, in order of preference, checked on trial cells: the classic
# lane writes rilevato, latency_s, negatives_false_alarms_per_hour and target_rank; M12 and M13 auc_pr, rank_norm and
# the po_*; M7b normalized_rank and the po_*. The Step is read with the same table.
SUMMARY_COLUMNS = {
    "primary": ("auc_pr", "vus_pr", "pr_auc"),
    "detected": ("po_detected", "detected"),
    "latency_s": ("po_latency_s", "latency_s"),
    "false_alarms": ("po_false_alarms_per_hour", "negatives_false_alarms_per_hour", "false_alarms_per_hour_preonset",
              "false_alarms_per_hour"),
    "rank": ("normalized_rank", "rank_norm", "target_rank"),
}


def _summary_from_cells_csv(p: Path, judged) -> dict:
    """The validation summary of a script, from its cells.csv.

    The run rows are kept (not the cell rows, which start with a parenthesis), with outcome ok and fold among the judged boots: the filter is positive, as in the Broken Correlation ledger, so a row of a boot that was not judged does not get in even by mistake.
    """
    import csv                                                 # noqa: PLC0415
    if not p.is_file():
        return {"absent": f"{p} is not there"}
    with p.open(newline="") as f:
        rows = list(csv.DictReader(f))
    judged_set = {str(x) for x in (judged or ())}
    runs = [r for r in rows if not str(r.get("run") or "").startswith("(")]
    good = [r for r in runs if str(r.get("outcome") or "").strip().lower() == "ok"
            and (not judged_set or str(r.get("fold") or "") in judged_set)]
    header = set(rows[0]) if rows else set()

    def pick(key):
        return next((c for c in SUMMARY_COLUMNS[key] if c in header), None)

    def pairs(c, only=None):
        if c is None:
            return []
        return [(r.get("fold"), r.get(c)) for r in good if only is None or only(r)]
    c_det = pick("detected")

    def detected(r):
        return str(r.get(c_det) or "").strip().lower() in ("1", "1.0", "true")
    # rilevato is written as 0/1 or False/True: it is brought to 0/1 before the mean, and an empty cell stays out
    # instead of counting as not detected
    det = ([(r.get("fold"), 1.0 if detected(r) else 0.0) for r in good
            if str(r.get(c_det) or "").strip()] if c_det else [])
    s = _summary(primary=(pick("primary") or "absent", pairs(pick("primary"))),
                 detected=det, latency=pairs(pick("latency_s"),
                                             detected if c_det else None),
                 false_alarms=(pick("false_alarms") or "absent", pairs(pick("false_alarms"))),
                 rank=(pick("rank") or "absent", pairs(pick("rank"))),
                 n_runs=len(good),
                 note=f"{len(good)} good rows of judged runs out of {len(runs)}")
    s["n_runs_in_rows"] = len(runs)
    return s


def _admitted_view(ds: Path, protocol: str, admitted: set, ctx, root: Path) -> dict:
    """The dataset seen from the admitted boots only: a folder of links.

    The cross-cutting cells need it, because by construction they read the whole dataset: leak_gate reads every run in the protocol folder (train_all.py:191) and the floors read the labels of every run in the manifest (the labels per boot of the floors module, which open the __test of each). The two modules are not touched: the view has a restricted manifest and folds.json, a sessions/ with only the admitted links and the protocol folder with only the admitted runs, so what lies outside cannot be opened even by mistake, and an attempt fails instead of reading.

    Of a run that is not admitted not even the meta is opened: the decision comes from the name and from the protocol. An admitted run whose reference falls outside the view stays out, and that is said (removed_run_per_reference): whoever certifies on the rest must know it. The folder name stays that of the dataset, because train_all uses it to recognise the machine.
    """
    bench = ctx.bench
    ok_sessions = {s for a in bench.boots if a.name in admitted for s in a.sessions()}
    ok_runs = {r for a in bench.boots if a.name in admitted for r in a.run}
    v = Path(root) / ds.name
    (v / "sessions").mkdir(parents=True)
    in_view = []
    for s in sorted(ok_sessions):
        src = ds / "sessions" / s
        if src.is_dir():
            os.symlink(src.resolve(), v / "sessions" / s)
            in_view.append(s)
    man = json.loads((ds / "manifest.json").read_text())
    man["runs"] = {k: x for k, x in (man.get("runs") or {}).items() if k in ok_runs}
    if isinstance(man.get("sessions"), dict):
        man["sessions"] = {k: x for k, x in man["sessions"].items() if k in ok_sessions}
    (v / "manifest.json").write_text(json.dumps(man))
    folds = json.loads((ds / "folds.json").read_text())
    (v / "folds.json").write_text(json.dumps(
        {k: x for k, x in folds.items() if k in admitted}))
    pdir = v / protocol
    pdir.mkdir()
    runs_read: list[str] = []
    removed: dict[str, int] = {}
    by_reference: list[str] = []
    for d in sorted((ds / protocol).iterdir()):
        if not (d / "meta.json").is_file():
            continue
        if d.name not in ok_runs:
            boot, why = ctx.where(d.name, run=True)
            key = why if boot is None else f"boot of {ctx.set_of(boot)}"
            removed[key] = removed.get(key, 0) + 1
            continue
        meta = json.loads((d / "meta.json").read_text())
        ref = [Path(str(meta.get(k) or "")).name
               for k in ("baseline_session", "input_session")]
        if any(x and x not in ok_sessions for x in ref):
            by_reference.append(d.name)
            continue
        os.symlink(d.resolve(), pdir / d.name)
        runs_read.append(d.name)
    return {"root": v, "read_runs": runs_read, "read_sessions": in_view,
            "admitted_boots": sorted(admitted), "filtered_view": True,
            "removed_runs_by_reason": removed, "runs_removed_for_reference": by_reference}


def _scale_of_call(ch: dict) -> dict | None:
    """The scale variant of the Broken Correlation, or none.

    The scale amendment of the Broken Correlation. With `representation` 'excursion_scale' every series, after the median, IQR and log1p of RobustNormalizer, is divided by its range in the reference when that exceeds 1: in the reference every series lies between -1 and 1, and a series that is already noisy in the clean data does not cover the broken ratio of a probe. Constant series keep scale 1. As for V08, the name that `_prepare_run` resolves in the harness module is replaced, AT EVERY CELL: a cell without the variant must find the original normaliser again even if the same process served one with the variant before. The count goes into the row: a variant that never bit proves nothing.
    """
    import numpy as np                                         # noqa: PLC0415
    from ros2_anomaly.detectors.broken_correlation import eval_harness as H             # noqa: PLC0415
    from ros2_anomaly.detectors.broken_correlation.normalize import RobustNormalizer as Original  # noqa: PLC0415
    rep = str(ch.get("representation") or "-")
    if rep == "-":
        H.RobustNormalizer = Original
        return None
    if rep in RELATION_REPRESENTATIONS:
        H.RobustNormalizer = Original
        return None
    if rep != "excursion_scale":
        H.RobustNormalizer = Original
        raise ValueError(f"representation {rep!r} is not declared for the Broken "
                         "Correlation: the only admitted ones are '-', 'excursion_scale' and "
                         f"{sorted(RELATION_REPRESENTATIONS)}")
    count = {"variant": rep, "fit": 0, "series": 0, "reduced_series": 0}

    class RangeScale(Original):
        def fit(self, X):
            super().fit(X)
            Z = super().transform(X)
            for col in Z.columns:
                v = np.abs(Z[col].to_numpy(dtype=float))
                v = v[np.isfinite(v)]
                rng = float(v.max()) if v.size else 0.0
                count["series"] += 1
                if rng > 1.0:
                    self.scale_[col] *= rng
                    count["reduced_series"] += 1
            count["fit"] += 1
            return self

    H.RobustNormalizer = RangeScale
    return count


#: the strong pairs amendment: the variants of theil_sen_pair_residual measured on the data by j_relations.py.
RELATION_REPRESENTATIONS = ("strong_pairs", "node_norm_strong_pairs")
MIN_PAIR_RHO = 0.5


def _relations_of_call(ch: dict) -> dict | None:
    """The theil_sen_pair_residual variant of the cell, or none.

    The strong pairs amendment. With `representation` 'strong_pairs' theil_sen_pair_residual keeps, after its fit, only the pairs (node, y, x) with |Spearman rho| >= 0.5 in the normalised reference: a pair without a relation in the clean data has no line to break, and with a constant y its scale drops to 1e-9 and the residual explodes (step J: q99 of the clean data on the robot from 4.5e11 to 127). With 'node_norm_strong_pairs', in addition, the residual of every node is divided by its 99th percentile in the reference, floor 1, before aggregating (GDN). As for the scale, the class in the registry is replaced AT EVERY CELL, and a cell without the variant finds the original again. The pair count goes into the row.
    """
    import numpy as np                                         # noqa: PLC0415
    from scipy.stats import spearmanr                          # noqa: PLC0415
    from ros2_anomaly.detectors.broken_correlation.models import registry as R          # noqa: PLC0415
    from ros2_anomaly.detectors.broken_correlation.models.rel_residual import RelResidualModel as Original  # noqa: PLC0415
    rep = str(ch.get("representation") or "-")
    R._REGISTRY["theil_sen_pair_residual"] = Original
    if rep not in RELATION_REPRESENTATIONS:
        return None
    name = str(ch.get("model"))
    if name != "theil_sen_pair_residual":
        raise ValueError(f"representation {rep!r} applies only to theil_sen_pair_residual, not to {name}")
    node_norm = rep == "node_norm_strong_pairs"
    count = {"variant": rep, "min_rho": MIN_PAIR_RHO, "fit": 0,
             "pairs": 0, "kept_pairs": 0}

    class StrongPairs(Original):
        def fit(self, X, series_meta):
            super().fit(X, series_meta)
            X = np.asarray(X, dtype=float)
            keep = np.zeros(self._cy.size, dtype=bool)
            for j in range(self._cy.size):
                y, x = X[:, self._cy[j]], X[:, self._cx[j]]
                ok = np.isfinite(y) & np.isfinite(x)
                if int(ok.sum()) > 2 and np.ptp(y[ok]) > 0 and np.ptp(x[ok]) > 0:
                    rho = spearmanr(y[ok], x[ok]).correlation
                    keep[j] = bool(np.isfinite(rho) and abs(rho) >= MIN_PAIR_RHO)
            count["pairs"] += int(self._cy.size)
            count["kept_pairs"] += int(keep.sum())
            count["fit"] += 1
            for att in ("_id_node", "_cy", "_cx", "_a", "_b", "_scale"):
                setattr(self, att, getattr(self, att)[keep])
            self._q_node = None
            if node_norm:
                r = Original._residuals_norm(self, X)
                q = np.ones(len(self._nodes))
                for k in range(len(self._nodes)):
                    sel = self._id_node == k
                    if sel.any():
                        v = np.nanmax(np.where(np.isnan(r[:, sel]), -np.inf, r[:, sel]), axis=1)
                        v = v[np.isfinite(v)]
                        if v.size:
                            q[k] = max(float(np.percentile(v, 99)), 1.0)
                self._q_node = q

        def _residuals_norm(self, X):
            r = Original._residuals_norm(self, X)
            if getattr(self, "_q_node", None) is not None and r.shape[1]:
                r = r / self._q_node[self._id_node]
            return r

    R._REGISTRY["theil_sen_pair_residual"] = StrongPairs
    return count


def _switch_off_unseen_channel() -> dict:
    """V08: handles_unseen false on every model the harness builds.

    The channel of never-seen series passes to the model the series that are absent from the reference, and a new series is almost always the process of the fault: the channel betrays the culprit (V08). The harness reads handles_unseen from the INSTANCE and builds it inside _prepare_run, which fold_thresholds.py imports from the same module: the get_model of the harness module is wrapped, as train_all.py:406-425 does for --without-unseen. dense_ae, and usad which inherits from it, expose handles_unseen as a read-only property: there the property is shadowed with a subclass of the single instance. The count goes into the row: a wrapper that never bit proves nothing.
    """
    from ros2_anomaly.detectors.broken_correlation import eval_harness as H             # noqa: PLC0415
    count = {"instances": 0, "per_subclass": 0}
    real = getattr(H.get_model, "_get_model_vera", H.get_model)

    def honest(name, **kw):
        m = real(name, **kw)
        try:
            m.handles_unseen = False
        except AttributeError:
            m.__class__ = type(m.__class__.__name__ + "SenzaMaiVisti",
                               (m.__class__,), {"handles_unseen": False})
            count["per_subclass"] += 1
        if getattr(m, "handles_unseen", False):
            raise RuntimeError(f"V08: handles_unseen stays true on {name}")
        count["instances"] += 1
        return m

    honest._get_model_vera = real
    H.get_model = honest
    return count


# ------------------------------------------ the meter
# The meter contract and its amendment. Three pieces, and all three are put back to the original AT EVERY CELL when
# the call does not carry the placeholder, like the scale and the pairs: without the placeholder the cell must do
# exactly what it does without the meter, even in a process that served one with the meter before. The package and
# data.py are not touched: they would change code_md5 and all the signatures.

#: the placeholder values this worker knows how to run
DECLARED_METERS = ("v2",)
#: meter contract, point 1b: on P0 the reference is the first 60% of the `__pre`
P0_HOLDOUT_SHARE = 0.6


def _edges_of_call(ch: dict) -> dict | None:
    """With the meter, load_aggregated without the edge windows.

    Point 1 of the contract. After the renumbering in load_aggregated the rows with the minimum and maximum window_id of the session read are removed; for a session whose name ends in `__pre` only the minimum, because its last window is a cut and not an edge. The window_ids stay as they are: no second renumbering, so the labels do not slide. The name that `_prepare_run` resolves in the harness module is replaced, so fitting, scale, scoring and calibration are all covered together. The renumbering is forced: the contract says "after the renumbering", and a caller that switched it off would move the edges. The count goes into the row, and with it the first and the last window_id of every session read, which the check of contiguous window_ids needs.
    """
    from ros2_anomaly.detectors.broken_correlation import eval_harness as H             # noqa: PLC0415
    from ros2_anomaly.detectors.broken_correlation.data import load_aggregated as Original  # noqa: PLC0415
    meter = ch.get("meter")
    if not meter:
        H.load_aggregated = Original
        return None
    if str(meter) not in DECLARED_METERS:
        H.load_aggregated = Original
        raise ValueError(f"meter {meter!r} is not declared: this worker can only "
                         f"run {DECLARED_METERS} (meter contract)")
    count = {"meter": str(meter), "reads": 0, "reads_pre": 0,
             "removed_rows": 0, "removed_windows": 0, "extreme": {},
             "holdout_share": P0_HOLDOUT_SHARE, "rows_dropped_by_holdout": 0,
             "windows_dropped_by_holdout": 0, "reference_pre_min_windows": None,
             "reference_pre_max_windows": None}
    manifests: dict[str, dict] = {}

    def n_pre_from_manifest(session_dir: Path) -> int:
        # the session lives in <dataset>/sessions/<run>__pre: the manifest is that of the dataset, and the run is the
        # name without the suffix
        root = Path(session_dir).parent.parent
        if str(root) not in manifests:
            manifests[str(root)] = json.loads(
                (root / "manifest.json").read_text()).get("runs") or {}
        run = Path(session_dir).name[: -len("__pre")]
        v = (manifests[str(root)].get(run) or {}).get("n_pre_windows")
        if v is None:
            # this message can be stored with the run's error (the harness reads through this function)
            raise RuntimeError(f"METER, P0 hold-out: {run} has no n_pre_windows "
                               f"in the manifest of {root}: the reference is not "
                               "shortened by eye")
        return int(v)

    def without_edges(session_dir, metric_allowlist=None, renormalize_window_ids=True):
        if metric_allowlist is None:
            long = Original(session_dir, renormalize_window_ids=True)
        else:
            long = Original(session_dir, metric_allowlist,
                            renormalize_window_ids=True)
        name = Path(session_dir).name
        count["reads"] += 1
        if long.empty:
            return long
        w = long["window_id"]
        first, last = int(w.min()), int(w.max())
        pre = name.endswith("__pre")
        drop = (w == first) if pre else ((w == first) | (w == last))
        count["reads_pre"] += int(pre)
        count["removed_rows"] += int(drop.sum())
        count["removed_windows"] += 1 if (pre or first == last) else 2
        count["extreme"][name] = [first, last]
        if pre:
            # Meter contract, point 1b: THE P0 HOLD-OUT. A `__pre` is read only as a reference (P0,
            # and the pseudo-run of the baseline that inherits its meta), and the reference is its first 60%: the
            # window_ids below ceil(0.6 n_pre) are kept, minus the first one. The rest of the `__pre` is the
            # out-of-sample clean data that event_metrics.py reads from the `__test`, which here stays whole.
            ceiling = math.ceil(P0_HOLDOUT_SHARE * n_pre_from_manifest(session_dir))
            beyond = (w >= ceiling) & ~drop
            count["rows_dropped_by_holdout"] += int(beyond.sum())
            count["windows_dropped_by_holdout"] += int(w[beyond].nunique())
            drop = drop | beyond
            n_ref = int(w[~drop].nunique())
            for k, f in (("reference_pre_min_windows", min),
                         ("reference_pre_max_windows", max)):
                count[k] = n_ref if count[k] is None else f(count[k], n_ref)
        return long[~drop].reset_index(drop=True)

    without_edges._meter = str(meter)
    H.load_aggregated = without_edges
    return count


def _score_registry(active: bool) -> dict | None:
    """With the meter, the scores of every `_prepare_run` on a real run.

    fold_thresholds.py imports `_prepare_run` from the harness module at call time, so a wrapper on the module name sees both passes of the cell: the judged runs of pass 2 and, on P1, the pool runs of pass 1, which fit on the baseline and score their own `__test`. The registry keeps only `scores` and `window_ids` per resolved run folder: the meter pass takes them back instead of refitting, so the scalar written is the same vector on which the per-fold threshold decided, and not a second fit that resembles it. Without the meter the original goes back in its place.

    Meter contract, point 3: also the pseudo-runs of P0, which live in a temporary folder already deleted when the meter pass runs. They are registered by the folder NAME, `<run>__pseudo__<baseline>` (fold_thresholds._write_pseudo_run), under the key `pseudo:<name>`: they are the block baseline scored with the model fitted on the run's `__pre`, that is the `pool_base` rows.
    """
    import numpy as np                                         # noqa: PLC0415
    from ros2_anomaly.detectors.broken_correlation import eval_harness as H             # noqa: PLC0415
    real = getattr(H._prepare_run, "_prepare_run_vera", H._prepare_run)
    if not active:
        H._prepare_run = real
        return None
    registry: dict = {}

    def registered(run_dir, *a, **k):
        prep = real(run_dir, *a, **k)
        rd_name = Path(run_dir).name
        key = (f"pseudo:{rd_name}" if "__pseudo__" in rd_name
               else str(Path(run_dir).resolve()))
        registry[key] = {
            "scores": np.asarray(prep["scores"], dtype=float).copy(),
            "window_ids": np.asarray(prep["window_ids"], dtype=int).copy(),
            # The per-node score, from the same contributions
            "nodes": _safe_node_scores(prep)}
        return prep

    registered._prepare_run_vera = real
    H._prepare_run = registered
    return registry


# Attribution rule, section 1: next to the window score, which does not change, every meter file carries `nodes` and
# `node_score`. The version goes into the file's info.
ATTRIBUTION_VERSION = "attribution_20261026 v1"
BC_NODE_SENTENCE = ("sum of the absolute contributions of the columns of the node "
                    "(model.contributions on the __test, the same reduction as "
                    "eval_harness._localize), NaN if all the columns of the node are "
                    "NaN or the node is not in the input of the model; it is not the "
                    "reduction the scalar makes (max or topk inside model.score), "
                    "so the maximum over the nodes is NOT the window score")


def _bc_node_scores(prep: dict) -> dict | None:
    """The per-node score of the Broken Correlation, per window.

    It is the reduction of `eval_harness._localize` (`H:149-155`): absolute value of the per-column contributions and sum over the columns of every `node_name`, rows aligned to `prep["window_ids"]`. One single, declared difference: a node with all columns NaN in a window stays NaN (min_count=1) instead of 0, because NaN means "not judged". The order among finite values is the same. A model without contributions (`zero`) returns None: it does not attribute. The harness is not touched.
    """
    import numpy as np                                         # noqa: PLC0415
    import pandas as pd                                        # noqa: PLC0415
    contrib = prep.get("contrib")
    if contrib is None:
        return None
    meta = prep["loc_meta"]
    a = np.abs(np.asarray(contrib, dtype=float))
    n_w = len(np.asarray(prep["window_ids"]).ravel())
    if a.ndim != 2 or a.shape != (n_w, len(meta)):
        # stored in the meter file's info by _safe_node_scores: the text is part of the output
        raise RuntimeError(f"ATTRIBUTION: contributions of shape {a.shape} against "
                           f"{n_w} windows and {len(meta)} columns")
    df = pd.DataFrame(a, columns=meta.index)
    per_node = df.T.groupby(meta["node_name"]).sum(min_count=1).T
    return {"nodes": [str(x) for x in per_node.columns],
            "matrix": per_node.to_numpy(dtype=np.float64)}


def _safe_node_scores(prep: dict) -> dict | None:
    """`_bc_node_scores` that never breaks the pass of the cell.

    The registry runs inside fold_thresholds.evaluate_per_fold: an attribution error there would stop the per-fold threshold. The error is kept with its text, the run stays without nodes (NaN rows) and the file declares it in its info.
    """
    try:
        return _bc_node_scores(prep)
    except Exception as exc:                                   # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"[:300]}


def _merge_nodes(blocks: list) -> tuple:
    """From blocks (rows, names or None, matrix or None) to the two keys.

    `nodes` is the sorted union of the names (dtype str, never object: event_metrics.read opens with allow_pickle=False); `node_score` is float32 rows x nodes, NaN where the node is not in the run or is not judged. A block without nodes (failed run, model that does not attribute) gives all-NaN rows.
    """
    import numpy as np                                         # noqa: PLC0415
    names = sorted({n for _, ns, _ in blocks if ns for n in ns})
    col = {n: j for j, n in enumerate(names)}
    total = int(sum(r for r, _, _ in blocks))
    M = np.full((total, len(names)), np.nan, dtype=np.float32)
    i0 = 0
    for rows, ns, mat in blocks:
        if ns:
            mat = np.asarray(mat, dtype=np.float64)
            if mat.shape != (rows, len(ns)):
                raise RuntimeError(f"ATTRIBUTION: matrix {mat.shape} against "
                                   f"{rows} rows and {len(ns)} nodes")
            M[i0:i0 + rows, [col[n] for n in ns]] = mat.astype(np.float32)
        i0 += rows
    return np.asarray(names, dtype=str), M


def _write_npz_atomic(p: Path, **fields) -> Path:
    """The meter file: a temporary with the pid in the same folder, then replace.

    np.savez receives an open handle and not a name, because to a name it would add `.npz` and the replace would find another file.
    """
    import numpy as np                                         # noqa: PLC0415
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **fields)  # lossless: the per-node scores are heavy (register 3.16)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)
    return p


def _all_on_p0(items, folder: Path) -> bool:
    """True if every run of the list fits on its own `__pre`."""
    return all(Path(str(json.loads((folder / r / "meta.json").read_text())
                        .get("baseline_session", ""))).name == f"{r}__pre"
               for r, _ in items)


def _bc_meter_scores(*, ch: dict, cell: dict, ds: Path, proto: str,
                     name: str, harness_name: str, kw: dict, allow,
                     bench, split, judged_boots,
                     registry: dict, edges: dict, trace: dict | None) -> dict:
    """THE METER PASS of the Broken Correlation.

    Points 2, 3 and 4 of the contract. It runs after `fold_thresholds.evaluate_per_fold`, which stays as it is (cache off and edges removed): for every run of the pool (the boots of training_folds, not fake ones) and for every judged run (those of judged_fold) the model is fitted as in the cell's protocol, that is on the `baseline_session` of the run's meta in the protocol (P0 the run's `__pre`, P1 the block baseline), and its `__test` is scored. On P0 the pool does not exist this way: pass 1 scores the block baseline with a pseudo-run. The judged runs and the P1 pool are taken back from the registry, the rest is computed here.

    All the windows of the `__test` left after the edges are written, prefix included (event_metrics.py removes it), to `esiti/punteggi/<signature>.npz`. A run outside the two lists that reaches the scoring stops the cell. A pool run that fits outside its boot and outside training is not read, as in fold_thresholds.tratti_fuori_campione, and is counted by name.

    Meter contract, point 3: on P0 every run also carries the `pool_base` or `judged_base` rows, the block baseline scored with the model fitted on its `__pre`, with the window_ids of the baseline. On P1 nothing more: the clean data before the fault is in the `__test`.
    """
    import numpy as np                                         # noqa: PLC0415
    from ros2_anomaly.detectors.broken_correlation import eval_harness as H             # noqa: PLC0415
    from ros2_anomaly.evaluation import fold_thresholds as thresholds                                              # noqa: PLC0415
    signature = cell["signature"]
    folder = ds / proto
    present = {d.name for d in folder.iterdir() if (d / "meta.json").is_file()}
    man = json.loads((ds / "manifest.json").read_text()).get("runs") or {}
    fa = list(ch.get("training_folds") or cell.get("training_folds")
              or (cell.get("fields") or {}).get("training_folds") or ())
    if not fa:
        raise ValueError("meter without training_folds in the call: the pool "
                         "of the contract is the runs of those boots")
    outside = sorted(set(fa) - set(split.training))
    if outside:
        raise ValueError(f"training_folds outside the training set of the file: {outside}")
    judged = list(judged_boots)
    index = bench.per_name()
    boot_of_run = thresholds.boot_of_run(bench)
    boot_of_session = thresholds.boot_of_session(bench)
    training = set(split.training)
    items: list[tuple[str, str]] = []
    fakes: list[str] = []
    for role, boots in (("calibration_pool", fa), ("judged", judged)):
        for a in sorted(boots):
            for r in sorted(index[a].run):
                if r not in present:
                    continue
                if role == "calibration_pool" and (man.get(r) or {}).get("sham"):
                    fakes.append(r)
                    continue
                items.append((r, role))
    # the guard of the contract: no run of other boots reaches the scoring
    admitted = {"calibration_pool": set(fa), "judged": set(judged)}
    for r, role in items:
        if boot_of_run.get(r) not in admitted[role]:
            raise RuntimeError(f"METER: run {r} ({boot_of_run.get(r)}) reaches the "
                               f"scoring as {role} but is not one of its "
                               "boots: the cell stops")
    if len({r for r, _ in items}) != len(items):
        raise RuntimeError("METER: a run is both calibration pool and judged")

    col_run, col_role, col_w, col_p = [], [], [], []
    # One block (rows, names, matrix) per run, in the order of col_p
    col_nodes: list = []
    node_errors: dict[str, str] = {}
    failed: dict[str, str] = {}
    excluded: dict[str, str] = {}
    from_registry = computed = 0
    sessions_read: set[str] = set()
    calibration_pool_fit: set[str] = set()
    calibration_pool_runs: list[str] = []
    judged_runs: list[str] = []
    n_pre: dict[str, int] = {}
    test_extremes: dict[str, list] = {}
    # the *_base rows of P0
    baseline_of_run: dict[str, str] = {}
    baseline_extremes: dict[str, list] = {}
    failed_baselines: dict[str, str] = {}
    excluded_baselines: dict[str, str] = {}
    baselines_from_registry = computed_baselines = 0
    import tempfile                                            # noqa: PLC0415
    tmp_pseudo = tempfile.TemporaryDirectory(prefix="meter_pseudo_run_")
    for r, role in items:
        stage(f"meter: {role} {r}")
        meta = _cell_meta(folder, r)                      # The reference of the cell, on P1
        fit_on = Path(str(meta.get("baseline_session", ""))).name
        test = Path(str(meta.get("input_session", ""))).name
        expected = str((man.get(r) or {}).get("test_session") or f"{r}__test")
        if test != expected:
            raise RuntimeError(f"METER: run {r} scores {test!r} and not its own "
                               f"__test {expected!r}")
        fit_boot = boot_of_session.get(fit_on)
        if fit_boot is None or (fit_boot != boot_of_run.get(r) and fit_boot not in training):
            # for the judged runs rule 1 stops the cell, as in fold_thresholds.tara_fuori_campione_per_piega: it is
            # needed here too, because with the meter this pass runs even when the per-fold threshold broke
            if role == "judged":
                raise RuntimeError(f"SCREENING RULE 1 VIOLATED: the judged run "
                                   f"{r} fits on {fit_on} "
                                   f"({fit_boot or 'outside the bench'})")
            excluded[r] = (f"it fits on {fit_on} ({fit_boot or 'outside the bench'}): "
                           "outside its boot and outside training")
            continue
        entry = registry.get(str((folder / r).resolve()))
        if entry is None:
            try:
                prep = H._prepare_run(_cell_run(folder, r, tmp_pseudo.name), harness_name,
                                      model_kwargs=(kw or None), repo_root=ds,
                                      metric_allowlist=tuple(allow))
            except Exception as exc:                           # noqa: BLE001
                failed[r] = f"{type(exc).__name__}: {exc}"[:200]
                sessions_read |= {fit_on, test}
                continue
            entry = {"scores": np.asarray(prep["scores"], dtype=float),
                     "window_ids": np.asarray(prep["window_ids"], dtype=int),
                     "nodes": _safe_node_scores(prep)}
            computed += 1
        else:
            from_registry += 1
        s, w = entry["scores"].ravel(), entry["window_ids"].ravel()
        if s.size != w.size:
            raise RuntimeError(f"METER: {r}: {s.size} scores against {w.size} windows")
        col_run += [r] * s.size
        col_role += [role] * s.size
        col_w.append(w)
        col_p.append(s)
        nv = entry.get("nodes")
        if nv and "error" in nv:
            node_errors[f"{r}/{role}"] = nv["error"]
            nv = None
        col_nodes.append((s.size, nv["nodes"] if nv else None,
                          nv["matrix"] if nv else None))
        sessions_read |= {fit_on, test}
        if role == "calibration_pool":
            calibration_pool_runs.append(r)
            calibration_pool_fit.add(fit_on)
        else:
            judged_runs.append(r)
        if (man.get(r) or {}).get("n_pre_windows") is not None:
            n_pre[r] = int(man[r]["n_pre_windows"])
        if test in edges["extreme"]:
            test_extremes[r] = list(edges["extreme"][test])

        # Meter contract, point 3: ONLY ON P0, that is when the model fits on the `__pre` of the run
        # itself (the same criterion as fold_thresholds.tratti_fuori_campione), also the block baseline of the run,
        # scored with the model fitted on that `__pre`. After the prefix no clean data is left before the fault, and
        # the out-of-sample clean data of P0 is this baseline. It is the session of the pseudo-run of
        # fold_thresholds.py: for the pool it is taken back from the registry, for the judged runs the same
        # pseudo-run is built here, with the same function, in a temporary folder and never in the dataset.
        if fit_on != f"{r}__pre":
            continue
        stretch = thresholds.block_baseline(r, index[boot_of_run[r]])
        if not stretch:
            excluded_baselines[r] = (f"without a baseline of the block: "
                                f"{list(index[boot_of_run[r]].baseline)}")
            continue
        if boot_of_session.get(stretch) != boot_of_run.get(r):
            raise RuntimeError(f"METER: baseline {stretch} of run {r} belongs to "
                               f"{boot_of_session.get(stretch)}, not to its own boot")
        role_b = f"{role}_baseline"
        vb = registry.get(f"pseudo:{r}__pseudo__{stretch}")
        if vb is None:
            v_ps = {"run": r, "mode": thresholds.P0_MODE, "calibration_session": stretch,
                    "calibration_path": str(Path(str(meta["baseline_session"])).parent
                                             / stretch)}
            try:
                rd = thresholds._write_pseudo_run(Path(tmp_pseudo.name), v_ps, meta)
                prep = H._prepare_run(rd, harness_name, model_kwargs=(kw or None),
                                      repo_root=ds, metric_allowlist=tuple(allow))
            except Exception as exc:                           # noqa: BLE001
                failed_baselines[r] = f"{type(exc).__name__}: {exc}"[:200]
                sessions_read.add(stretch)
                continue
            vb = {"scores": np.asarray(prep["scores"], dtype=float),
                  "window_ids": np.asarray(prep["window_ids"], dtype=int),
                  "nodes": _safe_node_scores(prep)}
            computed_baselines += 1
        else:
            baselines_from_registry += 1
        sb, wb = vb["scores"].ravel(), vb["window_ids"].ravel()
        if sb.size != wb.size:
            raise RuntimeError(f"METER: {r} base: {sb.size} scores against "
                               f"{wb.size} windows")
        col_run += [r] * sb.size
        col_role += [role_b] * sb.size
        col_w.append(wb)
        col_p.append(sb)
        nvb = vb.get("nodes")
        if nvb and "error" in nvb:
            node_errors[f"{r}/{role_b}"] = nvb["error"]
            nvb = None
        col_nodes.append((sb.size, nvb["nodes"] if nvb else None,
                          nvb["matrix"] if nvb else None))
        sessions_read.add(stretch)
        baseline_of_run[r] = stretch
        if stretch in edges["extreme"]:
            baseline_extremes[r] = list(edges["extreme"][stretch])
    tmp_pseudo.cleanup()

    seed = kw.get("seed", kw.get("seed"))
    info = {"signature": signature, "arm": "broken_correlation", "model": name,
            "model_harness": harness_name, "protocol": proto,
            "seed": seed, "dataset": ds.name, "meter": str(ch.get("meter")),
            "scalar": ("prep['scores'] of eval_harness._prepare_run: the window score "
                        "of the model on the __test, before the per-fold threshold "
                        "of fold_thresholds.py, higher = more anomalous"),
            "representation": str(ch.get("representation") or "-"),
            "model_kwargs": kw, "training_folds": sorted(fa),
            "judged_folds": sorted(judged),
            "edges": "removed min and max of the window_id of every session, of the __pre only the min",
            "n_pre_windows": n_pre,
            "test_extremes_before_edges": test_extremes,
            "baseline_of_run": baseline_of_run,
            "baseline_extremes_before_edges": baseline_extremes,
            "baseline_scalar": ("P0 only: prep['scores'] of the pseudo-run of fold_thresholds.py, "
                             "the baseline of the block scored with the model "
                             "fitted on the __pre of the run; window_id of the baseline"),
            "failed_baselines": failed_baselines, "excluded_baselines": excluded_baselines,
            "failed_runs": failed, "excluded_runs": excluded, "sham_runs": fakes}
    # The two extra keys, aligned row by row;
    # event_metrics.read ignores them
    nodes_arr, pn = _merge_nodes(col_nodes)
    attributes = any(ns for _, ns, _ in col_nodes)
    info.update(
        attribution=("node" if attributes else "not_attributed"),
        node_score=(BC_NODE_SENTENCE if attributes else
                        "the model gives no contributions per column "
                        "(contributions returns None): no node score, "
                        "node_score has zero columns"),
        exact_node_score=False,
        attribution_errors=node_errors,
        attribution_version=ATTRIBUTION_VERSION)
    base = Path(ch["perrun_csv"]).parent.parent if ch.get("perrun_csv") \
        else Path(ch["perrun_dir"]).parent
    p = _write_npz_atomic(
        base / "scores" / f"{signature}.npz",
        run=np.asarray(col_run, dtype=str), role=np.asarray(col_role, dtype=str),
        window_id=(np.concatenate(col_w).astype(np.int64) if col_w
                   else np.zeros(0, dtype=np.int64)),
        score=(np.concatenate(col_p).astype(np.float64) if col_p
                   else np.zeros(0, dtype=np.float64)),
        nodes=nodes_arr, node_score=pn,
        info=np.asarray(json.dumps(info, ensure_ascii=False, default=str)))
    # if the per-fold threshold broke there is no trace from fold_thresholds.py, and it is built
    # from what the pass read. As calibration, the sessions that fold_thresholds.py calibrates on are declared (on P0
    # the pool baselines, on P1 the pool __test), which it may have read before breaking
    built_trace = None
    if trace is None:
        def _sess(r, k):
            return Path(str(_cell_meta(folder, r).get(k, ""))).name
        trace = built_trace = {
            "judged_runs": sorted(judged_runs) + sorted(r for r in failed
                                                          if (r, "judged") in items),
            "judged": {r: {"boot": boot_of_run.get(r)} for r in judged_runs},
            "judged_adaptation_sessions": sorted(
                {_sess(r, "baseline_session") for r, x in items if x == "judged"}),
            "judgement_sessions": sorted(
                {_sess(r, "input_session") for r, x in items if x == "judged"}),
            "calibration_pool_adaptation_sessions": [],
            "calibration_sessions": sorted(
                {baseline_of_run[r] for r in calibration_pool_runs if r in baseline_of_run}
                if _all_on_p0(items, folder) else
                {_sess(r, "input_session") for r in calibration_pool_runs}),
            "read_sessions": [],
            "calibration_pool_adapted_runs": [],
            "built_from_pass_of_meter": True,
        }
    # the trace also sees what the pass read: the __test of the pool and their fitting sessions, which the downstream
    # check rereads with the same rules as the rest of the cell
    if isinstance(trace, dict):
        trace["read_sessions"] = sorted(set(trace.get("read_sessions") or ())
                                         | sessions_read)
        trace["calibration_pool_adapted_runs"] = sorted(set(trace.get("calibration_pool_adapted_runs")
                                                 or ()) | set(calibration_pool_runs))
        trace["calibration_pool_adaptation_sessions"] = sorted(
            set(trace.get("calibration_pool_adaptation_sessions") or ()) | calibration_pool_fit)
    return {"meter": str(ch.get("meter")), "file": str(p),
            "built_trace": built_trace,
            "n_rows": len(col_run),
            "n_calibration_pool_runs": len(calibration_pool_runs), "n_judged_runs": len(judged_runs),
            "run_from_registry": from_registry, "computed_runs": computed,
            "failed_runs": failed, "excluded_runs": excluded, "sham_runs": fakes,
            "n_run_base": len(baseline_of_run),
            "baselines_from_registry": baselines_from_registry, "computed_baselines": computed_baselines,
            "failed_baselines": failed_baselines, "excluded_baselines": excluded_baselines,
            "edges": {k: v for k, v in edges.items() if k != "extreme"}}


# The trace of the Slow Drift bench carries, besides the lists, three per-session dictionaries (scale windows,
# segments, boot of every name): they serve whoever builds and whoever rereads the pkl, not the row, and multiplied by
# the subcells they would bloat the ledger. The downstream check redoes them from the protocol; the row carries the
# fingerprint of the whole trace so that it can be found again.
SD_KEYS_OUT_OF_ROW = ("scale_windows", "segments", "boot_of",
                      "metrics_without_reference")


def _compact_sd_trace(trace: dict) -> dict:
    t = {k: v for k, v in trace.items() if k not in SD_KEYS_OUT_OF_ROW}
    t["n_metrics_without_reference"] = len(trace.get("metrics_without_reference") or {})
    t["removed_keys_from_row"] = [k for k in SD_KEYS_OUT_OF_ROW if k in trace]
    return t


# ------------------------------------------------------------------- adapters
# Every adapter receives emit(subcell_or_None, result) and calls it AS SOON AS a result exists. It does not return a
# list: a supercell that accumulated the twelve judgements to write them at the end would repeat the mistake of
# train_all.py, which keeps everything in memory and writes only after the loop.


def run_trial(ch: dict, cell: dict, emit):
    """Self-test arm of the scheduler. It is NOT a detector and does not touch the data.

    It exists because a scheduler that is tested only by running for six days is not tested: it needs a cell that fails on demand, one that exceeds the maximum time and one that keeps the CPU flat, to test the brake, the deadline and the distinction between SLOW and STUCK without waiting for the real campaign.
    """
    sleep_s = float(ch.get("sleep_s", 1.0))
    busy = bool(ch.get("busy_cpu", True))
    stage("trial")
    ballast = None
    if ch.get("rss_mb"):
        # bytearray and not a list: it really goes into RSS, it is not lazy
        ballast = bytearray(int(ch["rss_mb"]) * 1_000_000)
        ballast[::4096] = b"\x01" * len(ballast[::4096])
    if ch.get("fail"):
        raise RuntimeError(ch.get("message", "failure requested by the trial"))
    t0 = time.time()
    if busy:
        # busy loop: CPU time grows, the view must say SLOW
        x = 0.0
        while time.time() - t0 < sleep_s:
            for _ in range(20000):
                x += 1.000001
        outcome = {"rounds": x}
    else:
        # sleeps: CPU time stays flat, the view must say STUCK?
        time.sleep(sleep_s)
        outcome = {"rounds": 0.0}
    outcome["slept_s"] = round(time.time() - t0, 2)
    outcome["ballast_mb"] = len(ballast) / 1e6 if ballast else 0
    subcells = cell.get("subcells") or []
    if not subcells:
        emit(None, outcome)
        return
    # with subcells the trial imitates the Slow Drift supercell: an expensive job done once, and then many rows that
    # reuse it, each written as soon as it exists. It tests that an interruption halfway through a supercell does not
    # lose the judgements already written.
    for i, s in enumerate(subcells):
        time.sleep(float(ch.get("sleep_below_s", 0.3)))
        if ch.get("fail_to_below") == i:
            raise RuntimeError(f"failure requested from the subcell {i}")
        emit(s, dict(outcome, subcell=i))


def run_gate(ch: dict, cell: dict, emit):
    """Anti-leak gate: it calls train_all.leak_gate, it does not rewrite it.

    It is a cell of its own because it is deterministic and depends only on dataset and protocol: measured at 59.0 s on C2/P0 (engine design, section 2.3). Redoing it for every model cell would waste 27.5 minutes per configuration.

    TRAINING AND VALIDATION ONLY. leak_gate reads every run in the folder, sealed and test included (train_all.py:191); rule 5 of the downstream check forbids that to the cross-cutting cells. With split_file in the call the gate runs on _admitted_view, and the verdict certifies the training and validation runs, that is those the screening uses. WITHOUT IT, IT DOES NOT START: the gate without the view reads the test and the sealed boots, and the downstream check would reject it only AFTER the reading. Measured in a trial: the cell without split_file reads 14 test and sealed runs out of 48 of C1 P0 before being rejected. The final launch, which opens the test once, has a call of its own.
    """
    stage("import train_all")
    from ros2_anomaly.pipeline import train_all as train_all
    ds = Path(ch["dataset"])
    if not ds.exists():
        raise FileNotFoundError(f"dataset missing: {ds}")
    proto = ch["protocol"]
    if not ch.get("split_file"):
        raise ValueError(
            "gate without split_file: leak_gate would read every run "
            "of the protocol, test and sealed included, and the cell does not start")
    import tempfile                                            # noqa: PLC0415
    from ros2_anomaly.orchestration import trace_check as CT                             # noqa: PLC0415
    ctx = CT.context(ch.get("dataset_root") or ds.parent, ds.name,
                     ch["split_file"])
    admitted = ctx.training | ctx.validation
    with tempfile.TemporaryDirectory(prefix="view_gate_") as tmp:
        stage("dataset view")
        view = _admitted_view(ds, proto, admitted, ctx, Path(tmp))
        stage(f"leak_gate on {len(view['read_runs'])} admitted runs")
        r = dict(train_all.leak_gate(view["root"], proto))
    # an admitted run left out because of its reference is a run the gate did not look at: "the ok verdict wants all
    # the runs" (train_all.py:186-190), and the same holds here
    if view["runs_removed_for_reference"] and r.get("verdict") == "ok":
        r["verdict"] = "not evaluable"
        r["reason"] = (f"{len(view['runs_removed_for_reference'])} admitted runs "
                       "left out of the view because their reference "
                       "falls outside training and validation")
    r["trace"] = {k: view[k] for k in (
        "read_runs", "read_sessions", "admitted_boots", "filtered_view",
        "removed_runs_by_reason", "runs_removed_for_reference")}
    emit(None, r)


def _fingerprint(cell: dict, name: str) -> str:
    """The cell's fingerprint, which lives at the top level or inside 'fields'.

    The plan writes it at the top level, the scheduler's bridge may move it inside `fields`: both places are checked, and if the value is `not_computed` an empty string is returned, because a cache with `not_computed` inside cannot tell two different datasets apart.
    """
    v = cell.get(name) or (cell.get("fields") or {}).get(name) or ""
    return "" if str(v) in ("", "not_computed") else str(v)


def run_broken_correlation(ch: dict, cell: dict, emit):
    """Broken Correlation arm: it calls eval_harness.evaluate_all.

    The scheduler replaces the three nested for loops of train_all.py (lines 357, 362, 363), not their content. The protocol/model/threshold/fold columns are added as train_all does at lines 374-382, and the per-run detail goes into a separate CSV: the ledger holds ONE row per cell, otherwise the ledger becomes the dataset.

    THE THRESHOLD IS NOT A PARAMETER OF THE HARNESS, IT IS A POLICY. `pooled_pot` is forbidden (pre-registration of the campaign, V49) and the primary policy is per-fold calibration, which the harness does not have: `eval_harness.PER_RUN_THRESHOLDS` admits only `pot` and `quantile`, and `pooled_pot` lives inside `evaluate_all`. The new path lives in `fold_thresholds.py` and calls the same two functions that `evaluate_all` calls for `pooled_pot`, `_prepare_run` and `_finalize_run`: what changes is who decides the threshold, not the detector.
    """
    stage("import harness")
    from ros2_anomaly.pipeline import train_all as train_all
    from ros2_anomaly.detectors.broken_correlation.eval_harness import evaluate_all

    from ros2_anomaly.orchestration import protocol
    from ros2_anomaly.evaluation import fold_thresholds as thresholds

    ds = Path(ch["dataset"])
    proto = ch["protocol"]
    runs_dir = ds / proto
    if not runs_dir.exists():
        raise FileNotFoundError(f"protocol missing: {runs_dir}")

    name = ch["model"]
    # aliases and default kwargs are imported, not copied
    harness_name = train_all.MODEL_ALIASES.get(name, name)
    kw = dict(train_all.MODEL_KWARGS.get(name) or {})
    kw.update(ch.get("model_kwargs") or {})

    # THE METRIC SET IS ALWAYS DECLARED, and without the two forbidden channels. When omitted, the harness default
    # would apply, and the row would only say which of the two: but the default contains
    # io_write_kbs, which lights up only in the probes and betrays the culprit (V10), and the d30_*, which are the
    # same quantity delayed (V09). The scheduler removes them in risolvi_metriche; here it is checked that it did,
    # because a forbidden name that slips through produces a plausible and wrong number.
    allow = ch.get("metric_allowlist")
    if not allow:
        raise ValueError(
            "the call carries no metric_allowlist: without the declared set "
            "the harness default would apply, which contains io_write_kbs and the "
            "d30_* (V09, V10)")
    forbidden = sorted(str(m) for m in allow
                       if str(m) == "io_write_kbs" or str(m).startswith("d30_"))
    if forbidden:
        raise ValueError(f"metric set with forbidden names {forbidden}: "
                         "io_write_kbs betrays the culprit (V10), the d30_* "
                         "are delayed derivatives (V09)")
    extra = {"metric_allowlist": tuple(allow)}

    # V08, the channel of never-seen series off by default. The call can ask for it on only
    # by writing without_unseen=false, and the row carries it.
    without_unseen = bool(ch.get("without_unseen", True))
    never_seen = _switch_off_unseen_channel() if without_unseen else None
    # The scale variant and the operating point, checked before reading
    # any data.
    scale = _scale_of_call(ch)
    relations = _relations_of_call(ch)
    # The edges and the score registry, set with the placeholder and put
    # back to the original without it
    edges = _edges_of_call(ch)
    registry = _score_registry(edges is not None)
    alarms = float(ch.get("alarms_per_hour", thresholds.MAIN_ALARMS_PER_HOUR))
    if alarms not in thresholds.DECLARED_ALARMS_PER_HOUR:
        raise ValueError(f"alarms_per_hour={alarms}: the points declared beforehand are "
                         f"{thresholds.DECLARED_ALARMS_PER_HOUR} (fold_thresholds.py)")
    ref_cache = ch.get("reference_cache")
    if relations is not None and ref_cache:
        # the reference scores of the variant are not those of the plain cell
        ref_cache = str(Path(ref_cache).with_name(Path(ref_cache).name + "_"
                                                  + relations["variant"]))
    if scale is not None and ref_cache:
        # the old cache does not know the scale: the references of the variant go into a cache of their own, or a
        # cell with the variant would read scores computed without it
        ref_cache = str(Path(ref_cache).with_name(Path(ref_cache).name
                                                  + "_excursion_scale"))
    if edges is not None:
        # Meter contract, point 5: with the meter the reference cache is off. Its entries are computed
        # with the edges and do not carry the window_ids, and on P1 the score registry wants pass 1 to redo the fits
        # instead of reading them
        ref_cache = None

    policy = ch["threshold"]
    diagnostics = None
    bc_meter = None
    broken_threshold = None
    forbidden_mark: dict = {}
    source = None

    # WHAT DOES NOT START, before reading any data. evaluate_all runs on the WHOLE protocol
    # folder, test and sealed included, and exclude_folds marks them, it does not remove them (plan._to_exclude).
    # The downstream check would reject the cell for the missing trace, but after the reading: here it is refused
    # before. In the screening the only admitted policies are the per-fold ones, which read the white list of
    # fold_thresholds.py.
    if not ch.get("split_file"):
        raise ValueError(
            "the call carries no split_file: the split is read from the "
            "screening file and is not recomputed from the protocol, which for C3 "
            "gives a different one")
    if policy not in thresholds.PER_FOLD_POLICIES:
        raise ValueError(
            f"threshold {policy!r}: it goes through evaluate_all, which reads every run "
            "of the protocol, test and sealed included. In the screening only "
            f"{sorted(thresholds.PER_FOLD_POLICIES)} apply")

    if policy in thresholds.PER_FOLD_POLICIES:
        # THE SPLIT IS READ FROM THE CALL'S FILE, it is not rebuilt from the protocol. For
        # C1 and C2 the two coincide, for C3 they do not: the protocol recomputes a non-nested split of its own
        # (16/5/5), the screening uses the union of C1 and C2 (16/6/4), a decision of the screening (report B). The boots
        # of the dataset must be exactly those of the file, or the cell does not start.
        stage("fold split")
        from ros2_anomaly.orchestration import trace_check as CT                         # noqa: PLC0415
        bench = protocol.load_boots(ds)
        div = CT.read_split(ch["split_file"], ds.name)
        names = {a.name for a in bench.boots}
        everything = set(div["training"]) | set(div["validation"]) | set(div["test"])
        if names != everything:
            raise ValueError(
                f"{ds}: the boots of the dataset and of the split differ. Only "
                f"in the dataset: {sorted(names - everything)}; only in the file: "
                f"{sorted(everything - names)}")
        split = CT.protocol_split(bench, div)
        judged = tuple(cell.get("judged_folds") or ())
        if not judged:
            raise ValueError(
                "the cell does not declare judged_folds: without knowing which "
                "boots it judges, the threshold cannot be calibrated outside "
                "them, and calibrating it inside them is pooled_pot under another name")
        outside = sorted(set(judged) - set(split.validation))
        if outside:
            raise ValueError(f"judged_folds outside the validation set of the file: "
                             f"{outside}. The screening judges only the validation set")
        # The calibration source comes from the call (report B), and if it is missing only_training applies: decision 3 of
        # the screening amendment, the threshold never on the judged boots.
        source = ch.get("calibration_source") or "only_training"
        stage(f"per-fold calibration {name}")
        fold_arguments = dict(
            dataset=ds, protocol=proto, model=harness_name,
            split=split, bench=bench, judged_boots=judged,
            policy=policy, model_kwargs=(kw or None),
            metric_allowlist=tuple(allow),
            alarms_per_hour=alarms,
            decision_unit=ch.get("decision_unit", "system"),
            calibration_source=source,
            also_pooled_pot=bool(ch.get("also_pooled_pot", False)),
            # The cache of the clean references: it is used only if the cell declares it, and only with the two
            # fingerprints inside the key. Without it every fold redoes the fits of its pool, and the folds are 36
            # on C1_sim, 39 on C2_robot and 125 on C3_sim_robot (measured just now with protocol.nested_splits).
            # With the fingerprints missing the cache stays off: a cache that cannot be verified is worse than no
            # cache.
            cache=ref_cache,
            md5_dataset=_fingerprint(cell, "md5_dataset"),
            code_md5=_fingerprint(cell, "code_md5"),
        )
        if edges is None:
            df, diagnostics = thresholds.evaluate_per_fold(**fold_arguments)
        else:
            # Meter contract, point 1b: with the meter the reference of P0 is 60% of the `__pre`, and with the embargo of
            # 30 the per-fold threshold may break (references under 32 windows). The file counts more than the outcome of
            # the cell: the error goes into the row, every judged run comes out in error (so the cell stays out of the
            # table) and the meter pass runs anyway, with a trace of its own.
            try:
                df, diagnostics = thresholds.evaluate_per_fold(**fold_arguments)
            except Exception as exc:                           # noqa: BLE001
                broken_threshold = f"{type(exc).__name__}: {exc}"[:600]
                stage("meter: the per-fold threshold broke, carrying on")
                import pandas as pd                            # noqa: PLC0415
                present_ = {d.name for d in runs_dir.iterdir()
                            if (d / "meta.json").is_file()}
                index_ = bench.per_name()
                df = pd.DataFrame(
                    [{"run_id": r, "model": harness_name,
                      "error": f"per-fold threshold broken with the meter: {broken_threshold}"}
                     for a in sorted(judged) for r in sorted(index_[a].run)
                     if r in present_])
                diagnostics = None
            stage("meter: scores of the pool and of the judged runs")
            bc_meter = _bc_meter_scores(
                ch=ch, cell=cell, ds=ds, proto=proto, name=name,
                harness_name=harness_name, kw=kw, allow=allow, bench=bench,
                split=split, judged_boots=judged,
                registry=registry, edges=edges,
                trace=(diagnostics or {}).get("trace"))
    else:
        if policy in thresholds.FORBIDDEN_POLICIES:
            # The forbidden policy stays runnable for ONE thing only: measuring how much it moved the false-alarm
            # rate. It needs the declaration in the cell, and the row goes out marked. Without the declaration the
            # cell fails: a forbidden policy that runs out of inertia is exactly how the campaign of that night was
            # born.
            if not cell.get("not_comparable"):
                raise ValueError(
                    f"threshold {policy!r}: {thresholds.FORBIDDEN_POLICIES[policy]}. "
                    "The cell does not carry not_comparable=true, so it is not "
                    "run.")
            forbidden_mark = {
                "not_comparable": True,
                "threshold_crosses_runs": True,
                "outside_from_every_ranking": True,
                "reason_mark": thresholds.FORBIDDEN_POLICIES[policy],
            }
            # with the declaration the name goes to the harness as it is: `pooled_pot` is one of its strategies, and
            # harness_policy refuses the forbidden policies by design, so it is not called here
            mode = policy
        else:
            mode = thresholds.harness_policy(policy)
        stage(f"evaluate_all {name} ({mode})")
        df = evaluate_all(
            runs_dir=runs_dir,
            model_name=harness_name,
            model_kwargs=(kw or None),
            threshold=mode,
            repo_root=ds,
            **extra,
        )

    stage("marking")
    df = df.copy()
    df.insert(0, "protocol", proto)
    df.insert(1, "model", name)
    df.insert(2, "threshold", ch["threshold"])
    rid = "run_id" if "run_id" in df.columns else ("run" if "run" in df.columns else None)
    fold_map = train_all.load_folds(ds)
    df.insert(3, "fold",
              df[rid].astype(str).map(fold_map).fillna("FOLD_UNKNOWN") if rid else "")

    # the two markings of train_all: excluded fold and never-seen culprit. exclude_folds is ALWAYS passed explicitly,
    # never by default: the source default is a July block that does not exist on these datasets and raises SystemExit
    # (trap 1 of the engine design, section 13, measured).
    excl = list(ch.get("exclude_folds") or [])
    df["excluded"] = df["fold"].isin(excl)
    if rid and ch.get("culprit_never_seen", True):
        stage("culprit_never_seen")
        cache: dict[str, bool] = {}
        def _unseen(k: str) -> bool:
            if k not in cache:
                cache[k] = train_all.unseen_culprit(ds, proto, k)
            return cache[k]
        df["culprit_never_seen"] = df[rid].astype(str).map(_unseen)

    if ch.get("perrun_csv"):
        p = Path(ch["perrun_csv"])
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(p, index=False)

    # the summary that goes into the row: the median across boots, and the mean too.
    #
    # ONE SUMMARY ONLY, ON THE JUDGED RUNS, WITH A POSITIVE FILTER. There are no mean or median fields over ALL the runs
    # of the protocol folder: measured on the cell 'corr C1 P0 zero quantile v1', 0.2326 over 48 runs against 0.2158
    # over the 16 judged ones, and the first includes the test boot. Choosing a model on such a field is selection on
    # the test, and a field that exists sooner or later gets used. And the filter is POSITIVE, runs of the boots of
    # judged_fold, not NEGATIVE (not excluded): with the complement, a boot the cell names in neither list would end
    # up among the judged ones.
    import pandas as pd                                        # noqa: PLC0415
    judged_folds = {str(x) for x in (cell.get("judged_folds") or ())}
    judged = df[df["fold"].astype(str).isin(judged_folds)]
    out = {"n_run": int(len(df)), "n_excluded_runs": int(df["excluded"].sum()),
           "n_judged_runs": int(len(judged)),
           "seen_judged_fold": sorted(set(judged["fold"].astype(str)))
           if "fold" in judged.columns else [],
           "fold_in_number_not_judged": sorted(
               set(df["fold"].astype(str)) - set(judged["fold"].astype(str)))
           if "fold" in df.columns else []}
    # THE COLUMN NAMES ARE READ FROM THE RESULT, NOT GUESSED. Before, this list was ("vus_pr", "pr_auc", "roc_auc",
    # "f1", "median_latency_s") and four names out of five do not exist: evaluate_all returns pa_f1, range_f1, fpr,
    # latency_median_s. Checked just now on the real columns of a C1/P0 result. The result was that ONE metric only
    # reached the ledger, silently, against the five the method requires. The missing ones are declared instead of
    # being skipped.
    wanted = ("vus_pr", "pa_f1", "range_f1", "fpr", "latency_median_s",
              "latency_mean_s", "n_predicted_anomaly_windows",
              "threshold_value", "n_unseen_series",
              "pr_auc", "roc_auc", "f1", "median_latency_s")
    missing = []
    for col in wanted:
        if col not in df.columns:
            missing.append(col)
            continue
        if len(judged):
            # Next to the mean over runs and the median across boots, the MEAN PER BOOT,
            # which is the declared statistic (protocol.PRIMARY_AGGREGATION). The mean over runs weighs every boot
            # by the number of its runs.
            try:
                series = pd.to_numeric(judged[col], errors="coerce")
                per_fold = series.groupby(judged["fold"]).mean()
                out[f"{col}_mean_judged"] = float(series.mean())
                out[f"{col}_fold_median_judged"] = float(per_fold.median())
                out[f"{col}_judged_fold_mean"] = float(per_fold.mean())
            except Exception:
                pass
    out["absent_metrics_from_result"] = missing
    # THE PA-F1 IS BANNED FROM THE BODY, AND THE MARK TRAVELS WITH THE NUMBER. "NEVER the point-adjusted F1 to rank
    # models, not even as a check: a random score gets F1PA 0.969 on SWaT, 0.7585 on SMD and 0.9613 on WADI. It
    # appears once only, in an appendix, to quantify its own inflation" (V29). The number is computed because that
    # quantification is needed, and the row carries the mark: whoever builds a table from the ledger must find the
    # ban next to the number and not in a separate document. A PA-F1 in a table of the body produces a comparison
    # sentence (charge D3).
    if any(k.startswith("pa_f1") for k in out):
        out["pa_f1_only_appendix"] = True
        out["pa_f1_reason"] = (
            "point-adjusted: it does not rank the models, it sits in no table "
            "of the body and it is cited in no comparison sentence. It appears "
            "only once in an appendix, to quantify its own "
            "inflation (V29)")
    # A cell in which EVERY run has an error measured nothing, and without this rule it would return 'ok' with only
    # n_run inside. Measured: the cells of the geom_* models (executor TO_WRITE) and the test cells with threshold
    # '__choice_on_validation__' do exactly this, 48 error rows and outcome ok. The error count goes into the row.
    err = pd.Series([""] * len(df), index=df.index)
    if "error" in df.columns:
        # fillna: a NaN would become the string 'nan' and would count as an error
        err = df["error"].fillna("").astype(str).str.strip()
        out["n_runs_in_error"] = int((err != "").sum())
        first = err[err != ""]
        out["first_error_per_run"] = (str(first.iloc[0])[:300]
                                       if len(first) else "")
        out["measured_run_none"] = bool(out["n_runs_in_error"] == len(df))
        # ONE JUDGED RUN IN ERROR KEEPS THE CELL OUT OF THE TABLE. The mean over the others
        # is not the mean of the validation set: it is the mean of the runs on which the model did not break, and a
        # model that breaks precisely on the hard runs comes out rewarded. The cell stays done and the number stays
        # in the row.
        n_err = int((err[judged.index] != "").sum())
        out["n_judged_runs_in_error"] = n_err
        if n_err:
            out["outside_table"] = (f"{n_err} judged runs out of {len(judged)} "
                                    "in error: the mean over the others is not the "
                                    "mean of the validation")
    out["perrun_csv"] = str(ch.get("perrun_csv") or "")
    out["columns_perrun"] = list(df.columns)
    out["metric_allowlist_declared"] = True
    out["calibration_source"] = source
    out["without_unseen"] = without_unseen
    if never_seen is not None:
        out["instances_without_never_seen"] = dict(never_seen)
    # With which scale and at which operating point the row came out,
    # and whether the variant bit
    out["representation"] = str(ch.get("representation") or "-")
    out["alarms_per_hour"] = alarms
    out["variant_scale"] = dict(scale) if scale is not None else None
    out["variant_relations"] = dict(relations) if relations is not None else None
    out["used_reference_cache"] = str(ref_cache or "")
    if edges is not None:
        # What the meter wrote and how many edges it removed
        meter_trace = bc_meter.pop("built_trace", None) if bc_meter else None
        out["meter"] = bc_meter
        out["threshold_of_today_broken"] = broken_threshold
        if diagnostics is None and meter_trace is not None:
            # the per-fold threshold is not there: the trace is the pass's own
            out["trace"] = meter_trace
    # The five columns of the dashboard, on the judged runs without error. false alarms = fpr times
    # 360 windows of 10 s, that is false windows per system hour; rank = share of runs with the culprit on top of the
    # localisation vote (top_node_overall), because the harness keeps three of them.
    try:
        sane = judged[err[judged.index] == ""]
        man = json.loads((ds / "manifest.json").read_text()).get("runs") or {}

        def target(k):
            v = man.get(str(k)) or {}
            return str(v.get("target") or v.get("target_name") or "").lstrip("/")
        boots = sane["fold"].astype(str).tolist()
        rid_ = sane[rid].astype(str).tolist() if rid else [""] * len(sane)

        def col(c):
            return sane[c].tolist() if c in sane.columns else [None] * len(sane)
        det = [None if d is None else float(float(d) > 0)
               for d in col("n_detected_segments")]
        top = [None if (t is None or not target(k)) else
               float(str(t).lstrip("/") == target(k))
               for t, k in zip(col("top_node_overall"), rid_)]
        out["validation_synthesis"] = _summary(
            primary=("vus_pr", list(zip(boots, col("vus_pr")))),
            detected=list(zip(boots, det)),
            latency=list(zip(boots, col("latency_median_s"))),
            false_alarms=("fpr_x360", [(a, None if f is None else float(f) * 360.0)
                                       for a, f in zip(boots, col("fpr"))]),
            rank=("quota_top1", list(zip(boots, top))), n_runs=len(sane),
            note=f"{len(sane)} judged runs without error out of {len(judged)}")
    except Exception as e:                                     # noqa: BLE001
        out["validation_synthesis"] = {"error": f"{type(e).__name__}: {e}"[:200]}
    # The threshold calibration goes into the row in full: the operating point with its TWO quantities, the resolution
    # of the reference, the expected false alarms, how many windows the embargo removed and from which pool the
    # threshold comes. Without these fields the `threshold` column would only say a name, and "threshold" is one of the
    # six coordinates that make a number reproducible (the warning before launching the models).
    if diagnostics is not None:
        out["calibration"] = diagnostics["calibration"]
        out["pool_calibration"] = diagnostics["pool"]
        out["reference_calibration"] = diagnostics["references"]
        out["failed_reference_calibration"] = diagnostics["failed_references"]
        out["calibration_n_distinct_sessions"] = diagnostics[
            "n_sessions_of_distinct_reference"]
        if "pooled_pot_marked" in diagnostics:
            out["pooled_pot_marked"] = diagnostics["pooled_pot_marked"]
        # The trace with the exact names, which the downstream check
        # rereads, and the threshold of every machine (on C3 there are two, and `calibration` alone shows their summary).
        out["trace"] = diagnostics.get("trace")
        out["calibration_per_machine"] = diagnostics.get("calibration_per_machine")
    # With per-fold calibration the DataFrame carries ONLY the judged runs, and with the positive filter the summary
    # is on the judged runs in the other branch too: there is no summary over all the runs.
    out["summary_over_all_runs"] = False
    if forbidden_mark:
        out.update(forbidden_mark)
    emit(None, out)


def run_slow_drift(ch: dict, cell: dict, emit):
    """Slow Drift supercell: ONE scoring, all the judgements that reuse it.

    Measured (engine design, section 2.4): the scoring of tcn_ae costs 143.2 s and a judgement 0.64 s on average, that is 224 to 1. With twelve judgements the supercell costs 151 s against the 1,726 s of twelve independent cells: a factor of 11.4. It is the road griglia_slow_drift.py has already taken; here the only addition is that every judgement writes its row as soon as it finishes.

    Four rules of the screening. (1) The bench must carry its trace (build_campaign_bench.py --splits, benches_20261021): a bench without a trace is an older bench, which can put validation boot 120 and test boot 123 into training, and it is refused before the fit. (2) The model receives the cell's hyperparameters (model_kwargs) plus the seed: before it received only the seed, and the levers of the grid were inert (25,728 cells for 384 computations in wave_10). (3) Every judgement passes accumulation, calibration and k_calibrator to evaluate_slow_drift.evaluate, and asks for the per-run detail, which goes into perrun/<signature>.json with the boot of every run: the ledger row stays without lists. (4) The counters of the internal condition come from the trace (the judgement's counters), and the trace goes into the result.
    """
    import functools
    import inspect
    from ros2_anomaly.pipeline import evaluate_slow_drift as V

    bench_p = Path(ch["bench"])
    ds = Path(ch["dataset"])
    for p in (bench_p, ds):
        if not p.exists():
            raise FileNotFoundError(f"path missing: {p}")
    if not ch.get("perrun_dir"):
        raise ValueError("the call carries no perrun_dir: the per-run detail "
                         "would have nowhere to go")

    stage("loading bench")
    with open(bench_p, "rb") as f:
        bench = compat.load_pickle(f)
    trace = bench.get("trace") if isinstance(bench, dict) else None
    if not isinstance(trace, dict) or not trace:
        raise ValueError(
            f"bench {bench_p} carries no trace: it was built without "
            "the splits of the screening, and from a bench without a trace one cannot tell on "
            "which boots it learned, calibrated and judged. Rebuild it with "
            "build_campaign_bench.py --splits")
    if not ch.get("split_file"):
        raise ValueError("the call carries no split_file: the split of the "
                         "bench cannot be compared with that of the cells")
    from ros2_anomaly.orchestration import trace_check as CT                             # noqa: PLC0415
    div = CT.read_split(ch["split_file"], str(cell.get("dataset") or ds.name))
    tdiv = trace.get("split") or {}
    different = [k for k in ("training", "validation", "test")
                 if set(tdiv.get(k) or ()) != set(div[k])]
    if different:
        raise ValueError(f"bench {bench_p} was built with another split "
                         f"(different sets: {different}) from that of the call "
                         f"{ch['split_file']}")
    fingerprint = hashlib.sha256(json.dumps(trace, sort_keys=True, default=str)
                                 .encode()).hexdigest()
    compact = _compact_sd_trace(trace)
    boot_of = dict(trace.get("boot_of") or {})
    counters = dict((trace.get("counters") or {}).get("judgement") or {})
    rep = ch["representation"]
    if rep not in bench:
        raise KeyError(f"representation {rep} missing from the bench: {list(bench)}")
    data = bench[rep]
    man = json.loads((ds / "manifest.json").read_text())["runs"]

    # THE CATALOGUE PREFIX MUST BE STRIPPED. The catalogue calls the models `robust_zscore_segment_mean_sd` because `id` must be unique
    # across all arms, while the registry of valuta_l3 knows them bare: `pure_zeta`. Measured: without the stripping 82
    # cells fail with «not in the registry» on robust_zscore_segment_mean_sd, segment_null and
    # robust_zscore_segment_publication_sd, and the whole Slow Drift arm dies, 26,112 cells. It is the same defect as
    # the `name_free_` prefix in the scheduler: it is stripped HERE, in one place only, and not entry by entry in the
    # catalogue.
    name = ch["model"]
    bare = slow_drift_registry_key(name)
    reg = V.load_models([bare])
    if bare not in reg:
        everything = sorted(V.load_models(None))
        raise KeyError(f"model {name} (bare: {bare}) is not in the registry. "
                       f"The twenty in the registry are {everything}")
    name = bare
    Base = reg[name]

    seed = ch.get("seed")
    if seed is not None and not V._accepts_seed(Base):
        # no pretending: five seeds on a deterministic model are five identical rows, and the plan already knows it
        # from _accepts_seed
        raise ValueError(f"{name} does not accept a seed, but the cell asks for {seed}")
    # The hyperparameters go to the constructor, as in auscult.py:1169-1172. They are
    # checked against the signature BEFORE the fit: a name the constructor does not know would kill the cell after
    # minutes of loading, and one that a **kw swallows cannot be seen here, but it stays written in the row.
    kw = {k: v for k, v in dict(ch.get("model_kwargs") or {}).items()
          if not str(k).startswith("__")}
    if "seed" in kw:
        raise ValueError("the seed belongs in the cell's seed field, not among the "
                         "hyperparameters: two different seeds in the same row")
    try:
        inspect.signature(Base).bind_partial(**kw)
    except TypeError as e:
        raise ValueError(f"{name} does not accept the hyperparameters {sorted(kw)}: {e}") from e
    if seed is not None:
        kw_and_seed = dict(kw, seed=seed)
    else:
        kw_and_seed = dict(kw)
    Cls = functools.partial(Base, **kw_and_seed) if kw_and_seed else Base

    # ONLY THE HOOK of the meter for the Slow Drift. The score of each
    # evaluation is written by evaluate_slow_drift.evaluate, which receives the placeholder, the scores folder (the
    # same as the Broken Correlation's, sibling of perrun/) and the signature. The function's signature is checked
    # BEFORE the scoring, which costs minutes: an evaluate that does not yet know `meter` makes the cell fail with its
    # reason, instead of letting it run without writing the file.
    meter = ch.get("meter")
    if meter:
        if str(meter) not in DECLARED_METERS:
            raise ValueError(f"meter {meter!r} is not declared: this worker "
                             f"can only run {DECLARED_METERS}")
        scores_dir = Path(ch["perrun_dir"]).parent / "scores"
        try:
            inspect.signature(V.evaluate).bind_partial(
                meter=str(meter), scores_dir=str(scores_dir), signature="",
                subcell="")
        except TypeError as e:
            raise RuntimeError(
                "METER: the cell carries the placeholder but evaluate_slow_drift.evaluate does not "
                f"accept meter, scores_dir, signature and subcell ({e}): "
                "the scores "
                "file would not be written, and the cell does not start") from e

    stage(f"scoring {name}")
    t0 = time.time()
    scores = V.train_and_score(Cls, data)
    dt_scores = time.time() - t0

    subcells = cell.get("subcells") or [{"signature": cell["signature"],
                                           "label": cell.get("label", ""),
                                           "fields": {}, "judgement": {}}]
    for s in subcells:
        g = dict(s.get("judgement") or {})
        mode = g.get("mode", "accumulated")
        boot = g.get("accumulation", "historical")
        cal = g.get("calibration", "historical")
        # Quantile and k from the JUDGEMENT. The quantile is needed only by the instantaneous
        # mode (valuta_l3 401-402) and the call always carries it at 0.999; the calibrator's k comes from the judgement too,
        # otherwise the six accumulation functions run with their 0.25.
        quant = float(g.get("quantile", ch.get("quantile", 0.999)))
        k_cal = float(g.get("k_calibrator", 0.25))
        # with the instantaneous mode the per-series threshold is an ACCUMULATION threshold and would be ignored
        # silently: it is not passed, as the command line of valuta_l3 already does with an explicit error
        sps = g.get("threshold_per_series", 20.0) if mode == "accumulated" else None
        stage(f"judgement {mode}/{boot}/{cal}/k={k_cal}")
        tg = time.time()
        # With the meter evaluate writes scores_dir/<signature>__<subcell>.npz (contract, point 4). The
        # signature is that of the supercell and the subcell is the signature of the ledger row, so two subcells do
        # not overwrite each other and every file can be found from its row; without real subcells evaluate picks
        # the subcell from the judgement's parameters
        meter_kwargs = {}
        if meter:
            meter_kwargs = {"meter": str(meter), "scores_dir": str(scores_dir),
                            "signature": str(cell["signature"]),
                            "subcell": (str(s["signature"]) if cell.get("subcells")
                                           else None)}
        r = V.evaluate(name, Cls, data, man, quant, mode,
                       float(g.get("accumulation_threshold", 20.0)), cal, scores,
                       threshold_per_series=sps, accumulation=boot,
                       restarts=g.get("restarts"), step=g.get("step"),
                       k_calibrator=k_cal, detail_per_run=True, **meter_kwargs)
        r = dict(r)
        per_run = list(r.pop("per_run", None) or [])
        for x in per_run:
            x["boot"] = boot_of.get(x["run"], "BOOT_UNKNOWN")
        signature_s = (s or cell)["signature"]
        creep = [x for x in per_run if x.get("family") == "creep"
                 and x.get("detected") is not None]
        negatives = [x for x in per_run if x.get("negative_check")]
        fn = sum(int(x.get("false_alarms") or 0) for x in negatives)
        dn = sum(int(x.get("windows_neg") or 0) for x in negatives)
        summary = _summary(
            primary=("auc_culprit", [(x["boot"], x.get("auc_culprit"))
                                       for x in creep]),
            detected=[(x["boot"], 1.0 if x["detected"] else 0.0) for x in creep],
            latency=[(x["boot"], x.get("latency_s")) for x in creep
                     if x["detected"]],
            # the bench counts per (window, node), not per system hour: the false-alarm column is the share on the
            # judged baselines, and the name says so instead of pretending a unit that is not there
            false_alarms=("baseline_false_alarms_share", [("all", fn / dn)] if dn else []),
            rank=("culprit_percentile", [(x["boot"],
                                            x.get("culprit_percentile"))
                                           for x in creep]),
            n_runs=len(creep), note=f"{len(creep)} creep runs judged, "
                                    f"{len(negatives)} baselines as negatives")
        p = _write_json_atomic(Path(ch["perrun_dir"]) / f"{signature_s}.json", {
            "signature": signature_s, "supercell_signature": cell.get("signature"),
            "label": (s or cell).get("label"), "dataset": ds.name,
            "model": name, "model_kwargs": kw, "seed": seed,
            "representation": rep, "judgement": g, "k_calibrator": k_cal,
            "quantile": quant, "aggregation": "fold_mean",
            "trace_sha256": fingerprint, "validation_synthesis": summary,
            "per_run": per_run})
        r["t_score_s"] = round(dt_scores, 2)
        r["t_fit_s"] = round(float(scores.get("t_fit", 0.0)), 2)
        r["t_judgement_s"] = round(time.time() - tg, 3)
        r.update(k_calibrator=k_cal, quantile_used=quant, judgement=g,
                 model_kwargs=kw, perrun_json=str(p), n_detail_runs=len(per_run),
                 validation_synthesis=summary, condition_counters=dict(counters),
                 trace=compact, trace_sha256=fingerprint, bench=str(bench_p))
        emit(s, r)


def _executor_module(raw: str) -> str:
    """The package module that runs an executor named in a cell.

    Cells on disk name the executor the way the worker of the frozen launch found it: a bare module name that was on its sys.path (`valuta_l1`, `run_name_free`), a file name next to the old worker (`run_step.py`), or a repository path (`experiments/agnostica/esegui_agnostica`, `orchestratore/esegui_meccanismi.py`). All of them are translated through ros2_anomaly.compat; a name that compat does not know (for example a module of the new package) is used as it is.
    """
    name = str(raw).strip()
    if "/" in name or name.endswith(".py"):
        path = name if name.endswith(".py") else name + ".py"
        module = compat.new_script_module(path)
        if module:
            return module
        bare = path[:-3].strip("/")
        if "/" not in bare:
            # a bare file name: the old worker found it next to itself
            return compat.new_module_name(bare)
        return bare.replace("/", ".")
    return compat.new_module_name(name)


def _old_module_label(raw: str) -> str:
    """The value the worker of the frozen launch wrote in the row's `modulo` field for this executor.

    It is kept so that rows stay comparable with the old ones and the dashboard, which recognises the lane by `run_name_free` and `run_mechanisms` inside `modulo`, keeps working. The worker of the frozen launch turned a path into a dotted name and imported it; `orchestrator.*` was not importable, so for those it loaded the file from the campaign folder and wrote "<name> (dal file <path>)".
    """
    name = str(raw)
    if "/" not in name and not name.endswith(".py"):
        return name
    bare = name[:-3] if name.endswith(".py") else name
    dotted = bare.strip("/").replace("/", ".")
    if dotted.split(".")[0] == "orchestrator":
        old_file = CAMPAIGN_DIR / (bare + ".py")
        return f"{old_file.stem} (from the file {old_file})"
    return dotted


def run_script(ch: dict, cell: dict, emit):
    """Step and name-free lane: the script's main() is called, in process.

    All three Step scripts and run_name_free have main(argv=None), checked: argv is passed and the exit code is read. No other process is launched inside this one, because the per-cell process already exists and it is this one.

    EVERY PATH IS PASSED IN FULL AND CHECKED BEFORE.
    step_multi_method.py reads the real-node faults from the default dataset if --ds-overt is not passed, and the first time it read the July data. A cell that runs on the wrong dataset produces a plausible number, and that is the worst fault of all.
    """
    import importlib

    # A call declared not launchable is not attempted: the cell goes out with the real reason, not with argparse's
    # exit code 2. See the note in the scheduler on the Step arm.
    if ch.get("not_launchable"):
        raise RuntimeError(f"CELL NOT LAUNCHABLE: {ch['not_launchable']}")

    raw = ch["modulo"]            # for example 'valuta_l1', 'run_step.py' or 'orchestratore/esegui_meccanismi.py'
    argv = [str(x) for x in (ch.get("arguments") or [])]

    # The catalogue declares some executors as a PATH and others as a MODULE, and the cells on disk carry the names of
    # the layout of the frozen launch. Both are translated here, in one place only, to the module of the package that
    # replaced them; the label written in the row stays the one the worker of the frozen launch wrote.
    module = _executor_module(raw)
    label = _old_module_label(raw)
    if module != raw:
        stage(f"executor translated: {raw} -> {module}")

    # every path declared in the cell must exist now, before starting
    for key, value in (ch.get("paths") or {}).items():
        if not Path(value).exists():
            raise FileNotFoundError(f"{key} does not exist: {value}")

    stage(f"import {module}")
    m = importlib.import_module(module)
    if not hasattr(m, "main"):
        raise AttributeError(f"{module} has no main(): I do not know how to call it, "
                             f"and I do not invent a fallback")
    stage(f"{module}.main")
    t0 = time.time()
    try:
        code = m.main(argv)
    except TypeError:
        # main() without argv: it goes through sys.argv, as in the source
        old_argv = sys.argv
        try:
            sys.argv = [label] + argv
            code = m.main()
        finally:
            sys.argv = old_argv
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    code = 0 if code is None else int(code)
    if code != 0:
        raise RuntimeError(f"{label}.main returned {code}")
    out = {"modulo": label, "exit_code": code,
           "t_script_s": round(time.time() - t0, 2)}
    folder = _out_folder(ch)
    if folder is not None:
        out["out"] = str(folder)
        out["out_exists"] = folder.exists()
        # THE COUNTERS OF THE INTERNAL CONDITION ARE READ FROM AN EXACT PATH, not from the first file found.
        # `<out>/outcome.json` and nothing else: a reader that takes the first file in alphabetical order, does not find
        # the verdict columns and approves, lets into the table cells declared FAILED by the mechanism itself. If the file is not there or does not carry the counters, nothing is put here: the arm's condition
        # will find the counters missing and decide by itself, and for the Step a missing counter rejects.
        p = folder / "outcome.json"
        out["outcome_json"] = str(p)
        out["outcome_json_exists"] = p.is_file()
        if p.is_file():
            try:
                d = json.loads(p.read_text())
            except Exception as e:                             # noqa: BLE001
                out["outcome_json_unreadable"] = str(e)[:200]
                d = {}
            if isinstance(d.get("condition_counters"), dict):
                out["condition_counters"] = d["condition_counters"]
            for k in ("state", "reason"):
                if d.get(k) is not None:
                    out[f"executor_{k}"] = d[k]
            # The executor's trace goes into the result, where the downstream check rereads
            # it and where it stays verifiable from the ledger even if the output folder disappears. If outcome.json
            # does not carry it, nothing is invented: the check will find the trace missing and reject the cell.
            if isinstance(d.get("trace"), dict):
                out["trace"] = d["trace"]
                out["trace_from"] = str(p)
            # the protocols the script really ran: they tell the check which own reference applies to the judged runs
            pr = d.get("protocols")
            if isinstance(pr, dict):
                out["run_protocols"] = sorted(str(x) for x in pr)
            elif isinstance(pr, (list, tuple)):
                out["run_protocols"] = [str(x) for x in pr]
        # The five dashboard columns from cells.csv, on the runs of the judged boots only
        try:
            out["validation_synthesis"] = _summary_from_cells_csv(
                folder / "cells.csv", cell.get("judged_folds")
                or (cell.get("fields") or {}).get("judged_folds"))
        except Exception as e:                                 # noqa: BLE001
            out["validation_synthesis"] = {"error": f"{type(e).__name__}: {e}"[:200]}
    emit(None, out)


def _mechanisms_condition(cell: dict, res: dict, conditions) -> dict:
    """The SECOND check of the nine mechanisms, independent of the first.

    The gate that bites lives inside every mechanism and marks its row in `cells.csv` as `FAILED`. This one REREADS it with the conditions declared in `conditions.CONDITIONS_MECHANISMS`, which are written in a file the mechanism does not import: two readings of the same gate that do not talk to each other, and that is the point. If they diverge, `discordant` says so and the row carries it: one of the two is wrong and gets looked at, instead of being discovered later.

    It invents nothing. If `outcome.json` or `cells.csv` are not there, the state is `internal_condition_not_verifiable`: a declared absence is not a passed condition.
    """
    import csv                                                 # noqa: PLC0415

    argv = [str(x) for x in ((cell.get("call") or {}).get("arguments")
                             or ())]
    out_dir = None
    for i, a in enumerate(argv):
        if a == "--out" and i + 1 < len(argv):
            out_dir = Path(argv[i + 1])
    mech_name = ""
    if out_dir is not None and (out_dir / "outcome.json").is_file():
        try:
            mech_name = str(json.loads(
                (out_dir / "outcome.json").read_text()).get("mechanism") or "")
        except Exception:                                      # noqa: BLE001
            mech_name = ""
    if mech_name not in conditions.mechanism_names():
        res["internal_condition"] = {
            "state": conditions.UNVERIFIABLE,
            "reason": (f"it is not known which mechanism ran: --out {out_dir} and "
                       f"outcome.json says {mech_name!r}, and the declared names "
                       f"are {list(conditions.mechanism_names())}")}
        res["valid_cell"] = False
        res["enters_in_table"] = False
        return res

    p = (out_dir / "cells.csv") if out_dir is not None else None
    if p is None or not p.is_file():
        res["internal_condition"] = {
            "state": conditions.UNVERIFIABLE,
            "reason": f"{mech_name} did not leave cells.csv in {out_dir}"}
        res["valid_cell"] = False
        res["enters_in_table"] = False
        return res

    with p.open(newline="") as f:
        rows = list(csv.DictReader(f))
    # The per-cell conditions are those that `cells.csv` can support. The others (invariance to renaming, band across
    # seeds) the mechanism measures ONCE per cell in its `invariance` and `seeds` modes, not per run, and judging them
    # here on a row that does not carry them would mean rejecting for a missing field.
    own_ok = sum(1 for r in rows if str(r.get("outcome")) == "ok")
    reread, disagreements, without_field, good = {}, [], 0, 0
    for r in rows:
        all_verdicts = conditions.check_mechanism(
            mech_name, conditions.translate(mech_name, r))
        # A condition whose counter is not in `cells.csv` is NOT judged here: it is counted. Rejecting for a missing
        # field would confuse ignorance with a verdict, and the missing field is fixed by writing it in the
        # mechanism's output.
        verdicts = [v for v in all_verdicts
                    if v.state != conditions.UNVERIFIABLE]
        without_field += len(all_verdicts) - len(verdicts)
        state, _ = (conditions.mechanism_outcome(verdicts) if verdicts
                    else (conditions.UNVERIFIABLE, {}))
        reread[state] = reread.get(state, 0) + 1
        # A RUN COUNTS ONLY IF THE TWO READINGS DO NOT CONTRADICT EACH OTHER. Its gate must say ok, and the
        # independent rereading must not say FAILED. An UNVERIFIABLE rereading does not reject: it is ignorance, and
        # it is counted in `conditions_without_their_counter_in_cells_csv`. Without this line M5 would go out `ok` with
        # one run out of nine, while its declared conditions reject it on all nine: the cell would contradict the verdict
        # of the eight and nobody would see it.
        # A REREADING THAT DID NOT VERIFY DOES NOT COUNT AS A VERIFICATION: with the rereading at
        # `internal_condition_not_verifiable` the reason would say "and the independent rereading" as if it had
        # confirmed. Only an explicit `ok` counts: everything else, FAILED included and not verifiable included, does not
        # count as good.
        if str(r.get("outcome")) == "ok" and state == "ok":
            good += 1
        if (state == "ok") != (str(r.get("outcome")) == "ok"):
            disagreements.append({"run": r.get("run"), "suo": r.get("outcome"),
                                  "reread": state,
                                  "reason": str(r.get("reason") or "")[:160]})
    how_many = len(rows)
    # THE CELL ROWS, which are not runs. The executor writes `(all)` when the condition is not readable and
    # `(guard on the runs)` when the mechanism judged runs that had not been asked of it. They are verdicts on the
    # CELL, not on a run, and a FAILED one of them throws the cell away even if the runs pass: otherwise M3 can judge 6
    # runs outside its own fold and the cell still goes out `ok`. The fold is not a suggestion.
    guards = [r for r in rows
              if str(r.get("run") or "").startswith("(")
              and str(r.get("outcome")) != "ok"]
    is_good = good > 0 and not guards
    res["internal_condition"] = {
        "state": ("valid" if is_good else conditions.FAILED),
        "mechanism": mech_name,
        "reason": (f"{good} runs out of {how_many} passed the gate of the "
                   f"mechanism AND the independent rereading" if is_good else
                   (f"{mech_name}: verdict of the CELL failed, "
                    + "; ".join(str(g.get("reason") or "")[:200]
                                for g in guards[:2])) if guards else
                   f"NONE of the {how_many} runs passes the gate of "
                   f"{mech_name} and the rereading of its declared "
                   f"conditions: the cell carries no number and is not "
                   f"interpreted"),
        "valid_runs": good,
        "verdicts_of_failed_cell": [str(g.get("run")) for g in guards],
        "run_ok": own_ok, "failed_runs": how_many - own_ok,
        "rereadings_of_declared_conditions": reread,
        "conditions_without_their_counter_in_cells_csv": without_field,
        "discordant": disagreements[:10],
        "discordant_how_many": len(disagreements)}
    res["valid_cell"] = bool(is_good)
    res["enters_in_table"] = bool(is_good)
    if not is_good:
        res["cell_to_discard"] = True
    return res


def apply_internal_condition(cell: dict, res: dict) -> dict:
    """THE NEW RULE: every arm declares a condition on its own state.

    "Every arm declares a verifiable condition on its own internal state, and if the condition is not met the cell is FAILED, not a result." It comes from a measured mistake: a name-free arm returned 0.224, which was exactly the null floor, because the threshold had also killed the canonical model, and the number looked like a result (`prova_senza_nomi/RISULTATO.md:38-40`).

    HERE THE RULE BECOMES EXECUTABLE. `conditions.py` existed and nobody called it: checked with grep, zero occurrences of the conditions module in this file. A rule that lives in a module nobody imports is not a rule, it is a document.

    WHAT IT DOES AND WHAT IT DOES NOT DO. It does not invent a verdict: if the arm did not write the counters its condition requires, the state is `internal_condition_not_verifiable` and the row says so. A declared absence and a passed condition are not the same thing, and keeping them apart is the point: the first is fixed by writing the counter, the second is a result.
    """
    from ros2_anomaly.orchestration import conditions

    which = {
        "broken_correlation": conditions.ARM_CORR_BY_NAME,
        "step": conditions.ARM_STEP,
        "slow_drift": conditions.ARM_SLOW_DRIFT,
        "transfer": conditions.ARM_ADAPTATION,
    }
    checks = {
        conditions.ARM_CORR_BY_NAME: conditions.check_corr_by_name,
        conditions.ARM_CORR_CANONICAL: conditions.check_corr_canonical,
        conditions.ARM_STEP: conditions.check_step,
        conditions.ARM_SLOW_DRIFT: conditions.check_slow_drift,
        conditions.ARM_ADAPTATION: conditions.check_adaptation,
        conditions.ARM_INTERVAL_RULE: conditions.check_interval_rule,
        conditions.ARM_MATERIAL: conditions.check_material,
    }
    arm = cell.get("arm")
    if arm == "reserved":
        arm = cell.get("model_arm") or arm

    # THE NAME-FREE ARM, when the executor is the one of the nine mechanisms. `conditions.CONDITIONS_MECHANISMS` has
    # all nine entries, and without this branch the row would go out `not_declared`: a cell in which EVERY run failed
    # its own gate would go out `ok`, because the executor returns 0 by choice ("a FAILED cell is a result, not an
    # error") and nobody would reread its verdict. M4 is exactly that case: 0 valid cells out of 19, and the ledger row
    # would be `ok`.
    #
    # THE AGGREGATION RULE, and it is not invented: the cell is a result on the runs that passed the gate, and if NONE
    # passes it there is no number to read, so the cell is FAILED. It is the same reading as the cards: M7b "43 ok and
    # 2 FAILED" is a result, M4 "0 valid cells out of 19" is not.
    executor = str(cell.get("executor")
                   or (cell.get("fields") or {}).get("executor") or "")
    if arm == "name_free" and (executor.endswith("run_mechanisms.py")
                               or _executor_module(executor) == RUN_MECHANISMS_MODULE):
        return _mechanisms_condition(cell, res, conditions)

    # The canonical lane has a condition of its own: the by-name model must be off, not just little used.
    if cell.get("representation") == "canonical_without_names" \
            or (cell.get("fields") or {}).get(
                "representation") == "canonical_without_names":
        name = conditions.ARM_CORR_CANONICAL
    else:
        name = which.get(arm)
    if name is None:
        res["internal_condition"] = {
            "state": "not_declared",
            "reason": (f"the arm {arm!r} has no internal condition "
                       "declared in conditions.py. It must be written there, not "
                       "guessed here")}
        return res
    counters = dict(res.get("condition_counters") or {})
    v = checks[name](counters)
    res["internal_condition"] = v.riga()
    # THREE STATES, NOT TWO, AND THE DIFFERENCE IS THE POINT.
    #   valid        -> the cell is a result and can enter a table;
    #   FAILED       -> the condition was verified and does NOT hold: the cell is not a result and is thrown away, not
    #                   interpreted. It is the case of the name-free arm that returned the null floor because the
    #                   threshold had also killed the canonical one;
    #   unverifiable -> the arm did not write the counters. It is NOT the same thing as "does not hold": it is
    #                   ignorance, not a verdict. The cell stays done, its number stays on disk, and the row carries
    #                   enters_in_table=False, because "UNMEASURABLE is a first-class outcome" (P26) and "the verdict
    #                   is read from the register, not assumed" (D36). Throwing the cell away here would mean redoing
    #                   forever a job that succeeded.
    #
    # THE STATE OF THE ADAPTERS, AND IT MUST BE SAID: no adapter writes `condition_counters` yet, because the real
    # counts live INSIDE the repository's models (`maha_node._node_models` against `_pooled`) and `evaluate_all` does
    # not expose them. So every such cell goes out not verifiable and none enters a table until those counters are
    # written. It is the biggest debt left, and it is better to see it in every row than to discover it at the end.
    res["valid_cell"] = bool(v.valid)
    res["enters_in_table"] = bool(v.valid)
    if v.state == conditions.FAILED:
        res["cell_to_discard"] = True
    return res


def run_floors(ch: dict, cell: dict, emit):
    """The floors of ONE evaluation set, all together, once.

    WHY A SEPARATE CELL AND NOT A PIECE OF THE MODEL CELL. "The floors are computed on the SAME evaluation set, with the SAME aggregation as the models, and ONCE PER SET, not once per model. The mistake of aggregating them differently made three of the project's numbers irreproducible" (P28). And they are ROWS of the same table, not an appendix (P06, P30).

    THE FLOOR THAT MATTERS MORE THAN THE OTHERS, and that was missing: the CONSTANT NODE. The target is /move_group in 44 runs out of 44 of the real-node arm and in 22 out of 57 of C2, so an attributor that always answers "/move_group" has accuracy 1.000 on that arm and 0.39 on the whole set. No attribution number is published without that floor in the same row (P32, P45).

    AND THE RANDOM FLOOR IS A DISTRIBUTION, NOT A DRAW. Over 400 seeds the VUS-PR of a random score lies between 0.7672 and 0.8517 with median 0.8068, and the declared seed of that night fell at the 7.5th percentile: a single draw is not a floor, it is a lucky number (charge D4).
    """
    stage("import floors")
    from ros2_anomaly.orchestration import floors

    ds = Path(ch["dataset"])
    proto = ch["protocol"]
    judged = list(ch.get("judged_folds") or ())
    if not judged:
        raise ValueError(
            "the floors cell does not declare judged_folds: a floor without "
            "its set is not a floor, because the floor is not a number, it is a "
            "function of the set (P47)")
    runs_dir = ds / proto
    if not runs_dir.exists():
        raise FileNotFoundError(f"protocol missing: {runs_dir}")

    # THE VIEW. The admitted boots cannot be the judged ones plus excluded_fold, because excluded_fold is
    # the complement over the whole dataset (plan._to_exclude), test included; and the oracle's template opens the
    # __test of EVERY run in the manifest before filtering by boot (the labels per boot of the floors module). With
    # split_file the floors run on _admitted_view with training and validation, which is rule 5 of the downstream
    # check; WITHOUT IT THEY DO NOT START, for the same reason as the gate: the downstream check would reject after
    # reading. The sealed boots and the reserved stay out twice: the view does not have them, and
    # admitted_boots does not name them (D10).
    if not ch.get("split_file"):
        raise ValueError(
            "floors without split_file: the oracle's template would open the "
            "__test of every run in the manifest, test included, and the cell does not start")
    import tempfile                                            # noqa: PLC0415
    from ros2_anomaly.pipeline import train_all as train_all
    from ros2_anomaly.orchestration import trace_check as CT                             # noqa: PLC0415
    with tempfile.TemporaryDirectory(prefix="view_floors_") as tmp:
        ctx = CT.context(ch.get("dataset_root") or ds.parent, ds.name,
                         ch["split_file"])
        stage("dataset view")
        view = _admitted_view(ds, proto, ctx.training | ctx.validation,
                              ctx, Path(tmp))
        ds_read = view["root"]
        admitted = list(view["admitted_boots"])
        stage("which runs")
        fold_map = train_all.load_folds(ds_read)
        run_set = sorted(r.name for r in (ds_read / proto).iterdir()
                         if r.is_dir() and fold_map.get(r.name) in judged)
        if not run_set:
            raise ValueError(
                f"no run of {runs_dir} belongs to the judged boots "
                f"{judged}: the set is empty and the floor is not defined")

        stage(f"floors on {len(run_set)} runs")
        rows = floors.set_floors(
            dataset=ds_read, protocol=proto, run=run_set,
            metric_allowlist=tuple(ch.get("metric_allowlist") or ()) or None,
            list=tuple(ch.get("list") or ()) or None,
            admitted_boots=admitted)

    # COMPLETENESS IS CHECKED, NOT HOPED FOR. A missing floor must appear as MISSING in the row: a number without its
    # floor next to it is not published (P27), and a row that keeps quiet about a missing floor makes publishable a
    # number that is not.
    missing = [n for n in (ch.get("list") or ()) if n not in rows]
    result = {"n_run": len(run_set), "run": run_set[:12],
              "floors": rows, "missing_floors": missing,
              "metric_set": ch.get("metric_set"),
              "aggregation": "the same as the models: mean of folds "
                              "primary, median per recording "
                              "declared secondary"}
    result["trace"] = {"judged_runs": run_set,
                         **{k: view[k] for k in (
                             "read_runs", "read_sessions", "admitted_boots",
                             "filtered_view", "removed_runs_by_reason",
                             "runs_removed_for_reference")}}
    emit(None, result)


def run_reserved(ch: dict, cell: dict, emit):
    """The reserved arm: the executor is that of the model's arm.

    Reserved has no executor of its own, and must not have one: the question is whether THE SAME models, with THE SAME pipeline, stay quiet on a heavier computational base and catch the three injected runs. A different executor would measure the executor.

    Three things change, and they are all in the cell: the judged boots, which are the three reserved ones; the leg, local or remote, which the protocol declares; and the success criterion, which is written beforehand in the `success_criterion` field and is not touched after the verdict (M27).
    """
    real_arm = cell.get("model_arm") or (cell.get("fields") or {}).get(
        "model_arm")
    adapter = ADAPTERS.get(real_arm)
    if adapter is None:
        raise ValueError(
            f"reserved cell with model_arm={real_arm!r}: I do not know which "
            "executor to use. The field is written by plan.py and without it the "
            "cell is not run, instead of running with a guessed executor")
    return adapter(ch, cell, emit)


# ------------------------------------------------------------------ the "launch" stage
# The five-fold lane. A cell of the "launch" stage carries a set of training folds (or none: model fitted on the run)
# and, for the models with randomness, the 2 seeds of one repetition (the configuration is the ensemble of the 2
# seeds). The worker (a) rereads the assignment and anchors it (protocol.launch_development ->
# perimeter.check_assignment), (b) scores with the meter pass of the arm (the meter contract: edges
# removed, P0 with the hold-out), pool = runs of the training folds, judged = the other development runs, (c) writes
# ONE file per cell with the fields the launch meter asks for (training_folds only if trained,
# sha256_assignment, adapted_on_run, seed, repetition, protocol, fields of the identity of the model), (d)
# development runs only: a run outside the assignment in the file stops the cell; a supervised model writes only the
# judged runs. The sealed sessions are not opened: the boots passed to the arms are only those of the assignment, and
# a boot with runs that are not development (a forbidden block next to a development one) is filtered by run in the
# Broken Correlation and stops the script lanes, which do not filter by run.
LAUNCH_LANES = ("broken_correlation", "mech", "step", "name_free", "sd")
SEED_ENSEMBLE_SCALAR = ("media dei punteggi di finestra dei due semi della ripetizione, run, ruolo e window_id "
                        "allineati (EMENDAMENTO punto 38: la configurazione e' l'insieme dei 2 semi)")


def _cell_meta(folder: Path, r: str) -> dict:
    """The meta of the run with the reference of the active cell (p1_reference), on P1.

    The module is looked up in sys.modules under its full name: it is there only if the launch cell imported it (run_launch on P1).
    """
    m = json.loads((Path(folder) / r / "meta.json").read_text())
    R1 = sys.modules.get("ros2_anomaly.orchestration.launch.p1_reference")
    return R1.apply(m, Path(folder).parent, Path(folder).name, r) if R1 else m


def _cell_run(folder: Path, r: str, tmp) -> Path:
    """The folder of the run for eval_harness, which reads meta.json by itself; a copy if the cell changes it."""
    R1 = sys.modules.get("ros2_anomaly.orchestration.launch.p1_reference")
    return R1.run_folder(Path(folder).parent, Path(folder).name, r, tmp) if R1 else Path(folder) / r


def _launch_split(sv: dict, fa) -> tuple[list, list]:
    """(pool boots, judged boots).

    Fitted on the run: the score of a run does not depend on the others, and the meter pass wants a pool that is not empty: pool = folds 1..k-1, judged = fold 0, that is all the development runs in the file (the roles are rewritten "judged").
    """
    boots = sv["boots"]
    training = set(range(1, sv["k"])) if fa is None else set(fa)
    calibration_pool = sorted(a for a, (_m, f) in boots.items() if f in training)
    judged = sorted(a for a, (_m, f) in boots.items() if f not in training)
    if not calibration_pool or not judged:
        raise ValueError(f"launch: calibration pool {len(calibration_pool)} and judged {len(judged)} boots with the folds {fa}")
    return calibration_pool, judged


def _launch_bc(ch, cell, ds, sv, calibration_pool, judged, out_dir, seed):
    """Broken Correlation fitted on the run: _bc_meter_scores, as it is, on the bench of the development boots and runs only (the runs that are not development are removed from the bench first of all)."""
    import dataclasses                                         # noqa: PLC0415
    from ros2_anomaly.pipeline import train_all                # noqa: PLC0415
    from ros2_anomaly.orchestration import protocol            # noqa: PLC0415
    name = ch["model"]
    harness_name = train_all.MODEL_ALIASES.get(name, name)
    kw = dict(train_all.MODEL_KWARGS.get(name) or {})
    kw.update(ch.get("model_kwargs") or {})
    if "pair_alpha_beta" in kw:              # Usad, as the scheduler does
        a_, b_ = str(kw.pop("pair_alpha_beta")).split("-")
        kw["alpha"], kw["beta"] = float(a_), float(b_)
    if seed is not None:
        kw["seed"] = int(seed)
    # `canonical` IS A SYMBOL, NOT A NUMBER (in the model catalogue and in the scheduler): the threshold
    # n_ref + 1, with n_ref the maximum of the reference windows over the runs the cell touches, the rule of the
    # screening cell that carries n_ref_max (plans.screening.max_n_ref: the reference from the meta of the run,
    # the windows from the manifest). The launch call of the scheduler does not resolve it, and pca_node_fusion did
    # int() on it and died on every run ("invalid literal for int(): 'canonico'").
    canon = {}
    if any(str(v) == "canonical" for v in kw.values()):
        n_ref = _launch_max_n_ref(ds, sv, set(calibration_pool) | set(judged), _launch_protocol(ch))
        canon = {"canonical": {k2: n_ref + 1 for k2, v2 in kw.items() if str(v2) == "canonical"}, "n_ref_max": n_ref}
        kw.update(canon["canonical"])
    allow = ch.get("metric_allowlist")
    if not allow or any(str(m) == "io_write_kbs" or str(m).startswith("d30_") for m in allow):
        raise ValueError("launch bc: metric_allowlist missing or with io_write_kbs/d30_* (V09, V10)")
    _switch_off_unseen_channel()
    _score_registry(False)                                     # the real _prepare_run
    edges = _edges_of_call({"meter": "v2"})
    full = protocol.load_boots(ds)
    dev = sv["run"]
    if _launch_protocol(ch) == "P1":           # The long clean runs are P0 only, no P1 leg
        dev = {r: v for r, v in dev.items() if (ds / "P1" / r).is_dir()}
    boots = tuple(dataclasses.replace(a, run=tuple(r for r in a.run if r in dev))
                  for a in full.boots if a.name in sv["boots"])
    bench = dataclasses.replace(full, boots=boots)
    split = protocol.Split(dataset=ds.name, schema="launch", outer="launch", inner=-1,
                           training=tuple(calibration_pool), validation=tuple(judged), test=())
    sub = dict(ch, training_folds=list(calibration_pool), perrun_dir=str(out_dir / "perrun"), perrun_csv=None)
    res = _bc_meter_scores(ch=sub, cell=dict(cell, signature=f"{cell['signature']}__s{seed}"), ds=ds,
                           proto=_launch_protocol(ch), name=name, harness_name=harness_name, kw=kw, allow=allow,
                           bench=bench, split=split, judged_boots=tuple(judged), registry={}, edges=edges,
                           trace=None)
    if res.get("failed_runs"):
        raise RuntimeError(f"launch bc: {len(res['failed_runs'])} runs failed, for example "
                           f"{next(iter(res['failed_runs'].items()))}")
    return Path(res["file"]), dict({k: v for k, v in res.items() if k != "built_trace"}, **canon)


def _launch_protocol(ch) -> str:
    """The protocol of the launch cell, P0 or P1 (the cell carries it from plan._launch_cells); the Slow Drift ("-") reads no protocol folder."""
    p = str(ch.get("protocol") or "P0")
    if p not in ("P0", "P1", "-"):
        raise ValueError(f"launch: protocol {p!r} (the launch reads P0 and P1)")
    return p


def slow_drift_registry_key(name: str) -> str:
    """The key of a catalogue model in the registry of evaluate_slow_drift: the registry_key of its catalogue entry. The
    public ids of the models are not the registry names with a prefix (robust_zscore_segment_mean_sd is pure_zeta), so
    the key cannot be cut from the id; an id without an entry keeps the rule of the l3_ prefix."""
    key = _catalogue_registry_keys().get(str(name))
    if key:
        return key
    return name[3:] if name.startswith("l3_") else name


def _catalogue_registry_keys() -> dict:
    if not _REGISTRY_KEYS:
        import yaml                                            # noqa: PLC0415
        from ros2_anomaly.config import CONFIGS_DIR            # noqa: PLC0415
        catalogue = yaml.safe_load((CONFIGS_DIR / "models" / "catalogue.yaml").read_text(encoding="utf-8"))
        _REGISTRY_KEYS.update({str(e["id"]): str(e["registry_key"]) for e in catalogue.get("models") or []
                               if e.get("registry_key")})
    return _REGISTRY_KEYS


_REGISTRY_KEYS: dict = {}


def _launch_max_n_ref(ds, sv, boots, proto="P0") -> int:
    """The maximum of the reference windows over the development runs of the given boots.

    On P0 (on P1: the reference is the baseline of the P1 meta), as plans.screening.max_n_ref does: baseline_session from the meta of the run, windows from the manifest. A reference without windows in the manifest stops the cell (no fallback on the 2,000 of the scheduler's CANONICAL_THRESHOLD).
    """
    man = json.loads((ds / "manifest.json").read_text())["sessions"]
    maximum, seen = 0, 0
    for r, (a, _m, _f) in sorted(sv["run"].items()):
        fm = ds / proto / r / "meta.json"
        if a not in boots or not fm.is_file():
            continue
        s = Path(_cell_meta(ds / proto, r)["baseline_session"]).name
        w = (man.get(s) or {}).get("windows")
        if not w:
            raise ValueError(f"launch bc canonico: {ds.name}/{proto}/{r}: the reference {s} has no windows in the "
                             "manifest, the threshold n_ref+1 cannot be computed")
        maximum, seen = max(maximum, int(w)), seen + 1
    if not seen:
        raise ValueError(f"launch bc canonico: no development run with a meta on {ds.name}/{proto}")
    return maximum


def _launch_script(ch, cell, ds, sv, calibration_pool, judged, out_dir, seed, lane):
    """Mechanisms (run_mechanisms), Step (run_step) and classic lane (run_name_free): the main() of the script in the same process, with the folds of the launch and the meter placeholder.

    run_mechanisms compares the folds with the screening split: here the split is that of the cell (pool in training, judged in validation), written to a file of the cell and passed to the module.
    """
    import importlib                                           # noqa: PLC0415
    from unittest import mock                                  # noqa: PLC0415
    from ros2_anomaly.orchestration import scheduler           # noqa: PLC0415
    from ros2_anomaly.orchestration.launch import perimeter    # noqa: PLC0415
    folds = json.loads((ds / "folds.json").read_text())
    foreign = sorted(r for a in set(calibration_pool) | set(judged) for r in folds.get(a, ())
                     if r not in sv["run"] and sv["outside"].get(r) != "sham")
    if foreign:
        raise ValueError(f"launch {lane}: development boots with runs that are not development ({foreign[:3]}): the "
                         "script lanes do not filter by run, the cell is not run")
    hyper = dict(ch.get("model_kwargs") or {})
    # `canonical` is resolved here as in _launch_bc (n_ref_max + 1 from the P0 meta and the manifest, the rule
    # of the old scheduler): the mec lane passed it raw to run_mechanisms, which does int() on it
    # (name_free_canonical_variation with min_windows: [canonico] in the model catalogue).
    canon = {}
    if any(str(v) == "canonical" for v in hyper.values()):
        n_ref = _launch_max_n_ref(ds, sv, set(calibration_pool) | set(judged), _launch_protocol(ch))
        canon = {"canonical": {k2: n_ref + 1 for k2, v2 in hyper.items() if str(v2) == "canonical"}, "n_ref_max": n_ref}
        hyper.update(canon["canonical"])
    hyper["__meter"] = "v2"
    out = out_dir / f"s{seed}"
    out.mkdir(parents=True, exist_ok=True)
    bare = scheduler.bare_name(ch["model"])
    patch = None
    proto = _launch_protocol(ch)               # P0 or P1
    if lane == "mech":
        argv = ["--dataset", str(ds), "--protocols", proto, "--models", bare, "--out", str(out)]
        if seed is not None:
            argv += ["--seeds", str(int(seed))]
        for k2, b in (("min_peers", "--min-peers"), ("max_rows_fit", "--max-rows-fit"),
                      ("representation", "--representation"), ("role", "--role")):
            if hyper.get(k2) not in (None, "-"):
                argv += [b, str(hyper.pop(k2))]
        argv += ["--training-folds"] + list(calibration_pool) + ["--judged-folds"] + list(judged)
        argv += ["--hyper"] + [f"{k2}={json.dumps(v)}" for k2, v in perimeter.hyperparameter_items(ch["model"], hyper)]
        f_split = out_dir / "launch_split.json"
        f_split.write_text(json.dumps({"written": "launch lane, worker.py", "dataset": {ds.name: {
            "training": list(calibration_pool), "validation": list(judged), "test": []}}}, indent=1))
        mod = importlib.import_module("ros2_anomaly.orchestration.run_mechanisms")
        patch = mock.patch.object(mod, "SCREENING_SPLIT", f_split)
    elif lane == "step":
        n_judged = sum(1 for r, (a_, _m, _f) in sv["run"].items() if a_ in set(judged) and (ds / proto / r).is_dir())
        # On P1 a boot with only long clean runs has no run to judge
        judged_p = [a for a in judged if any(a_ == a and (ds / proto / r).is_dir() for r, (a_, _m, _f) in sv["run"].items())]
        argv = ["--dataset", str(ds), "--protocol", proto, "--model", ch["model"], "--out", str(out),
                "--judged-folds"] + judged_p + ["--training-folds"] + list(calibration_pool)
        argv += ["--judged-runs", str(n_judged)]     # the Step condition compares requested and read
        argv += ["--hyper"] + [f"{k2}={json.dumps(v)}" for k2, v in perimeter.hyperparameter_items(ch["model"], hyper)]
        mod = importlib.import_module("ros2_anomaly.orchestration.run_step")
    else:
        run = sorted(r for r in sv["run"] if sv["run"][r][0] in set(judged)
                     and (proto == "P0" or (ds / proto / r).is_dir()))     # P1: the long clean runs are P0 only
        argv = ["--dataset", str(ds), "--protocols", proto, "--models", bare, "--out", str(out)]
        if seed is not None:
            argv += ["--seeds", str(int(seed))]
        for k2, b in (("min_peers", "--min-peers"), ("max_rows_fit", "--max-rows-fit"),
                      ("representation", "--representation"), ("role", "--role")):
            if hyper.get(k2) not in (None, "-"):
                argv += [b, str(hyper.pop(k2))]
        argv += ["--run"] + run + ["--training-folds"] + list(calibration_pool)
        argv += ["--hyper"] + [f"{k2}={json.dumps(v)}" for k2, v in perimeter.hyperparameter_items(ch["model"], hyper)]
        mod = importlib.import_module("ros2_anomaly.detectors.name_free.run_name_free")
    stage(f"launch {lane}: {mod.__name__}.main")
    if patch is not None:
        with patch:
            rc = mod.main(argv)
    else:
        rc = mod.main(argv)
    outcome = {}
    if (out / "outcome.json").is_file():
        outcome = json.loads((out / "outcome.json").read_text())
    if rc not in (0, None):
        raise RuntimeError(f"launch {lane}: {mod.__name__}.main exited with {rc}: "
                           f"{str(outcome.get('reason') or outcome.get('state') or '')[:300]}")
    files = sorted(out.glob("meter_scores*.npz"))
    if len(files) != 1:
        raise RuntimeError(f"launch {lane}: {len(files)} meter_scores*.npz files in {out}, one is needed")
    return files[0], {"condition_counters": outcome.get("condition_counters"),
                      "outcome_script": {k: outcome.get(k) for k in ("state", "reason", "duration_s") if k in outcome},
                      "argv": argv, **canon}


def _launch_slow_drift_bench(ds, sv, folder, proto="P0"):
    """The Slow Drift bench with ALL and only the development sessions of the dataset, built once per dataset and wave.

    build_campaign_bench.build with the v2 meter, edges removed: __pre of the development runs (training), baselines of the development boots of the development blocks only (calibration), __test of the development runs (evaluation). The scale is per session, so every subset per fold is the same that a bench built only on those folds would give; no sealed session is opened.
    """
    import fcntl                                               # noqa: PLC0415
    from ros2_anomaly.orchestration import protocol            # noqa: PLC0415
    from ros2_anomaly.data import build_campaign_bench as cbc  # noqa: PLC0415
    man = json.loads((ds / "manifest.json").read_text())["runs"]
    dev = sv["run"]
    dev_blocks: dict = {}
    for r, (a, _m, _f) in dev.items():
        dev_blocks.setdefault(a, set()).update(protocol.blocks_in_name(r))
    full = protocol.load_boots(ds)
    boot_of, bases = {}, []
    for a in full.boots:
        if a.name not in sv["boots"]:
            continue
        for r in a.run:
            if r in dev:
                boot_of[r] = boot_of[f"{r}__pre"] = boot_of[f"{r}__test"] = a.name
        for b in a.baseline:
            if set(protocol.blocks_in_name(b)) and set(protocol.blocks_in_name(b)) <= dev_blocks.get(a.name, set()):
                boot_of[b] = a.name
                bases.append(b)
    runs = sorted(dev)
    for r in runs:
        if str(man[r].get("test_session")) != f"{r}__test":
            raise ValueError(f"launch sd: {r} with test_session {man[r].get('test_session')}")
    # On P1 the judged __test is scaled on the baseline of the P1 meta (the long clean runs, without a P1 leg, are not
    # judged); __pre in training and baselines in calibration as on P0, so the same training tensors and the same key
    # of the fit cache. P0: unchanged.
    judged_scale = {}
    if proto == "P1":
        for r in runs:
            fm = ds / "P1" / r / "meta.json"
            if fm.is_file():
                judged_scale[r] = Path(_cell_meta(ds / "P1", r)["baseline_session"]).name   # decision 2c
    sd_judged = [r for r in runs if proto != "P1" or r in judged_scale]
    # The bytes of the bench builder enter the name of the bench file: the reference values belong to the English code
    # (ros2_anomaly/data/build_campaign_bench.py), so a bench built by the frozen code is never reused.
    h = hashlib.md5()
    for x in ((ds / "manifest.json").read_bytes(), (ds / "folds.json").read_bytes(),
              json.dumps([runs, sorted(bases)]).encode(), Path(cbc.__file__).read_bytes()):
        h.update(x)
    if proto == "P1":
        h.update(json.dumps(["P1", judged_scale], sort_keys=True).encode())
    folder.mkdir(parents=True, exist_ok=True)
    f = folder / (f"bench_{ds.name}__{h.hexdigest()[:16]}.pkl" if proto != "P1"
                  else f"bench_{ds.name}__P1__{h.hexdigest()[:16]}.pkl")
    with open(f.with_suffix(".lock"), "w") as lk:             # One lock per bench
        fcntl.flock(lk, fcntl.LOCK_EX)
        if not f.exists():
            stage("launch sd: building the development bench")
            boots = sorted(sv["boots"])
            p = dict(mode="five_folds_launch", dataset=str(ds),
                     split=dict(file="launch", sha256=sv["sha256_assignment"], training=boots,
                                    validation=boots, test=[]),
                     training_sessions=[f"{r}__pre" for r in runs], calibration_sessions=sorted(bases),
                     evaluated_runs=sd_judged, evaluated_baselines=[],
                     judged_sessions={r: f"{r}__test" for r in sd_judged},
                     boot_of=boot_of, metrics=list(cbc.BENCH_METRICS), removed_metrics=list(cbc.FORBIDDEN),
                     scale_reference_windows=cbc.SCALE_REF_WINDOWS, meter="v2", edges=dict(baseline_test_calibration_pool="min_and_max", pre="min_only"),
                     calibration_pool_runs=[], calibration_pool_sessions={})
            if proto == "P1":
                p.update(protocol="P1", judged_scale=judged_scale)
            tmp = f.with_name(f".{f.name}.{os.getpid()}.tmp")
            stat = cbc.build(ds, tmp, p, metrics=list(cbc.BENCH_METRICS), scale_ref=cbc.SCALE_REF_WINDOWS,
                             trace=cbc.plan_trace(p), meter="v2")
            if stat.get("failed_cells"):
                tmp.unlink(missing_ok=True)
                raise RuntimeError(f"launch sd: bench with failed sessions {stat['failed_cells'][:3]}")
            os.replace(tmp, f)
    with open(f, "rb") as fh:
        return compat.load_pickle(fh), boot_of, f


# CACHE OF THE TRAINED MODELS OF THE DEEP SLOW DRIFT. An SD cell trains its set of folds and the inner folds (the
# set minus one fold): the sets of 3 folds come back in several cells, and the "post-training" parameters (they do not
# touch the weights: tcn_ae score, prevseq_gru k_agreement, attn_tail_incr calibration) change only the calibration after
# the fit or the score. Training is done ONCE per key and the rest is derived from the same model. The key is by
# content: fingerprint of the training matrix (folds, dataset, representation and protocol end up inside it), training
# parameters, seed, md5 of the manifest, set of folds, representation, code of the slow_drift package and version of
# torch. One lock per key: two cells that want the same fit do it only once. The model is saved with cloudpickle (the
# networks are local classes), together with the cudnn flags the fit leaves, which are set back before scoring.
SD_CACHE_VERSION = 1
SD_CACHED = ("lstm_ae", "prevseq_gru", "tcn_ae", "attn_tail_incr", "svdd_seq")
SD_POST_TRAINING = {"tcn_ae": ("score",), "prevseq_gru": ("k_agreement",), "attn_tail_incr": ("calibration",)}


def _sd_code_fingerprint() -> str:
    """md5 of the *.py files of the Slow Drift package, part of the cache key.

    The reference values belong to the English code: the files are those of ros2_anomaly.detectors.slow_drift (the package that replaced ros2_l3_evidence), so a model trained by the frozen code is never served from the cache.
    """
    from ros2_anomaly.detectors import slow_drift              # noqa: PLC0415
    h = hashlib.md5()
    for f in sorted(Path(slow_drift.__file__).parent.glob("*.py")):
        h.update(f.name.encode()); h.update(f.read_bytes())
    return h.hexdigest()


def _sd_refinish(bare, m, post, tr):
    """Redoes on a cached model only the part of fit() that reads the post-training parameters, with the same code as fit (deep_tcn.py, deep_attention.py); prevseq_gru reads k_agreement in score only (deep_prevseq.py)."""
    import numpy as np                                         # noqa: PLC0415
    if bare == "tcn_ae":
        m.score = post["score"]
        z = m._prepare(tr)
        m.center, m.scale = [], []
        for k in range(len(m.networks)):
            s = m._score_net(z, k)
            med = float(np.median(s))
            mad = float(np.median(np.abs(s - med)))
            m.center.append(med)
            m.scale.append(mad if mad > 1e-12 else 1.0)
    elif bare == "prevseq_gru":
        m.k_agreement = int(post["k_agreement"])
    elif bare == "attn_tail_incr":
        m.calibration = bool(post["calibration"])
        xa = np.nan_to_num(np.asarray(tr, dtype=np.float32))
        m.res_scale = np.ones(m.m, dtype=np.float32)
        if m.calibration:
            r, weight = m._residuals(xa)
            den = weight.sum()
            s = np.sqrt((r ** 2).sum(axis=(0, 1)) / max(den * len(r), 1.0))
            m.res_scale = np.where(s > 1e-6, s, 1.0).astype(np.float32)
        m.journal["scale_res"] = [round(float(v), 4) for v in m.res_scale]


def _sd_train_and_score(V, Base, bare, k2, data, folder, extra):
    """As evaluate_slow_drift.train_and_score (fit on train, score of cal and eval), with the fit cache.

    Returns (scores, "trained" | "cache" | "without_cache").
    """
    import fcntl                                               # noqa: PLC0415
    import functools                                           # noqa: PLC0415
    import inspect                                             # noqa: PLC0415
    import time as _t                                          # noqa: PLC0415
    import cloudpickle                                         # noqa: PLC0415
    import numpy as np                                         # noqa: PLC0415
    import torch                                               # noqa: PLC0415
    if bare not in SD_CACHED or folder is None or data.get("calibration_pool"):
        Cls = functools.partial(Base, **k2) if k2 else Base
        return V.train_and_score(Cls, data), "without_cache"
    post_names = SD_POST_TRAINING.get(bare, ())
    ctor_params = inspect.signature(Base.__init__).parameters
    post = {k: k2.get(k, ctor_params[k].default) for k in post_names}
    k_train = {k: v for k, v in k2.items() if k not in post_names}
    tr = np.stack([c.x for c in data["train"]])
    cal = np.stack([c.x for c in data["cal"]])
    ev = np.stack([c.x for c in data["eval"]])
    fp = dict(version=SD_CACHE_VERSION, model=bare, fault_class=f"{Base.__module__}.{Base.__qualname__}",
              training_parameters=sorted((k, repr(v)) for k, v in k_train.items()),
              tr_sha256=hashlib.sha256(np.ascontiguousarray(tr).tobytes()).hexdigest(),
              tr_shape=list(tr.shape), tr_type=str(tr.dtype), code=_sd_code_fingerprint(), torch=torch.__version__,
              **extra)
    fp = json.loads(json.dumps(fp, sort_keys=True, default=str))        # JSON form: tuples -> lists, as on disk
    key = hashlib.sha256(json.dumps(fp, sort_keys=True).encode()).hexdigest()
    d = Path(folder) / key[:2]
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{key}.pkl"
    with open(d / f"{key}.lock", "w") as fl:
        fcntl.flock(fl, fcntl.LOCK_EX)
        if f.exists():
            rec = cloudpickle.loads(f.read_bytes())
            if rec["fingerprint"] != fp:
                raise RuntimeError(f"sd cache: different fingerprint for the key {key}")
            m, t_fit, outcome = rec["model"], float(rec["t_fit"]), "cache"
            torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = rec["cudnn"]
            if post_names:
                _sd_refinish(bare, m, post, tr)
        else:
            Cls = functools.partial(Base, **k2) if k2 else Base
            t0 = _t.time()
            m = Cls()
            if getattr(m, "training_serve", True):
                m.fit(tr)
            t_fit, outcome = _t.time() - t0, "trained"
            rec = dict(model=m, t_fit=t_fit, fingerprint=fp, post=post,
                       cudnn=(torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark))
            tmp = f.with_suffix(f".tmp{os.getpid()}")
            tmp.write_bytes(cloudpickle.dumps(rec))
            os.replace(tmp, f)
    out = dict(s_cal=np.asarray(m.score(cal), dtype=float), s_ev=np.asarray(m.score(ev), dtype=float), t_fit=t_fit)
    if os.environ.get("LAUNCH_CURVE") and getattr(m, "history", None):   # also from a cached fit
        write_training_curve(os.environ["LAUNCH_CURVE"], m.history, f"{bare}_s{extra.get('seed')}")
    return out, outcome


def write_training_curve(path, history, label):
    """Append the training curve of a Slow Drift model to `path`, one JSON line per epoch (name, step, loss, val).
    deep_tcn appends its whole history list once more at the end of training, so an entry that is itself a list is
    skipped."""
    with open(path, "a") as hc:
        for ep, tr, va in (v for v in history if not isinstance(v, list)):
            hc.write(json.dumps(dict(name=label, step=int(ep), loss=tr, val=va)) + "\n")


def _launch_sd(ch, cell, ds, sv, fa, out_dir, seeds):
    """Five-fold Slow Drift.

    The model trained on the folds F (pool of the __pre of the boots of F, calibration ECDF on the baselines of the boots of F) scores the runs of the other folds (role "judged"); the runs of every fold f of F are scored OUT OF SAMPLE with the model trained on F minus f, calibrated on the baselines of F minus f (inner folds as in the bench, role "crossed_pool"). Never a judged run or a judged fold in training or in calibration. Two seeds: mean of the raw scores (s_cal, s_ev) of the two models before the e-process; the scalar and the alarm grid are those of evaluate_slow_drift.evaluate (v2 meter), so the launch meter judges with rule G and the lead A(x) from the near-death in the manifest.
    """
    import functools                                           # noqa: PLC0415
    import numpy as np                                         # noqa: PLC0415
    from ros2_anomaly.pipeline import evaluate_slow_drift as V  # noqa: PLC0415
    if fa is None:
        raise ValueError("launch sd: the Slow Drift trains across runs, a set of folds is needed")
    # The bench at the root of the waves, one per content: the three lanes do not make three copies of it
    full, boot_of, bench_file = _launch_slow_drift_bench(
        ds, sv, Path(ch["perrun_dir"]).parent.parent.parent / "launch_sd_bench",
        "P1" if _launch_protocol(ch) == "P1" else "P0")
    rep = ch.get("representation")
    if rep not in full:
        raise KeyError(f"launch sd: representation {rep!r} missing from the bench ({[k for k in full if k != 'trace']})")
    full_data = full[rep]
    man = json.loads((ds / "manifest.json").read_text())["runs"]
    g = dict(ch.get("judgement") or {})
    if g.get("calibration", "historical") != "historical":        # Tied_still looks at the future of the judged run
        raise ValueError("launch sd: in the launch the calibration is historical only")
    name = ch["model"]
    bare = slow_drift_registry_key(name)
    Base = V.load_models([bare])[bare]
    kw = dict(ch.get("model_kwargs") or {})
    accepts = V._accepts_seed(Base)
    if any(s is not None for s in seeds) and not accepts:
        raise ValueError(f"launch sd: {bare} does not accept a seed")

    # Fit cache under the root of the waves (shared by lanes, protocols and cells)
    # Perrun_dir is <root>/<wave>/esiti/perrun: one more .parent, or the cache stayed
    # inside the wave and P1 (wave _P1) retrained everything instead of reusing the fits of P0
    cache_sd = Path(ch["perrun_dir"]).parent.parent.parent / "cache_sd_trained"
    md5_man = hashlib.md5((ds / "manifest.json").read_bytes()).hexdigest()
    cache_outcomes = []

    def data_of(train_folds, judged_runs):
        train_boots = {a for a, (_m, fo) in sv["boots"].items() if fo in set(train_folds)}
        tr = [c for c in full_data["train"] if boot_of.get(c.run[len("train:"):]) in train_boots]
        cal = [c for c in full_data["cal"] if boot_of.get(c.run[len("cal:"):]) in train_boots]
        ev = [c for c in full_data["eval"] if c.run in judged_runs]
        if not tr or not cal or not ev:
            raise ValueError(f"launch sd: folds {sorted(train_folds)}: training {len(tr)}, calibration {len(cal)}, "
                             f"judged {len(ev)} samples")
        mb = dict(full_data["meter"])
        bases = {c.run[len("cal:"):] for c in cal}
        mb["role_of"] = {**{b: "calibration_pool_baseline" for b in bases}, **{r: "judged" for r in judged_runs}}
        mb["boot_of"] = {k: boot_of[k] for k in mb["role_of"]}
        mb.update(training_folds=sorted(train_boots), judged_folds=sorted({boot_of[r] for r in judged_runs}),
                  fold_test=[])
        return dict(train=tr, cal=cal, eval=ev, calibration_pool=[], meter=mb)

    def score(train_folds, judged_runs, tag):
        data = data_of(train_folds, judged_runs)
        per_seed = []
        for s in seeds:
            k2 = dict(kw, seed=int(s)) if (s is not None and accepts) else dict(kw)
            Cls = functools.partial(Base, **k2) if k2 else Base
            stage(f"launch sd: {bare} folds {tag} seed {s}")
            scores1, cache_outcome = _sd_train_and_score(V, Base, bare, k2, data, cache_sd, dict(
                seed=s, training_folds=sorted(int(x) for x in train_folds), representation=rep,
                md5_manifest=md5_man))
            cache_outcomes.append(cache_outcome)
            per_seed.append(scores1)
        scores = dict(s_cal=np.mean([x["s_cal"] for x in per_seed], axis=0),
                      s_ev=np.mean([x["s_ev"] for x in per_seed], axis=0),
                      s_calibration_pool=np.zeros(0), t_fit=float(sum(x.get("t_fit", 0.0) for x in per_seed)))
        Cls0 = functools.partial(Base, **kw) if kw else Base
        r = V.evaluate(bare, Cls0, data, man, float(g.get("quantile", 0.999)), g.get("mode", "accumulated"),
                       float(g.get("accumulation_threshold", 20.0)), g.get("calibration", "historical"), scores,
                       threshold_per_series=g.get("threshold_per_series", 20.0), accumulation=g.get("accumulation", "historical"),
                       restarts=g.get("restarts"), step=g.get("step"),
                       k_calibrator=float(g.get("k_calibrator", 0.25)),
                       detail_per_run=False, meter="v2", scores_dir=str(out_dir / "sd"), signature=cell["signature"],
                       subcell=tag)
        return _launch_read(r["meter"]["npz"])

    judged = {r for r, (_a, _m, fo) in sv["run"].items() if fo not in set(fa)}
    pieces = [("judged", score(fa, judged, protocol_tag(fa)))]
    for f in fa:                                                   # inner folds: the out-of-sample pool
        inside = tuple(x for x in fa if x != f)
        runs_f = {r for r, (_a, _m, fo) in sv["run"].items() if fo == f}
        pieces.append(("calibration_pool_cross_fitted", score(inside, runs_f, protocol_tag(inside) + f"_judge{f}")))
    names = sorted({str(n) for _r, d in pieces for n in d.get("nodes", [])})
    col = {n: j for j, n in enumerate(names)}
    R, U, W, S, G, PN = [], [], [], [], [], []
    for role, d in pieces:
        m = np.asarray(d["role"]).astype(str) == "judged"
        R += list(np.asarray(d["run"])[m])
        U += [role] * int(m.sum())
        W.append(np.asarray(d["window_id"])[m])
        S.append(np.asarray(d["score"], float)[m])
        G.append(np.asarray(d["grid_alarms"], bool)[m])
        pn = np.full((int(m.sum()), len(names)), np.nan, dtype=np.float32)
        for j, n in enumerate(np.asarray(d["nodes"]).astype(str)):
            pn[:, col[n]] = np.asarray(d["node_score"])[m][:, j]
        PN.append(pn)
        if list(np.asarray(d["grid_thresholds"], float)) != list(np.asarray(pieces[0][1]["grid_thresholds"], float)):
            raise RuntimeError("launch sd: different factor grids among the models of the cell")
    info = dict(pieces[0][1]["info"], representation=rep, bench=str(bench_file),
                inner_folds="calibration_pool_cross_fitted: runs of the fold f scored by the model trained and calibrated on the "
                               "training folds minus f",
                seed_ensemble=(SEED_ENSEMBLE_SCALAR.replace("punteggi di finestra", "punteggi grezzi s_cal e s_ev")
                              if len(seeds) > 1 else None))
    out = out_dir / "sd_cell.npz"
    _write_npz_atomic(out, run=np.asarray(R, dtype=str), role=np.asarray(U, dtype=str),
                      window_id=np.concatenate(W).astype(np.int64), score=np.concatenate(S),
                      grid_alarms=np.concatenate(G), grid_thresholds=np.asarray(pieces[0][1]["grid_thresholds"]),
                      nodes=np.asarray(names, dtype=str), node_score=np.concatenate(PN),
                      info=np.asarray(json.dumps(info, default=str)))
    return out, {"models": 1 + len(fa), "bench": str(bench_file), "representation": rep,
                 "cache_sd": {e: cache_outcomes.count(e) for e in sorted(set(cache_outcomes))}}


def protocol_tag(f):
    from ros2_anomaly.orchestration import protocol            # noqa: PLC0415
    return protocol.launch_fold_tag(f)


def _launch_read(f):
    import numpy as np                                         # noqa: PLC0415
    with np.load(f, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    d["info"] = json.loads(str(d["info"]))
    return d


def _launch_ensemble(parts: list) -> dict:
    """One file for the cell: one seed as it is; two seeds with the mean of the window score, on the common keys (run, role, window_id), which must be all of them (a key in one seed only stops the cell).

    The per-node scores enter the mean only if the nodes are the same in the two seeds.
    """
    import numpy as np                                         # noqa: PLC0415
    if len(parts) == 1:
        return parts[0]
    keys = []
    for d in parts:
        keys.append({(r, u, int(w)): i for i, (r, u, w) in enumerate(zip(d["run"], d["role"], d["window_id"]))})
    base = sorted(keys[0])
    if any(set(c) != set(base) for c in keys[1:]):
        raise RuntimeError("launch: the two seeds do not score the same rows (run, role, window_id)")
    out = dict(parts[0])
    idx = [np.array([c[k] for k in base], dtype=int) for c in keys]
    out["run"] = np.array([k[0] for k in base])
    out["role"] = np.array([k[1] for k in base])
    out["window_id"] = np.array([k[2] for k in base], dtype=np.int64)
    out["score"] = np.mean([d["score"].astype(float)[i] for d, i in zip(parts, idx)], axis=0)
    same = all("nodes" in d and "node_score" in d and list(d["nodes"]) == list(parts[0]["nodes"]) for d in parts)
    if same:
        out["node_score"] = np.mean([d["node_score"].astype(float)[i] for d, i in zip(parts, idx)], axis=0)
    else:
        out.pop("nodes", None)
        out.pop("node_score", None)
    out["info"] = dict(parts[0]["info"], seed_ensemble=SEED_ENSEMBLE_SCALAR,
                       attribution=(parts[0]["info"].get("attribution") if same else "not_attributed"))
    return out


def launch_configuration(model, hyperparameters, representation=None) -> str:
    """The configuration name of a launch cell: model#fingerprint of the hyperparameters.

    The Slow Drift representation enters the fingerprint; without it, raw and tied would give the same configuration and the meter would merge them into one. Without a representation (or with "-") the fingerprint is the one of the other models. launch.transfer uses it too, to pair the arm with the same configuration.
    """
    key = dict(hyperparameters or {})
    if representation not in (None, "-"):
        key["__representation"] = str(representation)
    return f"{model}#" + hashlib.sha256(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:10]


def run_launch(ch: dict, cell: dict, emit):
    """A cell of the "launch" stage: scores of all the development runs of the dataset for a set of training folds (or fitted on the run), one file for the cell, in the folder of the wave."""
    import numpy as np                                         # noqa: PLC0415
    from ros2_anomaly.orchestration import protocol            # noqa: PLC0415
    from ros2_anomaly.tracking import mlflow_tracking as TMl   # noqa: PLC0415
    lane, mode = ch.get("launch_executor"), ch.get("launch_mode")
    if lane not in LAUNCH_LANES:
        raise ValueError(f"launch: lane {lane!r} not written (written: {LAUNCH_LANES})")
    if mode not in protocol.LAUNCH_MODES:
        raise ValueError(f"launch: mode {mode!r}")
    ds = Path(ch["dataset"])
    stage("launch: assignment and development runs")
    sv = protocol.launch_development(ds, ch["assignment_file"])               # (a)
    if sv["sha256_assignment"] != ch.get("sha256_assignment"):
        raise ValueError(f"launch: the cell belongs to the plan with the assignment {ch.get('sha256_assignment')}, "
                         f"the one in use is {sv['sha256_assignment']}")
    fa = ch.get("launch_training_fold")
    fa = None if fa is None else tuple(int(x) for x in fa)
    if (mode == "adapted_on_run") != (fa is None):
        raise ValueError(f"launch: mode {mode} with training_folds {fa}")
    if fa is not None and fa not in protocol.launch_fold_sets(mode, sv["k"]):
        raise ValueError(f"launch: folds {fa} not among those of the mode {mode}")
    calibration_pool, judged_boots = _launch_split(sv, fa)
    if _launch_protocol(ch) == "P1":           # The P1 reference of this cell
        from ros2_anomaly.orchestration.launch import p1_reference as R1  # noqa: PLC0415
        changes = R1.is_active(ds, ch["assignment_file"], fa)
        stage(f"launch: P1 reference per cell, {len(changes)} runs change ({R1.fingerprint(changes) or 'none'})")
    seeds = list(ch.get("seeds") or [None])
    out_dir = Path(ch["perrun_dir"]).parent / "launch" / cell["signature"]
    out_dir.mkdir(parents=True, exist_ok=True)
    os.environ["LAUNCH_CURVE"] = str(out_dir / "curve.jsonl")   # Epochs and losses for MLflow
    tag = protocol.launch_fold_tag(fa)
    repetition = int(ch.get("repetition") or 0)
    stem = f"{ch['model']}__{ds.name}__{tag}" + (f"__r{repetition}" if ch.get("seeds") else "")
    if _launch_protocol(ch) == "P1":           # The protocol in the name (P0 as before)
        stem += "__P1"
    f_out = out_dir / f"{stem}__launch.npz"
    if out_dir.exists() and any(out_dir.iterdir()):
        # a previous attempt (failed or discarded by the internal condition) is moved, never overwritten; its row in
        # launch_outcomes.jsonl is not there (it is written only for a valid cell)
        out_dir.rename(out_dir.with_name(out_dir.name + f".attempt_{time.strftime('%Y%m%d_%H%M%S')}"))
    parts, details = [], {}
    if lane == "sd":                           # the seeds are inside: the ensemble is made on the raw scores
        f, det = _launch_sd(ch, cell, ds, sv, fa, out_dir, seeds)
        parts.append(_launch_read(f))
        details["sd"] = dict(det, raw_file=str(f))
    for seed in (seeds if lane != "sd" else []):                                 # (b)
        stage(f"launch: {lane} seed {seed}")
        if lane == "broken_correlation":
            f, det = _launch_bc(ch, cell, ds, sv, calibration_pool, judged_boots, out_dir, seed)
        else:
            f, det = _launch_script(ch, cell, ds, sv, calibration_pool, judged_boots, out_dir, seed, lane)
        parts.append(_launch_read(f))
        details[str(seed)] = dict(det, raw_file=str(f))
    d = _launch_ensemble(parts)
    # (d) development runs only; a supervised model only the judged ones; the roles of the fitted-on-the-run model are
    # "judged"
    run = np.asarray(d["run"]).astype(str)
    foreign = sorted(set(run) - set(sv["run"]))
    if foreign:
        raise RuntimeError(f"launch: {len(foreign)} runs outside the development in the file, for example {foreign[0]}")
    role = np.asarray(d["role"]).astype(str)
    keep = np.ones(len(run), bool)
    if mode == "supervised":
        keep = np.array([sv["run"][r][2] not in set(fa) for r in run], bool)
    if mode == "adapted_on_run":
        role = np.array([("judged_baseline" if u.endswith("_baseline") else "judged") for u in role])
    arm_info = dict(d["info"])
    info = {k: arm_info.get(k) for k in ("arm", "model_harness", "scalar", "baseline_scalar", "attribution",
                                         "node_score", "exact_node_score", "attribution_version",
                                         "representation", "edges", "seed_ensemble", "stride") if k in arm_info}
    judged_runs = sorted({r for r in run[keep] if fa is None or sv["run"][r][2] not in set(fa)})
    info.update(
        signature=cell["signature"], arm=cell.get("arm"), model=ch["model"],
        protocol=str(ch.get("protocol") or "P0"), holdout=(_launch_protocol(ch) != "P1"), judgement=arm_info.get("judgement"),
        dataset=str(ds), hyperparameters=dict(ch.get("model_kwargs") or {}), set=ch.get("metric_set"),
        metrics=list(ch.get("metric_allowlist") or []), scheduler="orchestratore/lavoratore.py launch_ada",
        script=lane, stage="launch", launch_mode=mode,
        seed=(seeds[0] if len(seeds) == 1 else "ins:" + ",".join(str(s) for s in seeds)), seeds=seeds,
        repetition=repetition, supervised=(mode == "supervised"), adapted_on_run=(mode == "adapted_on_run"),
        sha256_assignment=sv["sha256_assignment"], assignment_file=sv["assignment_file"],
        assignment_sha256_file=sv["assignment_sha256_file"], k_fold=sv["k"],
        judged_folds=sorted({f for f in range(sv["k"]) if fa is None or f not in fa}),
        judged_runs=judged_runs, calibration_pool_runs=sorted(set(run[keep]) - set(judged_runs)),
        fold_of_boot={a: f"{m}:{f}" for a, (m, f) in sv["boots"].items()},
        runs_outside_development=len(sv["outside"]), arm_details=details, arm_info=arm_info)
    if fa is not None:
        info["training_folds"] = list(fa)
    try:
        fp = TMl.code_fingerprint()
        info.update(code_md5=fp.get("code_fingerprint"), as_code_md5=fp.get("as_code_fingerprint"))
    except Exception as e:                                     # noqa: BLE001
        info["code_md5"] = f"not computed: {type(e).__name__}: {e}"
    extra = {}
    if "nodes" in d and "node_score" in d:
        extra = dict(nodes=d["nodes"], node_score=np.asarray(d["node_score"])[keep])
    if "grid_alarms" in d:                 # Slow Drift: rule G of the launch meter
        extra.update(grid_alarms=np.asarray(d["grid_alarms"]).astype(bool)[keep],
                     grid_thresholds=np.asarray(d["grid_thresholds"]).astype(float))
    f_out.parent.mkdir(parents=True, exist_ok=True)
    with open(f_out, "xb") as h:                               # "x": never over a file that is already there
        np.savez_compressed(h, run=run[keep], role=role[keep],
                            window_id=np.asarray(d["window_id"]).astype(np.int64)[keep],
                            score=np.asarray(d["score"]).astype(np.float64)[keep],
                            info=np.asarray(json.dumps(info, ensure_ascii=False, default=str)), **extra)
    sha = hashlib.sha256(f_out.read_bytes()).hexdigest()
    conf = launch_configuration(ch["model"], info["hyperparameters"], ch.get("representation"))
    res = {"meter": {"meter": "v2", "file": str(f_out)},       # mlflow_tracking reads the cell's npz from here
           "score_file": str(f_out), "sha256_file": sha, "n_rows": int(keep.sum()),
           "n_run": len(set(run[keep])), "n_judged_runs": len(judged_runs), "configuration": conf,
           "training_folds": info.get("training_folds"), "seed": info["seed"], "repetition": repetition,
           "enters_in_table": False, "launch_trace_check": "development runs checked on the file",
           "arm_details": details}
    cc = [x.get("condition_counters") for x in details.values() if isinstance(x.get("condition_counters"), dict)]
    if cc:                                     # the internal condition of the arm reads the counters of the script
        res["condition_counters"] = cc[0]
    # the row of the downstream ledger is written only if the internal condition does not discard the cell (the same
    # function as emit)
    valid = not apply_internal_condition(cell, dict(res)).get("cell_to_discard")
    row = dict(when=time.strftime("%Y-%m-%dT%H:%M:%S"), outcome="ok", signature=cell["signature"], model=ch["model"],
               configuration=conf, repetition=repetition, seed=info["seed"], dataset=ds.name,
               training_folds=(list(fa) if fa is not None else None), adapted_on_run=(fa is None),
               supervised=(mode == "supervised"), score_file=str(f_out), sha256_file=sha,
               sha256_assignment=sv["sha256_assignment"], cpu_s=round(cpu_s(), 2), lane=lane)
    if valid:
        with open(Path(ch["perrun_dir"]).parent / "launch_outcomes.jsonl", "a", encoding="utf-8") as h:
            h.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            h.flush()
            os.fsync(h.fileno())
    emit(None, res)


# Keys are the arm or cell-type names written in the cells.
ADAPTERS = {
    "trial": run_trial,
    "gate": run_gate,
    "floors": run_floors,
    "broken_correlation": run_broken_correlation,
    "slow_drift": run_slow_drift,
    "step": run_script,
    "name_free": run_script,
    "reserved": run_reserved,
    "launch": run_launch,
}


# ------------------------------------------------------------------------ main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="runs one cell of the scheduler")
    ap.add_argument("--cell", required=True, help="JSON of the cell")
    ap.add_argument("--outcomes", required=True, help="JSONL to append the rows to")
    ap.add_argument("--heartbeat", required=True, help="JSON of the heartbeat")
    ap.add_argument("--tokens", type=int, default=2)
    ap.add_argument("--signature", default="",
                    help="redundant on purpose: this way the signature appears in "
                         "/proc/<pid>/cmdline and the scheduler can check the "
                         "PID BEFORE killing, instead of using pkill -f")
    ap.add_argument("--dry", action="store_true",
                    help="takes the tokens and writes the row, calls nothing")
    a = ap.parse_args(argv)

    cell = json.loads(Path(a.cell).read_text())
    signature = cell["signature"]
    label = cell.get("label", signature[:12])
    fields = dict(cell.get("fields") or {})

    # the thread limits were already set by the parent in the environment; here they are also imposed on torch, which
    # does not look at OMP_NUM_THREADS by itself
    try:
        import torch
        torch.set_num_threads(max(1, int(a.tokens)))
    except Exception:
        pass

    outcomes = Outcomes(Path(a.outcomes))
    t_start = time.time()

    def base_row(sub: dict | None = None) -> dict:
        d = dict(fields)
        if sub:
            d.update(sub.get("fields") or {})
        d.update(signature=(sub or cell)["signature"],
                 label=(sub or cell).get("label", label),
                 supercell_signature=(cell["signature"] if sub else None),
                 arm=cell.get("arm"),
                 cell_type=cell.get("cell_type"),
                 lane=cell.get("lane"),
                 tokens=int(a.tokens),
                 device=cell.get("device", "not_declared"),
                 load_at_start=cell.get("load_at_start"),
                 estimated_cost_s=cell.get("estimated_cost_s"),
                 max_time_s=cell.get("max_time_s"),
                 worker_version=WORKER_VERSION,
                 pid=os.getpid())
        return d

    with Heartbeat(Path(a.heartbeat), signature, label):
        if a.dry:
            stage("dry")
            # one row per SUBCELL, as the real arm does: if the dry run wrote only one, the scheduler would count the
            # others as dead and the self-test would measure the self-test instead of the scheduler
            for s in (cell.get("subcells") or [None]):
                r = base_row(s)
                r.update(outcome="dry", t_start=t_start, t_end=time.time(),
                         duration_s=round(time.time() - t_start, 3))
                outcomes.row(r)
            outcomes.close()
            return 0

        # THE TYPE COMMANDS OVER THE ARM. A gate is a gate whatever arm label the plan gives it: plan.py gives it a
        # cross-cutting arm, because the gate does not belong to an arm, and choosing the adapter from the arm makes it
        # fail.
        arm = cell.get("arm")
        kind = cell.get("cell_type")
        adapter = ADAPTERS.get(kind) or ADAPTERS.get(arm)
        if adapter is None:
            r = base_row()
            r.update(outcome="failed", t_start=t_start, t_end=time.time(),
                     duration_s=round(time.time() - t_start, 3),
                     error=f"KeyError: it is not known how to run type={kind!r} "
                            f"arm={arm!r}",
                     trace_hash=trace_hash(f"{kind}|{arm}"))
            outcomes.row(r)
            outcomes.close()
            return 2

        # the signatures already written: the failure branch needs them, so as not to rewrite a row of a judgement
        # that had succeeded before the supercell died on the next one
        written: set[str] = set()
        t_sub = [t_start]            # when the last subcell started

        # The call the adapters receive also carries the folder of the per-run detail, which
        # sits next to the ledger (onde/<wave>/esiti/perrun, scheduler Onda). The scheduler already passes it by file
        # name to the Broken Correlation; the Slow Drift writes a JSON per subcell and needs the folder.
        call = dict(cell.get("call") or {})
        call.setdefault("perrun_dir", str(Path(a.outcomes).resolve().parent / "perrun"))
        from ros2_anomaly.orchestration import trace_check as CT                         # noqa: PLC0415
        # MLflow (tracking.mlflow_tracking). A module that does not import switches MLflow off, not
        # the cell
        try:
            from ros2_anomaly.tracking import mlflow_tracking as TM                        # noqa: PLC0415
        except Exception as e:                                 # noqa: BLE001
            TM = None
            if os.environ.get("MLFLOW_LAUNCH") == "1":
                print(f"MLFLOW: mlflow_tracking does not import ({e}); the cell goes on without it",
                      file=sys.stderr, flush=True)

        def emit(sub, res) -> None:
            now = time.time()
            r = base_row(sub)
            r.update(outcome="ok", t_start=t_sub[0], t_end=now,
                     duration_s=round(now - t_sub[0], 3),
                     cell_duration_s=round(now - t_start, 3),
                     rss_peak_mb=round(rss_mb(), 1),
                     cpu_s=round(cpu_s(), 2))
            # The internal condition is applied BEFORE writing, and its outcome goes into the row: a cell that does
            # not meet it goes out marked and is not interpreted.
            res = apply_internal_condition(cell, dict(res or {}))
            ci = res.get("internal_condition") or {}
            # THE DOWNSTREAM CHECK, between the internal condition and the change of
            # outcome. It rereads the arm's trace against the call's split (trace_check.py). It never raises: a check
            # that cannot be done is a rejection with its reason. The scheduler's trial cell reads no data and has no
            # trace, so it does not go through here.
            ct = None
            # The launch cell checks by itself the runs of its file against the assignment (run_launch)
            if "trial" not in (cell.get("cell_type"), cell.get("arm")) and cell.get("cell_type") != "launch":
                ct = CT.check(cell=dict(fields, **cell), call=call,
                              result=res)
                res["trace_check"] = ct
            # a run judged in error (Broken Correlation) keeps the cell out of the table even with a valid condition
            if res.get("outside_table"):
                res["enters_in_table"] = False
            # Two terminal outcomes, and the trace commands: a violated trace means that the number may come from the
            # test, an unmet internal condition that the number is not a result.
            if ct is not None and ct.get("state") != CT.PASSED:
                r["outcome"] = CT.OUTCOME_REJECTED
                r["error"] = str(ct.get("reason") or "")[:300]
                res["enters_in_table"] = False
                res["valid_cell"] = False
            # Only a VERIFIED and unmet condition changes the outcome: that cell is not a result. An unverifiable
            # condition leaves the outcome 'ok' and marks the row, because the work was done and redoing it would not
            # make it verifiable.
            elif res.get("cell_to_discard"):
                r["outcome"] = "internal_condition_not_satisfied"
                r["error"] = str(ci.get("reason") or "")[:300]
            r["internal_condition"] = ci.get("state")
            r["trace_check"] = (ct or {}).get("state")
            r["enters_in_table"] = res.get("enters_in_table")
            r["result"] = res
            outcomes.row(r)
            written.add(r["signature"])
            # The MLflow run of the row (model catalogue, 7.10), AFTER the npz and the ledger
            # row, which are only read. Off without MLFLOW_LAUNCH=1; an MLflow error goes to stderr and the cell goes
            # on (from_worker does not raise)
            if TM is not None and TM.enabled():
                TM.from_worker(cell=cell, below=sub, riga=r, call=call,
                               outcomes=Path(a.outcomes), cell_file=Path(a.cell))
            t_sub[0] = now

        try:
            adapter(call, cell, emit)
        except BaseException as e:            # KeyboardInterrupt too
            tb = traceback.format_exc()
            print(tb, file=sys.stderr, flush=True)
            interrupted = isinstance(e, KeyboardInterrupt)
            # a supercell that dies in the scoring produced no judgement: one row is written for EVERY subcell still
            # due, otherwise the resume does not know they were expected
            for s in (cell.get("subcells") or [None]):
                if s is not None and s["signature"] in written:
                    continue
                r = base_row(s)
                r.update(outcome=("interrupted" if interrupted else "failed"),
                         t_start=t_start, t_end=time.time(),
                         duration_s=round(time.time() - t_start, 3),
                         rss_peak_mb=round(rss_mb(), 1),
                         error=f"{type(e).__name__}: {e}",
                         trace_hash=trace_hash(tb))
                outcomes.row(r)
                # The failed cell has its MLflow run too, closed FAILED (KILLED if
                # interrupted), with the error among the artifacts; AFTER the ledger row, and from_worker never raises
                if TM is not None and TM.enabled():
                    TM.from_worker(cell=cell, below=s, riga=r, call=call,
                                   outcomes=Path(a.outcomes), cell_file=Path(a.cell),
                                   trace=tb)
            outcomes.close()
            return 130 if interrupted else 1

        outcomes.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
