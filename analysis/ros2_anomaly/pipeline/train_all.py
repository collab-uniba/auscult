#!/usr/bin/env python3
"""
Train and evaluate ALL the models on ALL the protocols, unattended.

Grid: 9 models x 3 protocols (P0/P1/P2) x 2 threshold policies. Every cell is independent: if one fails, it is recorded and the run goes on, so the grid can run unattended.

    python -m ros2_anomaly.pipeline.train_all --dataset <dataset>

Output in <out>/:
    results.csv        one row per (protocol, model, threshold, run)
    summary.csv        one row per (protocol, model, threshold), aggregated
    per_fold.csv         aggregated per boot: it is the real statistical unit
    leaks.csv            outcome of the anti-leak gate
    errors.json          failed cells, with the traceback
    train_all.log        full log

THE ANTI-LEAK GATE runs BEFORE any metric. It trains a classifier on columns that cannot contain the anomaly (nodes that no run of the dataset names as a target, from the manifest and from the anomaly_logs) and checks that it cannot tell which run it is looking at. If it can, the numbers of that protocol are not valid: this is written to leaks.csv and flagged in the summary.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.config import LEGACY_DATASET_DIR

log = logging.getLogger("train_all")

MODELS = [
    "zero",             # null control: it MUST come last
    "ecod_simplified",     # diagnostic control: blind to correlations by construction
    "pca_whole_window",       # baseline from the literature
    "mahalanobis_node_ledoit_wolf",        # per node, the method of the AIRO paper
    "pca_node_two_stage",  # the reference design, two stages
    "loda",             # robust to missing values, native attribution
    "kitnet_node",      # ensemble of micro-AEs
    "dense_autoencoder",         # the deep challenger
    "usad",             # ablation of the adversarial phase
]
PROTOCOLS = ["P0", "P1", "P2", "P3", "P4"]

# Derived features computed by build_dataset.py: ratios (they make a
# correlation explicit) and deltas over 30 windows (they bring a slow ramp
# into the per-window vector). They must be added to the allowlist, otherwise
# the loader drops them and the models do not see them.
DERIVED = ("r_pub_cb", "r_cpu_cb", "r_p95_mean", "r_std_mean", "r_max_p95",
           "r_ictx_vctx", "d30_rss_mb_mean", "d30_cpu_pct_mean",
           "d30_num_threads_mean", "d30_vol_ctx_per_s", "d30_invol_ctx_per_s")

# The models that work on the whole vector see p~950 columns with n between 30
# and 981: n/p goes from 0.03 to 1.05, that is they are under-determined and
# estimate noise. A small, explicit number of components is the minimum to make
# them comparable with the per-node models, which sit at p=14.
MODEL_KWARGS = {
    "pca_whole_window": {"n_components": 8},
    # dense_ae in pooled mode (per node in the metric space): a cell that can
    # be selected with --models dense_ae_pooled, NOT in the default grid so
    # that the existing outputs do not change.
    "dense_ae_pooled": {"mode": "pooled"},
}
# Cell names that are variants of a registered model: the 'modello' column of
# the results keeps the cell name, the harness receives the real registry
# name.
MODEL_ALIASES = {"dense_ae_pooled": "dense_autoencoder"}
THRESHOLDS = ["pooled_pot", "quantile"]

# NEVER_TARGET IS NOT A LIST, IT IS A CRITERION ON THE DATA. The list
# ("/laser_container", "/amcl") names two robot nodes measured as never targeted
# in 64 injections of the July campaign; in simulation those two nodes do not
# exist, so a gate on the list finds zero columns in every run of the simulation
# and skips them. Never targeted means a node that NO run of the dataset names
# as a target: in the manifest (fields `target_name` and `target`) or in the
# anomaly_log of the source folder of its test session, read with
# build_dataset.run_target. And a node belongs to the target also when it is one
# of its companions, with the rule the dataset builder already uses to keep the
# probes (build_dataset.is_run_probe): /corr_link_sink, where the
# corr_broken_link fault shows, belongs to the target /corr_link, and
# /move_group_private_<n>, the process row of move_group, belongs to the target
# /move_group. Without the companions those two nodes would pass as never
# targeted, and measured on the training sessions they appear in C1 and in C2.
# The list stays written below, as a record, and is not used.
NEVER_TARGET_ROBOT_JULY = ("/laser_container", "/amcl")


def dataset_targets(dataset: Path) -> dict:
    """The nodes that the runs of the dataset name as a target, and where this is known from.

    Two sources, merged: the dataset manifest, which is always there, and the injector's anomaly_log, which sits in the source folder of the test session (`manifest.sessioni[test].origin`) and is there only where the raw archive is mounted. The union is the prudent choice: a node named by only one of the two sources still leaves the gate columns. ALL the runs of the dataset are read, not only those of the protocol, because a target node in any run can carry the fault of that run into the columns of another.
    """
    from ros2_anomaly.data import build_dataset as bd   # imported, not copied: it is the same rule

    man = json.loads((Path(dataset) / "manifest.json").read_text())
    sessions = man.get("sessions") or {}
    targets: set[str] = set()
    from_manifest = from_log = 0
    without_log: list[str] = []
    without_target: list[str] = []
    for key, row in sorted((man.get("runs") or {}).items()):
        names: set[str] = set()
        for field in ("target_name", "target"):
            v = str(row.get(field) or "").strip()
            if v:
                names.add(v if v.startswith("/") else "/" + v)
        if names:
            from_manifest += 1
        origin = (sessions.get(row.get("test_session") or "") or {}).get("origin")
        read = bd.run_target(Path(origin)) if origin else None
        if read is None:
            without_log.append(key)
        else:
            from_log += 1
            names.update(read)
        if not names:
            without_target.append(key)
        targets |= names
    return {"targets": sorted(targets),
            "n_run_del_dataset": len(man.get("runs") or {}),
            "run_with_target_from_manifest": from_manifest,
            "run_with_anomaly_log_read": from_log,
            "run_without_anomaly_log": len(without_log),
            "run_without_target": without_target}


def never_target(node: str, targets) -> bool:
    """True if the node is neither a target nor one of its companions."""
    from ros2_anomaly.data import build_dataset as bd
    return not bd.is_run_probe(str(node), tuple(targets))


def unseen_culprit(dataset: Path, protocol: str, run_key: str) -> bool:
    """Is the culprit node absent from the reference of this protocol?

    If it is, the model cannot detect the DEGRADATION of that node: at most it notices that a new process has appeared. These are two different problems and must be reported separately, otherwise the mean means neither of the two.
    """
    meta = json.loads((dataset / protocol / run_key / "meta.json").read_text())
    try:
        pre = pd.read_csv(dataset / meta["baseline_session"] / "aggregated_000.csv",
                          usecols=["node_name"])
        test = pd.read_csv(dataset / meta["input_session"] / "aggregated_000.csv",
                           usecols=["node_name"])
    except Exception:  # noqa: BLE001
        return False
    return bool(set(test["node_name"]) - set(pre["node_name"]))


def leak_gate(dataset: Path, protocol: str) -> dict:
    """Do the features the model SEES tell which run it is looking at?

    The test runs downstream of the normalisation, on the same columns the model receives, restricted to the nodes that no run of the dataset names as a target (`dataset_targets`, `never_target`): if the run can be guessed from those, the shortcut is still there. Doing it on the raw data does not measure the protocol, because the test session is the same in P0, P1 and P2: only the reference changes.

    Leave-one-out centroid classifier. Expected if there is no leak: chance, that is 1/n_run.

    NO RUN IS SKIPPED SILENTLY. Every run of the protocol that does not enter the count ends up in `skipped_run` with the reason, and `n_run` is read next to `n_protocol_run`. The «ok» verdict needs all the runs: a gate that looked at part of the protocol does not certify the protocol (a gate that looks only at the 57 robot runs of C3 would say «ok» on C3). A leak found on a part is still a leak. The gate reads all the runs of the folder, sealed and test ones included: it is structural quality, with no model and no label.
    """
    from ros2_anomaly.detectors.broken_correlation.data import build_matrix, impute, load_aggregated
    from ros2_anomaly.detectors.broken_correlation.normalize import RobustNormalizer

    info = dataset_targets(dataset)
    targets = tuple(info["targets"])
    per_run = {}
    skipped: dict[str, str] = {}
    columns_per_run: list[int] = []
    meta_paths = sorted((dataset / protocol).glob("*/meta.json"))
    for meta_path in meta_paths:
        run = meta_path.parent.name
        try:
            meta = json.loads(meta_path.read_text())
            m_tr = build_matrix(load_aggregated(dataset / meta["baseline_session"]))
            m_te = build_matrix(load_aggregated(dataset / meta["input_session"]))
            med = m_tr.values.median()
            tr_imp, _ = impute(m_tr, med)
            # The normaliser is fitted on the matrix BEFORE the imputation.
            # Estimating median and IQR after filling the holes with the median
            # shrinks the IQR in proportion to the missing cells and inflates the z.
            norm = RobustNormalizer().fit(m_tr.values)
            te_imp, _ = impute(m_te, med)
            # only the columns of never-targeted nodes, and only those seen in
            # training. The node is read from series_meta and not from the
            # column name: no substring matching (V13)
            node_of = m_tr.series_meta["node_name"]
            cols = [c for c in m_tr.values.columns if never_target(node_of[c], targets)]
            if not cols:
                skipped[run] = "no column of a never-targeted node in the reference"
                continue
            z = norm.transform(te_imp.values.reindex(columns=m_tr.values.columns))[cols]
            v = z.mean(axis=1).to_numpy(dtype=float)
        except Exception as exc:  # noqa: BLE001
            skipped[run] = f"{type(exc).__name__}: {str(exc)[:160]}"
            continue
        v = v[np.isfinite(v)]
        if len(v) >= 5:
            per_run[run] = v
            columns_per_run.append(len(cols))
        else:
            skipped[run] = f"{len(v)} windows with a finite value, 5 are needed"

    counts = {
        "n_protocol_runs": len(meta_paths),
        "n_skipped_runs": len(skipped),
        "skipped_runs": skipped,
        "n_runs_match_protocol": len(per_run) == len(meta_paths),
        "criterion_never_target": (
            "nodes that no run of the dataset names as a target "
            "(manifest and anomaly_log), companions included "
            "(build_dataset.probe_of_run)"),
        "targets": list(targets),
        "run_with_anomaly_log_read": info["run_with_anomaly_log_read"],
        "run_without_target": info["run_without_target"],
        "columns_never_median_target": (int(np.median(columns_per_run))
                                          if columns_per_run else 0),
    }
    if info["run_without_target"]:
        # a run whose target is unknown can have the fault in any node, and
        # then no node can ever be certified as never targeted
        return {"protocol": protocol, "n_run": len(per_run),
                "accuracy": float("nan"), "chance": float("nan"),
                "verdict": "not evaluable",
                "reason": "run of the dataset without a declared target", **counts}
    if len(per_run) < 3:
        return {"protocol": protocol, "n_run": len(per_run),
                "accuracy": float("nan"), "chance": float("nan"),
                "verdict": "not evaluable",
                "reason": "fewer than three runs evaluated", **counts}

    cent = {k: float(np.mean(v)) for k, v in per_run.items()}
    ok = tot = 0
    for k, vals in per_run.items():
        for x in vals:
            c = dict(cent)
            others = [y for y in per_run[k] if y != x]
            if others:
                c[k] = float(np.mean(others))
            pred = min(c, key=lambda n: abs(c[n] - x))
            ok += int(pred == k)
            tot += 1
    boot = ok / tot if tot else float("nan")
    chance = 1.0 / len(per_run)
    if boot > 3 * chance:
        verdict, reason = "LEAK", "accuracy above three times chance"
    elif skipped:
        verdict, reason = "not evaluable", (
            f"{len(skipped)} runs of the protocol out of {len(meta_paths)} not "
            "evaluated: the gate does not certify a part for the whole")
    else:
        verdict, reason = "ok", ""
    return {
        "protocol": protocol, "n_run": len(per_run),
        "accuracy": round(boot, 4), "chance": round(chance, 4),
        "ratio_on_chance": round(boot / chance, 2) if chance else float("nan"),
        "verdict": verdict, "reason": reason, **counts,
    }


def load_folds(dataset) -> dict:
    """Map run -> fold from folds.json, which is the only right source.

    The fold comes from folds.json, not from the BLOCK NAME (`rd.name.split("__")[0]`), and the two are not the same thing:

      * blocks SHARE boots. Measured on the archive: boot 29756588 covers blocks 3, 4, 5 and 10; 29775649 covers 15, 16 and 17. With the block as the fold, the same boot ends up in different folds, that is in training and in test at once. It is the leak folds exist to close.
      * and a block can straddle several boots (block 21 contains three), so the block is also BIGGER than the boot.

    If folds.json is missing an error is raised instead of falling back on the block name: falling back silently would bring the leak back.
    """
    import json as _json
    from pathlib import Path as _Path
    f = _Path(dataset) / "folds.json"
    if not f.is_file():
        raise SystemExit(
            f"folds.json missing in {dataset}. The fold is NOT derived from the "
            "block name: blocks share boots. Rebuild the dataset with "
            "build_dataset.py."
        )
    folds = _json.loads(f.read_text())
    mapping = {}
    for name, keys in folds.items():
        for k in keys:
            mapping[k] = name
    return mapping


def resolve_exclusions(mapping: dict, names) -> list[str]:
    """Translate the names given to --exclude-folds into real fold names.

    With folds per boot the names are `boot_*`, while an exclusion is often written with a block name (for example the block recorded during the /statsdcc cascade): an exclusion that matches no fold would silently let that run back into all the aggregations. Rule: a name that is already a fold passes; a block name is translated into the folds of its runs (prefix `<block>__`); a name that matches nothing is an error, because an exclusion that silently does not fire is worse than no exclusion.
    """
    known_folds = set(mapping.values())
    out: list[str] = []
    for name in names or []:
        if name in known_folds:
            out.append(name)
            continue
        translated = sorted({f for run, f in mapping.items()
                             if run.startswith(name + "__")})
        if not translated:
            raise SystemExit(
                f"--exclude-folds {name!r}: it is not a fold and no run "
                f"starts with {name + '__'!r}. Available folds: "
                f"{', '.join(sorted(known_folds))}")
        log.info("-- exclusion %s translated into folds %s", name, ", ".join(translated))
        out.extend(translated)
    return sorted(set(out))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, default=LEGACY_DATASET_DIR)
    ap.add_argument("--out", type=Path, default=None,
                    help="default: <dataset>/../risultati_<date>")
    ap.add_argument("--models", nargs="*", default=MODELS)
    ap.add_argument("--protocols", nargs="*", default=PROTOCOLS)
    ap.add_argument("--thresholds", nargs="*", default=THRESHOLDS)
    ap.add_argument("--allowlist", choices=["v1", "v2"], default="v1",
                    help="metric set: v1 is the frozen historical one, v2 is the one "
                         "declared with the page faults, vms and the four "
                         "take latencies. The comparison between the two must be published.")
    ap.add_argument("--skip-leak-gate", action="store_true")
    ap.add_argument("--no-derived", action="store_true",
                    help="do not pass the derived features to the models (ablation)")
    ap.add_argument("--without-unseen", action="store_true",
                    help="honest arm: forces handles_unseen=False on every "
                         "built instance, so the harness never passes the "
                         "model the columns born only in test (the d30 channel "
                         "of the probe, a surrogate of the label)")
    ap.add_argument("--exclude-folds", nargs="*", default=["2026-07-30_block0"],
                    help="boots excluded from the aggregations. Default: block 0, "
                         "which contributes ONE run recorded during the /statsdcc "
                         "cascade: with n=1 and contaminated it is not a fold. "
                         "Its rows stay in the results with excluded=True.")
    args = ap.parse_args(argv)

    dataset = args.dataset.expanduser().resolve()
    args.exclude_folds = resolve_exclusions(load_folds(dataset), args.exclude_folds)
    out = (args.out or dataset.parent /
           f"results_{datetime.now():%Y%m%d_%H%M}").expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.FileHandler(out / "train_all.log"),
                  logging.StreamHandler(sys.stdout)],
    )
    # The broken-correlation package was ros2_l2_detector: its loggers are now
    # named after the new package, and they are silenced as before.
    logging.getLogger("ros2_anomaly.detectors.broken_correlation").setLevel(logging.WARNING)

    from ros2_anomaly.detectors.broken_correlation.data import DEFAULT_METRIC_ALLOWLIST
    from ros2_anomaly.detectors.broken_correlation.eval_harness import evaluate_all

    if args.without_unseen:
        # The harness reads handles_unseen from the INSTANCE (getattr in
        # _prepare_run) but builds the model inside itself: the get_model of
        # the harness module is wrapped. dense_ae exposes handles_unseen as a
        # read-only property, so the fallback shadows the attribute with a
        # subclass dedicated to the single instance.
        from ros2_anomaly.detectors.broken_correlation import eval_harness as _harness
        _real_get_model = _harness.get_model

        def _honest_get_model(name, **kw):
            m = _real_get_model(name, **kw)
            try:
                m.handles_unseen = False
            except AttributeError:
                m.__class__ = type(m.__class__.__name__ + "SenzaUnseen",
                                   (m.__class__,), {"handles_unseen": False})
            return m

        _harness.get_model = _honest_get_model
        log.info("honest arm: handles_unseen forced to False on every instance")

    # The choice of the metric set is an explicit lever. V1 is the frozen
    # historical set (16 declared, 14 effective: two are dropped upstream). V2
    # adds the page faults, the virtual memory and the FOUR TAKE LATENCIES,
    # which are the only channel that sees slow degradation on a real node
    # (measured: take_lat_p95_us responds 468x to CPU starvation where cb_p95_us
    # stays at 0.97x). The comment in data.py asks for the V1 against V2
    # comparison to be PUBLISHED as a measurement instead of applied silently:
    # this lever is there to measure it.
    if getattr(args, "allowlist", "v1") == "v2":
        from ros2_anomaly.detectors.broken_correlation.data import METRIC_ALLOWLIST_V2
        allowlist = tuple(METRIC_ALLOWLIST_V2)
    else:
        allowlist = tuple(DEFAULT_METRIC_ALLOWLIST)
    if not args.no_derived:
        allowlist = allowlist + DERIVED

    try:
        import torch
        dev = f"CUDA {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "CPU"
    except Exception:  # noqa: BLE001
        dev = "torch missing"

    n_cells = len(args.models) * len(args.protocols) * len(args.thresholds)
    log.info("=" * 78)
    log.info("dataset   : %s", dataset)
    log.info("output    : %s", out)
    log.info("grid      : %d models x %d protocols x %d thresholds = %d cells",
             len(args.models), len(args.protocols), len(args.thresholds), n_cells)
    log.info("compute   : %s", dev)
    log.info("features  : %d metrics%s", len(allowlist),
             "" if args.no_derived else f" (of which {len(DERIVED)} derived)")
    log.info("=" * 78)

    # ---- anti-leak gate, BEFORE any metric ----
    leaks = {}
    if not args.skip_leak_gate:
        log.info("")
        log.info("-- anti-leak gate (never-targeted nodes: all except %s and their companions)",
                 ", ".join(dataset_targets(dataset)["targets"]))
        rows = []
        for proto in args.protocols:
            r = leak_gate(dataset, proto)
            leaks[proto] = r
            rows.append(r)
            log.info("   %s: accuracy %.3f against chance %.3f  -> %s",
                     proto, r["accuracy"], r["chance"], r["verdict"])
        pd.DataFrame(rows).to_csv(out / "leaks.csv", index=False)

    # ---- the grid ----
    all_rows, errors = [], {}
    t0 = time.time()
    done = 0
    for proto in args.protocols:
        runs_dir = dataset / proto
        if not runs_dir.exists():
            log.warning("protocol %s missing, skipped", proto)
            continue
        for model in args.models:
            for thr in args.thresholds:
                done += 1
                cell = f"{proto}/{model}/{thr}"
                t = time.time()
                try:
                    df = evaluate_all(
                        runs_dir=runs_dir,
                        model_name=MODEL_ALIASES.get(model, model),
                        threshold=thr, repo_root=dataset,
                        model_kwargs=MODEL_KWARGS.get(model),
                        metric_allowlist=allowlist,
                    )
                    df = df.copy()
                    df.insert(0, "protocol", proto)
                    df.insert(1, "model", model)
                    df.insert(2, "threshold", thr)
                    rid = "run_id" if "run_id" in df.columns else ("run" if "run" in df.columns else None)
                    _m = load_folds(args.dataset)
                    df.insert(3, "fold",
                              df[rid].astype(str).map(_m).fillna("FOLD_UNKNOWN")
                              if rid else "")
                    all_rows.append(df)
                    vp = df["vus_pr"].mean() if "vus_pr" in df.columns else float("nan")
                    log.info("[%2d/%2d] %-34s ok   %5.1fs  run=%2d  mean VUS-PR %.3f",
                             done, n_cells, cell, time.time() - t, len(df), vp)
                except Exception as exc:  # noqa: BLE001
                    errors[cell] = {"error": f"{type(exc).__name__}: {exc}",
                                    "traceback": traceback.format_exc()}
                    log.warning("[%2d/%2d] %-34s FAILED  %s: %s",
                                done, n_cells, cell, type(exc).__name__, exc)

    if not all_rows:
        log.error("no cell succeeded: see errors.json")
        (out / "errors.json").write_text(json.dumps(errors, indent=2, ensure_ascii=False))
        return 1

    res = pd.concat(all_rows, ignore_index=True)

    # marking: excluded folds and runs where the culprit is not in the reference
    res["excluded"] = res["fold"].isin(args.exclude_folds)
    key_col = "run_id" if "run_id" in res.columns else "run"
    unseen_cache: dict[tuple[str, str], bool] = {}
    def _unseen(row) -> bool:
        k = (row["protocol"], str(row[key_col]))
        if k not in unseen_cache:
            unseen_cache[k] = unseen_culprit(dataset, k[0], k[1])
        return unseen_cache[k]
    res["culprit_never_seen"] = res.apply(_unseen, axis=1)
    res.to_csv(out / "results.csv", index=False)

    n_excl = int(res["excluded"].sum() / max(len(res.groupby(["protocol", "model", "threshold"])), 1))
    if args.exclude_folds:
        log.info("")
        log.info("-- excluded from the aggregations: %s  (~%d runs per cell, they stay in risultati.csv)",
                 ", ".join(args.exclude_folds), n_excl)
    nu = res.groupby("protocol")["culprit_never_seen"].mean()
    log.info("-- runs where the culprit is not in the reference: %s",
             "  ".join(f"{p} {v:.0%}" for p, v in nu.items()))

    keep = res[~res["excluded"]]
    metrics = [c for c in ("vus_pr", "pa_f1", "range_f1", "fpr",
                           "detection_miss_rate", "latency_median_seconds")
               if c in keep.columns]
    grp = ["protocol", "model", "threshold"]
    summary = keep.groupby(grp)[metrics].mean().round(4).reset_index()
    summary["n_run"] = keep.groupby(grp).size().values
    summary = summary.sort_values(["protocol", "vus_pr"], ascending=[True, False])
    summary.to_csv(out / "summary.csv", index=False)

    # the same table restricted to the runs where the culprit EXISTS in the
    # reference: it measures the degradation of a pre-existing node, which is
    # the real use case, without mixing it with "a new process appeared"
    seen = keep[~keep["culprit_never_seen"]]
    if len(seen) and seen.groupby(grp).size().min() >= 3:
        s2 = seen.groupby(grp)[metrics].mean().round(4).reset_index()
        s2["n_run"] = seen.groupby(grp).size().values
        s2 = s2.sort_values(["protocol", "vus_pr"], ascending=[True, False])
        s2.to_csv(out / "seen_culprit_summary.csv", index=False)

    if "fold" in keep.columns:
        per_fold = keep.groupby(grp + ["fold"])[metrics].mean().round(4).reset_index()
        per_fold.to_csv(out / "per_fold.csv", index=False)

    # paired comparison over the folds: the best against the null control.
    # It is the only defensible statistic with so few folds.
    tests = []
    for proto in keep["protocol"].unique():
        p = keep[(keep.protocol == proto) & (keep.threshold == keep.threshold.iloc[0])]
        piv = p.pivot_table(index="fold", columns="model", values="vus_pr")
        if "zero" not in piv.columns or len(piv) < 2:
            continue
        best = piv.drop(columns=["zero"]).mean().idxmax()
        d = (piv[best] - piv["zero"]).dropna()
        sd = d.std(ddof=1)
        t = d.mean() / (sd / np.sqrt(len(d))) if sd and len(d) > 1 else float("inf")
        tests.append({"protocol": proto, "best": best,
                      "vus_best": round(piv[best].mean(), 4),
                      "vus_zero": round(piv["zero"].mean(), 4),
                      "difference": round(d.mean(), 4), "n_fold": len(d),
                      "t_paired": round(t, 2)})
    if tests:
        pd.DataFrame(tests).to_csv(out / "significance.csv", index=False)

    if errors:
        (out / "errors.json").write_text(json.dumps(errors, indent=2, ensure_ascii=False))

    log.info("")
    log.info("=" * 78)
    log.info("DONE in %.1f minutes, %d cells succeeded, %d failed",
             (time.time() - t0) / 60, n_cells - len(errors), len(errors))
    for proto in args.protocols:
        sub = summary[summary["protocol"] == proto]
        if sub.empty:
            continue
        flag = ""
        if proto in leaks and leaks[proto].get("verdict") == "LEAK":
            flag = "   <-- LABEL LEAK: these numbers are not valid"
        log.info("")
        log.info("-- %s  (top 5 by VUS-PR)%s", proto, flag)
        for _, r in sub.head(5).iterrows():
            log.info("   %-18s %-11s VUS-PR %.3f   PA-F1 %.3f   FPR %.3f",
                     r["model"], r["threshold"], r.get("vus_pr", float("nan")),
                     r.get("pa_f1", float("nan")), r.get("fpr", float("nan")))
        z = sub[sub["model"] == "zero"]
        if not z.empty:
            rank = (sub["vus_pr"] > z.iloc[0]["vus_pr"]).sum() + 1
            log.info("   'zero' control in position %d of %d%s",
                     rank, len(sub), "" if rank >= len(sub) - 1
                     else "   <-- ANOMALOUS: a null model must not beat the others")
    log.info("")
    log.info("results in %s", out)
    log.info("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
