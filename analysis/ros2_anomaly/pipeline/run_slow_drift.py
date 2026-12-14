#!/usr/bin/env python3
"""Runs the sequential Slow Drift level (L3) and measures its LEAD over L1 and L2.

Why this file exists. The two L3 packages are written and covered by tests
(2500 lines of source, 1000 of tests) but had never been run on real data:
`l3_evidence` has no entry point, and it does not appear in the training
pipeline. Three links were missing, not three algorithms.

  1. The bridge between L2 and the p-values. The sequential charts feed on
     conformal p-values; `shared.conformal.SplitConformal` existed and nobody
     called it. Here the reference is SPLIT IN TWO: the model trains on the
     first part and the second, which the model has not seen, acts as
     calibration. Calibrating on the training data itself would give scores
     that are too low, hence p-values that are too small and too many false
     alarms: it is the silent way to get the whole experiment wrong.

  2. The executor. This file.

  3. The right question. VUS-PR, PA-F1 and range-F1 ask "which windows did you
     flag". L3 must be asked "how much EARLIER than L1", which is a paired
     question on two detectors: `shared.eval.lead_time`.

The fault all this exists for is the slow ramp (`cpu_creep`): it rises so
slowly that no window is ever out of band, but in the end it leaves the band by
itself, so L1 catches it anyway. The value of the sequential level is not "it
saw it", it is HOW MANY MINUTES EARLIER. On all the other anomalies of the
catalogue, which are level jumps, L3 is expected to add nothing: it is the
negative control of the experiment, and it must be reported.

Usage:
    python3 -m ros2_anomaly.pipeline.run_slow_drift --dataset <dataset> \\
        --out experiments/risultati_l3 --model loda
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

from ros2_anomaly.compat import load_pickle
from ros2_anomaly.config import CONFIGS_DIR, LEGACY_DATASET_DIR

log = logging.getLogger("run_l3")

# The per-window alarm level of L2. With small references the conformal
# resolution floor, 1/(n_cal+1), can be ABOVE this value: in that case no
# window can be flagged on its own, which is not a defect but the reason the
# sequential accumulation exists. It is reported per run in
# `conformal_floor`.
WINDOW_ALPHA = 0.05


def _load_l1_config(path: Path | None):
    """Real L1 configuration, per metric, not an approximation.

    L1 has TWO thresholds per metric: `k_gating` (4.4478, tight, decides what
    is clean and feeds L2/L3) and `k_alert` (10.0, wide, it is the alarm the
    operator sees). For the lead comparison the alarm is what counts: it is the
    moment at which, without L3, someone would have noticed something.
    """
    from ros2_anomaly.detectors.step.config import load_config
    return load_config(path)


global_args = None      # set in main(), read by _l1_detectors


def _l1_detectors(cfg, ref_values: pd.DataFrame, meta: pd.DataFrame,
                  threshold: str) -> dict[str, object]:
    """One SeriesDetector per series, trained on the reference.

    `threshold` chooses which of the two L1 thresholds to use: "gating" or "alert".
    """
    from ros2_anomaly.detectors.step.series_detector import L1StatGateDetector as SeriesDetector

    out: dict[str, object] = {}
    for key in ref_values.columns:
        metric = str(meta.loc[key, "metric"])
        mc = cfg.metrics.get(metric)
        if mc is None:
            continue          # metric not watched by L1 (e.g. derived ones)
        if threshold == "alert":
            k = float(mc.k_alert if mc.k_alert is not None else mc.k_gating)
            floor = mc.absolute_floor_alert if mc.absolute_floor_alert is not None \
                else mc.absolute_floor
        else:
            k = float(mc.k_gating)
            floor = mc.absolute_floor_gating if mc.absolute_floor_gating is not None \
                else mc.absolute_floor
        # Two vocabularies for the same thing, inside the same repository: the
        # L1 configuration writes `none` (enum Transform.NONE) while
        # SeriesDetector only accepts `identity` or `log` and raises ValueError
        # on anything else. The bridge had never been exercised because L3 had
        # never been run: it broke on EVERY non-logarithmic metric, that is
        # nine of the thirteen.
        raw = mc.transform.value if hasattr(mc.transform, "value") else mc.transform
        transformation = "log" if str(raw).lower() == "log" else "identity"
        det = SeriesDetector(
            estimator=mc.estimator_kind,
            k_gating=k,
            transform=transformation,
            absolute_floor_gating=floor,
            n_min_samples=cfg.detector.n_min_samples,
            ring_buffer_capacity=cfg.detector.ring_buffer_capacity,
            exclude_flagged_from_buffer=cfg.detector.exclude_flagged_from_buffer,
            freeze_buffer=bool(getattr(global_args, "l1_freeze", 1)),
        )
        series = ref_values[key].dropna().to_numpy(dtype=float)
        if series.size == 0:
            continue
        det.fit(series)
        out[key] = det
    return out


def _l1_flags(dets: dict, test_values: pd.DataFrame, meta: pd.DataFrame
              ) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, int]]:
    """Walks the test in order and collects the L1 flags.

    The order matters: `SeriesDetector.predict` updates its own buffer at every
    call, so the reference moves over time as in real operation. Returns
    (flags per window over all series, flags per node, number of cells per
    node).
    """
    nodes = sorted(set(meta["node_name"]))
    per_node = {n: np.zeros(len(test_values), dtype=int) for n in nodes}
    node_cells = {n: 0 for n in nodes}
    total = np.zeros(len(test_values), dtype=int)

    for key, det in dets.items():
        if key not in test_values.columns:
            continue
        node = str(meta.loc[key, "node_name"])
        node_cells[node] += 1
        column = test_values[key].to_numpy(dtype=float)
        for i, v in enumerate(column):
            if not np.isfinite(v):
                continue
            if det.predict(float(v)):
                per_node[node][i] += 1
                total[i] += 1
    return total, per_node, node_cells


def _scores_per_node(contrib: np.ndarray, meta: pd.DataFrame) -> dict[str, np.ndarray]:
    """Score per node = sum of the absolute contributions of its series.

    It is the same quantity the L2 harness uses to attribute the culprit
    (`_localize`), so the localisation of L2 and that of L3 speak about the
    same thing and cannot diverge by construction.
    """
    out: dict[str, np.ndarray] = {}
    columns = list(meta.index)
    for node, m in meta.groupby("node_name", sort=True):
        idx = [columns.index(c) for c in m.index if c in columns]
        if not idx:
            continue
        out[str(node)] = np.abs(contrib[:, idx]).sum(axis=1)
    return out


def analyse_run(run_dir: Path, dataset: Path, args, cfg_l1) -> tuple[pd.DataFrame, dict]:
    """Runs the three levels on one run and returns (per window, summary)."""
    from ros2_anomaly.detectors.broken_correlation.data import (DEFAULT_METRIC_ALLOWLIST, build_matrix, impute, load_aggregated)
    from ros2_anomaly.detectors.broken_correlation.models import get_model
    from ros2_anomaly.detectors.broken_correlation.normalize import RobustNormalizer
    from ros2_anomaly.detectors.slow_drift import LevelFusion, NodeEvidence, PvalueCusum, TrendVote
    from ros2_anomaly.detectors.slow_drift.duo import run as duo_run
    from ros2_anomaly.stats.conformal import SimpleJumperMartingale, SplitConformal
    from ros2_anomaly.evaluation.detection_latency import detection_latency
    from ros2_anomaly.evaluation.lead_time import lead_time, legacy_asdict

    run_meta = json.loads((run_dir / "meta.json").read_text())

    # The per-run meta.json is written by build_dataset._write_meta with four
    # fields only: baseline_session, input_session, window_size_s, anomaly.
    # This file looked for two more, `test_session` and
    # `anomaly_range_seconds`, which were never there: KeyError on EVERY run,
    # that is L3 never started. The anomaly type is only in the manifest, and
    # without it the `anomaly` column of the summary would stay empty and the
    # per-type averages could not be computed.
    #
    # Both names are accepted instead of rewriting the schema: the meta.json
    # already on disk stay valid, and a dataset rebuilt tomorrow with different
    # names does not break again.
    if "test_session" not in run_meta and "input_session" in run_meta:
        run_meta["test_session"] = run_meta["input_session"]
    if "anomaly_range_seconds" not in run_meta:
        anomaly = run_meta.get("anomaly") or {}
        if anomaly.get("time_range_seconds"):
            run_meta["anomaly_range_seconds"] = anomaly["time_range_seconds"]
    manifest_path = dataset / "manifest.json"
    if "anomaly_type" not in run_meta and manifest_path.is_file():
        entry = (json.loads(manifest_path.read_text()).get("runs") or {}).get(run_dir.name)
        if entry:
            for field_name in ("anomaly_type", "target", "duration_s"):
                if field_name in entry:
                    run_meta.setdefault(field_name, entry[field_name])

    window_s = float(run_meta.get("window_size_s", 10.0))
    allowlist = tuple(DEFAULT_METRIC_ALLOWLIST)

    # ---- reference, split into training and calibration ----
    df_ref = load_aggregated(dataset / run_meta["baseline_session"], allowlist)
    m_ref = build_matrix(df_ref)
    medians = m_ref.values.median()
    m_ref_imp, _ = impute(m_ref, medians)
    n_ref = len(m_ref_imp.values)
    n_fit = int(round(n_ref * (1.0 - args.calib_frac)))
    if n_fit < args.min_fit or (n_ref - n_fit) < args.min_calib:
        raise ValueError(
            f"reference too short: {n_ref} windows, at least "
            f"{args.min_fit} are needed to train and {args.min_calib} to calibrate")

    # The calibration is the TAIL of the reference, not a random sample: it is
    # the direction of real operation, where the model is trained on older data
    # and calibrated on more recent but still clean data.
    v_fit = m_ref_imp.values.iloc[:n_fit]
    v_cal = m_ref_imp.values.iloc[n_fit:]

    normalizer = RobustNormalizer().fit(v_fit)
    x_fit = normalizer.transform(v_fit).to_numpy(dtype=float)
    x_cal = normalizer.transform(v_cal).to_numpy(dtype=float)

    model = get_model(args.model, **(args.model_kwargs or {}))
    model.fit(x_fit, m_ref.series_meta)
    s_cal = np.asarray(model.score(x_cal), dtype=float)
    contrib_cal = model.contributions(x_cal)

    global_conf = SplitConformal().fit(s_cal)
    floor = global_conf.resolution_floor

    # ---- test ----
    df_test = load_aggregated(dataset / run_meta["test_session"], allowlist)
    m_test = build_matrix(df_test)
    columns = list(m_ref.values.columns)
    raw_test_values = m_test.values.reindex(columns=columns)
    from ros2_anomaly.detectors.broken_correlation.data import WindowMatrix
    m_all = WindowMatrix(
        values=raw_test_values,
        presence=m_test.presence.reindex(columns=columns, fill_value=False),
        series_meta=m_ref.series_meta.copy(),
    )
    m_test_imp, _ = impute(m_all, medians)
    x_test = normalizer.transform(m_test_imp.values).to_numpy(dtype=float)
    s_test = np.asarray(model.score(x_test), dtype=float)
    contrib_test = model.contributions(x_test)
    window_ids = np.asarray(m_test_imp.values.index, dtype=int)
    n_test = len(window_ids)

    # ground truth: the windows of the anomaly.
    #
    # `anomaly.time_range_seconds` is a STRING "start-end", not a pair of
    # numbers: it is parsed into two numbers. Indexing the string would give
    # rng[0]='8' and rng[1]='2', that is the first and second DIGIT: on
    # "827-2027" the interval [0, 1), ONE anomalous window, and always the first
    # of the test, which is clean; on "307-397" the interval [0, 0), that is
    # none.
    # The origin is already right and must NOT be corrected: build_dataset
    # computes the interval relative to the first window of the test session,
    # not relative to the t0 of the recording (see anomaly_range_seconds, which
    # uses t_first). Checked on the creep of block 9: /creep_probe appears at
    # window 25, has 600 s of baseline, that is 60 windows, so the degradation
    # starts at absolute window 85, which relative to the first test window
    # (window 2) is 83, exactly 837/10. Subtracting the origin a second time
    # would move the labels two windows earlier.
    y_true = np.zeros(n_test, dtype=int)
    rng = run_meta.get("anomaly_range_seconds")
    if isinstance(rng, str):
        start, _, end = rng.partition("-")
        rng = (float(start), float(end)) if end else None
    if rng and len(rng) == 2:
        w0 = int(window_ids[0])
        i0 = int(np.floor(float(rng[0]) / window_s))
        i1 = int(np.ceil(float(rng[1]) / window_s))
        for i, w in enumerate(window_ids):
            if i0 <= (int(w) - w0) < i1:
                y_true[i] = 1

    # ---- L1, the alarm lane ----
    dets_alert = _l1_detectors(cfg_l1, m_ref_imp.values, m_ref.series_meta, "alert")
    dets_gate = _l1_detectors(cfg_l1, m_ref_imp.values, m_ref.series_meta, "gating")
    l1_alert_tot, l1_alert_node, node_cells = _l1_flags(
        dets_alert, m_test_imp.values, m_ref.series_meta)
    l1_gate_tot, l1_gate_node, _ = _l1_flags(
        dets_gate, m_test_imp.values, m_ref.series_meta)
    # The K rule: a window is flagged by L1 if at least K series are out of
    # band. K=1 is the worst operating point of L1: with about nine hundred
    # series per window any excursion is enough, and the project documentation
    # (DETECTION_LOGIC.md §6.1) gives K=1 as "high FPR, saturated at 1.0". With
    # K=1 L1 almost always fires, its first trigger inside a segment is the
    # first window of the segment, and the lead of L3 comes out zero by
    # construction rather than by measurement: the comparison says nothing.
    # THE K RULE, PER NODE AND NOT ON THE SYSTEM.
    #
    # Counted over the WHOLE system, about fifteen hundred series, no single
    # threshold works: measured on the creep with the frozen band, at K=2 L1
    # fires 37 times BEFORE the ramp starts (false positives 0.506), at K=5 six
    # times (0.118), and from K=20 up it NEVER notices the ramp. It goes from
    # "always fires" to "never fires" without passing through "works".
    #
    # The reason is scale: a fault localised on ONE node out of 68 moves two or
    # three series of its fourteen. It will never reach twenty, and twenty are
    # needed to silence the noise of the other sixty-seven.
    #
    # Counting INSIDE the node the problem disappears: the threshold is compared
    # with the fourteen series of that node, not with the fifteen hundred of the
    # system. It is the same principle by which L2 models per node and then
    # fuses.
    if int(getattr(args, "l1_per_node", 1)):
        k_threshold = max(1, int(args.l1_k))
        y_l1 = np.zeros(n_test, dtype=int)
        for _arr in l1_alert_node.values():
            y_l1 |= (np.asarray(_arr) >= k_threshold).astype(int)
    else:
        y_l1 = (l1_alert_tot >= max(1, int(args.l1_k))).astype(int)

    # ---- L2, per window ----
    p_global = global_conf.pvalues(s_test)
    y_l2 = (p_global < args.alpha).astype(int)

    # ---- p-values per node ----
    pn_cal = _scores_per_node(contrib_cal, m_ref.series_meta)
    pn_test = _scores_per_node(contrib_test, m_ref.series_meta)
    # REMOVAL OF THE COMMON MODE.
    #
    # Conformal p-values hold if the test scores come from the same
    # distribution as the calibration ones. On this machine that is not true:
    # the available RAM goes down monotonically in all thirteen recordings, and
    # two halves of the same clean recording separate by 2.1-7.6 MAD. The
    # result is that some node sits at p about 0.33 for two hundred windows in
    # a row and the martingale reaches 10^15 on clean data.
    #
    # The drift however is almost all COMMON: it hits all nodes together,
    # because it is the machine that changes. Standardising the scores of each
    # window against the median and the MAD COMPUTED ACROSS THE NODES of that
    # same window, the common mode cancels out and only what detaches from the
    # group remains, which is exactly the localised fault.
    if int(getattr(args, "l3_common_mode", 1)):
        common_nodes = sorted(set(pn_cal) & set(pn_test))
        if len(common_nodes) >= 5:
            def _deseasonalise(d: dict, nodes: list) -> dict:
                M = np.vstack([np.asarray(d[n], dtype=float) for n in nodes])  # nodes x windows
                med = np.nanmedian(M, axis=0)
                mad = np.nanmedian(np.abs(M - med), axis=0)
                scale = np.where(mad > 1e-12, 1.4826 * mad, 1.0)
                Z = (M - med) / scale
                return {n: Z[i] for i, n in enumerate(nodes)}
            pn_cal = _deseasonalise(pn_cal, common_nodes)
            pn_test = _deseasonalise(pn_test, common_nodes)

    node_conf = {}
    for node, sc in pn_cal.items():
        sc = sc[np.isfinite(sc)]
        if sc.size >= args.min_calib:
            node_conf[node] = SplitConformal().fit(sc)
    p_node = {n: node_conf[n].pvalues(pn_test[n])
              for n in node_conf if n in pn_test}

    # ---- L3, the accumulation ----
    cusum = {n: PvalueCusum(allowance=args.cusum_allowance,
                            threshold=args.cusum_threshold,
                            n_min_activation=args.cusum_activation)
             for n in p_node}
    marting = {n: SimpleJumperMartingale(jump=args.jump,
                                         threshold=args.martingale_threshold)
               for n in p_node}
    trend = TrendVote(window=args.trend_window, min_points=args.trend_min_points)
    fusion = LevelFusion(alpha=args.alpha_fdr,
                         l1_baseline_rate=max(args.l1_baseline_rate, 1e-6))

    y_l3 = np.zeros(n_test, dtype=int)
    y_fus = np.zeros(n_test, dtype=int)
    cap_max = np.zeros(n_test, dtype=float)
    cusum_max = np.zeros(n_test, dtype=float)
    trend_trig = np.zeros(n_test, dtype=int)
    e_max = np.zeros(n_test, dtype=float)
    culprit: list[str] = []

    # The alarm of a martingale is LATCHED: `triggered` compares the HISTORICAL
    # MAXIMUM of the capital with the threshold, so once fired it never goes
    # down. It is on purpose: the class docstring says `reset` belongs to the
    # life cycle, after an authorised retraining. Here there is no life cycle,
    # nobody ever reset it, and the level stayed in alarm for the whole run: in
    # 100% of the runs it fired BEFORE the fault started, 310 s before in the
    # median, with the capital at 10^17.
    #
    # With `--l3-reset` the alarm is recorded and the martingale reset right
    # after. It is not a trick to lower the false positives: it is the repeated
    # test the class is made for, and the alpha spending is already inside,
    # because `reset` doubles the threshold (c * 2^r). A node that keeps firing
    # the alarm therefore becomes progressively harder to fire, which is the
    # right behaviour when the cause is drift and not a fault.
    do_reset = bool(args.l3_reset)
    n_triggers = {n: 0 for n in p_node}
    # SLIDING WINDOW OF THE EVIDENCE.
    #
    # A martingale that is never reset accumulates forever. On a long series
    # any persistent asymmetry, however small, ends up crossing any threshold:
    # it is mathematics, not a defect of the data. With p held at 0.33 the
    # capital reaches 10^15 in two hundred windows, and the level fires fifty
    # windows BEFORE the fault starts.
    #
    # With the sliding window the question changes from "has anything ever
    # happened" to "is something happening NOW", which is the question of
    # online monitoring. Every W windows the martingales start over.
    window = int(getattr(args, "l3_window", 0))
    source = str(getattr(args, "l3_source", "both"))

    for i in range(n_test):
        if window > 0 and i > 0 and i % window == 0:
            for _n in marting:
                marting[_n].reset()
        evidence: dict[str, NodeEvidence] = {}
        cap_i, cus_i = 0.0, 0.0
        for node in p_node:
            p = float(p_node[node][i])
            st_c = cusum[node].update(p)
            marting[node].update(p)
            cap = float(marting[node].capital)
            # Statistic comparable between one reset and the next: the capital
            # in units of the current threshold. The bare capital is not,
            # because after r resets the threshold is c * 2^r.
            cap_rel = cap / max(marting[node].current_threshold, 1e-9)
            cap_i = max(cap_i, cap_rel)
            cus_i = max(cus_i, float(st_c.statistic))
            fired = marting[node].triggered
            # y_l3 came from the OR of two different charts, the CUSUM on the
            # p-values and the martingale, each with its own fixed threshold
            # and no correction for the 68 nodes. It was enough for one of the
            # two to fire on any node. Separating them tells which one is
            # speaking: with the OR, correcting only one of the two did not
            # change a number.
            if source in ("cusum", "charts", "both") and st_c.triggered:
                y_l3[i] = 1
            if source in ("martingale", "charts", "both") and fired:
                y_l3[i] = 1
            if fired and do_reset:
                n_triggers[node] += 1
                marting[node].reset()
            n_cells = max(node_cells.get(node, 0), 1)
            evidence[node] = NodeEvidence(
                l1_flags=(int(l1_gate_node.get(node, np.zeros(n_test))[i]), n_cells),
                l2_pvalue=p,
                l3_capital=cap,
            )
        # TrendVote is Mann-Kendall on the GLOBAL score, at alpha 0.05, without
        # correction and without scale. The global score rises monotonically
        # during the CLEAN part of every run (measured: +0.37 in thirteen
        # minutes, against +0.26 added by the fault), so Mann-Kendall fires,
        # and fires correctly: a monotonic trend is really there. Only it is
        # the drift of the machine, not the fault.
        #
        # It was ORed into y_l3 without being gated: it is the DOMINANT source
        # of false alarms. Measured on the 142 per-window CSVs: on P0 the FPR of
        # L3 is 0.710, of which 0.598 is TrendVote alone, and removing it leaves
        # 0.112. Whoever separated CUSUM and martingale saw two identical
        # numbers because in both branches this one was firing.
        st_t = trend.update(float(s_test[i]))
        if st_t.triggered:
            trend_trig[i] = 1
            if source in ("trend", "both"):
                y_l3[i] = 1
        cap_max[i], cusum_max[i] = cap_i, cus_i

        if evidence:
            fr = fusion.fuse_window(evidence)
            if fr.rejected:
                y_fus[i] = 1
                culprit.append(max(fr.rejected, key=lambda n: fr.node_evalues[n]))
            else:
                culprit.append("")
            e_max[i] = max(fr.node_evalues.values()) if fr.node_evalues else 1.0
        else:
            culprit.append("")
            e_max[i] = 1.0

    # ---- L3-DUO: contrast between blocks, rank among peers, decision per node ----
    #
    # It runs apart from the per-window loop because it reasons in BLOCKS of ten
    # windows and uses neither the per-node p-values nor the L2 model: it takes
    # the raw values of the test session and compares them with the peers of
    # the same metric in the same block. The handicap bench is estimated once
    # only on clean sessions disjoint from the evaluation.
    if source == "duo":
        bench_path = Path(getattr(args, "bench", "") or
                          dataset.parent / "bench_handicap.pkl")
        if not bench_path.is_file():
            raise FileNotFoundError(
                f"handicap bench missing: {bench_path}. "
                "Build it with esperimenti/pipeline/build_bench.py")
        bench = load_pickle(open(bench_path, "rb"))
        outcome = duo_run(m_test_imp.values, m_ref.series_meta, bench,
                          threshold=float(getattr(args, "threshold_duo", 6.0)))
        y_l3 = outcome.y.astype(int)
        cap_max = outcome.e_node
        culprit = list(outcome.culprits)
        log.info("   DUO: %d families, %d series, %d blocks",
                 outcome.n_families, outcome.n_series, outcome.n_blocks)

    per_window = pd.DataFrame({
        "window_id": window_ids,
        "y_true": y_true,
        "score_l2": s_test,
        "p_l2": p_global,
        "l1_cells_alert": l1_alert_tot,
        "l1_cells_gating": l1_gate_tot,
        "y_l1": y_l1,
        "y_l2": y_l2,
        "y_l3": y_l3,
        "y_fusion": y_fus,
        "capital_max": cap_max,
        "cusum_max": cusum_max,
        "triggered_trend": trend_trig,
        "evalue_max": e_max,
        "fusion_culprit": culprit,
    })

    # ---- metrics ----
    res: dict = {
        "run_id": run_dir.name,
        "model": args.model,
        "n_test_windows": n_test,
        "n_ref_windows": n_ref,
        "n_fit": n_fit,
        "n_calibration": n_ref - n_fit,
        "conformal_floor": round(float(floor), 5),
        "floor_above_alpha": bool(floor > args.alpha),
        "n_nodes_with_pvalue": len(p_node),
        "anomaly": run_meta.get("anomaly_type", ""),
        "anomalous_windows": int(y_true.sum()),
    }
    if y_true.sum() == 0:
        res["note"] = "no anomalous window: control run"
        return per_window, res

    for name, y in (("l1", y_l1), ("l2", y_l2), ("l3", y_l3), ("fusion", y_fus)):
        lat = detection_latency(y_true, y, window_size_s=window_s)
        res[f"latency_{name}_s"] = lat.median_seconds
        res[f"missed_{name}"] = lat.n_missed
        # false positive rate outside the fault: without it, a detector that
        # always fires would win every lead comparison
        clean = y_true == 0
        res[f"fpr_{name}"] = round(float(y[clean].mean()), 4) if clean.any() else 0.0

    for challenger, ref in (("l3", "l1"), ("l3", "l2"), ("fusion", "l1")):
        y_s = {"l3": y_l3, "fusion": y_fus}[challenger]
        y_r = {"l1": y_l1, "l2": y_l2}[ref]
        lt = lead_time(y_true, y_s, y_r, window_size_s=window_s)
        d = legacy_asdict(lt)
        d.pop("per_segment_seconds")
        for k, v in d.items():
            res[f"lead_{challenger}_on_{ref}__{k}"] = v
    return per_window, res


def load_folds(dataset) -> dict:
    """Map run -> fold from folds.json, which is the only right source.

    The fold comes from folds.json, not from the BLOCK NAME (`rd.name.split("__")[0]`), and the two are not the same thing:

      * blocks SHARE boots. Measured on the archive: boot 29756588 covers
        blocks 3, 4, 5 and 10; 29775649 covers 15, 16 and 17. With the block
        as fold, the same boot ends up in different folds, that is in training
        and in test together. It is the leak the folds exist to close.
      * and a block can straddle several boots (block 21 contains three), so
        the block is also BIGGER than the boot.

    If folds.json is missing an error is raised instead of falling back to the
    block name: falling back silently would bring the leak back.
    """
    import json as _json
    from pathlib import Path as _Path
    f = _Path(dataset) / "folds.json"
    if not f.is_file():
        raise SystemExit(
            f"folds.json missing in {dataset}. The fold is NOT derived from the "
            "block name: blocks share boots. Rebuild the "
            "dataset with build_dataset.py."
        )
    folds = _json.loads(f.read_text())
    mapping = {}
    for name, keys in folds.items():
        for k in keys:
            mapping[k] = name
    return mapping


def resolve_exclusions(mapping: dict, names) -> list[str]:
    """Translates the names passed to --exclude-folds into real fold names.

    With per-boot folds the names are `boot_*`, while an exclusion is often written with a block name (for example
    the block recorded during the /statsdcc cascade): an exclusion that matches no fold would silently let that run
    back into all the aggregations. Rule: a name that is already a fold passes; a block name is translated into the
    folds of its runs (prefix `<block>__`); a name that matches nothing is an error, because an exclusion that
    silently does not fire is worse than no exclusion.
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
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--protocols", nargs="+", default=["P0", "P1", "P2"])
    ap.add_argument("--model", default="loda",
                    help="L2 model that feeds the p-values (default: loda, "
                         "robust with little data and with native attribution)")
    ap.add_argument("--alpha", type=float, default=WINDOW_ALPHA,
                    help="level of the per-window L2 alarm")
    ap.add_argument("--alpha-fdr", type=float, default=0.1,
                    help="e-BH level of the fusion across nodes")
    ap.add_argument("--calib-frac", type=float, default=0.4,
                    help="share of the reference tail kept for calibration")
    ap.add_argument("--min-fit", type=int, default=15)
    ap.add_argument("--min-calib", type=int, default=10)
    ap.add_argument("--cusum-allowance", type=float, default=0.5)
    ap.add_argument("--cusum-threshold", type=float, default=5.0)
    ap.add_argument("--cusum-activation", type=int, default=30)
    ap.add_argument("--jump", type=float, default=0.01)
    ap.add_argument("--martingale-threshold", type=float, default=100.0)
    ap.add_argument("--trend-window", type=int, default=360)
    ap.add_argument("--trend-min-points", type=int, default=10)
    ap.add_argument("--l1-per-node", type=int, default=1,
                    help="1 = the K rule applies INSIDE each node; 0 = the "
                         "out-of-band series are counted over the whole system, "
                         "which is the old behaviour and has no usable K.")
    ap.add_argument("--l3-common-mode", type=int, default=1,
                    help="1 = the per-node scores are standardised across the "
                         "nodes of the same window, so the drift common to "
                         "the whole machine cancels out; 0 = previous "
                         "behaviour.")
    ap.add_argument("--l1-freeze", type=int, default=1,
                    help="1 = the L1 band is computed once on the "
                         "reference and not updated during the test. "
                         "Mandatory for slow degradations: with the moving "
                         "buffer the band rises together with the ramp and the "
                         "fault normalises itself. 0 = operating behaviour.")
    ap.add_argument("--bench", default="",
                    help="path of the handicap bench for the duo mode")
    ap.add_argument("--threshold-duo", type=float, default=6.0,
                    help="threshold of the per-node statistic in duo mode. "
                         "6 is the value chosen on the clean blocks of the nine "
                         "baselines, where the observed maximum is 24.6.")
    ap.add_argument("--l3-source", default="both",
                    choices=["martingale", "cusum", "trend", "charts", "duo", "both"],
                    help="which sequential chart decides the L3 alarm.")
    ap.add_argument("--l3-window", type=int, default=0,
                    help="every how many windows the martingales start over. "
                         "0 = accumulate forever, which on long series crosses "
                         "any threshold. 60 = evidence of the last 10 minutes.")
    ap.add_argument("--l3-reset", type=int, default=1,
                    help="1 = reset a node's martingale as soon as it fires, "
                         "recording the alarm (repeated test, with the alpha "
                         "spending already inside: reset doubles the threshold). "
                         "0 = the old latched behaviour, in which the first "
                         "trigger holds for the whole run.")
    ap.add_argument("--l1-k", type=int, default=2,
                    help="K rule of L1: window flagged if at least K series "
                         "are out of band. 1 is the old hard-wired behaviour "
                         "and saturates the false positives; 2 is the "
                         "'balanced' value of the L1 documentation.")
    ap.add_argument("--l1-baseline-rate", type=float, default=0.05,
                    help="nominal per-cell flag rate of L1, for the binomial e-value")
    ap.add_argument("--l1-config", type=Path,
                    default=CONFIGS_DIR / "step_detector.yaml")
    ap.add_argument("--exclude-folds", nargs="*", default=["2026-07-30_block0"])
    a = ap.parse_args(argv)
    global global_args
    global_args = a
    a.model_kwargs = {"n_components": 8} if a.model == "pca_whole_window" else None

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")
    out = a.out or Path(f"experiments/results_l3_{datetime.now():%Y%m%d_%H%M}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "windows").mkdir(exist_ok=True)

    if not a.dataset.exists():
        log.error("dataset missing: %s; run build_dataset.py first", a.dataset)
        return 1

    cfg_l1 = _load_l1_config(a.l1_config if a.l1_config.exists() else None)
    log.info("L1: %d metrics configured, alarm threshold k_alert", len(cfg_l1.metrics))

    rows, errors = [], {}
    t0 = time.time()
    _fold_map = load_folds(a.dataset)
    a.exclude_folds = resolve_exclusions(_fold_map, a.exclude_folds)
    for proto in a.protocols:
        proto_dir = a.dataset / proto
        if not proto_dir.exists():
            log.warning("protocol %s missing, skipping", proto)
            continue
        run_dirs = sorted(d for d in proto_dir.iterdir() if (d / "meta.json").is_file())
        for rd in run_dirs:
            fold = _fold_map.get(rd.name, "FOLD_UNKNOWN")
            if fold in a.exclude_folds:
                continue
            t = time.time()
            try:
                pf, run_res = analyse_run(rd, a.dataset, a, cfg_l1)
                pf.insert(0, "protocol", proto)
                pf.insert(1, "run_id", rd.name)
                pf.to_csv(out / "windows" / f"{proto}__{rd.name}.csv", index=False)
                run_res["protocol"] = proto
                run_res["fold"] = fold
                rows.append(run_res)
                log.info("%-4s %-40s ok %5.1fs  lead of L3 over L1: %s",
                         proto, rd.name, time.time() - t,
                         run_res.get("lead_l3_on_l1__seconds_median", "n/a"))
            except Exception as exc:  # noqa: BLE001
                errors[f"{proto}/{rd.name}"] = {
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc()}
                log.warning("%-4s %-40s FAILED  %s: %s", proto, rd.name,
                            type(exc).__name__, exc)

    if errors:
        (out / "errors.json").write_text(json.dumps(errors, indent=2, ensure_ascii=False))
    if not rows:
        log.error("no run succeeded: see errors.json")
        return 1

    res = pd.DataFrame(rows)
    res.to_csv(out / "run.csv", index=False)

    col = "lead_l3_on_l1__seconds_median"
    summary = []
    if col in res.columns:
        for (proto, anom), sub in res.groupby(["protocol", "anomaly"]):
            v = sub[col].dropna()
            summary.append({
                "protocol": proto, "anomaly": anom, "n_run": len(sub),
                "median_lead_s": round(float(v.median()), 1) if len(v) else None,
                "n_with_both": int(sub["lead_l3_on_l1__n_both"].sum()),
                "n_only_l3": int(sub["lead_l3_on_l1__n_only_challenger"].sum()),
                "n_only_l1": int(sub["lead_l3_on_l1__n_only_reference"].sum()),
                "fpr_l1": round(float(sub["fpr_l1"].mean()), 4),
                "fpr_l3": round(float(sub["fpr_l3"].mean()), 4),
            })
    pd.DataFrame(summary).to_csv(out / "lead_per_anomaly.csv", index=False)

    n_floor = int(res["floor_above_alpha"].sum()) if "floor_above_alpha" in res else 0
    log.info("done in %.1f min: %d runs, %d errors -> %s",
             (time.time() - t0) / 60, len(res), len(errors), out)
    if n_floor:
        log.warning("%d runs have the conformal floor ABOVE alpha=%.3f: there no "
                    "window can be flagged on its own, and all the detection "
                    "comes from the accumulation. It is not an error, it must be said in the text.",
                    n_floor, a.alpha)
    return 0


if __name__ == "__main__":
    sys.exit(main())
