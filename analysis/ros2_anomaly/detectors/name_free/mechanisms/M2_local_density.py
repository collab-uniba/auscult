#!/usr/bin/env python3
"""M2: local-density normalisation of the score.

Divides the score of every cell (window, node) by a LOCAL SCALE estimated on the reference ONLY, without labels and without names. The local scale of a point is the median of the reference scores of its K neighbours in the canonical metric space. It is applied ON TOP of the scores of any model: it trains nothing and touches no model.

Source of the mechanism: Wilkinghoff, Yang, Ebbers, Germain, Wichern, Le Roux, "Local Density-Based Anomaly Score Normalization for Domain Generalization", IEEE TASLP 33:4642-4652, 2025, DOI 10.1109/TASLPRO.2025.3629236.

THREE ANCHORS, that is three places where the local scale is evaluated. They are one axis, not three mechanisms:

  A1  per point      the scale is evaluated at x. It is LDN to the letter.
  A2  per node       the scale is evaluated at the QUIETEST window of the node, that is the one with the lowest base score. Frozen for all the windows of that node. The identity serves only to GROUP the rows (allowed side of the frozen distinction), never as a feature nor as the index of a learned parameter.
  A3  per node       the scale is evaluated at the centroid of the reference rows of that node. It is M1/M2 of the sheet
      on the ref     the research on normalisation, and it is under ban V20 of the contract (d_mean and d_std per node in the name-free lane, measured 0.4539 and 0.5088 against 0.5528). It enters ONLY as a declared upper comparison, never as a recommendation.

THE LEVER: alpha in [0,1].  s'(x) = s(x) / g(a(x))**alpha
alpha = 0 returns the input scores BIT FOR BIT, so the mechanism contains its own floor and the cell alpha=0 is the plain lane.

THE VERIFIABLE CONDITIONS are declared in CONDITIONS and checked by the check_* functions: if one is not satisfied the cell is FAILED, not a result.

It is NOT launched by itself as a campaign: it produces normalised scores and the diagnostics of its own internal state. The verdict metrics (VUS-PR, event F1, false alarms, latency, localisation) are computed by the bench, not by this file.

Usage:
  python -m ros2_anomaly.detectors.name_free.mechanisms.M2_local_density sonda      --dataset DS [--run R ...]   internal state
  python -m ros2_anomaly.detectors.name_free.mechanisms.M2_local_density rinomina   --dataset DS --run R         renaming invariance bit for bit
  python -m ros2_anomaly.detectors.name_free.mechanisms.M2_local_density pavimento  --dataset DS --run R         alpha=0 identical
  python -m ros2_anomaly.detectors.name_free.mechanisms.M2_local_density celle      --dataset DS --out F [...]   normalised scores


"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.orchestration.launch import perimeter_names as PN

# ---------------------------------------------------------------------------
# DECLARED CONSTANTS. Each with its reason: a constant without a reason is a
# hyperparameter tuned after the fact disguised as a default.
# ---------------------------------------------------------------------------

#: The eight frozen seeds of the contract. Minimum, median and
#: maximum go in the table, all three: an arm with a wide band across the seeds is cited as
#: unstable, not with its number (P61, P64).
SEEDS = (0, 1, 7, 42, 101, 555, 2024, 8888)

#: The six sealed boots: 128 and 129 in simulation, 149, 150, 163 and 166
#: on the robot. Out of training, validation and calibration. They are the confirmation.
#: The perimeter says which they are for (machine, block): PN.is_sealed(run, dataset).

#: The grid of K, declared BEFOREHAND. The authors of LDN recommend being
#: conservative and using K=1, and state that the optimum depends strongly on the
#: dataset: the grid keeps their extreme and three points above, and stops at 50
#: because beyond that the neighbourhood is no longer local (see C5).
K_GRID = (1, 5, 10, 25, 50)

#: The grid of alpha, declared BEFOREHAND. alpha=0 is the plain lane and acts as
#: the internal floor of the mechanism; alpha=1 is full LDN.
ALPHA_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)

#: How many reference rows are kept as ANCHORS for the neighbour search.
#: REASON: the cost is n_test * n_anchors. With 30,000 test cells and 24,000
#: reference rows they are 7e8 distances per run; at 3,000 anchors they are 9e7,
#: that is seconds. The subsampling uses the SEED OF THE CELL, not a fixed
#: seed, so the band across the eight seeds also measures this choice instead of
#: hiding it.
ANCHORS = 3000

#: Embargo in windows per side at the fold boundary. In P0 the reference is an
#: EXACT PREFIX of the test session (verified on four
#: runs: the windows of the pre are 100% contained in the test), so the
#: boundary is the cut between the end of the pre and the rest of the test, and the embargo
#: removes the last 30 windows of the reference.
EMBARGO = 30

#: Threshold on the denominator. A non-positive or nearly null denominator inverts
#: or blows up the order: the cell comes out UNDEFINED, not low (C1).
G_THRESHOLD = 1e-9

#: Ceiling of the EXIT FROM THE CLUSTER. Above the ceiling the local estimate is an
#: EXTRAPOLATION and the denominator falls back on the global level of the
#: reference. REASON: it is the failure mode the authors themselves declare,
#: and the follow-up of their work (Wilkinghoff, Wichern, Le Roux, Tan,
#: arXiv:2602.18777) exists for this.
#:
#: It is NOT a constant: it is a QUANTILE OF THE DISTRIBUTION OF THE REFERENCE
#: ON ITSELF, leave-one-out. The first design had the fixed number 3.0 and
#: condition C4 rejected it BEFORE measuring any result: on
#: eight runs the share of CLEAN cells beyond 3.0 is 0.187-0.203, while C4
#: asked for less than 0.10 (measured, probe of the exit, median
#: of the exit on a clean cell 0.634, p90 11.87, p99 264.9). A fixed number
#: cannot hold on a never-seen machine: the rule can, because the
#: reference of the new machine calibrates it by itself.
EXIT_QUANTILE = 0.95

#: Floor of the ceiling: with a very compact reference the quantile can
#: come out below 1, and then the fallback would trigger on half the clean cells.
MIN_EXIT_CEILING = 2.0

#: Minimum relative dispersion of the denominator across the anchors, IQR/median,
#: for the cell to count as ACTIVE (condition C9). Dividing by a
#: constant changes no order, so below this threshold the mechanism
#: is inert by construction and the cell must be labelled, not averaged.
#: The value 0.05 is chosen BEFORE any outcome, and it is an order of
#: magnitude below the measured active run (0.5335) and twice above the
#: inert one (0.0213): it sits in the gap between the two, which is where a threshold
#: is placed when the gap exists.
MIN_DISPERSION = 0.05

#: Minimum fraction of observed columns for a row to be valid. It is the
#: FRACTION_MIN_OBSERVED of the name-free runner (run_name_free.py:194):
#: it is repeated here to read the dataset without importing that module.
FRACTION_MIN_OBSERVED = 0.25

#: Robust scale: 1.4826 * MAD, like Scalatore.adatta (run_name_free.py:772).
MAD_SCALE = 1.4826

#: Columns that are not a quantity of the node.
NON_QUANTITY = ("window_start", "window_end", "window_id", "node_name", "pid",
                "attribution_source", "generation", "psutil_owner")

#: MACHINE columns: identical on every node of the same window. Out
#: of the matrix per (window, node), or the distance between two nodes of the same
#: window counts the state of the host five times
#: (representation.py:189, memory metriche-macchina-gonfiano-k).
MACHINE_COLUMNS = ("global_cpu_pct", "global_ram_pct", "global_ram_avail_mb",
                   "load_avg_1m", "load_avg_5m", "cpu_freq_ghz",
                   "gpu_util_pct", "gpu_mem_used_mb", "gpu_mem_total_mb",
                   "gpu_temp_c")

#: Columns forbidden by the contract: io_write_kbs (V10, it lights up only in the
#: probes of the injector) and all the d30_* (V09, they exist if and only if the
#: window is inside the fault).
FORBIDDEN_COLUMNS = ("io_write_kbs",)
FORBIDDEN_PREFIXES = ("d30_",)

KNOWN_ANCHORS = ("per_point", "per_node_quiet", "per_node_reference")


# ---------------------------------------------------------------------------
# THE VERIFIABLE CONDITIONS, declared BEFORE measuring.
# ---------------------------------------------------------------------------

CONDITIONS = {
    "C1": "g(a(x)) > G_THRESHOLD for every scored cell, and the base score "
          "is non-negative. A non-positive denominator inverts "
          "the order and a numerator of undefined sign blows it up: the "
          "mechanism is applied to the raw distance, never to the "
          "standardised z. Undefined cells allowed: ZERO.",
    "C2": "The denominator is not the missingness vector. Two measures on the "
          "reference: the median share of squared distance that comes from "
          "imputed coordinates <= 0.05, and the overlap of the first K "
          "neighbours with those given by the binary mask alone <= 0.20. If "
          "it fails, the mechanism is ban 2 of the mandate (missingness bits) "
          "inside a divisor, and the cell is FAILED on the axis "
          "of name-freeness whatever its number.",
    "C3": "The denominator is LOCAL, not per node. The share of the K "
          "neighbours that belong to the same node as the query is reported, against the "
          "random-draw floor 1/n_nodes. If the share is >= 0.90 the "
          "denominator IS the per-node divisor: the arm must be read against "
          "V20 and against peak_over_median (31/57), not as a new mechanism. "
          "It is not a failure, it is a reclassification, declared beforehand "
          "so that it cannot be told differently afterwards.",
    "C4": "The reference covers the test session. The ceiling of the exit is "
          "the EXIT_QUANTILE quantile of the reference on itself "
          "(leave-one-out), so by construction 5% of the reference rows "
          "exceed it. Condition: the share of CLEAN test cells "
          "that exceed it <= 3 times that 5%, that is <= 0.15. Above, the "
          "test does not lie where the reference lies and the local estimate is "
          "an extrapolation on too many cells: cell FAILED. It is a "
          "RELATIVE condition because an absolute one cannot hold on a "
          "never-seen machine.",
    "C5": "n_reference_rows >= 20*K after the filters, and n_anchors >= 20*K. "
          "Below, the neighbourhood is a large fraction of the reference and g is not "
          "local but global: cell FAILED.",
    "C6": "alpha = 0 returns the input scores BIT FOR BIT "
          "(np.array_equal). The mechanism contains its own floor: if "
          "this fails, the setup has changed the numbers and nothing downstream is "
          "comparable.",
    "C7": "RENAMING INVARIANCE bit for bit: with all nodes renamed, the "
          "score matrix comes out IDENTICAL, zero different cells. Not a "
          "tolerance.",
    "C8": "NO ORACLE: the function that computes g does not receive the labels. "
          "Anchor A2 uses the minimum of the test scores of the node, which "
          "does not need to know which windows are anomalous.",
    "C9": "THE DENOMINATOR MOVES. Relative dispersion of g across the anchors, "
          "that is IQR(g)/median(g), >= MIN_DISPERSION. Below, g is almost "
          "a constant and dividing by a constant CHANGES NO ORDER: "
          "the cell is INERT, not failed, and enters the table as inert. "
          "Measured: 0.5335 on blocco143__03 and 0.0213 on "
          "blocco174__02, that is a factor 25 between two runs of the same "
          "dataset. Without this condition an average between active cells and "
          "inert cells is a number that says nothing.",
}


# ---------------------------------------------------------------------------
# The core: few lines, and they are these and not others.
# ---------------------------------------------------------------------------

def _distances(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Squared distances between every row of A and every row of B, in blocks.

    Why by hand and not sklearn: with the formula |a|^2 - 2ab + |b|^2 sklearn loses digits on long tails, and here the tails are the signal (cb_max_us scaled by MAD reaches hundreds of sigma). The explicit difference costs twice the memory and loses nothing.
    """
    out = np.empty((len(A), len(B)), dtype=np.float64)
    step = max(1, int(2e7 // max(len(B) * A.shape[1], 1)))
    for a in range(0, len(A), step):
        b = min(a + step, len(A))
        out[a:b] = ((A[a:b, None, :] - B[None, :, :]) ** 2).sum(axis=2)
    return out


def _neighbours(D: np.ndarray, K: int, exclude: np.ndarray | None = None
                ) -> np.ndarray:
    """Indices of the K nearest neighbours per row, with LOO exclusion.

    `exclude` is a boolean matrix of the same shape as D: True where the reference row must NOT be used for that query. It serves the leave-one-out by KEY, not by distance: in P0 the reference is an exact prefix of the test session, so the identical row IS in the reference and without this exclusion g(x) would be measured on itself (forbidden by V57, conformal calibration on in-sample scores).
    """
    if exclude is not None:
        D = np.where(exclude, np.inf, D)
    K = min(K, D.shape[1])
    idx = np.argpartition(D, K - 1, axis=1)[:, :K]
    ord_ = np.take_along_axis(D, idx, axis=1).argsort(axis=1)
    return np.take_along_axis(idx, ord_, axis=1)


def reference_on_itself(Z_anchors: np.ndarray, how_many: int = 500
                        ) -> tuple[float, float]:
    """Typical distance between close anchors, and the CEILING of the exit.

    All leave-one-out: the distance of an anchor from itself is zero and would bias the two statistics. The typical one is the MEDIAN of the distance to the first neighbour; the ceiling is the EXIT_QUANTILE quantile of the same quantity, in units of the typical one. So the ceiling is a property of the reference of the current machine and not a number chosen by us.
    """
    n0 = min(how_many, len(Z_anchors))
    Dr = _distances(Z_anchors[:n0], Z_anchors)
    for i in range(n0):
        Dr[i, i] = np.inf
    d1 = np.sqrt(Dr.min(axis=1))
    typical = float(np.median(d1))
    ceiling = float(np.quantile(d1, EXIT_QUANTILE) / max(typical, G_THRESHOLD))
    return typical, max(ceiling, MIN_EXIT_CEILING)


def local_scale(Z_query: np.ndarray, Z_anchors: np.ndarray,
                s_anchors: np.ndarray, K: int,
                exclude: np.ndarray | None = None
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """The local scale g, and the quantities the conditions need.

    Returns (g, exit, neighbours, ceiling):
      g          median of the reference scores of the K neighbours of each query. Median and not mean: with K=1 they are the same thing, and above K=1 the mean is carried away by an anchor on the tail, which here is the most common thing there is.
      exit       distance to the nearest neighbour, in units of the typical distance between close anchors. Above the ceiling the estimate is an extrapolation.
      neighbours the indices, to be able to measure who they are (condition C3).
      ceiling    the ceiling calibrated on the reference (see EXIT_QUANTILE).
    """
    D = _distances(Z_query, Z_anchors)
    nb = _neighbours(D, K, exclude)
    g = np.median(s_anchors[nb], axis=1)
    Dm = np.where(exclude, np.inf, D) if exclude is not None else D
    d1 = np.sqrt(np.take_along_axis(Dm, nb[:, :1], axis=1)).ravel()
    typical, ceiling = reference_on_itself(Z_anchors)
    return g, d1 / max(typical, G_THRESHOLD), nb, ceiling


def normalise_by_density(
    scores: np.ndarray,
    Z_test: np.ndarray,
    Z_ref: np.ndarray,
    s_ref: np.ndarray,
    test_nodes: np.ndarray,
    *,
    anchor: str = "per_node_quiet",
    K: int = 10,
    alpha: float = 1.0,
    test_keys: np.ndarray | None = None,
    ref_keys: np.ndarray | None = None,
    ref_nodes: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """THE MECHANISM. Scores in, normalised scores out.

    It is the single insertion point: in run_name_free.py it sits right after `scores = train_and_score(...)` in esegui_cella, line 998. It touches no model and trains nothing.

    `scores` are the base scores of the test rows, `s_ref` those OF THE SAME REFERENCE ROWS given to the model: the denominator is built on the reference only, never on the test, which is the failure that killed punta_studentizzata (self-cancellation, sheet ricerca_normalizzazione paragraph 4.3 point four).

    `test_keys` and `ref_keys` are the keys (window_id, node_name) used for the leave-one-out: without them, in P0 every clean row is measured on itself.
    """
    if anchor not in KNOWN_ANCHORS:
        raise ValueError(f"unknown anchor: {anchor}. Known: {KNOWN_ANCHORS}")
    scores = np.asarray(scores, dtype=np.float64)
    diag: dict = {"anchor": anchor, "K": int(K), "alpha": float(alpha),
                  "n_test": int(len(scores)), "n_ref": int(len(Z_ref))}

    # C6: alpha = 0 is the plain lane, bit for bit. It exits BEFORE
    # touching anything, so the identity is guaranteed by the structure and
    # not by an arithmetic that happens to give 1.0.
    if alpha == 0.0:
        diag.update(C6_identical_alpha0=True, C1_cells_not_definite=0,
                    C4_share_outside_cluster=0.0,
                    C5_sufficient_ref=bool(len(Z_ref) >= 20 * K),
                    inert="alpha=0: the lane as it is, identical scores")
        return scores, diag

    # C1 (numerator): the mechanism is a ratio, so the base score
    # must be non-negative. The standardised z of the canonical model
    # (maha_node.py:341) has an undefined sign: there the raw distance is used.
    if scores.size and float(np.nanmin(scores)) < 0.0:
        raise ValueError(
            "negative base score: the ratio is not defined. Pass "
            "the raw distance, not the standardised z (see C1).")

    # The anchor: where the local scale is evaluated. `anchor_rows` are the test
    # rows each anchor comes from, and they serve the leave-one-out by key:
    # without them, the wrong row would be excluded and the anchor would find itself.
    anchor_rows = None
    if anchor == "per_point":
        Z_anc, mapping = Z_test, np.arange(len(Z_test))
        anchor_rows = np.arange(len(Z_test))
    else:
        nodes = np.asarray(test_nodes).astype(str)
        unique, inv = np.unique(nodes, return_inverse=True)
        if anchor == "per_node_quiet":
            # The QUIETEST window of the node: its minimum base
            # score. No label is needed (C8), and the injection does not
            # move it, because it raises some windows and does not lower the minimum:
            # this is what removes self-cancellation by construction.
            rows = np.full(len(unique), -1, dtype=int)
            for k in range(len(unique)):
                where = np.flatnonzero(inv == k)
                rows[k] = int(where[np.argmin(scores[where])])
            Z_anc = Z_test[rows]
            anchor_rows = rows
        else:  # per_node_reference: V20, only as an upper comparison
            if ref_nodes is None:
                raise ValueError("per_node_reference requires ref_nodes")
            nr = np.asarray(ref_nodes).astype(str)
            Z_anc = np.empty((len(unique), Z_ref.shape[1]), dtype=np.float64)
            for k, name in enumerate(unique):
                where = np.flatnonzero(nr == name)
                Z_anc[k] = (np.median(Z_ref[where], axis=0) if where.size
                            else np.median(Z_ref, axis=0))
            diag["V20"] = ("arm under the ban V20: per-node parameter "
                           "in the name-free lane, measured 0.4539 and 0.5088 "
                           "against 0.5528. Comparison, not recommendation.")
        mapping = inv

    # The leave-one-out by KEY. With anchor A3 the point is a centroid and
    # not a real row, so there is nothing to exclude: it is declared.
    if anchor_rows is None or test_keys is None:
        anchor_keys = None
        diag["loo"] = ("no exclusion: the anchor is a centroid, not a "
                       "row of the data" if anchor_rows is None else
                       "no exclusion: keys not passed")
    else:
        anchor_keys = np.asarray(test_keys, dtype=object)[anchor_rows]
        diag["loo"] = "exclusion by key (window_id, node_name)"

    g_anc, exit_anc, nb, ceiling = local_scale(
        Z_anc, Z_ref, s_ref, K,
        exclude=_loo_mask(len(Z_anc), len(Z_ref), anchor_keys, ref_keys))

    # The declared fallback: outside the cluster the local estimate is
    # an extrapolation, and the denominator returns to the global level of the
    # reference. It is counted, not hidden.
    g0 = float(np.median(s_ref)) if len(s_ref) else 1.0
    outside = exit_anc > ceiling
    g_anc = np.where(outside, g0, g_anc)
    diag["calibrated_output_ceiling"] = ceiling

    g = g_anc[mapping]
    exit_ = exit_anc[mapping]

    # C1 (denominator).
    bad = ~np.isfinite(g) | (g <= G_THRESHOLD)
    diag["C1_cells_not_definite"] = int(bad.sum())
    out = np.where(bad, np.nan, scores / np.power(np.maximum(g, G_THRESHOLD),
                                                  alpha))
    # C9: if g is almost constant across the anchors, dividing by g changes
    # no order and the cell is INERT. It is labelled, not averaged.
    q1, q2, q3 = np.quantile(g_anc, [0.25, 0.5, 0.75])
    disp = float((q3 - q1) / max(q2, G_THRESHOLD))
    diag.update(
        C4_share_outside_cluster=float(outside[mapping].mean()),
        C5_sufficient_ref=bool(len(Z_ref) >= 20 * K),
        C9_dispersion_g=disp,
        C9_active=bool(disp >= MIN_DISPERSION),
        C9_outcome="ACTIVE" if disp >= MIN_DISPERSION else "INERT",
        g_median=float(q2), g_global=g0,
        median_output=float(np.median(exit_)),
        n_distinct_anchors=int(len(g_anc)),
    )
    # C3: who the neighbours are. If they are almost all of the same node, the
    # denominator is the per-node divisor and the arm is reclassified.
    if ref_nodes is not None and anchor == "per_point":
        nr = np.asarray(ref_nodes).astype(str)
        same = (nr[nb] == np.asarray(test_nodes).astype(str)[:, None])
        diag["C3_node_same_share"] = float(same.mean())
        diag["C3_draw_floor"] = 1.0 / max(
            len(np.unique(np.asarray(test_nodes).astype(str))), 1)
    return out, diag


def _loo_mask(n_anchors, n_ref, anchor_keys, ref_keys):
    """True where a reference row must not be used for that anchor.

    In P0 the reference is an EXACT prefix of the test (verified: the windows of the pre are 100% in the test), so without this mask the clean row finds itself at distance zero and g(x) becomes the score of x. It is V57.

    `anchor_keys` are the keys (window_id, node_name) OF THE ANCHORS, one per row of Z_anchors, or None where the anchor is not a real row (the centroid of anchor A3): there there is nothing to exclude and it is declared.
    """
    if anchor_keys is None or ref_keys is None:
        return None
    index = {v: i for i, v in enumerate(np.asarray(ref_keys, dtype=object))}
    M = np.zeros((n_anchors, n_ref), dtype=bool)
    for i, v in enumerate(anchor_keys):
        j = index.get(v)
        if j is not None:
            M[i, j] = True
    return M


# ---------------------------------------------------------------------------
# Reading the dataset. No import from the runner: the CSV is read.
# ---------------------------------------------------------------------------

def metric_columns(df: pd.DataFrame) -> list[str]:
    """The columns that are a quantity OF THE NODE, net of the bans."""
    out_cols = set(NON_QUANTITY) | set(MACHINE_COLUMNS) | set(FORBIDDEN_COLUMNS)
    out = []
    for c in df.columns:
        if c in out_cols or any(c.startswith(p) for p in FORBIDDEN_PREFIXES):
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            out.append(c)
    return out


@dataclass
class Run:
    name: str
    target: str
    metrics: list[str]
    Z_ref: np.ndarray
    Z_test: np.ndarray
    ref_keys: np.ndarray
    test_keys: np.ndarray
    ref_nodes: np.ndarray
    test_nodes: np.ndarray
    test_windows: np.ndarray
    anomalous: np.ndarray
    ref_missing: np.ndarray   # observation mask, for condition C2
    notes: dict = field(default_factory=dict)


def _scale_from_reference(Xr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Median and robust scale, from the reference ONLY (Scalatore.adatta)."""
    with np.errstate(invalid="ignore"):
        med = np.nanmedian(Xr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    with np.errstate(invalid="ignore"):
        mad = np.nanmedian(np.abs(Xr - med), axis=0)
    mad = np.where(np.isfinite(mad), mad, 0.0)
    return med, np.where(mad > 1e-12, MAD_SCALE * mad, 1.0)


def _apply(X, med, scale):
    Z = np.where(np.isfinite(X), X, med)
    Z = (Z - med) / scale
    Z[~np.isfinite(Z)] = 0.0
    return Z


def anomalous_windows(window_ids: np.ndarray, interval: str,
                      window_s: float = 10.0) -> np.ndarray:
    """Mask of the windows inside the injection.

    Faithful copy of anomalous_windows() in run_name_free.py:609, including the two traps that file declares: the interval is a STRING and the origin is the FIRST window of the test session, not zero. On the robot first_window_id is 1, 2 or 3 (measured: 2 on blocco140), so floor(seconds/10) without the origin shifts the labels by one to three windows on all robot runs.
    """
    mask = np.zeros(len(window_ids), dtype=bool)
    if not isinstance(interval, str) or "-" not in interval:
        return mask
    a, _, b = interval.partition("-")
    i0 = int(np.floor(float(a) / window_s))
    i1 = int(np.ceil(float(b) / window_s))
    w0 = int(window_ids[0])
    for i, w in enumerate(window_ids):
        if i0 <= (int(w) - w0) < i1:
            mask[i] = True
    return mask


def load_run(dataset: Path, name: str, target: str, protocol: str = "P0",
             embargo: int = EMBARGO, rename: bool = False) -> Run:
    """The two matrices of a run, in the canonical metric space.

    One row = one pair (window, node). The columns are the metrics, the same for every node: the space is name-free by construction, the node name does not enter the matrix.
    """
    meta = json.loads((dataset / protocol / name / "meta.json").read_text())
    dfr = pd.read_csv(dataset / meta["baseline_session"] / "aggregated_000.csv",
                      low_memory=False)
    dft = pd.read_csv(dataset / meta["input_session"] / "aggregated_000.csv",
                      low_memory=False)
    met = [c for c in metric_columns(dfr) if c in set(metric_columns(dft))]
    # The renaming map is ALWAYS built and returned, even
    # when not renaming: check C7 must compare by key, and
    # rebuilding it from the names that survived the filters would give shifted indices.
    all_names = sorted(set(dfr.node_name.astype(str)) | set(dft.node_name.astype(str)))
    renaming_map = {v: f"/node_{(i * 7919) % 100003:06d}"
                    for i, v in enumerate(all_names)}
    if rename:
        # Check C7: new names, without any relation to the old ones, neither by
        # alphabetical order nor by length. If something downstream hooked
        # the name by substring or by suffix (V13), it would show here.
        dfr = dfr.assign(node_name=dfr.node_name.astype(str).map(renaming_map))
        dft = dft.assign(node_name=dft.node_name.astype(str).map(renaming_map))
        target = renaming_map.get(target, target)

    Xr = dfr[met].to_numpy(dtype=np.float64)
    Xt = dft[met].to_numpy(dtype=np.float64)
    med, scale = _scale_from_reference(Xr)
    Zr, Zt = _apply(Xr, med, scale), _apply(Xt, med, scale)
    obs_r = np.isfinite(Xr).mean(axis=1)
    obs_t = np.isfinite(Xt).mean(axis=1)
    vr = obs_r >= FRACTION_MIN_OBSERVED
    vt = obs_t >= FRACTION_MIN_OBSERVED

    wr = dfr.window_id.to_numpy(dtype=np.int64)
    wt = dft.window_id.to_numpy(dtype=np.int64)
    # EMBARGO: in P0 the reference is a prefix of the test, so the boundary
    # is the end of the reference. The tail of the reference is removed.
    if embargo > 0:
        ceiling = np.sort(np.unique(wr))[-embargo] if len(np.unique(wr)) > embargo else -np.inf
        vr = vr & (wr < ceiling)

    nodes_r = dfr.node_name.astype(str).to_numpy()
    nodes_t = dft.node_name.astype(str).to_numpy()
    anom_per_window = anomalous_windows(np.sort(np.unique(wt)),
                                       meta.get("anomaly", {}).get("time_range_seconds", ""))
    d_anom = dict(zip(np.sort(np.unique(wt)).tolist(), anom_per_window.tolist()))
    anom = np.array([d_anom[int(w)] for w in wt], dtype=bool)

    keys = lambda w, n: np.array([f"{int(a)}|{b}" for a, b in zip(w, n)], dtype=object)
    return Run(
        name=name, target=target, metrics=met,
        Z_ref=Zr[vr], Z_test=Zt[vt],
        ref_keys=keys(wr[vr], nodes_r[vr]),
        test_keys=keys(wt[vt], nodes_t[vt]),
        ref_nodes=nodes_r[vr], test_nodes=nodes_t[vt],
        test_windows=wt[vt], anomalous=anom[vt],
        ref_missing=~np.isfinite(Xr[vr]),
        notes={"map_rename": renaming_map,
               "n_metrics": len(met), "embargo": embargo,
               "n_ref_before": int(len(Xr)), "n_ref_after": int(vr.sum()),
               "n_test": int(vt.sum()),
               "ref_windows": int(len(np.unique(wr[vr]))),
               "test_windows": int(len(np.unique(wt[vt]))),
               "anomalous_windows": int(len(np.unique(wt[vt][anom[vt]])))},
    )


def base_score(Z_ref: np.ndarray, Z_test: np.ndarray, seed: int = 0
               ) -> tuple[np.ndarray, np.ndarray]:
    """The score of the CANONICAL model: raw Mahalanobis distance.

    Raw and not standardised, for two reasons, and the second is the most important.
    1. The ratio wants a non-negative numerator (C1), and zk = (d - d_mean)/d_std has an undefined sign.
    2. d_mean and d_std of the single model are the SAME for all nodes (maha_node.py:263 for the fit, 341-345 for the use), so that standardisation is a global affine transformation: inside a window it changes NO order. For localisation it is inert, and removing it loses nothing. The direction of the score is the same: high = more anomalous.
    """
    from sklearn.covariance import LedoitWolf
    lw = LedoitWolf().fit(Z_ref)
    d_ref = np.sqrt(np.maximum(lw.mahalanobis(Z_ref), 0.0))
    d_test = np.sqrt(np.maximum(lw.mahalanobis(Z_test), 0.0))
    return d_test, d_ref


def declared_anchors(Z_ref, s_ref, ref_keys, ref_nodes, seed: int,
                     how_many: int = ANCHORS):
    """Subsample of the reference with the SEED OF THE CELL."""
    if len(Z_ref) <= how_many:
        return Z_ref, s_ref, ref_keys, ref_nodes
    idx = np.sort(np.random.default_rng(seed).choice(len(Z_ref), how_many,
                                                     replace=False))
    return Z_ref[idx], s_ref[idx], ref_keys[idx], ref_nodes[idx]


# ---------------------------------------------------------------------------
# The checks of the conditions.
# ---------------------------------------------------------------------------

def check_C2(r: Run, seed: int = 0, K: int = 10, how_many: int = 600) -> dict:
    """C2: the denominator is not the missingness vector.

    Two measures. The first is the binding one: how much of the squared distance comes from IMPUTED coordinates. The second, the overlap with the neighbours of the binary mask alone, is WEAK evidence and it is declared so: the Hamming distance on 29 bits has thousands of ties, so its first K are a random draw inside the tie, and the count of ties is reported next to it.
    """
    rng = np.random.default_rng(seed)
    n = min(how_many, len(r.Z_ref))
    idx = np.sort(rng.choice(len(r.Z_ref), n, replace=False))
    M = ~r.ref_missing                      # True = observed
    share, ties = [], []
    B = M.astype(np.float64)
    sets_v, sets_m = [], []
    for i in idx:
        d2 = (r.Z_ref[i][None, :] - r.Z_ref) ** 2
        tot = d2.sum(axis=1)
        both = M[i][None, :] & M
        part = np.where(both, d2, 0.0).sum(axis=1)
        good = tot > 0
        share.append(float(np.median(1.0 - part[good] / tot[good])))
        dm = ((B[i][None, :] - B) ** 2).sum(axis=1)
        dv = tot.copy()
        dm[i] = np.inf
        dv[i] = np.inf
        ties.append(int((dm <= np.sort(dm)[K - 1]).sum()))
        sets_v.append(set(np.argsort(dv)[:K].tolist()))
        sets_m.append(set(np.argsort(dm)[:K].tolist()))
    ov = float(np.mean([len(a & b) / K for a, b in zip(sets_v, sets_m)]))
    q = float(np.median(share))
    return {"C2_share_distance_from_imputed": q,
            "C2_overlap_with_mask": ov,
            "C2_median_mask_tie": float(np.median(ties)),
            "C2_reference_rows": int(len(r.Z_ref)),
            "C2_outcome": "PASSES" if (q <= 0.05 and ov <= 0.20) else "FAILED"}


def check_C6(r: Run, seed: int = 0) -> dict:
    """C6: alpha = 0 returns the input scores bit for bit."""
    s_test, s_ref = base_score(r.Z_ref, r.Z_test, seed)
    Za, sa, ka, na = declared_anchors(r.Z_ref, s_ref, r.ref_keys,
                                      r.ref_nodes, seed)
    out, _ = normalise_by_density(s_test, r.Z_test, Za, sa, r.test_nodes,
                                  anchor="per_point", K=10, alpha=0.0,
                                  test_keys=r.test_keys, ref_keys=ka,
                                  ref_nodes=na)
    ok = bool(np.array_equal(out, s_test))
    return {"C6_identical_alpha0": ok, "C6_cells": int(len(s_test)),
            "C6_outcome": "PASSES" if ok else "FAILED"}


def check_C7(dataset: Path, name: str, target: str, seed: int = 0,
             anchor: str = "per_node_quiet", K: int = 10,
             alpha: float = 1.0, protocol: str = "P0") -> dict:
    """C7: renaming invariance, BIT FOR BIT.

    The run is loaded twice, the second time with all nodes renamed, and the two score matrices are compared with np.array_equal. The comparison is by remapped key (window, node), because the renaming changes the alphabetical order and so the order of the rows inside a window: a positional comparison would pass by mistake or fail by mistake.
    """
    def scores(ren: bool):
        r = load_run(dataset, name, target, protocol, rename=ren)
        s_test, s_ref = base_score(r.Z_ref, r.Z_test, seed)
        Za, sa, ka, na = declared_anchors(r.Z_ref, s_ref, r.ref_keys,
                                          r.ref_nodes, seed)
        out, d = normalise_by_density(
            s_test, r.Z_test, Za, sa, r.test_nodes, anchor=anchor, K=K,
            alpha=alpha, test_keys=r.test_keys, ref_keys=ka, ref_nodes=na)
        return r, out, d

    r0, p0, _ = scores(False)
    r1, p1, _ = scores(True)
    # Remapping by KEY: the renaming changes the alphabetical order, and so
    # the order of the rows inside a window. A positional comparison
    # would pass or fail by mistake.
    mapping = r0.notes["map_rename"]
    k0 = np.array([f"{int(w)}|{mapping[n]}" for w, n in
                   zip(r0.test_windows, r0.test_nodes)], dtype=object)
    s0 = pd.Series(p0, index=k0).sort_index()
    s1 = pd.Series(p1, index=r1.test_keys).sort_index()
    aligned = s0.index.equals(s1.index)
    if not aligned:
        return {"C7_outcome": "FAILED", "C7_reason":
                "the two runs do not have the same keys: "
                f"{len(s0)} against {len(s1)}"}
    a, b = s0.to_numpy(), s1.to_numpy()
    different = int(np.sum(~((a == b) | (np.isnan(a) & np.isnan(b)))))
    return {"C7_cells": int(len(a)), "C7_different_cells": different,
            "C7_identical_bit_per_bit": different == 0,
            "C7_outcome": "PASSES" if different == 0 else "FAILED"}


# ---------------------------------------------------------------------------
# The subcommands.
# ---------------------------------------------------------------------------

def _targets(dataset: Path, protocol: str) -> dict[str, str]:
    """The culprit of every run. It is in the manifest, not in meta.json.

    In the manifest the field is there for the production nodes and not for the probes: for those the name is taken from the name of the run. The leading slash is always added, as in the node_name.
    """
    man = json.loads((dataset / "manifest.json").read_text())
    out = {}
    for name in sorted(p.name for p in (dataset / protocol).iterdir() if p.is_dir()):
        b = None
        for key in ("target_name", "target", "target_node"):
            v = (man.get("runs", {}) or {}).get(name, {}).get(key) if isinstance(
                man.get("runs"), dict) else None
            if v:
                b = v
                break
        out[name] = b if not b else (b if b.startswith("/") else "/" + b)
    return out


def _run_list(dataset: Path, protocol: str, chosen, without_sealed: bool,
              targets: dict) -> list[tuple[str, str]]:
    all_runs = sorted(p.name for p in (dataset / protocol).iterdir() if p.is_dir())
    if chosen:
        all_runs = [r for r in all_runs if r in set(chosen)]
    if without_sealed:
        all_runs = [r for r in all_runs if not PN.is_sealed(r, dataset)]
    out = []
    for r in all_runs:
        b = targets.get(r)
        if not b:
            continue
        out.append((r, b))
    return out


def cmd_probe(args) -> int:
    """The internal state of the mechanism, run by run. No verdict metric.

    It prints what the conditions ask, and two quantities that say whether the mechanism has anything to catch:
      Sp(g, level)  how much the local scale resembles, in rank, the node's own level computed WITH THE NAME. High means that the geometry has rebuilt the memory of the node without reading its name.
      Sp(s, level)  the same thing for the base score. High means that the plain score IS largely an identifier, which is the reason for all of this.
    """
    from scipy.stats import spearmanr
    ds = args.dataset
    tgt = _targets(ds, args.protocol)
    if args.targets_from:
        tgt = {l.split("|")[0]: l.split("|")[1].strip()
               for l in Path(args.targets_from).read_text().splitlines() if "|" in l}
    run = _run_list(ds, args.protocol, args.run, args.without_sealed, tgt)
    print(f"# M2 probe: {len(run)} runs, protocol {args.protocol}, "
          f"seed {args.seed}, K {args.K}, anchor {args.anchor}, alpha {args.alpha}")
    print(f"# anchors {args.anchors}, embargo {args.embargo}, exit ceiling = "
          f"quantile {EXIT_QUANTILE} of the reference on itself, "
          f"floor {MIN_EXIT_CEILING}")
    header = (f"{'run':46s} {'met':>3s} {'ref':>6s} {'test':>6s} {'Sp(g,liv)':>9s} "
              f"{'Sp(s,liv)':>9s} {'C3qsn':>6s} {'C4fuo':>6s} {'C9disp':>6s} "
              f"{'C1nd':>5s} {'s_a/s_p':>7s} {'g_a/g_p':>7s}")
    print(header)
    rows = []
    for name, b in run:
        t0 = time.time()
        try:
            r = load_run(ds, name, b, args.protocol, embargo=args.embargo)
            s_test, s_ref = base_score(r.Z_ref, r.Z_test, args.seed)
            Za, sa, ka, na = declared_anchors(r.Z_ref, s_ref, r.ref_keys,
                                              r.ref_nodes, args.seed, args.anchors)
            _, d = normalise_by_density(
                s_test, r.Z_test, Za, sa, r.test_nodes, anchor="per_point",
                K=args.K, alpha=args.alpha, test_keys=r.test_keys,
                ref_keys=ka, ref_nodes=na)
            g, exit_, _, ceiling = local_scale(
                r.Z_test, Za, sa, args.K,
                _loo_mask(len(r.Z_test), len(Za), r.test_keys, ka))
            lev = pd.Series(sa).groupby(na).median()
            lev_t = pd.Series(r.test_nodes).map(lev).to_numpy(dtype=float)
            ok = np.isfinite(lev_t)
            m = r.test_nodes == r.target
            sa_sp = float(spearmanr(g[ok], lev_t[ok]).statistic)
            ss_sp = float(spearmanr(s_test[ok], lev_t[ok]).statistic)
            rs = rg = np.nan
            if m.any() and (m & r.anomalous).any() and (m & ~r.anomalous).any():
                rs = float(np.median(s_test[m & r.anomalous]) /
                           max(np.median(s_test[m & ~r.anomalous]), 1e-12))
                rg = float(np.median(g[m & r.anomalous]) /
                           max(np.median(g[m & ~r.anomalous]), 1e-12))
            row = dict(run=name, target_name=r.target, met=len(r.metrics),
                       n_ref=r.notes["n_ref_after"], n_test=r.notes["n_test"],
                       sp_g_liv=sa_sp, sp_s_liv=ss_sp,
                       C3_node_same_share=d.get("C3_node_same_share", np.nan),
                       C4_outside=d["C4_share_outside_cluster"],
                       # C4 as the check wants it: CLEAN cells ONLY. Here
                       # the label is used, but only to VERIFY: the
                       # mechanism never sees it (C8).
                       C4_outside_clean=float((exit_[~r.anomalous] > ceiling).mean()),
                       ceiling=ceiling,
                       C1_non_definite=d["C1_cells_not_definite"],
                       C9_dispersion=d["C9_dispersion_g"],
                       C9_outcome=d["C9_outcome"],
                       C5_ok=d["C5_sufficient_ref"],
                       ratio_s=rs, ratio_g=rg,
                       gain=(rs / rg if np.isfinite(rs) and rg else np.nan),
                       seconds=round(time.time() - t0, 1))
            rows.append(row)
            print(f"{name:46s} {row['met']:3d} {row['n_ref']:6d} "
                  f"{row['n_test']:6d} {sa_sp:9.4f} {ss_sp:9.4f} "
                  f"{row['C3_node_same_share']:6.3f} "
                  f"{row['C4_outside_clean']:6.3f} "
                  f"{row['C9_dispersion']:6.3f} "
                  f"{row['C1_non_definite']:5d} {rs:7.3f} {rg:7.3f}")
        except Exception as e:                       # noqa: BLE001
            print(f"{name:46s} FAILED {type(e).__name__}: {e}")
            rows.append(dict(run=name, error=f"{type(e).__name__}: {e}"))
    if args.out:
        pd.DataFrame(rows).to_csv(args.out, index=False)
        print(f"\nwritten {args.out}")
    D = pd.DataFrame([r for r in rows if "error" not in r])
    if len(D):
        print(f"\n--- summary over {len(D)} runs ---")
        for c in ("sp_g_liv", "sp_s_liv", "C3_node_same_share", "C4_outside",
                  "C4_outside_clean", "C9_dispersion", "ceiling", "ratio_s",
                  "ratio_g", "gain"):
            v = D[c].dropna()
            if len(v):
                print(f"{c:22s} min {v.min():8.3f} median {v.median():8.3f} "
                      f"max {v.max():8.3f}")
        print(f"\nruns with a STILL NUMERATOR (s_a/s_p <= 1.02): "
              f"{int((D.ratio_s <= 1.02).sum())}/{int(D.ratio_s.notna().sum())}"
              "  <- on these no normalisation of the score can do anything")
        print(f"runs with SELF-CANCELLATION (gain < 1.00): "
              f"{int((D.gain < 1.0).sum())}/{int(D.gain.notna().sum())}")
        print(f"C1 undefined cells in total: {int(D.C1_non_definite.sum())}")
        print(f"C3: median share of neighbours of the same node "
              f"{D.C3_node_same_share.median():.3f}; reclassification "
              f"threshold 0.90")
        n4 = int((D.C4_outside_clean > 0.15).sum())
        print(f"C4: runs beyond 0.15 of clean cells outside the cluster "
              f"{n4}/{len(D)}  ->  {'FAILED' if n4 else 'nessuna FALLITA'}")
        n9 = int((D.C9_outcome == "INERT").sum())
        print(f"C9: INERT runs, that is with an almost constant denominator "
              f"(IQR/median < {MIN_DISPERSION}): {n9}/{len(D)}"
              "  <- on these the mechanism changes no order")
    return 0


def cmd_rename(args) -> int:
    tgt = _targets(args.dataset, args.protocol)
    if args.targets_from:
        tgt = {l.split("|")[0]: l.split("|")[1].strip()
               for l in Path(args.targets_from).read_text().splitlines() if "|" in l}
    outcomes = []
    for name in (args.run or list(tgt)[:1]):
        for anchor in (args.anchor,) if args.anchor != "all" else KNOWN_ANCHORS:
            e = check_C7(args.dataset, name, tgt.get(name, ""), args.seed,
                         anchor, args.K, args.alpha, args.protocol)
            e.update(run=name, anchor=anchor)
            outcomes.append(e)
            print(f"{name:46s} {anchor:22s} {e['C7_outcome']:8s} "
                  f"cells {e.get('C7_cells', 0)} different "
                  f"{e.get('C7_different_cells', '?')}")
    return 0 if all(e["C7_outcome"] == "PASSES" for e in outcomes) else 1


def cmd_floor(args) -> int:
    tgt = _targets(args.dataset, args.protocol)
    if args.targets_from:
        tgt = {l.split("|")[0]: l.split("|")[1].strip()
               for l in Path(args.targets_from).read_text().splitlines() if "|" in l}
    ok = True
    for name in (args.run or list(tgt)[:1]):
        r = load_run(args.dataset, name, tgt.get(name, ""), args.protocol,
                     embargo=args.embargo)
        e = check_C6(r, args.seed)
        e.update(check_C2(r, args.seed, args.K))
        ok &= (e["C6_outcome"] == "PASSES" and e["C2_outcome"] == "PASSES")
        print(f"{name:46s} C6 {e['C6_outcome']:8s} ({e['C6_cells']} cells)  "
              f"C2 {e['C2_outcome']:8s} imputed_share "
              f"{e['C2_share_distance_from_imputed']:.4f} overlap "
              f"{e['C2_overlap_with_mask']:.4f} mask_ties "
              f"{e['C2_median_mask_tie']:.0f}")
    return 0 if ok else 1


def cmd_cells(args) -> int:
    """The normalised scores, cell by cell, over the whole declared grid.

    It writes a CSV per (run, seed, anchor, K, alpha) with the base score and the normalised one for each pair (window, node), plus the diagnostics of the conditions. The verdict metrics are NOT computed here.
    """
    tgt = _targets(args.dataset, args.protocol)
    if args.targets_from:
        tgt = {l.split("|")[0]: l.split("|")[1].strip()
               for l in Path(args.targets_from).read_text().splitlines() if "|" in l}
    run = _run_list(args.dataset, args.protocol, args.run,
                    args.without_sealed, tgt)
    anchors = KNOWN_ANCHORS if args.anchor == "all" else (args.anchor,)
    Ks = K_GRID if args.K == 0 else (args.K,)
    alphas = ALPHA_GRID if args.alpha < 0 else (args.alpha,)
    seeds = SEEDS if args.seed < 0 else (args.seed,)
    cells, diag = [], []
    for name, b in run:
        r = load_run(args.dataset, name, b, args.protocol, embargo=args.embargo)
        for seed in seeds:
            s_test, s_ref = base_score(r.Z_ref, r.Z_test, seed)
            Za, sa, ka, na = declared_anchors(r.Z_ref, s_ref, r.ref_keys,
                                              r.ref_nodes, seed, args.anchors)
            for anc in anchors:
                for K in Ks:
                    for al in alphas:
                        t0 = time.time()
                        out, d = normalise_by_density(
                            s_test, r.Z_test, Za, sa, r.test_nodes, anchor=anc,
                            K=K, alpha=al, test_keys=r.test_keys,
                            ref_keys=ka, ref_nodes=na)
                        d.update(run=name, target_name=r.target, seed=seed,
                                 seconds=round(time.time() - t0, 2),
                                 **{k: v for k, v in r.notes.items()})
                        diag.append(d)
                        if args.scores:
                            cells.append(pd.DataFrame({
                                "run": name, "seed": seed, "anchor": anc,
                                "K": K, "alpha": al,
                                "window": r.test_windows,
                                "node": r.test_nodes,
                                "target_name": (r.test_nodes == r.target).astype(int),
                                "anomalous": r.anomalous.astype(int),
                                "base_score": s_test,
                                "normalized_score": out}))
                        print(f"{name[:40]:40s} seed {seed:4d} {anc:22s} K {K:3d} "
                              f"alpha {al:4.2f}  C1 {d['C1_cells_not_definite']:4d}  "
                              f"C4 {d['C4_share_outside_cluster']:.3f}  "
                              f"{d['seconds']:6.2f}s")
    pd.DataFrame(diag).to_csv(args.out, index=False)
    print(f"written {args.out}")
    if args.scores and cells:
        pd.concat(cells, ignore_index=True).to_csv(args.scores, index=False)
        print(f"written {args.scores}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fun in (("dummy_node", cmd_probe), ("rename", cmd_rename),
                      ("floor", cmd_floor), ("cells", cmd_cells)):
        p = sub.add_parser(name)
        p.add_argument("--dataset", required=True, type=Path)
        p.add_argument("--protocol", default="P0")
        p.add_argument("--run", nargs="*", default=None)
        p.add_argument("--seed", type=int, default=0,
                       help="-1 for all eight frozen seeds")
        p.add_argument("--K", type=int, default=10,
                       help="0 for the whole declared grid")
        p.add_argument("--alpha", type=float, default=1.0,
                       help="negative for the whole declared grid")
        p.add_argument("--anchor", default="per_node_quiet",
                       choices=(*KNOWN_ANCHORS, "all"))
        p.add_argument("--anchors", type=int, default=ANCHORS)
        p.add_argument("--embargo", type=int, default=EMBARGO)
        p.add_argument("--without-sealed", action="store_true",
                       dest="without_sealed")
        p.add_argument("--targets-from", default=None, dest="targets_from",
                       help="file with lines run|/node, if the manifest does not have them")
        p.add_argument("--out", type=Path, default=None)
        p.add_argument("--scores", type=Path, default=None)
        p.set_defaults(fun=fun)
    args = ap.parse_args(argv)
    if args.cmd == "cells" and args.out is None:
        ap.error("cells requires --out")
    return args.fun(args)


if __name__ == "__main__":
    sys.exit(main())
