"""Test bench for the Slow Drift level (L3): one task, one interface, eight comparable models.

##############################################################
# WHY IT EXISTS                                              #
##############################################################
L2 has a zoo of nine models, a grid of protocols and a null control. L3 had
nothing: a single hand-made construction, with no competitors. A construction
with no competitors is not a result, it is a claim.

And there is a technical reason why real models have a chance here that they
did not have on L2. On L2 the reference is the baseline of the single run, 52
windows against 1482 columns: ratio 0.035, under-determined by a factor of
thirty. On L3 the task is different and so is the training material: the model
learns what the normal TEMPORAL EVOLUTION of any node looks like, pooling all
the nodes of all the clean sessions. That is 68 nodes by 2725 windows, about
185 thousand node-windows. That is a regime in which a sequential model is
defensible.

##############################################################
# THE TASK, DEFINED ONCE                                     #
##############################################################
Input      a sliding window of W steps of the M metrics of ONE node, that is a
           (W, M) tensor.
Output     a score, higher = more anomalous.
Truth      in the run there is one node that degrades slowly and we know which;
           the level must flag it INSIDE the segment and stay silent before.

A model that gets the window right but the node wrong has not solved the
problem: localisation is part of the task, not an extra.

##############################################################
# THE ABLATION THAT IS THE SCIENTIFIC QUESTION               #
##############################################################
Every model is evaluated TWICE, with the same training and the same protocol,
on two representations of the input:

  "raw"      the node's window as it is
  "tied"     (peers) the node's window MINUS the median, computed at every
             step across all nodes on the same metric

The second removes the common mode, that is the drift of the machine. It is
measured on the data: the score rises by itself by +0.371 during the clean part
of a run while the fault adds +0.259, ratio 0.70.

It separates two explanations that otherwise stay confused: does a model win
because its architecture is better, or only because it looks at the peers? If
the gap between "raw" and "tied" is large for everyone, the credit goes to
the representation. If a model holds up on "raw" too, the credit is its own.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# Thirty steps are five minutes: enough for a ramp at +3%/min to build up
# fifteen points inside the window, and short enough to leave detection
# margin on a twenty-minute ramp.
WINDOW_STEPS = 30
STRIDE = 5           # window stride, in steps
MIN_NODE_WINDOWS = 32


@dataclass
class Sample:
    """One sliding window of one node (a bench sample).

    The class name and the field names are an on-disk interface: lists of
    Campione are pickled into the bench files.
    """
    x: np.ndarray            # (W, M)
    run: str
    node: str                # node name
    end: int                # index of the last time window
    y: int                   # 1 if inside the fault segment AND on the culprit node


class Dataset3:
    """Builds the bench tensors, for training and for evaluation."""

    def __init__(self, metrics: list[str], w: int = WINDOW_STEPS, stride: int = STRIDE):
        # `w` and `stride` are read by data/build_campaign_bench.py
        self.metrics = list(metrics)
        self.w = int(w)
        self.stride = int(stride)

    # ------------------------------------------------------------------
    def _node_matrix(self, df: pd.DataFrame) -> tuple[np.ndarray, list[str], np.ndarray]:
        """From a long CSV to a (nodes, time, metrics) tensor, plus the time axis."""
        df = df[df["node_name"].notna()].copy()
        windows = np.sort(df["window_id"].unique())
        nodes = sorted(df["node_name"].unique())
        idx_w = {w: i for i, w in enumerate(windows)}
        idx_n = {n: i for i, n in enumerate(nodes)}
        t = np.full((len(nodes), len(windows), len(self.metrics)), np.nan, dtype=np.float32)
        columns = [c for c in self.metrics if c in df.columns]
        sub = df[["node_name", "window_id"] + columns]
        for row in sub.itertuples(index=False):
            i = idx_n[row.node_name]
            j = idx_w[row.window_id]
            for k, c in enumerate(columns):
                v = getattr(row, c, np.nan)
                if v is not None and np.isfinite(v):
                    t[i, j, self.metrics.index(c)] = v
        return t, nodes, windows

    # ------------------------------------------------------------------
    @staticmethod
    def _subtract_peers(t: np.ndarray) -> np.ndarray:
        """Subtracts, at every instant and for every metric, the median across nodes.

        This is the "tied" (peers) representation. It removes what is common to
        the whole machine and leaves only whoever breaks away from the group.
        """
        med = np.nanmedian(t, axis=0, keepdims=True)
        return t - med

    # ------------------------------------------------------------------
    @staticmethod
    def _robust_scale(t: np.ndarray, ref: int | None = None) -> np.ndarray:
        """Median and MAD per metric, computed over the whole tensor.

        The metrics span five orders of magnitude: without this, any distance
        or reconstruction error is dominated by rss_mb_mean.

        With `ref` = n the two statistics are
        estimated on the first n time windows only, t[:, :n, :], and applied
        to the whole tensor. Estimated on the whole evaluation session they saw
        the fault and the future: on a
        ramp the MAD widens exactly where the culprit rises, and the
        standardised deviation shrinks by itself. With ref=None the computation
        is the previous one, line for line, for every other caller.
        """
        if ref is not None and int(ref) < 1:
            raise ValueError(f"the scale reference must be at least 1: {ref}")
        flat = (t if ref is None else t[:, :int(ref), :]).reshape(-1, t.shape[-1])
        med = np.nanmedian(flat, axis=0)
        mad = np.nanmedian(np.abs(flat - med), axis=0)
        scale = np.where(mad > 1e-9, 1.4826 * mad, 1.0)
        return (t - med) / scale

    # ------------------------------------------------------------------
    def windows_of(self, t: np.ndarray, nodes: list[str], windows: np.ndarray,
                   run: str, culprit: str | None,
                   interval: tuple[int, int] | None) -> list[Sample]:
        """Cuts the tensor into sliding windows, one per node and per instant."""
        out: list[Sample] = []
        n_t = t.shape[1]
        if n_t < self.w:
            return out
        for i, node in enumerate(nodes):
            series = t[i]
            # A node that lives fewer than MIN_NODE_WINDOWS windows does not
            # have enough history for a sliding window to mean anything.
            alive = np.isfinite(series).any(axis=1)
            if alive.sum() < MIN_NODE_WINDOWS:
                continue
            for end in range(self.w - 1, n_t, self.stride):
                x = series[end - self.w + 1:end + 1]
                if not np.isfinite(x).any():
                    continue
                y = 0
                if culprit and interval and node.endswith(culprit.lstrip("/")):
                    if interval[0] <= int(windows[end]) <= interval[1]:
                        y = 1
                out.append(Sample(np.nan_to_num(x, nan=0.0), run, node,
                                    int(windows[end]), y))
        return out

    # ------------------------------------------------------------------
    def prepare(self, csv_paths: list[Path], run: str,
                culprit: str | None = None,
                interval: tuple[int, int] | None = None,
                representation: str = "peer_relative",
                scale_ref: int | None = None,
                diagnostics: dict | None = None,
                edges: str | None = None,
                external_scale: tuple | None = None) -> list[Sample]:
        """From CSV to sliding windows, with the session's robust scale.

        The method names (prepara, scale_of) and their keyword arguments are
        kept: the bench builders call them by name. `culprit` is the culprit
        node, `interval` the fault interval in window_id, `representation`
        is "tied" (peers) or "raw", `external_scale` the (median,
        scale) per metric of another session, from scale_of. The messages of
        the ValueError raised here, in scale_of and in _robust_scale are written by
        the campaign bench builder into the failed cells of the composition.
        into the failed cells of the composition.

        screening, two new arguments, off by default.
        `scale_ref` passes to _robust_scale the number of initial windows on
        which to estimate median and MAD. `diagnostics`, if it is a dict, is
        filled with the windows the scale saw and with the nodes seen, so that
        whoever builds the bench can write in the trace on which windows the
        scale was estimated and check that the fault lies outside them,
        without rereading the CSV. With the two defaults the result is the
        previous one, sample by sample.

        With `edges` (the yardstick of the launch meter): with
        `edges` = "min_and_max" the rows with the minimum and maximum window_id
        of the session are removed, with "min_only" (the __pre sessions, whose
        last window_id is a cut and not an edge) only the minimum. They are
        removed on the long CSV, before the matrix, the scale and the windows,
        and the window_id values stay as they are: no second renumbering, the
        labels do not shift. Downstream effect: the scale with scale_ref is
        estimated on windows w0+1 .. w0+scale_ref. With edges=None (the
        default) nothing changes.
        """
        df = pd.concat([pd.read_csv(p) for p in csv_paths], ignore_index=True)
        if edges is not None:
            if edges not in ("min_and_max", "min_only"):
                raise ValueError(f"bordi sconosciuto: {edges}")
            # Min and max over all the rows of the session read
            w_all = pd.to_numeric(df["window_id"], errors="coerce").dropna()
            if w_all.empty:
                raise ValueError(f"{run}: no window_id in the session")
            w0, w1 = int(w_all.min()), int(w_all.max())
            removed = [w0] if edges == "min_only" else sorted({w0, w1})
            df = df[~df["window_id"].isin(removed)].reset_index(drop=True)
            if diagnostics is not None:
                diagnostics["edges"] = edges
                diagnostics["w0_original"] = w0
                diagnostics["w1_original"] = w1
                diagnostics["window_id_removed"] = [int(x) for x in removed]
        t, nodes, windows = self._node_matrix(df)
        if representation == "peer_relative":
            t = self._subtract_peers(t)
        if diagnostics is not None:
            n_t = len(windows)
            n_ref = n_t if scale_ref is None else min(int(scale_ref), n_t)
            diagnostics["n_windows"] = int(n_t)
            diagnostics["nodes_seen"] = len(nodes)
            diagnostics["scale_windows"] = (
                [int(windows[0]), int(windows[n_ref - 1])] if n_ref else None)
            # A metric with no finite value in the reference but with values
            # afterwards comes out of the scale as NaN and then as zero from
            # nan_to_num: the session loses it silently. It is written here, by
            # name, instead of being discovered from the numbers.
            inside = np.isfinite(t[:, :n_ref, :]).any(axis=(0, 1))
            anywhere = np.isfinite(t).any(axis=(0, 1))
            diagnostics["metrics_without_reference"] = [
                m for m, d, o in zip(self.metrics, inside, anywhere) if o and not d]
        if external_scale is not None:
            # Median and
            # MAD per metric estimated on ANOTHER session (the baseline of the
            # P1 meta, scale_of) and applied to this one. Off by default.
            if scale_ref is not None:
                raise ValueError("external_scale and scale_ref together")
            med, scale = (np.asarray(x, dtype=float) for x in external_scale)
            if med.shape != (t.shape[-1],) or scale.shape != (t.shape[-1],):
                raise ValueError(f"external_scale for {med.shape} metrics, the session has {t.shape[-1]}")
            if diagnostics is not None:
                diagnostics["scale_windows"] = None
                diagnostics["external_scale"] = True
            return self.windows_of((t - med) / scale, nodes, windows, run, culprit, interval)
        t = self._robust_scale(t, scale_ref)
        return self.windows_of(t, nodes, windows, run, culprit, interval)

    def scale_of(self, csv_paths: list[Path], representation: str = "peer_relative",
                 edges: str | None = None) -> tuple:
        """(P1 of the Slow Drift): (median, scale)
        per metric of a whole session, with the same reading, the same edges,
        the same representation and the same formula as _robust_scale (MAD x
        1.4826, 1 where the MAD is zero), to pass to prepara(external_scale=)."""
        df = pd.concat([pd.read_csv(p) for p in csv_paths], ignore_index=True)
        if edges is not None:
            if edges not in ("min_and_max", "min_only"):
                raise ValueError(f"bordi sconosciuto: {edges}")
            w = pd.to_numeric(df["window_id"], errors="coerce").dropna()
            removed = [int(w.min())] if edges == "min_only" else sorted({int(w.min()), int(w.max())})
            df = df[~df["window_id"].isin(removed)].reset_index(drop=True)
        t, _nodes, _windows = self._node_matrix(df)
        if representation == "peer_relative":
            t = self._subtract_peers(t)
        flat = t.reshape(-1, t.shape[-1])
        med = np.nanmedian(flat, axis=0)
        mad = np.nanmedian(np.abs(flat - med), axis=0)
        return med, np.where(mad > 1e-9, 1.4826 * mad, 1.0)


# ----------------------------------------------------------------------
# The interface every model must respect. Three methods, nothing else.
# ----------------------------------------------------------------------
class SlowDriftModel:
    """Minimal contract. A model that does not respect it does not enter the bench.

    `name` (the registry name) and `training_serve` (whether fit() must
    be called) are read by name by pipeline/evaluate_slow_drift.py.
    """

    name = "abstract"
    training_serve = True

    def fit(self, x: np.ndarray) -> None:
        """x has shape (N, W, M) and contains ONLY clean windows."""
        raise NotImplementedError

    def score(self, x: np.ndarray) -> np.ndarray:
        """Returns (N,), higher = more anomalous."""
        raise NotImplementedError


def threshold_from_clean(clean_scores: np.ndarray, quantile: float = 0.999) -> float:
    """Threshold chosen ONLY on clean data never seen in training.

    The quantile is high on purpose: the bench evaluates 68 nodes for tens of
    instants per run, so the number of trials per run is in the hundreds and a
    99% threshold would produce a few alarms per run by construction.
    """
    v = clean_scores[np.isfinite(clean_scores)]
    if v.size == 0:
        return np.inf
    return float(np.quantile(v, quantile))
