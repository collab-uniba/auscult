"""M15. LIGHT ADAPTATION on top of frozen M14: the network is not touched.

The light adaptation on the clean stretch of the run. The research says why it is worth trying and why it must be light:
  - the effects above 0.08 in the group of few-data methods come ONLY from adapting versus not adapting (AnoTransfer 0.197 on WSD, LARA 0.015-0.049 F1 with about 1,500 retrained numbers, sec. 3);
  - comparing scores across contexts costs 0.23 AUPRC on a public benchmark (sec. 2 point 5): a score that means the same on every node is exactly what a shared network does not guarantee;
  - every result on a new machine we have read uses data of the new machine at least for calibration (sec. 2 point 4). Here the data of the new machine is a single one: the reference of the judged run.

WHY IT IS NEEDED, MEASURED ON M14: on the validation of C2_robot the rank correlation between the raw error of M14 and the number of observed columns of the window is 0.72-0.75 (0.27 on C1). The robot has nodes with 2 to 29 columns, and those with the noisy columns (cb_max_us, r_max_p95) err more in every window: the raw score orders the nodes by their column pattern, which is gate G2 of M12. Scaling the error per column is not enough (0.65-0.77, tried): a scale PER NODE is needed, and a per-node scale learned in training would be a name in disguise (CONTRATTO V05). Estimated on the reference of the judged run, instead, it is the allowed side (V03: the reference built from the data of the node itself at decision time).

THE TWO VARIANTS, and neither reads beyond the 30 reference windows:
  ritaratura  the M14 score of each node, standardised with median and MAD of the scores of the same node on the 30 reference windows of the run. Zero learned parameters: it is the idea of M7 (each node against its own clean history) applied to the error of the network instead of the raw metric.
  affine      a scale and a shift per node and per column on the input of the network, a few gradient steps on the sequences of the 30 reference windows, network frozen. It is the affine correction a la LARA. BOUNDED on purpose: scale between 1/2 and 2, shift within 2 MAD units, penalty towards the identity. An autoencoder reconstructs its own input, and a free affine would find the trivial solution, squashing everything onto a constant the network reconstructs perfectly, erasing the fault together with the noise.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ros2_anomaly.detectors.name_free.mechanisms import M14_shared_network as M14   # noqa: E402

VERSION = "M15.1 2026-10-21"

VARIANTS = ("recalibration", "affine")
DEFAULT = {"variant": "recalibration", "steps_affine": 25, "lr_affine": 0.05,
           "affine_penalty": 1.0}

#: How many of the 30 reference windows must have a score for
#: the node to be recalibrated. Below 10 the MAD is noise, and the node comes out without
#: a score instead of with an invented one.
MIN_REF_RECALIBRATION = 10
#: The floor of the node scale. A node with few almost constant columns
#: has reference errors all equal and MAD zero: without a floor the first
#: different decimal would be worth infinity. Two terms: a tenth of the level of the
#: node, and a twentieth of the median error of the network on the held-out
#: boots, which is the scale of the network and not of a node.
REL_FLOOR_RECALIBRATION = 0.1
GLOBAL_FLOOR = 0.05

#: The limits of the affine, in the units of the normalised input.
#: The base penalty is 1.0 and not 0.1 because of a structural measurement, without
#: labels, on the first validation run of C1: with 0.1 and 25
#: steps 47% of the cells (node, column) ended with the scale at the limit of
#: 1/2, that is the adaptation compressed the signal up to the edge; with 1.0
#: 14%, with 10 none. Light means that the limit almost never works.
LOG_SCALE_LIMIT = float(np.log(2.0))
SHIFT_LIMIT = 2.0


def resolve(own: dict) -> dict:
    q = dict(DEFAULT)
    q.update(own)
    q = {"variant": str(q["variant"]), "steps_affine": int(q["steps_affine"]),
         "lr_affine": float(q["lr_affine"]),
         "affine_penalty": float(q["affine_penalty"])}
    if q["variant"] not in VARIANTS:
        raise ValueError(f"variant {q['variant']!r}: allowed {VARIANTS}")
    if q["steps_affine"] < 1 or q["lr_affine"] <= 0 or q["affine_penalty"] < 0:
        raise ValueError(f"steps_affine >= 1, lr_affine > 0, penalita >= 0: {q}")
    return q


def prepare_cell(dataset: Path, protocol: str, *, training_run: list[str],
                  seed: int, device: str = "auto", **hyper) -> dict:
    """M14 trained once; the adaptation happens afterwards, run by run."""
    hyper = dict(hyper)
    own = {k: hyper.pop(k) for k in list(hyper) if k in DEFAULT}
    q = resolve(own)
    state = M14.prepare_cell(dataset, protocol,
                              training_run=training_run, seed=seed,
                              device=device, **hyper)
    state["mechanism"] = "M15"
    state["version"] = f"{VERSION} on {M14.VERSION}"
    state["m15"] = q
    # The parameters learned per cell stay those of M14. The affine adapts
    # 2 x columns per node on the judged run, and they are declared separately because
    # their denominator is the reference of that node, not the rows.
    state["n_adapted_parameters_per_node"] = (2 * len(state["columns"])
                                              if q["variant"] == "affine" else 0)
    return state


# ======================================================================
# THE RECALIBRATION
# ======================================================================

def standardise_per_node(e: np.ndarray, nodes: list, er: np.ndarray,
                         nodes_r: list, state: dict) -> tuple[np.ndarray, dict]:
    """(e - median of the node) / scale of the node, both on its reference.

    The name serves ONLY to find the reference rows of the same node in the same run: no number crosses a run tied to a name.
    """
    ref = pd.DataFrame({"n": np.asarray(nodes_r, dtype=object), "e": er})
    ref = ref[np.isfinite(ref["e"].to_numpy(dtype=float))]
    floor = GLOBAL_FLOOR * float(state["stop_median_error"])
    centre, scale = {}, {}
    for n, v in ref.groupby("n", sort=True)["e"]:
        v = v.to_numpy(dtype=float)
        if v.size < MIN_REF_RECALIBRATION:
            continue
        m = float(np.median(v))
        d = 1.4826 * float(np.median(np.abs(v - m)))
        centre[n] = m
        scale[n] = max(d, REL_FLOOR_RECALIBRATION * abs(m), floor)
    c = np.array([centre.get(n, np.nan) for n in nodes], dtype=float)
    s = np.array([scale.get(n, np.nan) for n in nodes], dtype=float)
    with np.errstate(invalid="ignore"):
        p = (np.asarray(e, dtype=float) - c) / s
    without = len(set(nodes) - set(centre))
    return p, {"variant": "recalibration", "recalibrated_nodes": len(centre),
               "nodes_without_recalibration": without}


def _recalibration(state: dict, g: dict) -> tuple[np.ndarray, dict]:
    net, dev = state["network"], state["device"]
    e = M14.errors(net, g["X"], g["M"], dev)
    er = M14.errors(net, g["Xr"], g["Mr"], dev)
    return standardise_per_node(e, g["nodes"], er, g["nodes_r"], state)


# ======================================================================
# THE AFFINE
# ======================================================================

def _transform(x: torch.Tensor, m: torch.Tensor, s: torch.Tensor,
               b: torch.Tensor) -> torch.Tensor:
    """x' = clip(exp(s) x + b) on the observed cells; holes stay holes."""
    return torch.clamp(x * torch.exp(s)[:, None, :] + b[:, None, :],
                       -M14.CLIP, M14.CLIP) * m


def _affine_errors(net, X: np.ndarray, M: np.ndarray, idx: np.ndarray,
                   S: torch.Tensor, B: torch.Tensor, dev: str,
                   chunk: int = 65536) -> np.ndarray:
    """The error of the last window, in the adapted space of the node."""
    out = []
    with torch.no_grad():
        for k in range(0, len(X), chunk):
            x = torch.from_numpy(X[k:k + chunk]).to(dev)
            m = torch.from_numpy(M[k:k + chunk].astype(np.float32)).to(dev)
            i = torch.as_tensor(idx[k:k + chunk], device=dev)
            xa = _transform(x, m, S[i], B[i])
            xh, _ = net(xa, m)
            num = (((xh[:, -1] - xa[:, -1]) ** 2) * m[:, -1]).sum(1)
            den = m[:, -1].sum(1)
            out.append(torch.where(den > 0, num / den.clamp_min(1.0),
                                   torch.full_like(num, float("nan")))
                       .cpu().numpy())
    return (np.concatenate(out).astype(np.float64) if out
            else np.zeros(0, dtype=np.float64))


def _affine(state: dict, g: dict, q: dict) -> tuple[np.ndarray, dict]:
    """Scale and shift per node and column, on the reference of the run only.

    All nodes together in a single batch: the 30 windows of 150 nodes are 4,500 sequences, and a full step without sampling has no randomness, so the adaptation is deterministic and does not depend on the order of the rows.
    """
    net, dev = state["network"], state["device"]
    C = len(state["columns"])
    nodes_r = list(g["nodes_r"])
    unique = sorted(set(nodes_r))
    pos = {n: i for i, n in enumerate(unique)}
    ir = np.array([pos[n] for n in nodes_r], dtype=np.int64)
    it = np.array([pos.get(n, -1) for n in g["nodes"]], dtype=np.int64)
    S = torch.zeros((max(len(unique), 1), C), device=dev, requires_grad=True)
    B = torch.zeros((max(len(unique), 1), C), device=dev, requires_grad=True)
    extra = {"variant": "affine", "adapted_nodes": len(unique),
             "nodes_without_reference": int(len(set(g["nodes"]) - set(pos)))}
    if len(ir):
        Xr = torch.from_numpy(g["Xr"]).to(dev)
        Mr = torch.from_numpy(g["Mr"].astype(np.float32)).to(dev)
        ir_t = torch.as_tensor(ir, device=dev)
        opt = torch.optim.Adam([S, B], lr=q["lr_affine"])

        def reconstruction() -> torch.Tensor:
            xa = _transform(Xr, Mr, S[ir_t], B[ir_t])
            xh, _ = net(xa, Mr)
            return (((xh - xa) ** 2) * Mr).sum() / Mr.sum().clamp_min(1.0)

        with torch.no_grad():
            extra["loss_ref_before"] = float(reconstruction())
        for _ in range(q["steps_affine"]):
            loss = reconstruction() + q["affine_penalty"] * (
                S.pow(2).mean() + B.pow(2).mean())
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                S.clamp_(-LOG_SCALE_LIMIT, LOG_SCALE_LIMIT)
                B.clamp_(-SHIFT_LIMIT, SHIFT_LIMIT)
        with torch.no_grad():
            extra["loss_ref_after"] = float(reconstruction())
            extra["scale_min"] = float(torch.exp(S).min())
            extra["scale_max"] = float(torch.exp(S).max())
            extra["shift_max_absolute"] = float(B.abs().max())
            # How many cells (node, column) the affine pushed up to the limit:
            # if they are many, the penalty is too weak and the adaptation
            # is compressing the signal instead of correcting it.
            extra["share_scale_to_limit"] = float(
                (S.abs() >= LOG_SCALE_LIMIT - 1e-6).float().mean())
    e = np.full(len(g["nodes"]), np.nan, dtype=np.float64)
    ok = it >= 0
    if ok.any():
        e[ok] = _affine_errors(net, g["X"][ok], g["M"][ok], it[ok], S.detach(),
                               B.detach(), dev)
    return e, extra


# ======================================================================
# THE COMMON INTERFACE
# ======================================================================

def scores(state: dict, g: dict) -> tuple[np.ndarray, dict]:
    """The adapted score of the rows of an M14 judgment."""
    q = state["m15"]
    if q["variant"] == "affine":
        return _affine(state, g, q)
    return _recalibration(state, g)


def score_run(state: dict, dataset: Path, protocol: str, run: str) -> dict:
    t0 = time.time()
    a = M14.open_run(state, dataset, protocol, run)
    if a["outcome"] != "ok":
        return M14.failed_outcome(a)
    p, extra = scores(state, a["judgement"])
    return M14.compose_run_outcome(state, a, p, extra, t0=t0)


def score_session(state: dict, dataset: Path, session: str) -> pd.DataFrame:
    """The threshold is fixed with the same adaptation, on the first 30 of the
    session: a baseline judged without the adaptation the run will undergo
    would give a threshold for another score."""
    g = M14.open_session(state, dataset, session)
    p, _ = scores(state, g)
    return M14.session_table(g, p)


def arguments_m15(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--variant", choices=VARIANTS, default=DEFAULT["variant"])
    ap.add_argument("--steps-affine", type=int, default=DEFAULT["steps_affine"])
    ap.add_argument("--lr-affine", type=float, default=DEFAULT["lr_affine"])
    ap.add_argument("--affine-penalty", type=float,
                    default=DEFAULT["affine_penalty"])


def hyper_m15(a) -> dict:
    return {"variant": a.variant, "steps_affine": a.steps_affine,
            "lr_affine": a.lr_affine, "affine_penalty": a.affine_penalty}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    M14.common_arguments(ap)
    arguments_m15(ap)
    a = ap.parse_args(argv)
    hyper = {**M14.hyper_from_args(a), **hyper_m15(a)}
    module = sys.modules[__name__]
    if a.mode == "invariance":
        return M14.rename_check(module, a, hyper)
    return M14.run_trial(module, a, hyper)


if __name__ == "__main__":
    raise SystemExit(main())
