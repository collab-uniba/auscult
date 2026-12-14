"""M14. SMALL SHARED NETWORK: a masked autoencoder for all nodes.

Next to the parameter-free mechanisms a small network is needed, the same for all nodes. This file is that network and it is also the base of M15 (light adaptation) and of M16 (the two phases of his paper): the two files import it and do not rewrite it, so that the difference between the three numbers is the difference between the three methods and not between three copies of the loading.

WHY THIS SHAPE, point by point:
  - SMALL. Our reference is 41-233 windows per node and recording, below every regime tried in the literature (sec. 2 point 2). Published networks go from 3,713 weights (GDN) to 7 million (TimesNet). Here, at 29 columns and L = 5: about 7,000 weights the linear one, about 30,000 the mlp. The count comes from `state["n_parameters"]`, counted on the tensors and not by hand.
  - SHARED. One model per node is one model per name and on the Pro the nodes are different. A single model for many entities with the same columns costs little (CTF 0.796 against 0.842 per machine, sec. 3). The node name serves only to group its rows: it never enters the network, neither as input nor as the index of a parameter.
  - SHORT WINDOW. L = 5 windows of 10 s, like GDN. With the 100-window context of the transformers a reference of 41 does not produce even one example.
  - NORMALISATION ON THE REFERENCE. Median and MAD per node and column on the first REF_WINDOWS = 30 windows of the reference session, never on the judged session. It is the lever that moves more than the model: normalising the error alone brings GDN from 0.685 to 0.810 F1 (Sarfraz).
  - THE LINEAR ONE IS A FIRST-CLASS VARIANT, not a fallback. On anomalies only between channels the flattened linear autoencoder gives 0.89 against 0.21-0.61 of the deep ones (Pinet, sec. 2 point 7). `architecture="linear"` says whether non-linearity pays anything on our data.

WHAT IT LEARNS FROM, and it is rule 2 of the screening. The network sees ONLY the __pre of the training runs (in P0 the __pre is the reference of the run), and of every __pre only the windows AFTER the first 30: they are the same conditions in which it will score the judged run, that is clean windows normalised on a reference that does not contain them. It never sees the baselines of the training boots: they are the out-of-sample material on which the adapter fixes the threshold with `score_session`. Labels and target are not needed by M14.

EARLY STOPPING is on whole boots held out, the most recent per machine among the training ones: the windows of the same boot are correlated, and a validation by windows would measure the memory of the network instead of its generalisation. The choice by date and not by seed is the same as the calibration of Slow Drift (most recent boot inside training): no randomness in the split, the seed moves only weights, batches and dropout.

THE MASK, and here two rules pull in opposite directions. «Missing values: mask, never a fake zero»: a hole must not become a datum, so the network receives the mask next to the values and the error is counted only on the observed cells. But the pattern of absences is an identity fingerprint (in M13 41% of neighbours in common against 0.068 at random). Here the risk is smaller than in M13, because the autoencoder sees no labels and from the identity it can only learn the normal of each column pattern; but it is there, and the defence is the same as M13 carried over to the sequence: during training WHOLE columns of the L windows are randomly switched off (`column_dropout`) and the network must reconstruct them from the others. The pattern of absences stops being a stable signature, and the network is forced to learn the relations between columns, which is exactly what the Broken Correlation needs. The downstream check stays: `mask_selectivity` comes out in the counters and is gate G2 of M12.

THE SCORE of (node, window t) is the mean squared reconstruction error on the observed cells of window t only, with the L - 1 previous ones as context. Only the last one and not all five: a pulse lasts 2-4 windows, and the mean over the sequence would dilute it in the input and drag it for four windows after the end, that is false alarms downstream of the fault.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from ros2_anomaly.config import CONFIGS_DIR
from ros2_anomaly.detectors.name_free.mechanisms import M12_few_shot as M12   # noqa: E402
from ros2_anomaly.detectors.name_free.mechanisms import M7_per_entity_quantiles as M7   # noqa: E402

VERSION = "M14.1 2026-10-21"

#: The reference windows, declared by the screening and equal in the three files.
REF_WINDOWS = 30

#: How many finite values are needed, among the 30, for a cell (node, column)
#: to have median and MAD. Below 10 the MAD is a difference between two or three points
#: and the cell stays MASKED, not badly normalised: it is the node born or
#: dying inside the reference.
MIN_VALID_REF = 10

#: The floor of the scale has three terms, and it is needed because, MEASURED on the
#: clean data (first 30 windows of the training __pre), the MAD is
#: ZERO in almost all memory and thread cells (rss 82-85%, vms 84-99%,
#: num_threads 99%), in half of the cpu_pct_max and, on the robot, in 91% of the
#: pub_count. With the bare MAD the first one-bit deviation would be worth infinity,
#: which is the trap of the immobility quantities.
#:   REL_FLOOR: one hundredth of the level of the node. On positive quantities it says
#:     «a one per cent change is worth one unit».
#:   absolute floor per column: the lower quartile of the positive MADs of
#:     that column on the TRAINING references. It is a per-column constant,
#:     not per node, so it is not a name in disguise (V05), and it serves
#:     where the level is zero (majflt and minflt almost always at 0).
REL_FLOOR = 0.01
ABS_FLOOR_QUANTILE = 0.25
ABS_FLOOR_FALLBACK = 1.0

#: Clipping of the normalised values. A node with the scale at the floor can give
#: deviations of hundreds of units, and a single such cell would decide
#: alone the error of the whole row.
CLIP = 10.0

#: Early stopping: epochs without improvement on the held-out boots.
PATIENCE = 8

#: The warm start of the transfer lane. ONLY the launch transfer lane
#: (orchestration.launch.transfer) sets it ({"state": state_dict of the network, "lr_factor": f}); at None
#: (always, outside that lane) train() does exactly what it did before. The name is kept as the transfer lane
#: writes it (M14.AVVIO_CALDO), like POOL_METER.
START_WARM = None
#: Boots held out for stopping, per machine: the most recent, if the
#: machine has at least two in training.
STOP_BOOTS_PER_MACHINE = 1

#: The reserved boots and the
#: sealed ones never enter. The runner does not send them, but a check here
#: costs one line and an error of the runner does not become a number. The sets
#: are those of M7, read from there: two copies of the same list diverge.
FORBIDDEN_BLOCKS = (set(M7.SEALED_BLOCKS)
                    | set(getattr(M7, "RESERVED_BLOCKS", {"173", "174", "175"})))
PROTOCOLS = ("P0", "P1")

ARCHITECTURES = ("mlp", "linear")
DEFAULT = {"architecture": "mlp", "L": 5, "latent": 16, "hidden": 64,
           "lr": 1e-3, "epochs": 200, "lotto": 512, "column_dropout": 0.25}

SPLITS_FILE = CONFIGS_DIR / "splits" / "screening_20261021.json"


# ======================================================================
# THE HYPERPARAMETERS AND THE DEVICE
# ======================================================================

def resolve_hyper(hyper: dict) -> dict:
    """Defaults plus what arrives, and an unknown key DIES.

    It is the rule of M12: a cell that runs with a silently dropped hyperparameter produces a plausible number, and it is the worst failure.
    """
    unknown = sorted(set(hyper) - set(DEFAULT))
    if unknown:
        raise ValueError(f"unknown hyperparameters for M14: {unknown}; "
                         f"allowed {sorted(DEFAULT)}")
    p = dict(DEFAULT)
    p.update(hyper)
    p = {"architecture": str(p["architecture"]), "L": int(p["L"]),
         "latent": int(p["latent"]), "hidden": int(p["hidden"]),
         "lr": float(p["lr"]), "epochs": int(p["epochs"]),
         "lotto": int(p["lotto"]),
         "column_dropout": float(p["column_dropout"])}
    if p["architecture"] not in ARCHITECTURES:
        raise ValueError(f"architecture {p['architecture']!r}: allowed "
                         f"{ARCHITECTURES}")
    if p["L"] < 1 or p["latent"] < 1 or p["hidden"] < 1 or p["epochs"] < 1:
        raise ValueError(f"L, latente, nascoste and epoche must be >= 1: {p}")
    if p["lotto"] < 8 or not (0.0 <= p["column_dropout"] < 1.0) or p["lr"] <= 0:
        raise ValueError(f"lotto >= 8, 0 <= column_dropout < 1, lr > 0: {p}")
    return p


def resolve_device(device: str | None, hyper: dict) -> str:
    """`device` from the signature, or `device` arrived among the hyperparameters.

    The catalogue sends the `fixed` inside the hyperparameters (piano.fissi_da_passare) and the GPU lane is declared with `fissi.device: cuda`: that key can therefore arrive in **iper, and here it is removed and used instead of dying. An explicit request for cuda without a card is an error, not a silent fallback to the CPU: on 19 October five cells ran sixteen hours on the processor with two H200 idle.
    """
    dev = hyper.pop("device", None)
    d = str(device or "auto")
    if d == "auto" and dev:
        d = str(dev)
    if d == "auto":
        d = "cuda" if torch.cuda.is_available() else "cpu"
    if d.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"device {d!r} requested but CUDA is not available")
    return d


# ======================================================================
# THE SESSIONS AND THE GUARDS
# ======================================================================

def session_name(s: str) -> str:
    """The exact name of the folder in datasets/<ds>/sessions.

    The metas write `sessions/<name>`, the screening trace wants the bare name: it is the rule of M7.nome_sessione, repeated here only if M7 does not have it.
    """
    f = getattr(M7, "session_name", None)
    return f(s) if f else Path(str(s)).name


def load(dataset: Path, name: str) -> pd.DataFrame:
    """The rows of a session, read by M7 and not reinvented.

    It goes through `M7.carica_sessione` and not through a copy: the renaming check replaces that function, and a read that bypassed it would make the check blind.
    """
    df, _ = M7.load_session(Path(dataset), f"sessions/{session_name(name)}")
    return df


def forbidden(name: str) -> str:
    """The reason why a run or a session is not read, or ''."""
    b = M7.block_of(name)
    if b in M7.SEALED_BLOCKS:
        return "sigillata"
    if b in FORBIDDEN_BLOCKS:
        return "reserved"
    return ""


def same_recording(ref: str, test: str) -> bool:
    """P0: the __pre is a PREFIX of the __test (210 runs out of 210, nucleo.py).

    Then the first 30 windows of the reference are also the first ones of the test and are not scored, because they would be in sample with respect to their own normalisation. In P1 the reference is another recording and the test is scored entirely.
    """
    return (ref.endswith("__pre") and test.endswith("__test")
            and ref[:-len("__pre")] == test[:-len("__test")])


def check_runs(dataset: Path, protocol: str, training_runs) -> list[str]:
    """The white list, checked before reading a single row."""
    if protocol not in PROTOCOLS:
        raise ValueError(f"protocol {protocol!r} not allowed: {PROTOCOLS}")
    runs = sorted(set(str(r) for r in (training_runs or [])))
    if not runs:
        raise ValueError("training_run empty: the model learns ONLY from the "
                         "runs of the white list, and without a list it does not train")
    for r in runs:
        reason = forbidden(r)
        if reason:
            raise ValueError(f"training run {r} {reason}: refused")
        if not (Path(dataset) / protocol / r / "meta.json").exists():
            raise ValueError(f"training run {r} missing in "
                             f"{Path(dataset) / protocol}")
    return runs


def boot_of(dataset: Path, run: str) -> str:
    a = M7.fold_of(Path(dataset), run)
    if not a:
        raise ValueError(f"{run}: boot not found in folds.json")
    return a


def boot_of_session(dataset: Path, session: str) -> str:
    """The boot of a SESSION, from its block.

    folds.json maps runs, not sessions: a baseline (`..._blocco124__baseline`) lies in the boot of the runs of its same block. A block straddling two boots cannot be resolved and is refused, not chosen: it is the case of blocks 21, 22 and 25 of July, which are not in these datasets.
    """
    M7.fold_of(Path(dataset), "")
    all_runs = M7._FOLD[str(Path(dataset))]
    b = M7.block_of(session)
    boots = {a for r, a in all_runs.items() if M7.block_of(r) == b}
    if len(boots) != 1:
        raise ValueError(f"{session}: block {b} falls in {len(boots)} "
                         f"boots of folds.json ({sorted(boots)}): the fold "
                         "of the reference cannot be resolved")
    return next(iter(boots))


def machine_of_boot(dataset: Path, boot: str) -> str:
    """The machine of a boot, from one of its runs."""
    M7.fold_of(Path(dataset), "")
    run = sorted(r for r, a in M7._FOLD[str(Path(dataset))].items() if a == boot)
    if not run:
        raise ValueError(f"{boot}: no run in folds.json")
    return machine_of(dataset, run[0])


def machine_of(dataset: Path, run: str) -> str:
    """The machine of the run from the manifest, already read by M7.read_meta."""
    man = M7._MANIFEST.get(str(Path(dataset)))
    if man is None:
        man = json.loads((Path(dataset) / "manifest.json").read_text())
        M7._MANIFEST[str(Path(dataset))] = man
    return str(((man.get("runs") or {}).get(run) or {}).get("machine") or "?")


def _boot_date(a: str) -> tuple:
    """boot_<seconds>: the order by date, and by name if the number is missing."""
    try:
        return (0, int(str(a).split("_")[-1]), str(a))
    except ValueError:
        return (1, 0, str(a))


def stopping_boots(boot_machine: dict[str, str]) -> list[str]:
    """The most recent per machine, if the machine has at least two.

    On C3 the rule holds out one robot boot and one simulation boot: a stop decided only on one of them would choose the good epoch for the other machine by chance.
    """
    per_machine: dict[str, list[str]] = {}
    for a, m in boot_machine.items():
        per_machine.setdefault(m, []).append(a)
    out = []
    for m in sorted(per_machine):
        listed = sorted(per_machine[m], key=_boot_date)
        if len(listed) >= 2:
            out += listed[-STOP_BOOTS_PER_MACHINE:]
    return sorted(out)


# ======================================================================
# THE NORMALISATION ON THE REFERENCE
# ======================================================================

def reference_stats(df: pd.DataFrame, cols: list[str]) -> dict | None:
    """Median, MAD and count per node and column on the first REF_WINDOWS windows.

    The 30 windows are the first of the SESSION, not of each node: a node born later has no reference and stays masked, instead of taking one shifted in time that would see a different piece of the recording.
    """
    w = np.sort(df["window_id"].unique())
    if w.size < REF_WINDOWS:
        return None
    w_ref = w[:REF_WINDOWS]
    sub = df[df["window_id"].isin(w_ref)]
    nodes, med, mad, cnt = [], [], [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for node, g in sub.groupby("node_name", sort=True):
            v = g.reindex(columns=cols).to_numpy(dtype=float)
            m = np.nanmedian(v, axis=0)
            d = 1.4826 * np.nanmedian(np.abs(v - m[None, :]), axis=0)
            nodes.append(node)
            med.append(m)
            mad.append(d)
            cnt.append(np.isfinite(v).sum(axis=0))
    if not nodes:
        return None
    return {"w_ref": w_ref, "nodes": nodes, "med": np.asarray(med),
            "mad": np.asarray(mad), "cnt": np.asarray(cnt)}


def absolute_floors(stats: list[dict], n_col: int) -> np.ndarray:
    """The absolute floor per column, from the training references ONLY.

    The lower quartile of the positive MADs: the smallest typical variation that quantity shows when it varies. A column that never varies in training (majflt, measured: MAD zero in 100% of the cells) takes 1.0 in its units, that is one event per second for the rates and one event per window for the counts, which is what those columns count.
    """
    collected: list[list[np.ndarray]] = [[] for _ in range(n_col)]
    for st in stats:
        ok = st["cnt"] >= MIN_VALID_REF
        for j in range(n_col):
            d = st["mad"][ok[:, j], j]
            d = d[np.isfinite(d) & (d > 0)]
            if d.size:
                collected[j].append(d)
    out = np.full(n_col, ABS_FLOOR_FALLBACK, dtype=float)
    for j in range(n_col):
        if collected[j]:
            out[j] = float(np.quantile(np.concatenate(collected[j]),
                                       ABS_FLOOR_QUANTILE))
    return out


def scale_of(st: dict, abs_floor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The scale with its three-term floor, and which cells count."""
    ok = (st["cnt"] >= MIN_VALID_REF) & np.isfinite(st["med"])
    s = np.fmax(np.nan_to_num(st["mad"], nan=0.0),
                REL_FLOOR * np.abs(np.nan_to_num(st["med"], nan=0.0)))
    s = np.fmax(s, abs_floor[None, :])
    return s, ok


def tensor(df: pd.DataFrame, cols: list[str], st: dict, scale: np.ndarray,
           ok: np.ndarray) -> dict:
    """From rows (window, node) to a dense node x window x column tensor.

    A hole stays a hole: X is zero where M is false and the network receives M, so the zero is never read as a value. A node without reference has M all false and is not scored.
    """
    w_all = np.sort(df["window_id"].unique())
    w0 = int(w_all[0])
    P = int(w_all[-1]) - w0 + 1
    C = len(cols)
    ref_pos = {n: i for i, n in enumerate(st["nodes"])}
    groups = list(df.groupby("node_name", sort=True))
    X = np.zeros((len(groups), P, C), dtype=np.float32)
    M = np.zeros((len(groups), P, C), dtype=bool)
    present = np.zeros((len(groups), P), dtype=bool)
    ref_idx = np.full(len(groups), -1, dtype=np.int64)
    nodes = []
    for i, (node, g) in enumerate(groups):
        nodes.append(node)
        p = g["window_id"].to_numpy(dtype=np.int64) - w0
        present[i, p] = True
        j = ref_pos.get(node)
        if j is None:
            continue
        ref_idx[i] = j
        v = g.reindex(columns=cols).to_numpy(dtype=float)
        with np.errstate(invalid="ignore"):
            z = (v - st["med"][j][None, :]) / scale[j][None, :]
        m = np.isfinite(z) & ok[j][None, :]
        X[i, p] = np.where(m, np.clip(z, -CLIP, CLIP), 0.0)
        M[i, p] = m
    return {"nodes": nodes, "w0": w0, "X": X, "M": M, "present": present,
            "idx_ref": ref_idx}


def sequences(T: dict, ii: np.ndarray, pp: np.ndarray, L: int
              ) -> tuple[np.ndarray, np.ndarray]:
    """The L windows that end at (node ii, position pp).

    Before the start of the session the windows are missing, and missing means false mask: no repetition of the first window, which would be an invented datum.
    """
    X = np.pad(T["X"], ((0, 0), (L - 1, 0), (0, 0)))
    M = np.pad(T["M"], ((0, 0), (L - 1, 0), (0, 0)))
    off = np.arange(L)[None, :]
    return X[ii[:, None], pp[:, None] + off], M[ii[:, None], pp[:, None] + off]


def canonical_key(X: np.ndarray, M: np.ndarray) -> np.ndarray:
    """The order of the rows from their CONTENT, never from the node name.

    The rows arrive grouped by name, and the batches are drawn by position: without this reordering renaming would change the batches and so the weights, which is the defect the gate found in M12 on 18 October. A projection on a fixed vector is enough: two rows with the same key are, up to negligible collisions, the same row, and then their order changes nothing.
    """
    gen = np.random.default_rng(20261021)
    va = gen.standard_normal(X.shape[1] * X.shape[2])
    vb = gen.standard_normal(X.shape[1] * X.shape[2])
    k = (X.reshape(len(X), -1).astype(np.float64) @ va
         + M.reshape(len(M), -1).astype(np.float64) @ vb)
    return np.argsort(k, kind="stable")


# ======================================================================
# THE NETWORK
# ======================================================================

class MaskedAutoencoder(nn.Module):
    """Values and mask in, values out. No name among the inputs.

    lineare: a single layer per side, that is a PCA with the mask, and it is the family that holds up between channels (Pinet). mlp: one hidden layer per side with GELU, the only non-linearity the data can afford.
    """

    def __init__(self, L: int, C: int, architecture: str, hidden: int,
                 latent: int):
        super().__init__()
        n = L * C
        self.L, self.C, self.latent = L, C, latent
        if architecture == "linear":
            self.encoder = nn.Linear(2 * n, latent)
            self.decoder = nn.Linear(latent, n)
        else:
            self.encoder = nn.Sequential(
                nn.Linear(2 * n, hidden), nn.GELU(), nn.Linear(hidden, latent))
            self.decoder = nn.Sequential(
                nn.Linear(latent, hidden), nn.GELU(), nn.Linear(hidden, n))

    def encode(self, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        return self.encoder(torch.cat([(x * m).flatten(1), m.flatten(1)], 1))

    def forward(self, x: torch.Tensor, m: torch.Tensor):
        z = self.encode(x, m)
        return self.decoder(z).view(-1, self.L, self.C), z


def count_parameters(net: nn.Module) -> int:
    return int(sum(p.numel() for p in net.parameters()))


def _loss(net, x, m_input, m):
    """Mean squared error on the observed cells, including the switched-off ones.

    The columns switched off by the dropout stay in the loss: the network must reconstruct them from the other columns, and that is where it learns the relations.
    """
    xh, _ = net(x, m_input)
    return (((xh - x) ** 2) * m).sum() / m.sum().clamp_min(1.0)


@torch.no_grad()
def _loss_on(net, X, M, dev, chunk=65536) -> float:
    num, den = 0.0, 0.0
    for k in range(0, len(X), chunk):
        x = X[k:k + chunk].to(dev)
        m = M[k:k + chunk].to(dev)
        xh, _ = net(x, m)
        num += float((((xh - x) ** 2) * m).sum())
        den += float(m.sum())
    return num / max(den, 1.0)


def train(Xa: np.ndarray, Ma: np.ndarray, Xv: np.ndarray, Mv: np.ndarray,
          p: dict, seed: int, dev: str) -> tuple[MaskedAutoencoder, dict]:
    """Adam with early stopping on the held-out boots."""
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    C = Xa.shape[2]
    net = MaskedAutoencoder(p["L"], C, p["architecture"], p["hidden"],
                            p["latent"]).to(dev)
    if START_WARM is not None:          # Only in the transfer lane
        net.load_state_dict(START_WARM["state"])
    opt = torch.optim.Adam(net.parameters(), lr=p["lr"] if START_WARM is None
                           else p["lr"] * START_WARM["lr_factor"])
    g_cpu = torch.Generator().manual_seed(seed)
    g_dev = torch.Generator(device=dev).manual_seed(seed)
    Xa_t = torch.from_numpy(Xa).to(dev)
    Ma_t = torch.from_numpy(Ma.astype(np.float32)).to(dev)
    Xv_t = torch.from_numpy(Xv)
    Mv_t = torch.from_numpy(Mv.astype(np.float32))
    n = Xa_t.shape[0]
    log = {"sequences_fit": int(n), "stop_sequences": int(len(Xv)),
           "done_epochs": 0, "best_epoch": -1,
           "best_stop_loss": None, "loss_fit_finale": None,
           "stop": "boots held out" if len(Xv) else
                      "no boot held out: full epochs"}
    best, waited, best_state = float("inf"), 0, None
    for ep in range(p["epochs"]):
        net.train()
        perm = torch.randperm(n, generator=g_cpu).to(dev)
        total, count = 0.0, 0
        for k in range(0, n, p["lotto"]):
            idx = perm[k:k + p["lotto"]]
            x, m = Xa_t[idx], Ma_t[idx]
            if p["column_dropout"] > 0:
                keep = (torch.rand((x.shape[0], 1, C), generator=g_dev,
                                   device=dev) >= p["column_dropout"]).float()
                m_in = m * keep
            else:
                m_in = m
            loss = _loss(net, x, m_in, m)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
            count += 1
        log["done_epochs"] = ep + 1
        log["loss_fit_finale"] = total / max(count, 1)
        if not len(Xv):
            continue
        net.eval()
        v = _loss_on(net, Xv_t, Mv_t, dev)
        if os.environ.get("LAUNCH_CURVE"):                          # For the curves in MLflow
            with open(os.environ["LAUNCH_CURVE"], "a") as hc:
                hc.write(json.dumps(dict(name="M14", step=ep, loss=total / max(count, 1), val=float(v))) + "\n")
        # The first comparison is with infinity, and infinity minus infinity is not
        # a number: without this branch no epoch turned out better.
        threshold = (best - 1e-6 * max(1.0, abs(best))
                     if np.isfinite(best) else np.inf)
        if v < threshold:
            best, waited = v, 0
            best_state = {k: t.detach().clone() for k, t in
                          net.state_dict().items()}
            log["best_epoch"] = ep + 1
            log["best_stop_loss"] = v
        else:
            waited += 1
            if waited >= PATIENCE:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    # THE NETWORK IS FROZEN FROM HERE ON, in all three files: M15 differentiates
    # with respect to the input and must never touch a weight.
    net.requires_grad_(False)
    log["training_seconds"] = round(time.time() - t0, 2)
    return net, log


@torch.no_grad()
def errors(net: MaskedAutoencoder, X: np.ndarray, M: np.ndarray,
           dev: str, chunk: int = 65536) -> np.ndarray:
    """The error on the observed cells of the LAST window of the sequence."""
    out = []
    for k in range(0, len(X), chunk):
        x = torch.from_numpy(X[k:k + chunk]).to(dev)
        m = torch.from_numpy(M[k:k + chunk].astype(np.float32)).to(dev)
        xh, _ = net(x, m)
        num = (((xh[:, -1] - x[:, -1]) ** 2) * m[:, -1]).sum(1)
        den = m[:, -1].sum(1)
        out.append(torch.where(den > 0, num / den.clamp_min(1.0),
                               torch.full_like(num, float("nan"))).cpu().numpy())
    return (np.concatenate(out).astype(np.float64) if out
            else np.zeros(0, dtype=np.float64))


@torch.no_grad()
def latents(net: MaskedAutoencoder, X: np.ndarray, M: np.ndarray,
            dev: str, chunk: int = 65536) -> np.ndarray:
    """The latent space, which M16 uses for the prototypes."""
    out = []
    for k in range(0, len(X), chunk):
        x = torch.from_numpy(X[k:k + chunk]).to(dev)
        m = torch.from_numpy(M[k:k + chunk].astype(np.float32)).to(dev)
        out.append(net.encode(x, m).cpu().numpy())
    if not out:
        return np.zeros((0, net.latent), dtype=np.float64)
    return np.concatenate(out).astype(np.float64)


# ======================================================================
# THE CELL: it is trained ONCE
# ======================================================================

def prepare_cell(dataset: Path, protocol: str, *, training_run: list[str],
                  seed: int, device: str = "auto", **hyper) -> dict:
    """Trains the shared network on the __pre of the white list, once."""
    t0 = time.time()
    dataset = Path(dataset)
    hyper = dict(hyper)
    dev = resolve_device(device, hyper)
    p = resolve_hyper(hyper)
    runs = check_runs(dataset, protocol, training_run)

    allowed_blocks = {M7.block_of(r) for r in runs}
    ref_of, sess_boots, boot_machine = {}, {}, {}
    for r in runs:
        meta = M7.read_meta(dataset, protocol, r)
        s = session_name(M7.session_of(meta, "ref"))
        # THE REFERENCE MUST LIE INSIDE TRAINING. In P0 it is the __pre
        # of the run itself; in P1 it is a baseline, and measured on
        # C1 the runs of 127 point to that of 128, which is sealed.
        reason = forbidden(s)
        if reason or M7.block_of(s) not in allowed_blocks:
            raise ValueError(f"{r}: reference {s} outside the white list "
                             f"({reason or 'block not in training'})")
        ref_of[r] = s
        a = boot_of(dataset, r)
        # The boot of a reference is that of the
        # SESSION, not that of the runs that use it. On the rewritten P1
        # of the simulation (datasets_screening_20261021) the reference is the
        # baseline of the closest training boot, never its
        # own, and one baseline serves runs of two boots: the acceptance test
        # of the screening failed here on C1 P1 and C3 P1 for M14, M15 and M16. On
        # P0 (the __pre of the run) the two boots coincide and nothing changes.
        sess_boots.setdefault(s, set()).add(boot_of_session(dataset, s))
        boot_machine[a] = machine_of(dataset, r)
    for s, boots in sess_boots.items():
        if len(boots) != 1:
            raise ValueError(f"the reference {s} falls in different boots "
                             f"{sorted(boots)}: the fold is not one")
        # The boot of the baseline enters those
        # from which early stopping is chosen even if it has no runs of its own in the
        # pool (on the simulation it always has, here it is only a guard)
        x = next(iter(boots))
        if x not in boot_machine:
            boot_machine[x] = machine_of_boot(dataset, x)
    sessions = sorted(set(ref_of.values()))

    # THE COLUMNS ARE FIXED HERE, on the training runs, and they hold for every
    # session judged afterwards: a column the judged session does not have is
    # masked, one it has in addition is ignored.
    dfs, cols = {}, None
    for s in sessions:
        df, c = M7.load_session(dataset, f"sessions/{s}")
        dfs[s] = df
        cols = list(c) if cols is None else [x for x in cols if x in set(c)]
    if not cols:
        raise ValueError("no column common to the training references")

    stats = {}
    short = []
    for s in sessions:
        st = reference_stats(dfs[s], cols)
        if st is None:
            if getattr(M7, "EDGES", False):
                # With the meter the __pre is held out at its
                # first 60% and on the short ones it does not reach REF_WINDOWS windows. The
                # session stays out of training instead of stopping
                # the cell (point 1b of the meter contract); the runs judged with
                # such a reference come out riferimento_corto, that is NaN.
                short.append(s)
                continue
            raise ValueError(f"{s}: fewer than {REF_WINDOWS} reference windows")
        stats[s] = st
    sessions = [s for s in sessions if s in stats]
    if not sessions:
        raise ValueError(f"no training reference with {REF_WINDOWS} windows")
    floor = absolute_floors(list(stats.values()), len(cols))

    stopping = stopping_boots(boot_machine)
    pieces = {"fit": ([], []), "stop": ([], [])}
    seen: dict[str, int] = {}
    for s in sessions:
        st = stats[s]
        sc, ok = scale_of(st, floor)
        T = tensor(dfs[s], cols, st, sc, ok)
        ii, pp = np.nonzero(T["present"])
        wid = T["w0"] + pp
        keep = ((wid > int(st["w_ref"][-1])) & (T["idx_ref"][ii] >= 0)
                & T["M"][ii, pp].any(axis=1))
        if not keep.any():
            continue
        Xs, Ms = sequences(T, ii[keep], pp[keep], p["L"])
        where = "stop" if next(iter(sess_boots[s])) in stopping else "fit"
        pieces[where][0].append(Xs)
        pieces[where][1].append(Ms)
        if where == "fit":
            # The windows on which the network took gradient steps: M16 must
            # exclude them from its statistics, which would be in sample.
            seen[s] = int(wid[keep].max())
    C = len(cols)
    empty = (np.zeros((0, p["L"], C), np.float32), np.zeros((0, p["L"], C), bool))
    Xa = np.concatenate(pieces["fit"][0]) if pieces["fit"][0] else empty[0]
    Ma = np.concatenate(pieces["fit"][1]) if pieces["fit"][1] else empty[1]
    Xv = np.concatenate(pieces["stop"][0]) if pieces["stop"][0] else empty[0]
    Mv = np.concatenate(pieces["stop"][1]) if pieces["stop"][1] else empty[1]
    if len(Xa) < 100:
        raise ValueError(f"only {len(Xa)} sequences to train on: too few")
    o = canonical_key(Xa, Ma)
    Xa, Ma = Xa[o], Ma[o]
    if len(Xv):
        o = canonical_key(Xv, Mv)
        Xv, Mv = Xv[o], Mv[o]

    net, log = train(Xa, Ma, Xv, Mv, p, int(seed), dev)
    ref_err = (Xv, Mv) if len(Xv) else (Xa[:65536], Ma[:65536])
    e = errors(net, ref_err[0], ref_err[1], dev)
    e = e[np.isfinite(e)]
    return {
        "mechanism": "M14", "version": VERSION, "dataset": dataset.name,
        "protocol": protocol, "hyper": p, "seed": int(seed),
        "device": dev, "columns": cols,
        "absolute_floors": floor.tolist(), "network": net,
        "n_parameters": count_parameters(net),
        "training_run": runs, "adaptation_sessions": sessions,
        "boots_fit": sorted(set(boot_machine) - set(stopping)),
        "stop_boots": stopping, "seen_windows": seen,
        "stop_median_error": float(np.median(e)) if e.size else 1.0,
        "journal": log,
        "shapes": {"fit": list(Xa.shape), "stop": list(Xv.shape)},
        "preparation_seconds": round(time.time() - t0, 2),
        "meter_short_sessions": short,
    }


# ======================================================================
# THE JUDGMENT: a pair (reference, judged session)
# ======================================================================

def judgment(state: dict, df_ref: pd.DataFrame, df_test: pd.DataFrame,
             same: bool) -> dict:
    """Normalises on the reference and prepares the sequences to score.

    It also returns the sequences that end in the 30 reference windows, because M15 adapts on those and only on those.
    """
    cols = state["columns"]
    L = state["hyper"]["L"]
    st = reference_stats(df_ref, cols)
    if st is None:
        return {"outcome": f"short_reference: fewer than {REF_WINDOWS} windows"}
    sc, ok = scale_of(st, np.asarray(state["absolute_floors"], dtype=float))
    T = tensor(df_test, cols, st, sc, ok)
    limit = int(st["w_ref"][-1]) if same else -(1 << 62)
    ii, pp = np.nonzero(T["present"])
    wid = T["w0"] + pp
    after = wid > limit
    has_ref = T["idx_ref"][ii] >= 0
    obs = T["M"][ii, pp].any(axis=1)
    keep = after & has_ref & obs
    Xs, Ms = sequences(T, ii[keep], pp[keep], L)

    Tr = T if df_ref is df_test else tensor(df_ref, cols, st, sc, ok)
    ir, pr = np.nonzero(Tr["present"])
    wr = Tr["w0"] + pr
    tr = (np.isin(wr, st["w_ref"]) & (Tr["idx_ref"][ir] >= 0)
          & Tr["M"][ir, pr].any(axis=1))
    Xr, Mr = sequences(Tr, ir[tr], pr[tr], L)

    votes = (st["cnt"] * ok).sum(axis=0)
    test_nodes = sorted(set(T["nodes"]))
    counters = {
        "n_session_rows": int(len(ii)),
        "n_test_rows": int(keep.sum()),
        "rows_in_windows_of_reference": int((~after).sum()),
        "rows_without_reference": int((after & ~has_ref).sum()),
        "rows_without_cells_observed": int((after & has_ref & ~obs).sum()),
        "n_test_nodes": len(test_nodes),
        "n_nodes_with_reference": int((T["idx_ref"] >= 0).sum()),
        "n_ref_windows": int(len(st["w_ref"])),
        "n_scored_windows": int(np.unique(wid[keep]).size),
        "medians_votes": int(np.median(votes)) if votes.size else 0,
        "min_votes": int(votes.min()) if votes.size else 0,
        "observed_cell_share": float(Ms[:, -1].mean()) if len(Ms) else 0.0,
        "masked_ref_cells": int((~ok).sum()),
        "same_recording": bool(same),
        "parameters_bound_to_name": 0,
    }
    return {"outcome": "ok", "nodes": [T["nodes"][i] for i in ii[keep]],
            "window_id": wid[keep].astype(np.int64), "X": Xs, "M": Ms,
            "nodes_r": [Tr["nodes"][i] for i in ir[tr]], "Xr": Xr, "Mr": Mr,
            "counters": counters}


#: (point 2): The POOL of the new
#: meter: the runs of the training boots are scored adapted
#: as in the protocol, and here they are precisely those of the white list. The
#: mechanism runner sets the hook for the pool phase only and
#: removes it at the end; with it true the two training guards below
#: do not refuse. The windows of the `__pre` the network has seen are the
#: prefix, which meter.py does not judge; those after it the network has not seen.
METER_CALIBRATION_POOL = False


def open_run(state: dict, dataset: Path, protocol: str, run: str) -> dict:
    """The guards and the reading of a judged run, equal in the three files."""
    dataset = Path(dataset)
    meta = M7.read_meta(dataset, protocol, run)
    target = M7.target_of(meta)
    ref = session_name(M7.session_of(meta, "ref"))
    test = session_name(M7.session_of(meta, "test"))
    base = {"run": run, "target_name": target, "read_sessions": [ref, test]}
    if dataset.name != state["dataset"] or protocol != state["protocol"]:
        return {**base, "outcome": f"different_cell: state of {state['dataset']} "
                f"{state['protocol']}", "read_sessions": []}
    if run in set(state["training_run"]) and not METER_CALIBRATION_POOL:
        # A training run scored here would be in sample: its
        # __pre is inside the weights. It is refused instead of coming out with a number.
        return {**base, "outcome": "run_of_training", "read_sessions": []}
    for s in (ref, test):
        reason = forbidden(s)
        if reason:
            return {**base, "outcome": f"session_{reason}: {s}",
                    "read_sessions": []}
        if s in set(state["adaptation_sessions"]) and not METER_CALIBRATION_POOL:
            return {**base, "outcome": f"session_of_adaptation: {s}",
                    "read_sessions": []}
    df_ref = load(dataset, ref)
    df_test = load(dataset, test)
    g = judgment(state, df_ref, df_test, same_recording(ref, test))
    if g["outcome"] != "ok":
        return {**base, "outcome": g["outcome"]}
    if not len(g["X"]):
        return {**base, "outcome": "empty_test: no row that can be scored"}
    # THE LABELS SERVE ONLY THE OUTPUT, never the score: the column
    # `anomalous` and the target go to the adapter for the measures. The origin
    # is the first window of the test SESSION, not of the first row.
    w_all = np.sort(df_test["window_id"].unique())
    # With the edges of the meter the origin is the first window before
    # the cut, saved by M7.carica_sessione; without edges it is w_all[0]
    a = (M7.anomalous_windows_by_row(w_all, meta,
                                     float(meta.get("window_size_s", 10.0)),
                                     M7.w0_of(df_test))
         if df_test.attrs.get("removed_edges") else
         M7.anomalous_windows(w_all, meta, float(meta.get("window_size_s", 10.0))))
    g["anomalous"] = np.isin(g["window_id"], w_all[a])
    g["counters"]["n_anomalous_windows"] = int(a.sum())
    g["fault_windows"] = w_all[a]
    return {**base, "outcome": "ok", "judgement": g}


def open_session(state: dict, dataset: Path, session: str) -> dict:
    """A single session: reference on its first 30, judgment after."""
    s = session_name(session)
    reason = forbidden(s)
    if reason:
        raise ValueError(f"session {s} {reason}: it is not read")
    if s in set(state["adaptation_sessions"]):
        raise ValueError(f"session {s} used to adapt the model: "
                         "scoring it would give an in-sample threshold")
    df = load(dataset, s)
    g = judgment(state, df, df, same=True)
    if g["outcome"] != "ok":
        raise ValueError(f"session {s}: {g['outcome']}")
    return g


def compose_run_outcome(state: dict, opened: dict, score: np.ndarray,
                        extra: dict | None = None, t0: float | None = None) -> dict:
    """The table and the counters, in the shape of the common interface."""
    g = opened["judgement"]
    p = np.asarray(score, dtype=float)
    alive = np.isfinite(p)
    tab = pd.DataFrame({"node_name": np.asarray(g["nodes"], dtype=object)[alive],
                        "window_id": g["window_id"][alive],
                        "score": p[alive],
                        "anomalous": g["anomalous"][alive]})
    counters = dict(g["counters"])
    counters.update({
        "rows_without_score": int((~alive).sum()),
        "alive_rows": int(alive.sum()),
        # The confounding probe of M12, on the cardinality of the scored
        # window: if the mere number of observed columns orders the
        # score, the model is reading the identity (gate G2).
        "mask_selectivity": M12.mask_selectivity(
            np.where(g["M"][:, -1, :], 1.0, np.nan)[alive], None, p[alive]),
        "mechanism": state["mechanism"], "version": state["version"],
        "n_parameters": state["n_parameters"], "device": state["device"],
    })
    counters.update(extra or {})
    if t0 is not None:
        counters["seconds"] = round(time.time() - t0, 3)
    return {"run": opened["run"], "outcome": "ok", "target_name": opened["target_name"],
            "table": tab, "counters": counters,
            "read_sessions": list(opened["read_sessions"])}


def failed_outcome(opened: dict) -> dict:
    return {"run": opened["run"], "outcome": opened["outcome"],
            "target_name": opened.get("target_name", ""),
            "table": pd.DataFrame(columns=["node_name", "window_id",
                                             "score", "anomalous"]),
            "counters": {}, "read_sessions": list(opened.get("read_sessions", []))}


def session_table(g: dict, score: np.ndarray) -> pd.DataFrame:
    p = np.asarray(score, dtype=float)
    alive = np.isfinite(p)
    return pd.DataFrame({"node_name": np.asarray(g["nodes"], dtype=object)[alive],
                         "window_id": g["window_id"][alive],
                         "score": p[alive]})


def score_run(state: dict, dataset: Path, protocol: str, run: str) -> dict:
    """A judged run: reconstruction error per (node, window)."""
    t0 = time.time()
    a = open_run(state, dataset, protocol, run)
    if a["outcome"] != "ok":
        return failed_outcome(a)
    g = a["judgement"]
    return compose_run_outcome(state, a, errors(state["network"], g["X"], g["M"],
                                                state["device"]), t0=t0)


def score_session(state: dict, dataset: Path, session: str) -> pd.DataFrame:
    """A clean session, for the threshold: reference on its first 30."""
    g = open_session(state, dataset, session)
    return session_table(g, errors(state["network"], g["X"], g["M"],
                                   state["device"]))


# ======================================================================
# THE HAND-RUN CHECKS, shared with the two files that import this one
# ======================================================================

def split_runs(dataset: Path, role: str,
               splits: Path = SPLITS_FILE) -> list[str]:
    """The runs of the boots of a role, without sealed and reserved."""
    div = json.loads(Path(splits).read_text())["dataset"][Path(dataset).name]
    boots = set(div[role])
    folds = json.loads((Path(dataset) / "folds.json").read_text())
    return sorted(r for f, rs in folds.items() if f in boots for r in rs
                  if not forbidden(r))


def split_baselines(dataset: Path, role: str,
                    splits: Path = SPLITS_FILE) -> list[str]:
    """The baselines of the blocks of the boots of a role."""
    blocks = {r.split("__")[0] for r in split_runs(dataset, role,
                                                   splits)}
    folder = Path(dataset) / "sessions"
    return sorted(b for b in (f"{x}__baseline" for x in blocks)
                  if (folder / b).is_dir() and not forbidden(b))


def common_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("mode", choices=("run", "invariance"))
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--protocol", default="P0")
    ap.add_argument("--splits", type=Path, default=SPLITS_FILE)
    ap.add_argument("--run", nargs="*", default=None,
                    help="runs to judge; without, the first --how-many of validation")
    ap.add_argument("--how-many", type=int, default=1)
    ap.add_argument("--session", nargs="*", default=None,
                    help="sessions for score_session; without, the first "
                         "training baseline")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--measures", action="store_true",
                    help="also compute the M12 measures on the judged runs")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--architecture", choices=ARCHITECTURES,
                    default=DEFAULT["architecture"])
    ap.add_argument("--L", type=int, default=DEFAULT["L"])
    ap.add_argument("--latent", type=int, default=DEFAULT["latent"])
    ap.add_argument("--hidden", type=int, default=DEFAULT["hidden"])
    ap.add_argument("--lr", type=float, default=DEFAULT["lr"])
    ap.add_argument("--epochs", type=int, default=DEFAULT["epochs"])
    ap.add_argument("--lotto", type=int, default=DEFAULT["lotto"])
    ap.add_argument("--column-dropout", type=float,
                    default=DEFAULT["column_dropout"])


def hyper_from_args(a) -> dict:
    return {"architecture": a.architecture, "L": a.L, "latent": a.latent,
            "hidden": a.hidden, "lr": a.lr, "epochs": a.epochs,
            "lotto": a.lotto, "column_dropout": a.column_dropout}


def _state_summary(state: dict) -> dict:
    return {k: v for k, v in state.items()
            if k in ("mechanism", "version", "dataset", "protocol", "hyper",
                     "seed", "device", "n_parameters", "boots_fit",
                     "stop_boots", "journal", "shapes",
                     "preparation_seconds", "stop_median_error",
                     "n_adapted_parameters_per_node", "m15", "m16_summary")}


def run_trial(module, a, hyper: dict) -> int:
    """prepare_cell, score_run and score_session, with the shape checks."""
    train_runs = split_runs(a.dataset, "training", a.splits)
    state = module.prepare_cell(a.dataset, a.protocol,
                                 training_run=train_runs, seed=a.seed,
                                 device=a.device, **hyper)
    rows = {"state": _state_summary(state),
            "adaptation_sessions": len(state["adaptation_sessions"]),
            "runs": [], "sessions": []}
    judged = a.run if a.run else split_runs(
        a.dataset, "validation", a.splits)[:a.how_many]
    for r in judged:
        t0 = time.time()
        e = module.score_run(state, a.dataset, a.protocol, r)
        tab = e["table"]
        row = {"run": r, "outcome": e["outcome"], "shape": list(tab.shape),
               "nan": int(tab["score"].isna().sum()) if len(tab) else 0,
               "inf": int(np.isinf(tab["score"].to_numpy(dtype=float)).sum())
               if len(tab) else 0,
               "seconds": round(time.time() - t0, 2),
               "read_sessions": e["read_sessions"],
               "counters": e["counters"]}
        if a.measures and e["outcome"] == "ok":
            m = M12.measures(tab, e.get("target_name", ""))
            m.pop("node_scores", None)
            row["measures"] = m
        rows["runs"].append(row)
    sessions = (a.session if a.session is not None else
                split_baselines(a.dataset, "training",
                                a.splits)[:1])
    for s in sessions:
        t0 = time.time()
        t = module.score_session(state, a.dataset, s)
        rows["sessions"].append({
            "session": s, "shape": list(t.shape),
            "nan": int(t["score"].isna().sum()),
            "columns": list(t.columns), "seconds": round(time.time() - t0, 2)})
    text = json.dumps(rows, indent=1, default=str)
    print(text)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text)
    return 0


def rename_check(module, a, hyper: dict) -> int:
    """Renaming invariance: same scores per window, renamed nodes.

    The map is ONE for all sessions, as in M12, or reference and test would give two names to the same node. The target read from the meta is renamed too, because M16 uses it to choose the positives of the training runs: without it, the check would measure an empty anomalous branch.
    """
    import hashlib

    def fingerprint(tab: pd.DataFrame) -> str:
        v = (tab.groupby("window_id")["score"].apply(
            lambda x: tuple(np.sort(np.round(x.to_numpy(dtype=float), 6))))
            .sort_index())
        return hashlib.sha256(repr(list(v.items())).encode()).hexdigest()[:16]

    train_runs = split_runs(a.dataset, "training", a.splits)
    r = (a.run or split_runs(a.dataset, "validation", a.splits))[0]
    st = module.prepare_cell(a.dataset, a.protocol, training_run=train_runs,
                              seed=a.seed, device=a.device, **dict(hyper))
    true_fp = fingerprint(module.score_run(st, a.dataset, a.protocol, r)["table"])
    orig_load, orig_target = M7.load_session, M7.target_of
    mapping: dict = {}

    def load_renamed(ds, name):
        df, header = orig_load(ds, name)
        df = df.copy()
        for n in sorted(df["node_name"].unique()):
            if n not in mapping:
                mapping[n] = f"node_{len(mapping):05d}"
        df["node_name"] = df["node_name"].map(mapping)
        return df, header

    def target_renamed(meta):
        b = orig_target(meta)
        return mapping.get(b, b)

    try:
        M7.load_session = load_renamed
        M7.target_of = target_renamed
        st2 = module.prepare_cell(a.dataset, a.protocol,
                                   training_run=train_runs, seed=a.seed,
                                   device=a.device, **dict(hyper))
        fake_fp = fingerprint(module.score_run(st2, a.dataset, a.protocol,
                                                   r)["table"])
    finally:
        M7.load_session, M7.target_of = orig_load, orig_target
    outcome = {"run": r, "invariant": true_fp == fake_fp, "original": true_fp,
               "renamed": fake_fp}
    print(json.dumps(outcome, indent=1))
    return 0 if outcome["invariant"] else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    common_arguments(ap)
    a = ap.parse_args(argv)
    hyper = hyper_from_args(a)
    module = sys.modules[__name__]
    if a.mode == "invariance":
        return rename_check(module, a, hyper)
    return run_trial(module, a, hyper)


if __name__ == "__main__":
    raise SystemExit(main())
