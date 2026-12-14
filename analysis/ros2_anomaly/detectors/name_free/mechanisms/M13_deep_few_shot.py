"""M13. DEEP FEW SHOT: the embedding is a network, the prototype is not.

Few-shot methods are usually deep, and M12 has no network: it has 43 weights. The prototypical and siamese models of the paper on Dyson spheres have a real neural embedding.

WHY THE DEPTH SITS ON ONE SIDE ONLY, and this is the heart of the design. Our independent boots are 27, and a network that ADAPTS per episode on 27 episodes overfits. But the ROWS are 1,260,698, and an embedding trained on the rows has plenty to work with. It is the same case as his paper: on Gaia the encoder saw millions of stars, not a handful of tasks.

    the ENCODER       1,260,698 rows   deep, and we can afford it
    the ADAPTATION         27 boots     no parameter, only the prototype

So: a network to learn the space, a median to estimate the centre. On the new robot nothing is trained: a prototype is estimated on its clean boot and it is scored. It is the property that makes the method runnable on the Pro on the first day.

WITHOUT NAMES, and here there are TWO different things that must be said separately:
  1. the node name NEVER enters the network. The input is the 43 depths of the row and nothing else. The renaming check verifies it bit for bit, and a cell that does not pass it comes out FAILED.
  2. THE MASK OF MISSING VALUES IS A NAME IN DISGUISE, and it is the real trap. 42.4% of the cells are entirely empty, and that pattern of absences is an identity fingerprint: the ten nearest neighbours given by the embedding coincide at 41% with those given by the binary vector of absences ALONE, against a random-draw floor of 0.068. A network that sees the imputed vector reads that pattern and learns the identity.
     THE DEFENCE IS IN TRAINING, not in a downstream check: at every step other columns are randomly switched off (`column_dropout`). A network that cannot rely on which columns are present cannot use them as a signature. And the downstream check stays anyway, as a gate.

THE THREE APPROACHES, and they are the declared two plus the one the literature measures best under our constraints:
  prototipico   prototypical loss: the clean rows tighten around their centre, the degraded ones around theirs. It is Snell et al.
  siamese       hinge loss on pairs: clean-clean close, clean-degraded far. It is Koch, Zemel and Salakhutdinov, that is the citation of the declared paper.
  contrastivo   like the prototypical but the anomalies are NOT attracted to each other: +20.7 APR in MOSAD (ECAI 2024, DOI 10.3233/FAIA240716), and for us it is worth more because the target is /move_group in 97.1% of the real-node arm: attracting the labelled positives to each other IS learning /move_group.

From the verification of the screening (1.4 and 5):
  - the network is trained ONCE per cell, on the pool of the white list (`M12.cell_pool`), and not once per run on a pool that contained the test of the split; an in-memory cache avoids retraining it for the same key;
  - the embargo, the origin of the fault windows and the centre of the prototype are those of M12, which is in the same design on purpose;
  - a row with fewer than four columns abstains, as in M12, instead of entering the network as a vector of zeros;
  - the interface is the adapter one: `prepare_cell`, `score_run`, `score_session`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from ros2_anomaly.detectors.name_free.mechanisms import M12_few_shot as M12   # noqa: E402
from ros2_anomaly.detectors.name_free.mechanisms import M7_per_entity_quantiles as M7   # noqa: E402

APPROACHES = ("prototypical", "siamese", "contrastive")


class Encoder(nn.Module):
    """From 43 depths to an embedding. No name among the inputs.

    THE PARAMETER COUNT, declared first because it is the first objection: with dim 64 and two layers they are about 8,700 weights. They look many for 27 boots, and they would be if they adapted per boot. That is not the case: they are trained ONCE on the training rows, which are hundreds of thousands, and for the new robot nothing is touched any more. The honest denominator for these weights is the ROWS, not the episodes, and it must be written next to the number instead of leaving it to a reviewer to find.
    """

    def __init__(self, n_col: int, dim: int = 64, layers: int = 2,
                 out_dim: int = 32):
        super().__init__()
        pieces: list[nn.Module] = []
        width_in = n_col
        for _ in range(layers):
            pieces += [nn.Linear(width_in, dim), nn.LayerNorm(dim), nn.GELU()]
            width_in = dim
        pieces += [nn.Linear(width_in, out_dim)]
        self.net = nn.Sequential(*pieces)

    def forward(self, x):
        z = self.net(x)
        # on the sphere: distances become angles and the scale does not matter,
        # which is what a prototype estimated on few rows needs
        return z / z.norm(dim=1, keepdim=True).clamp_min(1e-8)


def to_tensors(D: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """From the matrix with holes to input and mask.

    The holes become zero AFTER the column has been brought to scale, and the mask comes out separately because it serves the dropout, NOT the network: it is never concatenated to the input, or we would hand it the identity fingerprint.
    """
    X = np.nan_to_num(np.clip(D, -12.0, 12.0), nan=0.0)
    M = np.isfinite(D)
    return (torch.tensor(X, dtype=torch.float32),
            torch.tensor(M, dtype=torch.float32))


def train_encoder(Dp: np.ndarray, Dn: np.ndarray, approach: str, dim: int,
                  layers: int, out_dim: int, epochs: int, batch: int, lr: float,
                  column_dropout: float, temperature: float, margin: float,
                  seed: int, device: str) -> tuple[Encoder, dict]:
    """Trains the encoder on the rows. Clean against degraded."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)
    n_col = Dp.shape[1]
    net = Encoder(n_col, dim, layers, out_dim).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)

    Xp, Mp = to_tensors(Dp)
    Xn, Mn = to_tensors(Dn)
    Xp, Mp, Xn, Mn = Xp.to(dev), Mp.to(dev), Xn.to(dev), Mn.to(dev)
    g = torch.Generator(device="cpu").manual_seed(seed)
    log = {"start_loss": None, "end_loss": None,
           "n_parameters": sum(p.numel() for p in net.parameters()),
           "n_clean_rows": int(Xp.shape[0]),
           "n_degraded_rows": int(Xn.shape[0])}

    for ep in range(epochs):
        ip = torch.randint(0, Xp.shape[0], (batch,), generator=g).to(dev)
        iq = torch.randint(0, Xp.shape[0], (batch,), generator=g).to(dev)
        inn = torch.randint(0, Xn.shape[0], (batch,), generator=g).to(dev)
        # COLUMN DROPOUT IS THE DEFENCE AGAINST THE FINGERPRINT MASK:
        # by randomly switching off present columns, the pattern of absences stops
        # being a stable signature and the network cannot use it to
        # recognise the node. It is applied to the three views together.
        def view(X, M, idx):
            x, m = X[idx], M[idx]
            if column_dropout > 0:
                keep = (torch.rand(x.shape, device=dev) > column_dropout)
                x = x * keep * m
            return x
        zp, zq, zn = (net(view(Xp, Mp, ip)), net(view(Xp, Mp, iq)),
                      net(view(Xn, Mn, inn)))

        if approach == "siamese":
            # hinge on pairs, as Koch et al.
            d_pos = (zp - zq).pow(2).sum(1)
            d_neg = (zp - zn).pow(2).sum(1)
            loss = torch.relu(d_pos - d_neg + margin).mean()
        else:
            # prototypical: centres computed INSIDE the batch, then entropy
            c_clean = zp.mean(0, keepdim=True)
            c_clean = c_clean / c_clean.norm().clamp_min(1e-8)
            c_deg = zn.mean(0, keepdim=True)
            c_deg = c_deg / c_deg.norm().clamp_min(1e-8)
            z = torch.cat([zq, zn], 0)
            y = torch.cat([torch.zeros(zq.shape[0], dtype=torch.long),
                           torch.ones(zn.shape[0], dtype=torch.long)]).to(dev)
            logit = torch.stack([(z @ c_clean.T).squeeze(1),
                                 (z @ c_deg.T).squeeze(1)], 1) / temperature
            if approach == "contrastive":
                # THE ANOMALIES ARE NOT ATTRACTED TO EACH OTHER. Only the
                # term of the clean rows towards their centre is kept, plus the
                # push that moves the degraded ones away from the clean centre. The
                # centre of the degraded attracts nobody.
                loss = (nn.functional.cross_entropy(
                    logit[y == 0], y[y == 0]) +
                    torch.relu((zn @ c_clean.T).squeeze(1) - 0.0).mean())
            else:
                loss = nn.functional.cross_entropy(logit, y)

        opt.zero_grad()
        loss.backward()
        opt.step()
        if ep == 0:
            log["start_loss"] = float(loss.item())
        if ep % 10 == 0 and os.environ.get("LAUNCH_CURVE"):         # For the curves in MLflow
            with open(os.environ["LAUNCH_CURVE"], "a") as hc:
                hc.write(json.dumps(dict(name="M13", step=ep, loss=float(loss.item()))) + "\n")
    log["end_loss"] = float(loss.item())
    net.eval()
    return net, log


@torch.no_grad()
def embed(net: Encoder, D: np.ndarray, device: str,
          chunk: int = 65536) -> np.ndarray:
    dev = torch.device(device)
    X, _ = to_tensors(D)
    out = []
    for i in range(0, X.shape[0], chunk):
        out.append(net(X[i:i + chunk].to(dev)).cpu().numpy())
    return np.vstack(out) if out else np.zeros((0, 1), dtype=float)


# THE ADAPTER INTERFACE, the same as M12.
#
# Training the network ONCE PER RUN would use a
# pool that changed with the judged run (everything minus the judged folds and
# minus the fold of the run). The pool is the white list of the cell and
# does not depend on the run, so the network is trained ONCE in
# `prepare_cell` and kept in memory: the same key (pool, network
# hyperparameters, seed, device) does not retrain it. The prototype instead stays
# per run, and it is the point of the design: it is estimated on the support of the run, in the
# space the network learned elsewhere.

VERSION = "M13 1.1, screening"

# The hyperparameters with their defaults: they are those of the runner
# (run_mechanisms.py) and they coincide with the main.
DEFAULT_HYPER = dict(approach="prototypical", alpha=0.5, dim=64, strata=2,
                    output=32, epochs=400, lotto=512, lr=1e-3,
                    column_dropout=0.3, temperature=0.1, margin=0.5,
                    exclude_target=False, loo=True)

_NET_CACHE: dict = {}


def hyper_m13(hyper: dict) -> dict:
    """The hyperparameters with their defaults, and an unknown key dies."""
    unknown = sorted(set(hyper) - set(DEFAULT_HYPER))
    if unknown:
        raise ValueError(f"unknown hyperparameters for M13: {unknown}; "
                         f"the real ones are {sorted(DEFAULT_HYPER)}")
    kw = dict(DEFAULT_HYPER)
    kw.update(hyper)

    def _bool(v) -> bool:
        if isinstance(v, str):
            return v.strip().lower() in ("1", "true", "si", "yes")
        return bool(v)

    out = dict(approach=str(kw["approach"]), alpha=float(kw["alpha"]),
               dim=int(kw["dim"]), strata=int(kw["strata"]),
               output=int(kw["output"]), epochs=int(kw["epochs"]),
               lotto=int(kw["lotto"]), lr=float(kw["lr"]),
               column_dropout=float(kw["column_dropout"]),
               temperature=float(kw["temperature"]),
               margin=float(kw["margin"]),
               exclude_target=_bool(kw["exclude_target"]),
               loo=_bool(kw["loo"]))
    if out["approach"] not in APPROACHES:
        raise ValueError(f"unknown approach {out['approach']!r}: "
                         f"they are {APPROACHES}")
    return out


def _informative(D: np.ndarray) -> np.ndarray:
    """The rows with at least MIN_COLUMNS columns, the rule of M12.

    In M12 a row with fewer than four columns abstains (`outside_share` sets it to NaN). In M13 an empty row entered the network as a vector of zeros and came out with a score, always the same: it was not an abstention, it was a constant value in disguise, and in the maximum over the nodes of a window it could decide alone. And the same rows voted the prototype, which on the robot, where more than half of the cells have no reference, risked becoming the embedding of zero. Now M13 abstains where M12 abstains, and the comparison between the two stays the price of the network.
    """
    return np.isfinite(D).sum(axis=1) >= M12.MIN_COLUMNS


def prepare_cell(dataset: Path, protocol: str, *,
                  training_run: list[str] | None, seed: int,
                  device: str = "auto", **hyper) -> dict:
    """The pool of the cell and the network, trained ONCE on the fixed pool.

    The training rows come from the white list only: the clean ones are the supports of the runs of the list, cut by the embargo; the degraded ones are their injected windows. If the pool is too poor the state carries the outcome and no run is scored: a network trained on fewer than 50 rows is not a network.
    """
    kw = hyper_m13(hyper)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if not training_run:
        raise ValueError(
            "M13 learns the space from the pool and the white list of the training "
            "runs is missing: «everything that is not judged» is not taken, "
            "because in wave_10 it contained the test of the split")
    training_pool = M12.cell_training_pool(dataset, protocol, training_run,
                         kw["exclude_target"], kw["loo"])
    Da, _ = training_pool["anomalous"]
    Dclean = training_pool["clean"]
    state = {"mechanism": "M13", "version": VERSION,
             "dataset": str(dataset), "protocol": protocol, "hyper": kw,
             "seed": int(seed), "device": device,
             "cols": training_pool["cols"], "training_pool": training_pool,
             "training_run": sorted(training_run),
             "adaptation_sessions": list(training_pool["sessions"]),
             "anomalous_only_sessions": list(training_pool["anomalous_only_sessions"]),
             "network": None, "centre_a": None, "outcome": "ok",
             "counters": {**training_pool["counters"], "device": device}}
    if Da.shape[0] < 50 or Dclean.shape[0] < 50:
        state["outcome"] = "few_rows_per_train"
        return state

    # CANONICAL ORDER WITHOUT NAMES: the rows arrive sorted by node name,
    # and the batch sampling takes them by position. Without this
    # reordering renaming would change the batches and so the weights, which is
    # exactly the defect the gate found in M12.
    Dclean = Dclean[np.lexsort(np.nan_to_num(Dclean, nan=-1e18).T)]
    Da = Da[np.lexsort(np.nan_to_num(Da, nan=-1e18).T)]

    key = (training_pool["key"], kw["approach"], kw["dim"], kw["strata"],
           kw["output"], kw["epochs"], kw["lotto"], kw["lr"],
           kw["column_dropout"], kw["temperature"], kw["margin"],
           int(seed), device)
    if key in _NET_CACHE:
        net, log = _NET_CACHE[key]
        state["counters"]["network_from_cache"] = 1
    else:
        net, log = train_encoder(Dclean, Da, kw["approach"], kw["dim"],
                                 kw["strata"], kw["output"], kw["epochs"],
                                 kw["lotto"], kw["lr"], kw["column_dropout"],
                                 kw["temperature"], kw["margin"], int(seed),
                                 device)
        _NET_CACHE[key] = (net, log)
        state["counters"]["network_from_cache"] = 0
    state["network"] = net
    state["counters"].update(log)

    if kw["approach"] != "siamese" and kw["alpha"] > 0:
        # The prototype of degradation is a fact of the CELL: it comes from the pool,
        # so it is estimated once, on the informative rows only.
        Za = embed(net, Da[_informative(Da)], device)
        if Za.shape[0] >= 10:
            centre_a = np.median(Za, axis=0)
            state["centre_a"] = centre_a / max(float(np.linalg.norm(centre_a)),
                                               1e-8)
    return state


def _score(state: dict, df_ref: pd.DataFrame, header: list[str],
           ref_name: str, df_test: pd.DataFrame, meta: dict | None,
           run: str | None) -> dict:
    """Same chain as M12: ONLY the embedding changes.

    It is on purpose: if the comparison between M12 and M13 must measure the price of the network, everything else must be identical, or the difference is the sum of ten differences and says nothing. So the same embargo, the same origin of the fault windows and the same abstention apply here.
    """
    kw = state["hyper"]
    cols = M7.useful_columns(header)
    counters: dict = {"columns": len(cols), "device": state["device"],
                      "window_embargo": M12.EMBARGO_WINDOWS}
    if list(cols) != list(state["cols"]):
        return {"outcome": "columns_differ_from_training_pool", "counters": counters}
    window_s = float((meta or {}).get("window_size_s", 10.0))
    # The origin before the edges of the meter, if removed (M7.w0_of)
    w0 = M7.w0_of(df_test)

    support, ref_removed, limit = M7.trim_support(df_ref, ref_name,
                                                  M12.EMBARGO_WINDOWS)
    judged = df_test
    test_removed = 0
    if limit is not None and M7.internal_boundary(ref_name, run):
        wt_all = df_test["window_id"].to_numpy(dtype=np.int64)
        test_removed = int(np.unique(wt_all[wt_all < limit]).size)
        judged = df_test[wt_all >= limit]
    counters.update(windows_removed_ref_embargo=ref_removed,
                    test_windows_removed_in_sample=test_removed)

    state_m7, census = M7.build_state(support, cols)
    if not state_m7:
        return {"outcome": "without_state", "counters": counters}
    Dt, Ft, nodes_t, wt, cols = M12.matrix(judged, cols, state_m7,
                                           kw["loo"])
    if Dt.shape[0] == 0:
        return {"outcome": "empty_test", "counters": counters}
    Dr, Fr, _, wr, _ = M12.matrix(support, cols, state_m7, loo=True)
    anom = (M7.anomalous_windows_by_row(wt, meta, window_s, w0)
            if meta is not None else np.zeros(len(wt), dtype=bool))

    # THE FIELDS OF GATE G1 ARE COMPUTED HERE TOO, and they must be the
    # SAME as M12. Measured: without them 1,808 cells of M13
    # came out «the prototype has 0 median votes per column», that is rejected by
    # a field nobody filled. The prototype of M13 lives in the space
    # of the network and not per column, but the vote count stays the right measure
    # of one thing: whether the INPUT of the network is populated. And the two gates
    # must stay identical, or the comparison between M12 and M13 does not measure the
    # price of the network but the difference between two rulebooks.
    _, votes_ref = M12.prototype_per_column(Dr, Fr)
    training_pool = state["training_pool"]
    counters.update(n_ref_rows=int(Dr.shape[0]), n_test_rows=int(Dt.shape[0]),
                    medians_votes=int(np.median(votes_ref)) if votes_ref.size else 0,
                    min_votes=int(votes_ref.min()) if votes_ref.size else 0,
                    n_anomalous_rows=int(training_pool["anomalous"][0].shape[0]),
                    n_clean_rows_outside=int(training_pool["clean"].shape[0]),
                    n_training_pool_runs=int(len(training_pool["runs"])))
    for k in ("start_loss", "end_loss", "n_parameters",
              "n_clean_rows", "n_degraded_rows", "network_from_cache"):
        if k in state["counters"]:
            counters[k] = state["counters"][k]

    net, dev = state["network"], state["device"]
    # THE PROTOTYPE, AND HERE THERE IS NO PARAMETER: it is estimated on the SUPPORT of
    # this recording, in the space the network learned elsewhere. It is
    # the step that on the Pro is done on the first day. Only the informative
    # rows vote (`_informative`).
    alive_r = _informative(Dr)
    Zr = embed(net, Dr[alive_r], dev)
    if Zr.shape[0] < 10:
        return {"outcome": "support_too_short", "counters": counters}
    Zt = embed(net, Dt, dev)
    alive_t = _informative(Dt)
    centre_n = np.median(Zr, axis=0)
    centre_n = centre_n / max(float(np.linalg.norm(centre_n)), 1e-8)
    p_normal = np.where(alive_t, 1.0 - (Zt @ centre_n), np.nan)

    if state.get("centre_a") is not None:
        p_anomalous = np.where(alive_t, Zt @ state["centre_a"], np.nan)
        # WARNING from the screening, the same as M12: the min-max is estimated
        # on the scored session, and a threshold across sessions suffers from it.
        score = (kw["alpha"] * M12.minmax(p_anomalous) +
                 (1.0 - kw["alpha"]) * M12.minmax(p_normal))
        counters["branch"] = f"due rami, alfa={kw['alpha']}"
    else:
        score = p_normal
        counters["branch"] = "normal only"

    tab = pd.DataFrame({"node_name": nodes_t, "window_id": wt,
                        "score": score, "anomalous": anom})
    counters["mask_selectivity"] = M12.mask_selectivity(Dt, Ft, score)
    counters["n_abstained_rows"] = int((~np.isfinite(score)).sum())
    return {"outcome": "ok", "table": tab, "counters": counters}


def score_run(state: dict, dataset: Path, protocol: str, run: str
                  ) -> dict:
    """A judged run, with the network of the cell. Same shape as M12."""
    if protocol != state["protocol"]:
        raise ValueError(f"the state is for {state['protocol']} and the run is "
                         f"requested on {protocol}")
    if state.get("outcome") != "ok":
        # The pool was not enough: no session is read, and the run says so.
        return {"run": run, "outcome": state["outcome"], "target_name": "",
                "table": None, "counters": dict(state["counters"]),
                "read_sessions": [], "approach": state["hyper"]["approach"]}
    meta = M7.read_meta(dataset, protocol, run)
    ref_name = M7.session_of(meta, "ref")
    test_name = M7.session_of(meta, "test")
    read = [M7.session_name(ref_name), M7.session_name(test_name)]
    df_ref, header = M7.load_session(dataset, ref_name)
    df_test, _ = M7.load_session(dataset, test_name)
    out = _score(state, df_ref, header, ref_name, df_test, meta, run)
    return {"run": run, "outcome": out["outcome"], "target_name": M7.target_of(meta),
            "table": out.get("table"), "counters": out.get("counters", {}),
            "read_sessions": read, "approach": state["hyper"]["approach"]}


def score_session(state: dict, dataset: Path, session: str
                       ) -> pd.DataFrame:
    """A baseline outside a run, with the same support as M12."""
    if state.get("outcome") != "ok":
        return M12._empty_table(state["outcome"], [])
    ref, support_run, reason = M7.session_support(
        dataset, state["protocol"], session)
    if ref is None:
        return M12._empty_table(reason, [])
    read = [M7.session_name(ref), M7.session_name(session)]
    df_ref, header = M7.load_session(dataset, ref)
    df_t, _ = M7.load_session(dataset, M7.session_path(session))
    out = _score(state, df_ref, header, ref, df_t, None, None)
    if out["outcome"] != "ok":
        return M12._empty_table(out["outcome"], read, out.get("counters"))
    tab = out["table"][["node_name", "window_id", "score"]].copy()
    tab.attrs.update(outcome="ok", read_sessions=read,
                     support=M7.session_name(ref), staging_run=support_run,
                     counters=out["counters"])
    return tab


def run_run(dataset: Path, protocol: str, run: str, approach: str,
               alpha: float, dim: int, strata: int, output: int, epochs: int,
               lotto: int, lr: float, column_dropout: float,
               temperature: float, margin: float, seed: int,
               exclude_target: bool, loo: bool,
               device: str = "auto",
               training_run: list[str] | None = None) -> dict:
    """One recording, for the main and for the renaming check.

    Wrapper of `prepare_cell` and `score_run`. With the network cache, the main that calls this function run by run still trains ONCE: the pool is the same for all.
    """
    if training_run and run in set(training_run):
        raise ValueError(f"{run} is in the white list of the pool and is also "
                         "judged: it is the leak the list must prevent")
    state = prepare_cell(dataset, protocol,
                          training_run=training_run, seed=seed,
                          device=device, approach=approach,
                          alpha=alpha, dim=dim, strata=strata, output=output,
                          epochs=epochs, lotto=lotto, lr=lr,
                          column_dropout=column_dropout,
                          temperature=temperature, margin=margin,
                          exclude_target=exclude_target, loo=loo)
    r = score_run(state, dataset, protocol, run)
    if r["outcome"] != "ok":
        return {"run": run, "outcome": r["outcome"], **r["counters"]}
    return {"run": run, "outcome": "ok", "target_name": r["target_name"],
            "table": r["table"], "approach": approach,
            **r["counters"]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=("run", "invariance"))
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--protocol", default="P0")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--how-many", type=int, default=0)
    ap.add_argument("--run", default=None)
    # The folds are declared, not deduced
    ap.add_argument("--judged-folds", nargs="*", default=None,
                    help="the boots to judge; without them, the main refuses")
    ap.add_argument("--training-folds", nargs="*", default=None,
                    help="the boots of the pool: the WHITE LIST")
    ap.add_argument("--approach", choices=APPROACHES, default="prototypical")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--strata", type=int, default=2)
    ap.add_argument("--output", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--lotto", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--column-dropout", type=float, default=0.3,
                    help="THE DEFENCE against the fingerprint mask: how many "
                         "present columns are randomly switched off at each step")
    ap.add_argument("--temperature", type=float, default=0.1)
    ap.add_argument("--margin", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude-target", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-loo", action="store_true")
    a = ap.parse_args(argv)

    try:
        run, training_pool = M12.main_lists(a.dataset, a.protocol,
                                   a.judged_folds,
                                   a.training_folds, a.run)
    except SystemExit as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    if not training_pool:
        print("REFUSED: M13 learns from the pool and --training-folds is empty",
              file=sys.stderr)
        return 2
    kw = dict(approach=a.approach, alpha=a.alpha, dim=a.dim, strata=a.strata,
              output=a.output, epochs=a.epochs, lotto=a.lotto, lr=a.lr,
              column_dropout=a.column_dropout, temperature=a.temperature,
              margin=a.margin, seed=a.seed,
              exclude_target=a.exclude_target, loo=not a.no_loo,
              device=a.device, training_run=training_pool)

    if a.how_many:
        run = run[:a.how_many]

    if a.mode == "invariance":
        rows = [dict(run=r, **rename_check(a.dataset, a.protocol, r, **kw))
                for r in run]
        print(json.dumps(rows, indent=1))
        return 0 if all(x.get("invariant") for x in rows) else 1

    rows = []
    for r in run:
        try:
            e = run_run(a.dataset, a.protocol, r, **kw)
        except Exception as exc:
            rows.append({"run": r, "outcome": "exception", "error": repr(exc)})
            continue
        if e.get("outcome") != "ok":
            rows.append({k: v for k, v in e.items() if k != "table"})
            continue
        tab = e.pop("table")
        e.update(M12.measures(tab, e.get("target_name", "")))
        verdict, reason = M12.gate(e)
        e["gate"], e["reason_gate"] = verdict, reason
        e.pop("node_scores", None)
        rows.append(e)

    good = [x for x in rows if x.get("outcome") == "ok"]
    print(f"\n{a.approach} (deep): {len(good)} runs out of {len(rows)}")
    for field in ("auc_pr", "first_place", "rank_norm"):
        v = [x[field] for x in good if field in x
             and np.isfinite(float(x[field]))]
        if v:
            print(f"  {field:14s} median {np.median(v):.4f}  n={len(v)}")
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "rows.json").write_text(json.dumps(rows, indent=1,
                                                     default=str))
    return 0


def rename_check(dataset: Path, protocol: str, run: str, **kw) -> dict:
    """Same check as M12, on the same principle: the fingerprint is on the
    scores per window, not on the order of the rows."""
    import hashlib

    def fingerprint(tab: pd.DataFrame) -> str:
        v = (tab.groupby("window_id")["score"].apply(
            lambda x: tuple(np.sort(np.round(x.to_numpy(dtype=float), 6))))
            .sort_index())
        return hashlib.sha256(repr(list(v.items())).encode()).hexdigest()[:16]

    a = run_run(dataset, protocol, run, **kw)
    if a.get("outcome") != "ok":
        return {"outcome": a.get("outcome"), "invariant": None}
    true_fp = fingerprint(a["table"])
    orig = M7.load_session
    mapping: dict = {}

    def renamed(ds, name):
        df, header = orig(ds, name)
        df = df.copy()
        for n in sorted(df["node_name"].unique()):
            if n not in mapping:
                mapping[n] = f"node_{len(mapping):05d}"
        df["node_name"] = df["node_name"].map(mapping)
        return df, header

    # Pool and network are emptied before and after: built with the true names,
    # they would be reused by the run with the fake names and the check would see
    # nothing.
    M12._TRAINING_POOL_CACHE.clear()
    _NET_CACHE.clear()
    try:
        M7.load_session = renamed
        b = run_run(dataset, protocol, run, **kw)
    finally:
        M7.load_session = orig
        M12._TRAINING_POOL_CACHE.clear()
        _NET_CACHE.clear()
    if b.get("outcome") != "ok":
        return {"outcome": b.get("outcome"), "invariant": None}
    return {"invariant": bool(true_fp == fingerprint(b["table"])), "original": true_fp}


if __name__ == "__main__":
    raise SystemExit(main())
