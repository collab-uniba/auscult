"""A5: Chronos 2 embeddings and kNN (family A).

For every node and every row i the window of the last LW = 16 rows up to i included (one patch of Chronos 2), with the metrics of the node as variates of the same group; the embedding of every variate is the output of the encoder on the [REG] token (768). The embedding of the node is the concatenation of its variates.
Reference: the windows fully inside rows 1 .. n_ref - 1 of the same run. Score of the node: mean distance from the k = 3 neighbours of the reference, divided by the median of the same distance in the reference (leaving one out); then maximum and mean of the 5 highest nodes.
Usage: CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=6 HF_HUB_OFFLINE=1 python -m ros2_anomaly.bench.s_A_A5_embeddings
"""
import sys
import time

import numpy as np

from ros2_anomaly.bench import s_A_common as A

B = A.B
LW = 16
K = 3


def embeddings(pipe, r, rows, batch=1024):
    """(rows, series, 768) on the GPU: [REG] token of the encoder, node = group."""
    import torch
    nodes = A.per_node(r)
    order = np.concatenate(list(nodes.values()))
    gid = np.concatenate([np.full(len(v), k) for k, v in enumerate(nodes.values())])
    ctx = np.stack([r.z[i - LW + 1:i + 1, order].T for i in rows])         # (rows, series, LW)
    nr, ns, _ = ctx.shape
    ctx = ctx.reshape(nr * ns, LW)
    groups = (np.arange(nr)[:, None] * len(nodes) + gid[None, :]).reshape(-1)
    E = torch.empty((nr * ns, 768), dtype=torch.float32, device="cuda")
    for a, b in A.chunks_per_group(groups, batch):
        c = torch.from_numpy(np.ascontiguousarray(ctx[a:b])).to("cuda", torch.float32)
        g = torch.from_numpy(groups[a:b].astype(np.int64)).to("cuda")
        with torch.no_grad():
            out, *_ = pipe.model.encode(context=c, group_ids=g)
        E[a:b] = out[0][:, -2].float()      # [REG]: after the patches of the context, before the future one
    E = E.reshape(nr, ns, 768)
    inv = np.empty_like(order)
    inv[order] = np.arange(ns)
    return E[:, torch.from_numpy(inv).cuda()]


def knn_scores(r, E, rows):
    import torch
    ref = np.flatnonzero(rows < r.n_ref)
    tst = np.searchsorted(rows, r.idx)
    S = []
    for cols in A.per_node(r).values():
        X = E[:, torch.from_numpy(cols).cuda()].reshape(len(rows), -1)
        R, T = X[ref], X[tst]
        dRR = torch.cdist(R, R)
        dRR.fill_diagonal_(float("inf"))
        loo = dRR.topk(K, largest=False).values.mean(1)
        scale = torch.clamp(loo.median(), min=1e-6)
        dT = torch.cdist(T, R).topk(K, largest=False).values.mean(1)
        S.append((dT / scale).cpu().numpy())
    return np.stack(S, axis=1)


def main(dss):
    pipe = A.load_chronos()
    names = set()
    for ds in dss:
        data = B.load(ds)
        t0 = time.time()
        var = {}
        for run, r in data.items():
            rows = np.arange(LW, int(r.idx.max()) + 1)
            E = embeddings(pipe, r, rows)
            for k, v in A.reduce_series(knn_scores(r, E, rows)).items():
                var.setdefault(k, {})[run] = v
            del E
        sec = time.time() - t0
        names |= set(A.write_variants("A5", ds, var, "Chronos 2 embeddings per node, kNN from the reference",
                                      seconds=sec))
        A.write_log(f"A5 {ds}: {sec:.0f} s")
    A.measure_models(sorted(names), "A5")


if __name__ == "__main__":
    main(sys.argv[1:] or list(A.DATASET))
