"""C2: instantaneous relational MLP (written before the numbers).

As C1 without history: for a node and a window, input = for every family in a fixed slot the current value (zeroed if masked), the mask flag and the presence; output = the value of the 14 families, loss on the masked ones. In scoring every family is masked on its own: a pooled neural theil_sen_pair_residual.
Fixed hyperparameters: 42 -> 256 -> 256 -> 14, GELU, dropout 0.1, AdamW 1e-3.
Usage: CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=6 python -m ros2_anomaly.bench.s_C_relational [seeds...]
"""
import torch

from ros2_anomaly.bench import s_C_common as C


class Network(torch.nn.Module):
    def __init__(self, h=256):
        super().__init__()
        nn = torch.nn
        self.f = nn.Sequential(nn.Linear(3 * C.NF, h), nn.GELU(), nn.Dropout(0.1), nn.Linear(h, h), nn.GELU(),
                               nn.Dropout(0.1), nn.Linear(h, C.NF))

    def forward(self, cur, msk, pres):
        return self.f(torch.cat([cur * (1 - msk), msk, pres], -1))


def loss_fn(pool):
    def f(m, KT, gen):
        cur, pres = pool.A[KT[:, 0], KT[:, 1]], pool.P[KT[:, 0]]
        msk = C.random_mask(pres, gen)
        return C.huber(m(cur, msk, pres), cur, msk)
    return f


def errors(m, pool, KT):
    cur, pres = pool.A[KT[:, 0], KT[:, 1]], pool.P[KT[:, 0]]
    Bn = len(KT)
    msk = (torch.eye(C.NF, device=C.DEV)[None] * pres[:, None, :]).reshape(Bn * C.NF, C.NF)
    rep = lambda v: v[:, None].expand(Bn, C.NF, C.NF).reshape(Bn * C.NF, C.NF)  # noqa: E731
    pred = m(rep(cur), msk, rep(pres)).reshape(Bn, C.NF, C.NF)
    return (torch.diagonal(pred, dim1=1, dim2=2) - cur).abs()


def main():
    C.main_driver("C2_relational", lambda pool: Network(), loss_fn, errors, t_min=1,
                  description="instantaneous MLP, masked metric")


if __name__ == "__main__":
    main()
