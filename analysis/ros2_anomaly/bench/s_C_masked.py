"""C1: node transformer with masked metric (written before the numbers).

For a node and a window t, one token per present metric family: embedding of the family, the last 12 windows of the series up to t-1, the current value at t (zeroed if masked) and the mask flag. The current value of the masked series is predicted. In training the mask is random (one family or 30%); in scoring every family is masked on its own and predicted from its 12 windows and from the others at t.
Fixed hyperparameters: d 64, 2 layers, 4 heads, feed-forward 128, dropout 0.1, AdamW 1e-3.
Usage: CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=6 python -m ros2_anomaly.bench.s_C_masked [seeds...]
"""
import torch

from ros2_anomaly.bench import s_C_common as C

L = 12


class Network(torch.nn.Module):
    def __init__(self, d=64, layers=2, heads=4):
        super().__init__()
        self.inp = torch.nn.Linear(L + 2, d)
        self.family = torch.nn.Embedding(C.NF, d)
        enc = torch.nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.1, batch_first=True)
        self.enc = torch.nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.out = torch.nn.Linear(d, 1)

    def forward(self, history, cur, msk, pres):          # history (B, 14, L); cur, msk, pres (B, 14)
        h = self.inp(torch.cat([history, (cur * (1 - msk))[..., None], msk[..., None]], -1)) + self.family.weight[None]
        h = self.enc(h, src_key_padding_mask=pres == 0)
        return self.out(h)[..., 0]


def inputs(pool, KT):
    K, T = KT[:, 0], KT[:, 1]
    return pool.history(K, T, L).transpose(1, 2), pool.A[K, T], pool.P[K]


def loss_fn(pool):
    def f(m, KT, gen):
        st, cur, pres = inputs(pool, KT)
        msk = C.random_mask(pres, gen)
        return C.huber(m(st, cur, msk, pres), cur, msk)
    return f


def errors(m, pool, KT):
    st, cur, pres = inputs(pool, KT)
    Bn = len(KT)
    eye = torch.eye(C.NF, device=C.DEV)
    rep = lambda v: v[:, None].expand(Bn, C.NF, *v.shape[1:]).reshape(Bn * C.NF, *v.shape[1:])  # noqa: E731
    msk = (eye[None] * pres[:, None, :]).reshape(Bn * C.NF, C.NF)
    pred = m(rep(st), rep(cur), msk, rep(pres)).reshape(Bn, C.NF, C.NF)
    return (torch.diagonal(pred, dim1=1, dim2=2) - cur).abs()


def main():
    C.main_driver("C1_masked", lambda pool: Network(), loss_fn, errors, t_min=2,
                  description="node transformer, history 12, masked metric")


if __name__ == "__main__":
    main()
