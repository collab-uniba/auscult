"""C3: network conditioned on the reference (written before the numbers).

For a node and a window, one token per present family: embedding of the family, the summary of the reference OF THE RUN on the raw values (log1p of the median and of the IQR of r.x on the windows 1..n_ref-1), the current raw value log1p(r.x) (zeroed if masked) and the mask flag. The z (asinh) of the masked families is reconstructed: the network must learn what is normal given the reference, that is adapting to the run without a gradient. Trained pooled on reference windows of different runs; score as C1 (every family masked on its own).
Fixed hyperparameters: d 64, 2 layers, 4 heads, feed-forward 128, dropout 0.1, AdamW 1e-3.
Usage: CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=6 python -m ros2_anomaly.bench.s_C_conditioned [seeds...]
"""
import torch

from ros2_anomaly.bench import s_C_common as C


class Network(torch.nn.Module):
    def __init__(self, d=64, layers=2, heads=4):
        super().__init__()
        self.inp = torch.nn.Linear(4, d)
        self.family = torch.nn.Embedding(C.NF, d)
        enc = torch.nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.1, batch_first=True)
        self.enc = torch.nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.out = torch.nn.Linear(d, 1)

    def forward(self, rs, x, msk, pres):                # rs (B, 14, 2); x, msk, pres (B, 14)
        h = self.inp(torch.cat([rs, (x * (1 - msk))[..., None], msk[..., None]], -1)) + self.family.weight[None]
        h = self.enc(h, src_key_padding_mask=pres == 0)
        return self.out(h)[..., 0]


def inputs(pool, KT):
    K, T = KT[:, 0], KT[:, 1]
    return pool.RS[K], pool.X[K, T], pool.A[K, T], pool.P[K]


def loss_fn(pool):
    def f(m, KT, gen):
        rs, x, y, pres = inputs(pool, KT)
        msk = C.random_mask(pres, gen)
        return C.huber(m(rs, x, msk, pres), y, msk)
    return f


def errors(m, pool, KT):
    rs, x, y, pres = inputs(pool, KT)
    Bn = len(KT)
    rep = lambda v: v[:, None].expand(Bn, C.NF, *v.shape[1:]).reshape(Bn * C.NF, *v.shape[1:])  # noqa: E731
    msk = (torch.eye(C.NF, device=C.DEV)[None] * pres[:, None, :]).reshape(Bn * C.NF, C.NF)
    pred = m(rep(rs), rep(x), msk, rep(pres)).reshape(Bn, C.NF, C.NF)
    return (torch.diagonal(pred, dim1=1, dim2=2) - y).abs()


def main():
    C.main_driver("C3_conditioned", lambda pool: Network(), loss_fn, errors, t_min=1,
                  description="transformer conditioned on the raw summary of the reference of the run")


if __name__ == "__main__":
    main()
