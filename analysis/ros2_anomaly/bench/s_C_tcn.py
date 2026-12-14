"""C5: multivariate one-step TCN forecaster per node (written before the numbers).

Input: the 16 windows of the node up to t-1 (asinh(z) of the 14 families in a fixed slot plus the presence, 28 channels, indices kept >= 1); four residual blocks of causal convolutions (kernel 2, dilations 1, 2, 4, 8: receptive field 16), output at the last instant -> the 14 families at t. Score as C1.
Fixed hyperparameters: 64 channels, GELU, dropout 0.1, AdamW 1e-3.
Usage: CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=6 python -m ros2_anomaly.bench.s_C_tcn [seeds...]
"""
import torch

from ros2_anomaly.bench import s_C_common as C

L = 16


class Block(torch.nn.Module):
    def __init__(self, cin, cout, dil):
        super().__init__()
        self.dil = dil
        self.conv = torch.nn.Conv1d(cin, cout, 2, dilation=dil)
        self.res = torch.nn.Conv1d(cin, cout, 1) if cin != cout else torch.nn.Identity()
        self.drop = torch.nn.Dropout(0.1)

    def forward(self, x):
        y = self.conv(torch.nn.functional.pad(x, (self.dil, 0)))
        return self.drop(torch.nn.functional.gelu(y)) + self.res(x)


class Network(torch.nn.Module):
    def __init__(self, c=64):
        super().__init__()
        self.blocks = torch.nn.Sequential(Block(2 * C.NF, c, 1), Block(c, c, 2), Block(c, c, 4), Block(c, c, 8))
        self.out = torch.nn.Linear(c, C.NF)

    def forward(self, history, pres):                    # history (B, L, 14), pres (B, 14)
        x = torch.cat([history, pres[:, None, :].expand(-1, history.shape[1], -1)], -1).transpose(1, 2)
        return self.out(self.blocks(x)[:, :, -1])


def loss_fn(pool):
    def f(m, KT, gen):
        K, T = KT[:, 0], KT[:, 1]
        pres = pool.P[K]
        return C.huber(m(pool.history(K, T, L), pres), pool.A[K, T], pres)
    return f


def errors(m, pool, KT):
    K, T = KT[:, 0], KT[:, 1]
    return (m(pool.history(K, T, L), pool.P[K]) - pool.A[K, T]).abs()


def main():
    C.main_driver("C5_tcn", lambda pool: Network(), loss_fn, errors, t_min=2, description="causal one-step TCN")


if __name__ == "__main__":
    main()
