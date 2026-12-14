"""C4: Deep SVDD per node (written before the numbers).

Simple features of the node at window t, in a fixed slot per family: current asinh(z), difference at 1 and at 3 windows (indices kept >= 1), presence: 56 numbers. Network without bias terms, center = mean of the outputs of the initial network on the training data (components below 0.01 moved to +-0.01), loss = squared distance from the center. Node = distance / 0.9 quantile of the distances of the same node on the reference of the run (floor 0.1 times the median of the reference distances of the pool); window = maximum over the nodes.
Fixed hyperparameters: 56 -> 128 -> 64 -> 32, LeakyReLU, Adam 1e-4, decay 1e-6 (as Ruff et al. 2018).
Usage: CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=6 python -m ros2_anomaly.bench.s_C_svdd [seeds...]
"""
import torch

from ros2_anomaly.bench import s_C_common as C


class Network(torch.nn.Module):
    def __init__(self):
        super().__init__()
        nn = torch.nn
        self.f = nn.Sequential(nn.Linear(4 * C.NF, 128, bias=False), nn.LeakyReLU(), nn.Linear(128, 64, bias=False),
                               nn.LeakyReLU(), nn.Linear(64, 32, bias=False))
        self.register_buffer("c", torch.zeros(32))

    def forward(self, v):
        return ((self.f(v) - self.c) ** 2).sum(-1)


def features(pool, KT):
    K, T = KT[:, 0], KT[:, 1]
    a = pool.A[K, T]
    a1 = pool.A[K, (T - 1).clamp(min=1)]
    a3 = pool.A[K, (T - 3).clamp(min=1)]
    return torch.cat([a, a - a1, a - a3, pool.P[K]], -1)


def build(pool):
    m = Network().to(C.DEV)
    tr, _ = pool.reference_indices(2)
    with torch.no_grad():
        c = torch.cat([m.f(features(pool, tr[i:i + 65536])) for i in range(0, len(tr), 65536)]).mean(0)
    c[(c.abs() < 0.01) & (c < 0)] = -0.01
    c[(c.abs() < 0.01) & (c >= 0)] = 0.01
    m.c.copy_(c)
    return m


def loss_fn(pool):
    return lambda m, KT, gen: m(features(pool, KT)).mean()


def errors(m, pool, KT):
    return m(features(pool, KT))


def main():
    C.main_driver("C4_svdd", build, loss_fn, errors, t_min=2, description="node Deep SVDD", lr=1e-4, wd=1e-6)


if __name__ == "__main__":
    main()
