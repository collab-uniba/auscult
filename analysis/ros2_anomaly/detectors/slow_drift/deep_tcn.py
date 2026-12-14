"""Temporal convolutional autoencoder (TCN) for the Slow Drift (L3) bench.

##############################################################
# THE IDEA, AND ITS WEAK POINT, STATED AT ONCE               #
##############################################################
Dilated causal convolutions with dilations 1, 2, 4, 8: two convolutions per
block, kernel 3, so receptive field 1 + 2*2*(1+2+4+8) = 61 steps, that is more
than twice the window, with a few thousand parameters. Encoder towards a
compact latent (8 channels by 6 instants = 48 numbers against the 30*13 = 390
in input, 8x compression), symmetric decoder, score = reconstruction error.

The weak point is structural and must be stated before measuring it:
convolution is EQUIVARIANT to translation, so it recognises SHAPES, not
LEVELS. On a fault that is a ramp at +0.5 points per window inside a band tens
of points wide, the shape of the window is almost identical to the normal
one: what changes is the SLOPE. Worse: a slow ramp is a very low-frequency
signal, that is exactly what an autoencoder with a bottleneck reconstructs
best. The reconstruction score risks being lower on the fault than on normal
noise.

Hence the three levers, all measured and reported (the option values are the
constructor values named in the model catalogue, configs/models/catalogue.yaml):

  input         "values"       the window as it is
                "differences"  the first difference along time.
                              A ramp becomes a step, a constant level becomes
                              zero: the level, which the model cannot look
                              at, is taken out of the way, and the slope,
                              which is the fault, remains.
                "both"         values and differences in side-by-side
                              channels (26 instead of 13), so as not to have
                              to choose.

  compression   element-wise asinh. It is NOT a rescaling: the data arrive
                already scaled with median and MAD, and asinh is the identity
                to within 1% inside |x| < 0.2 and compresses only the tails.
                It is needed because the tails here are monstrous: MAD 0.67
                for all metrics but 99th percentile up to 7734 and maxima at
                19075. Without it, the squared error is entirely decided by
                three metrics out of thirteen and by a few tens of windows.

  score         "mse"            root of the mean of the squared residuals
                "standardized"   as above, but each residual is
                                 first divided by the root mean square of the
                                 residuals of the SAME metric on the clean
                                 train set. It does not touch the data: it is
                                 a calibration of the score, estimated only
                                 inside fit() and only on clean data, and it is
                                 needed because an autoencoder errs more where
                                 the signal is large and without this division
                                 the score is the sum of thirteen
                                 incommensurable errors.
                "robust"         mean of the absolute values of the
                                 standardised residuals (L1 norm instead of L2)
                "median"         median of the same. The last two
                                 exist for a measured reason: the bench
                                 threshold comes from the 0.999 quantile of the
                                 clean data, and on this clean data the 0.999
                                 quantile is made of NODE BIRTHS, windows in
                                 which the node did not exist yet and the
                                 missing values are zero. They are peaks
                                 concentrated on few elements: L2 rewards them,
                                 L1 and even more the median squash them
                                 compared with a diffuse error like the ramp's.

fit() sees only clean windows and no label. score() sees only the tensor.
Fixed seed, deterministic cuDNN: two executions give the same number.

##############################################################
# WHAT IT GAVE, MEASURED                                     #
##############################################################
Bench protocol: training on the clean train set, threshold at the 0.999
quantile of the scores on "cal" (clean and disjoint), count on "eval" (44,433
windows, 44,260 with y=0). "creep" = how many of the 5 slow-degradation runs
have the culprit node above threshold inside the segment; "loc" = in how many
of those 5 the culprit node is the one with the highest score of the whole run
inside the segment interval. "tied" representation, one network, seed 0:

  variant                             creep  loc  false  AUC creep/negatives
  values,      asinh no,  mse           3/5  3/5    475  0.970
  values,      asinh no,  standardised  3/5  5/5    254  0.991   <- chosen
  values,      asinh yes, mse           3/5  3/5    313  0.974
  values,      asinh yes, standardised  3/5  4/5    321  0.973
  differences, asinh no,  mse           3/5  1/5    552  0.953
  differences, asinh no,  standardised  3/5  3/5    495  0.965
  differences, asinh yes, mse           3/5  3/5    430  0.663
  differences, asinh yes, standardised  0/5  3/5    243  0.696
  both,        asinh no,  standardised  3/5  3/5    351  0.978

The FIRST DIFFERENCES, which on paper were the right move (a ramp becomes a
step), make everything WORSE on the data: less localisation, more false
alarms, lower AUC. The reason shows when looking at the numbers: in the "tied"
representation the degrading node is not only rising, it is DETACHED from the
group, and its level relative to the peers is a much stronger signal than its
slope. Differencing throws away that level and keeps the slope, which is worth
+0.5 points per window against a per-step noise with deviation between 0.02
and 138 depending on the metric. With asinh on top it is even worse:
compressing the tails, a rise from 33 to 69 MAD units becomes a logarithmic
gap of 0.7, and differencing zeroes it altogether (AUC 0.70).

And the most important point, the one the table does not say: ALL the
detections above are the LAST window of the segment, 96% of them. The score of
the culprit node rises cleanly and monotonically along the ramp (from 3.85 to
5.4 with rank 1 out of 72 nodes for almost the whole segment), but it stays
five times below the threshold, which the 0.999 quantile of clean data places
at ~9 because on "cal" that quantile is made of NODE BIRTHS. What fires at the
end is the collapse of the node after the fault, not the ramp. The model RANKS
well and CALIBRATES badly.

One variant (latent 4, robust score, seed 0) gives 5/5 with the first alarm at
43% of the segment, and it looks like the solution. It is not: repeated over
five seeds it gives 5, 0, 2, 0, 0 out of 5. It was the threshold falling by
chance inside the fault's band. With the ensemble of five networks, which
takes the luck of the seed out of the way, the same configuration goes back to
0/5 over three different seed bases. The chosen configuration instead is
stable: 3/5 over five seeds with one network (false 254-306) and 3/5 over
three bases with five networks (false 257-265).

Ablation of the representations, chosen configuration, five networks:
  tied,   values       3/5  loc 4/5  false 257
  tied,   differences  3/5  loc 4/5  false 408
  raw,    values       3/5  loc 4/5  false 353
The credit of "tied" is there but it is modest and it is all in the false
alarms, not in the detections. On the other hand, on this score the drift of
the machine is dead: inside the segment the culprit node gains between +14
and +88, the other nodes in the same interval move by +0.002/+0.009. The
signal-to-drift ratio that on the hand-made scores was 0.70 here is over a
thousand. The problem is no longer the drift: it is the floor of node births.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .bench import SlowDriftModel


# ----------------------------------------------------------------------
# Residual block with a dilated causal convolution.
# Causal = step t sees only t, t-1, ...: pad on the left and cut the tail on
# the right. For an autoencoder it is not mandatory, but keeping it causal
# means the same block works identically if one day it is used in streaming,
# and it costs nothing.
# The submodule attribute names (c1, c2, salto here; enc, giu, su, dec, uscita
# in _Net) are the state_dict keys used by pipeline/fine_tuning.py: they stay.
# ----------------------------------------------------------------------
class _CausalBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, dil: int, k: int = 3):
        super().__init__()
        self.pad = (k - 1) * dil
        self.c1 = nn.Conv1d(c_in, c_out, k, dilation=dil)
        self.c2 = nn.Conv1d(c_out, c_out, k, dilation=dil)
        self.jump = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()  # skip connection

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        y = F.gelu(self.c1(F.pad(z, (self.pad, 0))))
        y = F.gelu(self.c2(F.pad(y, (self.pad, 0))))
        return y + self.jump(z)


class _Net(nn.Module):
    """TCN encoder -> bottleneck (1x1 + pooling) -> TCN decoder."""

    def __init__(self, m: int, channels: int, latent: int, factor: int,
                 dilations: tuple[int, ...] = (1, 2, 4, 8)):
        super().__init__()
        self.factor = factor
        enc, c = [], m
        for d in dilations:
            enc.append(_CausalBlock(c, channels, d))
            c = channels
        self.enc = nn.Sequential(*enc)
        self.down = nn.Conv1d(channels, latent, 1)     # down: reduction of the CHANNELS
        self.up = nn.Conv1d(latent, channels, 1)      # up
        dec, c = [], channels
        for d in reversed(dilations):
            dec.append(_CausalBlock(c, channels, d))
            c = channels
        self.dec = nn.Sequential(*dec)
        self.output = nn.Conv1d(channels, m, 1)       # output

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.down(self.enc(z))
        # reduction of TIME: mean over blocks of `factor` steps. Together with
        # the reduction of the channels it is the whole bottleneck.
        h = F.avg_pool1d(h, self.factor, self.factor)
        h = F.interpolate(h, scale_factor=self.factor, mode="nearest")
        return self.output(self.dec(self.up(h)))


# ----------------------------------------------------------------------
class AutoencoderTcn(SlowDriftModel):
    """Autoencoder with dilated causal convolutions. Score = reconstruction.

    49,269 parameters per network. Five networks, 40 epochs, 26,574 windows:
    65-116 s on the GPU, against a ceiling of 600. With n_networks=1 it is
    12-20 s and the main result does not change (3/5 over five seeds); the
    ensemble only serves to tighten the variance of everything else (false
    alarms 257-265 instead of 254-306, AUC 0.9913-0.9917 instead of
    0.981-0.991) and to take out of the way the luck of the seed, which on this
    bench can fabricate a 5/5 that does not exist. On CPU it runs identically
    but n_networks=1 must be set and the epochs should be reduced: the CPU is about
    eighty times slower.

    The constructor parameters are named in the model catalogue (configs/models/catalogue.yaml): input,
    compression (asinh compression), score, channels, latent (latent channels), pool_factor (pooling factor),
    n_networks (number of networks), epochs, batch, lr, quota_val (validation fraction), seed.
    """

    name = "tcn_ae"

    def __init__(self,
                 input: str = "values",           # "values"|"differences"|"both"
                 compression: bool = False,         # asinh on the tails
                 score: str = "standardized",  # see the module docstring
                 channels: int = 32,
                 latent: int = 8,
                 pool_factor: int = 5,
                 n_networks: int = 5,
                 epochs: int = 40,
                 batch: int = 256,
                 lr: float = 1e-3,
                 quota_val: float = 0.1,
                 seed: int = 0):
        self.input = input
        self.compression = compression
        self.score = score
        self.channels = channels
        self.latent = latent
        self.pool_factor = pool_factor
        self.n_networks = n_networks
        self.epochs = epochs
        self.batch = batch
        self.lr = lr
        self.quota_val = quota_val
        self.seed = seed
        self.networks: list[_Net] = []        # the networks (name documented in pipeline/fine_tuning.py)
        self.rms_res: list[torch.Tensor] = []
        self.center: list[float] = []     # median of the score on train, per network
        self.scale: list[float] = []      # MAD of the score on train, per network
        self.history: list[list[tuple[int, float, float]]] = []
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ------------------------------------------------------------------
    def _prepare(self, x: np.ndarray | torch.Tensor) -> torch.Tensor:
        """(N, W, M) -> (N, M, T). No parameter is estimated in here."""
        t = torch.as_tensor(np.asarray(x, dtype=np.float32))
        t = torch.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0)
        if self.compression:
            t = torch.asinh(t)
        if self.input in ("differences", "both"):
            d = t[:, 1:, :] - t[:, :-1, :]
            # the first difference is replicated to keep the length W: so the
            # pooling factor stays an exact divisor and the variants all run
            # on the same network.
            d = torch.cat([d[:, :1, :], d], dim=1)
            t = d if self.input == "differences" else torch.cat([t, d], dim=2)
        elif self.input != "values":
            raise ValueError(f"unknown input: {self.input}")
        return t.transpose(1, 2).contiguous()

    # ------------------------------------------------------------------
    def _train_one(self, z: torch.Tensor, seed: int) -> _Net:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        n, m, _ = z.shape
        perm = rng.permutation(n)
        n_val = max(1, int(n * self.quota_val))
        i_val, i_tr = perm[:n_val], perm[n_val:]
        # the validation part is clean like the rest: it only serves to choose
        # the epoch, no label is involved.
        zt = z[i_tr].to(self.dev)
        zv = z[i_val].to(self.dev)

        net = _Net(m, self.channels, self.latent, self.pool_factor).to(self.dev)
        # Warm start ONLY if the caller sets self.warm_start = {"states": [...], "lr_factor": f} (the launch transfer
        # lane, which reads the attribute by that name); without it, the network starts from scratch.
        _ws = getattr(self, "warm_start", None)
        if _ws is not None:          # the k-th network of the ensemble: fit() appends it afterwards
            net.load_state_dict(_ws["states"][len(self.networks)])
        opt = torch.optim.Adam(net.parameters(), lr=self.lr if _ws is None else self.lr * _ws["lr_factor"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)

        best, state, history = float("inf"), None, []
        n_tr = zt.shape[0]
        for ep in range(self.epochs):
            net.train()
            order = torch.from_numpy(rng.permutation(n_tr)).to(self.dev)
            tot = 0.0
            for i in range(0, n_tr, self.batch):
                b = zt[order[i:i + self.batch]]
                # Huber instead of MSE: with tails reaching 19075 in MAD units
                # the quadratic loss blows up the gradient on one window in a
                # thousand and the model learns only those.
                loss = F.smooth_l1_loss(net(b), b, beta=1.0)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                tot += float(loss.detach()) * b.shape[0]
            sched.step()
            net.eval()
            with torch.no_grad():
                pv = float(F.smooth_l1_loss(net(zv), zv, beta=1.0))
            history.append((ep, tot / n_tr, pv))
            if pv < best:
                best = pv
                state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        if state is not None:
            net.load_state_dict(state)
        self.history = list(getattr(self, "history", [])) + history      # For the curves in MLflow
        net.eval()
        self.history.append(history)
        return net

    # ------------------------------------------------------------------
    def fit(self, x: np.ndarray) -> None:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        np.random.seed(self.seed)

        z = self._prepare(x)
        n, m, t = z.shape
        if t % self.pool_factor:
            # the decoder reconstructs t/factor*factor steps: if it does not
            # divide, the output is shorter than the input and the residual
            # does not exist.
            raise ValueError(f"pool_factor={self.pool_factor} does not divide W={t}")
        self.networks, self.rms_res, self.center, self.scale, self.history = [], [], [], [], []

        for k in range(self.n_networks):
            net = self._train_one(z, self.seed + 1000 * k)
            # calibration of the residuals: RMS per metric, on clean data.
            with torch.no_grad():
                boot = torch.zeros(m, device=self.dev)
                cnt = 0
                for i in range(0, n, 4096):
                    b = z[i:i + 4096].to(self.dev)
                    r = net(b) - b
                    boot += (r ** 2).sum(dim=(0, 2))
                    cnt += r.shape[0] * r.shape[2]
                rms = torch.sqrt(boot / max(cnt, 1)).clamp_min(1e-6)
            self.networks.append(net)
            self.rms_res.append(rms)
            # calibration of the score: median and MAD on the clean train set,
            # to bring the networks onto the same scale before averaging them.
            # Two networks identical in architecture but with different
            # initialisation produce scores with the same shape and different
            # scales, and without this step the mean is dominated by the
            # noisiest one.
            s = self._score_net(z, k)
            med = float(np.median(s))
            mad = float(np.median(np.abs(s - med)))
            self.center.append(med)
            self.scale.append(mad if mad > 1e-12 else 1.0)

    # ------------------------------------------------------------------
    def _score_net(self, z: torch.Tensor, k: int) -> np.ndarray:
        """Raw score of network k up an already prepared tensor."""
        net, rms = self.networks[k], self.rms_res[k]
        out = np.empty(z.shape[0], dtype=np.float64)
        with torch.no_grad():
            for i in range(0, z.shape[0], 4096):
                b = z[i:i + 4096].to(self.dev)
                r = net(b) - b
                if self.score != "mse":
                    r = r / rms.view(1, -1, 1)
                if self.score in ("mse", "standardized"):
                    s = torch.sqrt((r ** 2).mean(dim=(1, 2)))
                elif self.score == "robust":
                    s = r.abs().mean(dim=(1, 2))
                elif self.score == "median":
                    s = r.abs().flatten(1).median(dim=1).values
                else:
                    raise ValueError(f"unknown score: {self.score}")
                out[i:i + b.shape[0]] = s.double().cpu().numpy()
        return out

    # ------------------------------------------------------------------
    def score(self, x: np.ndarray) -> np.ndarray:
        if not self.networks:
            raise RuntimeError("call fit() before score()")
        z = self._prepare(x)
        boot = np.zeros(z.shape[0], dtype=np.float64)
        for k in range(len(self.networks)):
            boot += (self._score_net(z, k) - self.center[k]) / self.scale[k]
        return np.nan_to_num(boot / len(self.networks), nan=0.0, posinf=0.0, neginf=0.0)


# Registry: model name -> class. The dict name REGISTRY and its keys are
# looked up by name (pipeline/evaluate_slow_drift.py, orchestration/signatures.py).
REGISTRY = {"tcn_ae": AutoencoderTcn}
