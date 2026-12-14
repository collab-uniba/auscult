"""Sequential Deep SVDD: a sphere in a learnt space, not a reconstruction.

##############################################################
# THE IDEA, AND WHY IT IS NOT AN AUTOENCODER                 #
##############################################################
The autoencoders of the bench ask the network to REPRODUCE the window, and
then use the error as the score. The defect is known: the capacity spent on
reconstruction all goes where there is variance, and here the big variance is
the irrelevant one (the machine warming up, nodes starting and dying). Deep
SVDD (Ruff et al., ICML 2018) removes the reconstruction task: it learns a map
f into a small space in which ALL the normal data lie inside a sphere of fixed
centre c, and the score is the squared distance from c. No decoder, no
pressure to model what is not needed.

The centre c is computed ONCE, as the mean of the initial representations, and
stays fixed. The network has no bias and no bounded activation: these are the
two conditions that prevent the trivial solution "I send everything to c and
the loss is zero". With weights collapsing to zero the output goes to zero,
not to c, and the loss stays ||c||^2 > 0. The check is not theoretical: one
looks at the DISPERSION of the scores on clean data, and if it is almost zero
the model has collapsed (the bench reports it in `score_dispersion`).

##############################################################
# THE THING A SPHERE CANNOT DO, AND THE REMEDY               #
##############################################################
A sphere measures "how unusual it is", not "how much it is changing". But the
L3 fault is not unusual at any instant: it is a ramp of +3% per minute inside
a band tens of points wide, and the machine by itself drifts more than the
fault (signal/drift ratio 0.70). A model that learns only "what is high" flags
the wrong node, or flags before the fault starts.

The remedy lies in the INPUT, not in the loss: the network is given the window
CONCATENATED with its first differences, so 2*M channels. The differences are
invariant to any constant offset, by algebra, and so the sphere can measure
the unusual IN THE DYNAMICS and not only in the level. The variant without
differences is implemented and measured: it is the ablation that says whether
the gain comes from the idea or from the representation.

The differences are taken AFTER the asinh compression (see below), so they are
differences on an almost logarithmic scale: for large values
d(asinh x) ~= dx/x, that is the RELATIVE change. The fault is defined in
percent per minute, so it is exactly the quantity one wants to measure, and by
construction it does not depend on how loaded the node was to begin with.

##############################################################
# THE ASINH COMPRESSION, WHICH IS NOT A RESCALING            #
##############################################################
The bench delivers x already scaled with median and MAD per metric, and it
must not be rescaled. Except that the robust scaling is not a
standardisation: the tails stay huge (on train the per-metric standard
deviation reaches 900 and the maximum 5.8e4 in MAD units). A network fed with
such numbers does not learn: the few extreme samples dominate every gradient.

The first operation of the network is therefore asinh, which is an input
NONLINEARITY, not an estimate on the data: no parameter, no statistic, no
reread from disk, odd and monotonic, identity near zero and logarithmic on the
tails. It lives inside the torch module, together with the convolutions. The
variant without compression is measured too.

##############################################################
# WHY DILATED CONVOLUTIONS AND NOT A RECURRENT NETWORK       #
##############################################################
With W = 30 steps the context is short and three dilated convolutions 1-2-4
cover it entirely (receptive field 15 steps, two halves of the window) with a
few thousand weights and in parallel over the whole sequence. A recurrent
network would cost thirty sequential steps per sample and, above all, GRU and
LSTM are made of sigmoids and hyperbolic tangents: BOUNDED activations, that
is exactly the thing that in Deep SVDD opens the road to collapse. The
recurrent variant exists (`encoder="gru"`) and is measured so as not to
leave it as a slogan.

Temporal aggregation: mean AND maximum along time, concatenated. The mean
captures what is sustained over the whole window (a ramp), the maximum captures
the isolated peak. Both are linear or monotonic and parameter-free.

##############################################################
# WHAT THE NUMBERS SAY, WHICH IS NOT WHAT I HOPED            #
##############################################################
On the bench, "tied" representation, threshold at the 0.999 quantile of the
calibration scores, the registered configuration catches 5 ramps out of 5 with
the right node, with all 24-25 windows of the segment above threshold and zero
latency, and makes 318 false alarms over 44,260 clean windows (0.72%). On
"raw" it catches 0 ramps out of 5 with 257 false alarms: without
removing the common mode it does not make it. Taken alone the 5/5 looks like
the best result of the bench. It is not, by two measurements made on purpose
not to believe it.

1. THE 5/5 DEPENDS ON THE SEED, not on the architecture. Same code, same
   input, same number of epochs, five seeds: 5/5, 0/5, 0/5, 5/5, 0/5. Two out
   of five. It is not a matter of how long it trains - at 10, 20, 40 and 60
   epochs each seed always gives the same outcome - nor of how many spheres
   are averaged: ensembles of five networks over disjoint groups of seeds also
   give alternating outcomes. The initialisation decides.

2. WHEN IT CATCHES, IT IS NOT LOOKING AT THE RAMP. The culprit node
   (/creep_probe) is a node that does not exist in training, and the sphere
   puts it far from the centre for its whole life, ramp or not: it is above
   threshold in 123 windows out of 123 inside the segment, but also in 65 out
   of 77 OUTSIDE. Comparing the node WITH ITSELF - windows inside the ramp
   against windows of the same node, in the same run, already alive, before
   the ramp starts - the AUC is 0.46: chance. The score along the node's life
   is flat, and it is always above the global threshold: the bench counts it
   as a detection. For comparison, on the same internal test PCA makes 0.847
   and its score really rises, from 306 to 336 along the segment.

The defect is structural, not one of calibration: a GLOBAL threshold on an
ABSOLUTE distance rewards the rare node, not the node that is getting worse.
It is exactly the limit anticipated - the sphere measures "how unusual it is",
not "how much it is changing" - and first differences are not enough to remove
it, because they do not remove the node's identity from the score. The variants
that really remove the identity (window centred on its own mean) raise the
internal AUC up to 0.80 but end up below the global threshold and catch 0
ramps out of 5: they are the two faces of the same problem.

The model is in the bench as this: a sequential sphere made by the book, which
on this task gets the right number for the wrong reason and only with half of
the seeds.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .bench import SlowDriftModel


# ----------------------------------------------------------------------
class _Encoder(nn.Module):
    """Map (B, W, C) -> (B, D). No bias, no bounded activation.

    The submodule attribute names (network, head) are the state_dict keys used
    by pipeline/fine_tuning.py: they stay as they are.
    """

    INPUTS = ("value", "diff", "value_diff", "centred", "centred_diff")

    def __init__(self, channels_in: int, channels: int, dim: int,
                 compress: bool, input_kind: str, kind: str):
        super().__init__()
        if input_kind not in self.INPUTS:
            raise ValueError(f"unknown input: {input_kind}")
        self.compress = bool(compress)
        self.input_kind = input_kind
        self.kind = kind
        c_in = channels_in * (2 if input_kind.endswith("_diff") else 1)

        if self.kind == "gru":
            # bias=False: a GRU without bias is still full of sigmoids, so the
            # risk of collapse is there all the same. It is the ablation, not
            # the choice.
            self.network = nn.GRU(c_in, channels, num_layers=1, batch_first=True,
                               bias=False)
            self.head = nn.Linear(channels, dim, bias=False)
        else:
            def block(a, b, d):
                return nn.Sequential(
                    nn.Conv1d(a, b, kernel_size=3, dilation=d, bias=False),
                    nn.BatchNorm1d(b, affine=False),
                    nn.LeakyReLU(0.1, inplace=True),
                )
            # 30 -> 28 -> 24 -> 16 steps, without padding: no fake zeros at
            # the edges that the network could use as an absolute reference.
            self.network = nn.Sequential(block(c_in, channels, 1),
                                      block(channels, channels, 2),
                                      block(channels, channels, 4))
            self.head = nn.Linear(2 * channels, dim, bias=False)

    # ------------------------------------------------------------------
    def prepare(self, x: torch.Tensor) -> torch.Tensor:
        """(B, W, M) raw -> (B, W-1, C) ready for the encoder.

        "centred" subtracts from every window its OWN temporal
        mean: it cancels the level of the node and leaves the shape, so a ramp
        of fifteen points inside the window stays whole while the height it
        starts from disappears. It is the only way, in this family, to ask the
        sphere "how unusual is the WAY this node moves" instead of "how unusual
        is this node".
        """
        if self.compress:
            x = torch.asinh(x)
        d = x[:, 1:, :] - x[:, :-1, :]
        if self.input_kind == "diff":
            return d
        base = x[:, 1:, :]
        if self.input_kind.startswith("centred"):
            base = base - base.mean(dim=1, keepdim=True)
        if self.input_kind.endswith("_diff"):
            return torch.cat([base, d], dim=2)
        return base

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.prepare(x)
        if self.kind == "gru":
            out, _ = self.network(z)
            return self.head(out[:, -1, :])
        h = self.network(z.transpose(1, 2))
        h = torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1)
        return self.head(h)


# ----------------------------------------------------------------------
class DeepSvddSeq(SlowDriftModel):
    """Sequential Deep SVDD. fit() on clean data, score() = distance^2 from c.

    The constructor parameters are named in the model catalogue
    (configs/models/catalogue.yaml): dim, channels, epochs, batch, lr, decay
    (weight decay), input ("value", "diff", "value_diff", "centred",
    "centred_diff"), compress (asinh compression), encoder ("conv" or "gru"),
    n_networks (number of spheres), seed, device (None = automatic).
    """

    name = "svdd_seq"

    def __init__(self, dim: int = 32, channels: int = 64, epochs: int = 60,
                 batch: int = 512, lr: float = 1e-3, decay: float = 1e-5,
                 input: str = "value_diff", compress: bool = True,
                 encoder: str = "conv", n_networks: int = 1, seed: int = 0,
                 device: str | None = None):
        self.dim = int(dim)
        self.channels = int(channels)
        self.epochs = int(epochs)
        self.batch = int(batch)
        self.lr = float(lr)
        self.decay = float(decay)
        self.input = str(input)
        self.compress = bool(compress)
        self.encoder = str(encoder)
        self.n_networks = int(n_networks)
        self.seed = int(seed)
        self.device = torch.device(
            device if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.networks: list[_Encoder] = []    # the spheres' networks (name documented in pipeline/fine_tuning.py)
        self.centers: list[torch.Tensor] = []
        self.refs: list[tuple[float, float]] = []
        # training summary; its keys are kept as they were
        self.journal: dict = {}

    @staticmethod
    def _tensor(x: np.ndarray, device) -> torch.Tensor:
        t = torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32)
        return torch.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0).to(device)

    # ------------------------------------------------------------------
    def _distances(self, net, center, data: torch.Tensor) -> torch.Tensor:
        out = torch.empty(len(data), device=data.device)
        with torch.no_grad():
            for i in range(0, len(data), 4096):
                z = net(data[i:i + 4096])
                out[i:i + 4096] = ((z - center) ** 2).sum(dim=1)
        return out

    # ------------------------------------------------------------------
    def _train_one(self, data: torch.Tensor, m: int, seed: int):
        """One sphere: initialise, fix the centre, minimise the distance."""
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)
        n = len(data)
        net = _Encoder(m, self.channels, self.dim, self.compress,
                       self.input, self.encoder).to(self.device)
        # Warm start ONLY if the caller sets self.warm_start = {"states": [...], "lr_factor": f} (the launch transfer
        # lane, which reads the attribute by that name); without it, the network starts from scratch. The centre below
        # is recomputed from the loaded network.
        _ws = getattr(self, "warm_start", None)
        if _ws is not None:
            net.load_state_dict(_ws["states"][len(self.networks)])

        # --- centre: mean of the initial representations, then FIXED -----
        # The pass is done in train mode because the running statistics of
        # BatchNorm start from (0, 1) and do not describe the data yet: a
        # centre computed with those would not be the centre of the real
        # cloud.
        net.train()
        with torch.no_grad():
            total = torch.zeros(self.dim, device=self.device)
            for i in range(0, n, self.batch):
                total += net(data[i:i + self.batch]).sum(dim=0)
            c = total / n
        # Coordinates too close to zero would make collapse easy: it is the
        # trick of Ruff et al., they are moved away from zero by eps.
        eps = 0.1
        c[(c.abs() < eps) & (c >= 0)] = eps
        c[(c.abs() < eps) & (c < 0)] = -eps

        opt = torch.optim.Adam(net.parameters(), lr=self.lr if _ws is None else self.lr * _ws["lr_factor"],
                               weight_decay=self.decay)
        # The step decay at the end serves to tighten the sphere without
        # making it oscillate: it is the schedule of the original paper.
        sched = torch.optim.lr_scheduler.MultiStepLR(
            opt, milestones=[int(self.epochs * 0.7)], gamma=0.1)
        gen = torch.Generator(device="cpu").manual_seed(seed)

        losses: list[float] = []
        for _ep in range(self.epochs):
            order = torch.randperm(n, generator=gen).to(self.device)
            tot = 0.0
            for i in range(0, n, self.batch):
                idx = order[i:i + self.batch]
                if idx.numel() < 2:      # BatchNorm wants at least two samples
                    continue
                z = net(data[idx])
                loss = ((z - c) ** 2).sum(dim=1).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                tot += float(loss.detach()) * idx.numel()
            sched.step()
            losses.append(tot / n)
        net.eval()

        # Reference to bring the spheres onto the same scale: median and MAD
        # of the distances ON THE TRAINING SET ONLY, which is clean by
        # contract.
        d = self._distances(net, c, data)
        med = float(d.median())
        mad = float((d - med).abs().median())
        return net, c, (med, max(mad, 1e-12)), losses

    # ------------------------------------------------------------------
    def fit(self, x: np.ndarray) -> None:
        """x (N, W, M), clean windows only. No label, ever.

        With n_networks > 1 several independent spheres are trained and the
        distance is averaged, each brought back to its own scale with median
        and MAD of the TRAINING distances (quantities computed on x, which is
        clean by contract: it stays unsupervised). It was the remedy planned
        for the initialisation variance, and it is MEASURED AND REJECTED: four
        disjoint groups of seeds of five networks give 4/5, 5/5, 0/5, 0/5 ramps
        caught, two groups of nine networks give 5/5 and 4/5. Averaging moves
        the coin a little but does not remove it, and it does not change the
        REASON: the AUC of the node against itself stays between 0.10 and
        0.43, that is below chance, so the ensemble is an even sharper detector
        of rare nodes than the single sphere. The margin between the culprit
        node and the global threshold is too thin: it is not noise that
        cancels out, it is geometry that changes. Therefore the registered
        model is ONE sphere only, which is the canonical Deep SVDD and costs a
        fifth of the time. The ensemble remains available and documented as a
        failed experiment, not as an improvement.
        """
        data = self._tensor(x, self.device)
        _n, _w, m = data.shape
        self.networks, self.centers, self.refs = [], [], []
        members = []
        # Without this the backward convolution picks a random cuDNN algorithm
        # and two trainings with the SAME seed diverge: measured, maximum
        # difference on the calibration scores equal to 10.3 on a scale in
        # which the threshold is at 7. The previous state is restored,
        # because the bench runs all the models in the same process.
        before = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            for k in range(self.n_networks):
                net, c, ref, losses = self._train_one(data, m, self.seed + k)
                self.history = list(getattr(self, "history", [])) + [(i, p, None) for i, p in enumerate(losses)]   # For the curves in MLflow
                self.networks.append(net)
                self.centers.append(c)
                self.refs.append(ref)
                members.append(dict(seed=self.seed + k,
                                    initial_loss=losses[0] if losses else None,
                                    loss_finale=losses[-1] if losses else None,
                                    median_train=ref[0], mad_train=ref[1]))
        finally:
            torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = before
        self.journal = {"members": members}

    # ------------------------------------------------------------------
    def score(self, x: np.ndarray) -> np.ndarray:
        """(N,) distance from the centre, averaged over the spheres. Only the tensor."""
        if not self.networks:
            raise RuntimeError("score() called before fit()")
        data = self._tensor(x, self.device)
        boot = torch.zeros(len(data), device=self.device, dtype=torch.float64)
        for net, c, (med, mad) in zip(self.networks, self.centers, self.refs):
            d = self._distances(net, c, data).double()
            boot += (d - med) / mad
        out = (boot / len(self.networks)).cpu().numpy()
        return np.nan_to_num(out, nan=0.0, posinf=np.finfo(np.float64).max)


# Registry: model name -> class. The dict name REGISTRY and its keys are
# looked up by name (pipeline/evaluate_slow_drift.py, orchestration/signatures.py).
REGISTRY = {"svdd_seq": DeepSvddSeq}
