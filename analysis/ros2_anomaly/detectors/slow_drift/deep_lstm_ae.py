"""Recurrent (LSTM) autoencoder for the Slow Drift (L3) bench: the missing sequential model.

##############################################################
# THE DEBT THIS FILE PAYS, AND WHAT IT FOUND                 #
##############################################################
The project abstract describes L3 as a "Long-range Autoencoder,
sequence-aware". The repository had no sequential model at all: a grep for
lstm|gru|tcn|conv1d|transformer over the two deep packages returned nothing.
This file is that model.

The verdict is at the top and not at the bottom, because it is the result: ON
SLOW CREEP THIS MODEL IS NOT RELIABLE. In the delivered configuration it flags
the right node inside the segment on 5 runs out of 5, with 158 false alarms out
of 44,260, but changing ONLY the initialisation seed the very same training
goes from 5/5 to 0/5: over eight seeds, two detect and six do not. The
validation loss on clean data is the same to within 1% in all eight, and it
does not predict which is which. The number to quote is not 5/5: it is two out
of eight.

##############################################################
# THE QUESTION THAT DECIDES THE ARCHITECTURE                 #
##############################################################
An autoencoder trained on clean windows learns to reconstruct well everything
that looks normal. A slow ramp, inside a thirty-step window, looks very much
like normal: after the logarithm the culprit node rises by ~0.18 on cpu_pct in
one window, and the temporal standard deviation of the same metric inside a
clean window is ~0.12. The fault is one and a half sigma away from local
normality, and the window stays a smooth, plausible curve. Reconstructing it
is easy: measured, the reconstruction error does not move and the
"reconstruction" (reconstruction) variant gets 0 runs out of 5.

So RECONSTRUCTING is not the right question. The right question is
PREDICTING: the near past (the first 20 steps) is compressed into a latent
state of 12 numbers and the decoder is asked to produce the next 10 steps. A
model trained on clean data learns that the normal dynamics are stationary and
therefore extrapolates flat; an ongoing ramp contradicts it by an offset
proportional to the slope times the horizon. It is the same algebra as the
contrast between the two halves of the window of the hand-made model, but
learnt instead of imposed.

##############################################################
# THE SECOND PROBLEM, WORSE THAN THE FIRST                   #
##############################################################
The bench threshold is ONE, global, taken at the 0.999 quantile of the scores
on clean data of all nodes. But the nodes do not have the same noisiness: the
temporal standard deviation inside a window goes from zero (sleeping nodes) to
more than twenty times that (the diagnostics containers). A score that is an
absolute error is therefore calibrated by the most agitated nodes, while the
degrading node, in the data, is a QUIET node. It shows in the numbers of the
bench baselines, all measured with the same protocol: the window duo gets 0/5
with 499 false alarms; PCA and AR get 3/5 with 742 and 236 false alarms, but
their three detections ALL fall on the last window of the segment, the one in
which the node dies and the window becomes all zeros. They detect a death, not
a degradation.

The answer this file attempts lies inside the model: the decoder emits two
things per step and per metric, the expected mean and the logarithm of the
expected variance, and the score is the negative log-likelihood. The variance
is conditioned on the context, so the network can infer from the context
itself how agitated the node it is looking at is and declare itself not very
surprised: a large error on a noisy node is worth little, a small error on a
quiet node is worth a lot. It makes different nodes comparable without ever
knowing which node it is. It half works: it halves the false alarms (158
against 283) and raises the median inside-versus-before AUC on the culprit node
from 0.36 to 0.78, but it does not remove the defect described below.

##############################################################
# ALL THE NUMBERS, "tied" REPRESENTATION, q999 THRESHOLD ON cal #
##############################################################
Columns: creep runs with the right node above threshold inside the segment;
the same excluding the last window, the one where the node dies; false alarms
over 44,260 samples with y=0. Same seed (1234), same epochs (60).

  variant                               creep   without death   false alarms
  reconstruction (the classic AE)        0/5        0/5           329/44260
  prediction, squared error              5/5        5/5           283/44260
  prediction, log-likelihood             5/5        5/5           158/44260

  for comparison, from the bench         creep   without death   false alarms
  null (blind control)                   0/5        0/5             0/44260
  window_duo (the hand-made one)       0/5        0/5           499/44260
  ar_residual                             3/5        0/5           236/44260
  pca_reconstruction                      3/5        0/5           742/44260

The order reconstruction < prediction is clear-cut and repeats on all seeds:
it is the thesis of the file, and it is the only thing in here that really
holds.

##############################################################
# WHY 5/5 DOES NOT MEAN IT WORKS                             #
##############################################################
Three measurements, made on purpose not to believe the number.

(1) THE SEED. Eight seeds, everything else the same. Runs detected excluding
the death window: prediction 5,0,0,0,5,0,0,1; log-likelihood 5,4,0,0,0,0,1,0.
Two seeds out of eight detect, six do not. With 200 epochs instead of 60 the
bimodality stays identical and the seeds swap places: seed 1234 gets worse,
seed 2 better. The validation losses are all between 0.0198 and 0.0217 and
order nothing. It is not under-training: the network finds solutions that are
equivalent on clean data and say opposite things on the fault.

(2) AVERAGING THE SEEDS DOES NOT SAVE IT. Five members with different seeds,
scores normalised on the tail of the training scores and averaged: over all 56
combinations of five the median is ZERO runs detected net of the death. The
ensemble does not add up the signals, it averages away the lucky seed.

(3) THE SIGN OF THE EFFECT IS RANDOM. The hardest measurement uses no
threshold: for every node of the run the AUC between the scores inside the
segment and those before the onset is computed, on full windows only (without
the node's birth transient, which is the same for everyone). The culprit node
should be at the top. On three seeds out of eight it really is, spectacularly:
AUC between 0.91 and 0.99 and FIRST PLACE out of 73 nodes in all five runs. On
the other five seeds it is at the bottom, with AUC between 0.01 and 0.41, which
means that during the ramp the score GOES DOWN. Median over the 40 cases:
0.358 for prediction, 0.778 for log-likelihood. The model, when it gets it
right, localises very well; but whether it gets it right is decided by the
initialisation.

(4) AND WHEN IT PASSES, IT OFTEN PASSES FOR THE WRONG REASON. In the delivered
configuration the culprit node is above threshold already BEFORE the onset, in
7-8 of the 11 preceding windows, that is from its birth. The injected probe is
a node that does not exist in training, and the network finds it odd in
itself: what the bench counts as a detection is largely node novelty, not
degradation. The squared-error variant is cleaner from this point of view --
before the onset it fires only on the 2-3 windows of the birth transient, then
the score stays flat at 0.78 for eight windows and rises monotonically up to
1.05 inside the segment, crossing the 0.94 threshold 45 windows after the
onset -- but it is the same one that flips the sign on the wrong seeds.

##############################################################
# THE BENCH ABLATION: raw AGAINST tied                       #
##############################################################
Same seed, same epochs, on "raw" instead of "tied" (peers):
reconstruction 0/5 (308 false alarms), prediction 3/5 but zero net of the
death (187), log-likelihood 0/5 (76). No variant holds on raw: with the mode
common across nodes removed the model does better, so whatever credit there is
belongs to the representation at least as much as to the architecture.

##############################################################
# A NOTE ON THE INPUT, SO IT DOES NOT LOOK LIKE A TRICK      #
##############################################################
The bench delivers x already robustly scaled and asks not to rescale it. Here
it is not rescaled: no statistic is estimated from the data, nothing is reread
from disk, and the transformation is the same in training and in evaluation.
The network applies as its FIRST NONLINEARITY a signed logarithm,
u = sign(x)*log1p(|x|), fixed, monotonic, invertible and parameter-free. It is
needed because after the bench's robust scale the tails reach 1.9e4 in MAD
units -- the MAD of several metrics is almost zero -- and an LSTM with
four-digit inputs does not train: it saturates the gates at the first step. On
top of that it has an effect that here is exactly what is needed: on a log
scale a RELATIVE change weighs the same on a large node and on a small one.

##############################################################
# WHAT TO DO WITH IT                                         #
##############################################################
Do not use this model alone to decide an alarm. The two things the numbers
above suggest, and that this file does NOT implement because they would leave
the bench interface:

  - the score must be compared with THE NODE'S own history, not with a global
    threshold. The rise inside the segment is there and it is large (AUC 0.9+
    on the good seeds), but it lives on a different pedestal for every node.
    score() sees one window at a time and does not know which node it belongs
    to: the per-node comparison is exactly what L3 can do with a frozen
    reference.
  - the seed must be treated as a hyperparameter to validate, and there is no
    way to validate it without labelled faults. As long as that is so, a single
    number from this model is not a result.
"""

from __future__ import annotations

import numpy as np

from .bench import SlowDriftModel

SEED = 1234


def _torch():
    import torch
    return torch


def _build(m: int, h: int, z: int, horizon: int, with_variance: bool):
    torch = _torch()
    nn = torch.nn

    class Net(nn.Module):
        # The submodule attribute names are the state_dict keys used by
        # pipeline/fine_tuning.py: they stay as they are.
        def __init__(self):
            super().__init__()
            self.enc = nn.LSTM(m, h, batch_first=True)
            self.to_latent = nn.Linear(h, z)       # to the latent state
            self.from_latent = nn.Linear(z, h)      # from the latent state
            self.dec = nn.LSTM(z, h, batch_first=True)
            self.head_mu = nn.Linear(h, m)         # mean head
            self.head_logvar = nn.Linear(h, m) if with_variance else None  # log-variance head
            self.horizon = horizon

        def forward(self, u_ctx):
            _, (hn, _) = self.enc(u_ctx)
            lat = self.to_latent(hn[-1])                      # (B, z)
            h0 = torch.tanh(self.from_latent(lat)).unsqueeze(0)
            c0 = torch.zeros_like(h0)
            dec_in = lat.unsqueeze(1).expand(-1, self.horizon, -1)
            out, _ = self.dec(dec_in, (h0, c0))
            mu = self.head_mu(out)
            if self.head_logvar is None:
                return mu, None
            # the clamp keeps the variance in a range where the gradient
            # exists: without it, the network can buy likelihood by sending
            # sigma to zero on constant nodes and the score explodes everywhere.
            logvar = self.head_logvar(out).clamp(-6.0, 6.0)
            return mu, logvar

    return Net()


class RecurrentAutoencoder(SlowDriftModel):
    """LSTM encoder -> small latent state -> LSTM decoder (recurrent autoencoder).

    The constructor parameters are named in the model catalogue
    (configs/models/catalogue.yaml): mode, h, z, horizon, epochs, lotto
    (batch size), lr, validation_share (validation fraction), centre
    (centring), seed, verbose.

    mode:
      "reconstruction"  the encoder sees all W steps, the decoder redoes them.
      "forecast"        the encoder sees the first (W - horizon) steps, the
                        decoder produces the last ones; score = mean squared
                        error.
      "forecast_nll"    as above but the decoder emits mean AND variance, and
                        the score is the mean negative log-likelihood. It is
                        the delivered variant.

    A small network on purpose: LSTM encoder with 64 states, latent 12, LSTM
    decoder with 64, about 40 thousand parameters in all. On the GPU the full
    training on the 26,574 samples takes 21-33 seconds, well within the ten
    minutes allowed; on the CPU of this machine the same training takes about
    two hours, so without a GPU `epochs` must be reduced (with 10 epochs it
    runs in ~20 minutes, and the loss is already 77% of the way). It works in
    both cases, but the declared budget is a GPU budget.
    """

    name = "lstm_ae"

    def __init__(self, mode: str = "forecast_nll", h: int = 64, z: int = 12,
                 horizon: int = 10, epochs: int = 60, lotto: int = 256,
                 lr: float = 3e-3, validation_share: float = 0.15,
                 centre: str = "no", seed: int = SEED, verbose: bool = False):
        if mode not in ("reconstruction", "forecast", "forecast_nll"):
            raise ValueError(f"unknown mode: {mode}")
        if centre not in ("no", "all", "target_name", "mean"):
            raise ValueError(f"unknown centring (centra): {centre}")
        self.mode = mode
        self.centre = centre
        self.h = int(h)
        self.z = int(z)
        self.horizon = int(horizon)
        self.epochs = int(epochs)
        self.lotto = int(lotto)
        self.lr = float(lr)
        self.validation_share = float(validation_share)
        self.seed = int(seed)
        self.verbose = bool(verbose)
        self.net = None
        self.device = None
        self.history: list[tuple[int, float, float]] = []

    # ------------------------------------------------------------------
    @staticmethod
    def _signed_log(x: np.ndarray) -> np.ndarray:
        return np.sign(x) * np.log1p(np.abs(x))

    def _split(self, u):
        """Splits the window into context and target, and removes the level.

        Centring subtracts a base -- the last step of the context, or its
        mean -- from the whole window, metric by metric. It is not a
        rescaling: it estimates nothing from the data, it is an operation
        internal to the single window, the same algebra with which the window
        duo cancels the constant offset. It was meant to remove the node's
        novelty pedestal, that is the fact that a probe never seen in training
        looks anomalous from the moment it is born.

        MEASURED, IT DOES NOT WORK, and the reason is instructive: with
        centring, the score of the culprit node really rises five times inside
        the segment (0.004 -> 0.02), but it stays two orders of magnitude
        below the global threshold, which is set by the jitter of the agitated
        nodes. With the level removed only the dynamics remain, and the
        dynamics of a quiet node are small in absolute terms: without a
        per-node reference there is no way to compare them with those of a
        diagnostics container. All the centred variants get 0/5 net of the
        death window. The default is therefore "no", and these stay here
        because the negative result is part of what the file measures.
        """
        if self.mode == "reconstruction":
            ctx, target = u, u
        else:
            c = u.shape[1] - self.horizon
            ctx, target = u[:, :c, :], u[:, c:, :]
        if self.centre == "no":
            return ctx, target
        if self.centre == "mean":
            # the context mean is a base twenty times less noisy than the
            # last step, and under a ramp its gap from the future is three
            # times larger: it is the right way to remove the level
            base = ctx.mean(dim=1, keepdim=True)
            return ctx - base, target - base
        base = ctx[:, -1:, :]
        if self.centre == "all":
            return ctx - base, target - base
        return ctx, target - base       # "target_name" (target only): the context stays absolute

    # ------------------------------------------------------------------
    def fit(self, x: np.ndarray) -> None:
        torch = _torch()
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        u = self._signed_log(np.nan_to_num(np.asarray(x, dtype=np.float32)))
        n, w, m = u.shape
        horizon = w if self.mode == "reconstruction" else self.horizon
        self.net = _build(m, self.h, self.z, horizon,
                          self.mode == "forecast_nll").to(self.device)
        # Warm start ONLY if the caller sets self.warm_start = {"states": [...], "lr_factor": f} (the launch transfer
        # lane, which reads the attribute by that name); without it, the network starts from scratch.
        _ws = getattr(self, "warm_start", None)
        if _ws is not None:
            self.net.load_state_dict(_ws["states"][0])

        # Deterministic train/validation split: it only serves to stop at the
        # right epoch, and it is all clean data, so no label is involved.
        rng = np.random.default_rng(self.seed)
        perm = rng.permutation(n)
        n_val = max(1, int(self.validation_share * n))
        idx_val, idx_tr = perm[:n_val], perm[n_val:]

        all_u = torch.from_numpy(u)
        x_tr = all_u[idx_tr].to(self.device)
        x_val = all_u[idx_val].to(self.device)

        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr if _ws is None else self.lr * _ws["lr_factor"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
        g = torch.Generator(device="cpu").manual_seed(self.seed)

        best = (float("inf"), None)
        n_tr = x_tr.shape[0]
        for epoch in range(self.epochs):
            self.net.train()
            order = torch.randperm(n_tr, generator=g).to(self.device)
            total = 0.0
            for i in range(0, n_tr, self.lotto):
                sel = order[i:i + self.lotto]
                ctx, target = self._split(x_tr[sel])
                mu, logvar = self.net(ctx)
                loss = self._loss(mu, logvar, target)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
                opt.step()
                total += float(loss.detach()) * len(sel)
            sched.step()
            self.net.eval()
            with torch.no_grad():
                ctx, target = self._split(x_val)
                mu, logvar = self.net(ctx)
                v = float(self._loss(mu, logvar, target))
            self.history.append((epoch, total / n_tr, v))
            if v < best[0]:
                best = (v, {k: t.detach().clone()
                            for k, t in self.net.state_dict().items()})
            if self.verbose:
                print(f"  epoch {epoch:3d} train={total / n_tr:.5f} val={v:.5f}")
        if best[1] is not None:
            self.net.load_state_dict(best[1])
        self.net.eval()

    # ------------------------------------------------------------------
    @staticmethod
    def _loss(mu, logvar, target):
        """Squared error, or Gaussian negative log-likelihood.

        The +logvar term is the price the network pays for declaring itself
        uncertain: without it, the easiest road is to put a huge sigma on
        everything and never be wrong.
        """
        if logvar is None:
            return ((mu - target) ** 2).mean()
        return (0.5 * ((mu - target) ** 2 * (-logvar).exp() + logvar)).mean()

    # ------------------------------------------------------------------
    def score(self, x: np.ndarray) -> np.ndarray:
        torch = _torch()
        u = self._signed_log(np.nan_to_num(np.asarray(x, dtype=np.float32)))
        out = np.empty(len(u), dtype=np.float64)
        self.net.eval()
        chunk = 4096
        with torch.no_grad():
            for i in range(0, len(u), chunk):
                t = torch.from_numpy(u[i:i + chunk]).to(self.device)
                ctx, target = self._split(t)
                mu, logvar = self.net(ctx)
                if logvar is None:
                    s = ((mu - target) ** 2).mean(dim=(1, 2))
                else:
                    s = (0.5 * ((mu - target) ** 2 * (-logvar).exp() + logvar)).mean(dim=(1, 2))
                out[i:i + chunk] = s.double().cpu().numpy()
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


class AeReconstruction(RecurrentAutoencoder):
    """Ablation: the classic autoencoder, it reconstructs all thirty steps."""
    name = "lstm_ae_reconstruction"

    def __init__(self, **kw):
        kw.setdefault("mode", "reconstruction")
        super().__init__(**kw)


class AeForecast(RecurrentAutoencoder):
    """Ablation: prediction of the last ten steps, squared error."""
    name = "lstm_ae_forecast"

    def __init__(self, **kw):
        kw.setdefault("mode", "forecast")
        super().__init__(**kw)


# Registry: model name -> class. The dict name REGISTRY and its keys are
# looked up by name (pipeline/evaluate_slow_drift.py, orchestration/signatures.py).
REGISTRY = {
    "lstm_ae": RecurrentAutoencoder,
    "lstm_ae_reconstruction": AeReconstruction,
    "lstm_ae_forecast": AeForecast,
}
