"""Sequential prediction for the Slow Drift level (L3): the score is the prediction error.

##############################################################
# THE QUESTION THIS MODEL ASKS OF THE DATA                   #
##############################################################
All the other models of the bench ask "is this window odd?". This one asks
something different: "can the model tell how it continues?". It sees the first
K steps of the window, predicts the last W-K, and the score is how wrong it is.

The reason this is the right question lies in the number that defines the
task: during the clean part of a run the score rises by itself by +0.371 in
thirteen minutes while the fault adds +0.259. The machine moves more than the
fault. A model that learns "what is high" loses; one that learns "how it
normally moves" can win, because the prediction error is zero when the drift
is the usual one and grows only when the drift is ANOMALOUS.

On the data the mechanism can be seen and measured. Inside the creep segment
the culprit node rises on cpu by +0.32 per step along the predicted horizon,
and the network predicts +0.00 for it: it predicts FLAT and the whole ramp
stays on it as a residual, from +3.2 at the first predicted step to +6.3 at
the tenth. So it does not chase the ramp.

And there is the comparison that closes the argument. On the same node, in the
same run, the START-UP ramp is 3.6 times steeper than the fault's (+1.39
against +0.38 per step), and yet on the cpu channel the network gets it LESS
wrong: 2.07 against 2.95. The start-up has memory and threads rising together
with cpu and the network knows that combination; the creep moves cpu alone and
that does not exist in clean data. It is the separation that is needed, and it
cannot be obtained by looking at how steep the ramp is, because the fault's
ramp is the FLATTER of the two.

The comparison holds on the cpu channel and not on the overall error:
averaging over all thirteen metrics the start-up makes 11.76 and the creep
0.79, that is the start-up remains by far the most unpredictable event of the
run. This is what then decides the verdict, and it is written below.

##############################################################
# THE THREE CHOICES THAT MATTER, AND WHY                     #
##############################################################
1. GRU and not convolution. The quantity that discriminates is a drift
   accumulated along the whole context, not a local pattern: a recurrent state
   integrates it by construction and has a receptive field equal to the whole
   context with a single layer, while a causal convolution would have to stack
   dilations to get there. Over twenty steps recurrence costs nothing.
   Honesty: the convolutional variant is in the registry and on the numbers it
   does NOT lose, it is within the seed noise. The motivation for the GRU is
   structural, not experimental, and the reader must know it.

2. The network predicts MEAN AND SCALE, not only the mean (Laplace
   likelihood). Without it, the model is unusable here: the calibration
   windows are dominated by session start-ups, where nobody can predict
   anything, and their huge residuals push the threshold above the creep. With
   the predicted scale the network declares where it cannot predict: on the
   start-up of the culprit node it predicts scale 1.05 on cpu, on its plateau
   0.30, and inside the creep 0.28. That is, it does not buy variance to
   explain away the fault, which was the real risk of a heteroscedastic model,
   and meanwhile it deflates the start-ups. Without the predicted scale the
   creep count goes from 3/5 to 0/5 even counting the final windows.

3. The score is the k-th largest surprise among the thirteen metrics, not the
   maximum and not the sum. The maximum is always won by the worst-calibrated
   metric; the sum is won by the single channel gone mad. The k-th asks for
   AGREEMENT: at least k metrics of the node must be simultaneously unlikely.
   A resource degradation moves cpu, system cpu, threads and memory together;
   a node that jolts moves one thing only. On the numbers, fraction of clean
   windows above the best creep window: maximum 2.90%, sum 0.89%, k=3 0.21%,
   k=5 0.73%, k=4 0.07%. It is the only aggregation choice that brings the
   creep below the 0.1% threshold, and it gets there by a hair.

##############################################################
# WHAT IS ESTIMATED AND WHERE                                #
##############################################################
Everything in fit(), on clean training data only: per-channel scales, network
weights, tail curve. score() sees only the tensor. The input is not rescaled:
the window goes in as it is, and what the network uses is its SHAPE (the
window minus its own context mean) plus the differences between steps. The
per-channel constants that appear in here are the network's internal
conditioning, estimated on train, as a layer normalisation would be.

##############################################################
# THE RESULT, SAID BEFORE SOMEONE FINDS IT OUT ALONE         #
##############################################################
The mechanism works and the level does NOT detect. The two things go together
and must be read together.

It works in the intended sense: on CLEAN windows the prediction error does not
grow over time, 0.338 in the first quarter of every run against 0.338 in the
last, ratio 1.001, while the signal meanwhile moves. So the model MODELS the
drift of the machine, it does not chase it. And on the degrading node the error
rises, from 0.48 in the clean part of its own run to 0.71 inside the fault,
+48%: it is the anomalous ramp, not the high level.

It does not detect in the sense that matters: the threshold is the 0.999
quantile of the calibration scores, that is 3.56, and the creep maximum inside
the segment goes from 2.19 to 3.21 over the five runs. The creep sits between
the 98.5th and the 99.3rd percentile of clean data and the threshold sits at
the 99.9th. About a factor of ten of tail probability is missing.

And here is the thing that must be said loudest of all, because it is the one
someone would be tempted to hide. The model sits exactly ON the edge, and
which side it falls on is decided by the seed. Eight seeds, strict creep
count:

  tied,   k=5   0 0 0 0 0 1 0 1     median 0     false alarms median 296
  tied,   k=4   2 0 0 0 0 1 0 1     median 0     false alarms median 335
  raw,    k=4   0 0 5 2 0 0 1 0     median 0     false alarms median 453

On "raw" with seed 2 the model catches ALL FIVE runs, and catches
them in the middle of the ramp (windows 111-157), not at the shutdown: that is
a real detection. With seed 0, same code and same data, it catches zero. A
result that swings between 0 and 5 as the seed varies is not a result: it is a
coin. The number to report is the median, which is zero, and the variance,
which is the whole width of the task.

For completeness, the delivery configuration as it is (horizon 10, k=5,
seed 0): on "tied" (peers) 0/5 strict, 3/5 counting the two shutdown windows,
threshold 3.5627, false alarms 384/44,260; on "raw" 1/5 strict (block 9,
window 151, inside the ramp), 3/5 with the shutdown, threshold 3.8238, false
alarms 398/44,260. Between "tied" and "raw" there is no noteworthy
difference: the peer representation does not help here, because the model
already works on the shape of the window and the common mode had gone away by
itself with the anchoring on the context mean.

On false alarms the number to report to the bench is 384 out of 44,260 samples
with y=0, that is 0.868%, and that is the one to report. But it must also be
said how it is made, because it is informative: 205 of those 384 are on the
injected probe nodes (/corr_thrleak, /corr_probe, /corr_cpumsg, /creep_probe,
/corr_link...) outside their labelled window, and another 92 are all in a
single run, the network_throttle_60s run of block 1, where there is a
network throttle that moves the whole machine. Removing only the probe nodes
leaves 180 out of 43,899, that is 0.410%. The bench labels y=1 only the creep
and correlation runs: the other 47 runs have real anomalies marked y=0, so the
false-alarm figure is an upper bound, not a measurement.

The reason is measurable and instructive. The eight calibration windows that
set the threshold are /statsdcc, /joystick, /robot_state_publisher,
/low_battery_shutdown/battery_monitor in the first ten minutes of the session:
they have five to seven simultaneously unlikely metrics, the best creep window
has five and weaker ones. The creep, seen inside a five-minute window, is a
SMALLER joint disturbance than the ordinary start-up of any ROS node. It is not
a defect of this architecture: it is the 0.70 signal-to-drift ratio of the
task, which at single window and 0.999 quantile leaves no margin.

And there is a number that says where the missing margin is, and it is
PERSISTENCE. Counting for every (run, node) pair the longest run of
consecutive windows with error above 1.3 times its own plateau, /creep_probe
makes 10, 20, 21, 27, 27 over the five creep runs, while the other 354
evaluation series make median 5, 99th percentile 13, maximum 18. Four creeps
out of five are above the maximum of everything else. The evidence the level
needs is therefore there, in this same prediction error, but it lives on
twenty windows in a row and not on a single window: the bench contract asks
for one score per window, and that separation cannot be expressed in here.
Whoever builds L3 on top of this model should use the error as an e-process
and accumulate it; whoever judges it on a single window will find it stuck,
correctly.
"""

from __future__ import annotations

import numpy as np

from .bench import SlowDriftModel

# W = 30 steps, M = 13 metrics. The horizon is the only number to touch.
HORIZON = 10


# ----------------------------------------------------------------------
def _device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _build(kind, m, h, hidden):
    import torch.nn as nn

    # The submodule attribute names are the state_dict keys used by
    # pipeline/fine_tuning.py.
    class Gru(nn.Module):
        """A single recurrent layer, dense head ("head"), output (H, M, 2) = mean and log-scale."""

        def __init__(self):
            super().__init__()
            self.gru = nn.GRU(2 * m, hidden, batch_first=True)
            self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(),
                                       nn.Linear(hidden, 2 * h * m))

        def forward(self, ctx):
            _, s = self.gru(ctx)
            o = self.head(s[-1]).view(-1, h, m, 2)
            return o[..., 0], o[..., 1].clamp(-6.0, 6.0)

    class Conv(nn.Module):
        """Ablation: dilated causal convolution ("body", the body), same parameter budget, same training."""

        def __init__(self):
            super().__init__()
            c = hidden
            self.body = nn.Sequential(
                nn.Conv1d(2 * m, c, 3, padding=2), nn.GELU(),
                nn.Conv1d(c, c, 3, padding=4, dilation=2), nn.GELU(),
                nn.Conv1d(c, c, 3, padding=8, dilation=4), nn.GELU())
            self.head = nn.Sequential(nn.Linear(c, c), nn.GELU(), nn.Linear(c, 2 * h * m))

        def forward(self, ctx):
            y = self.body(ctx.transpose(1, 2))[:, :, :ctx.shape[1]]
            o = self.head(y[:, :, -1]).view(-1, h, m, 2)
            return o[..., 0], o[..., 1].clamp(-6.0, 6.0)

    return (Gru if kind == "gru" else Conv)()


# ----------------------------------------------------------------------
class _Tail:
    """From residual to surprise: -log P(residual larger than this) under clean data.

    Below the 0.99 quantile it is the empirical distribution function of the
    training set; above it is a generalised Pareto fitted on the excesses,
    which extrapolates beyond the observed maximum. Without the extrapolation
    the surprise saturates at -log(1/N) and the whole tail, where the decision
    is made, becomes a flat plateau.

    The curve is ONE, shared by all the metrics, after making them comparable
    by dividing each by its own 0.99 quantile. One curve per metric looks finer
    but it is not: the metrics that are almost constant in training (threads,
    descriptors) have tails estimated on nothing, and in calibration they
    produce surprises of seven or eight when they should produce three.
    """

    def __init__(self, q0: float = 0.99):
        self.q0 = float(q0)

    def fit(self, a: np.ndarray) -> "_Tail":
        from scipy.stats import genpareto
        self.col_scale = np.maximum(np.quantile(a, 0.99, axis=0), 1e-9)
        v = (a / self.col_scale).reshape(-1)
        self.ref = np.sort(v)
        self.n = v.size
        self.thr = float(np.quantile(v, self.q0))
        exc = v[v > self.thr] - self.thr
        if exc.size > 50 and exc.std() > 0:
            try:
                xi, _, sc = genpareto.fit(exc, floc=0)
            except Exception:
                xi, sc = 0.0, max(float(exc.mean()), 1e-9)
        else:
            xi, sc = 0.0, max(float(exc.mean()) if exc.size else 1.0, 1e-9)
        self.xi = float(np.clip(xi, -0.5, 5.0))
        self.sc = float(max(sc, 1e-12))
        return self

    def surprise(self, a: np.ndarray) -> np.ndarray:
        from scipy.stats import genpareto
        v = (a / self.col_scale).reshape(-1)
        k = np.searchsorted(self.ref, v)
        g = -np.log(np.clip((self.n - k + 0.5) / (self.n + 1), 1e-12, 1.0))
        high = v > self.thr
        if high.any():
            sf = genpareto.sf(v[high] - self.thr, self.xi, 0.0, self.sc)
            g[high] = -np.log(1 - self.q0) - np.log(np.clip(sf, 1e-300, 1.0))
        return g.reshape(a.shape)


# ----------------------------------------------------------------------
class SequentialForecast(SlowDriftModel):
    """Predicts the tail of the window from its head (sequential prediction); score = error.

    The constructor parameters are named in the model catalogue (configs/models/catalogue.yaml):
    horizon         : how many final steps to predict (K = W - horizon of context).
    network         : "gru" or "conv", the network body.
    hidden          : hidden size.
    epochs          : epochs.
    seed            : seed.
    k_agreement     : how many metrics must be simultaneously unlikely (agreement).
    crop            : soft clipping level of the context.
    predicted_scale : whether the network also predicts the scale (Laplace likelihood).
    """

    name = "prevseq_gru"

    def __init__(self, horizon: int = HORIZON, network: str = "gru", hidden: int = 96,
                 epochs: int = 40, batch: int = 512, lr: float = 2e-3, seed: int = 0,
                 k_agreement: int = 5, crop: float = 8.0, predicted_scale: bool = True):
        self.horizon = int(horizon)
        self.network = network
        self.hidden = int(hidden)
        self.epochs = int(epochs)
        self.batch = int(batch)
        self.lr = float(lr)
        self.seed = int(seed)
        self.k_agreement = int(k_agreement)
        self.crop = float(crop)
        self.predicted_scale = bool(predicted_scale)

    # -- representation ---------------------------------------------------
    def _split(self, x):
        """Context and future, both as offsets from the context mean.

        Anchoring on the context mean and not on the last step is deliberate:
        the last step is a single noisy sample and anchoring on it injects its
        noise into every horizon. And it removes the LEVEL, which here is
        poison: the scaled metrics reach thousands on nodes that are doing
        nothing wrong, and a model that sees the level learns "this node is
        unusual" instead of "this node is changing in an unusual way".
        """
        k = x.shape[1] - self.horizon
        ctx = x[:, :k, :]
        anchor = ctx.mean(axis=1, keepdims=True)
        return ctx - anchor, x[:, k:, :] - anchor

    def _condition(self, c, f):
        r = self.crop
        # hyperbolic tangent and not a hard clip: the saturation is soft, so
        # the gradient does not die on the extreme windows, which exist.
        cn = np.tanh(c / (r * self.sc_c)) * r
        d = np.diff(np.concatenate([cn[:, :1], cn], axis=1), axis=1)
        return (np.concatenate([cn, d * 3.0], axis=2).astype(np.float32),
                (f / self.sc_f).astype(np.float32))

    # -- training ---------------------------------------------------------
    def fit(self, x: np.ndarray) -> None:
        import torch
        import torch.nn as nn

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        x = np.asarray(x, dtype=np.float32)
        c, f = self._split(x)
        self.sc_c = np.maximum(np.quantile(np.abs(c), 0.99, axis=(0, 1)), 1e-3).astype(np.float32)
        self.sc_f = np.maximum(np.quantile(np.abs(f), 0.99, axis=(0, 1)), 1e-3).astype(np.float32)
        C, F = self._condition(c, f)

        dev = _device()
        m = x.shape[2]
        h = self.horizon
        self.net = _build(self.network, m, h, self.hidden).to(dev)
        # Warm start ONLY if the caller sets self.warm_start = {"states": [...], "lr_factor": f} (the launch transfer
        # lane, which reads the attribute by that name); without it, the network starts from scratch.
        _ws = getattr(self, "warm_start", None)
        if _ws is not None:
            self.net.load_state_dict(_ws["states"][0])
        _lr = self.lr if _ws is None else self.lr * _ws["lr_factor"]

        Ct = torch.from_numpy(C).to(dev)
        Ft = torch.from_numpy(np.clip(F, -30.0, 30.0)).to(dev)
        opt = torch.optim.AdamW(self.net.parameters(), lr=_lr, weight_decay=1e-4)
        n = len(Ct)
        steps = self.epochs * max(1, n // self.batch)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, _lr, total_steps=steps)
        gen = torch.Generator()
        gen.manual_seed(self.seed)

        self.net.train()
        done = 0
        self.history = []                       # For the curves in MLflow
        loss = None                             # set by the first batch; None while no batch was trained
        for ep_ in range(self.epochs):
            if ep_:
                if loss is None:
                    raise ValueError(f"{n} training sequences, fewer than one batch of {self.batch}: "
                                     "no step of the network was taken")
                self.history.append((ep_ - 1, float(loss.detach()), None))
            perm = torch.randperm(n, generator=gen).to(dev)
            for i in range(0, n - self.batch + 1, self.batch):
                j = perm[i:i + self.batch]
                mu, ls = self.net(Ct[j])
                if self.predicted_scale:
                    # Laplace likelihood: |r|/s + log s. L1 instead of L2
                    # because the tails here are heavy and the squared mean
                    # chases the extremes instead of the dynamics.
                    loss = ((Ft[j] - mu).abs() * torch.exp(-ls) + ls).mean()
                else:
                    loss = nn.functional.huber_loss(mu, Ft[j], delta=1.0)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
                opt.step()
                if done < steps - 1:
                    sched.step()
                    done += 1
        self.net.eval()
        self.tail = _Tail(0.99).fit(self._residual(x))

    # -- residual and score -----------------------------------------------
    def _residual(self, x: np.ndarray) -> np.ndarray:
        """(N, M): for every metric, the COHERENT residual along the horizon.

        Coherent means signed mean of the residuals and then absolute value,
        not mean of the absolute values. It is the difference between a filter
        matched to a drift and a noise meter: prediction noise cancels out when
        averaged, a drift does not. With the mean of the moduli the creep
        disappears.
        """
        import torch

        x = np.asarray(x, dtype=np.float32)
        c, f = self._split(x)
        C, F = self._condition(c, f)
        dev = _device()
        mu_l, ls_l = [], []
        with torch.no_grad():
            for i in range(0, len(C), 8192):
                mu, ls = self.net(torch.from_numpy(C[i:i + 8192]).to(dev))
                mu_l.append(mu.cpu().numpy())
                ls_l.append(ls.cpu().numpy())
        mu = np.concatenate(mu_l, axis=0)
        ls = np.concatenate(ls_l, axis=0)
        z = (F - mu) / np.exp(ls) if self.predicted_scale else (F - mu)
        return np.abs(z.mean(axis=1))

    def score(self, x: np.ndarray) -> np.ndarray:
        g = self.tail.surprise(self._residual(x))
        k = int(np.clip(self.k_agreement, 1, g.shape[1]))
        # k-th largest surprise: it takes AGREEMENT between metrics, not a peak.
        return np.sort(g, axis=1)[:, -k].astype(float)


# ----------------------------------------------------------------------
# Ablations: same code, a single number changed. They answer "how much does
# the horizon matter" and "how much does recurrence matter" with numbers.
# ----------------------------------------------------------------------
class PrevSeqO1(SequentialForecast):
    """One step ahead. The easy prediction: the residual is noise, not drift."""
    name = "prevseq_o1"

    def __init__(self, **kw):
        kw.setdefault("horizon", 1)
        super().__init__(**kw)


class PrevSeqO15(SequentialForecast):
    """Half window predicted from the other half. Long horizon, short context."""
    name = "prevseq_o15"

    def __init__(self, **kw):
        kw.setdefault("horizon", 15)
        super().__init__(**kw)


class PrevSeqConv(SequentialForecast):
    """Same scaffolding, dilated convolutional body instead of the GRU."""
    name = "prevseq_conv"

    def __init__(self, **kw):
        kw.setdefault("network", "conv")
        super().__init__(**kw)


# Registry: model name -> class. The dict name REGISTRY and its keys are
# looked up by name (pipeline/evaluate_slow_drift.py, orchestration/signatures.py).
REGISTRY = {
    "prevseq_gru": SequentialForecast,
    "prevseq_o1": PrevSeqO1,
    "prevseq_o15": PrevSeqO15,
    "prevseq_conv": PrevSeqConv,
}
