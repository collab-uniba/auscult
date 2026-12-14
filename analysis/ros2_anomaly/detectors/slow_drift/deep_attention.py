"""Attention encoder (small transformer) for the Slow Drift (L3) bench.

##############################################################
# WHY IT IS HERE                                             #
##############################################################
It is the model that recent critical literature (Quo Vadis, ICML 2024;
TSB-AD, NeurIPS 2024) points to as overrated: under honest evaluation the
Anomaly Transformer comes last out of 23 methods. It is in the bench precisely
for this. If it loses against a two-line statistic like DuoFinestra it is a
citable result; if it holds, it is a stronger result because it goes against
expectations.

##############################################################
# THE TASK IT IS GIVEN                                       #
##############################################################
Masked reconstruction, BERT style. Some steps of the window are replaced by a
[MASK] token and the network must put them back using the remaining steps. The
score is the reconstruction error.

Masking is NOT an implementation detail. An encoder that sees all thirty steps
and must return the same thirty steps learns the identity: the error goes to
zero everywhere, anomalies included, and the model does not exist. The mask is
the only thing that forces attention to use the CONTEXT, that is the dynamics.

Four ways of masking, and on a ramp they are not equivalent at all (the
values are the constructor values named in the model catalogue,
configs/models/catalogue.yaml):

  "sparse"   one step every four. The missing step lies BETWEEN two
             known steps, so interpolating is enough, and a linear ramp
             interpolates very well. This task is almost blind to creep by
             construction: it is here because it is the most common choice in
             the literature and it must be measured, not assumed.
  "block"    five contiguous blocks of six steps, disjoint, covering
             the window exactly once. At the edges the block must be
             EXTRAPOLATED.
  "tail"     only the last six steps, predicted from the first
             twenty-four. It is pure extrapolation: the error of a ramp grows
             with the horizon, that of noise does not.
  "causal"   causal mask in the attention: step t is predicted only
             from steps < t. Every step is a one-shot extrapolation.

##############################################################
# VALUE OR INCREMENT: THE CHOICE THAT DECIDES EVERYTHING     #
##############################################################
objective="value"      the network predicts the value of the masked
                        step.
objective="increment"  the network predicts the masked step MINUS
                        the last step observed before the hole.

It looks like a harmless reparametrisation and it is not. The bench measures
that during the clean part of a run the score rises by itself by +0.371 in
thirteen minutes while the fault adds +0.259: the machine moves more than the
fault. Predicting the VALUE makes a model of "what is high", and the residual
of a metric sitting eight deviations from the median is always large, before
the fault included. Predicting the INCREMENT cancels the level by algebra and
leaves only what is CHANGING, which is what the L3 level must find.

It is also the only parametrisation in which the task is hard in the right
way: on clean data the increment is almost zero, so the network learns the
prior "nothing moves", and a ramp violates it in proportion to the slope.

##############################################################
# THE INTERNAL CALIBRATION, STATED CLEARLY                   #
##############################################################
The input tensor is already scaled with median and MAD per metric, and it is
not touched: nothing is reread from disk and no preparation is rebuilt. But
the MAD of an almost constant metric is tiny, and the division blows up the
tail: on train the values reach 1.9e4 and the per-metric standard deviation
goes from 3 to 832.

So the network has, as its first layer, an affine calibration per metric
estimated ONLY on the clean train set inside fit(). It is a parameter of the
model, exactly like the mean that PcaRicostruzione subtracts or the whitening
that MahaFinestra applies; without it, the network diverges at the first
step.

A measured number worth writing down: using the interquartile range as the
scale, the almost constant metrics give z up to 4.8e3 and the network cannot
even emit those values, so the residual becomes a LEVEL detector disguised as
a reconstruction error. Using the standard deviation the maximum drops to 44
and the 99.9th percentile to 12.5. The non-robust scale is needed, precisely
because the data have already been robustly scaled once.

Symmetrically at the output: the residual of each metric is divided by its
typical deviation on train, otherwise the score is decided by two noisy
metrics out of thirteen and the other eleven do not vote.

##############################################################
# THE PROOF THAT TIME REALLY MATTERS                         #
##############################################################
Attention is permutation-invariant if the positional encoding is weak, and on
a ramp the order is ALL the information. The module exposes
permutation_trial() (permutation test): the steps inside the window are
permuted and one looks at how much the score changes. If it does not change,
the network only looks at the distribution of the values and cannot have
learnt a ramp, because a permuted ramp is no longer a ramp.

Measured on 8,887 evaluation windows, default configuration: Spearman between
original score and permuted score 0.89; mean score 0.273 -> 0.600. So the
order half matters: the network notices that a permuted window is unnatural
(the score doubles), but the RANKING that decides who crosses the threshold is
89% the one that would be obtained by looking only at the distribution of the
values. The positional encoding is not inert, but it is not what drives the
verdict either.

##############################################################
# WHAT IT REALLY MEASURES ON THE BENCH, WITHOUT EMBELLISHING #
##############################################################
"tied" representation, threshold at the 0.999 quantile of the calibration
scores:

  creep detected with the right node   3/5      median latency 1200 s
  false alarms (y == 0)                106 / 44,260   (0.24%)
  alarms BEFORE the ramp starts        4/5 runs
  rank of the culprit node             1/73 in all five runs

The 3/5 is NOT detection of the ramp, and it is the most important thing in
the whole file. The 1200 s latency is exactly the last labelled window, and in
three runs out of five (blocks 6, 8 and 9) that window contains a step
entirely at zero: the node's process has died and the tensor has been filled
with zeros. Removing the windows with at least one empty step, the detection
goes to 0/5 and the peaks collapse from 5.2-5.5 times the threshold to
0.16-0.21 times.

The trajectory of the score on the culprit node says it even more clearly:
inside the fault segment it oscillates between 0.30 and 1.50, that is inside
the same interval in which it oscillated BEFORE the fault (0.47-1.54); then it
jumps to 37-40 in the death window and to 56-96 in the next one. The "4/5
alarms before" are the same artefact at the other end too: the score of the
very first window of the run, when the node is born, is 89-93.

This model, and judging from the same latencies also PcaRicostruzione and
ArResiduo of the base bench, detects the BIRTH and the DEATH of a process. Of
the ramp at +3%/minute it sees nothing. The reason is arithmetic and can be
computed without training anything: the slope of the creep is 0.31 MAD units
per step on the CPU metric, which over six masked steps makes about 1.1 MAD
units, that is 0.08 calibrated units, that is a contribution to the score of
about 0.08 against a threshold of 7.24. The ramp is 1% of the threshold.

And the threshold is high for a reason that has nothing to do with the ramp:
the tail of the calibration scores is made of 118 windows out of 8,573 that
belong to three nodes only, /corr_thrleak, /corr_cpumsg and /corr_probe, that
is the probes of the other anomalies that run benignly in the baselines too.
They are 1.4% of the calibration sample and they alone decide the 0.999
quantile.
"""
from __future__ import annotations

import numpy as np

from .bench import SlowDriftModel

# ----------------------------------------------------------------------
# Hyperparameters. Small on purpose: 26 thousand windows of 30 steps cannot
# support a large model, and the bench asks for less than ten minutes.
# ----------------------------------------------------------------------
D_MODEL = 64
HEADS = 4
LAYERS = 2
FF = 128
DROPOUT = 0.1
EPOCHS = 40
BATCH = 256
LR = 1e-3
WD = 1e-4
SEED = 0
BLOCK = 6           # steps masked in one go
SPARSE_STRIDE = 4   # one step every four, for the "sparse" task
WARMUP = 8          # the first steps have no context: they are not judged


def _torch():
    import torch
    return torch


# ----------------------------------------------------------------------
def masks_for(w: int, task: str) -> list[tuple[np.ndarray, int]]:
    """Fixed masks, each with its REFERENCE step.

    Each mask is (masked_steps, index_of_the_reference_step). The reference is
    the last step observed BEFORE the hole, and it is the one from which the
    increment is measured; for the first block, which has no before, the
    first step observed after is used.

    The masks are disjoint and cover the window exactly once, so every step is
    reconstructed only once and the score does not depend on any draw: the
    same window always gives the same number, otherwise the threshold means
    nothing.
    """
    out: list[tuple[np.ndarray, int]] = []
    if task == "block":
        for a in range(0, w, BLOCK):
            m = np.zeros(w, dtype=bool)
            b = min(a + BLOCK, w)
            m[a:b] = True
            out.append((m, a - 1 if a > 0 else b))
    elif task == "tail":
        m = np.zeros(w, dtype=bool)
        m[w - BLOCK:] = True
        out.append((m, w - BLOCK - 1))
    else:  # "sparse"
        for r in range(SPARSE_STRIDE):
            m = np.zeros(w, dtype=bool)
            m[r::SPARSE_STRIDE] = True
            # reference: the step before the first masked one
            out.append((m, r - 1 if r > 0 else 1))
    return out


# ----------------------------------------------------------------------
def _build_net(m: int, w: int, d: int = D_MODEL):
    torch = _torch()
    nn = torch.nn

    class Net(nn.Module):
        # The submodule, buffer and parameter names are the state_dict keys used
        # by pipeline/fine_tuning.py.
        def __init__(self):
            super().__init__()
            # affine calibration per metric (centre and scale): estimated in
            # fit(), not learnt
            self.register_buffer("centre", torch.zeros(m))
            self.register_buffer("scale", torch.ones(m))
            self.emb = nn.Linear(m, d)
            # LEARNT positional encoding, one per step. On thirty steps it is
            # more expressive than the sinusoidal one and costs 30x64
            # parameters.
            self.pos = nn.Parameter(torch.randn(1, w, d) * 0.02)
            self.tok_mask = nn.Parameter(torch.randn(1, 1, d) * 0.02)
            layer = nn.TransformerEncoderLayer(
                d_model=d, nhead=HEADS, dim_feedforward=FF,
                dropout=DROPOUT, activation="gelu",
                batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, LAYERS,
                                             enable_nested_tensor=False)
            self.norma = nn.LayerNorm(d)
            self.head = nn.Linear(d, m)

        def calibrate(self, x):
            return (x - self.centre) / self.scale

        def forward(self, z, mask=None, attn=None):
            h = self.emb(z)
            if mask is not None:
                # the masked step does not enter: in its place a learnt
                # token. Only the position remains, which is the point.
                h = torch.where(mask.unsqueeze(-1), self.tok_mask.to(h.dtype), h)
            h = h + self.pos
            h = self.enc(h, mask=attn)
            return self.head(self.norma(h))

    return Net()


# ----------------------------------------------------------------------
class AttentionEncoder(SlowDriftModel):
    """2-layer transformer encoder (attention encoder), masked reconstruction.

    The constructor parameters are named in the model catalogue (configs/models/catalogue.yaml):
    task        "tail" (default) | "block" | "sparse" | "causal"
    objective   "increment" (default) | "value"
    calibration residual divided by the typical per-metric deviation on train
    epochs, seed, d_model (model width), verbose
    """

    name = "attn_tail_incr"

    def __init__(self, task: str = "tail", objective: str = "increment",
                 calibration: bool = True, epochs: int = EPOCHS, seed: int = SEED,
                 d_model: int = D_MODEL, verbose: bool = False):
        if task not in {"tail", "block", "sparse", "causal"}:
            raise ValueError(task)
        if objective not in {"increment", "value"}:
            raise ValueError(objective)
        self.task = task
        self.objective = objective
        self.calibration = bool(calibration)
        self.epochs = int(epochs)
        self.seed = int(seed)
        self.d_model = int(d_model)
        self.verbose = bool(verbose)
        self.net = None
        self.device = "cpu"
        self.w = self.m = None
        self.res_scale = None
        # training summary; its keys are kept as they were
        self.journal: dict = {}

    # ------------------------------------------------------------------
    def _seed_all(self):
        torch = _torch()
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        np.random.seed(self.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    def _causal_attn(self, w):
        torch = _torch()
        # True = not allowed to look: step t sees only steps <= t
        return torch.triu(torch.ones(w, w, dtype=torch.bool),
                          diagonal=1).to(self.device)

    # ------------------------------------------------------------------
    def fit(self, x: np.ndarray) -> None:
        torch = _torch()
        F = torch.nn.functional
        self._seed_all()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        xa = np.nan_to_num(np.asarray(x, dtype=np.float32))
        n, w, m = xa.shape
        self.w, self.m = w, m

        self.net = _build_net(m, w, self.d_model).to(self.device)

        # --- affine calibration, from the clean train set only ------------
        flat = xa.reshape(-1, m)
        center = np.median(flat, axis=0)
        sc = flat.std(axis=0)
        sc = np.where(sc > 1e-3, sc, 1.0)
        with torch.no_grad():
            self.net.centre.copy_(torch.as_tensor(center, dtype=torch.float32))
            self.net.scale.copy_(torch.as_tensor(sc, dtype=torch.float32))
        # Warm start ONLY if the caller sets self.warm_start = {"states": [...], "lr_factor": f} (the launch transfer
        # lane, which reads the attribute by that name); without it, the network starts from scratch. The centre and the
        # scale stay those just estimated on the data of this fit (statistics outside the weights)
        _ws = getattr(self, "warm_start", None)
        _lr = LR if _ws is None else LR * _ws["lr_factor"]
        if _ws is not None:
            _sd = {k: v for k, v in _ws["states"][0].items() if k not in ("centre", "scale")}
            _mk = self.net.load_state_dict(_sd, strict=False)
            if set(_mk.missing_keys) != {"centre", "scale"} or _mk.unexpected_keys:
                raise ValueError(f"warm start: keys {_mk}")

        X = torch.as_tensor(xa, device=self.device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=_lr, weight_decay=WD)
        steps = max(1, (n + BATCH - 1) // BATCH) * self.epochs
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=_lr,
                                                    total_steps=steps,
                                                    pct_start=0.15)
        g = torch.Generator()
        g.manual_seed(self.seed)
        attn = self._causal_attn(w) if self.task == "causal" else None
        fixed_masks = None if self.task == "causal" else masks_for(w, self.task)
        losses = []

        self.net.train()
        for ep in range(self.epochs):
            perm = torch.randperm(n, generator=g).to(self.device)
            tot = 0.0
            for i in range(0, n, BATCH):
                idx = perm[i:i + BATCH]
                z = self.net.calibrate(X[idx])
                p, t = self._pred_and_target(z, fixed_masks, attn, g)
                loss = F.mse_loss(p, t)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
                sched.step()
                tot += float(loss.detach()) * len(idx)
            losses.append(round(tot / n, 5))
            if self.verbose and (ep % 10 == 0 or ep == self.epochs - 1):
                print(f"    epoch {ep:3d}  loss {tot / n:.5f}", flush=True)

        self.history = [(i, p, None) for i, p in enumerate(losses)]      # For the curves in MLflow
        self.journal = {"initial_loss": losses[0], "loss_finale": losses[-1],
                        "task": self.task, "objective": self.objective,
                        "device": self.device,
                        "parameters": int(sum(q.numel() for q in self.net.parameters()))}

        # --- residual scale per metric, always and only from train --------
        self.res_scale = np.ones(m, dtype=np.float32)
        if self.calibration:
            r, weight = self._residuals(xa)
            den = weight.sum()
            s = np.sqrt((r ** 2).sum(axis=(0, 1)) / max(den * len(r), 1.0))
            self.res_scale = np.where(s > 1e-6, s, 1.0).astype(np.float32)
        self.journal["scale_res"] = [round(float(v), 4) for v in self.res_scale]

    # ------------------------------------------------------------------
    def _pred_and_target(self, z, fixed_masks, attn, g=None):
        """Prediction and target in the calibrated space, for the chosen task."""
        torch = _torch()
        if self.task == "causal":
            p = self.net(z, None, attn)[:, WARMUP - 1:-1]
            t = z[:, WARMUP:]
            if self.objective == "increment":
                t = t - z[:, WARMUP - 1:-1]
            return p, t
        # one of the fixed masks, drawn at random during training
        k = 0 if g is None else int(torch.randint(len(fixed_masks), (1,), generator=g))
        mm, ref = fixed_masks[k]
        mask = torch.as_tensor(mm, device=z.device)
        p = self.net(z, mask.unsqueeze(0).expand(z.shape[0], -1), None)[:, mm, :]
        t = z[:, mm, :]
        if self.objective == "increment":
            t = t - z[:, ref:ref + 1, :]
        return p, t

    # ------------------------------------------------------------------
    def _residuals(self, xa: np.ndarray):
        """Residuals (N, W, M) and weight (W,) = how many times each step is judged.

        No draw: the masks are fixed and disjoint, so every judged step is
        judged exactly once and the score is reproducible bit for bit for the
        same seed.
        """
        torch = _torch()
        self.net.eval()
        w = self.w
        attn = self._causal_attn(w) if self.task == "causal" else None
        fixed_masks = None if self.task == "causal" else masks_for(w, self.task)
        weight = np.zeros(w, dtype=np.float32)
        if self.task == "causal":
            weight[WARMUP:] = 1.0
        else:
            for mm, _ in fixed_masks:
                weight[mm] += 1.0
        out = np.zeros((len(xa), w, self.m), dtype=np.float32)
        chunk = 4096
        with torch.no_grad():
            for i in range(0, len(xa), chunk):
                X = torch.as_tensor(xa[i:i + chunk], device=self.device)
                z = self.net.calibrate(X)
                r = torch.zeros_like(z)
                if self.task == "causal":
                    p, t = self._pred_and_target(z, None, attn)
                    r[:, WARMUP:] = p - t
                else:
                    for mm, ref in fixed_masks:
                        mask = torch.as_tensor(mm, device=z.device)
                        p = self.net(z, mask.unsqueeze(0).expand(z.shape[0], -1),
                                     None)[:, mm, :]
                        t = z[:, mm, :]
                        if self.objective == "increment":
                            t = t - z[:, ref:ref + 1, :]
                        r[:, mm, :] = p - t
                out[i:i + chunk] = r.float().cpu().numpy()
        return out, weight

    # ------------------------------------------------------------------
    def score(self, x: np.ndarray) -> np.ndarray:
        """(N,) typical reconstruction error per cell. Higher = more anomalous."""
        xa = np.nan_to_num(np.asarray(x, dtype=np.float32))
        r, weight = self._residuals(xa)
        r = r / self.res_scale
        # quadratic mean over the judged cells only, then square root: it is
        # an error per cell, not a sum that grows with W.
        den = max(float(weight.sum()) * self.m, 1.0)
        s = np.sqrt((r ** 2).sum(axis=(1, 2)) / den)
        return np.nan_to_num(s.astype(float), nan=0.0, posinf=0.0, neginf=0.0)


# ----------------------------------------------------------------------
def permutation_test(mod: AttentionEncoder, x: np.ndarray, seed: int = 1) -> dict:
    """Permutation test: how much the ORDER of the steps matters for this model.

    It permutes the steps inside every window and compares the scores. If the
    score does not change, attention is looking only at the distribution of
    the values: the positional encoding served no purpose and the model cannot
    have learnt a ramp, because a permuted ramp is no longer a ramp.

    The function name (named in configs/models.yaml), the `seed` (seed)
    parameter and the returned keys are kept.
    """
    from scipy.stats import spearmanr
    rng = np.random.default_rng(seed)
    p = rng.permutation(x.shape[1])
    s0 = mod.score(x)
    s1 = mod.score(np.ascontiguousarray(x[:, p, :]))
    den = np.maximum(np.abs(s0), 1e-9)
    return {
        "spearman": round(float(spearmanr(s0, s1).statistic), 4),
        "variation_rel_median": round(float(np.median(np.abs(s1 - s0) / den)), 4),
        "original_mean": round(float(s0.mean()), 4),
        "permuted_mean": round(float(s1.mean()), 4),
    }


# Registry: model name -> class. The dict name REGISTRY and its keys are
# looked up by name (pipeline/evaluate_slow_drift.py, orchestration/signatures.py).
REGISTRY = {AttentionEncoder.name: AttentionEncoder}
