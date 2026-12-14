"""
USAD window model (Audibert et al., KDD 2020) on the dense_ae skeleton.

Shared encoder E and two decoders D1, D2. Training:
  phase 1 (reconstruction): both AE1 = D1(E(x)) and AE2 = D2(E(x)) minimize
    the masked MSE, with the same early stopping as dense_ae;
  phase 2 (adversarial, `adversarial_epochs`, default 50): at epoch n,
    AE1 minimizes 1/n * ||x - AE1(x)||^2 + (1 - 1/n) * ||x - AE2(AE1(x))||^2
    AE2 minimizes 1/n * ||x - AE2(x)||^2 - (1 - 1/n) * ||x - AE2(AE1(x))||^2
    i.e. AE2 learns to distinguish AE1's reconstructions from real windows.
  `adversarial_epochs=0` is the ablation: a two-headed dense AE.

Score: alpha * ||x - AE1(x)||^2 + beta * ||x - AE2(AE1(x))||^2 per window
(masked means, alpha = beta = 0.5 by default), standardized on training.

Fragility finding: with n ~ 100 training windows the min-max game is
fragile; if any adversarial loss goes non-finite the model automatically
restores the phase-1 weights, logs a warning, and sets
`adversarial_diverged_ = True` (i.e. it degrades to the ablation).

NaN handling, masking, global/pooled modes, determinism (seed), and
persistence are inherited from dense_ae (see that module's docstring).
"""

from __future__ import annotations

import copy
import logging
import math

import torch  # noqa: F401 - re-raises ImportError at module level via dense_ae
from torch import nn

from ros2_anomaly.detectors.broken_correlation.models.dense_ae import _AENet, _MaskedAEBase, _masked_mse
from ros2_anomaly.detectors.broken_correlation.models.registry import register

logger = logging.getLogger(__name__)


@register("usad")
class USADModel(_MaskedAEBase):
    """USAD: shared encoder + two adversarial decoders. See module docstring."""

    name = "usad"

    def __init__(
        self,
        alpha: float = 0.5,
        beta: float = 0.5,
        adversarial_epochs: int = 50,
        adversarial_lr: float | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.adversarial_epochs = int(adversarial_epochs)
        self.adversarial_lr = adversarial_lr
        self.adversarial_diverged_: bool = False

    def _init_nets(self, d: int, hidden: int, bottleneck: int) -> None:
        # Same skeleton as dense_ae; D1/D2 reuse _AENet's decoder half.
        base = _AENet(d, hidden, bottleneck, self.dropout).to(self.device)
        self.enc_ = base.encoder
        self.dec1_ = base.decoder
        self.dec2_ = _AENet(d, hidden, bottleneck, self.dropout).to(self.device).decoder

    def _modules(self) -> dict[str, nn.Module]:
        return {"enc": self.enc_, "dec1": self.dec1_, "dec2": self.dec2_}

    def _set_train(self, training: bool) -> None:
        for mod in self._modules().values():
            mod.train(training)

    def _train(
        self, xt: torch.Tensor, mt: torch.Tensor,
        xv: torch.Tensor, mv: torch.Tensor,
    ) -> None:
        self.adversarial_diverged_ = False
        self._phase1(xt, mt, xv, mv)
        if self.adversarial_epochs > 0:
            self._phase2(xt, mt)
        self._set_train(False)

    def _phase1(
        self, xt: torch.Tensor, mt: torch.Tensor,
        xv: torch.Tensor, mv: torch.Tensor,
    ) -> None:
        """Plain reconstruction for both heads, early stopping on validation."""
        params = (
            list(self.enc_.parameters())
            + list(self.dec1_.parameters())
            + list(self.dec2_.parameters())
        )
        opt = torch.optim.Adam(params, lr=self.lr)
        best, best_state, wait = math.inf, None, 0
        for _ in range(self.max_epochs):
            self._set_train(True)
            opt.zero_grad()
            z = self.enc_(xt)
            loss = _masked_mse(self.dec1_(z), xt, mt) + _masked_mse(
                self.dec2_(z), xt, mt
            )
            loss.backward()
            opt.step()
            self._set_train(False)
            with torch.no_grad():
                zv = self.enc_(xv)
                vloss = float(
                    _masked_mse(self.dec1_(zv), xv, mv)
                    + _masked_mse(self.dec2_(zv), xv, mv)
                )
            if not math.isfinite(vloss):
                break  # diverged: keep the best snapshot so far
            if vloss < best - 1e-7:
                best, wait = vloss, 0
                best_state = self._snapshot()
            else:
                wait += 1
                if wait >= self.patience:
                    break
        if best_state is not None:
            self._restore(best_state)

    def _phase2(self, xt: torch.Tensor, mt: torch.Tensor) -> None:
        """USAD adversarial phase; falls back to phase-1 weights on divergence."""
        snapshot = self._snapshot()
        lr = self.lr if self.adversarial_lr is None else float(self.adversarial_lr)
        opt1 = torch.optim.Adam(
            list(self.enc_.parameters()) + list(self.dec1_.parameters()), lr=lr
        )
        opt2 = torch.optim.Adam(
            list(self.enc_.parameters()) + list(self.dec2_.parameters()), lr=lr
        )
        self._set_train(True)
        for n in range(1, self.adversarial_epochs + 1):
            w1, w2 = 1.0 / n, 1.0 - 1.0 / n
            # AE1 step: reconstruct x and fool AE2.
            opt1.zero_grad()
            opt2.zero_grad()
            ae1 = self.dec1_(self.enc_(xt))
            ae2ae1 = self.dec2_(self.enc_(ae1))
            loss1 = w1 * _masked_mse(ae1, xt, mt) + w2 * _masked_mse(ae2ae1, xt, mt)
            loss1.backward()
            opt1.step()
            # AE2 step: reconstruct x and expose AE1's reconstructions.
            opt1.zero_grad()
            opt2.zero_grad()
            ae1 = self.dec1_(self.enc_(xt))
            ae2 = self.dec2_(self.enc_(xt))
            ae2ae1 = self.dec2_(self.enc_(ae1))
            loss2 = w1 * _masked_mse(ae2, xt, mt) - w2 * _masked_mse(ae2ae1, xt, mt)
            loss2.backward()
            opt2.step()
            l1, l2 = float(loss1.detach()), float(loss2.detach())
            if not (math.isfinite(l1) and math.isfinite(l2)):
                # Research finding: with ~100 training windows the min-max
                # game is fragile and can blow up. Degrade gracefully.
                logger.warning(
                    "%s: adversarial phase diverged at epoch %d "
                    "(loss1=%s, loss2=%s), falling back to phase-1 weights",
                    self.name, n, l1, l2,
                )
                self._restore(snapshot)
                self.adversarial_diverged_ = True
                break

    def _snapshot(self) -> dict:
        return {k: copy.deepcopy(m.state_dict()) for k, m in self._modules().items()}

    def _restore(self, snapshot: dict) -> None:
        for k, mod in self._modules().items():
            mod.load_state_dict(snapshot[k])

    def _cell_errors_t(self, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        ae1 = self.dec1_(self.enc_(x))
        ae2ae1 = self.dec2_(self.enc_(ae1))
        return (self.alpha * (x - ae1) ** 2 + self.beta * (x - ae2ae1) ** 2) * m

    def _config(self) -> dict:
        return {
            **super()._config(),
            "alpha": self.alpha,
            "beta": self.beta,
            "adversarial_epochs": self.adversarial_epochs,
            "adversarial_lr": self.adversarial_lr,
        }

    def _state_extra(self) -> dict:
        return {"adversarial_diverged": self.adversarial_diverged_}

    def _load_extra(self, state: dict) -> None:
        self.adversarial_diverged_ = bool(state.get("adversarial_diverged", False))
