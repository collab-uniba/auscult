#!/usr/bin/env python3
"""FINE TUNING mechanism for the frozen deep models of Broken Correlation (L2) and Slow Drift (L3).
Rules fixed in advance, before measuring.

THE PROBLEM. The deep models are FROZEN files and are not touched. Their
`fit()` builds the network from scratch and trains it: there is no interface
for "start again from these weights". Pre-training on the robot and adapting on
the simulation needs exactly that.

THE SOLUTION, and it is the only thing this file does. Two external hooks,
temporary, active only inside the adaptation call, placed at the two most
general points that exist in the model code:

  (1) `torch.nn.Module.to` -- every model builds the network and sends it to
      the device right away. It is the first moment the module exists and also
      the last one before the model starts feeding it data. We hook there and
      load the pre-trained weights. A module is matched with its snapshot by the
      SIGNATURE of the state_dict keys, not by arrival order, so it also holds
      for ensembles of networks (tcn_ae builds 5 of them).

      Why not hook the optimizer: svdd_seq computes the centre of the sphere
      with a forward pass on the network BEFORE building the optimizer. With a
      late hook that centre would come from a random network instead of the
      pre-trained one, and it would be a different recipe for one model only.

  (2) `torch.optim.Adam`, `torch.optim.AdamW` and `OneCycleLR.max_lr` -- the
      learning rate is multiplied by the declared factor.
      Why not pass `lr=` to the model constructor: `attn_tail_incr` does not
      expose `lr` as an argument, it uses a module constant. Reducing inside
      the optimizer is the only way to have ONE recipe for all models instead
      of an exception. `OneCycleLR` has to be handled separately because it
      rewrites the group learning rate from its own `max_lr` and would undo the
      reduction.

WHAT THIS FILE DOES NOT DO. It does not choose hyperparameters, does not freeze
layers, does not choose epochs: those are in the rules fixed in advance and the
caller passes them. It imports no model and knows no model name: it works on
any class that builds torch modules inside `fit()`.

MANDATORY CHECK. `Adapter` counts how many modules it loaded and how many
optimizers it reduced. If a count is zero the adaptation did NOT happen: the
corresponding row must be thrown away, not interpreted. The caller writes the
two counts into the CSV.
"""
from __future__ import annotations

import contextlib
from typing import Any


def _torch():
    import torch
    return torch


# ----------------------------------------------------------------------
def snapshot(obj: Any) -> list[dict]:
    """Copy to CPU the state_dict of every reachable torch module.

    It looks inside the model instance: direct attributes, and lists or tuples
    of attributes (tcn_ae keeps its five networks in `self.reti`, svdd_seq its
    spheres in `self.reti`). The order is that of `vars()`, that is the
    assignment order, but the order is not load-bearing: reloading matches by
    key signature.

    Returns a list of snapshots, one per module. The state_dict carries weights
    AND buffers, so the BatchNorm running averages and the registered buffers
    (`centre`/`scale` of attn_tail_incr) travel together with the weights.
    """
    torch = _torch()
    seen: list[int] = []
    snapshots: list[dict] = []

    def add(m):
        if not isinstance(m, torch.nn.Module) or id(m) in seen:
            return
        seen.append(id(m))
        snapshots.append({k: v.detach().to("cpu").clone()
                          for k, v in m.state_dict().items()})

    for v in vars(obj).values():
        if isinstance(v, (list, tuple)):
            for e in v:
                add(e)
        else:
            add(v)
    return snapshots


# ----------------------------------------------------------------------
class Adapter:
    """Context that loads pre-trained weights and reduces the learning rate.

        with Adapter(snapshots, lr_factor=0.1) as ad:
            model.fit(x_target)
        assert ad.loaded_modules == len(snapshots) and ad.reduced_steps > 0

    Outside the `with` nothing stays modified: the original torch methods go
    back in place even if `fit()` raises.
    """

    def __init__(self, snapshots: list[dict], lr_factor: float = 0.1):
        self.snapshots = list(snapshots)
        self.lr_factor = float(lr_factor)
        self.loaded_modules = 0
        self.reduced_steps = 0
        self.skipped_modules = 0
        self._used: list[bool] = [False] * len(self.snapshots)
        self._signatures = [tuple(sorted(s.keys())) for s in self.snapshots]
        self._already_seen: list[int] = []
        self._stack = None

    # -- (1) loading the weights ---------------------------------------
    def _load(self, module) -> None:
        # a model may send the same module to the device more than once: the
        # second time it is not a module without a snapshot, it is the same
        # module. It is not reloaded and not counted as skipped.
        if id(module) in self._already_seen:
            return
        self._already_seen.append(id(module))
        signature = tuple(sorted(module.state_dict().keys()))
        for i, (f, used) in enumerate(zip(self._signatures, self._used)):
            if used or f != signature:
                continue
            dev = next((p.device for p in module.parameters()), None)
            state = self.snapshots[i]
            if dev is not None:
                state = {k: v.to(dev) for k, v in state.items()}
            module.load_state_dict(state)
            self._used[i] = True
            self.loaded_modules += 1
            return
        # no compatible snapshot: the module is not pre-trained. Nothing is
        # made up, it is counted and declared.
        self.skipped_modules += 1

    # ------------------------------------------------------------------
    def __enter__(self) -> "Adapter":
        torch = _torch()
        self._stack = contextlib.ExitStack()
        ad = self

        orig_to = torch.nn.Module.to

        def hooked_to(module, *a, **k):
            r = orig_to(module, *a, **k)
            # only modules with parameters of their own: empty containers have
            # nothing to load and must not be counted.
            if any(True for _ in module.parameters()):
                ad._load(module)
            return r

        self._stack.enter_context(_replace(torch.nn.Module, "to", hooked_to))

        for name in ("Adam", "AdamW"):
            Cls = getattr(torch.optim, name, None)
            if Cls is None:
                continue
            self._stack.enter_context(
                _replace(torch.optim, name, _reduced_optimizer(Cls, ad)))

        sched = torch.optim.lr_scheduler
        if hasattr(sched, "OneCycleLR"):
            self._stack.enter_context(
                _replace(sched, "OneCycleLR",
                         _reduced_onecycle(sched.OneCycleLR, ad)))
        return self

    def __exit__(self, *e) -> bool:
        self._stack.close()
        self._stack = None
        return False

    # ------------------------------------------------------------------
    @property
    def outcome(self) -> dict:
        return {"loaded_modules": self.loaded_modules,
                "expected_modules": len(self.snapshots),
                "skipped_modules": self.skipped_modules,
                "reduced_steps": self.reduced_steps,
                "lr_factor": self.lr_factor}

    def is_valid(self) -> bool:
        """True only if the adaptation really happened, all of it."""
        return (self.loaded_modules == len(self.snapshots)
                and self.skipped_modules == 0
                and self.reduced_steps > 0)


# ----------------------------------------------------------------------
@contextlib.contextmanager
def _replace(obj, name: str, new):
    old = getattr(obj, name)
    setattr(obj, name, new)
    try:
        yield
    finally:
        setattr(obj, name, old)


def _reduced_optimizer(Cls, ad: Adapter):
    """Subclass that multiplies the learning rate by the declared factor.

    The learning rate may arrive as a positional argument (`Adam(params, lr)`),
    as a keyword, or not at all (class default). All three cases are handled,
    and the "not arrived" case is read from the groups after construction, so
    the class default is reduced too.
    """

    class Reduced(Cls):  # type: ignore[misc, valid-type]
        def __init__(self, params, *a, **k):
            explicit = False
            if "lr" in k and isinstance(k["lr"], (int, float)):
                k["lr"] = float(k["lr"]) * ad.lr_factor
                explicit = True
            elif a and isinstance(a[0], (int, float)):
                a = (float(a[0]) * ad.lr_factor,) + tuple(a[1:])
                explicit = True
            super().__init__(params, *a, **k)
            if not explicit:
                for g in self.param_groups:
                    if isinstance(g.get("lr"), (int, float)):
                        g["lr"] = float(g["lr"]) * ad.lr_factor
            # `initial_lr` does not exist yet: the schedulers write it when
            # they are built, reading the `lr` that is already reduced here.
            ad.reduced_steps += 1

    Reduced.__name__ = Cls.__name__
    return Reduced


def _reduced_onecycle(Cls, ad: Adapter):
    """OneCycleLR rewrites the learning rate from its own max_lr: it must be reduced there too."""

    class Reduced(Cls):  # type: ignore[misc, valid-type]
        def __init__(self, optimizer, max_lr, *a, **k):
            if isinstance(max_lr, (int, float)):
                max_lr = float(max_lr) * ad.lr_factor
            elif isinstance(max_lr, (list, tuple)):
                max_lr = [float(v) * ad.lr_factor for v in max_lr]
            super().__init__(optimizer, max_lr, *a, **k)

    Reduced.__name__ = Cls.__name__
    return Reduced
