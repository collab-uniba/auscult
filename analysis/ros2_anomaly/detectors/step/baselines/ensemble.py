"""
Detector ensemble: combine multiple anomaly detectors with majority voting.

This module is detector-agnostic: it operates on already-produced binary
predictions (one vector per detector, aligned by window_id). It does NOT
import L1 or any specific SotA detector; it just combines votes.

Three things live here:

  1. VOTING_RULES: dict of named voting strategies (any, majority, strict,
     unanimous, custom-threshold).

  2. ensemble_predictions(): combines per-window predictions from N detectors
     into a single per-window prediction using a chosen voting rule.

  3. EnsembleVoter: small class for streaming/per-window use cases (one vote
     at a time), useful for online L2/L3 integration where we don't have all
     predictions upfront.

Usage example:

    from ros2_anomaly.detectors.step.baselines.ensemble import ensemble_predictions

    votes_by_window = {
        0: [0, 0, 0, 0],   # window 0: no detector flagged
        1: [1, 0, 0, 0],   # window 1: only L1 flagged
        2: [1, 1, 1, 0],   # window 2: 3/4 detectors flagged
        ...
    }
    final_pred = ensemble_predictions(votes_by_window, rule="majority")
    # → {0: 0, 1: 0, 2: 1, ...}

The ensemble has no notion of detector identity: it doesn't know which vote
comes from which detector. To weight detectors differently, multiply their
votes before passing in (e.g. counted twice if you want double weight).
"""

from __future__ import annotations

from typing import Callable, Iterable


# ────────────────────────────────────────────────────────────────────────
# voting rules
# ────────────────────────────────────────────────────────────────────────

VotingRule = Callable[[Iterable[int]], int]

VOTING_RULES: dict[str, VotingRule] = {
    "any":       lambda votes: int(sum(votes) >= 1),
    "majority":  lambda votes: int(sum(votes) >= 2),
    "strict":    lambda votes: int(sum(votes) >= 3),
    "unanimous": lambda votes: int(sum(votes) == len(list(votes)) if hasattr(votes, "__len__") else False),
}


def make_threshold_rule(min_votes: int) -> VotingRule:
    """
    Custom rule: flag as anomaly if at least `min_votes` detectors agree.
    Useful when the number of detectors changes (e.g. 5 detectors, want ≥3).
    """
    def rule(votes: Iterable[int]) -> int:
        return int(sum(votes) >= min_votes)
    return rule


# Properly handle "unanimous" with arbitrary length: sum == len
def _unanimous(votes: Iterable[int]) -> int:
    vs = list(votes)
    if not vs:
        return 0
    return int(sum(vs) == len(vs))


VOTING_RULES["unanimous"] = _unanimous


# ────────────────────────────────────────────────────────────────────────
# functional API
# ────────────────────────────────────────────────────────────────────────


def ensemble_predictions(
    votes_by_window: dict[int, list[int]],
    rule: str = "majority",
) -> dict[int, int]:
    """
    Combine per-window detector votes into a single ensemble prediction.

    Args:
        votes_by_window: dict mapping window_id → list of N binary votes,
            one per detector. The list must have the same length for all
            windows (i.e. all detectors covered every window).
        rule: name of the voting rule to apply. Must be a key of VOTING_RULES,
            or use `make_threshold_rule(N)` for custom thresholds.

    Returns:
        dict mapping window_id → 0/1 ensemble decision.

    Raises:
        ValueError if the rule is unknown.
    """
    if rule not in VOTING_RULES:
        raise ValueError(
            f"unknown voting rule: {rule!r}. "
            f"Available: {sorted(VOTING_RULES.keys())}"
        )
    fn = VOTING_RULES[rule]
    return {wid: fn(votes) for wid, votes in votes_by_window.items()}


# ────────────────────────────────────────────────────────────────────────
# streaming API
# ────────────────────────────────────────────────────────────────────────


class EnsembleVoter:
    """
    Streaming ensemble voter: accumulates per-detector predictions for the
    current window, then emits a single ensemble decision when `decide()`
    is called.

    Use this when integrating an ensemble into an online pipeline (e.g. L2
    consuming live predictions). One instance per window.

    Example:
        voter = EnsembleVoter(rule="majority", n_detectors=4)
        voter.vote(detector_id=0, prediction=1)   # L1 says anomaly
        voter.vote(detector_id=1, prediction=0)   # Z-score says clean
        voter.vote(detector_id=2, prediction=1)   # SPOT says anomaly
        voter.vote(detector_id=3, prediction=0)   # ADWIN says clean
        decision = voter.decide()                  # 1 (majority: 2/4)
        voter.reset()
    """

    def __init__(self, rule: str = "majority", n_detectors: int | None = None) -> None:
        if rule not in VOTING_RULES and not callable(rule):
            raise ValueError(f"unknown rule: {rule!r}")
        self.rule = rule
        self.n_detectors = n_detectors
        self._votes: dict[int, int] = {}

    def vote(self, detector_id: int, prediction: int) -> None:
        """Register a vote from a single detector for the current window."""
        self._votes[detector_id] = int(bool(prediction))

    def decide(self) -> int:
        """Return the ensemble decision for the current window. 0 or 1."""
        votes = list(self._votes.values())
        if self.n_detectors is not None and len(votes) < self.n_detectors:
            # Some detectors haven't voted; treat missing as 0 (conservative)
            votes = votes + [0] * (self.n_detectors - len(votes))
        if callable(self.rule):
            return int(self.rule(votes))
        return int(VOTING_RULES[self.rule](votes))

    def reset(self) -> None:
        """Clear votes for the next window."""
        self._votes.clear()


__all__ = [
    "VOTING_RULES",
    "VotingRule",
    "ensemble_predictions",
    "EnsembleVoter",
    "make_threshold_rule",
]
