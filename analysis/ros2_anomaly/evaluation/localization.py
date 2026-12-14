"""Localization metrics: saying there is an anomaly is not enough, one must say WHICH NODE.

The metrics already in the repository all answer another question. PA-F1, range-F1 and VUS-PR say which WINDOWS were flagged, ``detection_latency`` says how long it took, ``lead_time`` says how much earlier than another detector. None looks at the node name. A detector that raises the alarm on the right window pointing at the wrong node gets full marks on all five, and for an operator who has to go and look at a process that mark is a lie.

WHY ABSTENTION IS AMONG THE METRICS AND NOT AMONG THE DEFECTS
The peer channel compares a node with its peers, and on a node without peers it has nothing to say. The case is not marginal: /move_group, which is the target of all the injections of the campaign, is ALONE under every fine definition of role. A channel that stays silent there behaves correctly, and counting that silence as an attribution error would punish it for honesty. But always staying silent is a trivial way of never being wrong: this is why the abstention rate and the conditional accuracy are read ONLY as a pair, like coverage and selective accuracy. Either one alone means nothing.

WHY THE CULPRIT IS AN EXPLICIT PARAMETER
A culprit identified by SUBSTRING of the name (``target in n``, ``startswith(n + "::")``, ``str.contains(tgt)``) falls into the trap known as /pb27_node, where a name matched by substring points to an idle sibling process and produces fake zeros. Here the comparison between names is ALWAYS by exact equality, never by inclusion, and the culprit is declared by the caller. On top of that the module LOOKS for the trap, and looks for it in two forms, because one is not enough. The first: exact equality fails but a substring would have matched something, and the case ends up in ``n_substring_trap_cases``. The second needs the ``target`` field, i.e. the ``process_name`` that a substring rule actually compares, and counts in ``n_target_not_identifying`` the windows where that rule does not match exactly the culprit. Without the second the real pb27 case stays invisible: /pb27_node and /pb27_publisher_node are not substrings of each other, they are matched together by the short string "pb27" and a substring rule picks one.

THE NINE DECLARED METRICS, and why each is needed
 1. attribution_precision       when the system names someone, how often it is the right one.
 2. attribution_recall          over all the faults seen, how often the culprit is named.
 3. false_attribution_rate      how often it accuses an innocent WHILE ABLE to see the culprit.
 4. missed_attribution_rate     how often it sees the fault, commits, and names nobody.
 5. abstention_rate             how often it opts out: it is the moral denominator of 6.
 6. conditional_accuracy        how good it is when it commits, i.e. the price of abstention.
 7. accuracy_at_1               does the ranking alone put the culprit on top?
 8. accuracy_at_3               and if not on top, at least in a top three to look at by hand?
 9. median_normalised_margin    by how much the culprit leads the runner-up: a first place
                                won by a thousandth does not survive a change of reference.

Nine are enough and none is superfluous, but three relations must be stated so they are not misread. The first: on a system that always names the argmax and never abstains, 1 and 7 coincide by construction; they diverge as soon as a threshold or an abstention appears, and it is exactly that divergence that measures the decision rule instead of the ranking. The second: 1 and 3 are not complements of each other because they have different denominators, 1 over all the cases with a name and 3 only over the cases in which the culprit was among the candidates. The difference between the two denominators isolates the cases in which the culprit was not even observable, which are a coverage defect of the instrumentation and not an attribution error. The third: 2, 4 and 5 plus the two forms of wrong name sum to one, because the outcomes are a partition of the evaluable cases. If they do not, there is a defect here.

The attribution F1 is NOT in the list: it is a function of 1 and 2 and adds no new fact. In the same way coverage is not the tenth metric, it is 1 minus 5.

WHAT IS LEFT OUT ON PURPOSE
Clean windows do not enter any of the nine. A name made on a window without a fault is a false positive of the detector, and the repository already measures it elsewhere: letting it in here would make the attribution precision a function of the false-alarm rate, i.e. two phenomena in one number. It is counted separately, in ``n_names_on_clean_windows``.

WHAT THE NINE CANNOT SEE, measured
Three ways to get a high mark without localizing anything. They must be read before quoting a number from here, because none of the three is visible by looking at the nine alone.
 a. The constant namer. On 2000 windows with 20 candidates and random scores, a system that always says /move_group gets precision 1.0000, recall 1.0000, false attribution 0.0000 and conditional accuracy 1.0000, while its accuracy at 1 is 0.0465, i.e. chance. The first six metrics do not tell a localizer apart from a constant when the culprit is almost always the same node, and in the campaign the target is /move_group in 44 runs out of 44. A detector is always compared with the random system, which on the same data gets 0.0475 on all of the first three.
 b. Accuracy at k on short lists. With k greater than or equal to the number of candidates the culprit is in the first k by necessity: a system that ALWAYS puts it last out of three candidates gets accuracy at 3 equal to 1.0000. The count ``n_k_covers_list`` says on how many windows it happened, and until it is zero the accuracy at that k is not a measure of the ranking.
 c. The normalised margin does not see floating-point noise. It is blind to scale by choice, so on three nodes all worth 0.3 but computed in different ways, where the only difference is 5.55e-17, the median normalised margin is 1.0 and the accuracy at 1 is 1.0000. The number that unmasks the case is ``median_ranking_width`` read together with ``median_raw_margin``. There is no threshold here because choosing one at the desk would be worse than the defect, but a margin close to 1 with a width close to zero is not a win.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Mapping, Optional, Sequence

import numpy as np

# The two values of k declared. k=1 because it is the promise the paper
# really makes, i.e. pointing at THE node; k=3 because three names are still a list an
# operator looks at by hand in a minute, while at k=5 the top three becomes a roster and
# the accuracy rises for the wrong reason.
DECLARED_K: tuple[int, ...] = (1, 3)

# Outcome labels. The first six partition the evaluable cases, one per case.
OUTCOME_CORRECT = "correct"
OUTCOME_FALSE = "false_attribution"
OUTCOME_FALSE_UNVERIFIABLE = "false_unverifiable"
OUTCOME_MISSED = "missed_attribution"
OUTCOME_ABSTENTION = "abstention"
OUTCOME_CULPRIT_ABSENT = "culprit_absent"
# Outcomes of the cases that are NOT evaluable for localization.
OUTCOME_NOT_DETECTED = "not_detected"
OUTCOME_CLEAN_WINDOW = "clean_window"


@dataclass(frozen=True)
class LocalizationCase:
    """A localization decision on one window.

    The unit is the window, not the dataset row: the row is a (window, node) pair, and the nodes of the same window are the candidates to choose from.

    Attributes:
        window: window identifier. It only serves to find the case again, it does not enter any count.
        culprit: EXACT name of the declared culprit node, as it appears in ``node_name``. None when the window is clean and a culprit does not exist.
        named: EXACT name of the node named by the system. None when it named nobody, whether by abstention or by missed attribution.
        abstained: True only when the system opted out by a declared rule, for example a node without peers on the peer channel. Silence without a rule is a missed attribution, not an abstention, and the two must not be confused because one is correct behaviour and the other is a hole.
        detected: True if the detector raised the alarm on this window. When False the case is a missed detection, which is a problem of another metric, and stays out of all the denominators here.
        scores: score per candidate node, higher means more suspect. None when the system produces no ranking: in that case metrics 7, 8 and 9 are not defined on this case and it does not enter their denominators.
        candidates: list of the nodes in play in the window, for systems that have a list but no scores. With ``scores`` present the list is its keys and this field only serves to declare it twice, which is checked. With neither scores nor candidates the observability of the culprit is unknown, and the module refuses to invent it.
        target: the ``process_name`` of the run, i.e. the string that a substring rule compares by inclusion. It is used ONLY for the diagnostics of the trap: it does not enter any of the nine metrics, which keep running on the exact equality of the culprit. It is needed because the target is not the name of a node, so without declaring it the substring trap cannot be measured.
    """

    window: object
    culprit: Optional[str]
    named: Optional[str] = None
    abstained: bool = False
    detected: bool = True
    scores: Optional[Mapping[str, float]] = None
    candidates: Optional[Sequence[str]] = None
    target: Optional[str] = None


@dataclass(frozen=True)
class LocalizationResult:
    """The nine metrics plus the counts that allow redoing them by hand.

    Every metric is None when its denominator is zero. It is not 0.0: zero would mean measured and failed, None means not measured, and they are two different things.
    """

    # --- the nine declared metrics ---
    attribution_precision: Optional[float]
    attribution_recall: Optional[float]
    false_attribution_rate: Optional[float]
    missed_attribution_rate: Optional[float]
    abstention_rate: Optional[float]
    conditional_accuracy: Optional[float]
    accuracy_at_k: dict[int, Optional[float]]
    median_normalised_margin: Optional[float]

    # --- denominators and partition of the outcomes, to redo the counts by hand ---
    n_cases: int
    n_evaluable: int
    n_correct: int
    n_false: int
    n_false_unverifiable: int
    n_missed: int
    n_abstentions: int
    n_culprit_absent: int
    n_named: int
    n_committed: int
    n_with_ranking: int
    n_known_list: int
    n_culprit_in_list: int

    # --- diagnostics, not metrics ---
    median_raw_margin: Optional[float]
    n_margin_defined: int
    n_ties_at_top: int
    n_names_on_clean_windows: int
    n_not_detected: int
    n_substring_trap_cases: int
    substring_trap_examples: list[tuple[object, str, list[str]]]
    # Second form of the trap, added. It is counted only on the cases
    # that declare a target: how many times the repository rule does NOT identify the
    # culprit exactly, because it matches zero nodes, a wrong one, or more than one.
    n_target_not_identifying: int
    target_not_identifying_examples: list[tuple[object, str, list[str]]]
    n_cases_with_target: int
    # How many windows, for each k, had at most k candidates. There the culprit is in the
    # first k because there is nowhere else to be, and the accuracy at k does not measure
    # the ranking. Without this number an accuracy at 3 on three-node lists reads as a
    # result.
    n_k_covers_list: dict[int, int]
    # Median width of the rankings, on the same windows as the margin. The normalised
    # margin is blind to scale by choice, so on three scores that differ by 5e-17 it is
    # worth 1.0 as on a real win. This number is the only way to notice it without
    # choosing a threshold.
    median_ranking_width: Optional[float]
    false_per_node: dict[str, int]
    outcomes: list[str] = field(default_factory=list)


def _valid_name(name: object, field_name: str) -> None:
    """A node name is a non-empty string. Anything else is a caller error."""
    if not isinstance(name, str) or name == "":
        raise ValueError(f"{field_name} must be a non-empty node name, got {name!r}")


def _validate_scores(scores: Mapping[str, float], window: object) -> dict[str, float]:
    """Convert the scores to float and reject NaN.

    A NaN in a ranking is not a low score: every comparison with it is false, so it vanishes from the ranking without a trace. Better to stop.
    """
    clean: dict[str, float] = {}
    for node, value in scores.items():
        _valid_name(node, f"candidate in window {window!r}")
        v = float(value)
        if math.isnan(v):
            raise ValueError(
                f"NaN score for node {node!r} in window {window!r}: "
                "a NaN cannot be ordered and would silently vanish from the ranking"
            )
        clean[node] = v
    return clean


def _validate_case(
    case: LocalizationCase,
) -> tuple[Optional[dict[str, float]], Optional[set[str]]]:
    """Check the impossible combinations.

    Return the cleaned scores and the set of candidates, None when it is not known.
    """
    if case.culprit is not None:
        _valid_name(case.culprit, "culprit")
    if case.named is not None:
        _valid_name(case.named, "named")
    if case.target is not None:
        _valid_name(case.target, "target")

    if case.abstained and case.named is not None:
        raise ValueError(
            f"window {case.window!r}: abstained=True with named={case.named!r}. "
            "Abstaining means naming nobody, the two together do not exist"
        )
    if not case.detected and (case.named is not None or case.abstained):
        raise ValueError(
            f"window {case.window!r}: detected=False but there is a localization "
            "decision. If the detector did not raise the alarm there is nothing to "
            "localize"
        )

    scores = None
    if case.scores is not None:
        scores = _validate_scores(case.scores, case.window)

    listed: Optional[set[str]] = None
    if case.candidates is not None:
        for node in case.candidates:
            _valid_name(node, f"candidate in window {case.window!r}")
        listed = set(case.candidates)
    if scores is not None:
        if listed is not None and listed != set(scores):
            raise ValueError(
                f"window {case.window!r}: candidates and scores declare different "
                "lists. We do not guess which of the two is the right one"
            )
        listed = set(scores)

    if listed is not None and case.named is not None and case.named not in listed:
        raise ValueError(
            f"window {case.window!r}: named={case.named!r} is not among the "
            f"{len(listed)} candidates. A system that names a node it did not evaluate "
            "is mixing two sources, and here we do not guess which"
        )
    return scores, listed


def substring_suspects(culprit: str, candidates: Sequence[str]) -> list[str]:
    """The names a substring comparison would have matched, and which do not count here.

    Return the empty list when the culprit is among the candidates by exact equality. Otherwise return the candidates linked to the culprit by an inclusion in either direction: they are exactly the names that ``target in n`` or ``str.contains`` would accept.

    WARNING, fixed: the empty list does NOT mean there is nothing to get wrong there, and this function is not enough to cover the trap. The repository comparison does not start from the node name, it starts from the ``process_name`` of the target, which is a short string different from both names in play. In the real pb27 case /pb27_publisher_node, which is the node, coexists with /pb27_node, which points to an idle sibling process: neither is a substring of the other, so they are not visible from here. They are matched by the string "pb27", and it is ``nodes_matched_by_substring`` that measures it, starting from the target declared in the case.
    """
    _valid_name(culprit, "culprit")
    if culprit in set(candidates):
        return []
    return sorted({n for n in candidates if culprit in n or n in culprit})


def nodes_matched_by_substring(target: str, candidates: Sequence[str]) -> list[str]:
    """The nodes a substring rule, ``target in n``, would take in this window.

    The target is the ``process_name`` of the run, i.e. the string the four places of the repository compare by inclusion. The rule identifies the culprit only when this list contains exactly it. In the other cases the repository does not tell the truth and does not notice:
      zero names, and the run is discarded as not attributed;
      a single but wrong name, and the load is attributed to another process;
      two or more names, and then one is picked. Taking the first element of a set gives a name that changes with the hash order; walking the ranking and stopping at the first match always reports, between two namesakes, the better of the two positions.

    Measured on the pb27 case, with the idle sibling first in the ranking and the real node second: the first-match rule reports position 1 where the true position is 2.
    """
    _valid_name(target, "target")
    return sorted({n for n in candidates if target in n})


def pessimistic_rank(scores: Mapping[str, float], node: str) -> Optional[int]:
    """Position of the node in the ranking, counting all ties against it.

    On equal score the culprit takes the WORST position it can occupy. The reason is that a ranking that puts six nodes at the same value has pointed at nobody, and breaking ties in favour of the culprit would give away an accuracy at 1 that no operator would ever see in front of six equal names. A unique first place stays 1.

    Return None when the node has no score: it is not last, it is out of the ranking.

    It rejects NaN as the internal validator does, and for the same reason. Here however the function is public and NaN is not only inconvenient, it is poisonous: ``nan > x`` and ``nan == x`` are both false, so a NaN on the culprit gave rank ZERO, i.e. better than first place, and a NaN on another node made it vanish from the count of the larger ones, giving the culprit a position it does not have. Measured. Infinities stay allowed: an infinity can be ordered, and the rank stays the right one.
    """
    if node not in scores:
        return None
    values = [float(v) for v in scores.values()]
    if any(math.isnan(v) for v in values):
        raise ValueError(
            f"NaN score in the ranking passed to pessimistic_rank for {node!r}: "
            "a NaN cannot be compared, and the rank that comes out is invented"
        )
    own = float(scores[node])
    greater = sum(1 for v in values if v > own)
    ties = sum(1 for v in values if v == own)
    return greater + ties


def culprit_margin(
    scores: Mapping[str, float], culprit: str
) -> tuple[Optional[float], Optional[float]]:
    """Gap between the culprit and the runner-up, raw and normalised.

    The raw one is the score of the culprit minus the maximum of the others: positive when the culprit is really alone on top, zero when it ties, negative when it loses.

    The normalised one divides by the width of the ranking, i.e. maximum minus minimum of the scores of that window, and falls in [-1, 1]. It is needed because the raw scores of the levels are not on the same scale, and a gap of 0.4 means nothing until one knows whether the ranking goes from 0 to 0.5 or from 0 to 500.

    Return (None, None) when the margin does not exist: fewer than two candidates, because without a runner-up there is no gap, or culprit out of the ranking. With all scores equal the width is zero and the normalised margin is 0.0, which is the right value: total tie, zero gap, not an undefined case.

    Return (None, None) also when the computation ends on an infinity or a NaN. It happens with an infinite score, which the validator allows because it can be ordered: there however the gap is ``inf - 0`` over a width ``inf``, i.e. NaN, and the NaN went straight into the median, turning it into NaN without a message. Measured. An infinite score comes from a division by a zero standard deviation, and in this repository constant columns really exist.
    """
    if culprit not in scores or len(scores) < 2:
        return None, None
    values = [float(v) for v in scores.values()]
    if any(math.isnan(v) for v in values):
        raise ValueError(
            f"NaN score in the ranking passed to culprit_margin for {culprit!r}: "
            "the gap that comes out is not a number"
        )
    own = float(scores[culprit])
    others = [float(v) for n, v in scores.items() if n != culprit]
    raw = own - max(others)
    width = max(values) - min(values)
    normalised = raw / width if width > 0 else 0.0
    if not math.isfinite(raw) or not math.isfinite(normalised):
        return None, None
    return raw, normalised


def _ratio(numerator: int, denominator: int) -> Optional[float]:
    """None when the denominator is zero: not measured is not zero."""
    return (numerator / denominator) if denominator > 0 else None


def localization_metrics(
    cases: Sequence[LocalizationCase],
    k_values: Sequence[int] = DECLARED_K,
) -> LocalizationResult:
    """The nine localization metrics over a sequence of decisions.

    Args:
        cases: one decision per window. The culprit must be declared inside each case, it is NEVER deduced from the name of a node.
        k_values: the k for the accuracy at k. The declared value is (1, 3).

    Returns:
        LocalizationResult. Every metric is None if its denominator is zero.

    Raises:
        ValueError: on impossible combinations (abstention with a name, decision without detection, named node outside the candidates, disagreeing lists, NaN score) and on non-positive k. They are all conditions a correct caller does not produce, and letting them through would make them end up inside a mean.
    """
    sorted_k = sorted({int(k) for k in k_values})
    for k in sorted_k:
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")

    outcomes: list[str] = []
    n_correct = n_false = n_false_nv = n_missed = n_abstentions = n_absent = 0
    n_with_ranking = n_known_list = n_culprit_in_list = 0
    n_names_on_clean = n_not_detected = n_ties_at_top = n_with_target = 0
    hits_at_k: Counter[int] = Counter()
    k_covers: Counter[int] = Counter()
    raw_margins: list[float] = []
    norm_margins: list[float] = []
    widths: list[float] = []
    false_per_node: Counter[str] = Counter()
    traps: list[tuple[object, str, list[str]]] = []
    not_identified: list[tuple[object, str, list[str]]] = []

    for case in cases:
        scores, listed = _validate_case(case)

        if not case.detected:
            n_not_detected += 1
            outcomes.append(OUTCOME_NOT_DETECTED)
            continue
        if case.culprit is None:
            # Clean window: out of the nine by choice, see the module docstring.
            if case.named is not None:
                n_names_on_clean += 1
            outcomes.append(OUTCOME_CLEAN_WINDOW)
            continue

        culprit = case.culprit
        if scores is not None:
            n_with_ranking += 1
        if listed is not None:
            n_known_list += 1
            culprit_in_list = culprit in listed
            if case.target is not None:
                # The repository rule is right only if it matches exactly the culprit.
                n_with_target += 1
                matched = nodes_matched_by_substring(case.target, sorted(listed))
                if matched != [culprit]:
                    not_identified.append((case.window, case.target, matched))
            if culprit_in_list:
                n_culprit_in_list += 1
            else:
                # Exact equality failed: would a substring have matched?
                suspects = substring_suspects(culprit, sorted(listed))
                if suspects:
                    traps.append((case.window, culprit, suspects))
        else:
            culprit_in_list = None

        # Outcome, a single one per case. Names are compared by exact equality.
        if case.abstained:
            n_abstentions += 1
            outcomes.append(OUTCOME_ABSTENTION)
        elif case.named is None:
            n_missed += 1
            outcomes.append(OUTCOME_MISSED)
        elif case.named == culprit:
            n_correct += 1
            outcomes.append(OUTCOME_CORRECT)
        elif culprit_in_list is True:
            n_false += 1
            false_per_node[case.named] += 1
            outcomes.append(OUTCOME_FALSE)
        elif culprit_in_list is False:
            n_absent += 1
            false_per_node[case.named] += 1
            outcomes.append(OUTCOME_CULPRIT_ABSENT)
        else:
            # Wrong name without a declared list: we do not know whether the culprit
            # was observable, so we do not know whether this is an attribution error
            # or a coverage hole. It stays out of ratio 3 instead of ending up on the
            # comfortable side, and the name still enters the false alarms per node.
            n_false_nv += 1
            false_per_node[case.named] += 1
            outcomes.append(OUTCOME_FALSE_UNVERIFIABLE)

        # Ranking: accuracy at k and margin. Independent of the decision rule.
        if scores is not None:
            rank = pessimistic_rank(scores, culprit)
            for k in sorted_k:
                if rank is not None and rank <= k:
                    hits_at_k[k] += 1
                if scores and k >= len(scores):
                    k_covers[k] += 1
            if rank is not None and rank > 1:
                top = max(float(v) for v in scores.values())
                if float(scores[culprit]) == top:
                    n_ties_at_top += 1
            raw, norm = culprit_margin(scores, culprit)
            if raw is not None and norm is not None:
                raw_margins.append(raw)
                norm_margins.append(norm)
                values = [float(v) for v in scores.values()]
                widths.append(max(values) - min(values))

    n_evaluable = n_correct + n_false + n_false_nv + n_missed + n_abstentions + n_absent
    n_named = n_correct + n_false + n_false_nv + n_absent
    n_committed = n_evaluable - n_abstentions

    return LocalizationResult(
        attribution_precision=_ratio(n_correct, n_named),
        attribution_recall=_ratio(n_correct, n_evaluable),
        false_attribution_rate=_ratio(n_false, n_culprit_in_list),
        missed_attribution_rate=_ratio(n_missed, n_evaluable),
        abstention_rate=_ratio(n_abstentions, n_evaluable),
        conditional_accuracy=_ratio(n_correct, n_committed),
        accuracy_at_k={k: _ratio(hits_at_k[k], n_with_ranking) for k in sorted_k},
        median_normalised_margin=float(np.median(norm_margins)) if norm_margins else None,
        n_cases=len(cases),
        n_evaluable=n_evaluable,
        n_correct=n_correct,
        n_false=n_false,
        n_false_unverifiable=n_false_nv,
        n_missed=n_missed,
        n_abstentions=n_abstentions,
        n_culprit_absent=n_absent,
        n_named=n_named,
        n_committed=n_committed,
        n_with_ranking=n_with_ranking,
        n_known_list=n_known_list,
        n_culprit_in_list=n_culprit_in_list,
        median_raw_margin=float(np.median(raw_margins)) if raw_margins else None,
        n_margin_defined=len(norm_margins),
        n_ties_at_top=n_ties_at_top,
        n_names_on_clean_windows=n_names_on_clean,
        n_not_detected=n_not_detected,
        n_substring_trap_cases=len(traps),
        substring_trap_examples=traps,
        n_target_not_identifying=len(not_identified),
        target_not_identifying_examples=not_identified,
        n_cases_with_target=n_with_target,
        n_k_covers_list={k: k_covers[k] for k in sorted_k},
        median_ranking_width=float(np.median(widths)) if widths else None,
        false_per_node=dict(false_per_node),
        outcomes=outcomes,
    )
