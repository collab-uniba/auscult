"""Tests of the localization metrics.

The main bench is a dozen windows built by hand, with the numbers computed on paper before writing the code: if a metric changes, the assert says which.

The rest of the tests cover two points. The first is the substring trap, i.e. the /pb27_node case, where a comparison by inclusion matches the wrong node and here must instead fail and be counted. The second are the degenerate cases of abstention: a system that always stays silent must not come out perfect.
"""

from __future__ import annotations

import pytest

from ros2_anomaly.evaluation.localization import (OUTCOME_ABSTENTION, OUTCOME_CULPRIT_ABSENT, OUTCOME_CORRECT, OUTCOME_FALSE, OUTCOME_FALSE_UNVERIFIABLE, OUTCOME_CLEAN_WINDOW, OUTCOME_MISSED, OUTCOME_NOT_DETECTED, LocalizationCase, culprit_margin, localization_metrics, nodes_matched_by_substring, pessimistic_rank, substring_suspects)

MG = "/move_group"
AMCL = "/amcl"
CTRL = "/controller"


def built_bench() -> list[LocalizationCase]:
    """Ten windows with the outcome known in advance.

    Three right attributions, two wrong names with the culprit in the list, one abstention on an all-tied ranking, one missed attribution, one culprit outside the list matched only by substring, one clean window with a name and one missed detection.
    """
    return [
        # f1, f2: culprit alone on top and named. Margin 0.6/0.8 = 0.75.
        LocalizationCase("f1", MG, MG, scores={MG: 0.9, AMCL: 0.3, CTRL: 0.1}),
        LocalizationCase("f2", MG, MG, scores={MG: 0.9, AMCL: 0.3, CTRL: 0.1}),
        # f3: names an innocent with the culprit in the list. Rank 2, margin -0.3/0.6 = -0.5.
        LocalizationCase("f3", MG, AMCL, scores={AMCL: 0.8, MG: 0.5, CTRL: 0.2}),
        # f4: all-tied ranking, the peer channel abstains. Pessimistic rank 3.
        LocalizationCase(
            "f4", MG, None, abstained=True, scores={MG: 0.4, AMCL: 0.4, CTRL: 0.4}
        ),
        # f5: commits, sees the fault and names nobody. Rank 1, margin 0.1/0.6.
        LocalizationCase("f5", MG, None, scores={MG: 0.7, AMCL: 0.6, CTRL: 0.1}),
        # f6: the trap. The declared culprit is the process name "pb27", which by
        # substring matches two different nodes; by exact equality it matches none,
        # and that is the right behaviour.
        LocalizationCase(
            "f6",
            "pb27",
            "/pb27_node",
            scores={"/pb27_node": 0.9, "/pb27_publisher_node": 0.4, AMCL: 0.1},
        ),
        # f7: clean window with a name. False positive of the detector, out of the nine.
        LocalizationCase("f7", None, AMCL, scores={AMCL: 0.7, CTRL: 0.2}),
        # f8: the detector did not raise the alarm, there is nothing to localize.
        LocalizationCase("f8", MG, None, detected=False),
        # f9: wrong name with the culprit last. Rank 3, margin -0.7/0.7 = -1.0.
        LocalizationCase("f9", MG, CTRL, scores={MG: 0.2, AMCL: 0.5, CTRL: 0.9}),
        # f10: right name even though the ranking puts it second. Negative margin.
        LocalizationCase("f10", MG, MG, scores={MG: 0.6, AMCL: 0.9, CTRL: 0.55}),
    ]


class TestBuiltBench:
    """All the numbers below are computed by hand on the ten-window bench."""

    def test_one_outcome_per_case(self):
        r = localization_metrics(built_bench())
        assert r.outcomes == [
            OUTCOME_CORRECT,
            OUTCOME_CORRECT,
            OUTCOME_FALSE,
            OUTCOME_ABSTENTION,
            OUTCOME_MISSED,
            OUTCOME_CULPRIT_ABSENT,
            OUTCOME_CLEAN_WINDOW,
            OUTCOME_NOT_DETECTED,
            OUTCOME_FALSE,
            OUTCOME_CORRECT,
        ]

    def test_denominators(self):
        r = localization_metrics(built_bench())
        assert r.n_cases == 10
        # Ten minus the clean window and the missed detection.
        assert r.n_evaluable == 8
        assert (r.n_correct, r.n_false, r.n_missed, r.n_abstentions) == (3, 2, 1, 1)
        assert r.n_culprit_absent == 1
        assert r.n_false_unverifiable == 0
        assert r.n_named == 6
        assert r.n_committed == 7
        assert r.n_with_ranking == 8
        # f6 is the only case in which the culprit is not among the candidates.
        assert r.n_culprit_in_list == 7

    def test_the_nine_metrics(self):
        r = localization_metrics(built_bench())
        assert r.attribution_precision == pytest.approx(3 / 6)
        assert r.attribution_recall == pytest.approx(3 / 8)
        assert r.false_attribution_rate == pytest.approx(2 / 7)
        assert r.missed_attribution_rate == pytest.approx(1 / 8)
        assert r.abstention_rate == pytest.approx(1 / 8)
        assert r.conditional_accuracy == pytest.approx(3 / 7)
        # Ranks: f1 1, f2 1, f3 2, f4 3, f5 1, f6 out of the ranking, f9 3, f10 2.
        assert r.accuracy_at_k[1] == pytest.approx(3 / 8)
        assert r.accuracy_at_k[3] == pytest.approx(7 / 8)
        # Normalised margins: 0.75 0.75 -0.5 0.0 0.1667 -1.0 -0.857. Median over 7 = 0.0.
        assert r.median_normalised_margin == pytest.approx(0.0)

    def test_outcomes_partition_the_evaluable_cases(self):
        r = localization_metrics(built_bench())
        total = (
            r.attribution_recall
            + r.missed_attribution_rate
            + r.abstention_rate
            + (r.n_false + r.n_culprit_absent + r.n_false_unverifiable) / r.n_evaluable
        )
        assert total == pytest.approx(1.0)

    def test_diagnostics(self):
        r = localization_metrics(built_bench())
        assert r.n_names_on_clean_windows == 1
        assert r.n_not_detected == 1
        # f4 is the only all-tied ranking: the culprit is at the maximum but rank 3.
        assert r.n_ties_at_top == 1
        # f6 has no margin: the culprit is out of the ranking.
        assert r.n_margin_defined == 7
        assert r.median_raw_margin == pytest.approx(0.0)
        assert r.false_per_node == {AMCL: 1, CTRL: 1, "/pb27_node": 1}

    def test_the_trap_is_counted(self):
        r = localization_metrics(built_bench())
        assert r.n_substring_trap_cases == 1
        window, culprit, suspects = r.substring_trap_examples[0]
        assert (window, culprit) == ("f6", "pb27")
        # Two different names that a substring would have accepted both.
        assert suspects == ["/pb27_node", "/pb27_publisher_node"]


class TestSubstringTrap:
    def test_exact_equality_is_not_a_trap(self):
        assert substring_suspects(MG, [MG, AMCL]) == []

    def test_process_name_matches_two_nodes(self):
        # It is the real case of the repository: the target is a short process_name.
        suspects = substring_suspects(
            "pb27", ["/pb27_node", "/pb27_publisher_node", AMCL]
        )
        assert suspects == ["/pb27_node", "/pb27_publisher_node"]

    def test_matches_in_the_opposite_direction_too(self):
        # The candidate is contained in the culprit: "n in colpevole" in the repo code.
        assert substring_suspects("/move_group_capability", [MG, AMCL]) == [MG]

    def test_ephemeral_suffix(self):
        suspects = substring_suspects("/relay_field", ["/relay_field_18422", AMCL])
        assert suspects == ["/relay_field_18422"]

    def test_no_relation_no_suspect(self):
        assert substring_suspects("/docking_manager", [MG, AMCL]) == []

    def test_the_wrong_name_never_becomes_correct(self):
        # If the module accepted the substring, this case would be "correct".
        case = LocalizationCase(
            "x", "pb27", "/pb27_node", scores={"/pb27_node": 0.9, AMCL: 0.1}
        )
        r = localization_metrics([case])
        assert r.n_correct == 0
        assert r.outcomes == [OUTCOME_CULPRIT_ABSENT]
        assert r.n_substring_trap_cases == 1


class TestPessimisticRank:
    def test_first_alone(self):
        assert pessimistic_rank({MG: 0.9, AMCL: 0.3}, MG) == 1

    def test_second(self):
        assert pessimistic_rank({MG: 0.3, AMCL: 0.9}, MG) == 2

    def test_ties_take_the_worst_position(self):
        # Three nodes at the same score: the ranking has pointed at nobody.
        assert pessimistic_rank({MG: 0.4, AMCL: 0.4, CTRL: 0.4}, MG) == 3

    def test_ties_behind_a_leader(self):
        assert pessimistic_rank({MG: 0.4, AMCL: 0.9, CTRL: 0.4}, MG) == 3

    def test_out_of_the_ranking_is_not_last(self):
        assert pessimistic_rank({AMCL: 0.9, CTRL: 0.4}, MG) is None


class TestMargin:
    def test_clear_gap(self):
        raw, norm = culprit_margin({MG: 0.9, AMCL: 0.3, CTRL: 0.1}, MG)
        assert raw == pytest.approx(0.6)
        assert norm == pytest.approx(0.75)

    def test_negative_gap_when_it_loses(self):
        raw, norm = culprit_margin({MG: 0.2, AMCL: 0.5, CTRL: 0.9}, MG)
        assert raw == pytest.approx(-0.7)
        assert norm == pytest.approx(-1.0)

    def test_all_tied_gives_zero_not_undefined(self):
        raw, norm = culprit_margin({MG: 0.4, AMCL: 0.4}, MG)
        assert (raw, norm) == (0.0, 0.0)

    def test_a_single_candidate_has_no_runner_up(self):
        # The /move_group case under a fine definition of role: no peers.
        assert culprit_margin({MG: 0.9}, MG) == (None, None)

    def test_culprit_out_of_the_ranking(self):
        assert culprit_margin({AMCL: 0.9, CTRL: 0.1}, MG) == (None, None)

    def test_normalisation_is_scale_insensitive(self):
        small = culprit_margin({MG: 0.9, AMCL: 0.3, CTRL: 0.1}, MG)
        large = culprit_margin({MG: 900.0, AMCL: 300.0, CTRL: 100.0}, MG)
        assert small[0] != pytest.approx(large[0])
        assert small[1] == pytest.approx(large[1])


class TestAbstention:
    def test_always_abstaining_does_not_make_perfect(self):
        cases = [
            LocalizationCase(i, MG, None, abstained=True, scores={MG: 0.5, AMCL: 0.5})
            for i in range(4)
        ]
        r = localization_metrics(cases)
        assert r.abstention_rate == 1.0
        # It never committed: the conditional accuracy does not exist, it is not 1.
        assert r.conditional_accuracy is None
        assert r.attribution_precision is None
        assert r.attribution_recall == 0.0

    def test_abstention_on_a_node_without_peers(self):
        # /move_group is alone: the peer channel stays silent, and it is not an attribution error.
        r = localization_metrics(
            [LocalizationCase("w0", MG, None, abstained=True, scores={MG: 0.8})]
        )
        assert r.outcomes == [OUTCOME_ABSTENTION]
        assert r.false_attribution_rate == 0.0
        assert r.missed_attribution_rate == 0.0
        assert r.n_margin_defined == 0

    def test_abstention_and_missed_are_not_confused(self):
        cases = [
            LocalizationCase("a", MG, None, abstained=True, scores={MG: 0.5, AMCL: 0.5}),
            LocalizationCase("b", MG, None, abstained=False, scores={MG: 0.9, AMCL: 0.1}),
        ]
        r = localization_metrics(cases)
        assert r.abstention_rate == pytest.approx(0.5)
        assert r.missed_attribution_rate == pytest.approx(0.5)
        # It committed only once and got it wrong: 0 out of 1.
        assert r.conditional_accuracy == 0.0

    def test_high_coverage_against_low_coverage(self):
        # Two systems with the same right answers and opposite coverage.
        won = [
            LocalizationCase(i, MG, MG, scores={MG: 0.9, AMCL: 0.1}) for i in range(2)
        ]
        wrong = [
            LocalizationCase(i, MG, AMCL, scores={MG: 0.1, AMCL: 0.9}) for i in range(2, 4)
        ]
        silent = [
            LocalizationCase(i, MG, None, abstained=True, scores={MG: 0.5, AMCL: 0.5})
            for i in range(2, 4)
        ]
        rc = localization_metrics(won + wrong)
        rp = localization_metrics(won + silent)
        assert rc.attribution_recall == rp.attribution_recall == pytest.approx(0.5)
        # Same recall, different conditional accuracy: it is the reason for the pair.
        assert rc.conditional_accuracy == pytest.approx(0.5)
        assert rp.conditional_accuracy == pytest.approx(1.0)
        assert rc.abstention_rate == 0.0
        assert rp.abstention_rate == pytest.approx(0.5)


class TestCleanWindowsAndMissedDetections:
    def test_clean_windows_do_not_touch_the_nine(self):
        dirty = LocalizationCase("s", MG, MG, scores={MG: 0.9, AMCL: 0.1})
        clean = [
            LocalizationCase(f"p{i}", None, AMCL, scores={AMCL: 0.9, MG: 0.1})
            for i in range(5)
        ]
        r = localization_metrics([dirty, *clean])
        assert r.n_evaluable == 1
        assert r.attribution_precision == 1.0
        assert r.n_names_on_clean_windows == 5

    def test_not_detected_out_of_the_denominators(self):
        cases = [
            LocalizationCase("a", MG, MG, scores={MG: 0.9, AMCL: 0.1}),
            LocalizationCase("b", MG, None, detected=False),
            LocalizationCase("c", MG, None, detected=False),
        ]
        r = localization_metrics(cases)
        assert r.n_evaluable == 1
        assert r.n_not_detected == 2
        assert r.attribution_recall == 1.0


class TestWithoutRanking:
    def test_wrong_name_without_list_is_not_classified(self):
        r = localization_metrics([LocalizationCase("x", MG, AMCL)])
        assert r.outcomes == [OUTCOME_FALSE_UNVERIFIABLE]
        # Without a list we do not know whether the culprit was observable: the ratio does not exist.
        assert r.false_attribution_rate is None
        assert r.attribution_precision == 0.0
        assert r.false_per_node == {AMCL: 1}
        assert r.accuracy_at_k[1] is None

    def test_declared_list_without_scores(self):
        r = localization_metrics(
            [LocalizationCase("x", MG, AMCL, candidates=[MG, AMCL, CTRL])]
        )
        assert r.outcomes == [OUTCOME_FALSE]
        assert r.false_attribution_rate == 1.0
        # The list is there but the scores are not: accuracy at k and margin stay unmeasured.
        assert r.accuracy_at_k[1] is None
        assert r.median_normalised_margin is None

    def test_list_without_the_culprit(self):
        r = localization_metrics(
            [LocalizationCase("x", MG, AMCL, candidates=[AMCL, CTRL])]
        )
        assert r.outcomes == [OUTCOME_CULPRIT_ABSENT]
        assert r.n_culprit_in_list == 0
        assert r.false_attribution_rate is None


class TestDeclaredRelations:
    def test_precision_and_accuracy_at_1_coincide_on_pure_argmax(self):
        # System that always names the maximum and never abstains: the two coincide.
        grids = [
            {MG: 0.9, AMCL: 0.3, CTRL: 0.1},
            {MG: 0.2, AMCL: 0.8, CTRL: 0.1},
            {MG: 0.7, AMCL: 0.1, CTRL: 0.4},
            {MG: 0.1, AMCL: 0.2, CTRL: 0.9},
        ]
        cases = [
            LocalizationCase(i, MG, max(g, key=lambda n: g[n]), scores=g)
            for i, g in enumerate(grids)
        ]
        r = localization_metrics(cases)
        assert r.attribution_precision == pytest.approx(0.5)
        assert r.accuracy_at_k[1] == pytest.approx(0.5)
        assert r.attribution_precision == r.accuracy_at_k[1]

    def test_they_diverge_as_soon_as_there_is_a_threshold(self):
        # Same ranking, but the system names only above 0.8: twice it stays silent.
        grids = [
            {MG: 0.9, AMCL: 0.3},
            {MG: 0.5, AMCL: 0.1},
            {MG: 0.6, AMCL: 0.2},
            {MG: 0.95, AMCL: 0.1},
        ]
        cases = [
            LocalizationCase(i, MG, MG if g[MG] > 0.8 else None, scores=g)
            for i, g in enumerate(grids)
        ]
        r = localization_metrics(cases)
        # The ranking always puts the culprit on top.
        assert r.accuracy_at_k[1] == 1.0
        # The decision rule brings home half of them.
        assert r.attribution_precision == 1.0
        assert r.attribution_recall == pytest.approx(0.5)
        assert r.missed_attribution_rate == pytest.approx(0.5)

    def test_accuracy_at_3_does_not_fall_below_accuracy_at_1(self):
        r = localization_metrics(built_bench())
        assert r.accuracy_at_k[3] >= r.accuracy_at_k[1]


class TestEdgeCases:
    def test_no_case(self):
        r = localization_metrics([])
        assert r.n_cases == 0 and r.n_evaluable == 0
        assert r.attribution_precision is None
        assert r.attribution_recall is None
        assert r.median_normalised_margin is None
        assert r.accuracy_at_k == {1: None, 3: None}

    def test_custom_k(self):
        r = localization_metrics(built_bench(), k_values=(1, 2, 5))
        assert sorted(r.accuracy_at_k) == [1, 2, 5]
        # Ranks 1 1 2 3 1 None 3 2: at k=2 they are five out of eight.
        assert r.accuracy_at_k[2] == pytest.approx(5 / 8)
        assert r.accuracy_at_k[5] == pytest.approx(7 / 8)

    def test_empty_candidate_list(self):
        r = localization_metrics([LocalizationCase("x", MG, None, scores={})])
        assert r.outcomes == [OUTCOME_MISSED]
        assert r.n_culprit_in_list == 0
        assert r.accuracy_at_k[1] == 0.0


class TestValidations:
    def test_abstained_with_a_name(self):
        with pytest.raises(ValueError, match="do not exist"):
            localization_metrics([LocalizationCase("x", MG, MG, abstained=True)])

    def test_decision_without_detection(self):
        with pytest.raises(ValueError, match="nothing to localize"):
            localization_metrics([LocalizationCase("x", MG, MG, detected=False)])

    def test_names_a_node_it_did_not_evaluate(self):
        with pytest.raises(ValueError, match="is not among the"):
            localization_metrics(
                [LocalizationCase("x", MG, CTRL, scores={MG: 0.9, AMCL: 0.1})]
            )

    def test_nan_score(self):
        with pytest.raises(ValueError, match="NaN"):
            localization_metrics(
                [LocalizationCase("x", MG, MG, scores={MG: float("nan"), AMCL: 0.1})]
            )

    def test_disagreeing_lists(self):
        with pytest.raises(ValueError, match="different lists"):
            localization_metrics(
                [LocalizationCase("x", MG, MG, scores={MG: 0.9}, candidates=[MG, AMCL])]
            )

    def test_agreeing_lists_pass(self):
        r = localization_metrics(
            [LocalizationCase("x", MG, MG, scores={MG: 0.9, AMCL: 0.1}, candidates=[AMCL, MG])]
        )
        assert r.n_correct == 1

    def test_empty_name(self):
        with pytest.raises(ValueError, match="non-empty"):
            localization_metrics([LocalizationCase("x", "", None)])

    def test_non_positive_k(self):
        with pytest.raises(ValueError, match="k must be"):
            localization_metrics(built_bench(), k_values=(0,))


# =====================================================================================
# Adversarial check of 17 October 2026. Every test below comes from a defect measured on
# the module as it was, not from a hypothesis: the comment says what it did before.
# =====================================================================================


class TestNonFiniteScores:
    """The validator rejects NaN but allows infinities, and an infinity generates NaN."""

    def test_infinity_on_top_does_not_produce_a_nan_margin(self):
        # Before: raw=inf over width=inf gave norm=nan, and the median became nan while
        # still declared as a metric.
        assert culprit_margin({MG: float("inf"), AMCL: 0.0}, MG) == (None, None)

    def test_infinity_on_both(self):
        # Before: raw = inf - inf = nan, and the normalised margin came out 0.0, i.e. an
        # invented perfect tie.
        assert culprit_margin({MG: float("inf"), AMCL: float("inf")}, MG) == (None, None)

    def test_infinity_on_the_rival(self):
        assert culprit_margin({MG: 0.0, AMCL: float("inf")}, MG) == (None, None)

    def test_the_median_does_not_become_nan(self):
        r = localization_metrics(
            [LocalizationCase("i1", MG, MG, scores={MG: float("inf"), AMCL: 0.0})]
        )
        assert r.median_normalised_margin is None
        assert r.median_raw_margin is None
        assert r.n_margin_defined == 0
        # The rank with an infinity stays valid: an infinity can be ordered.
        assert r.accuracy_at_k[1] == 1.0

    def test_an_infinity_does_not_erase_the_good_margins(self):
        cases = [
            LocalizationCase("a", MG, MG, scores={MG: 0.9, AMCL: 0.1}),
            LocalizationCase("b", MG, MG, scores={MG: float("inf"), AMCL: 0.1}),
        ]
        r = localization_metrics(cases)
        assert r.n_margin_defined == 1
        assert r.median_normalised_margin == pytest.approx(1.0)


class TestNanInPublicFunctions:
    """The two public functions do not go through the validator, and NaN turned them upside down."""

    def test_rank_with_nan_on_the_culprit_is_not_zero(self):
        # Before: nan is neither greater nor equal to anything, so the rank came out 0,
        # i.e. better than first place, and counted as a hit at every k.
        with pytest.raises(ValueError, match="NaN"):
            pessimistic_rank({MG: float("nan"), AMCL: 0.5}, MG)

    def test_rank_with_nan_on_another_node(self):
        # Before: the nan vanished from the count of the larger ones and the culprit rose to 1.
        with pytest.raises(ValueError, match="NaN"):
            pessimistic_rank({MG: 0.5, AMCL: float("nan")}, MG)

    def test_margin_with_nan_stops(self):
        # Before: it returned (nan, 0.0), i.e. a perfect tie.
        with pytest.raises(ValueError, match="NaN"):
            culprit_margin({MG: float("nan"), AMCL: 0.5}, MG)
        with pytest.raises(ValueError, match="NaN"):
            culprit_margin({MG: 0.5, AMCL: float("nan")}, MG)


class TestTargetThatDoesNotIdentify:
    """The real pb27 case: the repository rule matches two nodes and picks one."""

    REAL = "/pb27_publisher_node"
    DEAD = "/pb27_node"
    TARGET = "pb27"

    def test_the_two_names_are_not_substrings_of_each_other(self):
        # It is the reason the target is needed: the comparison between the two NAMES
        # sees nothing, and the old trap detector stays silent here.
        assert self.REAL not in self.DEAD and self.DEAD not in self.REAL
        assert substring_suspects(self.REAL, [self.DEAD, self.REAL, AMCL]) == []

    def test_the_short_target_matches_two(self):
        matched = nodes_matched_by_substring(
            self.TARGET, [self.DEAD, self.REAL, AMCL]
        )
        assert matched == [self.DEAD, self.REAL]

    def test_the_ambiguous_case_is_counted(self):
        # The idle sibling is first in the ranking, the real node second.
        scores = {self.DEAD: 0.9, self.REAL: 0.4, AMCL: 0.1}
        r = localization_metrics(
            [
                LocalizationCase(
                    "v1", self.REAL, self.DEAD, scores=scores, target=self.TARGET
                )
            ]
        )
        assert r.n_substring_trap_cases == 0
        assert r.n_cases_with_target == 1
        assert r.n_target_not_identifying == 1
        assert r.target_not_identifying_examples == [
            ("v1", self.TARGET, [self.DEAD, self.REAL])
        ]
        # The outcome stays false attribution: the name given is not the culprit's.
        assert r.outcomes == [OUTCOME_FALSE]

    def test_how_much_the_repository_rule_gives_away(self):
        # l1_su_blocchi.py:137 walks the ranking and stops at the first name that contains
        # the target, so between two namesakes it always reports the better position.
        scores = {self.DEAD: 0.9, self.REAL: 0.4, AMCL: 0.1}
        ranking = sorted(scores, key=lambda n: -scores[n])
        repo_pos = next(i + 1 for i, n in enumerate(ranking) if self.TARGET in n)
        assert repo_pos == 1
        assert pessimistic_rank(scores, self.REAL) == 2

    def test_a_target_matching_only_the_culprit_is_not_counted(self):
        r = localization_metrics(
            [
                LocalizationCase(
                    "x", MG, MG, scores={MG: 0.9, AMCL: 0.1}, target="move_group"
                )
            ]
        )
        assert r.n_cases_with_target == 1
        assert r.n_target_not_identifying == 0

    def test_a_target_matching_nothing_is_counted(self):
        # It is the KO of verify_run: "the target does not appear among the nodes".
        r = localization_metrics(
            [
                LocalizationCase(
                    "x", MG, MG, scores={MG: 0.9, AMCL: 0.1}, target="corr_link_sink"
                )
            ]
        )
        assert r.n_target_not_identifying == 1
        assert r.target_not_identifying_examples == [("x", "corr_link_sink", [])]

    def test_without_target_the_diagnostics_stay_at_zero(self):
        r = localization_metrics(built_bench())
        assert r.n_cases_with_target == 0
        assert r.n_target_not_identifying == 0

    def test_empty_target_is_an_error(self):
        with pytest.raises(ValueError, match="target"):
            localization_metrics([LocalizationCase("x", MG, MG, target="")])


class TestKCoveringTheList:
    """With k as large as the list the culprit is in the first k by necessity."""

    def test_anti_perfect_gets_full_accuracy_at_3(self):
        cases = [
            LocalizationCase(i, MG, AMCL, scores={MG: 0.0, AMCL: 1.0, CTRL: 0.5})
            for i in range(8)
        ]
        r = localization_metrics(cases)
        # The culprit is ALWAYS last, and the accuracy at 3 is one.
        assert r.accuracy_at_k[1] == 0.0
        assert r.accuracy_at_k[3] == 1.0
        # The new count says that number was not earned.
        assert r.n_k_covers_list == {1: 0, 3: 8}

    def test_on_the_author_bench_accuracy_at_3_is_another_denominator(self):
        r = localization_metrics(built_bench())
        # All the windows with a ranking have three candidates or fewer.
        assert r.n_k_covers_list[3] == r.n_with_ranking == 8
        # Indeed the accuracy at 3 equals the ratio between observable culprits and
        # ranked windows: it does not measure the ranking, it measures the coverage.
        assert r.accuracy_at_k[3] == pytest.approx(r.n_culprit_in_list / r.n_with_ranking)

    def test_long_lists_are_not_flagged(self):
        scores = {f"/n{i}": float(i) for i in range(10)}
        scores[MG] = 0.5
        r = localization_metrics([LocalizationCase("x", MG, None, scores=scores)])
        assert r.n_k_covers_list == {1: 0, 3: 0}


def _random_bench(n_windows: int, n_nodes: int, seed: int, constant: bool):
    """Windows with random scores and culprit always /move_group, as in the campaign."""
    import random

    rng = random.Random(seed)
    nodes = [f"/node_{i:02d}" for i in range(n_nodes - 1)] + [MG]
    cases = []
    for w in range(n_windows):
        p = {node: rng.random() for node in nodes}
        name = MG if constant else max(p, key=lambda k: p[k])
        cases.append(LocalizationCase(w, MG, name, scores=p))
    return cases


class TestAgainstChance:
    """A yardstick that rewards chance is broken. Here we check this one does not."""

    def test_random_system_stays_at_chance_level(self):
        # 2000 windows, 20 candidates: chance is 1/20 = 0.05 on all three.
        r = localization_metrics(_random_bench(2000, 20, 20261017, constant=False))
        assert 0.03 < r.attribution_precision < 0.07
        assert 0.03 < r.attribution_recall < 0.07
        assert 0.03 < r.accuracy_at_k[1] < 0.07
        # With three names out of twenty chance is 3/20 = 0.15.
        assert 0.12 < r.accuracy_at_k[3] < 0.18

    def test_constant_namer_breaks_the_bank_on_the_first_six(self):
        # The target of the campaign is /move_group in 44 runs out of 44: whoever always
        # says that name gets the maximum on six metrics without localizing anything.
        r = localization_metrics(_random_bench(2000, 20, 20261017, constant=True))
        assert r.attribution_precision == 1.0
        assert r.attribution_recall == 1.0
        assert r.false_attribution_rate == 0.0
        assert r.missed_attribution_rate == 0.0
        assert r.abstention_rate == 0.0
        assert r.conditional_accuracy == 1.0
        # Only the ranking unmasks it, and it does so at chance level.
        assert 0.03 < r.accuracy_at_k[1] < 0.07
        # The median margin is negative: the culprit is usually not even on top.
        assert r.median_normalised_margin < 0.0


class TestMarginBlindToNoise:
    """Characterisation of a declared hole, not of a wanted property."""

    def test_normalised_is_one_on_three_equal_scores(self):
        # The three values are the same number mathematically, different in floating
        # point by 5.55e-17. The normalised margin cannot notice: it divides the noise by
        # itself. If one day someone declares a floor on the width, this test must fail
        # and be rewritten.
        p = {MG: 0.1 + 0.2, AMCL: 0.3, CTRL: 0.15 + 0.15}
        r = localization_metrics(
            [LocalizationCase(i, MG, MG, scores=p) for i in range(10)]
        )
        assert r.accuracy_at_k[1] == 1.0
        assert r.median_normalised_margin == pytest.approx(1.0)
        # The two numbers that unmask it.
        assert r.median_raw_margin < 1e-15
        assert r.median_ranking_width < 1e-15

    def test_width_tells_the_real_win_apart(self):
        real = localization_metrics(
            [LocalizationCase("a", MG, MG, scores={MG: 0.9, AMCL: 0.1})]
        )
        assert real.median_normalised_margin == pytest.approx(1.0)
        assert real.median_ranking_width == pytest.approx(0.8)

    def test_width_is_on_the_same_windows_as_the_margin(self):
        r = localization_metrics(built_bench())
        assert r.n_margin_defined == 7
        # The seven widths are 0.8 0.8 0.6 0.0 0.6 0.7 0.35: the median is 0.6.
        assert r.median_ranking_width == pytest.approx(0.6)
