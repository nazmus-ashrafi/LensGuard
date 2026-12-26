"""Per-candidate ranking — where a wrong answer is confident rather than loud.

Every test here targets a way of producing a number that is arithmetically true and
substantively misleading: ranking inside the noise band, scoring a candidate on a subset
of the corpus, or calling something better than chance when its interval straddles zero.
"""

from __future__ import annotations

import math

import pytest

from lensguard.core import leaderboard


def rows(spec: list[tuple[str, str, dict[str, float]]]) -> list[dict]:
    """`[(sample_id, verdict, {candidate: score})]` → derivation-shaped rows."""
    return [
        {"sample_id": sid, "verdict": verdict, **{f"{c}_score": v for c, v in scores.items()}}
        for sid, verdict, scores in spec
    ]


def separable(candidate: str = "good", n: int = 20) -> list[dict]:
    """A candidate that genuinely separates: accepts high, rejects low."""
    spec = [(f"a{i}", "ACCEPT", {candidate: 0.9}) for i in range(n)]
    spec += [(f"r{i}", "REJECT", {candidate: 0.1}) for i in range(n)]
    return rows(spec)


class TestMeasure:
    def test_a_perfect_separator_scores_one(self):
        p = leaderboard.measure(separable(), "good", 0.5)
        assert p.sensitivity == 1.0
        assert p.specificity == 1.0
        assert p.youden_j == 1.0

    def test_a_useless_candidate_scores_about_zero(self):
        # Identical scores for both classes: no threshold can separate them.
        data = rows(
            [(f"a{i}", "ACCEPT", {"noise": 0.5}) for i in range(10)]
            + [(f"r{i}", "REJECT", {"noise": 0.5}) for i in range(10)]
        )
        p = leaderboard.measure(data, "noise", 0.4)
        assert p.youden_j == 0.0

    def test_the_boundary_is_inclusive_matching_the_gate(self):
        data = rows([("a", "ACCEPT", {"m": 0.5}), ("r", "REJECT", {"m": 0.4})])
        p = leaderboard.measure(data, "m", 0.5)
        assert p.sensitivity == 1.0, "a score exactly at the threshold must pass"

    def test_unscored_rows_are_excluded_not_counted_as_failures(self):
        data = rows([("a1", "ACCEPT", {"m": 0.9}), ("a2", "ACCEPT", {})])
        p = leaderboard.measure(data, "m", 0.5)
        assert p.n == 1 and p.accepts == 1, (
            "counting an unscored sample as a miss would penalise a candidate for data "
            "it was never given"
        )

    def test_beats_chance_requires_the_whole_interval_above_zero(self):
        # Three accepts and three rejects with one miss: J = 0.67, but n is tiny, so the
        # interval reaches below zero.
        tiny = rows(
            [("a1", "ACCEPT", {"m": 0.9}), ("a2", "ACCEPT", {"m": 0.9}),
             ("a3", "ACCEPT", {"m": 0.1}),
             ("r1", "REJECT", {"m": 0.1}), ("r2", "REJECT", {"m": 0.1}),
             ("r3", "REJECT", {"m": 0.1})]
        )
        p = leaderboard.measure(tiny, "m", 0.5)
        assert p.youden_j == pytest.approx(2 / 3)
        assert p.j_low < 0
        assert not p.beats_chance, (
            "a point estimate of 0.67 on six samples has shown nothing; claiming "
            "otherwise is how a coin flip gets promoted"
        )


    def test_a_perfect_split_of_four_images_has_shown_nothing(self):
        # Two accepts and two rejects, perfectly separated: J = 1.0, yet a candidate with no
        # skill does this one time in sixteen.
        tiny = rows(
            [("a1", "ACCEPT", {"m": 0.9}), ("a2", "ACCEPT", {"m": 0.9}),
             ("r1", "REJECT", {"m": 0.1}), ("r2", "REJECT", {"m": 0.1})]
        )
        p = leaderboard.measure(tiny, "m", 0.5)
        assert p.youden_j == 1.0
        assert not p.beats_chance

    def test_a_missing_class_yields_no_j_rather_than_zero(self):
        p = leaderboard.measure(rows([("a", "ACCEPT", {"m": 0.9})]), "m", 0.5)
        assert p.youden_j is None, "no rejects means specificity is undefined, not zero"


def counts(hits: int, accepts: int, correct_rejects: int, rejects: int) -> list[dict]:
    """Rows that give exactly these held-out counts at a threshold of 0.5."""
    spec = [(f"a{i}", "ACCEPT", {"m": 0.9 if i < hits else 0.1}) for i in range(accepts)]
    spec += [
        (f"r{i}", "REJECT", {"m": 0.1 if i < correct_rejects else 0.9}) for i in range(rejects)
    ]
    return rows(spec)


def false_alarm_rate(accepts: int, rejects: int) -> float:
    """Exact worst-case rate at which a candidate with no skill is called "beats chance".

    A candidate with no skill passes an image with the same probability q whatever its
    verdict, so its true J is 0. The rate is summed exactly over every possible held-out
    outcome and maximised over q.
    """
    called = [
        (hits, correct)
        for hits in range(accepts + 1)
        for correct in range(rejects + 1)
        if leaderboard.measure(counts(hits, accepts, correct, rejects), "m", 0.5).beats_chance
    ]

    def rate(q: float) -> float:
        return sum(
            math.comb(accepts, hits) * q**hits * (1 - q) ** (accepts - hits)
            * math.comb(rejects, correct) * (1 - q) ** correct * q ** (rejects - correct)
            for hits, correct in called
        )

    return max(rate(i / 100) for i in range(1, 100))


class TestJInterval:
    """The J interval is Newcombe's method 11 (1998): square-and-add on continuity-corrected
    Wilson score intervals.

    J = sensitivity - (1 - specificity) is a difference between two independent proportions,
    because accepts and rejects are disjoint images. Adding the two worst-case Wilson ends
    assumed both were at their worst at once (about 99 % coverage under a "95% CI" label).
    The uncorrected method 10 is accurate on average but called a candidate with no skill
    "beats chance" in up to 7 % of small, imbalanced held-out splits.
    """

    @pytest.mark.parametrize(
        ("hits", "accepts", "correct", "rejects", "expected"),
        [
            (56, 70, 32, 80, (0.0428, 0.3422)),
            (9, 10, 7, 10, (0.1013, 0.8387)),
            (6, 7, 5, 7, (-0.0290, 0.8423)),
            (5, 56, 29, 29, (-0.0667, 0.2037)),
            (10, 10, 20, 20, (0.6014, 1.0000)),
        ],
    )
    def test_matches_the_published_intervals(self, hits, accepts, correct, rejects, expected):
        # Newcombe (1998), Statistics in Medicine 17:873-890, Table II, method 11, for the
        # differences 56/70-48/80, 9/10-3/10, 6/7-2/7, 5/56-0/29 and 10/10-0/20. Here the
        # first proportion is sensitivity and the second is 1 - specificity.
        p = leaderboard.measure(counts(hits, accepts, correct, rejects), "m", 0.5)
        assert (round(p.j_low, 4), round(p.j_high, 4)) == expected

    def test_is_wider_than_the_uncorrected_youden_interval(self):
        # Shan (2015), PLoS ONE 10(7):e0127272, section 3.1, recommends the uncorrected
        # interval (method 10) and reports (0.253, 0.698) for this prostate cancer example:
        # 20 patients with nodal involvement and 33 without, best cut point above 66.
        without = [40, 40, 46, 47, 48, 48, 49, 49, 50, 50, 50, 50, 50, 52, 52, 55, 55, 56,
                   59, 62, 62, 63, 65, 66, 71, 75, 76, 78, 83, 95, 98, 102, 187]
        with_ = [48, 49, 51, 56, 67, 67, 67, 70, 70, 72, 76, 78, 81, 82, 82, 84, 89, 99,
                 126, 136]
        data = rows(
            [(f"n{i}", "ACCEPT", {"m": v}) for i, v in enumerate(with_)]
            + [(f"c{i}", "REJECT", {"m": v}) for i, v in enumerate(without)]
        )
        p = leaderboard.measure(data, "m", 66.5)
        assert (p.sensitivity, p.specificity) == (16 / 20, 24 / 33)
        assert (round(p.j_low, 3), round(p.j_high, 3)) == (0.222, 0.716)

    def test_independent_components_are_not_added_at_their_worst(self):
        # CLIP on the ImagenHub held-out split: 16/27 accepts and 20/27 rejects. Adding the
        # Wilson ends gave a low end of -0.040 and "no better than chance".
        p = leaderboard.measure(counts(16, 27, 20, 27), "m", 0.5)
        assert (round(p.j_low, 3), round(p.j_high, 3)) == (0.044, 0.560)
        assert p.beats_chance

    def test_the_ends_stay_inside_minus_one_and_one(self):
        worst = leaderboard.measure(counts(0, 3, 0, 3), "m", 0.5)
        best = leaderboard.measure(counts(3, 3, 3, 3), "m", 0.5)
        assert worst.j_low >= -1.0 and best.j_high <= 1.0
        assert worst.j_low < 0, "a negative end is a finding and must stay visible"

    @pytest.mark.parametrize(
        ("accepts", "rejects"), [(2, 10), (3, 20), (5, 23), (5, 40), (16, 28), (27, 27)]
    )
    def test_a_candidate_with_no_skill_rarely_beats_chance(self, accepts, rejects):
        # 🔴 A 95% interval may call a candidate with no skill "beats chance" in at most
        # 2.5 % of held-out splits. Method 10 reached 7.2 % at 2/10 and 5.6 % at 3/20.
        assert false_alarm_rate(accepts, rejects) <= 0.025

    def test_is_not_ten_times_stricter_than_its_label(self):
        # The old rule called a candidate with no skill "beats chance" in 0.3 % of splits at
        # the ImagenHub size, so its "95% CI" behaved like a 99 % interval.
        assert false_alarm_rate(27, 27) > 0.015


class TestFitThreshold:
    @pytest.mark.parametrize("ascending", [True, False])
    def test_exact_tie_with_repeating_fractions(self, ascending):
        data = rows([
            (str(i), "ACCEPT" if i in (1, 5) else "REJECT", {"m": i / 8 if ascending else 1 - i / 8})
            for i in range(8)
        ])
        # 1/2 - 2/6 and 2/2 - 5/6 both equal 1/6.
        expected = 0.5625 if ascending else 0.4375
        assert leaderboard.fit_threshold(data, "m", ascending=ascending) == expected

    @pytest.mark.parametrize("ascending", [True, False])
    def test_adjacent_floats_keep_the_separating_cut(self, ascending):
        reject = 0.5
        accept = math.nextafter(reject, 1.0 if ascending else 0.0)
        data = rows([("a", "ACCEPT", {"m": accept}), ("r", "REJECT", {"m": reject})])
        cut = leaderboard.fit_threshold(data, "m", ascending=ascending)
        assert cut == accept
        assert leaderboard.passes(accept, cut, ascending)
        assert not leaderboard.passes(reject, cut, ascending)
        curve = leaderboard.roc_points(data, "m", ascending=ascending)
        assert [(p["fpr"], p["tpr"]) for p in curve] == [(0, 0), (0, 1), (1, 1)]

    @pytest.mark.parametrize("ascending", [True, False])
    def test_full_curve_keeps_collinear_points_and_groups_equal_scores(self, ascending):
        data = rows([
            (str(i), "ACCEPT" if i % 2 else "REJECT", {"m": (i // 2) / 4})
            for i in range(8)
        ])
        curve = leaderboard.roc_points(data, "m", ascending=ascending)
        assert [(p["fpr"], p["tpr"]) for p in curve] == [(i / 4, i / 4) for i in range(5)]
        assert leaderboard.fit_threshold(data, "m", ascending=ascending) == curve[0]["threshold"]
        for point in curve:
            result = leaderboard.measure(data, "m", point["threshold"], ascending=ascending)
            assert result.sensitivity == point["tpr"]
            assert 1 - result.specificity == point["fpr"]


    def test_it_finds_a_separating_threshold(self):
        t = leaderboard.fit_threshold(separable(), "good")
        assert 0.1 < t <= 0.9

    def test_ties_break_toward_the_stricter_threshold(self):
        """Overlapping classes, engineered so two thresholds score identically.

        accepts {0.5, 0.9}, rejects {0.1, 0.7} gives candidate thresholds 0.3 / 0.6 / 0.8,
        scoring J = 0.5 / 0.0 / 0.5. The outer two tie, so the tie-break decides — and it
        must choose the stricter one.
        """
        data = rows(
            [("a1", "ACCEPT", {"m": 0.5}), ("a2", "ACCEPT", {"m": 0.9}),
             ("r1", "REJECT", {"m": 0.1}), ("r2", "REJECT", {"m": 0.7})]
        )
        assert leaderboard.fit_threshold(data, "m") == 0.8

    def test_one_class_only_returns_none(self):
        assert leaderboard.fit_threshold(rows([("a", "ACCEPT", {"m": 1})]), "m") is None


class TestBuildRefusesIncompleteEvidence:
    """A J over a subset, or over one class, is not comparable or not defined: refuse it.

    The CLI stops these cases earlier with a fuller message; this is the core invariant.
    """

    def test_a_partially_scored_candidate_is_refused(self):
        cal = rows(
            [(f"a{i}", "ACCEPT", {"full": 0.9, **({"sparse": 0.9} if i == 0 else {})})
             for i in range(10)]
            + [(f"r{i}", "REJECT", {"full": 0.1}) for i in range(10)]
        )
        ho = rows([("h1", "ACCEPT", {"full": 0.9}), ("h2", "REJECT", {"full": 0.1})])
        with pytest.raises(ValueError, match="sparse"):
            leaderboard.build(cal, ho, ["full", "sparse"], {"full": True, "sparse": True})

    def test_a_candidate_with_no_scores_at_all_is_refused(self):
        cal = separable()
        with pytest.raises(ValueError, match="absent"):
            leaderboard.build(cal, cal, ["good", "absent"], {"good": True, "absent": True})

    @pytest.mark.parametrize("missing", ["ACCEPT", "REJECT"])
    def test_a_held_out_split_without_both_verdicts_is_refused(self, missing):
        ho = [r for r in separable() if r["verdict"] != missing]
        with pytest.raises(ValueError, match="held-out"):
            leaderboard.build(separable(), ho, ["good"], {"good": True})

    def test_a_calibration_split_without_both_verdicts_is_refused(self):
        cal = [r for r in separable() if r["verdict"] == "ACCEPT"]
        with pytest.raises(ValueError, match="calibration"):
            leaderboard.build(cal, separable(), ["good"], {"good": True})

    def test_one_image_of_each_verdict_is_enough(self):
        ho = rows([("h1", "ACCEPT", {"good": 0.9}), ("h2", "REJECT", {"good": 0.1})])
        [entry] = leaderboard.build(separable(), ho, ["good"], {"good": True})
        assert entry.applicable and entry.heldout.youden_j == 1.0

    def test_entries_keep_the_configured_order_and_are_read_on_held_out(self):
        # `sharp` fits calibration perfectly but collapses on held-out; `steady` is
        # mediocre on both. The report lists candidates as configured and ranks nothing.
        cal = rows(
            [(f"a{i}", "ACCEPT", {"sharp": 0.9, "steady": 0.7}) for i in range(10)]
            + [(f"r{i}", "REJECT", {"sharp": 0.1, "steady": 0.3}) for i in range(10)]
        )
        ho = rows(
            [(f"a{i}", "ACCEPT", {"sharp": 0.1, "steady": 0.7}) for i in range(10)]
            + [(f"r{i}", "REJECT", {"sharp": 0.9, "steady": 0.3}) for i in range(10)]
        )
        entries = leaderboard.build(cal, ho, ["sharp", "steady"], {"sharp": True, "steady": True})
        assert [e.candidate for e in entries] == ["sharp", "steady"]
        assert entries[1].heldout.youden_j > entries[0].heldout.youden_j


class TestMetricDirection:
    """A distance metric must not be scored as though higher were better.

    Until 2026-07-24 every comparison was hardcoded `score >= threshold`. A perfectly
    separable LPIPS column therefore reported J = 0.0 — "no better than chance" — for a
    metric that separates the classes exactly. It was never caught because LPIPS is skipped
    on coverage in our own corpus (20 of 97 scored), so nothing exercised it.

    A confidently wrong number is the one output this product exists to prevent, so the
    regression is pinned in both directions.
    """

    def inverted(self, n: int = 10) -> list[dict]:
        """LPIPS is a perceptual distance: accepts are CLOSE (low), rejects are far (high)."""
        spec = [(f"a{i}", "ACCEPT", {"lpips": 0.05}) for i in range(n)]
        spec += [(f"r{i}", "REJECT", {"lpips": 0.80}) for i in range(n)]
        return rows(spec)

    def test_a_separable_distance_metric_scores_one_not_zero(self):
        data = self.inverted()
        t = leaderboard.fit_threshold(data, "lpips", ascending=False)
        p = leaderboard.measure(data, "lpips", t, ascending=False)
        assert p.youden_j == 1.0, (
            "a distance metric that separates the classes perfectly was reported as no "
            "better than chance — the direction is being ignored"
        )
        assert p.sensitivity == 1.0 and p.specificity == 1.0

    def test_a_similarity_metric_is_unaffected(self):
        p = leaderboard.measure(separable("good"), "good", 0.5)
        assert p.youden_j == 1.0

    def test_direction_is_data_this_module_is_given(self):
        """`core/` no longer knows what a candidate is — see candidates/registry.py.

        It used to hold a hardcoded set of names, which meant a plugin author could not
        declare a distance metric without editing this file.
        """
        assert not hasattr(leaderboard, "LOWER_IS_BETTER")
        assert not hasattr(leaderboard, "higher_is_better")

    def test_the_boundary_is_inclusive_in_both_directions(self):
        assert leaderboard.passes(0.5, 0.5, ascending=True)
        assert leaderboard.passes(0.5, 0.5, ascending=False), (
            "a score exactly at the threshold must pass whichever way the metric runs"
        )
        assert not leaderboard.passes(0.6, 0.5, ascending=False)
        assert not leaderboard.passes(0.4, 0.5, ascending=True)

    def test_ties_break_toward_stricter_which_is_LOWER_for_a_distance(self):
        # Mirror of the similarity case: accepts {0.5, 0.1}, rejects {0.9, 0.3} inverted.
        data = rows(
            [("a1", "ACCEPT", {"lpips": 0.5}), ("a2", "ACCEPT", {"lpips": 0.1}),
             ("r1", "REJECT", {"lpips": 0.9}), ("r2", "REJECT", {"lpips": 0.3})]
        )
        t = leaderboard.fit_threshold(data, "lpips", ascending=False)
        assert t == 0.2, (
            "for a distance, the stricter threshold is the LOWER one — harder to pass"
        )


class TestPerfectAgreement:
    """Whether even a metric that matched every verdict could beat chance on held-out data."""

    @pytest.mark.parametrize(("accepts", "rejects", "expected"), [
        (3, 3, True), (1, 11, True), (2, 3, False), (1, 5, False), (0, 6, False), (6, 0, False),
    ])
    def test_the_boundary(self, accepts, rejects, expected):
        assert leaderboard.perfect_agreement_beats_chance(accepts, rejects) is expected

    @pytest.mark.parametrize(("total", "expected"),
                             [(n, False) for n in range(6)] + [(6, True), (12, True)])
    def test_a_held_out_total_with_verdicts_still_unknown(self, total, expected):
        assert leaderboard.heldout_can_beat_chance(total) is expected

    def test_it_is_what_measure_reports_for_perfect_agreement(self):
        for accepts in range(1, 9):
            for rejects in range(1, 9):
                perfect = leaderboard.measure(counts(accepts, accepts, rejects, rejects), "m", 0.5)
                assert perfect.youden_j == 1
                assert leaderboard.perfect_agreement_beats_chance(accepts, rejects) is \
                    perfect.beats_chance, (accepts, rejects)


class TestLargestInconclusiveJ:
    """The J above which every result beats chance, for given numbers of accepted and rejected images."""

    MIXES = [(a, r) for a in range(1, 9) for r in range(1, 9)] + [(28, 2), (2, 28), (29, 1)]

    def test_every_j_above_it_beats_chance_and_it_does_not(self):
        for accepts, rejects in self.MIXES:
            limit = leaderboard.largest_inconclusive_j(accepts, rejects)
            results = [
                leaderboard.j_interval(hits, accepts, correct, rejects)
                for hits in range(accepts + 1)
                for correct in range(rejects + 1)
            ]
            assert limit == max(j for j, low, _ in results if low <= 0), (accepts, rejects)
            # The bake-off message and the report both print two decimals.
            assert all(low > 0 for j, low, _ in results if round(j, 2) > round(limit, 2)), \
                (accepts, rejects)

    def test_it_is_one_exactly_when_no_metric_can_beat_chance(self):
        for accepts, rejects in [*self.MIXES, (9, 1), (10, 1), (11, 1)]:
            limit = leaderboard.largest_inconclusive_j(accepts, rejects)
            possible = leaderboard.perfect_agreement_beats_chance(accepts, rejects)
            assert (limit < 1) is possible, (accepts, rejects)

    @pytest.mark.parametrize(("accepts", "rejects", "expected"), [
        (15, 15, 1 / 3), (24, 6, 1 / 2), (28, 2, 23 / 28), (29, 1, 27 / 29),
    ])
    def test_uneven_verdicts_raise_it(self, accepts, rejects, expected):
        assert leaderboard.largest_inconclusive_j(accepts, rejects) == pytest.approx(expected)
