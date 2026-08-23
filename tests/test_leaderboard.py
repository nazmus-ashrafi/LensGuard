"""Per-candidate ranking — where a wrong answer is confident rather than loud.

Every test here targets a way of producing a number that is arithmetically true and
substantively misleading: ranking inside the noise band, scoring a candidate on a subset
of the corpus, or calling something better than chance when its interval straddles zero.
"""

from __future__ import annotations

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
        # Two accepts, two rejects, perfectly separated: J = 1.0 but n is tiny, so the
        # interval reaches well below zero.
        tiny = rows(
            [("a1", "ACCEPT", {"m": 0.9}), ("a2", "ACCEPT", {"m": 0.9}),
             ("r1", "REJECT", {"m": 0.1}), ("r2", "REJECT", {"m": 0.1})]
        )
        p = leaderboard.measure(tiny, "m", 0.5)
        assert p.youden_j == 1.0
        assert not p.beats_chance, (
            "a point estimate of 1.0 on four samples has shown nothing; claiming "
            "otherwise is how a coin flip gets promoted"
        )

    def test_a_missing_class_yields_no_j_rather_than_zero(self):
        p = leaderboard.measure(rows([("a", "ACCEPT", {"m": 0.9})]), "m", 0.5)
        assert p.youden_j is None, "no rejects means specificity is undefined, not zero"


class TestFitThreshold:
    def test_it_finds_a_separating_threshold(self):
        t = leaderboard.fit_threshold(separable(), "good")
        assert 0.1 < t <= 0.9

    def test_ties_break_toward_the_stricter_threshold(self):
        """Overlapping classes, engineered so two thresholds score identically.

        accepts {0.5, 0.9}, rejects {0.1, 0.7} gives candidate thresholds 0.3 / 0.6 / 0.8,
        scoring J = 0.5 / 0.0 / 0.5. The outer two tie, so the tie-break decides — and it
        must choose the stricter one, matching `derivation.pick_threshold`. An unstated
        tie-break is a hidden judgement call, and ties are common at these sample sizes.
        """
        data = rows(
            [("a1", "ACCEPT", {"m": 0.5}), ("a2", "ACCEPT", {"m": 0.9}),
             ("r1", "REJECT", {"m": 0.1}), ("r2", "REJECT", {"m": 0.7})]
        )
        assert leaderboard.fit_threshold(data, "m") == 0.8

    def test_the_tie_break_agrees_with_derivation(self):
        """The two fitters must not disagree — they choose the same gate.

        `derivation.pick_threshold` fits the combined gate and `fit_threshold` fits one
        candidate. Given the same rows for one metric they have to land on the same number,
        or the leaderboard would report a threshold the artifact does not carry.
        """
        from lensguard.core import derivation

        data = rows(
            [("a1", "ACCEPT", {"clip": 0.5}), ("a2", "ACCEPT", {"clip": 0.9}),
             ("r1", "REJECT", {"clip": 0.1}), ("r2", "REJECT", {"clip": 0.7})]
        )
        theirs = derivation.pick_threshold(derivation.sweep(data, "clip"))["threshold"]
        assert leaderboard.fit_threshold(data, "clip") == theirs

    def test_one_class_only_returns_none(self):
        assert leaderboard.fit_threshold(rows([("a", "ACCEPT", {"m": 1})]), "m") is None


class TestBuildSkipsRatherThanMisleads:
    def test_a_partially_scored_candidate_is_skipped_with_a_reason(self):
        cal = rows(
            [(f"a{i}", "ACCEPT", {"full": 0.9, **({"sparse": 0.9} if i == 0 else {})})
             for i in range(10)]
            + [(f"r{i}", "REJECT", {"full": 0.1}) for i in range(10)]
        )
        ho = rows([("h1", "ACCEPT", {"full": 0.9}), ("h2", "REJECT", {"full": 0.1})])

        entries = {e.candidate: e for e in leaderboard.build(cal, ho, ["full", "sparse"], {"full": True, "sparse": True})}
        assert entries["sparse"].skipped_reason is not None
        assert "1/22" in entries["sparse"].skipped_reason
        assert entries["full"].applicable

    def test_a_candidate_with_no_scores_at_all_is_skipped(self):
        cal = separable()
        entries = {e.candidate: e for e in leaderboard.build(cal, cal, ["good", "absent"], {"good": True, "absent": True})}
        assert entries["absent"].skipped_reason == "no scores recorded"

    def test_skipped_candidates_sort_below_usable_ones(self):
        cal = separable()
        ranked = leaderboard.build(cal, cal, ["absent", "good"], {"absent": True, "good": True})
        assert ranked[0].candidate == "good"

    def test_ranking_is_by_held_out_not_calibration(self):
        # `sharp` fits calibration perfectly but collapses on held-out; `steady` is
        # mediocre on both. Ranking on calibration would put sharp first.
        cal = rows(
            [(f"a{i}", "ACCEPT", {"sharp": 0.9, "steady": 0.7}) for i in range(10)]
            + [(f"r{i}", "REJECT", {"sharp": 0.1, "steady": 0.3}) for i in range(10)]
        )
        ho = rows(
            [(f"a{i}", "ACCEPT", {"sharp": 0.1, "steady": 0.7}) for i in range(10)]
            + [(f"r{i}", "REJECT", {"sharp": 0.9, "steady": 0.3}) for i in range(10)]
        )
        ranked = leaderboard.build(cal, ho, ["sharp", "steady"], {"sharp": True, "steady": True})
        assert ranked[0].candidate == "steady", (
            "ranking on the split the thresholds were fitted to is the exact "
            "self-deception the held-out split exists to prevent"
        )


class TestTiesAndHonesty:
    def test_overlapping_intervals_are_marked_both_ways(self):
        cal = rows(
            [(f"a{i}", "ACCEPT", {"x": 0.9, "y": 0.85}) for i in range(10)]
            + [(f"r{i}", "REJECT", {"x": 0.1, "y": 0.15}) for i in range(10)]
        )
        ranked = leaderboard.build(cal, cal, ["x", "y"], {"x": True, "y": True})
        assert ranked[0].ties_with == [ranked[1].candidate]
        assert ranked[1].ties_with == [ranked[0].candidate]

    def test_selection_effect_is_disclosed_when_there_was_a_choice(self):
        cal = rows(
            [(f"a{i}", "ACCEPT", {"x": 0.9, "y": 0.8}) for i in range(10)]
            + [(f"r{i}", "REJECT", {"x": 0.1, "y": 0.2}) for i in range(10)]
        )
        note = leaderboard.selection_effect(leaderboard.build(cal, cal, ["x", "y"], {"x": True, "y": True}), 20)
        assert note is not None and "upper bound" in note

    def test_no_selection_effect_is_claimed_for_a_single_candidate(self):
        cal = separable()
        note = leaderboard.selection_effect(leaderboard.build(cal, cal, ["good"], {"good": True}), 20)
        assert note is None, (
            "with one candidate there was no choice; a warning that fires when nothing "
            "happened teaches users to ignore warnings"
        )

    def test_labels_needed_is_reported_only_when_leaders_actually_tie(self):
        cal = separable()
        assert leaderboard.labels_needed_to_separate(leaderboard.build(cal, cal, ["good"], {"good": True})) is None

    def test_label_estimates_are_reported_as_rough_scales(self):
        assert [
            leaderboard.rough_label_scale(80),
            leaderboard.rough_label_scale(800),
            leaderboard.rough_label_scale(6_850),
            leaderboard.rough_label_scale(68_500),
        ] == ["dozens", "hundreds", "several thousand", "tens of thousands"]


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

    def test_a_composite_mixing_a_similarity_and_a_distance(self):
        """The conjunction must apply each component's own direction."""
        data = rows(
            [(f"a{i}", "ACCEPT", {"good": 0.9, "lpips": 0.05}) for i in range(10)]
            + [(f"r{i}", "REJECT", {"good": 0.1, "lpips": 0.80}) for i in range(10)]
        )
        thresholds = {
            "good": leaderboard.fit_threshold(data, "good"),
            "lpips": leaderboard.fit_threshold(data, "lpips", ascending=False),
        }
        perf, coverage = leaderboard.measure_composite(
            data, thresholds, {"good": True, "lpips": False}
        )
        assert coverage == 20
        assert perf.youden_j == 1.0, (
            "one shared comparison rule would score the distance backwards and drag the "
            "whole conjunction to chance"
        )
