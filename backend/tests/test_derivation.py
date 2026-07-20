"""Tests for threshold derivation.

A bug here is silent and expensive in a specific way: it does not crash, it ships a wrong
number that the whole product then presents as measured truth. So these test the real
decision behaviour against inputs whose correct answer is known by construction —
perfectly separable data, deliberately inseparable data, and the tie-break.
"""

from __future__ import annotations

import pytest

from app.evaluation import derivation


def rows(accepts: list[float], rejects: list[float], metric: str = "clip") -> list[dict]:
    """Rows carrying both gated metrics, so `evaluate_split` can run the real gate.

    The metric under test gets the given scores; the other is pinned to a value that
    passes any threshold derived from it, so it cannot influence the combined verdict.
    """
    other = "dino" if metric == "clip" else "clip"
    out = []
    for i, score in enumerate(accepts):
        out.append({"sample_id": f"a{i}", "mode": "scratch", "verdict": "ACCEPT",
                    f"{metric}_score": score, f"{other}_score": 1.0, "lpips_score": None})
    for i, score in enumerate(rejects):
        out.append({"sample_id": f"r{i}", "mode": "scratch", "verdict": "REJECT",
                    f"{metric}_score": score, f"{other}_score": 1.0, "lpips_score": None})
    return out


class TestWilsonInterval:
    def test_brackets_the_estimate(self):
        low, high = derivation.wilson_interval(4, 5)
        assert low < 0.8 < high

    def test_stays_inside_zero_one_at_the_extremes(self):
        # The normal approximation fails exactly here, which is why Wilson is used.
        assert derivation.wilson_interval(0, 5)[0] == 0.0
        assert derivation.wilson_interval(5, 5)[1] == 1.0

    def test_tiny_n_is_wide_and_says_so(self):
        # The point of reporting the interval: 5/5 is not evidence of perfection.
        low, high = derivation.wilson_interval(5, 5)
        assert low < 0.6, "an interval this narrow at n=5 would be misleading"

    def test_more_data_narrows_it(self):
        narrow = derivation.wilson_interval(80, 100)
        wide = derivation.wilson_interval(4, 5)
        assert (narrow[1] - narrow[0]) < (wide[1] - wide[0])

    def test_no_samples_is_total_ignorance(self):
        assert derivation.wilson_interval(0, 0) == (0.0, 1.0)


class TestCandidateThresholds:
    def test_sits_between_observations_never_on_one(self):
        observed = [0.2, 0.4, 0.6]
        candidates = derivation.candidate_thresholds(observed)
        interior = [c for c in candidates if min(observed) < c < max(observed)]
        assert interior == pytest.approx([0.3, 0.5])
        assert not any(c in observed for c in candidates)

    def test_includes_the_degenerate_ends(self):
        candidates = derivation.candidate_thresholds([0.2, 0.4])
        assert candidates[0] < 0.2, "must be able to pass everything"
        assert candidates[-1] > 0.4, "must be able to fail everything"

    def test_duplicate_scores_collapse(self):
        assert len(derivation.candidate_thresholds([0.5, 0.5, 0.5])) == 2


class TestSweep:
    def test_perfect_separation_reaches_j_of_one(self):
        best = derivation.pick_threshold(derivation.sweep(rows([0.8, 0.9], [0.1, 0.2]), "clip"))
        assert best["youden_j"] == 1.0
        assert 0.2 < best["threshold"] < 0.8
        assert best["sensitivity"] == 1.0 and best["specificity"] == 1.0

    def test_identical_distributions_cannot_separate(self):
        # The honest outcome for a blind metric: J of 0, achieved only by a degenerate cut.
        best = derivation.pick_threshold(derivation.sweep(rows([0.5, 0.5], [0.5, 0.5]), "clip"))
        assert best["youden_j"] == 0.0

    def test_inverted_metric_cannot_be_rescued(self):
        # Rejects scoring HIGHER than accepts. Since the gate is fixed as "higher passes",
        # no threshold beats chance — and the sweep must say so rather than silently
        # flipping direction to manufacture a good-looking J.
        best = derivation.pick_threshold(derivation.sweep(rows([0.1, 0.2], [0.8, 0.9]), "clip"))
        assert best["youden_j"] <= 0.0

    def test_requires_both_classes(self):
        with pytest.raises(ValueError, match="need both classes"):
            derivation.sweep(rows([0.8, 0.9], []), "clip")

    def test_every_operating_point_is_a_valid_proportion(self):
        for point in derivation.sweep(rows([0.4, 0.8], [0.1, 0.5, 0.9]), "clip"):
            assert 0.0 <= point["sensitivity"] <= 1.0
            assert 0.0 <= point["specificity"] <= 1.0


class TestPickThreshold:
    def test_ties_break_toward_the_stricter_threshold(self):
        tied = [
            {"threshold": 0.3, "sensitivity": 1.0, "specificity": 0.5, "youden_j": 0.5},
            {"threshold": 0.7, "sensitivity": 1.0, "specificity": 0.5, "youden_j": 0.5},
        ]
        assert derivation.pick_threshold(tied)["threshold"] == 0.7

    def test_a_clear_optimum_wins_over_a_stricter_worse_one(self):
        points = [
            {"threshold": 0.3, "sensitivity": 1.0, "specificity": 0.9, "youden_j": 0.9},
            {"threshold": 0.9, "sensitivity": 0.2, "specificity": 1.0, "youden_j": 0.2},
        ]
        assert derivation.pick_threshold(points)["threshold"] == 0.3


class TestEvaluateSplit:
    def test_counts_agreement_the_way_a_human_would(self):
        data = rows([0.8, 0.9], [0.1, 0.2])
        result = derivation.evaluate_split(data, {"clip": 0.5, "dino": 0.5})
        assert result["agreement"]["estimate"] == 1.0
        assert result["false_accepts"] == [] and result["false_rejects"] == []

    def test_names_disagreements_in_both_directions(self):
        # a0 scores low despite being accepted; r0 scores high despite being rejected.
        data = rows([0.1], [0.9])
        result = derivation.evaluate_split(data, {"clip": 0.5, "dino": 0.5})
        assert result["false_rejects"] == ["a0"]
        assert result["false_accepts"] == ["r0"]

    def test_combined_gate_is_stricter_than_either_metric(self):
        # clip passes, dino fails -> the AND must fail. This is why the per-metric optima
        # are not the combined operating point.
        data = [{"sample_id": "x", "mode": "scratch", "verdict": "ACCEPT",
                 "clip_score": 0.9, "dino_score": 0.1, "lpips_score": None}]
        result = derivation.evaluate_split(data, {"clip": 0.5, "dino": 0.5})
        assert result["samples"][0]["gate_passed"] is False
        assert result["false_rejects"] == ["x"]

    def test_uses_the_real_boundary_rule(self):
        # Exactly at the threshold passes (pinned in test_gate.py). Derivation must not
        # quietly disagree with the gate that ships.
        data = [{"sample_id": "x", "mode": "scratch", "verdict": "ACCEPT",
                 "clip_score": 0.5, "dino_score": 0.5, "lpips_score": None}]
        result = derivation.evaluate_split(data, {"clip": 0.5, "dino": 0.5})
        assert result["samples"][0]["gate_passed"] is True

    def test_proportions_carry_their_n(self):
        result = derivation.evaluate_split(rows([0.8], [0.1, 0.2]), {"clip": 0.5, "dino": 0.5})
        assert result["sensitivity"]["n"] == 1
        assert result["specificity"]["n"] == 2


class TestDerive:
    def test_produces_a_threshold_for_every_gated_metric(self):
        from app.evaluation import gate

        data = [{"sample_id": f"s{i}", "mode": "scratch",
                 "verdict": "ACCEPT" if i < 3 else "REJECT",
                 "clip_score": 0.9 - i * 0.1, "dino_score": 0.9 - i * 0.1, "lpips_score": None}
                for i in range(6)]
        thresholds, detail = derivation.derive(data)
        assert set(thresholds) == set(gate.GATED_METRICS)
        assert all("sweep" in detail[m] and "chosen" in detail[m] for m in gate.GATED_METRICS)
