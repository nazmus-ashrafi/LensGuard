"""Intervals and candidate cut points."""

from __future__ import annotations

import pytest

from lensguard.core import derivation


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
