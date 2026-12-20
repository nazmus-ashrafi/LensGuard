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
        assert derivation.wilson_interval_cc(0, 0) == (0.0, 1.0)

    @pytest.mark.parametrize(
        ("successes", "n", "expected"),
        [
            (81, 263, (0.2553, 0.3662)),
            (15, 148, (0.0624, 0.1605)),
            (0, 20, (0.0000, 0.1611)),
            (1, 29, (0.0061, 0.1718)),
        ],
    )
    def test_matches_the_published_score_intervals(self, successes, n, expected):
        # Newcombe (1998), Statistics in Medicine 17:857-872, Table I, method 3.
        low, high = derivation.wilson_interval(successes, n)
        assert (round(low, 4), round(high, 4)) == expected

    @pytest.mark.parametrize(
        ("successes", "n", "expected"),
        [
            (81, 263, (0.2535, 0.3682)),
            (15, 148, (0.0598, 0.1644)),
            (0, 20, (0.0000, 0.2005)),
            (1, 29, (0.0018, 0.1963)),
        ],
    )
    def test_continuity_corrected_matches_the_published_intervals(self, successes, n, expected):
        # Newcombe (1998), Statistics in Medicine 17:857-872, Table I, method 4.
        low, high = derivation.wilson_interval_cc(successes, n)
        assert (round(low, 4), round(high, 4)) == expected

    def test_continuity_correction_only_widens(self):
        for successes, n in [(0, 5), (3, 7), (16, 27), (27, 27)]:
            plain = derivation.wilson_interval(successes, n)
            corrected = derivation.wilson_interval_cc(successes, n)
            assert corrected[0] <= plain[0] and corrected[1] >= plain[1]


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
