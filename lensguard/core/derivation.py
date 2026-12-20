"""Pure helpers for intervals and threshold selection."""

from __future__ import annotations


def _wilson(successes: int, n: int, method: str) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)

    from scipy.stats import binomtest

    bounds = binomtest(successes, n).proportion_ci(confidence_level=0.95, method=method)
    return float(bounds.low), float(bounds.high)


def wilson_interval(successes: int, n: int) -> tuple[float, float]:
    """Ordinary 95% Wilson bounds for the individual rates shown in the report."""
    return _wilson(successes, n, "wilson")


def wilson_interval_cc(successes: int, n: int) -> tuple[float, float]:
    """Continuity-corrected 95% Wilson bounds for Newcombe method 11 on J."""
    return _wilson(successes, n, "wilsoncc")


def candidate_thresholds(scores: list[float]) -> list[float]:
    """Midpoints between adjacent distinct scores, plus cuts below and above the range.

    Scores are oriented so higher is better. When no float lies between two scores,
    the inclusive gate must use the higher score to pass only that side of the gap.

    The two sentinels are the degenerate operating points (pass everything / fail
    everything). Without them a metric that cannot separate at all has no way to say so.
    """
    unique = sorted(set(scores))
    mids = []
    for low, high in zip(unique, unique[1:]):
        midpoint = (low + high) / 2
        mids.append(midpoint if low < midpoint < high else high)
    return [unique[0] - 1e-6, *mids, unique[-1] + 1e-6]
