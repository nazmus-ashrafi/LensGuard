"""Pure helpers for intervals and threshold selection."""

from __future__ import annotations

import math

# 95%. A reporting convention of the artifact, not a tunable of the product.
Z = 1.959963985


def wilson_interval(successes: int, n: int) -> tuple[float, float]:
    """95% Wilson score interval for a proportion.

    Wilson rather than the normal approximation because the counts here are tiny: at n=5
    the textbook interval puts its bounds outside [0, 1] and reports a width that is not
    meaningful. Ten lines of arithmetic, so we write it rather than depend on scipy for
    one formula.
    """
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + Z**2 / n
    center = (p + Z**2 / (2 * n)) / denom
    half = Z / denom * math.sqrt(p * (1 - p) / n + Z**2 / (4 * n**2))
    return (max(0.0, center - half), min(1.0, center + half))


def candidate_thresholds(scores: list[float]) -> list[float]:
    """Midpoints between adjacent distinct scores, plus cuts below and above the range.

    Midpoints so the chosen threshold sits *between* two observations. A threshold landing
    exactly on an observed score would make the fit depend on the gate's
    boundary-equality rule — a decision about production behaviour that should not be
    entangled with fitting.

    The two sentinels are the degenerate operating points (pass everything / fail
    everything). Without them a metric that cannot separate at all has no way to say so.
    """
    unique = sorted(set(scores))
    mids = [(a + b) / 2 for a, b in zip(unique, unique[1:])]
    return [unique[0] - 1e-6, *mids, unique[-1] + 1e-6]
