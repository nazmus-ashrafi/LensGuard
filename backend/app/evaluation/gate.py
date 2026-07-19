"""The gate: scores + thresholds -> PASS/FAIL. Pure — no I/O, no models, no config.

Thresholds arrive as an **argument**, never read from config here. That is what lets this
module be complete and fully tested while the real thresholds do not yet exist: they are
derived from a blind hand-labelled split (PRD §5.2.1), and until that has happened there
is no honest number to hard-code.

## What is gated, and what is only reported

**CLIP and DINO gate. LPIPS does not.** LPIPS measures perceptual distance *to a source
image*, which is a meaningful question when editing a photo and close to a meaningless one
when generating from scratch, where there is no source to preserve — it would mostly report
"the background changed" while wearing the name "quality". CLIP (image<->text) and DINO
(subject identity) mean the same thing in both modes, so one threshold set covers both.
LPIPS is still computed and shown, with that reason stated, rather than quietly applied.

## The boundary is a decision, not an accident

A score **exactly equal** to its threshold **passes**: the threshold is the minimum
acceptable value. Derivation picks the cut point, so equality has to land on one side by
an explicit rule rather than by whichever comparison operator got typed. The tests pin it.

## An unmeasured metric is not a pass

A missing gated score raises. NULL means "nobody measured this" (see `data/assets.py`), and
a gate that waves through what it could not measure is worse than no gate — it produces a
PASS with nothing behind it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

# Higher is better for both: agreement with the prompt, and identity against the reference.
GATED_METRICS: tuple[str, ...] = ("clip", "dino")

# Computed and displayed, never decisive. See the module docstring.
REPORTED_METRICS: tuple[str, ...] = ("lpips",)


@dataclass(frozen=True)
class MetricVerdict:
    name: str
    score: float
    threshold: float
    passed: bool


@dataclass(frozen=True)
class GateResult:
    passed: bool
    verdicts: tuple[MetricVerdict, ...]

    def as_row(self) -> dict[str, float | bool]:
        """Flatten for the `assets` ledger."""
        row: dict[str, float | bool] = {f"{v.name}_score": v.score for v in self.verdicts}
        row["gate_passed"] = self.passed
        return row


def evaluate(
    scores: Mapping[str, float | None],
    thresholds: Mapping[str, float],
) -> GateResult:
    """Decide PASS/FAIL from measured scores.

    Only `GATED_METRICS` affect the outcome; anything else in `scores` is ignored here and
    reported elsewhere. Raises if a gated metric is missing or has no threshold.
    """
    verdicts: list[MetricVerdict] = []
    for name in GATED_METRICS:
        score = scores.get(name)
        if score is None:
            raise ValueError(f"cannot gate on {name!r}: no score was measured")
        if name not in thresholds:
            raise ValueError(f"cannot gate on {name!r}: no threshold was derived")
        threshold = thresholds[name]
        verdicts.append(
            MetricVerdict(name=name, score=score, threshold=threshold, passed=score >= threshold)
        )

    return GateResult(passed=all(v.passed for v in verdicts), verdicts=tuple(verdicts))
