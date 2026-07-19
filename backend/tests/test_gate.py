"""The gate's decision boundaries.

`backend/AGENTS.md`: the gate is where a bug is silent and expensive, and mocking a
metric's *value* and calling it covered is explicitly not enough. So these tests exercise
the real decision logic — above, below, and **exactly at** each threshold — rather than
asserting that a stubbed scorer was called.

No GPU, no network, no models: `gate.evaluate` is pure, which is the point of splitting it
out of `metrics.py`.
"""

from __future__ import annotations

import pytest

from app.evaluation.gate import GATED_METRICS, REPORTED_METRICS, evaluate

THRESHOLDS = {"clip": 0.30, "dino": 0.60}


def test_above_both_thresholds_passes():
    result = evaluate({"clip": 0.35, "dino": 0.70}, THRESHOLDS)
    assert result.passed
    assert all(v.passed for v in result.verdicts)


def test_below_a_threshold_fails_the_whole_gate():
    result = evaluate({"clip": 0.35, "dino": 0.59}, THRESHOLDS)
    assert not result.passed
    failed = [v.name for v in result.verdicts if not v.passed]
    assert failed == ["dino"], "only the metric that missed should be marked failed"


def test_every_gated_metric_can_veto():
    """One good score must never carry a bad one — that is the whole reason for >1 metric."""
    for metric in GATED_METRICS:
        scores = {m: THRESHOLDS[m] + 0.10 for m in GATED_METRICS}
        scores[metric] = THRESHOLDS[metric] - 0.01
        assert not evaluate(scores, THRESHOLDS).passed, f"{metric} failed to veto"


@pytest.mark.parametrize("metric", GATED_METRICS)
def test_exactly_at_the_threshold_passes(metric: str):
    """The boundary is a decision, not an accident: threshold = minimum ACCEPTABLE."""
    scores = {m: THRESHOLDS[m] + 0.10 for m in GATED_METRICS}
    scores[metric] = THRESHOLDS[metric]
    result = evaluate(scores, THRESHOLDS)
    assert result.passed
    verdict = next(v for v in result.verdicts if v.name == metric)
    assert verdict.passed and verdict.score == verdict.threshold


@pytest.mark.parametrize("metric", GATED_METRICS)
def test_one_step_below_the_threshold_fails(metric: str):
    """The other side of the same boundary — together these pin the comparison operator."""
    scores = {m: THRESHOLDS[m] + 0.10 for m in GATED_METRICS}
    scores[metric] = THRESHOLDS[metric] - 1e-9
    assert not evaluate(scores, THRESHOLDS).passed


def test_unmeasured_metric_raises_rather_than_passing():
    """NULL means nobody measured it. A gate that waves through the unmeasured is worse
    than no gate: it produces a PASS with nothing behind it."""
    with pytest.raises(ValueError, match="no score was measured"):
        evaluate({"clip": 0.35, "dino": None}, THRESHOLDS)
    with pytest.raises(ValueError, match="no score was measured"):
        evaluate({"clip": 0.35}, THRESHOLDS)


def test_missing_threshold_raises_rather_than_guessing():
    with pytest.raises(ValueError, match="no threshold was derived"):
        evaluate({"clip": 0.35, "dino": 0.70}, {"clip": 0.30})


@pytest.mark.parametrize("lpips", [0.0, 0.99])
def test_reported_metrics_never_change_the_verdict(lpips: float):
    """LPIPS is computed and shown but must not gate — it is undefined for from-scratch
    samples, where there is no source image to be perceptually distant from."""
    assert "lpips" in REPORTED_METRICS and "lpips" not in GATED_METRICS
    passing = {"clip": 0.35, "dino": 0.70, "lpips": lpips}
    result = evaluate(passing, THRESHOLDS)
    assert result.passed
    assert [v.name for v in result.verdicts] == list(GATED_METRICS)


def test_as_row_shape_matches_the_assets_ledger():
    row = evaluate({"clip": 0.35, "dino": 0.70}, THRESHOLDS).as_row()
    assert row == {"clip_score": 0.35, "dino_score": 0.70, "gate_passed": True}
