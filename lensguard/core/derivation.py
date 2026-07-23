"""Threshold derivation: labelled scores in, thresholds and validation out. Pure.

No I/O, no config, no BigQuery. `scripts/derive_thresholds.py` is the shell that fetches
rows, calls this, and freezes the result; everything decision-shaped lives here so it can
be tested against known inputs rather than against whatever the corpus happens to contain.

The criterion is **Youden's J** (sensitivity + specificity - 1): an explicit, standard
choice, so the cut point is not a judgement call wearing a formula's clothes.

Positive class is **ACCEPT** throughout — the gate should pass what a human accepted. So
*sensitivity* is "of the assets a human liked, how many does the gate let through", and
*specificity* is "of the assets a human rejected, how many does the gate catch".
"""

from __future__ import annotations

import math

from lensguard.core import gate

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


def rate(successes: int, n: int) -> dict:
    """A proportion reported honestly: the estimate, its interval, and the n behind it."""
    low, high = wilson_interval(successes, n)
    return {
        "estimate": successes / n if n else None,
        "ci_low": low,
        "ci_high": high,
        "successes": successes,
        "n": n,
    }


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


def sweep(rows: list[dict], metric: str) -> list[dict]:
    """Every achievable operating point for one metric.

    The full sweep is kept, not just its argmax: the calibration tab shows the criterion
    being applied, and a reader can then see whether the peak is a real optimum or a
    plateau this much data cannot distinguish between.
    """
    column = f"{metric}_score"
    accepts = [r[column] for r in rows if r["verdict"] == "ACCEPT"]
    rejects = [r[column] for r in rows if r["verdict"] == "REJECT"]
    if not accepts or not rejects:
        raise ValueError(
            f"cannot sweep {metric!r}: need both classes present "
            f"({len(accepts)} accept, {len(rejects)} reject)"
        )

    points = []
    for threshold in candidate_thresholds(accepts + rejects):
        tp = sum(1 for s in accepts if s >= threshold)
        tn = sum(1 for s in rejects if s < threshold)
        sensitivity = tp / len(accepts)
        specificity = tn / len(rejects)
        points.append({
            "threshold": threshold,
            "sensitivity": sensitivity,
            "specificity": specificity,
            "youden_j": sensitivity + specificity - 1,
        })
    return points


def pick_threshold(points: list[dict]) -> dict:
    """Argmax of Youden's J, ties broken toward the stricter (higher) threshold.

    The tie-break is stated because ties are common at this sample size, and an unstated
    rule is a hidden judgement call. Stricter is the defensible default: the gate exists to
    catch bad assets, and in a corpus with many more rejects than accepts, specificity is
    the quantity the data can actually measure.
    """
    best_j = max(p["youden_j"] for p in points)
    return max((p for p in points if p["youden_j"] == best_j), key=lambda p: p["threshold"])


def derive(calibration_rows: list[dict]) -> tuple[dict[str, float], dict[str, dict]]:
    """Thresholds for the gated metrics, from the calibration split alone.

    Takes rows rather than fetching them so it is structurally incapable of reading the
    held-out split. The caller decides what it sees.
    """
    thresholds: dict[str, float] = {}
    detail: dict[str, dict] = {}
    for metric in gate.GATED_METRICS:
        points = sweep(calibration_rows, metric)
        chosen = pick_threshold(points)
        thresholds[metric] = chosen["threshold"]
        detail[metric] = {"chosen": chosen, "sweep": points}
    return thresholds, detail


def evaluate_split(rows: list[dict], thresholds: dict[str, float]) -> dict:
    """Run the real gate across a split and compare it to the human verdicts.

    Calls `gate.evaluate` rather than reimplementing `score >= threshold`, so what gets
    validated is what ships — including the exactly-at-the-boundary rule.

    Note the combined gate is stricter than either metric alone: it requires every gated
    metric to pass, so its specificity is at least each metric's own and its sensitivity at
    most. The per-metric operating points are optima for their own sweep, not for the AND.
    """
    results = []
    for row in rows:
        scores = {m: row[f"{m}_score"] for m in gate.GATED_METRICS}
        result = gate.evaluate(scores, thresholds)
        results.append({
            "sample_id": row["sample_id"],
            # Optional: `mode` (edit vs from-scratch generation) was a demo-app concept
            # and means nothing to a user pointing this at their own folder. Carried
            # through when present because it is useful in the report, never required.
            "mode": row.get("mode"),
            "human": row["verdict"],
            "gate_passed": result.passed,
            "agrees": result.passed == (row["verdict"] == "ACCEPT"),
            **{f"{m}_score": row[f"{m}_score"] for m in gate.GATED_METRICS},
            "lpips_score": row.get("lpips_score"),
        })

    accepts = [r for r in results if r["human"] == "ACCEPT"]
    rejects = [r for r in results if r["human"] == "REJECT"]
    sensitivity = rate(sum(1 for r in accepts if r["gate_passed"]), len(accepts))
    specificity = rate(sum(1 for r in rejects if not r["gate_passed"]), len(rejects))

    # Youden's J for the COMBINED gate — the number the promotion decision rests on.
    # Accuracy would flatter any gate on a corpus this imbalanced (84% rejects), because
    # always answering REJECT scores well without discriminating at all. J is zero for a
    # rule that cannot tell the classes apart, whatever the class balance.
    combined_j = None
    if sensitivity["estimate"] is not None and specificity["estimate"] is not None:
        combined_j = sensitivity["estimate"] + specificity["estimate"] - 1

    return {
        "n": len(results),
        "agreement": rate(sum(1 for r in results if r["agrees"]), len(results)),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "youden_j": combined_j,
        # What a rule that always answers with the majority class would score. Any gate
        # that cannot beat this is not earning its complexity.
        "majority_baseline_agreement": (
            max(len(accepts), len(rejects)) / len(results) if results else None
        ),
        "false_accepts": [r["sample_id"] for r in rejects if r["gate_passed"]],
        "false_rejects": [r["sample_id"] for r in accepts if not r["gate_passed"]],
        "samples": results,
    }
