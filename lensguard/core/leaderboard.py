"""Rank candidates by how well each one stands in for human judgement.

Three rules here exist to stop a true number from being misleading:

1. **A candidate is fitted on calibration and read once on held-out.** The threshold comes
   from one split, the score from the other, and nothing here can see both at the same time
   for the same purpose.

2. **Nothing is ranked inside the noise band.** Overlapping intervals prevent automatic
   selection. They do not establish that the candidates perform equally.

3. **The leader's number is optimistic and says so.** Picking the winner *by* its
   held-out result is a selection effect; with N candidates on one split the maximum is
   biased upwards by construction, though the true value can still lie above it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from lensguard.core.derivation import candidate_thresholds, wilson_interval, wilson_interval_cc

#: Recorded in every frozen report, so a file read later states how its J intervals were
#: computed. Reports frozen before this field existed added the two Wilson ends instead.
INTERVAL_METHOD = (
    "Wilson score square-and-add with continuity correction (Newcombe 1998, method 11)"
)


@dataclass(frozen=True)
class Performance:
    """One candidate at one threshold, on one split."""

    n: int
    accepts: int
    rejects: int
    sensitivity: float | None
    specificity: float | None
    youden_j: float | None
    j_low: float | None
    j_high: float | None
    #: Wilson bounds on each component, kept rather than folded away into the J interval —
    #: the ROC dot needs error bars on both axes or it implies a precision it does not have.
    sens_low: float | None = None
    sens_high: float | None = None
    spec_low: float | None = None
    spec_high: float | None = None

    @property
    def beats_chance(self) -> bool:
        """True only when the whole interval sits above zero.

        J at or below zero means no discrimination. A point estimate above zero whose
        interval straddles it has not shown anything, and saying otherwise is how a
        coin flip gets promoted.
        """
        return self.j_low is not None and self.j_low > 0


@dataclass
class Entry:
    candidate: str
    threshold: float
    calibration: Performance
    heldout: Performance
    coverage: int
    total: int
    calibration_curve: list[dict] = field(default_factory=list)
    skipped_reason: str | None = None

    @property
    def applicable(self) -> bool:
        return self.skipped_reason is None


# 🔴 Direction arrives as DATA, from the caller. It used to be a hardcoded set of names
# here — a stopgap noted as such — and before 2026-07-24 it was not represented at all:
# everything was compared with `>=`, so a perfectly separable LPIPS column reported J = 0.0,
# "no better than chance", for a metric that separates the classes exactly.
#
# It is a parameter rather than a lookup because this module must not know what a candidate
# *is*. `core/` is consumed by both the CLI and the server and imports neither the registry
# nor the config; a built-in declares its direction in `candidates/registry.py`, and an
# imported corpus declares it in `lensguard.yaml`. Both resolve to the same plain dict here.


def passes(value: float, threshold: float, ascending: bool) -> bool:
    """Would this score clear the gate?

    The boundary is inclusive in both directions — a score exactly at the threshold passes —
    so the rule a threshold was fitted under is the rule that ships.
    """
    return value >= threshold if ascending else value <= threshold


def _rate(successes: int, n: int) -> float | None:
    return successes / n if n else None


def j_interval(
    hits: int, accepts: int, correct_rejects: int, rejects: int
) -> tuple[float, float, float]:
    """Youden's J with its method 11 interval, for counts with both classes present.

    `measure` explains the method. Kept separate so `prepare` can ask what perfect
    agreement would show with the same calculation the report uses.
    """
    sens, spec = hits / accepts, correct_rejects / rejects
    j = sens + spec - 1
    cs_lo, cs_hi = wilson_interval_cc(hits, accepts)
    cp_lo, cp_hi = wilson_interval_cc(correct_rejects, rejects)
    low = max(-1.0, j - math.sqrt((sens - cs_lo) ** 2 + (spec - cp_lo) ** 2))
    high = min(1.0, j + math.sqrt((cs_hi - sens) ** 2 + (cp_hi - spec) ** 2))
    return j, low, high


def perfect_agreement_beats_chance(accepts: int, rejects: int) -> bool:
    """Whether a metric matching every verdict would show J's interval entirely above zero.

    This is the best any metric can do on these counts, judged by the strict rule of
    `Performance.beats_chance`. Without both classes J is undefined, so nothing can.
    """
    if not accepts or not rejects:
        return False
    return j_interval(accepts, accepts, rejects, rejects)[1] > 0


def largest_inconclusive_j(accepts: int, rejects: int) -> float:
    """The largest J on these counts whose interval still reaches zero.

    Every J above it beats chance, by the strict rule of `Performance.beats_chance`. Some
    lower values can too, because J combines two rates and one J can come from several
    results. It is 1 exactly when `perfect_agreement_beats_chance` is False. Both classes
    must be present, as for `j_interval`.
    """
    largest, correct = 0.0, rejects
    for hits in range(accepts + 1):
        j, low, _ = j_interval(hits, accepts, correct, rejects)
        while low > 0:
            # One more hit never lowers the low end, so `correct` never has to rise again.
            correct -= 1
            j, low, _ = j_interval(hits, accepts, correct, rejects)
        largest = max(largest, j)
    return largest


def heldout_can_beat_chance(total: int) -> bool:
    """Whether some mix of verdicts over `total` held-out images lets perfect agreement beat chance.

    Before labelling in the Studio, only the held-out total is known. The calculation is
    symmetric in the two classes, and balanced mixes come first, so a large enough total
    stops the search at once.
    """
    return any(perfect_agreement_beats_chance(a, total - a) for a in range(total // 2, 0, -1))


def measure(
    rows: list[dict], candidate: str, threshold: float, *, ascending: bool = True
) -> Performance:
    """How one candidate at one threshold agrees with the humans on these rows.

    The J interval is Newcombe's method 11 (1998): square-and-add on continuity-corrected
    Wilson score intervals. Each component gets a score interval rather than a normal
    approximation, because a proportion over a handful of images takes only a few distinct
    values and the normal approximation understates its uncertainty there. The two
    distances from estimate to interval end are combined as the square root of their sum
    of squares: sensitivity and specificity are counted on disjoint images, so their errors
    are independent, and adding the two ends would assume both sit at their worst at once
    (about 99 % coverage under a 95 % label). The continuity correction keeps the
    worst-case coverage near 95 %: without it (method 10, which Shan 2015 recommends for
    the Youden index), a candidate with no skill was called "beats chance" in up to 7 % of
    small, imbalanced held-out splits, the usual case here.

    The per-component bounds kept on the result are the uncorrected Wilson intervals,
    drawn as the ROC error bars.
    """
    from sklearn.metrics import confusion_matrix

    column = f"{candidate}_score"
    scored = [r for r in rows if r.get(column) is not None]
    actual = [r["verdict"] == "ACCEPT" for r in scored]
    predicted = [passes(r[column], threshold, ascending) for r in scored]
    matrix = confusion_matrix(actual, predicted, labels=[False, True])
    (correct_rejects, false_positives), (misses, hits) = matrix.tolist()
    accepts = hits + misses
    rejects = correct_rejects + false_positives
    sens = _rate(hits, accepts)
    spec = _rate(correct_rejects, rejects)

    j = j_low = j_high = None
    s_lo = s_hi = p_lo = p_hi = None
    if sens is not None and spec is not None:
        s_lo, s_hi = wilson_interval(hits, accepts)
        p_lo, p_hi = wilson_interval(correct_rejects, rejects)
        j, j_low, j_high = j_interval(hits, accepts, correct_rejects, rejects)

    return Performance(
        n=len(scored),
        accepts=accepts,
        rejects=rejects,
        sensitivity=sens,
        specificity=spec,
        youden_j=j,
        j_low=j_low,
        j_high=j_high,
        sens_low=s_lo,
        sens_high=s_hi,
        spec_low=p_lo,
        spec_high=p_hi,
    )


def roc_points(
    rows: list[dict], candidate: str, *, ascending: bool = True
) -> list[dict]:
    """Every operating point this candidate can actually reach on these rows.

    One entry per achievable threshold: `(fpr, tpr, threshold, youden_j)`. This is the
    *calibration* curve — the set of trade-offs we swept before choosing one.

    🔴 There is deliberately no held-out curve. Sweeping thresholds on held-out data is the
    self-deception the split exists to prevent, so held-out contributes exactly one point:
    the fitted threshold, read once. The asymmetry of the picture is the methodology.

    Points are the real achievable ones and nothing between them is invented — at n≈70 with
    11 accepts this is a staircase of roughly a dozen steps, and drawing it as a smooth
    curve would imply a resolution the corpus does not have.
    """
    curve, _ = _calibration(rows, candidate, ascending)
    return curve


def _calibration(
    rows: list[dict], candidate: str, ascending: bool
) -> tuple[list[dict], float | None]:
    from sklearn.metrics import roc_curve

    column = f"{candidate}_score"
    scored = [r for r in rows if r.get(column) is not None]
    actual = [r["verdict"] == "ACCEPT" for r in scored]
    positives = sum(actual)
    negatives = len(actual) - positives
    if not positives or not negatives:
        return [], None

    # Negation turns a distance into a higher-is-better score without losing precision.
    direction = 1 if ascending else -1
    scores = [direction * r[column] for r in scored]
    fprs, tprs, _ = roc_curve(actual, scores, drop_intermediate=False)
    cuts = reversed(candidate_thresholds(scores))

    # The curve starts with the strictest cut. All points share the denominator
    # positives * negatives, so comparing integer numerators preserves exact ties.
    points = []
    best_numerator = best_threshold = None
    for fpr, tpr, cut in zip(fprs.tolist(), tprs.tolist(), cuts, strict=True):
        threshold = direction * cut
        hits = round(tpr * positives)
        false_positives = round(fpr * negatives)
        numerator = hits * negatives - false_positives * positives
        if best_numerator is None or numerator > best_numerator:
            best_numerator = numerator
            best_threshold = threshold
        points.append(
            {"fpr": fpr, "tpr": tpr, "threshold": threshold, "youden_j": tpr - fpr}
        )
    return points, best_threshold


def fit_threshold(
    rows: list[dict], candidate: str, *, ascending: bool = True
) -> float | None:
    """The threshold maximising Youden's J on these rows. None if a class is absent.

    Ties break toward the stricter threshold. For a similarity this is the higher
    threshold, for a distance it is the *lower* one. Both mean "harder to pass".
    """
    _, threshold = _calibration(rows, candidate, ascending)
    return threshold


def build(
    calibration: list[dict],
    heldout: list[dict],
    candidates: list[str],
    directions: dict[str, bool],
) -> list[Entry]:
    """Fit each candidate on calibration and read it once on held-out, in the given order.

    Nothing is ranked or chosen. The order is the one the researcher configured.

    Every candidate must have scored every image, and each split must hold both verdicts;
    otherwise this raises `ValueError` rather than rank. A J computed over a subset is not
    comparable to the others, and J is undefined without both verdicts. The CLI checks both
    before scoring is read, with a message that says how to fix the project; this is the
    invariant behind that check.

    `directions` is required rather than defaulted. A default would mean a caller that
    forgot it silently got higher-is-better for everything, which is exactly the bug that
    made a separable LPIPS column read as chance — and it would fail nowhere, in a number
    that looks plausible.
    """
    for split, rows in (("calibration", calibration), ("held-out", heldout)):
        verdicts = {r["verdict"] for r in rows}
        if verdicts != {"ACCEPT", "REJECT"}:
            raise ValueError(f"the {split} split needs both accepted and rejected images")
    total = len(calibration) + len(heldout)
    for candidate in candidates:
        column = f"{candidate}_score"
        coverage = sum(1 for r in calibration + heldout if r.get(column) is not None)
        if coverage < total:
            raise ValueError(f"{candidate} scored {coverage} of {total} images")

    entries: list[Entry] = []
    for candidate in candidates:
        ascending = directions[candidate]
        # Both verdicts are present and every row is scored, so a threshold always exists.
        curve, threshold = _calibration(calibration, candidate, ascending)
        assert threshold is not None
        entries.append(
            Entry(
                candidate=candidate,
                threshold=threshold,
                calibration_curve=curve,
                calibration=measure(calibration, candidate, threshold, ascending=ascending),
                heldout=measure(heldout, candidate, threshold, ascending=ascending),
                coverage=total,
                total=total,
            )
        )

    return entries

