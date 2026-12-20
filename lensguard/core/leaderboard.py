"""Rank candidates by how well each one stands in for human judgement.

Three rules here exist to stop a true number from being misleading:

1. **A candidate is fitted on calibration and read once on held-out.** The threshold comes
   from one split, the score from the other, and nothing here can see both at the same time
   for the same purpose.

2. **Nothing is ranked inside the noise band.** When two intervals overlap, the honest
   answer is that this much data cannot separate them, and the report gives a rough order
   of magnitude of the labels that might. Ordering them anyway invents a precision the corpus does not have.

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
    ties_with: list[str] = field(default_factory=list)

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
        j = sens + spec - 1
        s_lo, s_hi = wilson_interval(hits, accepts)
        p_lo, p_hi = wilson_interval(correct_rejects, rejects)
        cs_lo, cs_hi = wilson_interval_cc(hits, accepts)
        cp_lo, cp_hi = wilson_interval_cc(correct_rejects, rejects)
        j_low = max(-1.0, j - math.sqrt((sens - cs_lo) ** 2 + (spec - cp_lo) ** 2))
        j_high = min(1.0, j + math.sqrt((cs_hi - sens) ** 2 + (cp_hi - spec) ** 2))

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
    the chosen threshold, read once. The asymmetry of the picture is the methodology.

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
    """Fit each candidate on calibration, read it once on held-out, and rank.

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

    ranked = sorted(entries, key=lambda e: e.heldout.youden_j, reverse=True)
    _mark_ties(ranked)
    return ranked


def _mark_ties(entries: list[Entry]) -> None:
    """Flag every pair whose held-out intervals overlap."""
    usable = [
        e
        for e in entries
        if e.applicable and e.heldout.youden_j is not None
    ]
    for a in usable:
        for b in usable:
            if a is b:
                continue
            if a.heldout.j_low <= b.heldout.j_high and b.heldout.j_low <= a.heldout.j_high:
                a.ties_with.append(b.candidate)


def selection_effect(entries: list[Entry], n_heldout: int) -> str | None:
    """The disclosure. None when there was no choice to make.

    With one candidate there is no selection, so claiming one would be theatre in the
    opposite direction — a warning that fires when nothing happened teaches users to
    ignore warnings.
    """
    usable = [
        e for e in entries
        if e.applicable and e.heldout.youden_j is not None
    ]
    if len(usable) < 2:
        return None
    leader = usable[0]
    return (
        f"{len(usable)} candidates were scored on the same {n_heldout} held-out images and "
        f"the highest observed result was {leader.candidate} at "
        f"J = {leader.heldout.youden_j:+.2f}. This estimate may be optimistic because it was the "
        f"highest of {len(usable)} results on these images."
    )


def rough_label_scale(needed: float) -> str:
    """Turn a planning calculation into the coarse scale the evidence supports."""
    if needed < 100:
        return "dozens"
    if needed < 1_000:
        return "hundreds"
    if needed < 10_000:
        return "several thousand"
    if needed < 100_000:
        return "tens of thousands"
    if needed < 1_000_000:
        return "hundreds of thousands"
    return "millions"


def labels_needed_to_separate(entries: list[Entry]) -> str | None:
    """A rough scale of extra labels that might resolve the leader's ties.

    Interval width scales roughly as 1/sqrt(n), so halving it takes about four times the
    data. The assumptions are too strong for an exact count, so only the order of magnitude
    leaves this function; exposing the intermediate number would imply certainty we do not
    have.
    """
    usable = [
        e for e in entries
        if e.applicable and e.heldout.youden_j is not None
    ]
    if not usable or not usable[0].ties_with:
        return None
    leader = usable[0]
    gaps = [
        abs(leader.heldout.youden_j - e.heldout.youden_j)
        for e in usable[1:]
        if e.candidate in leader.ties_with and e.heldout.youden_j is not None
    ]
    closest = min((g for g in gaps if g > 0), default=None)
    if closest is None:
        return None
    width = leader.heldout.j_high - leader.heldout.j_low
    factor = (width / closest) ** 2
    needed = max(25, leader.heldout.n * (factor - 1))
    return rough_label_scale(needed)
