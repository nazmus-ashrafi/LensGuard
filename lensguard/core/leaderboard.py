"""Rank candidates by how well each one stands in for human judgement.

`derivation.evaluate_split` measures the *combined* gate — every gated metric must pass.
That is the right question for a promotion decision and the wrong one for a bake-off,
where each candidate has to be judged on its own. This module answers the second question.

Three rules here exist to stop a true number from being misleading:

1. **A candidate is fitted on calibration and read once on held-out.** The threshold comes
   from one split, the score from the other, and nothing here can see both at the same time
   for the same purpose.

2. **Nothing is ranked inside the noise band.** When two intervals overlap, the honest
   answer is that this much data cannot separate them, and the report says how many more
   labels would. Ordering them anyway invents a precision the corpus does not have.

3. **The leader's number is an upper bound and says so.** Picking the winner *by* its
   held-out result is a selection effect; with N candidates on one split the maximum is
   optimistic by construction.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from lensguard.core.derivation import candidate_thresholds, wilson_interval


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
    skipped_reason: str | None = None
    ties_with: list[str] = field(default_factory=list)
    #: Set on the composite row: the candidates it conjoins. Empty for a real candidate.
    components: list[str] = field(default_factory=list)

    @property
    def applicable(self) -> bool:
        return self.skipped_reason is None

    @property
    def is_composite(self) -> bool:
        return bool(self.components)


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

    The J interval is built from the Wilson bounds of its two components rather than by a
    normal approximation. That is deliberately **conservative** — it is at least as wide as
    the true interval — because at these sample sizes (five accepts in our own held-out
    split) a normal approximation on a proportion that can only take six distinct values
    understates the uncertainty, and understating uncertainty is the one direction this
    product must never err in.
    """
    column = f"{candidate}_score"
    scored = [r for r in rows if r.get(column) is not None]
    accepts = [r for r in scored if r["verdict"] == "ACCEPT"]
    rejects = [r for r in scored if r["verdict"] == "REJECT"]

    hits = sum(1 for r in accepts if passes(r[column], threshold, ascending))
    correct_rejects = sum(1 for r in rejects if not passes(r[column], threshold, ascending))
    sens = _rate(hits, len(accepts))
    spec = _rate(correct_rejects, len(rejects))

    j = j_low = j_high = None
    s_lo = s_hi = p_lo = p_hi = None
    if sens is not None and spec is not None:
        j = sens + spec - 1
        s_lo, s_hi = wilson_interval(hits, len(accepts))
        p_lo, p_hi = wilson_interval(correct_rejects, len(rejects))
        j_low, j_high = s_lo + p_lo - 1, s_hi + p_hi - 1

    return Performance(
        n=len(scored),
        accepts=len(accepts),
        rejects=len(rejects),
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
    column = f"{candidate}_score"
    scored = [r for r in rows if r.get(column) is not None]
    accepts = [r[column] for r in scored if r["verdict"] == "ACCEPT"]
    rejects = [r[column] for r in scored if r["verdict"] == "REJECT"]
    if not accepts or not rejects:
        return []

    points = []
    for threshold in candidate_thresholds(accepts + rejects):
        tpr = sum(1 for s in accepts if passes(s, threshold, ascending)) / len(accepts)
        fpr = sum(1 for s in rejects if passes(s, threshold, ascending)) / len(rejects)
        points.append(
            {"fpr": fpr, "tpr": tpr, "threshold": threshold, "youden_j": tpr - fpr}
        )
    # Left-to-right so the staircase draws in order; ties on fpr resolved by tpr.
    points.sort(key=lambda p: (p["fpr"], p["tpr"]))
    return points


def fit_threshold(
    rows: list[dict], candidate: str, *, ascending: bool = True
) -> float | None:
    """The threshold maximising Youden's J on these rows. None if a class is absent.

    Ties break toward the **stricter** threshold, matching `derivation.pick_threshold` — ties
    are common at this sample size and an unstated tie-break is a hidden judgement. Note that
    "stricter" flips with direction: for a higher-is-better metric it is the *higher*
    threshold, for a distance it is the *lower* one. Both mean "harder to pass".
    """
    column = f"{candidate}_score"
    scored = [r for r in rows if r.get(column) is not None]
    accepts = [r[column] for r in scored if r["verdict"] == "ACCEPT"]
    rejects = [r[column] for r in scored if r["verdict"] == "REJECT"]
    if not accepts or not rejects:
        return None

    best_j, best_threshold = None, None
    for threshold in candidate_thresholds(accepts + rejects):
        sens = sum(1 for s in accepts if passes(s, threshold, ascending)) / len(accepts)
        spec = sum(1 for s in rejects if not passes(s, threshold, ascending)) / len(rejects)
        j = sens + spec - 1
        stricter = (
            best_threshold is not None
            and (threshold > best_threshold if ascending else threshold < best_threshold)
        )
        if best_j is None or j > best_j or (j == best_j and stricter):
            best_j, best_threshold = j, threshold
    return best_threshold


def build(
    calibration: list[dict],
    heldout: list[dict],
    candidates: list[str],
    directions: dict[str, bool],
    *,
    min_coverage: float = 0.5,
) -> list[Entry]:
    """Fit each candidate on calibration, read it once on held-out, and rank.

    A candidate that could only score part of the corpus is **reported as skipped with its
    reason**, never silently ranked on whatever subset it happened to cover — a J computed
    over a different set of images is not comparable to the others.

    `directions` is required rather than defaulted. A default would mean a caller that
    forgot it silently got higher-is-better for everything, which is exactly the bug that
    made a separable LPIPS column read as chance — and it would fail nowhere, in a number
    that looks plausible.
    """
    total = len(calibration) + len(heldout)
    entries: list[Entry] = []

    for candidate in candidates:
        column = f"{candidate}_score"
        ascending = directions[candidate]
        coverage = sum(1 for r in calibration + heldout if r.get(column) is not None)
        threshold = fit_threshold(calibration, candidate, ascending=ascending)

        reason = None
        if coverage == 0:
            reason = "no scores recorded"
        elif coverage < total * min_coverage:
            missing = round(100 * (1 - coverage / total))
            reason = f"only {coverage}/{total} samples scored — {missing}% of the set has none"
        elif threshold is None:
            reason = "calibration split has only one class, so no threshold can be fitted"

        entries.append(
            Entry(
                candidate=candidate,
                threshold=threshold if threshold is not None else float("nan"),
                calibration=measure(
                    calibration, candidate, threshold or 0.0, ascending=ascending
                ),
                heldout=measure(heldout, candidate, threshold or 0.0, ascending=ascending),
                coverage=coverage,
                total=total,
                skipped_reason=reason,
            )
        )

    ranked = sorted(
        entries,
        key=lambda e: (e.applicable, e.heldout.youden_j if e.heldout.youden_j is not None else -9),
        reverse=True,
    )
    _mark_ties(ranked)
    return ranked


COMPOSITE_NAME = "all of them"


def measure_composite(
    rows: list[dict], thresholds: dict[str, float], directions: dict[str, bool]
) -> tuple[Performance, int]:
    """The AND of several candidates: a sample passes only if every one passes.

    Returns `(performance, coverage)`. A sample missing *any* component's score is excluded
    rather than failed — the conjunction is undefined for it, and treating undefined as
    failure would quietly inflate specificity on a reject-heavy corpus.
    """
    columns = [f"{c}_score" for c in thresholds]
    scored = [r for r in rows if all(r.get(col) is not None for col in columns)]

    def all_pass(row: dict) -> bool:
        # Each component keeps its own direction — a conjunction of a similarity and a
        # distance is perfectly legitimate and must not be evaluated with one rule.
        return all(
            passes(row[f"{c}_score"], t, directions[c]) for c, t in thresholds.items()
        )

    accepts = [r for r in scored if r["verdict"] == "ACCEPT"]
    rejects = [r for r in scored if r["verdict"] == "REJECT"]

    hits = sum(1 for r in accepts if all_pass(r))
    correct_rejects = sum(1 for r in rejects if not all_pass(r))
    sens = _rate(hits, len(accepts))
    spec = _rate(correct_rejects, len(rejects))

    j = j_low = j_high = None
    if sens is not None and spec is not None:
        j = sens + spec - 1
        s_lo, s_hi = wilson_interval(hits, len(accepts))
        p_lo, p_hi = wilson_interval(correct_rejects, len(rejects))
        j_low, j_high = s_lo + p_lo - 1, s_hi + p_hi - 1

    return (
        Performance(
            n=len(scored),
            accepts=len(accepts),
            rejects=len(rejects),
            sensitivity=sens,
            specificity=spec,
            youden_j=j,
            j_low=j_low,
            j_high=j_high,
        ),
        len(scored),
    )


def composite(
    entries: list[Entry],
    calibration: list[dict],
    heldout: list[dict],
    directions: dict[str, bool],
) -> Entry | None:
    """The conjunction of every usable candidate, measured but **not fitted**.

    This is the rule a pipeline would actually deploy given two working metrics — "it has
    to pass both" — and it is the shape the demo app's own published −0.052 was measured
    on, so leaving it out meant this tool could not reproduce its own headline number.

    🔴 **It is measured at the operating point its components chose independently, which is
    not the optimum for the conjunction.** Each threshold maximises its own Youden's J; the
    AND of two individually-optimal thresholds is generally not the best AND. Reporting it
    as though it were fitted would overstate it.

    We do not fit it jointly, deliberately. A 2D sweep over ~70 × 70 threshold pairs against
    11 accepts would find a corner of that space separating the calibration set perfectly
    and generalising to nothing — and at N candidates the grid is 70^N. The unfitted
    measurement is the honest one available at this sample size.

    None when fewer than two candidates are usable: the conjunction of one thing is itself.
    """
    usable = [e for e in entries if e.applicable and not e.is_composite]
    if len(usable) < 2:
        return None

    thresholds = {e.candidate: e.threshold for e in usable}
    cal, _ = measure_composite(calibration, thresholds, directions)
    held, coverage = measure_composite(heldout, thresholds, directions)

    return Entry(
        candidate=COMPOSITE_NAME,
        threshold=float("nan"),
        calibration=cal,
        heldout=held,
        coverage=coverage,
        total=len(calibration) + len(heldout),
        components=[e.candidate for e in usable],
    )


def _mark_ties(entries: list[Entry]) -> None:
    """Flag every pair whose held-out intervals overlap — they cannot be ordered.

    The composite is excluded: it is not competing for the same job, and marking it as
    tying with its own components would be noise — it is built out of them.
    """
    usable = [
        e
        for e in entries
        if e.applicable and not e.is_composite and e.heldout.youden_j is not None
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
        if e.applicable and not e.is_composite and e.heldout.youden_j is not None
    ]
    if len(usable) < 2:
        return None
    leader = usable[0]
    return (
        f"{len(usable)} candidates were scored on the same {n_heldout} held-out images and "
        f"the highest observed result was {leader.candidate} at "
        f"J = {leader.heldout.youden_j:+.2f}. That number is an upper bound, not an estimate."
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
        if e.applicable and not e.is_composite and e.heldout.youden_j is not None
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
