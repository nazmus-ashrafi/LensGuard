"""Assigning the calibration / held-out split. Frozen once, never recomputed.

🔴 **Whole groups move together, and that is the entire point of this module.**

A typical corpus samples 150 images across ~47 distinct prompts — about three
images per prompt. Assign the split per image and the same prompt lands in both halves: the
threshold is fitted on prompts it is later validated against, and **Youden's J inflates
silently**. Nothing crashes. The number simply stops meaning what it says, which is the
exact leakage the held-out split exists to prevent.

Two properties this has to have, and both are tested:

- **Deterministic.** The same units and the same seed give the same split, on any machine
  and any Python version. `random.Random(seed)` over a sorted list, never set iteration
  order or `hash()`, which is salted per process.
- **Honest about failure.** A corpus that cannot be split group-wise gets an exception with
  a reason, never a quietly degraded per-image split. Silently falling back would reproduce
  the exact bug this module exists to prevent, in the one situation where someone asked for
  it not to happen.

There is no class stratification here, and there cannot be: at `prepare` time **nothing is
labelled yet**. Balancing accepts against rejects across the split is not a thing this can
attempt, and a corpus that comes out one-sided is a fact the Label screen's class-balance
warning reports later.
"""

from __future__ import annotations

import random
from collections.abc import Iterable
from dataclasses import dataclass

CALIBRATION = "calibration"
HELDOUT = "heldout"


class SplitError(Exception):
    """The corpus cannot be split as asked, with a reason a human can act on."""


@dataclass(frozen=True)
class Assignment:
    """A frozen split, with everything needed to state what was done and why.

    `groups` is carried because it is the **effective sample size**. 150 images across 47
    prompts is much closer to n=47 than n=150 for the purpose of a confidence interval, and
    a report that shows an interval computed on 150 without saying so overstates its own
    precision. The interval maths is deliberately unchanged (cluster-robust intervals are
    v2); this number is what lets the report say so out loud.
    """

    split_of: dict[str, str]
    group_of: dict[str, str]
    group_by: str | None
    seed: int
    heldout_fraction: float
    groups: int
    calibration_groups: int
    heldout_groups: int

    @property
    def grouped(self) -> bool:
        """True when grouping actually merged anything — one group per unit is not grouped."""
        return self.groups < len(self.split_of)

    def counts(self) -> dict[str, int]:
        out = {CALIBRATION: 0, HELDOUT: 0}
        for split in self.split_of.values():
            out[split] += 1
        return out


def assign(
    units: Iterable[tuple[str, str | None]],
    *,
    heldout_fraction: float,
    seed: int,
    group_by: str | None = None,
) -> Assignment:
    """Split `(unit_id, group_key)` pairs into calibration and held-out.

    A `None` group key means the unit is its own group, which is the ungrouped case and the
    correct default: with no declared grouping, every image is independent.

    Groups are shuffled and then taken until the held-out target is met **by unit count**,
    not by group count. Groups differ in size, so filling by group would drift away from
    the requested fraction whenever sizes are uneven — which is exactly when it matters.
    """
    pairs = sorted(units)
    if not pairs:
        raise SplitError("there is nothing to split — no samples were found.")

    ids = [unit for unit, _ in pairs]
    if len(set(ids)) != len(ids):
        duplicate = next(u for u in ids if ids.count(u) > 1)
        raise SplitError(f"sample id {duplicate!r} appears more than once.")

    # A unit with no key is its own group. Prefixed so a real key can never collide with a
    # synthetic one — a group literally named after another sample's id would silently
    # merge two units that have nothing to do with each other.
    group_of = {unit: (key if key else f"\0unit:{unit}") for unit, key in pairs}

    members: dict[str, list[str]] = {}
    for unit in ids:
        members.setdefault(group_of[unit], []).append(unit)

    groups = sorted(members)
    if len(groups) < 2:
        raise SplitError(
            f"every sample shares one group{f' ({group_by})' if group_by else ''}, so "
            "there is no way to hold data out without holding all of it out. Group by "
            "something with more than one distinct value, or remove `split.group_by`."
        )

    target = round(len(ids) * heldout_fraction)
    # At least one unit each side even at an extreme fraction: a split with an empty half
    # cannot be validated against, and returning one would push the failure downstream to
    # derivation, where the cause is far less obvious.
    target = max(1, min(target, len(ids) - 1))

    shuffled = list(groups)
    random.Random(seed).shuffle(shuffled)

    # Taking whole groups overshoots or undershoots the target; that is the price of not
    # leaking, and it is the right price. What is never acceptable is an empty side, so the
    # last group is left behind unconditionally — at an extreme fraction the answer is the
    # closest achievable split, not a refusal. Both sides are therefore non-empty by
    # construction: there are at least two groups, this loop takes at least one (target is
    # at least 1), and it can never take the last.
    heldout: set[str] = set()
    held = 0
    for group in shuffled:
        if held >= target or len(heldout) == len(groups) - 1:
            break
        heldout.add(group)
        held += len(members[group])

    split_of = {
        unit: (HELDOUT if group_of[unit] in heldout else CALIBRATION) for unit in ids
    }
    return Assignment(
        split_of=split_of,
        group_of={unit: key for unit, key in pairs if key},
        group_by=group_by,
        seed=seed,
        heldout_fraction=heldout_fraction,
        groups=len(groups),
        calibration_groups=len(groups) - len(heldout),
        heldout_groups=len(heldout),
    )


def sample(
    units: Iterable[tuple[str, str | None]],
    *,
    n: int,
    seed: int,
) -> list[tuple[str, str | None]]:
    """Take `n` units, spread across groups as evenly as the corpus allows.

    A typical project samples 150 images stratified across 47 distinct prompts — the
    stratification is
    across *groups*, not classes, because at this point nothing is labelled. Taking a
    uniform random 150 would over-represent whichever prompts happen to have more renders,
    and the corpus would quietly stop being about the prompts and start being about the
    prolific ones.

    Round-robin over shuffled groups: every group contributes its first unit before any
    contributes a second.
    """
    pairs = sorted(units)
    if n >= len(pairs):
        return pairs

    members: dict[str, list[str]] = {}
    for unit, key in pairs:
        members.setdefault(key or f"\0unit:{unit}", []).append(unit)

    rng = random.Random(seed)
    groups = sorted(members)
    rng.shuffle(groups)
    for group in groups:
        rng.shuffle(members[group])

    taken: list[str] = []
    depth = 0
    while len(taken) < n:
        added = False
        for group in groups:
            if depth < len(members[group]):
                taken.append(members[group][depth])
                added = True
                if len(taken) == n:
                    break
        if not added:
            break  # every group exhausted
        depth += 1

    keep = set(taken)
    # Returned in the input's sorted order rather than draw order: the split that follows
    # sorts anyway, and a stable order makes the result diffable between runs.
    return [(unit, key) for unit, key in pairs if unit in keep]


def labelling_order(units: Iterable[str], *, seed: int) -> list[str]:
    """The order in which images are shown for labelling, drawn once at `prepare`.

    File names often follow a pattern, one photograph or one model after another, and a
    person's standard moves while labelling. In file order that movement settles on particular
    images and reads as a difference between them.

    🔴 The order has a random stream of its own. `assign` shuffles the same sorted ids with
    `Random(seed)` and holds out the first of them, so sharing that stream would show every
    held-out image first.
    """
    order = sorted(units)
    random.Random(f"label order {seed}").shuffle(order)
    return order
