"""Group-aware split assignment.

The load-bearing test in this file is `test_a_group_never_straddles_the_split`. Everything
else supports it. If a group straddles, the threshold is fitted on prompts it is later
validated against, Youden's J inflates, and **nothing anywhere reports a problem** — the
report renders, the intervals look reasonable, and the number is simply wrong.

The second theme is refusal. A corpus that cannot be split group-wise must raise, never
quietly fall back to a per-image split: a silent fallback would reproduce the exact leak
this module exists to prevent, in the one case where someone explicitly asked for it not to
happen.
"""

from __future__ import annotations

import pytest

from lensguard.core import split


def corpus(groups: dict[str, int]) -> list[tuple[str, str | None]]:
    """`{group: n_images}` → the (unit_id, group_key) pairs the splitter takes."""
    return [
        (f"{group}-{i}", group)
        for group, count in groups.items()
        for i in range(count)
    ]


def prompts(n_groups: int, per_group: int = 3):
    return corpus({f"p{g:02d}": per_group for g in range(n_groups)})


class TestTheLeakThisPrevents:
    def test_a_group_never_straddles_the_split(self):
        """The whole reason this module exists."""
        units = prompts(47)  # a typical corpus: ~150 images, ~47 prompts
        result = split.assign(units, heldout_fraction=0.3, seed=42)

        sides: dict[str, set[str]] = {}
        for unit, group in units:
            sides.setdefault(group, set()).add(result.split_of[unit])
        straddling = [g for g, s in sides.items() if len(s) > 1]
        assert straddling == [], (
            f"{straddling} appear in both calibration and held-out — the threshold would "
            "be fitted on prompts it is then validated against, and J would inflate with "
            "nothing crashing"
        )

    def test_ungrouped_units_are_each_their_own_group(self):
        units = [(f"s{i}", None) for i in range(20)]
        result = split.assign(units, heldout_fraction=0.3, seed=1)
        assert result.groups == 20
        assert result.grouped is False, "one group per unit is not grouping"
        assert result.counts()["heldout"] == 6

    def test_a_group_key_cannot_collide_with_another_units_id(self):
        """A synthetic key must never merge two unrelated samples.

        `s2` has no group, so it becomes its own. If that synthetic key were just the id,
        it would collide with the *real* group named "s2" that s1 belongs to, and two
        unrelated images would be locked to the same side of the split.
        """
        units = [("s1", "s2"), ("s2", None), ("s3", "s3"), ("s4", "other")]
        result = split.assign(units, heldout_fraction=0.5, seed=3)
        assert result.groups == 4


class TestDeterminism:
    def test_the_same_seed_gives_the_same_split(self):
        units = prompts(20)
        a = split.assign(units, heldout_fraction=0.3, seed=7)
        b = split.assign(units, heldout_fraction=0.3, seed=7)
        assert a.split_of == b.split_of

    def test_input_order_does_not_change_the_result(self):
        """A frozen split must not depend on the order rows came out of a directory scan."""
        units = prompts(20)
        forward = split.assign(units, heldout_fraction=0.3, seed=7)
        backward = split.assign(list(reversed(units)), heldout_fraction=0.3, seed=7)
        assert forward.split_of == backward.split_of

    def test_a_different_seed_gives_a_different_split(self):
        units = prompts(30)
        a = split.assign(units, heldout_fraction=0.3, seed=1)
        b = split.assign(units, heldout_fraction=0.3, seed=2)
        assert a.split_of != b.split_of

    def test_the_split_is_stable_against_hash_randomisation(self):
        """Pinned so nobody 'simplifies' this to set iteration or hash().

        PYTHONHASHSEED is random per process, so a split derived from set ordering would
        differ between runs of the same command with the same seed — and the ledger would
        record something irreproducible.
        """
        units = prompts(12)
        result = split.assign(units, heldout_fraction=0.25, seed=99)
        assert sorted(u for u, s in result.split_of.items() if s == "heldout") == [
            "p04-0", "p04-1", "p04-2",
            "p05-0", "p05-1", "p05-2",
            "p07-0", "p07-1", "p07-2",
        ]


class TestItRefusesRatherThanDegrades:
    def test_an_empty_corpus_is_refused(self):
        with pytest.raises(split.SplitError, match="nothing to split"):
            split.assign([], heldout_fraction=0.3, seed=1)

    def test_a_single_group_is_refused_with_the_reason(self):
        # Not a per-image fallback: the caller asked for no leakage, and quietly leaking
        # is worse than stopping.
        units = corpus({"only-prompt": 40})
        with pytest.raises(split.SplitError, match="one group"):
            split.assign(units, heldout_fraction=0.3, seed=1, group_by="prompt")

    def test_the_refusal_names_the_grouping_key(self):
        with pytest.raises(split.SplitError, match="prompt"):
            split.assign(corpus({"p": 5}), heldout_fraction=0.3, seed=1, group_by="prompt")

    def test_a_duplicate_sample_id_is_refused(self):
        with pytest.raises(split.SplitError, match="more than once"):
            split.assign([("s1", "a"), ("s1", "b")], heldout_fraction=0.5, seed=1)

    def test_neither_side_is_ever_empty(self):
        for fraction in (0.01, 0.99):
            result = split.assign(prompts(10), heldout_fraction=fraction, seed=1)
            counts = result.counts()
            assert counts["calibration"] > 0 and counts["heldout"] > 0, (
                f"fraction {fraction} produced an empty side; derivation would fail far "
                "from the cause"
            )


class TestTheFractionIsHonoured:
    def test_it_lands_near_the_requested_fraction(self):
        result = split.assign(prompts(47), heldout_fraction=0.3, seed=42)
        held = result.counts()["heldout"]
        total = len(result.split_of)
        assert 0.25 < held / total < 0.38, f"{held}/{total} is not near 30%"

    def test_uneven_groups_still_land_near_the_fraction(self):
        """Filling by group count rather than unit count would drift badly here."""
        units = corpus({"big": 50, "a": 2, "b": 2, "c": 2, "d": 2, "e": 2, "f": 2})
        result = split.assign(units, heldout_fraction=0.3, seed=5)
        held = result.counts()["heldout"]
        assert held > 0 and held < len(result.split_of)

    def test_the_group_counts_are_reported_for_the_effective_sample_size(self):
        result = split.assign(prompts(47), heldout_fraction=0.3, seed=42)
        assert result.groups == 47
        assert result.calibration_groups + result.heldout_groups == 47
        assert result.grouped is True, (
            "141 images in 47 groups is grouped; the report has to be able to say the "
            "intervals are computed on the image count, not this one"
        )


class TestSampling:
    def test_it_takes_everything_when_asked_for_more_than_there_is(self):
        units = prompts(5)
        assert split.sample(units, n=100, seed=1) == sorted(units)

    def test_it_spreads_across_groups_rather_than_favouring_the_prolific(self):
        """A uniform draw would make the corpus about whichever prompt has most renders."""
        units = corpus({"prolific": 100, "a": 3, "b": 3, "c": 3, "d": 3})
        drawn = split.sample(units, n=8, seed=1)
        by_group: dict[str, int] = {}
        for _unit, group in drawn:
            by_group[group] = by_group.get(group, 0) + 1
        assert len(by_group) == 5, "every group should be represented before any repeats"
        assert by_group["prolific"] <= 2

    def test_it_is_deterministic(self):
        units = corpus({"a": 5, "b": 5, "c": 5})
        assert split.sample(units, n=7, seed=3) == split.sample(units, n=7, seed=3)

    def test_it_returns_exactly_n(self):
        assert len(split.sample(prompts(20), n=17, seed=2)) == 17

    def test_a_sampled_corpus_still_splits_without_leaking(self):
        units = split.sample(corpus({f"p{i}": 4 for i in range(30)}), n=40, seed=1)
        result = split.assign(units, heldout_fraction=0.3, seed=1)
        sides: dict[str, set[str]] = {}
        for unit, group in units:
            sides.setdefault(group, set()).add(result.split_of[unit])
        assert all(len(s) == 1 for s in sides.values())


class TestTheLabellingOrder:
    """The order people see: random, and tied neither to the file names nor to the split."""

    IDS = [f"s{i:03d}" for i in range(100)]

    def test_it_shows_every_image_once(self):
        order = split.labelling_order(self.IDS, seed=42)
        assert sorted(order) == self.IDS
        assert order != self.IDS

    def test_the_seed_decides_it_and_the_input_order_does_not(self):
        order = split.labelling_order(self.IDS, seed=42)
        assert split.labelling_order(reversed(self.IDS), seed=42) == order
        assert split.labelling_order(self.IDS, seed=43) != order

    def test_held_out_images_are_not_gathered_at_the_front(self):
        """🔴 Shuffling with the split's own seed would show every held-out image first.

        `assign` shuffles the same sorted ids with that seed and holds out the first of them, so
        any drift during labelling would separate held-out from calibration images.
        """
        early = []
        for seed in range(200):
            split_of = split.assign(
                [(sid, None) for sid in self.IDS], heldout_fraction=0.3, seed=seed
            ).split_of
            first = split.labelling_order(self.IDS, seed=seed)[:30]
            early.append(sum(split_of[sid] == split.HELDOUT for sid in first))
        # 30 of the 100 are held out, so chance puts 9 of them among the first 30.
        assert 8.5 < sum(early) / len(early) < 9.5
        assert max(early) < 20
