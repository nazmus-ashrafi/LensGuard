"""Reads and writes over the ledger.

The load-bearing cases are the ones where a wrong answer is silent: an undo that still
counts as a verdict, a stale label winning over a newer one, or a candidate's partial
coverage being averaged away instead of reported.
"""

from __future__ import annotations

import pytest

from lensguard.ledger import db, store


@pytest.fixture
def conn(tmp_path):
    with db.open_ledger(tmp_path / "lensguard.db") as c:
        store.set_project(c, "test")
        yield c


def sample(conn, sid, split="calibration", **scores):
    store.add_sample(conn, sid, split, f"images/{sid}.png", prompt="a prompt")
    for candidate, value in scores.items():
        store.add_score(conn, sid, candidate, value)


class TestProvenanceMetadata:
    """The schemaless per-sample blob — generation model, seed, source, raw rating."""

    def test_metadata_round_trips_through_split_rows(self, conn):
        store.add_sample(
            conn, "s1", "calibration", "images/s1.png",
            metadata={"method": "ip_adapter", "seed": "42"},
        )
        store.add_label(conn, "s1", "accept", provenance=store.STUDIO, scores_were_blind=True)
        assert store.rows_for_split(conn, "calibration")[0]["metadata"] == {
            "method": "ip_adapter", "seed": "42",
        }

    def test_no_metadata_reads_as_an_empty_dict_not_none(self, conn):
        # An absent blob and an empty one are the same absence — the UI iterates it either way.
        store.add_sample(conn, "s1", "calibration", "images/s1.png")
        store.add_label(conn, "s1", "accept", provenance=store.STUDIO, scores_were_blind=True)
        assert store.rows_for_split(conn, "calibration")[0]["metadata"] == {}


class TestLabelsAreAppendOnlyAndLatestWins:
    def test_a_relabel_supersedes_without_deleting(self, conn):
        sample(conn, "s1", clip=0.5)
        store.add_label(conn, "s1", "accept", provenance=store.STUDIO, scores_were_blind=True)
        store.add_label(conn, "s1", "reject", provenance=store.STUDIO, scores_were_blind=True)

        assert store.latest_labels(conn)["s1"]["verdict"] == "reject"
        history = conn.execute("SELECT COUNT(*) c FROM labels WHERE sample_id='s1'").fetchone()
        assert history["c"] == 2, "the earlier verdict must remain in the history"

    def test_an_undo_reads_back_as_no_verdict(self, conn):
        sample(conn, "s1", clip=0.5)
        store.add_label(conn, "s1", "accept", provenance=store.STUDIO, scores_were_blind=True)
        store.add_label(conn, "s1", None, provenance=store.STUDIO, scores_were_blind=True)  # U

        assert store.latest_labels(conn)["s1"]["verdict"] is None
        assert store.counts(conn)["labelled"] == 0, (
            "an undone sample must count as unlabelled, or the progress bar lies"
        )

    def test_an_undone_sample_is_excluded_from_derivation_rows(self, conn):
        sample(conn, "s1", clip=0.5)
        store.add_label(conn, "s1", "accept", provenance=store.STUDIO, scores_were_blind=True)
        store.add_label(conn, "s1", None, provenance=store.STUDIO, scores_were_blind=True)
        assert store.rows_for_split(conn, "calibration") == [], (
            "a threshold fitted to a verdict the human withdrew is fitted to nothing"
        )

    def test_relabelling_after_an_undo_works(self, conn):
        sample(conn, "s1", clip=0.5)
        store.add_label(conn, "s1", "accept", provenance=store.STUDIO, scores_were_blind=True)
        store.add_label(conn, "s1", None, provenance=store.STUDIO, scores_were_blind=True)
        store.add_label(conn, "s1", "reject", provenance=store.STUDIO, scores_were_blind=True)
        assert store.latest_labels(conn)["s1"]["verdict"] == "reject"


class TestRowsForSplit:
    def test_long_scores_are_widened_for_derivation(self, conn):
        sample(conn, "s1", clip=0.31, dino=0.82)
        store.add_label(conn, "s1", "accept", provenance=store.STUDIO, scores_were_blind=True)
        (row,) = store.rows_for_split(conn, "calibration")
        assert row["clip_score"] == 0.31
        assert row["dino_score"] == 0.82

    def test_verdicts_are_uppercased_at_this_boundary(self, conn):
        sample(conn, "s1", clip=0.3)
        store.add_label(conn, "s1", "accept", provenance=store.STUDIO, scores_were_blind=True)
        assert store.rows_for_split(conn, "calibration")[0]["verdict"] == "ACCEPT"

    def test_unlabelled_samples_are_excluded(self, conn):
        sample(conn, "s1", clip=0.3)
        assert store.rows_for_split(conn, "calibration") == []

    def test_splits_do_not_leak_into_each_other(self, conn):
        sample(conn, "cal1", "calibration", clip=0.3)
        sample(conn, "ho1", "heldout", clip=0.4)
        for sid in ("cal1", "ho1"):
            store.add_label(conn, sid, "accept", provenance=store.STUDIO, scores_were_blind=True)

        cal = store.rows_for_split(conn, "calibration")
        assert [r["sample_id"] for r in cal] == ["cal1"], (
            "held-out rows reaching the calibration set would fit the threshold to the "
            "very data meant to validate it"
        )

    def test_a_missing_score_leaves_the_key_absent_rather_than_zero(self, conn):
        sample(conn, "s1", clip=0.3)  # no lpips
        store.add_label(conn, "s1", "accept", provenance=store.STUDIO, scores_were_blind=True)
        row = store.rows_for_split(conn, "calibration")[0]
        assert "lpips_score" not in row, (
            "defaulting a missing score to 0.0 would silently invent a measurement"
        )


def test_an_imported_score_cannot_be_overwritten_from_another_source(conn):
    store.add_sample(conn, "s", "calibration", "a.png")
    store.add_score(conn, "s", "clip", 0.5, origin=store.IMPORTED, source="Lab A")
    with pytest.raises(ValueError, match="another source"):
        store.add_score(conn, "s", "clip", 0.7, origin=store.IMPORTED, source="Lab B")
    scores = conn.execute("SELECT candidate, value FROM scores WHERE sample_id='s'")
    assert dict(scores) == {"clip": 0.5}
    assert store.score_provenance(conn)["clip"]["source"] == "Lab A"


class TestCoverageIsReportedNotAssumed:
    def test_partial_coverage_is_visible(self, conn):
        sample(conn, "s1", clip=0.3, lpips=0.1)
        sample(conn, "s2", clip=0.4)
        sample(conn, "s3", clip=0.5)
        assert store.coverage(conn) == {"clip": 3, "lpips": 1}

    def test_candidates_present_is_stable(self, conn):
        sample(conn, "s1", dino=0.8, clip=0.3)
        assert store.candidates_present(conn) == ["clip", "dino"]


class TestCounts:
    def test_headline_numbers(self, conn):
        sample(conn, "c1", "calibration", clip=0.3)
        sample(conn, "c2", "calibration", clip=0.4)
        sample(conn, "h1", "heldout", clip=0.5)
        store.add_label(conn, "c1", "accept", provenance=store.STUDIO, scores_were_blind=True)
        store.add_label(conn, "c2", "reject", provenance=store.STUDIO, scores_were_blind=True)

        c = store.counts(conn)
        assert c["samples"] == 3
        assert c["labelled"] == 2
        assert c["splits"] == {"calibration": 2, "heldout": 1}
        assert c["verdicts"] == {"accept": 1, "reject": 1}

    def test_blindness_is_tracked_and_one_sighted_label_taints_the_report(self, conn):
        sample(conn, "s1", clip=0.3)
        sample(conn, "s2", clip=0.4)
        store.add_label(conn, "s1", "accept", provenance=store.STUDIO, scores_were_blind=True)
        store.add_label(conn, "s2", "reject", provenance=store.STUDIO, scores_were_blind=False)
        assert store.counts(conn)["all_labels_blind"] is False, (
            "one label made while a score was visible is enough to make the derivation "
            "circular; the report must be able to say so"
        )


class TestLabelProvenance:
    """Who collected a verdict, and what may honestly be claimed about it as a result."""

    def test_provenance_is_reported_per_project(self, conn):
        sample(conn, "s1", clip=0.3)
        sample(conn, "s2", clip=0.4)
        store.add_label(conn, "s1", "accept", provenance=store.IMPORTED, scores_were_blind=False)
        assert store.counts(conn)["label_provenance"] == "imported"
        store.add_label(conn, "s2", "reject", provenance=store.STUDIO, scores_were_blind=True)
        assert store.counts(conn)["label_provenance"] == "mixed"

    def test_an_unlabelled_project_claims_nothing(self, conn):
        sample(conn, "s1", clip=0.3)
        assert store.counts(conn)["label_provenance"] is None

    def test_imported_labels_do_not_raise_the_circularity_alarm(self, conn):
        """The bug this fixes, from the other side.

        An imported verdict carries `scores_were_blind=False` because we cannot know
        otherwise — but that is *unknown*, not *a score was on screen*. Counting it as the
        latter would print "the derivation is circular" over a sound third-party corpus,
        and a warning that fires when it shouldn't is a warning nobody reads on the day it
        matters.
        """
        sample(conn, "s1", clip=0.3)
        store.add_label(conn, "s1", "accept", provenance=store.IMPORTED, scores_were_blind=False)
        c = store.counts(conn)
        assert c["all_labels_blind"] is True
        assert c["label_provenance"] == "imported", (
            "the honest signal has to come out somewhere — if not the blindness flag, "
            "then the provenance"
        )

    def test_a_writer_must_say_where_the_verdict_came_from(self, conn):
        sample(conn, "s1", clip=0.3)
        with pytest.raises(ValueError, match="provenance"):
            store.add_label(conn, "s1", "accept", provenance="vibes", scores_were_blind=True)

    def test_one_score_locks_the_whole_project(self, conn):
        store.add_sample(conn, "bare", "calibration", "b.png")
        assert store.label_lock_reason(conn) is None
        sample(conn, "scored", clip=0.3)
        assert "scoring" in store.label_lock_reason(conn)


class TestTheCachedRunGuardAndHoldoutLedger:
    def test_a_matching_succeeded_run_is_found(self, conn):
        store.start_run(conn, "r1", "bake-off", "hash-a", ["clip"], 10)
        store.finish_run(conn, "r1", {"youden_j": 0.5})
        assert store.find_run(conn, "hash-a")["run_id"] == "r1"

    def test_a_running_or_failed_run_is_not_served_as_cached(self, conn):
        store.start_run(conn, "r1", "bake-off", "hash-a", ["clip"], 10)
        assert store.find_run(conn, "hash-a") is None, "a run still in flight has no result"
        store.fail_run(conn, "r1", "boom")
        assert store.find_run(conn, "hash-a") is None, "a failed run must never be cached"

    def test_different_inputs_do_not_match(self, conn):
        store.start_run(conn, "r1", "bake-off", "hash-a", ["clip"], 10)
        store.finish_run(conn, "r1", {})
        assert store.find_run(conn, "hash-b") is None

    def test_holdout_queries_accumulate_in_order(self, conn):
        for i, h in enumerate(["hash-a", "hash-b"], start=1):
            store.start_run(conn, f"r{i}", "bake-off", h, ["clip"], 10)
            store.finish_run(conn, f"r{i}", {})
            store.record_holdout_query(conn, f"r{i}", h, n_candidates=2, n_heldout=28)

        queries = store.holdout_queries(conn)
        assert [q["run_id"] for q in queries] == ["r1", "r2"]
        assert queries[0]["n_heldout"] == 28


class TestTheSplitFreezeRecord:
    """How the split was assigned, stored so it can be stated rather than trusted."""

    def test_a_project_that_never_froze_a_split_reports_none(self, conn):
        assert store.split_freeze(conn) is None, (
            "an imported ledger took its split from the CSV; claiming a freeze it did "
            "not perform would be inventing provenance"
        )

    def test_it_records_what_the_split_was_grouped_by(self, conn):
        store.record_split_freeze(
            conn, group_by="prompt", seed=42, heldout_fraction=0.3, groups=47, units=141
        )
        frozen = store.split_freeze(conn)
        assert frozen["group_by"] == "prompt"
        assert frozen["seed"] == 42
        assert frozen["groups"] == 47
        assert frozen["units"] == 141

    def test_grouped_is_derived_so_every_consumer_asks_the_same_question(self, conn):
        store.record_split_freeze(
            conn, group_by="prompt", seed=1, heldout_fraction=0.3, groups=47, units=141
        )
        assert store.split_freeze(conn)["grouped"] is True, (
            "47 groups over 141 images means the intervals, computed on 141, are narrower "
            "than the evidence supports — the report has to be able to say so"
        )

    def test_one_group_per_image_is_not_grouping(self, conn):
        store.record_split_freeze(
            conn, group_by=None, seed=1, heldout_fraction=0.3, groups=97, units=97
        )
        assert store.split_freeze(conn)["grouped"] is False

    def test_the_freeze_is_written_once_and_not_overwritten(self, conn):
        store.record_split_freeze(
            conn, group_by="prompt", seed=42, heldout_fraction=0.3, groups=47, units=141
        )
        store.record_split_freeze(
            conn, group_by="other", seed=7, heldout_fraction=0.5, groups=2, units=141
        )
        assert store.split_freeze(conn)["seed"] == 42, (
            "the freeze is the record of what was actually used; a second write would let "
            "a re-run rewrite history to match itself"
        )

    def test_a_samples_group_key_is_stored(self, conn):
        store.add_sample(conn, "s1", "calibration", "a.png", group_key="a duck on snow")
        row = conn.execute("SELECT group_key FROM samples WHERE sample_id='s1'").fetchone()
        assert row["group_key"] == "a duck on snow"


class TestTheLabellingQueue:
    """The order drawn at `prepare` is the order people see, whatever happens in between."""

    ORDER = ["s3", "s0", "s4", "s2", "s1"]

    @pytest.fixture
    def queue(self, conn):
        for sid in sorted(self.ORDER):
            store.add_sample(conn, sid, "calibration", f"images/{sid}.png",
                             label_position=self.ORDER.index(sid))
        return conn

    def shown(self, conn):
        return [row["sample_id"] for row in store.label_page(conn, 0, 10)]

    def label(self, conn, sid, verdict="accept"):
        store.add_label(conn, sid, verdict, provenance=store.STUDIO, scores_were_blind=True)

    def test_it_follows_the_saved_positions(self, queue):
        assert store.label_order(queue) == "random"
        assert self.shown(queue) == self.ORDER
        assert [row["sample_id"] for row in store.label_page(queue, 2, 2)] == ["s4", "s2"]

    def test_labelling_from_start_to_finish_shows_each_image_once(self, queue):
        seen, after = [], None
        for _ in self.ORDER:
            after = self.shown(queue)[store.next_label_index(queue, after)]
            seen.append(after)
            self.label(queue, after)
        assert seen == self.ORDER
        assert store.next_label_index(queue, after) == 4, "the last decision stays visible"

    def test_a_correction_keeps_the_order_and_the_place(self, queue):
        for sid in ("s3", "s0", "s4"):
            self.label(queue, sid)
        self.label(queue, "s0", "reject")
        assert self.shown(queue) == self.ORDER
        assert store.next_label_index(queue, "s0") == 3

    def test_a_gap_left_behind_comes_up_after_the_end(self, queue):
        self.label(queue, "s1")
        assert store.next_label_index(queue, "s1") == 0

    def test_a_project_without_positions_keeps_file_name_order(self, conn):
        for sid in self.ORDER:
            sample(conn, sid)
        assert store.label_order(conn) is None
        assert self.shown(conn) == sorted(self.ORDER)
        self.label(conn, "s1")
        assert store.next_label_index(conn, "s1") == 2
