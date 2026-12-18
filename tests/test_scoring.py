"""The scoring pass.

The real models are not exercised here — `test_metrics_preprocessing.py` pins those, and
this suite must stay green with no extras installed (an AGENTS.md rule). What is tested is
everything around them, which is where the silent failures live: resumability, what
happens to a sample a candidate cannot judge, and the fact that a missing image stops the
run instead of quietly producing a corpus scored on whatever survived.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from lensguard.candidates import registry
from lensguard.cli import scoring
from lensguard.ledger import db, store


@pytest.fixture
def project(tmp_path):
    """A prepared, labelled project: images on disk, no scores yet."""
    (tmp_path / "images").mkdir()
    with db.open_ledger(tmp_path / "lensguard.db") as conn:
        store.set_project(conn, "scoring")
        for i in range(6):
            sid = f"s{i}"
            (tmp_path / "images" / f"{sid}.png").write_bytes(b"\x89PNG\r\n\x1a\n")
            store.add_sample(
                conn, sid, "calibration" if i < 4 else "heldout",
                f"images/{sid}.png", prompt=f"prompt {i}",
            )
        conn.commit()
        yield conn, tmp_path


@pytest.fixture
def fake_clip(monkeypatch):
    """A stand-in scorer, so these tests need no model and no torch."""
    calls: list[str] = []

    def score(self, image, *, prompt=None, reference=None):  # noqa: ANN001, ARG001
        calls.append(prompt)
        return 0.5

    monkeypatch.setattr(registry.Candidate, "score", score)
    monkeypatch.setattr(scoring, "_open", lambda path: object())
    return calls


class TestItScoresTheCorpus:
    def test_imported_scores_cannot_be_replaced_or_filled_by_name(self, project, fake_clip):
        conn, root = project
        store.add_score(conn, "s0", "clip", 0.7, origin=store.IMPORTED, source="Lab A")
        with pytest.raises(scoring.ScoringError, match="clip"):
            scoring.score_corpus(conn, ["clip"], project_root=root)
        assert not fake_clip
        assert store.coverage(conn) == {"clip": 1}

    def test_every_sample_gets_a_score(self, project, fake_clip):
        conn, root = project
        [result] = scoring.score_corpus(conn, ["clip"], project_root=root)
        assert result.scored == 6
        assert store.coverage(conn) == {"clip": 6}
        assert store.score_provenance(conn)["clip"] == {"origin": "lensguard", "source": None}

    def test_the_prompt_reaches_the_candidate(self, project, fake_clip):
        conn, root = project
        scoring.score_corpus(conn, ["clip"], project_root=root)
        assert sorted(fake_clip) == [f"prompt {i}" for i in range(6)]

    def test_scores_are_committed_not_left_in_the_transaction(self, project, fake_clip):
        conn, root = project
        scoring.score_corpus(conn, ["clip"], project_root=root)
        with db.open_ledger(root / "lensguard.db") as fresh:
            assert fresh.execute("SELECT COUNT(*) AS n FROM scores").fetchone()["n"] == 6

    def test_ollama_uses_image_paths_without_loading_the_metrics_extra(
        self, project, monkeypatch
    ):
        """The local judge is part of the base install; Pillow is not.

        Opening the image through the metric path would make `extra=""` untrue even though
        the registry and availability check both said there was nothing to install.
        """
        conn, root = project
        received = []

        def score(self, image, *, prompt=None, reference=None):  # noqa: ANN001, ARG001
            received.append(image)
            return 0.75

        monkeypatch.setattr(registry.Candidate, "score", score)
        monkeypatch.setattr(
            scoring,
            "_open",
            lambda _path: pytest.fail("Ollama must not open Pillow's metric image path"),
        )

        [result] = scoring.score_corpus(conn, ["ollama:llava"], project_root=root)

        assert result.scored == 6
        assert all(isinstance(path, Path) for path in received)

    def test_progress_reports_each_processed_image_exactly(self, project, fake_clip):
        conn, root = project
        store.add_sample(conn, "noprompt", "calibration", "images/s0.png")
        conn.commit()
        progress = []

        scoring.score_corpus(
            conn,
            ["clip"],
            project_root=root,
            on_progress=lambda candidate, completed, total: progress.append(
                (candidate.name, completed, total)
            ),
        )

        assert progress == [("clip", completed, 7) for completed in range(1, 8)]


class TestResumability:
    def test_a_second_pass_recomputes_nothing(self, project, fake_clip):
        """Scoring is deterministic, so a re-run costs full price for identical numbers.

        It also makes an interrupted run cheap to finish, which matters most on the corpus
        where it matters at all — the big one, where someone pressed Ctrl-C at image 400.
        """
        conn, root = project
        scoring.score_corpus(conn, ["clip"], project_root=root)
        fake_clip.clear()
        [again] = scoring.score_corpus(conn, ["clip"], project_root=root)
        assert again.scored == 0
        assert again.already_had == 6
        assert fake_clip == [], "an already-scored sample must not be scored twice"

    def test_a_partially_scored_corpus_finishes_the_rest(self, project, fake_clip):
        conn, root = project
        snapshot = registry.get("clip").model_snapshot
        for sid in ("s0", "s1"):
            store.add_score(conn, sid, "clip", 0.9, model_snapshot=snapshot, origin=store.LENSGUARD)
        conn.commit()
        [result] = scoring.score_corpus(conn, ["clip"], project_root=root)
        assert result.scored == 4
        assert store.coverage(conn)["clip"] == 6

    def test_an_existing_score_is_not_overwritten(self, project, fake_clip):
        conn, root = project
        store.add_score(
            conn,
            "s0",
            "clip",
            0.9123,
            model_snapshot=registry.get("clip").model_snapshot,
            origin=store.LENSGUARD,
        )
        conn.commit()
        scoring.score_corpus(conn, ["clip"], project_root=root)
        value = conn.execute(
            "SELECT value FROM scores WHERE sample_id='s0' AND candidate='clip'"
        ).fetchone()["value"]
        assert value == 0.9123

    def test_a_score_from_an_old_model_snapshot_is_recomputed(self, project, fake_clip):
        conn, root = project
        store.add_score(
            conn,
            "s0",
            "clip",
            0.9123,
            model_snapshot="openai/clip-vit-base-patch32@old-revision",
            origin=store.LENSGUARD,
        )
        conn.commit()

        [result] = scoring.score_corpus(conn, ["clip"], project_root=root)

        assert result.scored == 6
        row = conn.execute(
            "SELECT value, model_snapshot FROM scores "
            "WHERE sample_id='s0' AND candidate='clip'"
        ).fetchone()
        assert row["value"] == 0.5
        assert row["model_snapshot"] == registry.get("clip").model_snapshot


class TestWhatACandidateCannotJudge:
    def test_a_sample_without_a_prompt_is_skipped_not_failed(self, project, fake_clip):
        conn, root = project
        store.add_sample(conn, "noprompt", "calibration", "images/s0.png")
        conn.commit()
        [result] = scoring.score_corpus(conn, ["clip"], project_root=root)
        assert result.scored == 6
        assert result.skipped == 1
        assert "1 sample has no prompt" in result.reason

    def test_the_reason_is_stated_in_the_candidates_own_terms(self, project, fake_clip):
        """A count with no reason reads as a malfunction.

        "12 samples have no prompt" is a fact about the corpus someone can act on;
        "12 skipped" is an invitation to guess.
        """
        conn, root = project
        [result] = scoring.score_corpus(conn, ["dino"], project_root=root)
        assert result.scored == 0
        assert result.reason == "6 samples have no reference image"

    def test_an_unscorable_sample_leaves_no_row_at_all(self, project, fake_clip):
        # Not zero: "not measured" and "measured as zero" are different facts, and the
        # ledger keeps them different all the way to the report.
        conn, root = project
        scoring.score_corpus(conn, ["dino"], project_root=root)
        assert store.coverage(conn) == {}


class TestItStopsRatherThanScoringWhatSurvived:
    def test_a_missing_image_halts_the_run(self, project, fake_clip):
        conn, root = project
        (root / "images" / "s3.png").unlink()
        with pytest.raises(scoring.ScoringError, match="not.*on disk"):
            scoring.score_corpus(conn, ["clip"], project_root=root)

    def test_an_image_outside_the_project_is_refused(self, project, fake_clip):
        conn, root = project
        store.add_sample(conn, "escape", "calibration", "../../etc/passwd", prompt="p")
        conn.commit()
        with pytest.raises(scoring.ScoringError, match="outside the project"):
            scoring.score_corpus(conn, ["clip"], project_root=root)

    def test_an_unknown_candidate_is_refused_by_name(self, project, fake_clip):
        conn, root = project
        with pytest.raises(scoring.ScoringError, match="nonsense") as exc:
            scoring.score_corpus(conn, ["nonsense"], project_root=root)
        assert "ollama:<model>" in str(exc.value)
        assert "openai:<model>" not in str(exc.value)

    def test_earlier_candidates_survive_a_later_failure(self, project, fake_clip):
        """Committing per candidate is what makes a long run worth resuming."""
        conn, root = project
        with pytest.raises(scoring.ScoringError):
            scoring.score_corpus(conn, ["clip", "nonsense"], project_root=root)
        with db.open_ledger(root / "lensguard.db") as fresh:
            assert store.coverage(fresh) == {"clip": 6}


class TestSiglipJoinsTheLineup:
    """SigLIP scores through the same path as everything else — no special case.

    The model itself is exercised in `tests/test_metrics_preprocessing.py` and by the
    measured sanity check recorded in `metrics.siglip_score`'s docstring; what matters here
    is that the corpus walk treats it like any other prompt-needing candidate.
    """

    def test_it_scores_the_corpus(self, project, fake_clip):
        conn, root = project
        [result] = scoring.score_corpus(conn, ["siglip"], project_root=root)
        assert result.scored == 6

    def test_it_needs_a_prompt_like_clip_does(self):
        assert registry.get("siglip").needs_prompt is True
        assert registry.get("siglip").needs_reference is False

    def test_it_runs_alongside_the_others_in_one_pass(self, project, fake_clip):
        conn, root = project
        results = scoring.score_corpus(conn, ["clip", "siglip"], project_root=root)
        assert [r.candidate for r in results] == ["clip", "siglip"]
        assert store.coverage(conn) == {"clip": 6, "siglip": 6}
