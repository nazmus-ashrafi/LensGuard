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
from lensguard.candidates.images import open_image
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
    monkeypatch.setattr(scoring, "open_image", lambda path: object())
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
            "open_image",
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

    def test_a_stopped_judge_keeps_every_finished_rating(self, project, monkeypatch):
        """One rating takes seconds. All of them were saved at the end, so Ctrl-C lost them."""
        from lensguard.candidates import judges

        conn, root = project
        name = "ollama:test:local"
        spec = {"model": "test:local", "digest": "abc", "images": ["output"], "judge_prompt": "Rate."}
        store.record_inputs(conn, {"files": {}, "config": {}, "judges": {name: spec}})
        conn.commit()
        asked = []

        def rate(_, image, **__):
            if len(asked) == 4:
                raise KeyboardInterrupt
            asked.append(image)
            return 0.5

        monkeypatch.setattr(judges, "score", rate)
        with pytest.raises(KeyboardInterrupt):
            scoring.score_corpus(conn, [name], project_root=root)
        conn.rollback()  # closing the ledger drops whatever was not saved
        assert store.coverage(conn)[name] == 4

        monkeypatch.setattr(judges, "score", lambda *_, **__: 0.5)
        [rest] = scoring.score_corpus(conn, [name], project_root=root)
        assert (rest.already_had, rest.scored) == (4, 2)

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


class TestAMetricSeesThePictureAPersonSaw:
    """Browsers turn a photograph as its EXIF orientation says; the stored pixels are not turned."""

    @staticmethod
    def _stored(path, **options):
        """Four coloured quarters, so every turn and mirror image differs."""
        from PIL import Image

        image = Image.new("RGB", (32, 16), "red")
        for box, colour in (((16, 0), "green"), ((0, 8), "blue"), ((16, 8), "white")):
            image.paste(Image.new("RGB", (16, 8), colour), box)
        image.save(path, **options)
        return image

    @staticmethod
    def _exif(orientation):
        from PIL import Image

        exif = Image.Exif()
        exif[0x0112] = orientation
        return exif

    @pytest.mark.parametrize("orientation", range(1, 9))
    def test_the_picture_is_turned_as_its_exif_says(self, tmp_path, orientation):
        from PIL import Image, ImageOps

        path = tmp_path / "photo.png"
        self._stored(path, exif=self._exif(orientation))
        with Image.open(path) as image:
            expected = ImageOps.exif_transpose(image).convert("RGB")
        seen = open_image(path)
        assert (seen.size, seen.tobytes()) == (expected.size, expected.tobytes())

    def test_a_jpeg_is_turned(self, tmp_path):
        self._stored(tmp_path / "photo.jpg", exif=self._exif(6))
        assert open_image(tmp_path / "photo.jpg").size == (16, 32)

    @pytest.mark.parametrize(("name", "options"), [
        ("photo.webp", {"lossless": True, "exif": 6}),
        ("photo.jpg", {"xmp": b'<x:xmpmeta xmlns:x="adobe:ns:meta/" tiff:Orientation="6"/>'}),
        ("photo.jpg", {"exif": b"Exif\0\0not a header"}),
        ("photo.jpg", {"exif": b"Exif\0\0II*\0"}),  # cut off inside the header
        ("photo.jpg", {"exif": 9}),
    ])
    def test_a_note_that_browsers_ignore_is_ignored(self, tmp_path, name, options):
        if isinstance(options.get("exif"), int):
            options = {**options, "exif": self._exif(options["exif"])}
        self._stored(tmp_path / name, **options)
        assert open_image(tmp_path / name).size == (32, 16)

    def test_other_damaged_exif_does_not_stop_the_scoring(self, tmp_path):
        """Pillow's own exif_transpose raises here, after all the labelling is done."""
        from PIL import Image, ImageOps

        exif = self._exif(6)
        exif[0x011A] = 72.0
        # The resolution, stored as a fraction (type 5), is now declared to be text (type 2).
        damaged = exif.tobytes().replace(b"\x01\x1a\x00\x05", b"\x01\x1a\x00\x02")
        self._stored(tmp_path / "photo.jpg", exif=damaged)
        with Image.open(tmp_path / "photo.jpg") as image, pytest.raises(TypeError):
            ImageOps.exif_transpose(image)
        assert open_image(tmp_path / "photo.jpg").size == (16, 32)
