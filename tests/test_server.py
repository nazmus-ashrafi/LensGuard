"""The local API.

The load-bearing test in this file is `test_reading_the_report_never_runs_a_bakeoff`.
Everything else is plumbing; that one is a methodology guarantee expressed as a route.
"""

from __future__ import annotations

import json
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from lensguard import demo, labelmodel
from lensguard.project import ConfigError
from lensguard.cli import bakeoff, importer
from lensguard.ledger import db, store
from lensguard.server.app import create_app


@pytest.fixture
def project(tmp_path):
    """A project directory with a ledger, an image on disk, and one bake-off run."""
    (tmp_path / "images").mkdir()
    with db.open_ledger(tmp_path / db.DB_FILENAME) as conn:
        store.set_project(conn, "demo")
        for i in range(12):
            sid = f"s{i}"
            accept = i % 2 == 0
            (tmp_path / "images" / f"{sid}.png").write_bytes(b"\x89PNG\r\n\x1a\n")
            store.add_sample(
                conn, sid, "calibration" if i < 8 else "heldout",
                f"images/{sid}.png", prompt="a prompt",
            )
            store.add_score(conn, sid, "good", 0.9 if accept else 0.1)
            store.add_label(
                conn, sid, "accept" if accept else "reject",
                provenance=store.STUDIO, scores_were_blind=True,
            )
        conn.commit()
        bakeoff.run(conn, tmp_path / "lensguard.json")
    return tmp_path


@pytest.fixture
def client(project):
    return TestClient(create_app(project))


class TestProject:
    def test_report_is_the_default_screen(self, client):
        assert client.get("/api/project").json()["screen"] == "report"

    def test_label_opens_at_the_root_with_the_label_screen(self, project, monkeypatch, capsys):
        from lensguard.server import run

        monkeypatch.setattr(run, "free_port", lambda preferred: 8421)
        launch = Mock()
        monkeypatch.setattr("uvicorn.run", launch)
        run.serve(project, screen="label", open_browser=False)
        assert "Studio running at http://127.0.0.1:8421\n" in capsys.readouterr().out
        client = TestClient(launch.call_args.args[0])
        assert client.get("/api/project").json()["screen"] == "label"

    def test_it_reports_the_chip_numbers(self, client):
        data = client.get("/api/project").json()
        assert data["name"] == "demo"
        assert data["samples"] == 12
        assert data["labelled"] == 12
        assert data["splits"] == {"calibration": 8, "heldout": 4}

    def test_coverage_is_exposed_so_partial_candidates_are_visible(self, client):
        assert client.get("/api/project").json()["coverage"] == {"good": 12}

    def test_blindness_is_exposed(self, client):
        assert client.get("/api/project").json()["all_labels_blind"] is True


class TestReport:
    def test_old_demo_attribution_requires_matching_scores_and_preserves_the_run(self, tmp_path):
        (tmp_path / demo.MARKER).touch()
        with db.open_ledger(tmp_path / db.DB_FILENAME) as conn:
            importer.load(conn, demo.CORPUS, project=demo.PROJECT_NAME)
            conn.execute("UPDATE scores SET origin='unknown'")
            report, _ = bakeoff.run(conn, tmp_path / "lensguard.json")
            del report["score_provenance"]
            original = json.dumps(report)
            conn.execute("UPDATE runs SET metrics = ?", (original,))
            conn.commit()

        client = TestClient(create_app(tmp_path))
        for route in ("/api/project", "/api/report"):
            sources = client.get(route).json()["score_provenance"]
            assert sources["clipi"] == {"origin": "imported", "source": "DreamBench++"}
        with db.open_ledger(tmp_path / db.DB_FILENAME) as conn:
            assert store.latest_run(conn)["metrics"] == original
            assert len(store.holdout_queries(conn)) == 1
            conn.execute("UPDATE scores SET value = 0 WHERE candidate='clipi'")
            conn.commit()
        assert client.get("/api/project").json()["score_provenance"]["clipi"]["origin"] == "unknown"

    def test_it_returns_the_frozen_result(self, client):
        report = client.get("/api/report").json()
        assert report["corpus"]["calibration"] == 8
        assert report["leaderboard"][0]["candidate"] == "good"
        assert report["demo"] is False

    def test_the_packaged_demo_is_identified_by_its_marker(self, project):
        (project / demo.MARKER).write_text("packaged demo\n", encoding="utf-8")

        report = TestClient(create_app(project)).get("/api/report").json()

        assert report["demo"] is True

    def test_the_holdout_counter_travels_with_the_numbers(self, client):
        report = client.get("/api/report").json()
        assert len(report["holdout_queries"]) == 1, (
            "the count belongs where the numbers it qualifies are read, not in a footnote"
        )

    def test_a_legacy_exact_label_estimate_is_coarsened_when_read(self, project):
        with db.open_ledger(project / db.DB_FILENAME) as conn:
            run = store.latest_run(conn)
            report = json.loads(run["metrics"])
            report["honesty"]["labels_to_separate"] = 6_850
            conn.execute(
                "UPDATE runs SET metrics = ? WHERE run_id = ?",
                (json.dumps(report), run["run_id"]),
            )
            conn.commit()

        report = TestClient(create_app(project)).get("/api/report").json()

        assert report["honesty"]["labels_to_separate"] == "several thousand"

    def test_reading_the_report_never_runs_a_bakeoff(self, client, project):
        """Opening or refreshing the Studio must not touch the held-out split.

        A GET that could trigger a derivation would mean a browser refresh, a second tab,
        or a tab left open overnight silently spending the one resource that answers
        honestly only once.
        """
        for _ in range(5):
            client.get("/api/report")

        with db.open_ledger(project / db.DB_FILENAME) as conn:
            assert len(store.holdout_queries(conn)) == 1, (
                "reading the report re-read the held-out split — the Studio must show a "
                "stored result and be structurally incapable of computing a new one"
            )

    def test_a_project_with_no_run_says_what_to_do(self, tmp_path):
        with db.open_ledger(tmp_path / db.DB_FILENAME) as conn:
            store.set_project(conn, "empty")
            conn.commit()
        response = TestClient(create_app(tmp_path)).get("/api/report")
        assert response.status_code == 404
        assert "bake-off" in response.json()["detail"]


class TestImages:
    def test_an_image_is_served_by_sample_id(self, client):
        response = client.get("/api/images/s0")
        assert response.status_code == 200
        assert response.content.startswith(b"\x89PNG")

    def test_an_unknown_sample_is_a_404(self, client):
        assert client.get("/api/images/nope").status_code == 404

    def test_a_recorded_but_missing_file_says_so(self, project, client):
        (project / "images" / "s0.png").unlink()
        response = client.get("/api/images/s0")
        assert response.status_code == 404
        assert "not on disk" in response.json()["detail"], (
            "'recorded but missing' and 'no such sample' are different problems and must "
            "not collapse into the same message"
        )

    def test_a_path_escaping_the_project_is_refused(self, project):
        """Traversal cannot be reached through the API, which is why it is still checked.

        The client names a sample id, never a path — but a stored path is still data, and
        data that escapes the project directory would turn this lookup into a file-read
        primitive if the ledger were ever written by something less careful.
        """
        with db.open_ledger(project / db.DB_FILENAME) as conn:
            conn.execute(
                "UPDATE samples SET image = '../../../../etc/passwd' WHERE sample_id = 's0'"
            )
            conn.commit()
        assert TestClient(create_app(project)).get("/api/images/s0").status_code == 403


class TestReferenceImage:
    """The img2img origin image, served beside the generated one on the report card."""

    def _add_reference(self, project, sample_id: str) -> None:
        (project / "references").mkdir(exist_ok=True)
        (project / "references" / f"{sample_id}.jpg").write_bytes(b"\xff\xd8\xff ref")
        with db.open_ledger(project / db.DB_FILENAME) as conn:
            conn.execute(
                "UPDATE samples SET reference = ? WHERE sample_id = ?",
                (f"references/{sample_id}.jpg", sample_id),
            )
            conn.commit()

    def test_a_reference_is_served_when_the_corpus_recorded_one(self, project):
        self._add_reference(project, "s0")
        response = TestClient(create_app(project)).get("/api/images/s0/reference")
        assert response.status_code == 200
        assert response.content.startswith(b"\xff\xd8\xff")

    def test_no_reference_is_a_clean_404_not_a_500(self, client):
        # The base fixture records no reference; a corpus without one must degrade, not error.
        assert client.get("/api/images/s0/reference").status_code == 404

    def test_a_reference_escaping_the_project_is_refused(self, project):
        with db.open_ledger(project / db.DB_FILENAME) as conn:
            conn.execute(
                "UPDATE samples SET reference = '../../../../etc/passwd' WHERE sample_id = 's0'"
            )
            conn.commit()
        assert TestClient(create_app(project)).get("/api/images/s0/reference").status_code == 403


class TestNoLedger:
    def test_every_route_says_what_to_run(self, tmp_path):
        client = TestClient(create_app(tmp_path))
        for route in ("/api/project", "/api/report", "/api/images/x"):
            response = client.get(route)
            assert response.status_code == 404
            assert "lensguard import" in response.json()["detail"]


class TestTheStudioBundle:
    def test_a_missing_bundle_names_the_build_command(self, project, monkeypatch):
        """A build-step problem gets a build-step message, not a bare 404."""
        from lensguard.server import app as server_app

        monkeypatch.setattr(server_app, "STATIC_DIR", project / "nonexistent")
        response = TestClient(server_app.create_app(project)).get("/")
        assert response.status_code == 200
        assert "pnpm build" in response.json()["fix"]


class TestDeepLinks:
    """Unknown browser paths reach the Studio so it can render its missing-page view."""

    @pytest.fixture
    def studio(self, project, monkeypatch, tmp_path):
        from lensguard.server import app as server_app

        bundle = tmp_path / "bundle"
        (bundle / "assets").mkdir(parents=True)
        (bundle / "index.html").write_text("<!doctype html><title>Studio</title>")
        (bundle / "assets" / "app.js").write_text("console.log(1)")
        monkeypatch.setattr(server_app, "STATIC_DIR", bundle)
        return TestClient(server_app.create_app(project))

    @pytest.mark.parametrize("route", ["/", "/report", "/label", "/some/deep/route"])
    def test_client_side_routes_serve_the_app(self, studio, route):
        response = studio.get(route)
        assert response.status_code == 200
        assert "Studio" in response.text

    def test_real_assets_are_still_served(self, studio):
        assert studio.get("/assets/app.js").text == "console.log(1)"

    def test_a_missing_asset_still_404s_rather_than_returning_html(self, studio):
        assert studio.get("/assets/nope.js").status_code == 404, (
            "an asset falling back to index.html would hand JavaScript a page of HTML "
            "and produce a syntax error instead of a missing-file error"
        )

    def test_the_api_is_not_swallowed_by_the_fallback(self, studio):
        assert studio.get("/api/project").json()["name"] == "demo"

    @pytest.mark.parametrize("path", ["/api", "/api/missing"])
    def test_missing_api_paths_never_serve_the_studio(self, studio, path):
        assert studio.get(path).status_code == 404

    def test_samples_listing_is_gone_even_with_the_bundle_mounted(self, studio):
        assert studio.get("/api/samples").status_code == 404


class TestNotes:
    """Human comments can be added after scores become visible.

    The delicate part is that annotating must not corrupt the blindness record. The verdict
    was made blind; the note was not; conflating them would put a "these numbers cannot be
    trusted" banner on a perfectly sound report.
    """

    def _latest_label(self, project):
        with db.open_ledger(project / db.DB_FILENAME) as conn:
            return store.latest_labels(conn)["s0"]

    def test_a_note_is_stored_and_read_back(self, client, project):
        client.post("/api/samples/s0/note", json={"note": "No clouds, but identity holds."})
        row = self._latest_label(project)
        assert row["note"] == "No clouds, but identity holds."

    def test_annotating_does_not_change_the_verdict(self, client, project):
        before = self._latest_label(project)
        client.post("/api/samples/s0/note", json={"note": "a comment"})
        after = self._latest_label(project)
        assert after["verdict"] == before["verdict"]

    def test_annotating_preserves_the_blindness_record(self, client, project):
        client.post("/api/samples/s0/note", json={"note": "written while looking at scores"})
        assert client.get("/api/project").json()["all_labels_blind"] is True, (
            "a note added later must not flip the blindness flag — the verdict was still "
            "made blind, and the report would wrongly declare itself circular"
        )

    def test_the_earlier_note_stays_in_the_history(self, client, project):
        client.post("/api/samples/s0/note", json={"note": "first"})
        client.post("/api/samples/s0/note", json={"note": "second"})
        with db.open_ledger(project / db.DB_FILENAME) as conn:
            notes = [
                r["note"]
                for r in conn.execute(
                    "SELECT note FROM labels WHERE sample_id='s0' ORDER BY label_id"
                )
            ]
        assert notes[-2:] == ["first", "second"], "labels are append-only; nothing is edited"

    def test_an_empty_note_clears_it(self, client, project):
        client.post("/api/samples/s0/note", json={"note": "temporary"})
        client.post("/api/samples/s0/note", json={"note": "   "})
        row = self._latest_label(project)
        assert row["note"] is None

    def test_annotating_does_not_invalidate_a_cached_bakeoff(self, client, project):
        """A comment changes what a human said *about* an image, not what they decided.

        If it invalidated the cache, the next bake-off would re-read the held-out split and
        record a contamination event for an act that changed no input at all.
        """
        client.post("/api/samples/s0/note", json={"note": "a thought"})
        with db.open_ledger(project / db.DB_FILENAME) as conn:
            _, cached = bakeoff.run(conn, project / "lensguard.json")
            assert cached is True
            assert len(store.holdout_queries(conn)) == 1

    def test_annotating_an_unjudged_sample_says_why(self, tmp_path):
        with db.open_ledger(tmp_path / db.DB_FILENAME) as conn:
            store.set_project(conn, "x")
            store.add_sample(conn, "u1", "calibration", "images/u1.png")
            conn.commit()
        response = TestClient(create_app(tmp_path)).post(
            "/api/samples/u1/note", json={"note": "hi"}
        )
        assert response.status_code == 404
        assert "no verdict yet" in response.json()["detail"]

    def test_an_absurdly_long_note_is_refused(self, client):
        response = client.post("/api/samples/s0/note", json={"note": "x" * 5000})
        assert response.status_code == 422


@pytest.fixture
def unlabelled(tmp_path):
    """A project mid-labelling: images and prompts, no verdicts, and no scores anywhere.

    This is the real shape of a project when the Label screen runs — `bake-off` has not
    happened, so the scores genuinely do not exist yet. `TestTheQueueCannotLeakAScore`
    deliberately breaks that shape to prove the guard does not depend on it.
    """
    (tmp_path / "images").mkdir()
    with db.open_ledger(tmp_path / db.DB_FILENAME) as conn:
        store.set_project(conn, "mid-label")
        for i in range(4):
            sid = f"u{i}"
            (tmp_path / "images" / f"{sid}.png").write_bytes(b"\x89PNG\r\n\x1a\n")
            store.add_sample(
                conn, sid, "calibration" if i < 3 else "heldout",
                f"images/{sid}.png", prompt=f"prompt {i}",
            )
        conn.commit()
    return tmp_path


@pytest.fixture
def labelling(unlabelled):
    return TestClient(create_app(unlabelled))


class TestTheLabelQueue:
    def test_it_offers_every_unjudged_sample_in_a_fixed_order(self, labelling):
        queue = labelling.get("/api/label/queue").json()["queue"]
        assert [s["sample_id"] for s in queue] == ["u0", "u1", "u2", "u3"]

    def test_a_committed_verdict_leaves_the_queue(self, labelling):
        labelling.post("/api/labels/u0", json={"verdict": "accept"})
        queue = labelling.get("/api/label/queue").json()["queue"]
        assert [s["sample_id"] for s in queue] == ["u1", "u2", "u3"], (
            "the queue holding only unlabelled samples is the whole of resumability — "
            "reload and you are on the same image, with no cursor stored anywhere"
        )

    def test_an_undone_verdict_returns_to_the_queue(self, labelling):
        labelling.post("/api/labels/u0", json={"verdict": "accept"})
        labelling.post("/api/labels/u0/undo")
        assert labelling.get("/api/label/queue").json()["queue"][0]["sample_id"] == "u0"

    def test_a_fully_labelled_project_has_an_empty_queue_not_an_error(self, client):
        body = client.get("/api/label/queue").json()
        assert body["queue"] == []
        assert body["counts"]["labelled"] == 12

    def test_the_vocabulary_travels_with_the_queue(self, labelling):
        tags = labelling.get("/api/label/queue").json()["failure_tags"]
        assert [t["value"] for t in tags] == [
            t["value"] for t in labelmodel.DEFAULT_FAILURE_TAGS
        ]

    def test_a_projects_own_tags_lead_the_vocabulary(self, unlabelled):
        with db.open_ledger(unlabelled / db.DB_FILENAME) as conn:
            store.add_label(
                conn, "u3", "reject", provenance=store.IMPORTED,
                scores_were_blind=False, failure_tag="OVERSATURATED",
            )
            conn.commit()
        client = TestClient(create_app(unlabelled))
        tags = client.get("/api/label/queue").json()["failure_tags"]
        assert tags[0] == {
            "value": "OVERSATURATED", "label": "Oversaturated", "hint": "",
        }, "a corpus judged in its own vocabulary must be labelled in that vocabulary"


class TestTheQueueCannotLeakAScore:
    """🔴 The methodology guarantee this screen exists to protect.

    A verdict given while a score is visible produces a threshold fitted to the machine's
    own opinion. The Label screen not *rendering* a score is not enough — if the payload
    carries one, a future refactor, a debug panel or a devtools tab defeats it silently.
    """

    def test_no_score_reaches_the_client_even_when_scores_exist(self, unlabelled):
        """Every queued sample is scored, and the payload must still expose nothing.

        The scores are added deliberately: in a healthy project they do not exist during
        labelling at all, so a guard written against that project would pass while proving
        nothing. This is the unhealthy case the guard is actually for.
        """
        with db.open_ledger(unlabelled / db.DB_FILENAME) as conn:
            for i in range(4):
                store.add_score(conn, f"u{i}", "clip", 0.9134)
            conn.commit()

        body = TestClient(create_app(unlabelled)).get("/api/label/queue").json()
        assert len(body["queue"]) == 4, "the scan below is worthless against an empty queue"
        serialised = json.dumps(body)
        assert "0.9134" not in serialised and "score" not in serialised.lower(), (
            f"the labelling payload must carry no score in any form: {serialised}"
        )

    def test_a_queued_sample_carries_only_what_a_human_needs_to_judge(self, labelling):
        sample = labelling.get("/api/label/queue").json()["queue"][0]
        assert set(sample) == {"sample_id", "prompt", "has_reference"}, (
            "each new field here is a new chance to leak; the split is withheld for the "
            "same reason — knowing an image is held-out is a weaker anchor, but a free one "
            "to remove"
        )


class TestCommittingAVerdict:
    def test_a_verdict_is_committed_before_the_response_returns(self, labelling, unlabelled):
        labelling.post("/api/labels/u0", json={"verdict": "accept"})
        # Opened separately: the row is on disk, not merely in the request's transaction.
        with db.open_ledger(unlabelled / db.DB_FILENAME) as conn:
            assert store.latest_labels(conn)["u0"]["verdict"] == "accept", (
                "a crash between two images must never cost a verdict"
            )

    def test_it_records_the_studio_as_the_source_and_checks_blindness(
        self, labelling, unlabelled
    ):
        labelling.post("/api/labels/u1", json={"verdict": "reject",
                                               "failure_tag": "PROMPT_DRIFT"})
        with db.open_ledger(unlabelled / db.DB_FILENAME) as conn:
            row = store.latest_labels(conn)["u1"]
        assert row["provenance"] == "studio"
        assert row["scores_were_blind"] == 1
        assert row["failure_tag"] == "PROMPT_DRIFT"

    def test_blindness_is_measured_not_taken_from_the_client(self, labelling, unlabelled):
        """The claim has to survive the day something scores before labelling finishes."""
        with db.open_ledger(unlabelled / db.DB_FILENAME) as conn:
            store.add_score(conn, "u2", "clip", 0.42)
            conn.commit()
        labelling.post("/api/labels/u2", json={"verdict": "accept"})
        with db.open_ledger(unlabelled / db.DB_FILENAME) as conn:
            assert store.latest_labels(conn)["u2"]["scores_were_blind"] == 0, (
                "a score existed for this sample, so the verdict cannot be claimed blind"
            )
            assert store.counts(conn)["all_labels_blind"] is False

    def test_a_tag_on_an_accept_is_dropped(self, labelling, unlabelled):
        labelling.post("/api/labels/u0", json={"verdict": "accept",
                                               "failure_tag": "PROMPT_DRIFT"})
        with db.open_ledger(unlabelled / db.DB_FILENAME) as conn:
            assert store.latest_labels(conn)["u0"]["failure_tag"] is None, (
                "the failure pool groups rejections; a tag on an accept would be stored "
                "and never read"
            )

    def test_the_note_commits_with_the_verdict_in_one_write(self, labelling, unlabelled):
        labelling.post("/api/labels/u0", json={
            "verdict": "reject", "failure_tag": "TEXTURE_ARTIFACT",
            "note": "the reflection is doubled",
        })
        with db.open_ledger(unlabelled / db.DB_FILENAME) as conn:
            rows = list(conn.execute("SELECT * FROM labels WHERE sample_id = 'u0'"))
        assert len(rows) == 1, "a verdict and its note must never exist apart"
        assert rows[0]["note"] == "the reflection is doubled"

    def test_it_returns_ledger_counts_rather_than_letting_the_screen_tally(self, labelling):
        first = labelling.post("/api/labels/u0", json={"verdict": "accept"}).json()
        assert first == {"samples": 4, "labelled": 1, "verdicts": {"accept": 1}}
        second = labelling.post("/api/labels/u1", json={"verdict": "reject"}).json()
        assert second["verdicts"] == {"accept": 1, "reject": 1}

    def test_an_unknown_verdict_is_refused(self, labelling):
        assert labelling.post("/api/labels/u0", json={"verdict": "maybe"}).status_code == 422

    def test_an_unknown_sample_is_refused(self, labelling):
        assert labelling.post("/api/labels/ghost", json={"verdict": "accept"}).status_code == 404


class TestUndo:
    def test_undo_supersedes_without_erasing(self, labelling, unlabelled):
        labelling.post("/api/labels/u0", json={"verdict": "accept"})
        labelling.post("/api/labels/u0/undo")
        with db.open_ledger(unlabelled / db.DB_FILENAME) as conn:
            assert store.latest_labels(conn)["u0"]["verdict"] is None
            history = list(conn.execute(
                "SELECT verdict FROM labels WHERE sample_id = 'u0' ORDER BY label_id"
            ))
        assert [r["verdict"] for r in history] == ["accept", None], (
            "what a human decided, and then changed their mind about, is kept"
        )

    def test_undo_uncounts_the_verdict(self, labelling):
        labelling.post("/api/labels/u0", json={"verdict": "accept"})
        state = labelling.post("/api/labels/u0/undo").json()
        assert state["labelled"] == 0
        assert state["verdicts"] == {}

    def test_relabelling_after_an_undo_wins(self, labelling, unlabelled):
        labelling.post("/api/labels/u0", json={"verdict": "accept"})
        labelling.post("/api/labels/u0/undo")
        labelling.post("/api/labels/u0", json={"verdict": "reject"})
        with db.open_ledger(unlabelled / db.DB_FILENAME) as conn:
            assert store.latest_labels(conn)["u0"]["verdict"] == "reject"

    def test_undoing_nothing_is_refused(self, labelling):
        assert labelling.post("/api/labels/u0/undo").status_code == 404


CONFIG = """
project: configured-project
description: Which identity metric predicts human judgement?

images: ./images

labels:
  failure_tags: [BLURRY, WRONG_COLOUR]

candidates:
  - name: good
    measures: Does it keep the subject's identity?
    misses: Blind to the prompt.
"""


@pytest.fixture
def configured(unlabelled):
    (unlabelled / "lensguard.yaml").write_text(CONFIG)
    return TestClient(create_app(unlabelled))


class TestTheConfigReachesTheScreens:
    def test_the_declared_vocabulary_is_what_the_label_screen_offers(self, configured):
        tags = configured.get("/api/label/queue").json()["failure_tags"]
        assert [t["value"] for t in tags] == ["BLURRY", "WRONG_COLOUR"]

    def test_a_project_without_a_config_still_works_on_the_defaults(self, labelling):
        # An `import`-created project has no YAML, and must not need one.
        tags = labelling.get("/api/label/queue").json()["failure_tags"]
        assert [t["value"] for t in tags] == [
            t["value"] for t in labelmodel.DEFAULT_FAILURE_TAGS
        ]
        assert labelling.get("/api/project").json()["explanations"] == []

    def test_candidate_explanations_travel_to_the_report(self, configured):
        explanations = configured.get("/api/project").json()["explanations"]
        assert explanations == [{
            "candidate": "good",
            "measures": "Does it keep the subject's identity?",
            "misses": "Blind to the prompt.",
            "higher_is_better": True,
        }]

    def test_the_label_type_is_declared_rather_than_inferred(self, configured):
        assert configured.get("/api/label/queue").json()["label_type"] == "verdict"

    def test_a_rating_project_says_so_and_offers_no_tags(self, unlabelled):
        (unlabelled / "lensguard.yaml").write_text(
            "images: ./images\n"
            "labels:\n"
            "  type: rating\n"
            "  binarise:\n"
            "    accept_when: 'rating >= 3'\n"
            "  failure_tags: []\n"
        )
        body = TestClient(create_app(unlabelled)).get("/api/label/queue").json()
        assert body["label_type"] == "rating"
        assert body["failure_tags"] == []

    def test_a_broken_config_stops_the_server_rather_than_half_configuring_it(
        self, unlabelled
    ):
        (unlabelled / "lensguard.yaml").write_text("images: ./images\ncanditates: [clip]\n")
        with pytest.raises(ConfigError, match="canditates"):
            create_app(unlabelled)
