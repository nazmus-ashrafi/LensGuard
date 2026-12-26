"""The local API.

The load-bearing test in this file is `test_reading_the_report_never_runs_a_bakeoff`.
Everything else is plumbing; that one is a methodology guarantee expressed as a route.
"""

from __future__ import annotations

import json
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from lensguard import demo
from lensguard.project import ConfigError
from lensguard.cli import bakeoff, importer
from lensguard.ledger import db, store
from lensguard.server.app import create_app


def local_client(app):
    return TestClient(app, base_url="http://127.0.0.1")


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
        bakeoff.run(conn, tmp_path)
    return tmp_path


@pytest.fixture
def client(project):
    return local_client(create_app(project))


def test_only_local_hosts_can_read_the_project(client):
    assert client.get("/api/project", headers={"Host": "localhost:8421"}).status_code == 200
    assert client.get("/api/project", headers={"Host": "evil.example"}).status_code == 400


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
        client = local_client(launch.call_args.args[0])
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
            importer.load_demo(conn)
            conn.execute("UPDATE scores SET origin='unknown', source=NULL")
            report, _ = bakeoff.run(conn, tmp_path)
            del report["score_provenance"]
            original = json.dumps(report)
            conn.execute("UPDATE runs SET metrics = ?", (original,))
            conn.commit()

        client = local_client(create_app(tmp_path))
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

        report = local_client(create_app(project)).get("/api/report").json()

        assert report["demo"] is True

    def test_a_report_from_another_version_is_refused_without_rewriting_it(self, project):
        with db.open_ledger(project / db.DB_FILENAME) as conn:
            run = store.latest_run(conn)
            report = json.loads(run["metrics"])
            report["artifact_version"] = 2
            original = json.dumps(report)
            conn.execute("UPDATE runs SET metrics = ? WHERE run_id = ?", (original, run["run_id"]))
            conn.commit()

        client = local_client(create_app(project))
        shown = client.get("/api/report")
        assert shown.status_code == 409
        assert "new project folder" in shown.json()["detail"]
        figure = client.get("/api/figure", params={
            "run_id": run["run_id"], "candidate": "good", "chart": "roc",
            "style": "studio", "format": "svg",
        })
        assert figure.status_code == 409
        with db.open_ledger(project / db.DB_FILENAME) as conn:
            assert store.latest_run(conn)["metrics"] == original
            assert len(store.holdout_queries(conn)) == 1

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
        response = local_client(create_app(tmp_path)).get("/api/report")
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
        assert local_client(create_app(project)).get("/api/images/s0").status_code == 403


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
        response = local_client(create_app(project)).get("/api/images/s0/reference")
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
        assert local_client(create_app(project)).get("/api/images/s0/reference").status_code == 403


class TestNoLedger:
    def test_every_route_says_what_to_run(self, tmp_path):
        client = local_client(create_app(tmp_path))
        for route in ("/api/project", "/api/report", "/api/images/x"):
            response = client.get(route)
            assert response.status_code == 404
            assert "lensguard import" in response.json()["detail"]


class TestTheStudioBundle:
    def test_a_missing_bundle_names_the_build_command(self, project, monkeypatch):
        """A build-step problem gets a build-step message, not a bare 404."""
        from lensguard.server import app as server_app

        monkeypatch.setattr(server_app, "STATIC_DIR", project / "nonexistent")
        response = local_client(server_app.create_app(project)).get("/")
        assert response.status_code == 200
        assert "pnpm build" in response.json()["fix"]


class TestDeepLinks:
    """Unknown browser paths reach the Studio so it can render its missing-page view."""

    @pytest.fixture
    def studio(self, project, monkeypatch, tmp_path):
        from lensguard.server import app as server_app

        bundle = tmp_path / "bundle"
        (bundle / "assets").mkdir(parents=True)
        (bundle / "index.html").write_text("<!doctype html><title>Studio</title>", encoding="utf-8")
        (bundle / "assets" / "app.js").write_text("console.log(1)", encoding="utf-8")
        monkeypatch.setattr(server_app, "STATIC_DIR", bundle)
        return local_client(server_app.create_app(project))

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


def test_note_endpoint_is_removed(client):
    assert client.post("/api/samples/s0/note", json={"note": "text"}).status_code in (404, 405)
    assert "/api/samples/{sample_id}/note" not in client.get("/api/openapi.json").json()["paths"]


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
    return local_client(create_app(unlabelled))


class TestTheLabelQueue:
    def test_pages_allow_navigation_to_labelled_images(self, labelling, monkeypatch):
        from lensguard.config import settings

        monkeypatch.setattr(settings, "label_page_size", 2)
        labelling.post("/api/labels/u0", json={"verdict": "accept"})
        resumed = labelling.get("/api/label/queue").json()
        assert resumed["locked"] is False
        assert resumed["sample"]["sample_id"] == "u1"
        assert [s["sample_id"] for s in resumed["images"]] == ["u0", "u1"]
        assert resumed["images"][0]["verdict"] == "accept"
        page = labelling.get("/api/label/queue?index=2").json()
        assert [s["sample_id"] for s in page["images"]] == ["u2", "u3"]
        assert page["index"] == 2
        assert page["page_size"] == 2
        assert page["sample"]["prompt"] == "prompt 2"
        assert labelling.get("/api/label/queue?index=0").json()["sample"]["sample_id"] == "u0"
        assert labelling.get("/api/label/queue?index=4").status_code == 404
        assert labelling.get("/api/label/queue?index=-1").status_code == 422

    def test_an_old_retraction_counts_as_unlabelled(self, labelling, unlabelled):
        with db.open_ledger(unlabelled / db.DB_FILENAME) as conn:
            for verdict in ("accept", None):
                store.add_label(conn, "u0", verdict, provenance=store.STUDIO, scores_were_blind=True)
            conn.commit()
        page = labelling.get("/api/label/queue").json()
        assert page["images"][0]["verdict"] is None
        assert page["sample"]["sample_id"] == "u0"
        assert page["counts"]["labelled"] == 0

    def test_advances_past_judged_images_and_wraps_to_unfinished_work(self, labelling):
        def accept(sid):
            return labelling.post(f"/api/labels/{sid}", json={"verdict": "accept"}).json()

        accept("u2")
        assert accept("u1")["sample"]["sample_id"] == "u3"
        assert accept("u3")["sample"]["sample_id"] == "u0"
        done = accept("u0")
        assert done["counts"]["labelled"] == 4
        assert done["sample"]["sample_id"] == "u0"
        assert len(labelling.get("/api/label/queue").json()["images"]) == 4

    def test_empty_project_has_no_selected_image(self, tmp_path):
        with db.open_ledger(tmp_path / db.DB_FILENAME):
            pass
        page = local_client(create_app(tmp_path)).get("/api/label/queue").json()
        assert page["images"] == []
        assert page["sample"] is None

    def test_file_names_are_withheld_until_verdicts_are_locked(self, labelling, unlabelled):
        def names(page):
            return [image["filename"] for image in page["images"]]

        assert names(labelling.get("/api/label/queue").json()) == [None] * 4
        for i in range(4):
            page = labelling.post(f"/api/labels/u{i}", json={"verdict": "accept"}).json()
            assert names(page) == [None] * 4
        # Every image has a verdict now, but each verdict can still be changed.
        assert names(labelling.get("/api/label/queue").json()) == [None] * 4

        with db.open_ledger(unlabelled / db.DB_FILENAME) as conn:
            store.add_score(conn, "u0", "clip", 0.42)
            conn.commit()
        page = labelling.get("/api/label/queue").json()
        assert page["locked"] is True
        assert names(page) == [f"u{i}.png" for i in range(4)]

    def test_queue_omits_rejection_reasons(self, labelling):
        assert "failure_tags" not in labelling.get("/api/label/queue").json()


def test_failure_summary_endpoint_is_removed(client):
    assert client.get("/api/failures").status_code == 404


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

        body = local_client(create_app(unlabelled)).get("/api/label/queue").json()
        assert len(body["images"]) == 4
        assert body["locked"]
        for image in body["images"]:
            assert set(image) == {"sample_id", "filename", "thumbnail_url", "verdict"}
            assert image["filename"] == f"{image['sample_id']}.png"
            assert image["thumbnail_url"] == f"/api/images/{image['sample_id']}"
        assert "split" not in json.dumps(body)
        serialised = json.dumps(body)
        assert "0.9134" not in serialised and "score" not in serialised.lower() and "clip" not in serialised, (
            f"the labelling payload must carry no score in any form: {serialised}"
        )

    def test_a_queued_sample_carries_only_what_a_human_needs_to_judge(self, labelling):
        sample = labelling.get("/api/label/queue").json()["sample"]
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
        labelling.post("/api/labels/u1", json={"verdict": "reject"})
        with db.open_ledger(unlabelled / db.DB_FILENAME) as conn:
            row = store.latest_labels(conn)["u1"]
        assert row["provenance"] == "studio"
        assert row["scores_were_blind"] == 1
        assert row["verdict"] == "reject"

    @pytest.mark.parametrize("reason", ["scoring", "held-out"])
    def test_a_lock_prevents_changes_to_any_sample(self, labelling, unlabelled, reason):
        with db.open_ledger(unlabelled / db.DB_FILENAME) as conn:
            if reason == "scoring":
                store.add_score(conn, "u2", "clip", 0.42)
            else:
                store.start_run(conn, "r", "bake-off", "hash", ["clip"], 4)
                store.record_holdout_query(conn, "r", "hash", 1, 1)
            conn.commit()

        response = labelling.post("/api/labels/u0", json={"verdict": "accept"})
        assert response.status_code == 409
        assert reason in response.json()["detail"].lower()
        page = labelling.get("/api/label/queue").json()
        assert page["locked"] is True
        assert page["lock_reason"] == response.json()["detail"]
        assert page["counts"]["labelled"] == 0

    def test_imported_verdicts_are_locked(self, unlabelled, labelling):
        with db.open_ledger(unlabelled / db.DB_FILENAME) as conn:
            store.add_score(conn, "u0", "clip", 0.45, origin=store.IMPORTED, source="Lab")
            store.add_label(conn, "u0", "accept", provenance=store.IMPORTED, scores_were_blind=False)
            conn.commit()
        assert labelling.post("/api/labels/u0", json={"verdict": "reject"}).status_code == 409
        assert labelling.get("/api/label/queue").json()["images"][0]["verdict"] == "accept"

    def test_it_returns_ledger_counts_rather_than_letting_the_screen_tally(self, labelling):
        first = labelling.post("/api/labels/u0", json={"verdict": "accept"}).json()
        assert first["counts"] == {"samples": 4, "labelled": 1, "verdicts": {"accept": 1}}
        second = labelling.post("/api/labels/u1", json={"verdict": "reject"}).json()
        assert second["counts"]["verdicts"] == {"accept": 1, "reject": 1}

    def test_an_unknown_verdict_is_refused(self, labelling):
        assert labelling.post("/api/labels/u0", json={"verdict": "maybe"}).status_code == 422

    def test_an_unknown_sample_is_refused(self, labelling):
        assert labelling.post("/api/labels/ghost", json={"verdict": "accept"}).status_code == 404


    def test_replacement_preserves_both_verdicts_but_only_counts_the_latest(
        self, labelling, unlabelled
    ):
        labelling.post("/api/labels/u0", json={"verdict": "accept"})
        result = labelling.post("/api/labels/u0", json={"verdict": "reject"}).json()
        assert result["counts"] == {"samples": 4, "labelled": 1, "verdicts": {"reject": 1}}
        assert result["images"][0]["verdict"] == "reject"
        with db.open_ledger(unlabelled / db.DB_FILENAME) as conn:
            rows = conn.execute("SELECT verdict FROM labels ORDER BY label_id")
            assert [r["verdict"] for r in rows] == ["accept", "reject"]

    def test_the_undo_route_is_gone(self, labelling):
        labelling.post("/api/labels/u0", json={"verdict": "accept"})
        assert labelling.post("/api/labels/u0/undo").status_code in (404, 405)
        paths = labelling.get("/api/openapi.json").json()["paths"]
        assert "/api/labels/{sample_id}/undo" not in paths


CONFIG = """
project: configured-project

images: ./images

candidates:
  - name: good
    measures: Does it keep the subject's identity?
    misses: Blind to the prompt.
"""


@pytest.fixture
def configured(unlabelled):
    (unlabelled / "lensguard.yaml").write_text(CONFIG, encoding="utf-8")
    return local_client(create_app(unlabelled))


class TestTheConfigReachesTheScreens:
    def test_a_project_without_a_config_still_works_on_the_defaults(self, labelling):
        # An `import`-created project has no YAML, and must not need one.
        assert labelling.get("/api/project").json()["explanations"] == []

    def test_candidate_explanations_travel_to_the_report(self, configured):
        explanations = configured.get("/api/project").json()["explanations"]
        assert explanations == [{
            "candidate": "good",
            "measures": "Does it keep the subject's identity?",
            "misses": "Blind to the prompt.",
            "higher_is_better": True,
        }]

    @pytest.mark.parametrize(("route", "key"), [
        ("/api/project", "description"),
        ("/api/label/queue", "label_type"),
    ])
    def test_unused_settings_are_absent(self, configured, route, key):
        assert key not in configured.get(route).json()

    def test_a_broken_config_stops_the_server_rather_than_half_configuring_it(
        self, unlabelled
    ):
        (unlabelled / "lensguard.yaml").write_text("images: ./images\ncanditates: [clip]\n", encoding="utf-8")
        with pytest.raises(ConfigError, match="canditates"):
            create_app(unlabelled)


class TestFigureExport:
    @pytest.fixture
    def params(self, client):
        report = client.get("/api/report").json()
        return dict(run_id=report["run_id"], candidate="good", chart="roc",
                    style="publication", format="svg")

    @pytest.mark.parametrize("field,value,status", [
        ("run_id", "stale", 409), ("candidate", "absent", 404),
        ("chart", "unknown", 422), ("format", "html", 422), ("style", "other", 422),
    ])
    def test_request_must_match_the_saved_run(self, client, params, field, value, status):
        response = client.get("/api/figure", params={**params, field: value})
        assert response.status_code == status

    def test_missing_extra_explains_install(self, client, params, monkeypatch):
        import sys

        monkeypatch.setitem(sys.modules, "matplotlib", None)
        response = client.get("/api/figure", params=params)
        assert response.status_code == 503
        assert "lensguard[figures]" in response.json()["detail"]

    @pytest.mark.parametrize("chart", ["roc", "separation", "matrix", "agreement"])
    @pytest.mark.parametrize("style,fmt", [("studio", "pdf"), ("publication", "svg")])
    def test_vector_download_uses_saved_results(self, client, params, project, monkeypatch,
                                               chart, style, fmt):
        pytest.importorskip("matplotlib")
        monkeypatch.setattr(bakeoff, "build_report", lambda *_: pytest.fail("refit"))
        monkeypatch.setattr(store, "rows_for_split", lambda *_: pytest.fail("read live rows"))
        before = (project / "lensguard.json").read_bytes()
        params.update(chart=chart, style=style, format=fmt)
        response = client.get("/api/figure", params=params)
        assert response.status_code == 200
        assert "attachment" in response.headers["content-disposition"]
        if fmt == "pdf":
            assert response.content.startswith(b"%PDF")
        else:
            assert b"<svg" in response.content and b"<image" not in response.content
            assert b"good" in response.content
        assert (project / "lensguard.json").read_bytes() == before
        with db.open_ledger(project / db.DB_FILENAME) as conn:
            assert len(store.holdout_queries(conn)) == 1

    @pytest.mark.parametrize("chart", ["matrix", "separation"])
    def test_incomplete_sample_list_cannot_be_presented_as_complete(self, client, project,
                                                                    params, chart):
        pytest.importorskip("matplotlib")
        with db.open_ledger(project / db.DB_FILENAME) as conn:
            report = json.loads(store.latest_run(conn)["metrics"])
            report["samples"].pop(0)
            conn.execute("UPDATE runs SET metrics = ? WHERE run_id = ?",
                         (json.dumps(report), params["run_id"]))
            conn.commit()
        response = client.get("/api/figure", params={**params, "chart": chart, "split": "all"})
        assert response.status_code == 422
        assert "incomplete" in response.json()["detail"]


class TestTheRandomOrder:
    ORDER = ["u3", "u0", "u4", "u1", "u2"]

    @pytest.fixture
    def shuffled(self, tmp_path, monkeypatch):
        from lensguard.config import settings

        monkeypatch.setattr(settings, "label_page_size", 2)
        with db.open_ledger(tmp_path / db.DB_FILENAME) as conn:
            store.set_project(conn, "shuffled")
            for sid in sorted(self.ORDER):
                store.add_sample(conn, sid, "calibration", f"images/{sid}.png",
                                 label_position=self.ORDER.index(sid))
            conn.commit()
        return tmp_path

    def test_each_image_comes_up_once_across_pages_and_a_restart(self, shuffled):
        client = local_client(create_app(shuffled))
        page = client.get("/api/label/queue").json()
        seen = []
        for position in range(5):
            assert page["index"] == position
            assert page["label_order"] == "random"
            seen.append(page["sample"]["sample_id"])
            page = client.post(f"/api/labels/{seen[-1]}", json={"verdict": "accept"}).json()
            if position == 2:
                client = local_client(create_app(shuffled))
                page = client.get("/api/label/queue").json()
        assert seen == self.ORDER
        listed = [client.get(f"/api/label/queue?index={i}").json()["images"] for i in (0, 2, 4)]
        assert [image["sample_id"] for images in listed for image in images] == self.ORDER

    def test_a_project_without_a_random_order_does_not_claim_one(self, labelling):
        assert labelling.get("/api/label/queue").json()["label_order"] is None
