"""The local API.

The load-bearing test in this file is `test_reading_the_report_never_runs_a_bakeoff`.
Everything else is plumbing; that one is a methodology guarantee expressed as a route.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from lensguard.cli import bakeoff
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
            store.add_label(conn, sid, "accept" if accept else "reject", scores_were_blind=True)
        conn.commit()
        bakeoff.run(conn, tmp_path / "lensguard.json")
    return tmp_path


@pytest.fixture
def client(project):
    return TestClient(create_app(project))


class TestProject:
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
    def test_it_returns_the_frozen_result(self, client):
        report = client.get("/api/report").json()
        assert report["corpus"]["calibration"] == 8
        assert report["leaderboard"][0]["candidate"] == "good"

    def test_the_holdout_counter_travels_with_the_numbers(self, client):
        report = client.get("/api/report").json()
        assert len(report["holdout_queries"]) == 1, (
            "the count belongs where the numbers it qualifies are read, not in a footnote"
        )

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
    """Reloading on a client-side route must not 404.

    `StaticFiles(html=True)` maps a directory to its index.html but 404s every other
    unmatched path, so `/report` broke until an SPA fallback was added. It is invisible
    until somebody reloads the page on a route they navigated to — which is exactly what
    a user does when they want to show someone the report.
    """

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
