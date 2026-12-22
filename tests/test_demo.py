"""The packaged demo corpus derives its expected finding — model-free.

`lensguard demo` promises a real report in seconds with no model download. This runs the
shipped corpus through the same derivation the demo uses (import -> bake-off) and asserts the
frozen finding. It calls `bakeoff.run` directly, which only does arithmetic on the ledger's
scores, so a green run here on the fast suite (no torch) *is* the proof that the demo needs no
models.
"""

from __future__ import annotations

import hashlib
import http.client
import tarfile

import pytest

from lensguard import demo
from lensguard.cli import bakeoff, importer
from lensguard.config import settings
from lensguard.core import deployment
from lensguard.demo import CORPUS
from lensguard.ledger import db, store

ASSET_MARKER = ".demo-assets-ready"
DEMO_LICENSE = "LICENSE-DREAMBENCH-PLUS"
DEMO_NOTICE = "NOTICE"


def test_the_corpus_ships_in_the_package():
    # The wheel must carry this: it is what lets the demo run with no data to download.
    assert CORPUS.exists()
    assert CORPUS.read_text(encoding="utf-8").startswith("sample_id,split,image")


def test_the_third_party_licence_ships_beside_the_corpus():
    licence = demo.DEMO_DIR / DEMO_LICENSE
    notice = demo.DEMO_DIR / DEMO_NOTICE

    assert hashlib.sha256(licence.read_bytes()).hexdigest() == (
        "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"
    )
    assert "DreamBench++" in notice.read_text(encoding="utf-8")


def test_packaged_demo_reproduces_the_finding(tmp_path):
    ledger = tmp_path / "lensguard.db"
    with db.open_ledger(ledger) as conn:
        summary = importer.load_demo(conn)
        assert store.score_snapshots(conn) == {"clipi": "CLIP-I", "dino": "DINO V1", "dinov2": "DINOv2"}
        report, status = bakeoff.run(conn, tmp_path)

    assert summary["samples"] == 150
    assert status == "frozen"

    # The finding the demo exists to show: three metrics beat chance. The report lists
    # them in order, ranks none and leaves the choice of a gate to the researcher.
    assert "chosen" not in report
    assert report["honesty"]["no_candidate_beat_chance"] is False
    assert [e["candidate"] for e in report["leaderboard"]] == ["clipi", "dino", "dinov2"]
    assert deployment.options(report) == {"clipi": True, "dino": True, "dinov2": True}

    board = {e["candidate"]: e for e in report["leaderboard"] if e.get("applicable")}
    assert board["clipi"]["heldout"]["youden_j"] == pytest.approx(0.5714, abs=1e-3)
    for name in ("clipi", "dino", "dinov2"):
        assert board[name]["heldout"]["beats_chance"] is True


def _tarball(tmp_path, *, omitted_legal=None):
    """A tiny release archive and its sha256 — stands in for the public asset."""
    src = tmp_path / "src"
    (src / "images").mkdir(parents=True)
    (src / "references").mkdir(parents=True)
    (src / "images" / "a.jpg").write_bytes(b"generated-a")
    (src / "references" / "a.jpg").write_bytes(b"source-a")
    if omitted_legal != DEMO_LICENSE:
        (src / DEMO_LICENSE).write_text("Apache License\n", encoding="utf-8")
    if omitted_legal != DEMO_NOTICE:
        (src / DEMO_NOTICE).write_text("DreamBench++ attribution\n", encoding="utf-8")
    tarball = tmp_path / "images.tar.gz"
    with tarfile.open(tarball, "w:gz") as tf:
        tf.add(src / "images", arcname="images")
        tf.add(src / "references", arcname="references")
        if omitted_legal != DEMO_LICENSE:
            tf.add(src / DEMO_LICENSE, arcname=DEMO_LICENSE)
        if omitted_legal != DEMO_NOTICE:
            tf.add(src / DEMO_NOTICE, arcname=DEMO_NOTICE)
    return tarball, hashlib.sha256(tarball.read_bytes()).hexdigest()


def _point_at(monkeypatch, project, tarball, sha):
    monkeypatch.setattr(demo, "demo_project_dir", lambda: project)
    monkeypatch.setattr(
        demo,
        "_load_manifest",
        lambda: {
            "images": {
                "url": tarball.as_uri(),
                "sha256": sha,
                "bytes": tarball.stat().st_size,
                "sentinel": ASSET_MARKER,
            }
        },
    )


def test_ensure_demo_project_fetches_and_caches(tmp_path, monkeypatch):
    tarball, sha = _tarball(tmp_path)
    project = tmp_path / "proj"
    _point_at(monkeypatch, project, tarball, sha)

    out = demo.ensure_demo_project()

    assert out == project
    assert demo.is_demo_project(project)
    assert (project / "corpus.csv").exists()  # copied from the packaged corpus
    assert (project / "images" / "a.jpg").read_bytes() == b"generated-a"
    assert (project / "references" / "a.jpg").exists()
    assert (project / DEMO_LICENSE).read_text(encoding="utf-8") == "Apache License\n"
    assert (project / DEMO_NOTICE).read_text(encoding="utf-8") == "DreamBench++ attribution\n"
    assert (project / ASSET_MARKER).read_text(encoding="utf-8").strip() == sha

    # Idempotent: the sentinel is present, so a second call downloads nothing — proven by
    # pointing the URL at a file that does not exist and still succeeding.
    monkeypatch.setattr(
        demo,
        "_load_manifest",
        lambda: {
            "images": {
                "url": "file:///no/such/file.tar.gz",
                "sha256": sha,
                "bytes": 0,
                "sentinel": ASSET_MARKER,
            }
        },
    )
    assert demo.ensure_demo_project() == project


@pytest.mark.parametrize("missing_name", [DEMO_LICENSE, DEMO_NOTICE])
def test_an_archive_without_redistribution_material_is_rejected(
    tmp_path, monkeypatch, missing_name
):
    tarball, sha = _tarball(tmp_path, omitted_legal=missing_name)
    project = tmp_path / "proj"
    _point_at(monkeypatch, project, tarball, sha)

    with pytest.raises(demo.DemoError, match="redistribution material"):
        demo.ensure_demo_project()

    assert not (project / ASSET_MARKER).exists()


def test_an_incomplete_image_directory_is_replaced_not_accepted_as_cache(tmp_path, monkeypatch):
    tarball, sha = _tarball(tmp_path)
    project = tmp_path / "proj"
    (project / "images").mkdir(parents=True)
    (project / "images" / "left-by-an-interrupted-extract.jpg").write_bytes(b"partial")
    _point_at(monkeypatch, project, tarball, sha)

    demo.ensure_demo_project()

    assert not (project / "images" / "left-by-an-interrupted-extract.jpg").exists()
    assert (project / "images" / "a.jpg").read_bytes() == b"generated-a"
    assert (project / "references" / "a.jpg").read_bytes() == b"source-a"
    assert (project / ASSET_MARKER).read_text(encoding="utf-8").strip() == sha


def test_an_interrupted_extraction_is_not_marked_complete(tmp_path, monkeypatch):
    tarball, sha = _tarball(tmp_path)
    project = tmp_path / "proj"
    _point_at(monkeypatch, project, tarball, sha)

    class InterruptedArchive:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def extractall(self, destination, *, filter):  # noqa: A002
            assert filter == "data"
            (destination / "images").mkdir(parents=True)
            raise tarfile.ReadError("interrupted extraction")

    monkeypatch.setattr(demo.tarfile, "open", lambda _archive: InterruptedArchive())

    with pytest.raises(demo.DemoError, match="interrupted extraction"):
        demo.ensure_demo_project()

    assert not (project / ASSET_MARKER).exists()


def test_ensure_demo_project_rejects_a_tampered_archive(tmp_path, monkeypatch):
    tarball, _ = _tarball(tmp_path)
    project = tmp_path / "proj"
    _point_at(monkeypatch, project, tarball, "0" * 64)  # a checksum that will not match

    with pytest.raises(demo.DemoError):
        demo.ensure_demo_project()
    # Nothing extracted and no sentinel, so a retry starts clean.
    assert not (project / "images").exists()


def test_download_uses_the_configured_timeout(tmp_path, monkeypatch):
    body = b"verified archive bytes"
    seen = {}

    class Response:
        headers = {"Content-Length": str(len(body))}

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, _size):
            chunk, self.body = getattr(self, "body", body), b""
            return chunk

    def urlopen(_url, *, timeout):
        seen["timeout"] = timeout
        return Response()

    monkeypatch.setattr(settings, "demo_download_timeout_seconds", 17.5)
    monkeypatch.setattr(demo.urllib.request, "urlopen", urlopen)

    demo._download(
        "https://example.test/demo.tar.gz",
        tmp_path / "demo.tar.gz",
        expected_sha256=hashlib.sha256(body).hexdigest(),
        expected_bytes=len(body),
    )

    assert seen["timeout"] == 17.5


@pytest.mark.parametrize(
    "failure",
    [TimeoutError("connection stalled"), http.client.IncompleteRead(b"partial", 100)],
)
def test_an_interrupted_download_is_cleaned_up_and_reported(tmp_path, monkeypatch, failure):
    destination = tmp_path / "demo.tar.gz"

    class InterruptedResponse:
        headers = {"Content-Length": "100"}
        reads = 0

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, _size):
            self.reads += 1
            if self.reads == 1:
                return b"partial"
            raise failure

    monkeypatch.setattr(
        demo.urllib.request, "urlopen", lambda *_args, **_kwargs: InterruptedResponse()
    )

    with pytest.raises(demo.DemoError, match="could not download"):
        demo._download(
            "https://example.test/demo.tar.gz",
            destination,
            expected_sha256="0" * 64,
            expected_bytes=100,
        )

    assert not destination.exists()
    assert not destination.with_name(destination.name + ".part").exists()


def test_demo_cache_location_comes_from_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "cache_root", tmp_path)

    assert demo.demo_project_dir() == tmp_path / "demo" / "dreambench-concept"


def test_manifest_is_wellformed():
    images = demo._load_manifest()["images"]
    assert images["url"].endswith(".tar.gz")
    assert len(images["sha256"]) == 64
    assert images["sentinel"] == ASSET_MARKER


def test_prepare_demo_builds_the_report_even_when_images_fail(tmp_path, monkeypatch):
    """The demo must open a full report offline — the leaderboard is from the scores, not the
    images — and re-running must not re-import or re-derive."""
    import shutil

    from lensguard.cli import main

    project = tmp_path / "demo"
    monkeypatch.setattr(demo, "demo_project_dir", lambda: project)

    def offline_ensure():  # copies the corpus (as the real one does) then fails to fetch images
        project.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(demo.CORPUS, project / "corpus.csv")
        raise demo.DemoError("network down")

    monkeypatch.setattr(demo, "ensure_demo_project", offline_ensure)

    out = main._prepare_demo()

    assert out == project
    with db.open_ledger(project / "lensguard.db") as conn:
        assert store.counts(conn)["samples"] == 150
        assert store.latest_run(conn) is not None
        assert store.score_provenance(conn) == {
            name: {"origin": "imported", "source": "DreamBench++"}
            for name in ("clipi", "dino", "dinov2")
        }

    # Idempotent: a second call neither re-imports (which would duplicate) nor re-derives.
    main._prepare_demo()
    with db.open_ledger(project / "lensguard.db") as conn:
        assert store.counts(conn)["samples"] == 150


def test_a_demo_frozen_by_another_version_is_derived_again(tmp_path, monkeypatch):
    # The demo lives in LensGuard's own cache. An upgrade must not leave it on a report
    # this version refuses to show.
    import json
    import shutil

    from lensguard.cli import main
    from lensguard.core import artifact

    project = tmp_path / "demo"
    monkeypatch.setattr(demo, "demo_project_dir", lambda: project)

    def offline_ensure():
        project.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(demo.CORPUS, project / "corpus.csv")
        raise demo.DemoError("network down")

    monkeypatch.setattr(demo, "ensure_demo_project", offline_ensure)
    main._prepare_demo()
    with db.open_ledger(project / "lensguard.db") as conn:
        run = store.latest_run(conn)
        report = json.loads(run["metrics"])
        report["artifact_version"] = 2
        conn.execute("UPDATE runs SET metrics = ? WHERE run_id = ?", (json.dumps(report), run["run_id"]))
        conn.commit()
    (project / artifact.GATE_FILENAME).write_text("{}", encoding="utf-8")

    main._prepare_demo()

    with db.open_ledger(project / "lensguard.db") as conn:
        assert store.counts(conn)["samples"] == 150
        rebuilt = json.loads(store.latest_run(conn)["metrics"])
    assert rebuilt["artifact_version"] == artifact.ARTIFACT_VERSION
    assert not (project / artifact.GATE_FILENAME).exists()
    assert (project / "corpus.csv").is_file()


def test_demo_command_is_registered():
    from typer.testing import CliRunner

    from lensguard.cli.main import app

    result = CliRunner().invoke(app, ["demo", "--help"])
    assert result.exit_code == 0
    assert "demo" in result.output.lower()
