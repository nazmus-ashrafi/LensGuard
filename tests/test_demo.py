"""The packaged demo corpus derives its expected finding — model-free.

`lensguard demo` promises a real report in seconds with no model download. This runs the
shipped corpus through the same derivation the demo uses (import -> bake-off) and asserts the
frozen finding. It calls `bakeoff.run` directly, which only does arithmetic on the ledger's
scores, so a green run here on the fast suite (no torch) *is* the proof that the demo needs no
models.
"""

from __future__ import annotations

import hashlib
import tarfile

import pytest

from lensguard import demo
from lensguard.cli import bakeoff, importer
from lensguard.demo import CORPUS
from lensguard.ledger import db


def test_the_corpus_ships_in_the_package():
    # The wheel must carry this: it is what lets the demo run with no data to download.
    assert CORPUS.exists()
    assert CORPUS.read_text(encoding="utf-8").startswith("sample_id,split,image")


def test_packaged_demo_reproduces_the_finding(tmp_path):
    ledger = tmp_path / "lensguard.db"
    with db.open_ledger(ledger) as conn:
        summary = importer.load(conn, CORPUS, project="demo")
        report, cached = bakeoff.run(conn, tmp_path / "lensguard.json")

    assert summary["samples"] == 150
    assert not cached

    # The finding the demo exists to show: clipi wins, but only just.
    assert report["chosen"]["candidate"] == "clipi"
    assert report["chosen"]["youden_j"] == pytest.approx(0.5714, abs=1e-3)

    board = {e["candidate"]: e for e in report["leaderboard"] if e.get("applicable")}
    for name in ("clipi", "dino", "dinov2"):
        assert board[name]["heldout"]["beats_chance"] is True
    # The honesty machinery on display: the three identity metrics cannot be separated at
    # this sample size, so it refuses to rank them.
    assert set(board["clipi"]["ties_with"]) == {"dino", "dinov2"}


def _tarball(tmp_path):
    """A tiny images/ + references/ archive, and its sha256 — stands in for the release asset."""
    src = tmp_path / "src"
    (src / "images").mkdir(parents=True)
    (src / "references").mkdir(parents=True)
    (src / "images" / "a.jpg").write_bytes(b"generated-a")
    (src / "references" / "a.jpg").write_bytes(b"source-a")
    tarball = tmp_path / "images.tar.gz"
    with tarfile.open(tarball, "w:gz") as tf:
        tf.add(src / "images", arcname="images")
        tf.add(src / "references", arcname="references")
    return tarball, hashlib.sha256(tarball.read_bytes()).hexdigest()


def _point_at(monkeypatch, project, tarball, sha):
    monkeypatch.setattr(demo, "demo_project_dir", lambda: project)
    monkeypatch.setattr(
        demo,
        "_load_manifest",
        lambda: {"images": {"url": tarball.as_uri(), "sha256": sha,
                            "bytes": tarball.stat().st_size, "sentinel": "images"}},
    )


def test_ensure_demo_project_fetches_and_caches(tmp_path, monkeypatch):
    tarball, sha = _tarball(tmp_path)
    project = tmp_path / "proj"
    _point_at(monkeypatch, project, tarball, sha)

    out = demo.ensure_demo_project()

    assert out == project
    assert (project / "corpus.csv").exists()  # copied from the packaged corpus
    assert (project / "images" / "a.jpg").read_bytes() == b"generated-a"
    assert (project / "references" / "a.jpg").exists()

    # Idempotent: the sentinel is present, so a second call downloads nothing — proven by
    # pointing the URL at a file that does not exist and still succeeding.
    monkeypatch.setattr(
        demo, "_load_manifest",
        lambda: {"images": {"url": "file:///no/such/file.tar.gz", "sha256": "x",
                            "bytes": 0, "sentinel": "images"}},
    )
    assert demo.ensure_demo_project() == project


def test_ensure_demo_project_rejects_a_tampered_archive(tmp_path, monkeypatch):
    tarball, _ = _tarball(tmp_path)
    project = tmp_path / "proj"
    _point_at(monkeypatch, project, tarball, "0" * 64)  # a checksum that will not match

    with pytest.raises(demo.DemoError):
        demo.ensure_demo_project()
    # Nothing extracted and no sentinel, so a retry starts clean.
    assert not (project / "images").exists()


def test_manifest_is_wellformed():
    images = demo._load_manifest()["images"]
    assert images["url"].endswith(".tar.gz")
    assert len(images["sha256"]) == 64
    assert images["sentinel"] == "images"
