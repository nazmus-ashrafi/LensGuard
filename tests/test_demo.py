"""The packaged demo corpus derives its expected finding — model-free.

`lensguard demo` promises a real report in seconds with no model download. This runs the
shipped corpus through the same derivation the demo uses (import -> bake-off) and asserts the
frozen finding. It calls `bakeoff.run` directly, which only does arithmetic on the ledger's
scores, so a green run here on the fast suite (no torch) *is* the proof that the demo needs no
models.
"""

from __future__ import annotations

import pytest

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
