"""The `import` command's ledger-file lifecycle.

`db.open_ledger` creates and migrates the ledger file the moment the command opens it —
before the importer has read a line of the CSV. If a rejected CSV leaves that empty ledger
behind, the command's own "already exists" guard then blocks the retry, forcing a manual
`rm` before a corrected CSV can be imported. These pin the cleanup.
"""

from __future__ import annotations

import pytest
from click import unstyle
from typer.testing import CliRunner

from lensguard.cli.main import app
from lensguard.ledger import db, store

runner = CliRunner()


def test_file_source_reaches_the_ledger_and_conflicts_allow_retry(tmp_path):
    for name in ("a.png", "b.png"):
        (tmp_path / name).write_bytes(b"image")
    path = tmp_path / "scores.csv"
    path.write_text(
        "sample_id,split,image,verdict,dino_score,dino_score_source,dino_score_snapshot\n"
        "a,calibration,a.png,accept,0.9,Lab A,v1\n"
        "b,heldout,b.png,reject,0.1,,v1\n"
    )
    ledger = tmp_path / "lensguard.db"
    args = ["import", str(path), "--source"]
    conflict = runner.invoke(app, [*args, "Lab B"])
    assert conflict.exit_code == 1
    assert "conflicts with --source" in conflict.output
    assert not ledger.exists()
    assert runner.invoke(app, [*args, "Lab A"]).exit_code == 0
    with db.open_ledger(ledger) as conn:
        assert store.score_provenance(conn)["dino"] == {"origin": "imported", "source": "Lab A"}
        assert store.score_snapshots(conn) == {"dino": "v1"}


def test_help_describes_imported_label_blindness_as_unverified():
    result = runner.invoke(app, ["import", "--help"])
    # Rich keeps ANSI styling in CliRunner output on Linux but not on every macOS
    # terminal. Remove presentation codes before asserting the words users can read.
    output = " ".join(unstyle(result.output).split())

    assert result.exit_code == 0
    assert (
        "cannot verify whether the labellers could see candidate scores" in output
    )


def test_rejected_import_removes_the_ledger_it_created(tmp_path):
    """A CSV the importer rejects must not leave a ledger that blocks the retry."""
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("not,a,corpus\n1,2,3\n", encoding="utf-8")  # missing every required column
    ledger = tmp_path / "lensguard.db"

    result = runner.invoke(
        app, ["import", str(bad_csv), "--name", "x"]
    )

    assert result.exit_code == 1
    # The bug this guards: open_ledger created the file before the CSV was validated, so a
    # rejected import leaves an empty ledger, and re-running hits "already exists".
    assert not ledger.exists()


def test_a_good_import_keeps_its_ledger(tmp_path):
    """The cleanup must fire only on failure — a successful import keeps its ledger."""
    for name in ("a.png", "b.png"):
        (tmp_path / name).write_bytes(b"image")
    good_csv = tmp_path / "corpus.csv"
    good_csv.write_text(
        "sample_id,split,image,verdict,clip_score\n"
        "a,calibration,a.png,accept,0.9\n"
        "b,heldout,b.png,reject,0.1\n",
        encoding="utf-8",
    )
    ledger = tmp_path / "lensguard.db"

    result = runner.invoke(
        app, ["import", str(good_csv), "--name", "x"]
    )

    assert result.exit_code == 0
    assert ledger.exists()
    with db.open_ledger(ledger) as conn:
        assert store.project_name(conn) == "x"


@pytest.mark.parametrize("command", ["import", "bake-off"])
def test_project_paths_cannot_be_overridden(command):
    help_text = unstyle(runner.invoke(app, [command, "--help"]).output)
    assert "--db" not in help_text
    assert "--out" not in help_text


@pytest.mark.parametrize("command", ["label", "studio", "bake-off"])
def test_missing_ledger_names_both_entry_points(tmp_path, command):
    result = runner.invoke(app, [command, str(tmp_path)])
    assert result.exit_code == 1
    assert str(tmp_path / "lensguard.db") in result.output
    assert "lensguard prepare" in result.output and "lensguard import" in result.output
