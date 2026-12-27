"""Rejected CSVs must leave the project ready for a corrected import."""

from __future__ import annotations

import re
import pytest
from click import unstyle
from typer.testing import CliRunner

from lensguard.cli.main import app
from lensguard.ledger import db, store

runner = CliRunner()


def test_file_source_reaches_the_ledger_and_conflicts_allow_retry(tmp_path):
    for name in ("a.png", "b.png", "c.png", "d.png"):
        (tmp_path / name).write_bytes(name.encode())
    path = tmp_path / "scores.csv"
    path.write_text(
        "sample_id,split,image,verdict,dino_score,dino_score_source,dino_score_snapshot\n"
        "a,calibration,a.png,accept,0.9,Lab A,v1\n"
        "b,heldout,b.png,reject,0.1,,v1\n"
        "c,calibration,c.png,reject,0.2,,v1\n"
        "d,heldout,d.png,accept,0.8,,v1\n", encoding="utf-8"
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


def test_help_records_imported_verdicts_as_a_neutral_fact():
    result = runner.invoke(app, ["import", "--help"])
    # Rich keeps ANSI styling in CliRunner output on Linux but not on every macOS
    # terminal. Remove presentation codes before asserting the words users can read.
    output = " ".join(unstyle(result.output).split())

    assert result.exit_code == 0
    assert "img-001,images/001.png,calibration,accept,0.72,DINO V1,DreamBench++" in output
    assert "LensGuard records these verdicts as imported." in output
    assert "cannot verify" not in output


def test_rejected_import_removes_the_ledger_it_created(tmp_path):
    """A CSV the importer rejects must not leave a ledger that blocks the retry."""
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("not,a,corpus\n1,2,3\n", encoding="utf-8")  # missing every required column
    ledger = tmp_path / "lensguard.db"

    result = runner.invoke(
        app, ["import", str(bad_csv), "--name", "x"]
    )

    assert result.exit_code == 1
    assert not ledger.exists()


def test_a_good_import_keeps_its_ledger(tmp_path):
    """The cleanup must fire only on failure — a successful import keeps its ledger."""
    for name in ("a.png", "b.png", "c.png", "d.png"):
        (tmp_path / name).write_bytes(name.encode())
    good_csv = tmp_path / "corpus.csv"
    good_csv.write_text(
        "sample_id,split,image,verdict,clip_score,clip_score_snapshot,clip_score_source\n"
        "a,calibration,a.png,accept,0.9,v1,self\n"
        "b,heldout,b.png,reject,0.1,v1,self\n"
        "c,calibration,c.png,reject,0.2,v1,self\n"
        "d,heldout,d.png,accept,0.8,v1,self\n",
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


@pytest.mark.parametrize(("field", "value"), [
    ("sample_id", ""), ("sample_id", "a"), ("image", ""), ("image", "missing.png"),
    ("split", "test"), ("split", "calibration"), ("verdict", ""),
    ("verdict", "maybe"), ("dino_score", "NaN"), ("dino_score", "oops"),
    ("dino_score_snapshot", ""), ("dino_score_source", ""),
    ("dino_score_source", "other"), ("dino_score_snapshot", "v2"),
])
def test_invalid_rows_name_the_field_and_allow_retry(tmp_path, field, value):
    csv = tmp_path / "scores.csv"
    for name in ("a.png", "b.png", "c.png", "d.png"):
        (tmp_path / name).write_bytes(name.encode())
    header = "sample_id,image,split,verdict,dino_score,dino_score_snapshot,dino_score_source"
    first = "a,a.png,calibration,accept,0.8,v1,self"
    last = "b,b.png,heldout,reject,0.2,v1,self"
    # After the row under test, so its row number stays 3: each split needs both verdicts.
    balance = ["c,c.png,calibration,reject,0.3,v1,self", "d,d.png,heldout,accept,0.7,v1,self"]
    bad = last.split(",")
    bad[header.split(",").index(field)] = value
    csv.write_text("\n".join([header, first, ",".join(bad), *balance]), encoding="utf-8")
    result = runner.invoke(app, ["import", str(csv)])
    # Moving the only held-out reject to calibration leaves held-out with one verdict.
    where = "heldout rows need both" if (field, value) == ("split", "calibration") else "Row 3"
    assert result.exit_code == 1 and where in result.output and field in result.output, result.output
    assert not (tmp_path / db.DB_FILENAME).exists()
    csv.write_text("\n".join([header, first, last, *balance]), encoding="utf-8")
    assert runner.invoke(app, ["import", str(csv)]).exit_code == 0


def write_four(tmp_path, *, last="d.png", references=("", "", "", "")):
    """Four scored images, one per split and verdict. Three copies stand beside them."""
    for name in ("a", "b", "c", "d", "r", "s", "t"):
        (tmp_path / f"{name}.png").write_bytes(name.encode())
    (tmp_path / "copy-of-a.png").write_bytes(b"a")
    (tmp_path / "copy-of-c.png").write_bytes(b"c")
    (tmp_path / "copy-of-r.png").write_bytes(b"r")
    rows = [("a", "calibration", "a.png", "accept"), ("b", "calibration", "b.png", "reject"),
            ("c", "heldout", "c.png", "accept"), ("d", "heldout", last, "reject")]
    path = tmp_path / "scores.csv"
    path.write_text(
        "sample_id,split,image,verdict,reference,x_score,x_score_snapshot,x_score_source\n" + "".join(
            f"{','.join(row)},{reference},0.5,v1,self\n" for row, reference in zip(rows, references, strict=True)
        ), encoding="utf-8")
    return runner.invoke(app, ["import", str(path)])


@pytest.mark.parametrize(("last", "rows"), [
    ("a.png", "2 and 5"), ("copy-of-a.png", "2 and 5"), ("c.png", "4 and 5"), ("copy-of-c.png", "4 and 5"),
])
def test_an_output_image_in_two_rows_is_refused(tmp_path, last, rows):
    """🔴 By name or by content, on both sides of the split or on one.

    On both sides, a threshold would be tested on an image it was fitted on. On one side, the image
    would count twice, here with opposite verdicts.
    """
    result = write_four(tmp_path, last=last)
    assert result.exit_code == 1
    assert f"1 output image is listed more than once, for example in rows {rows}." in result.output
    assert not (tmp_path / db.DB_FILENAME).exists()


@pytest.mark.parametrize(("references", "line"), [
    (("r.png", "s.png", "copy-of-r.png", "t.png"), "on both sides of the split: 1 of 3"),
    (("r.png", "r.png", "s.png", "t.png"), None),
])
def test_a_reference_image_on_both_sides_is_only_counted(tmp_path, references, line):
    result = write_four(tmp_path, references=references)
    assert result.exit_code == 0, result.output
    assert line in result.output if line else "both sides" not in result.output


def test_bake_off_says_that_imported_verdicts_are_locked_already(tmp_path):
    """The import locked them, and no score is computed that could lock them now."""
    assert write_four(tmp_path).exit_code == 0
    output = runner.invoke(app, ["bake-off", str(tmp_path), "--yes"]).output
    assert "Imported verdicts are locked.\n" in output
    assert "Scoring locks verdicts" not in output


def test_import_and_bake_off_colour_a_message_by_its_kind(tmp_path):
    write_four(tmp_path, references=("r.png", "s.png", "copy-of-r.png", "t.png"))
    (tmp_path / db.DB_FILENAME).unlink()
    commands = (["import", str(tmp_path / "scores.csv")], *[["bake-off", str(tmp_path), "--yes"]] * 2)
    output = "".join(runner.invoke(app, command, color=True).output for command in commands)
    for colour, text in ((33, "Reference images on both sides"), (33, "No score direction is declared for x"),
                         (32, "Held-out data can be evaluated only once"),
                         (32, "Held-out data was not evaluated again")):
        assert re.search(rf"\x1b\[{colour}m[^\x1b]*{text}", output), text


def test_completeness_precedes_declaration_consistency(tmp_path):
    path = tmp_path / "scores.csv"
    (tmp_path / "a.png").write_bytes(b"image")
    path.write_text(
        "sample_id,image,split,verdict,dino_score,dino_score_snapshot,dino_score_source\n"
        "a,a.png,calibration,accept,0.8,v1,self\n"
        "b,a.png,heldout,reject,0.2,v2,self\n"
        "c,a.png,heldout,reject,0.1,,self\n", encoding="utf-8"
    )
    result = runner.invoke(app, ["import", str(path)])
    assert "Row 4 is missing `dino_score_snapshot`" in result.output
    assert not (tmp_path / db.DB_FILENAME).exists()


def test_import_needs_at_least_one_actual_score(tmp_path):
    path = tmp_path / "scores.csv"
    (tmp_path / "a.png").write_bytes(b"image")
    path.write_text(
        "sample_id,image,split,verdict,dino_score\n"
        "a,a.png,calibration,accept,\n"
        "b,a.png,heldout,reject,\n", encoding="utf-8"
    )
    result = runner.invoke(app, ["import", str(path)])
    assert result.exit_code == 1 and "dino_score" in result.output
    assert not (tmp_path / db.DB_FILENAME).exists()


@pytest.mark.parametrize(("column", "candidates", "assumed"), [
    ("dists", None, True),
    ("LPIPS", None, True),  # names are case-sensitive, so this is not the built-in lpips
    ("dists", "dists", True),
    ("dists", "{name: dists, higher_is_better: false}", False),
    ("dists", "{name: dists, higher_is_better: true}", False),
    ("lpips", None, False),
])
def test_an_assumed_score_direction_is_stated(tmp_path, column, candidates, assumed):
    """A distance read as higher-is-better gets a reversed threshold and no error."""
    if candidates:
        (tmp_path / "lensguard.yaml").write_text(
            f"images: .\ncandidates:\n  - {candidates}\n", encoding="utf-8"
        )
    header = f"sample_id,image,split,verdict,{column}_score,{column}_score_snapshot"
    rows = ["a,a.png,calibration,accept,0.1", "b,b.png,heldout,reject,0.9",
            "c,c.png,calibration,reject,0.8", "d,d.png,heldout,accept,0.2"]
    for row in rows:
        (tmp_path / f"{row[0]}.png").write_bytes(row[0].encode())
    csv = tmp_path / "scores.csv"
    csv.write_text("\n".join([header, *(f"{row},v1" for row in rows)]), encoding="utf-8")
    result = runner.invoke(app, ["import", str(csv), "--source", "Lab A"])
    assert result.exit_code == 0, result.output
    output = " ".join(result.output.split())
    assert (f"No score direction is declared for {column}. Higher scores are read as better "
            "for undeclared directions." in output) is assumed
    assert ("`higher_is_better: false`" in output) is assumed


def test_the_score_counts_line_up_whatever_the_length_of_a_name(tmp_path):
    names = ["clip", "a-metric-with-a-long-name"]
    rows = ["sample_id,split,image,verdict," + ",".join(f"{n}_score,{n}_score_snapshot" for n in names)]
    for i in range(12):
        (tmp_path / f"{i}.png").write_bytes(bytes([i]))
        verdict = "accept" if i % 2 else "reject"
        rows.append(f"{i},{'heldout' if i > 7 else 'calibration'},{i}.png,{verdict},0.{i},v1,0.{i},v1")
    (tmp_path / "corpus.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    result = runner.invoke(app, ["import", str(tmp_path / "corpus.csv"), "--source", "Lab A"])
    assert result.exit_code == 0, result.output
    lines = [line for line in unstyle(result.output).splitlines() if re.fullmatch(r"    \S+ +12", line)]
    assert len(lines) == 2
    assert len({len(line) for line in lines}) == 1, lines
