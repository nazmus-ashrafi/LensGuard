"""Scores of a researcher's own metric, supplied in a file and frozen at prepare.

The claim this route makes is an order: the scores were fixed before any verdict existed.
`prepare` records the file's digest with the split, `bake-off` refuses a changed file, and
every check that could fail runs before labelling, when correcting a mistake costs nothing.
"""

from __future__ import annotations

import hashlib
import json
import re

import pytest
from click import unstyle
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from lensguard import project
from lensguard.cli import inputs, main, prepare, scoring, supplied
from lensguard.ledger import db, store
from lensguard.server.app import create_app
from tests.test_prepare import build

N = 40


def write_scores(path, values):
    path.write_text(
        "filename,score\n" + "".join(f"{name},{value}\n" for name, value in values.items()),
        encoding="utf-8",
    )
    return path


def scores_project(root, *, entry=None, extra="", values=None):
    """A project whose only candidate reads its scores from mymetric.csv."""
    build(root, {f"{i}.png": f"prompt {i}" for i in range(N)})
    entry = entry if entry is not None else (
        "  - name: mymetric\n    scores: mymetric.csv\n    higher_is_better: true\n"
    )
    (root / "lensguard.yaml").write_text(
        "images: images\nmetadata: metadata.csv\n" + extra + "candidates:\n" + entry,
        encoding="utf-8",
    )
    values = values if values is not None else {f"{i}.png": f"{i / 10}" for i in range(N)}
    return write_scores(root / "mymetric.csv", values)


def prepare_cli(root, monkeypatch):
    monkeypatch.setattr(main, "_report_availability", lambda names: True)
    return CliRunner().invoke(main.app, ["prepare", str(root)])


def assert_nothing_frozen(root):
    ledger = root / db.DB_FILENAME
    if ledger.exists():
        with db.open_ledger(ledger) as conn:
            assert store.workflow(conn) is None
            assert store.counts(conn)["samples"] == 0


def label_in_studio(root):
    """Blind verdicts through the Label screen's API, both verdicts on both sides."""
    with db.open_ledger(root / db.DB_FILENAME) as conn:
        by_split = {split: [r["sample_id"] for r in conn.execute(
            "SELECT sample_id FROM samples WHERE split = ? ORDER BY sample_id", (split,)
        )] for split in store.SPLITS}
    with TestClient(create_app(root), base_url="http://127.0.0.1") as client:
        for ids in by_split.values():
            for i, sid in enumerate(ids):
                verdict = "accept" if i % 2 else "reject"
                response = client.post(f"/api/labels/{sid}", json={"verdict": verdict})
                assert response.status_code == 200, response.text


class TestTheFile:
    def write(self, tmp_path, text, *, encoding="utf-8"):
        (tmp_path / "m.csv").write_bytes(text.encode(encoding))

    def test_each_row_gives_one_score_by_filename(self, tmp_path):
        self.write(tmp_path, "filename,score\na.png,0.25\nb.png, -1e-3 \n")
        assert supplied.read(tmp_path, "m.csv") == {"a.png": 0.25, "b.png": -0.001}

    def test_a_byte_order_mark_is_read(self, tmp_path):
        self.write(tmp_path, "filename,score\na.png,1\n", encoding="utf-8-sig")
        assert supplied.read(tmp_path, "m.csv") == {"a.png": 1.0}

    @pytest.mark.parametrize(("text", "message"), [
        ("filename,value\na.png,1\n", "m.csv needs exactly the columns filename,score"),
        ("filename,score,split\na.png,1,heldout\n", "needs exactly the columns filename,score"),
        ("", "needs exactly the columns filename,score"),
        ("filename,score\na.png,1,2\n", "m.csv line 2 needs two fields"),
        ("filename,score\n,1\n", "m.csv line 2 has no filename"),
        ("filename,score\na.png,\n", "m.csv line 2 needs a number for a.png"),
        ("filename,score\na.png,high\n", "m.csv line 2 needs a number for a.png"),
        ("filename,score\na.png,nan\n", "m.csv line 2 needs a finite number for a.png"),
        ("filename,score\na.png,-inf\n", "m.csv line 2 needs a finite number for a.png"),
        ("filename,score\na.png,1\nb.png,2\na.png,3\n", "m.csv line 4 repeats a.png"),
    ])
    def test_a_malformed_row_names_the_file_and_line(self, tmp_path, text, message):
        self.write(tmp_path, text)
        with pytest.raises(supplied.SuppliedError, match=message):
            supplied.read(tmp_path, "m.csv")


class TestTheDescriptor:
    def test_the_manifest_supplies_the_file_and_its_digest(self):
        manifest = {
            "config": {"candidates": [
                {"name": "clip"},
                {"name": "m", "scores": "scores/m.csv", "higher_is_better": False},
            ]},
            "files": {"scores/m.csv": "ab" * 32},
        }
        found = supplied.candidates(manifest)
        assert list(found) == ["m"]
        assert found["m"].model_snapshot == "scores/m.csv@" + "ab" * 32
        assert found["m"].higher_is_better is False
        assert supplied.candidates(None) == {}


class TestPrepareFreezesTheFile:
    def test_the_digest_is_recorded_before_any_verdict(self, tmp_path, monkeypatch):
        path = scores_project(tmp_path)
        result = prepare_cli(tmp_path, monkeypatch)
        assert result.exit_code == 0, result.output
        assert "Scores frozen: mymetric (mymetric.csv)" in result.output
        assert "lensguard label" in result.output
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        with db.open_ledger(tmp_path / db.DB_FILENAME) as conn:
            manifest = store.input_manifest(conn)
            assert manifest["files"]["mymetric.csv"] == digest
            assert manifest["config"]["candidates"] == [
                {"name": "mymetric", "higher_is_better": True, "scores": "mymetric.csv"}
            ]
            assert store.prepared_snapshots(conn) == {"mymetric": f"mymetric.csv@{digest}"}
            # The scores stay out of the ledger, so the Label screen cannot show them.
            assert store.coverage(conn) == {}
            assert store.label_lock_reason(conn) is None

    def test_rows_for_images_the_sample_leaves_out_are_accepted(self, tmp_path, monkeypatch):
        scores_project(tmp_path, extra="sample: 12\n")
        result = prepare_cli(tmp_path, monkeypatch)
        assert result.exit_code == 0, result.output
        with db.open_ledger(tmp_path / db.DB_FILENAME) as conn:
            assert store.counts(conn)["samples"] == 12

    def test_only_the_selected_images_need_a_score(self, tmp_path, conn):
        scores_project(tmp_path, extra="sample: 12\n")
        config = project.load(tmp_path / "lensguard.yaml")
        with db.open_ledger(tmp_path / "comparison.db") as other:
            prepare.prepare(other, config.model_copy(update={"candidates": ["dino"]}),
                            project_root=tmp_path)
            selected = [r["image"].removeprefix("images/") for r in other.execute(
                "SELECT image FROM samples ORDER BY sample_id")]
        write_scores(tmp_path / "mymetric.csv", dict.fromkeys(selected[1:], "1"))
        with pytest.raises(prepare.PrepareError, match=(
            rf"mymetric.csv has no score for 1 selected image \({selected[0]}\)"
        )):
            prepare.prepare(conn, config, project_root=tmp_path)
        assert store.workflow(conn) is None
        write_scores(tmp_path / "mymetric.csv", dict.fromkeys(selected, "1"))
        assert prepare.prepare(conn, config, project_root=tmp_path)["sampled"] == 12


@pytest.fixture
def conn(tmp_path):
    with db.open_ledger(tmp_path / db.DB_FILENAME) as c:
        yield c


def entry(name="mymetric", scores="mymetric.csv", direction="\n    higher_is_better: true"):
    return f"  - name: {name}\n    scores: {scores}{direction}\n"


@pytest.mark.parametrize(("change", "message"), [
    ({"entry": entry(direction="")}, r"mymetric reads its scores from mymetric\.csv\. Add "
                                     r"`higher_is_better: true`"),
    ({"entry": entry(name="clip")}, r"`clip` names a built-in metric or a local judge"),
    ({"entry": entry(name="ollama:mine:1")}, r"`ollama:mine:1` names a built-in metric"),
    ({"entry": entry(name="''")}, r"The scores in mymetric\.csv need a candidate name"),
    ({"entry": entry() + entry()}, r"mymetric is listed more than once"),
    ({"entry": entry(scores="../outside.csv")}, r"must be a relative path inside the project"),
    ({"entry": entry(scores="absent.csv")}, r"Cannot read absent\.csv"),
    ({"values": {"0.png": "1"}}, r"mymetric\.csv has no score for 39 selected images \(1\.png, "),
    ({"values": {**{f"{i}.png": "1" for i in range(N)}, "other.png": "1"}},
     r"mymetric\.csv lists 1 filename that is not in the image folder \(other\.png\)"),
    ({"values": {**{f"{i}.png": "1" for i in range(N - 1)}, f"{N - 1}.png": "x"}},
     rf"mymetric\.csv line {N + 1} needs a number for {N - 1}\.png"),
])
def test_a_mistake_in_the_scores_is_refused_before_the_freeze(
    tmp_path, monkeypatch, change, message
):
    scores_project(tmp_path, **change)
    result = prepare_cli(tmp_path, monkeypatch)
    assert result.exit_code == 1, result.output
    assert re.search(message, result.output), result.output
    assert_nothing_frozen(tmp_path)


def test_a_file_replaced_during_preparation_is_not_frozen(tmp_path, monkeypatch):
    """A file replaced between its digest and its reading must not be frozen."""
    path = scores_project(tmp_path)
    real_read = supplied.read

    def swap(root, name):
        values = real_read(root, name)
        path.write_text("filename,score\n" + "".join(f"{k},0\n" for k in values),
                        encoding="utf-8")
        return values

    monkeypatch.setattr(supplied, "read", swap)
    result = prepare_cli(tmp_path, monkeypatch)
    assert result.exit_code == 1 and "changed during preparation" in result.output, result.output
    assert_nothing_frozen(tmp_path)


class TestTheBakeOff:
    def test_blind_verdicts_test_the_supplied_scores(self, tmp_path, monkeypatch):
        path = scores_project(tmp_path)
        assert prepare_cli(tmp_path, monkeypatch).exit_code == 0
        label_in_studio(tmp_path)
        result = CliRunner().invoke(main.app, ["bake-off", str(tmp_path), "--yes"])
        assert result.exit_code == 0, (result.output, result.exception)
        assert "reading 40 supplied scores from mymetric.csv" in result.output
        assert "Scores · Supplied · mymetric.csv" in result.output

        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        report = json.loads((tmp_path / "lensguard.json").read_text(encoding="utf-8"))
        assert report["score_provenance"] == {
            "mymetric": {"origin": "supplied", "source": "mymetric.csv"}
        }
        [row] = report["leaderboard"]
        assert row["model_snapshot"] == f"mymetric.csv@{digest}"
        assert row["higher_is_better"] is True and row["coverage"] == N
        assert row["heldout"]["youden_j"] is not None
        assert {s["image"]: s["mymetric_score"] for s in report["samples"]} == {
            f"images/{i}.png": i / 10 for i in range(N)
        }
        assert report["corpus"]["label_provenance"] == "studio"
        assert report["corpus"]["all_labels_blind"] is True

    def test_verdicts_imported_at_prepare_are_compared_with_the_file(self, tmp_path, monkeypatch):
        scores_project(tmp_path, extra="verdicts: verdicts.csv\n")
        (tmp_path / "verdicts.csv").write_text("filename,verdict\n" + "".join(
            f"{i}.png,{'accept' if i % 2 else 'reject'}\n" for i in range(N)
        ), encoding="utf-8")
        prepared = prepare_cli(tmp_path, monkeypatch)
        assert prepared.exit_code == 0, prepared.output
        assert "Next: lensguard bake-off." in prepared.output
        result = CliRunner().invoke(main.app, ["bake-off", str(tmp_path), "--yes"])
        assert result.exit_code == 0, (result.output, result.exception)
        assert "compute" not in prepared.output + result.output
        report = json.loads((tmp_path / "lensguard.json").read_text(encoding="utf-8"))
        assert report["score_provenance"]["mymetric"]["origin"] == "supplied"
        assert report["corpus"]["label_provenance"] == "imported"

    @pytest.mark.parametrize("change", ["file", "direction", "path"])
    def test_a_change_after_prepare_is_refused_before_any_score(
        self, tmp_path, monkeypatch, change
    ):
        path = scores_project(tmp_path)
        assert prepare_cli(tmp_path, monkeypatch).exit_code == 0
        label_in_studio(tmp_path)
        yaml = tmp_path / "lensguard.yaml"
        if change == "file":
            path.write_text(path.read_text(encoding="utf-8").replace("0.5", "0.6"),
                            encoding="utf-8")
        elif change == "direction":
            yaml.write_text(yaml.read_text(encoding="utf-8").replace("true", "false"),
                            encoding="utf-8")
        else:
            (tmp_path / "copy.csv").write_bytes(path.read_bytes())
            yaml.write_text(yaml.read_text(encoding="utf-8").replace("mymetric.csv", "copy.csv"),
                            encoding="utf-8")
        result = CliRunner().invoke(main.app, ["bake-off", str(tmp_path), "--yes"])
        assert result.exit_code == 1, result.output
        expected = "mymetric.csv changed" if change == "file" else "candidates or directions changed"
        assert expected in result.output
        with db.open_ledger(tmp_path / db.DB_FILENAME) as conn:
            assert store.coverage(conn) == {}
            assert not store.holdout_queries(conn)


class TestReadingIsResumable:
    @pytest.fixture
    def prepared(self, tmp_path, conn):
        scores_project(tmp_path)
        prepare.prepare(conn, project.load(tmp_path / "lensguard.yaml"), project_root=tmp_path)
        return conn, tmp_path

    def test_a_second_pass_reads_nothing_again(self, prepared):
        conn, root = prepared
        [first] = scoring.score_corpus(conn, ["mymetric"], project_root=root)
        assert (first.scored, first.skipped) == (N, 0)
        [again] = scoring.score_corpus(conn, ["mymetric"], project_root=root)
        assert (again.scored, again.already_had) == (0, N)
        assert store.score_provenance(conn) == {
            "mymetric": {"origin": store.SUPPLIED, "source": "mymetric.csv"}
        }

    def test_an_interrupted_pass_reads_only_the_rest(self, prepared):
        conn, root = prepared
        scoring.score_corpus(conn, ["mymetric"], project_root=root)
        conn.execute("DELETE FROM scores WHERE sample_id IN ('0', '1')")
        conn.commit()
        [result] = scoring.score_corpus(conn, ["mymetric"], project_root=root)
        assert result.scored == 2
        assert store.coverage(conn) == {"mymetric": N}

    def test_scores_from_another_origin_are_never_replaced(self, prepared):
        conn, root = prepared
        store.add_score(conn, "0", "mymetric", 0.7, origin=store.LENSGUARD)
        with pytest.raises(scoring.ScoringError, match="mymetric"):
            scoring.score_corpus(conn, ["mymetric"], project_root=root)
        assert store.coverage(conn) == {"mymetric": 1}


class TestTheReadUsesTheFrozenBytes:
    def test_a_file_changed_after_the_check_is_not_read(self, tmp_path, conn):
        scores = scores_project(tmp_path)
        prepare.prepare(conn, project.load(tmp_path / "lensguard.yaml"), project_root=tmp_path)
        # Bake-off checks every digest when it starts. Slower candidates can run for minutes
        # before this one, so the file can still change before it is read.
        write_scores(scores, {f"{i}.png": "0.5" for i in range(N)})
        with pytest.raises(scoring.ScoringError, match=r"mymetric\.csv changed after prepare"):
            scoring.score_corpus(conn, ["mymetric"], project_root=tmp_path)
        assert store.coverage(conn) == {}

    def test_bake_off_stops_with_one_message(self, tmp_path, monkeypatch):
        scores = scores_project(tmp_path)
        assert prepare_cli(tmp_path, monkeypatch).exit_code == 0
        label_in_studio(tmp_path)
        real_check = inputs.check

        def check_then_change(conn, root):
            real_check(conn, root)
            write_scores(scores, {f"{i}.png": "0.5" for i in range(N)})

        monkeypatch.setattr(inputs, "check", check_then_change)
        result = CliRunner().invoke(main.app, ["bake-off", str(tmp_path), "--yes"])
        assert result.exit_code == 1, result.output
        assert [line for line in result.output.splitlines() if "✗" in line] == [
            "✗ mymetric.csv changed after prepare."
        ]
        assert inputs.CHANGED_EXPERIMENT in result.output
        with db.open_ledger(tmp_path / db.DB_FILENAME) as conn:
            assert store.coverage(conn) == {}
            assert not store.holdout_queries(conn)
        assert not (tmp_path / "lensguard.json").exists()

    def test_the_frozen_bytes_are_the_bytes_parsed(self, tmp_path):
        scores = scores_project(tmp_path, values={"0.png": "0.25", "1.png": "0.75"})
        frozen = hashlib.sha256(scores.read_bytes()).hexdigest()
        assert supplied.read(tmp_path, "mymetric.csv", sha256=frozen) == {
            "0.png": 0.25, "1.png": 0.75,
        }
        with pytest.raises(supplied.SuppliedError, match="changed after prepare"):
            supplied.read(tmp_path, "mymetric.csv", sha256="0" * 64)


def test_import_refuses_a_configuration_with_a_scores_file(tmp_path):
    scores_project(tmp_path)
    corpus = tmp_path / "corpus.csv"
    corpus.write_text(
        "sample_id,image,split,verdict,x_score,x_score_snapshot,x_score_source\n" + "".join(
            f"{i},images/{i}.png,{'calibration' if i < 8 else 'heldout'},"
            f"{'accept' if i % 2 else 'reject'},0.5,v1,self\n" for i in range(12)
        ), encoding="utf-8",
    )
    result = CliRunner().invoke(main.app, ["import", str(corpus)])
    assert result.exit_code == 1, result.output
    assert "scores file" in result.output
    assert not (tmp_path / db.DB_FILENAME).exists()


def test_the_progress_lines_up_below_a_long_metric_name(tmp_path, monkeypatch):
    name = "a-metric-with-a-rather-long-name"
    scores_project(tmp_path, entry=(
        f"  - name: {name}\n    scores: mymetric.csv\n    higher_is_better: true\n"
    ), extra="verdicts: verdicts.csv\n")
    (tmp_path / "verdicts.csv").write_text("filename,verdict\n" + "".join(
        f"{i}.png,{'accept' if i % 2 else 'reject'}\n" for i in range(N)
    ), encoding="utf-8")
    assert prepare_cli(tmp_path, monkeypatch).exit_code == 0
    result = CliRunner().invoke(main.app, ["bake-off", str(tmp_path), "--yes"])
    assert result.exit_code == 0, result.output
    lines = unstyle(result.output).replace("\r", "\n").splitlines()
    starts = {word: next(line.index(word) for line in lines if word in line)
              for word in ("reading", "processed", "done (")}
    assert len(set(starts.values())) == 1, starts
