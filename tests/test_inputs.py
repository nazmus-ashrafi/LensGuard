"""A changed experiment must stop before models or held-out results are read."""

import hashlib
import json

import pytest
from typer.testing import CliRunner

from lensguard.cli import main
from lensguard.ledger import db, store
from tests.test_prepare import duck_corpus


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    duck_corpus(tmp_path, prompts=8, per_prompt=1)
    (tmp_path / "lensguard.yaml").write_text(
        "images: images\nmetadata: metadata.csv\ncandidates: [clip]\n", encoding="utf-8"
    )
    monkeypatch.setattr(main, "_report_availability", lambda names: True)
    result = CliRunner().invoke(main.app, ["prepare", str(tmp_path)])
    assert result.exit_code == 0, result.output
    with db.open_ledger(tmp_path / db.DB_FILENAME) as conn:
        # Alternate within each split: `bake-off` needs both verdicts on both sides.
        for split in store.SPLITS:
            ids = [r["sample_id"] for r in conn.execute(
                "SELECT sample_id FROM samples WHERE split = ? ORDER BY sample_id", (split,)
            )]
            for i, sid in enumerate(ids):
                store.add_label(conn, sid, "accept" if i % 2 else "reject",
                                provenance=store.STUDIO, scores_were_blind=True)
        conn.commit()
    return tmp_path


def assert_blocked(root, monkeypatch, name):
    calls = []
    monkeypatch.setattr(main, "_score_corpus", lambda *_: calls.append(True))
    result = CliRunner().invoke(main.app, ["bake-off", str(root), "--yes"])
    assert not calls, "scoring started"
    assert result.exit_code == 1 and name in result.output, result.output
    assert "new project folder" in result.output
    with db.open_ledger(root / db.DB_FILENAME) as conn:
        assert not store.holdout_queries(conn)


@pytest.mark.parametrize("name", ["images/p00_0.png", "refs/p01_0.png", "metadata.csv", "lensguard.yaml"])
def test_prepared_files_and_candidates_are_fixed(prepared, monkeypatch, name):
    path = prepared / name
    if name.startswith("refs/"):
        path.unlink()
    elif name.endswith(".yaml"):
        path.write_text(path.read_text(encoding="utf-8").replace("[clip]", "[clip, dino]"), encoding="utf-8")
    else:
        path.write_bytes(b"changed")
    assert_blocked(prepared, monkeypatch, name)


def test_all_files_are_fingerprinted(prepared):
    with db.open_ledger(prepared / db.DB_FILENAME) as conn:
        manifest = store.input_manifest(conn)
    assert manifest["candidates"] == ["clip"]
    assert len(manifest["files"]) == 17  # 8 images, 8 references, the metadata
    for name, digest in manifest["files"].items():
        assert digest == hashlib.sha256((prepared / name).read_bytes()).hexdigest()


def test_changed_model_revision_is_refused(prepared, monkeypatch):
    with db.open_ledger(prepared / db.DB_FILENAME) as conn:
        conn.execute("UPDATE prepared SET model_snapshot='older'")
        conn.commit()
    assert_blocked(prepared, monkeypatch, "clip")


@pytest.mark.parametrize("name", ["corpus.csv", "a.png", "b.png", "ref.png"])
def test_imported_files_are_fixed(tmp_path, name, monkeypatch):
    csv = tmp_path / "corpus.csv"
    csv.write_text(
        "sample_id,split,image,reference,verdict,x_score,x_score_snapshot,x_score_source\n"
        "a,calibration,a.png,ref.png,accept,0.8,v1,self\n"
        "b,heldout,b.png,ref.png,reject,0.2,v1,self\n"
        "c,calibration,c.png,ref.png,reject,0.3,v1,self\n"
        "d,heldout,d.png,ref.png,accept,0.7,v1,self\n", encoding="utf-8"
    )
    for image in ("a.png", "b.png", "c.png", "d.png", "ref.png"):
        (tmp_path / image).write_bytes(image.encode())
    result = CliRunner().invoke(main.app, ["import", str(csv)])
    assert result.exit_code == 0, result.output
    (tmp_path / name).write_bytes(b"changed")
    assert_blocked(tmp_path, monkeypatch, name)


def write_scores(root):
    csv = root / "scores.csv"
    csv.write_text(
        "sample_id,image,split,verdict,x_score,x_score_snapshot,x_score_source\n"
        + "".join(
            f"{i},pair{i}.png,{'calibration' if i < 8 else 'heldout'},"
            f"{'accept' if i % 2 else 'reject'},{0.8 if i % 2 else 0.2},v1,self\n"
            for i in range(12)
        ), encoding="utf-8"
    )
    for i in range(12):
        (root / f"pair{i}.png").write_bytes(str(i).encode())
    return csv


def test_import_cannot_replace_a_prepared_experiment(prepared):
    result = CliRunner().invoke(main.app, ["import", str(write_scores(prepared))])
    assert result.exit_code == 1 and "prepared" in result.output
    with db.open_ledger(prepared / db.DB_FILENAME) as conn:
        assert store.label_counts(conn)["samples"] == 8
        assert not store.candidates_present(conn)


def test_imported_scores_never_trigger_local_scoring_or_preparation(tmp_path, monkeypatch):
    (tmp_path / "lensguard.yaml").write_text("images: images\ncandidates: [x, clip]\n", encoding="utf-8")
    runner = CliRunner()
    result = runner.invoke(main.app, ["import", str(write_scores(tmp_path))])
    assert result.exit_code == 0, result.output
    calls = []
    monkeypatch.setattr(main, "_report_availability", lambda *_: calls.append("download"))
    monkeypatch.setattr(main, "_score_corpus", lambda *_: calls.append("scoring"))
    prepare = runner.invoke(main.app, ["prepare", str(tmp_path)])
    result = runner.invoke(main.app, ["bake-off", str(tmp_path), "--yes"])
    assert not calls
    assert prepare.exit_code == 1 and "imported" in prepare.output
    assert result.exit_code == 0, result.output
    report = json.loads((tmp_path / "lensguard.json").read_text(encoding="utf-8"))
    assert [entry["candidate"] for entry in report["leaderboard"]] == ["x"]


def test_prepared_project_scores_in_the_same_folder(prepared, monkeypatch):
    calls = []
    monkeypatch.setattr(main, "_score_corpus", lambda conn, path: calls.append(path) or False)
    monkeypatch.chdir(prepared.parent)
    CliRunner().invoke(main.app, ["bake-off", str(prepared), "--yes"])
    assert calls == [prepared]
