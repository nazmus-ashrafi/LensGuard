"""A changed experiment must stop before models or held-out results are read."""

import hashlib

import pytest
from typer.testing import CliRunner

from lensguard.cli import main
from lensguard.ledger import db, store
from tests.test_prepare import duck_corpus


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    duck_corpus(tmp_path, prompts=4, per_prompt=1)
    (tmp_path / "lensguard.yaml").write_text(
        "images: images\nmetadata: metadata.csv\ncandidates: [clip]\n"
    )
    monkeypatch.setattr(main, "_report_availability", lambda names: True)
    result = CliRunner().invoke(main.app, ["prepare", str(tmp_path)])
    assert result.exit_code == 0, result.output
    with db.open_ledger(tmp_path / db.DB_FILENAME) as conn:
        for i in range(4):
            store.add_label(conn, f"p0{i}_0", "accept" if i % 2 else "reject",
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
        path.write_text(path.read_text().replace("[clip]", "[clip, dino]"))
    else:
        path.write_bytes(b"changed")
    assert_blocked(prepared, monkeypatch, name)


def test_all_files_are_fingerprinted(prepared):
    with db.open_ledger(prepared / db.DB_FILENAME) as conn:
        manifest = store.input_manifest(conn)
    assert manifest["candidates"] == ["clip"]
    assert len(manifest["files"]) == 9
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
    )
    for image in ("a.png", "b.png", "ref.png"):
        (tmp_path / image).write_bytes(b"original")
    result = CliRunner().invoke(main.app, ["import", str(csv)])
    assert result.exit_code == 0, result.output
    (tmp_path / name).write_bytes(b"changed")
    assert_blocked(tmp_path, monkeypatch, name)
