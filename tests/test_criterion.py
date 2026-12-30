"""The acceptance criterion: shown to the labeler, frozen with the project, saved with the result."""

import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from lensguard import project
from lensguard.cli import main
from lensguard.ledger import db, store
from lensguard.server.app import create_app
from tests.test_prepare import build

WEB = Path(__file__).parents[1] / "web/src"
CRITERION = "Accept the copy if it could still be used in place of the original."
CONFIG = (
    "images: ./images\nmetadata: ./metadata.csv\n"
    "candidates:\n  - {name: mine, scores: ./mine.csv, higher_is_better: true}\n"
)


def run(*args):
    return CliRunner().invoke(main.app, [str(a) for a in args])


def prepared(root, line=""):
    build(root, {f"{i}.png": "" for i in range(20)})
    scores = "".join(f"{i}.png,{i / 20}\n" for i in range(20))
    (root / "mine.csv").write_text("filename,score\n" + scores, encoding="utf-8")
    (root / "lensguard.yaml").write_text(CONFIG + line, encoding="utf-8")
    result = run("prepare", root)
    assert result.exit_code == 0, result.output
    return TestClient(create_app(root), base_url="http://127.0.0.1")


def test_the_label_screen_receives_it_and_the_result_keeps_it(tmp_path):
    client = prepared(tmp_path, f"criterion: {CRITERION}\n")
    assert client.get("/api/label/queue").json()["criterion"] == CRITERION
    for i in range(20):
        verdict = "accept" if i % 2 else "reject"
        answer = client.post(f"/api/labels/{i}", json={"verdict": verdict})
        assert answer.status_code == 200, answer.text
        assert answer.json()["criterion"] == CRITERION
    result = run("bake-off", tmp_path, "--yes")
    assert result.exit_code == 0, result.output
    saved = json.loads((tmp_path / "lensguard.json").read_text(encoding="utf-8"))
    assert saved["corpus"]["criterion"] == CRITERION


def test_it_cannot_change_once_the_project_is_prepared(tmp_path):
    prepared(tmp_path, f"criterion: {CRITERION}\n")
    (tmp_path / "lensguard.yaml").write_text(
        CONFIG + "criterion: Accept every copy.\n", encoding="utf-8"
    )
    result = run("label", tmp_path, "--no-browser")
    assert result.exit_code == 1, result.output
    assert "The Label screen was not opened" in result.output


def test_a_project_without_one_is_frozen_as_before(tmp_path):
    """LensGuard 0.1.0 froze no such setting, and its prepared projects must still open."""
    client = prepared(tmp_path)
    with db.open_ledger(tmp_path / db.DB_FILENAME) as conn:
        assert "criterion" not in store.input_manifest(conn)["config"]
    assert client.get("/api/label/queue").json()["criterion"] is None


@pytest.mark.skipif(not WEB.exists(), reason="the Studio's source is not present")
def test_the_label_screen_makes_room_for_it():
    """Without the rule, the extra line pushes Accept and Reject below the edge of a laptop window."""
    rule = re.search(r":root:has\(#([\w-]+)\)", (WEB / "index.css").read_text(encoding="utf-8"))
    assert rule, "index.css has no rule for the criterion"
    assert f'id="{rule[1]}"' in (WEB / "pages/Label.tsx").read_text(encoding="utf-8")


@pytest.mark.parametrize("value", ['""', '"  "'])
def test_an_empty_criterion_is_refused(tmp_path, value):
    path = tmp_path / "lensguard.yaml"
    path.write_text(CONFIG + f"criterion: {value}\n", encoding="utf-8")
    with pytest.raises(project.ConfigError, match="criterion"):
        project.load(path)
