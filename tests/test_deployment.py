"""Export decisions from a frozen report without making another measurement."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from lensguard import Gate
from lensguard.cli import bakeoff
from lensguard.core import artifact, deployment
from lensguard.ledger import db, store
from lensguard.server.app import create_app


@pytest.fixture
def frozen(tmp_path):
    with db.open_ledger(tmp_path / db.DB_FILENAME) as conn:
        store.set_project(conn, "overlap")
        for i in range(48):
            sid = str(i)
            store.add_sample(conn, sid, "calibration" if i < 24 else "heldout", sid + ".jpg")
            accept = i % 2 == 0
            store.add_label(conn, sid, "accept" if accept else "reject",
                            provenance=store.STUDIO, scores_were_blind=True)
            for name, value in [("lpips", 0.1 if accept else 0.9),
                                ("dino", 0.9 if accept else 0.1), ("flat", 0.5)]:
                store.add_score(conn, sid, name, value, model_snapshot="snapshot")
        conn.commit()
        report, _ = bakeoff.run(conn, tmp_path)
    assert report["chosen"] is None
    return report


def client_for(root: Path):
    return TestClient(create_app(root), base_url="http://127.0.0.1")


def selection(report, name):
    return {"run_id": report["run_id"], "candidate": name, "acknowledged": True}


@pytest.mark.parametrize("name", ["lpips", "dino"])
def test_export_preserves_the_report_and_pass_direction(frozen, tmp_path, name, monkeypatch):
    client = client_for(tmp_path)
    original = (tmp_path / "lensguard.json").read_bytes()
    monkeypatch.setattr(bakeoff, "run", lambda *_: pytest.fail("re-evaluation"))
    monkeypatch.setattr(store, "rows_for_split", lambda *_: pytest.fail("split access"))
    info = client.get("/api/report").json()["deployment"]
    assert set(info["directions"]) == {"lpips", "dino"}
    assert info["selected"] is None
    assert not (tmp_path / "lensguard-gate.json").exists()
    response = client.post("/api/gate", json=selection(frozen, name))
    assert response.status_code == 200, response.text
    assert response.json() == client.get("/api/report").json()["deployment"]
    path = tmp_path / "lensguard-gate.json"
    raw = path.read_bytes()
    export = json.loads(raw)
    assert export["selection"]["mode"] == "manual"
    assert export["run_id"] == frozen["run_id"]
    assert export["honesty"]["selection_effect"] == frozen["honesty"]["selection_effect"]
    assert "samples" not in export
    gate = Gate.load(path)
    assert gate.candidate == name and gate.model_snapshot == "snapshot"
    assert gate.higher_is_better == (name == "dino")
    assert gate.check({name: gate.threshold}) == "passed"
    assert gate.check({name: gate.threshold + 0.01}) == ("passed" if name == "dino" else "failed")
    assert gate.check({name: gate.threshold - 0.01}) == ("failed" if name == "dino" else "passed")
    assert gate.check({}) == "not_scored"
    assert client.post("/api/gate", json=selection(frozen, "lpips")).status_code == 409
    assert path.read_bytes() == raw and (tmp_path / "lensguard.json").read_bytes() == original
    with db.open_ledger(tmp_path / db.DB_FILENAME) as conn:
        assert json.loads(store.latest_run(conn)["metrics"]) == frozen
        assert len(store.holdout_queries(conn)) == 1


def test_export_rejects_unqualified_stale_and_overridden_requests(frozen, tmp_path):
    client = client_for(tmp_path)
    for changes in [{"candidate": "flat"}, {"candidate": "missing"}, {"run_id": "other"},
                    {"threshold": 0.3}, {"acknowledged": False}, {"higher_is_better": True}]:
        response = client.post("/api/gate", json=selection(frozen, "dino") | changes)
        assert response.status_code in (409, 422)
    assert not (tmp_path / "lensguard-gate.json").exists()


def test_old_v2_exports_use_only_unambiguous_calibration_decisions(frozen):
    for entry in frozen["leaderboard"]:
        del entry["higher_is_better"]
    frozen["samples"] = [s for s in frozen["samples"] if s["split"] == "calibration"]
    assert deployment.options(frozen) == {"lpips": False, "dino": True}
    frozen["samples"][0]["gate"]["lpips"] = not frozen["samples"][0]["gate"]["lpips"]
    assert deployment.options(frozen) == {"dino": True}
    frozen["samples"] = []
    assert deployment.options(frozen) == {}


def test_export_disallows_an_interval_touching_zero_or_partial_coverage(frozen):
    for entry in frozen["leaderboard"]:
        if entry["candidate"] == "lpips":
            entry["heldout"]["j_low"] = 0
        if entry["candidate"] == "dino":
            entry["coverage"] -= 1
    assert deployment.options(frozen) == {}


def test_existing_file_is_verified_before_showing_the_tutorial(frozen, tmp_path):
    client = client_for(tmp_path)
    path = tmp_path / "lensguard-gate.json"
    assert client.post("/api/gate", json=selection(frozen, "lpips")).is_success
    data = json.loads(path.read_text())
    data["chosen"]["higher_is_better"] = True
    path.write_text(json.dumps(data))
    state = client.get("/api/report").json()["deployment"]
    assert state["selected"] is None and state["error"]
    assert client.post("/api/gate", json=selection(frozen, "dino")).status_code == 409


def test_automatic_gate_remains_the_only_export(frozen, tmp_path):
    entry = frozen["leaderboard"][0]
    frozen["chosen"] = {key: entry[key] for key in ("candidate", "threshold", "higher_is_better")}
    root = tmp_path / "automatic"
    root.mkdir()
    artifact.write(root / "lensguard.json", frozen)
    state = deployment.status(root, frozen)
    assert state["selected"] == entry["candidate"] and not state["directions"]
    with pytest.raises(artifact.ArtifactError, match="unavailable"):
        deployment.export(root, frozen, "dino")
