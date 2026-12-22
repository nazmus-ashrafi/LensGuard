"""Export a researcher's gate from a frozen report without making another measurement."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from lensguard import Gate
from lensguard.cli import bakeoff
from lensguard.core import artifact, deployment
from lensguard.ledger import db, store
from lensguard.server.app import create_app


def freeze(root: Path, separating: tuple[str, ...]) -> dict:
    with db.open_ledger(root / db.DB_FILENAME) as conn:
        store.set_project(conn, "gates")
        for i in range(48):
            sid = str(i)
            store.add_sample(conn, sid, "calibration" if i < 24 else "heldout", sid + ".jpg")
            accept = i % 2 == 0
            store.add_label(conn, sid, "accept" if accept else "reject",
                            provenance=store.STUDIO, scores_were_blind=True)
            values = {"lpips": 0.1 if accept else 0.9, "dino": 0.9 if accept else 0.1}
            for name in ("lpips", "dino", "flat"):
                value = values[name] if name in separating else 0.5
                store.add_score(conn, sid, name, value, model_snapshot="snapshot")
        conn.commit()
        report, _ = bakeoff.run(conn, root)
    assert "chosen" not in report
    return report


@pytest.fixture
def frozen(tmp_path):
    return freeze(tmp_path, ("lpips", "dino"))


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
    assert set(export["selection"]) == {"mode", "selected_at"}
    assert export["selection"]["mode"] == "manual"
    assert export["run_id"] == frozen["run_id"]
    assert export["honesty"] == frozen["honesty"] == {"no_candidate_beat_chance": False}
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


def test_a_row_without_a_recorded_direction_is_not_offered(frozen):
    # The direction is read from the report, never inferred from saved decisions.
    for entry in frozen["leaderboard"]:
        del entry["higher_is_better"]
    assert deployment.options(frozen) == {}


def test_a_report_from_another_version_offers_no_gate(frozen, tmp_path):
    frozen["artifact_version"] = 2
    assert deployment.options(frozen) == {}
    state = deployment.status(tmp_path, frozen)
    assert not state["directions"] and "new project folder" in state["error"]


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


def test_a_single_clear_winner_is_offered_not_chosen(tmp_path):
    # 🔴 LensGuard once froze a lone winner itself and then offered no gate to export.
    report = freeze(tmp_path, ("dino",))
    assert deployment.options(report) == {"dino": True}
    state = deployment.status(tmp_path, report)
    assert state["selected"] is None and state["directions"] == {"dino": True}
    deployment.export(tmp_path, report, "dino")
    assert Gate.load(tmp_path / artifact.GATE_FILENAME).candidate == "dino"
    with pytest.raises(artifact.ArtifactError, match="unavailable"):
        deployment.export(tmp_path, report, "lpips")
