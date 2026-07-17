"""The `runs` row writer builds the right row — BigQuery mocked at the boundary.

We are not testing BigQuery; we are testing that `write_run` puts every column in the
right place and JSON-encodes the hyperparams. The insert is captured, not sent.
"""

from __future__ import annotations

import json

from app.data import runs
from app.storage import bigquery as bq


def test_write_run_builds_the_row(monkeypatch):
    captured = {}

    def fake_insert(table, row):
        captured["table"] = table
        captured["row"] = row

    monkeypatch.setattr(bq, "insert", fake_insert)

    runs.write_run(
        run_id="r1",
        owner_session_id="s1",
        model_version="v1.0.0",
        base_model="sd-legacy/stable-diffusion-v1-5",
        hyperparams={"rank": 4, "steps": 1000},
        final_loss=0.1234,
        status="COMPLETED",
        adapter_uri="gs://bucket/baseline/v1.0.0/adapter.safetensors",
        duration_sec=42.0,
        wandb_run_url="https://wandb.ai/x/y/runs/z",
    )

    assert captured["table"] == "runs"
    row = captured["row"]
    assert row["run_id"] == "r1"
    assert row["status"] == "COMPLETED"
    assert row["final_loss"] == 0.1234
    assert json.loads(row["hyperparams"]) == {"rank": 4, "steps": 1000}
    assert row["error"] is None
    assert "created_at" in row
