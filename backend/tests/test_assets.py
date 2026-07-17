"""The assets writer builds the right row — BigQuery mocked at the boundary.

The load-bearing assertion here is the NULL one. Until the gate exists (Box 5) every
asset is written unscored, and "unscored" must reach the table as NULL rather than 0.0
— a 0.0 is a claim that the image is terrible; NULL is the truth that nobody measured
it. If this test ever goes green with zeros, the provenance gallery has started lying.
"""

from __future__ import annotations

from app.data import assets
from app.storage import bigquery as bq


def _capture(monkeypatch) -> dict:
    captured = {}
    monkeypatch.setattr(bq, "insert", lambda table, row: captured.update(table=table, row=row))
    return captured


def test_write_asset_builds_the_row(monkeypatch):
    captured = _capture(monkeypatch)

    assets.write_asset(
        asset_id="a1",
        owner_session_id="s1",
        model_version="v1.0.0",
        prompt="the duck on a rocky mountain ridge at sunrise",
        reference_image="dataset/duck_toy/images/00.jpg",
        denoise_strength=0.5,
        image_uri="gs://bucket/assets/a1.png",
    )

    assert captured["table"] == "assets"
    row = captured["row"]
    assert row["asset_id"] == "a1"
    assert row["model_version"] == "v1.0.0"
    assert row["denoise_strength"] == 0.5
    assert row["image_uri"] == "gs://bucket/assets/a1.png"
    assert "created_at" in row


def test_unscored_assets_are_null_not_zero(monkeypatch):
    """Box 4a ships without the gate. Absent measurements must be NULL."""
    captured = _capture(monkeypatch)

    assets.write_asset(
        asset_id="a1",
        owner_session_id="s1",
        model_version="v1.0.0",
        prompt="p",
        reference_image="r.jpg",
        denoise_strength=0.5,
        image_uri="gs://bucket/assets/a1.png",
    )

    row = captured["row"]
    for field in ("clip_score", "lpips_score", "dino_score", "gate_passed"):
        assert row[field] is None, f"{field} must be NULL when unscored, not {row[field]!r}"


def test_scores_are_recorded_when_present(monkeypatch):
    """And when the gate does exist, the writer carries its verdict through unchanged."""
    captured = _capture(monkeypatch)

    assets.write_asset(
        asset_id="a1",
        owner_session_id="s1",
        model_version="v1.0.0",
        prompt="p",
        reference_image="r.jpg",
        denoise_strength=0.5,
        image_uri="gs://bucket/assets/a1.png",
        clip_score=0.84,
        lpips_score=0.11,
        dino_score=0.89,
        gate_passed=True,
    )

    row = captured["row"]
    assert (row["clip_score"], row["lpips_score"], row["dino_score"]) == (0.84, 0.11, 0.89)
    assert row["gate_passed"] is True
