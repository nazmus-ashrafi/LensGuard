"""The `assets` ledger — one row per image LensGuard produced (architecture §5.2).

This is the record of *what the product made*: the prompt, which adapter made it, the
reference it edited, where the image lives, and — once the gate exists (Box 5) — what
it scored. It backs the provenance gallery's promise that `/model` shows what the
model has already produced, **including the failures**.

Two deliberate choices worth knowing:

**Scores are nullable, and NULL means "not scored" — not zero.** The gate is Box 5, so
every row written today has `clip_score = None` and `gate_passed = None`. A 0.0 would
be a claim (a *terrible* image); NULL is the truth (nobody measured it). Defaulting an
absent measurement to a number is how a metric becomes a lie.

**Only images the product claims to have made are recorded.** The fast path's
base-model comparison image is a demonstration artifact, not a product asset — it is
never written here and never scored (PRD §5.2, architecture §4.3).

`assets` is 30-day partitioned: rows expire, the table persists.
"""

from __future__ import annotations

from datetime import datetime, timezone

from google.cloud import bigquery

from app.storage import bigquery as bq


def write_asset(
    asset_id: str,
    owner_session_id: str,
    model_version: str,
    prompt: str,
    reference_image: str,
    denoise_strength: float,
    image_uri: str,
    run_id: str | None = None,
    clip_score: float | None = None,
    lpips_score: float | None = None,
    dino_score: float | None = None,
    gate_passed: bool | None = None,
) -> None:
    """Append an asset row. Scores default to None — absent, not zero (see module doc)."""
    bq.insert(
        "assets",
        {
            "asset_id": asset_id,
            "owner_session_id": owner_session_id,
            "run_id": run_id,
            "model_version": model_version,
            "prompt": prompt,
            "reference_image": reference_image,
            "denoise_strength": denoise_strength,
            "image_uri": image_uri,
            "clip_score": clip_score,
            "lpips_score": lpips_score,
            "dino_score": dino_score,
            "gate_passed": gate_passed,
            "created_at": datetime.now(timezone.utc).isoformat(),
        },
    )


def list_assets(model_version: str | None = None, limit: int = 24) -> list[dict]:
    """Recent assets, newest first — the gallery on `/model`.

    Deliberately not filtered to the good ones: `/model` promises to show what the
    model produced *including what it got wrong*, and a gallery that quietly hides its
    failures is the exact posture this product exists to argue against.
    """
    where, params = "", []
    if model_version:
        where = "WHERE model_version = @mv"
        params = [bigquery.ScalarQueryParameter("mv", "STRING", model_version)]
    return bq.query(
        f"SELECT asset_id, prompt, image_uri, model_version, "
        f"clip_score, lpips_score, dino_score, gate_passed, created_at "
        f"FROM `{bq.table_ref('assets')}` {where} "
        f"ORDER BY created_at DESC LIMIT {int(limit)}",
        params,
    )
