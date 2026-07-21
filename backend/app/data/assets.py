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


def list_assets_with_verdicts(limit: int = 200) -> list[dict]:
    """Every asset joined to what is known about it — scores, and the human verdict if any.

    The read behind the provenance table. A LEFT JOIN on purpose: an asset nobody has judged
    still appears, with a NULL verdict that the UI renders as "not judged" rather than
    inventing one.

    The verdict side is deduplicated (latest per asset) using the same SQL every other read
    shares, so a visitor clicking twice cannot make one asset look doubly rejected.

    **TWO KINDS OF HUMAN VERDICT, returned separately and never merged.** A live verdict
    (`asset_verdicts`) is a visitor judging an asset the product served. A calibration label
    (`calibration_labels`) is the owner judging a frozen corpus **blind**, to derive the
    thresholds — 27 of these assets carry one, because the corpus registered existing assets
    by reference. Both are real judgements of the same image, under different protocols, and
    only the blind ones are evidence for a threshold. Returning one column would have forced a
    choice between hiding 27 judgements and misrepresenting their provenance; returning both
    lets the UI label each for what it is.

    **Scores come from two places, and which one is recorded.** Only assets generated since
    Box 5 wired scoring into the GPU borrow have scores in this table — 5 of 32. The other 27
    were scored *offline* when they were registered into the calibration corpus, so their
    numbers live in `calibration_samples` under the same id (the corpus registered existing
    assets **by reference**, so `sample_id == asset_id`). Reading `assets` alone would show
    dashes over 27 measurements that exist, which is the mistake this endpoint was built to
    stop making. `score_source` says which path a number came from rather than blending them
    silently.

    **`mode` is derived from `denoise_strength`, and that choice is load-bearing.** An edit
    records the strength it ran at; a from-scratch run records NULL. `reference_image` looks
    like the more obvious signal and is a trap: it stores an **empty string** for every edit,
    because `gpu/generate.py` reads `.filename` off the uploaded PIL image and a file arriving
    over the Gradio API has none. Testing it for non-emptiness labelled every edit as scratch.

    ⚠️ **Which reference photo an edit was made from has never been recorded** — that empty
    string is the only trace. Recovering it means passing the blob path through `generate`,
    which touches the GPU borrow, and historical rows are unrecoverable either way.

    **`seed` is not recorded anywhere either**, so it is not returned; adding it would mean
    writing a new column from inside the borrow and every historical row would still be NULL.
    """
    from app.data.verdicts import LATEST_VERDICT_SQL

    return bq.query(
        f"SELECT a.asset_id, a.prompt, a.image_uri, a.model_version, a.created_at, "
        f"       a.reference_image, a.denoise_strength, a.gate_passed, "
        f"       COALESCE(a.clip_score,  c.clip_score)  AS clip_score, "
        f"       COALESCE(a.dino_score,  c.dino_score)  AS dino_score, "
        f"       COALESCE(a.lpips_score, c.lpips_score) AS lpips_score, "
        f"       CASE WHEN a.clip_score IS NOT NULL THEN 'live_generation' "
        f"            WHEN c.clip_score IS NOT NULL THEN 'calibration_corpus' "
        f"            ELSE NULL END AS score_source, "
        f"       c.split AS calibration_split, "
        # denoise_strength, NOT reference_image. An edit records the strength it ran at and
        # a from-scratch run records NULL, so this is the one field that actually separates
        # them. reference_image looks like the obvious signal and is not: it stores an EMPTY
        # STRING for every edit (see below), so testing it for non-emptiness labelled every
        # edit as scratch.
        f"       CASE WHEN a.denoise_strength IS NOT NULL THEN 'edit' ELSE 'scratch' END AS mode, "
        f"       v.verdict, v.failure_vector, v.note, v.scores_were_blind, "
        f"       v.created_at AS judged_at, "
        f"       l.verdict AS calibration_verdict, "
        f"       l.failure_vector AS calibration_failure_vector, "
        f"       l.note AS calibration_note "
        f"FROM `{bq.table_ref('assets')}` a "
        f"LEFT JOIN ({LATEST_VERDICT_SQL}) v ON v.asset_id = a.asset_id "
        f"LEFT JOIN `{bq.table_ref('calibration_samples')}` c ON c.sample_id = a.asset_id "
        f"LEFT JOIN `{bq.table_ref('calibration_labels')}` l ON l.sample_id = a.asset_id "
        f"ORDER BY a.created_at DESC LIMIT {int(limit)}"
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
