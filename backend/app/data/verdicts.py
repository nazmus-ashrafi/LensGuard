"""Live human verdicts on served assets — the third kind of judgement in this system.

Three things in this codebase are easy to confuse, and keeping them apart is the point:

  `assets.gate_passed`   what the MACHINE decided. Currently NULL on every row, because
                         the gate failed its held-out validation and is not enforced.
  `calibration_labels`   a BLIND verdict on a fixed corpus, most of which was never served
                         to anyone. The evidence the shipped thresholds were fitted to.
  `asset_verdicts`       THIS. A live human verdict on an image the product actually made
                         and showed to someone.

Collapsing any two of those would destroy a distinction the product is built on.

## Why `scores_were_blind` is a column and not a convention

A verdict given while `DINO 0.94` is on screen is anchored to the machine's opinion, and a
threshold later fitted to anchored labels is circular — it would look rigorous and mean
nothing. The product hides the scores until the visitor decides, so verdicts *should* all be
blind. Recording it anyway means a future derivation can filter on the fact rather than on
someone's memory of how the UI behaved eight months earlier.

## One verdict per asset, resolved on READ

The table is append-only, so a double-click writes two rows. That is handled in the queries
below (latest wins) rather than by checking-then-writing, which would be a race and would
give up the property that makes this table trustworthy: nothing here is ever modified.

**Not partitioned.** A blind verdict is potential evidence for a v2 corpus, and evidence
that silently expires after 30 days is worse than no evidence.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from google.cloud import bigquery

from app.data.failures import FAILURE_VECTORS
from app.storage import bigquery as bq

VERDICTS = {"ACCEPT", "REJECT"}


def submit_verdict(
    asset_id: str,
    verdict: str,
    owner_session_id: str,
    failure_vector: str | None = None,
    note: str | None = None,
    scores_were_blind: bool = True,
) -> str:
    """Record one human verdict on a served asset. Returns the new verdict_id.

    Validated here because this arrives from the browser (backend/AGENTS.md: validate at
    boundaries). A REJECT may carry a tag; an ACCEPT may not — an "accepted failure" is a
    contradiction, and letting one through would put noise in the dataset brief. The same
    rule `calibration.submit_label` enforces.
    """
    if verdict not in VERDICTS:
        raise ValueError(f"unknown verdict: {verdict!r}")
    if verdict == "ACCEPT" and failure_vector:
        raise ValueError("an ACCEPT cannot carry a failure_vector")
    if failure_vector and failure_vector not in FAILURE_VECTORS:
        raise ValueError(f"unknown failure_vector: {failure_vector!r}")

    verdict_id = str(uuid.uuid4())
    bq.insert(
        "asset_verdicts",
        {
            "verdict_id": verdict_id,
            "asset_id": asset_id,
            "verdict": verdict,
            "failure_vector": failure_vector,
            "note": note,
            "owner_session_id": owner_session_id,
            "scores_were_blind": scores_were_blind,
            "created_at": datetime.now(timezone.utc).isoformat(),
        },
    )
    return verdict_id


# One row per asset: the most recent verdict, ties broken by verdict_id so the result is
# deterministic. Shared by every read below so they cannot disagree about what "the"
# verdict is — a double-click must never count twice.
LATEST_VERDICT_SQL = f"""
SELECT * EXCEPT(rn) FROM (
  SELECT *, ROW_NUMBER() OVER (
    PARTITION BY asset_id ORDER BY created_at DESC, verdict_id DESC
  ) AS rn
  FROM `{bq.table_ref('asset_verdicts')}`
) WHERE rn = 1
"""


def latest_verdicts() -> list[dict]:
    """The current verdict for every asset that has one."""
    return bq.query(f"{LATEST_VERDICT_SQL} ORDER BY created_at DESC")


def verdict_for(asset_id: str) -> dict | None:
    """The current verdict for one asset, or None if nobody has judged it."""
    rows = bq.query(
        f"SELECT * FROM ({LATEST_VERDICT_SQL}) WHERE asset_id = @asset_id",
        [bigquery.ScalarQueryParameter("asset_id", "STRING", asset_id)],
    )
    return rows[0] if rows else None


def verdict_counts() -> list[dict]:
    """ACCEPT / REJECT totals, deduplicated. The honesty panel."""
    return bq.query(f"SELECT verdict, COUNT(*) AS n FROM ({LATEST_VERDICT_SQL}) GROUP BY 1 ORDER BY 1")


def rejection_trends() -> list[dict]:
    """Rejections by failure mode, most frequent first — the dataset brief's input.

    Deduplicated by construction: counting the raw table would let one visitor clicking
    twice inflate the specification handed to whoever produces the training images.
    """
    return bq.query(
        f"SELECT failure_vector, COUNT(*) AS count FROM ({LATEST_VERDICT_SQL}) "
        f"WHERE verdict = 'REJECT' AND failure_vector IS NOT NULL "
        f"GROUP BY 1 ORDER BY count DESC, failure_vector"
    )


def already_recorded_asset_ids() -> set[str]:
    """Every asset that already has a verdict — so a backfill can skip them.

    BigQuery has no unique constraint and `submit_verdict` appends unconditionally, so a
    re-run without this would duplicate rows. Duplicates would not look like an error: the
    dedupe above would hide them from counts while they quietly doubled the table.
    """
    rows = bq.query(f"SELECT DISTINCT asset_id FROM `{bq.table_ref('asset_verdicts')}`")
    return {r["asset_id"] for r in rows}
