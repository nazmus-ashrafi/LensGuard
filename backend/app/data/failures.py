"""The failure loop — the read/write side that turns rejections into a diagnosis.

An individual rejection is noise; the *distribution* of rejections is a
specification. `failure_trends` aggregates by category, and `dataset_brief` renders
that aggregate as a plain-English instruction to whoever produces the training
images. This is what makes LensGuard a process, not just a scoring tool.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from google.cloud import bigquery

from app.storage import bigquery as bq

# The failure taxonomy (PRD §6 Step 4). Validated at this boundary.
FAILURE_VECTORS = {
    "TEXTURE_ARTIFACT",
    "GEOMETRY_DISTORTION",
    "PROMPT_DRIFT",
    "IDENTITY_LOSS",
    "LIGHTING_MISMATCH",
}

# Each failure mode maps to what the dataset is missing — the actionable request.
_BRIEF = {
    "GEOMETRY_DISTORTION": "the model has not learned the object's shape. Requested:"
    " additional photographs from unseen angles — overhead, rear, three-quarter.",
    "TEXTURE_ARTIFACT": "surface detail is breaking down. Requested: closer detail"
    " shots under even lighting.",
    "IDENTITY_LOSS": "the product's identity is not holding. Requested: more reference"
    " angles that establish its distinctive features.",
    "LIGHTING_MISMATCH": "relighting is inconsistent. Requested: examples across varied"
    " lighting conditions.",
    "PROMPT_DRIFT": "the edit ignores the prompt. Requested: more varied scene/context"
    " examples so the model separates subject from setting.",
}


def submit_failure(
    asset_id: str,
    owner_session_id: str,
    failure_vector: str,
    model_version: str,
    note: str | None = None,
) -> str:
    """Record a rejected asset. Returns the failure_id."""
    if failure_vector not in FAILURE_VECTORS:
        raise ValueError(f"unknown failure_vector: {failure_vector!r}")
    failure_id = str(uuid.uuid4())
    bq.insert(
        "failure_pool",
        {
            "failure_id": failure_id,
            "asset_id": asset_id,
            "owner_session_id": owner_session_id,
            "failure_vector": failure_vector,
            "note": note,
            "model_version": model_version,
            "created_at": datetime.now(timezone.utc).isoformat(),
        },
    )
    return failure_id


def failure_trends(model_version: str | None = None) -> list[dict]:
    """Rejections aggregated by category, most frequent first — the feedback engine."""
    where, params = "", []
    if model_version:
        where = "WHERE model_version = @mv"
        params = [bigquery.ScalarQueryParameter("mv", "STRING", model_version)]
    return bq.query(
        f"SELECT failure_vector, COUNT(*) AS count "
        f"FROM `{bq.table_ref('failure_pool')}` {where} "
        f"GROUP BY failure_vector ORDER BY count DESC",
        params,
    )


def dataset_brief(model_version: str | None = None) -> str:
    """Render the trend into a plain-English, ranked instruction for the 2D/3D team."""
    trends = failure_trends(model_version)
    total = sum(t["count"] for t in trends)
    if not total:
        return "No rejections logged yet — nothing to request."

    header = f"Dataset brief{f' — model {model_version}' if model_version else ''}:"
    lines = [header]
    for t in trends:
        pct = round(100 * t["count"] / total)
        instruction = _BRIEF.get(t["failure_vector"], "investigate.")
        lines.append(f"  {pct}% {t['failure_vector']}: {instruction}")
    return "\n".join(lines)
