"""Model promotion — the registry pointer.

Promotion appends a row to `active_version`; the current active model is the latest
row. Append-only, so the table is also the promotion history (a real audit trail,
which is why it lives in BigQuery rather than a floating GCS pointer file).
"""

from __future__ import annotations

from datetime import datetime, timezone

from app.storage import bigquery as bq


def promote_version(model_version: str, adapter_uri: str, owner_session_id: str) -> None:
    bq.insert(
        "active_version",
        {
            "model_version": model_version,
            "adapter_uri": adapter_uri,
            "owner_session_id": owner_session_id,
            "promoted_at": datetime.now(timezone.utc).isoformat(),
        },
    )


def get_active_version() -> dict | None:
    """The currently-promoted version (latest promotion), or None if none yet."""
    rows = bq.query(
        f"SELECT model_version, adapter_uri, promoted_at "
        f"FROM `{bq.table_ref('active_version')}` "
        f"ORDER BY promoted_at DESC LIMIT 1"
    )
    return rows[0] if rows else None
