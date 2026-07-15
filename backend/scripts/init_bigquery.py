"""Create the BigQuery tables. Idempotent — safe to re-run.

The schema lives in app/storage/bigquery.py (in code, versioned). This script just
applies it to the live dataset.

    uv run python scripts/init_bigquery.py
"""

from __future__ import annotations

from app.config import settings
from app.storage import bigquery as bq


def main() -> None:
    print(f"Ensuring tables in {settings.gcp_project_id}.{settings.bigquery_dataset} …")
    created = bq.ensure_tables()
    for name in created:
        partitioned = " (30-day partition expiry)" if name in bq.PARTITIONED else " (permanent)"
        print(f"  ✓ {name}{partitioned}")
    print("Done.")


if __name__ == "__main__":
    main()
