"""BigQuery client wrapper: schemas, table creation, inserts, and queries.

The schema lives here in code (not click-ops), so it is versioned and reviewable —
the same discipline as migrations owning the schema in other projects.

Eight tables:
  runs                 training runs — PERMANENT (tiny; the version history)
  assets               generated images — 30-day partition expiry
  failure_pool         rejected assets — 30-day partition expiry
  human_evals          pairwise judgments — 30-day partition expiry
  active_version       promotion history — PERMANENT (current active = latest row)
  calibration_samples  the corpus the thresholds were derived from — PERMANENT
  calibration_labels   the blind human verdicts on that corpus — PERMANENT
  asset_verdicts       live human verdicts on served assets — PERMANENT

Retention on the ephemeral tables is **partition expiration**, not table
expiration: the tables are partitioned by DATE(created_at), and partitions older
than the retention window are dropped automatically. This deletes old *rows* while
the table persists — table expiration would delete the whole table, which is wrong.
"""

from __future__ import annotations

from typing import Any

from google.cloud import bigquery

from app.config import settings
from app.storage.credentials import google_credentials

# owner_session_id is on every table from day one, so real auth is additive later.
_SF = bigquery.SchemaField
SCHEMAS: dict[str, list[bigquery.SchemaField]] = {
    "runs": [
        _SF("run_id", "STRING", mode="REQUIRED"),
        _SF("owner_session_id", "STRING"),
        _SF("model_version", "STRING"),
        _SF("base_model", "STRING"),
        _SF("hyperparams", "JSON"),
        _SF("final_loss", "FLOAT64"),
        _SF("status", "STRING"),        # COMPLETED | FAILED | CANCELLED
        _SF("error", "STRING"),
        _SF("adapter_uri", "STRING"),
        _SF("wandb_run_url", "STRING"),
        _SF("duration_sec", "FLOAT64"),
        _SF("created_at", "TIMESTAMP", mode="REQUIRED"),
    ],
    "assets": [
        _SF("asset_id", "STRING", mode="REQUIRED"),
        _SF("owner_session_id", "STRING"),
        _SF("run_id", "STRING"),
        _SF("model_version", "STRING"),
        _SF("prompt", "STRING"),
        _SF("reference_image", "STRING"),
        _SF("denoise_strength", "FLOAT64"),
        _SF("image_uri", "STRING"),
        _SF("clip_score", "FLOAT64"),
        _SF("lpips_score", "FLOAT64"),
        _SF("dino_score", "FLOAT64"),
        _SF("gate_passed", "BOOL"),
        _SF("created_at", "TIMESTAMP", mode="REQUIRED"),
    ],
    "failure_pool": [
        _SF("failure_id", "STRING", mode="REQUIRED"),
        _SF("asset_id", "STRING"),
        _SF("owner_session_id", "STRING"),
        _SF("failure_vector", "STRING"),
        _SF("note", "STRING"),
        _SF("model_version", "STRING"),
        _SF("created_at", "TIMESTAMP", mode="REQUIRED"),
    ],
    "human_evals": [
        _SF("eval_id", "STRING", mode="REQUIRED"),
        _SF("owner_session_id", "STRING"),
        _SF("prompt", "STRING"),
        _SF("baseline_asset_id", "STRING"),
        _SF("candidate_asset_id", "STRING"),
        _SF("candidate_run_id", "STRING"),
        _SF("winner", "STRING"),        # BASELINE | CANDIDATE | NEITHER
        _SF("created_at", "TIMESTAMP", mode="REQUIRED"),
    ],
    "active_version": [
        _SF("model_version", "STRING", mode="REQUIRED"),
        _SF("adapter_uri", "STRING"),
        _SF("owner_session_id", "STRING"),
        _SF("promoted_at", "TIMESTAMP", mode="REQUIRED"),
    ],
    # --- Box 5: the calibration corpus the gate's thresholds are derived from. ---
    # Split into two append-only tables rather than one updated row, because a streamed
    # BigQuery row cannot be modified for ~90 minutes: samples are written once at
    # generation time, labels arrive later and are joined on sample_id.
    "calibration_samples": [
        _SF("sample_id", "STRING", mode="REQUIRED"),
        _SF("split", "STRING"),          # CALIBRATION | HELDOUT — assigned at registration
        _SF("source", "STRING"),         # EXISTING_ASSET | GENERATED
        _SF("mode", "STRING"),           # the generate mode that produced it
        _SF("prompt", "STRING"),
        _SF("seed", "INT64"),
        _SF("reference_blob", "STRING"),
        _SF("image_uri", "STRING"),
        _SF("clip_score", "FLOAT64"),
        _SF("dino_score", "FLOAT64"),
        _SF("lpips_score", "FLOAT64"),   # computed for the record; not gated on (see gate.py)
        _SF("model_version", "STRING"),
        _SF("created_at", "TIMESTAMP", mode="REQUIRED"),
    ],
    "calibration_labels": [
        _SF("label_id", "STRING", mode="REQUIRED"),
        _SF("sample_id", "STRING", mode="REQUIRED"),
        _SF("verdict", "STRING"),        # ACCEPT | REJECT — the ground truth the bar is fitted to
        _SF("failure_vector", "STRING"), # diagnostic only; never an input to derivation
        _SF("note", "STRING"),
        _SF("created_at", "TIMESTAMP", mode="REQUIRED"),
    ],
    # --- Box 6: what a human decided about a *served* asset. ---
    # A third thing, kept apart from the two that already exist and are easy to confuse it
    # with: `assets.gate_passed` is what the MACHINE decided (NULL, because the gate is not
    # enforced), `calibration_labels` is a BLIND verdict on a fixed corpus that was mostly
    # never served. This is a live human verdict on an image the product actually produced.
    #
    # `scores_were_blind` records the protocol rather than trusting anyone to remember it.
    # A verdict given while the CLIP/DINO scores were on screen is anchored to the machine's
    # opinion, and a threshold later fitted to anchored labels is circular. Only rows where
    # this is TRUE are eligible for a future derivation corpus.
    "asset_verdicts": [
        _SF("verdict_id", "STRING", mode="REQUIRED"),
        _SF("asset_id", "STRING", mode="REQUIRED"),
        _SF("verdict", "STRING"),          # ACCEPT | REJECT
        _SF("failure_vector", "STRING"),   # REJECT only; an accepted failure is a contradiction
        _SF("note", "STRING"),
        _SF("owner_session_id", "STRING"),
        _SF("scores_were_blind", "BOOL"),  # were the scores hidden when this was decided?
        _SF("created_at", "TIMESTAMP", mode="REQUIRED"),
    ],
}

# 30-day partition expiry (rows dropped, table kept). runs + active_version persist.
# The calibration tables are deliberately NOT partitioned: the corpus and its labels are
# the evidence behind the shipped thresholds, so they must outlive the retention window.
# `asset_verdicts` is excluded for the same reason — a blind verdict is potential evidence
# for a future derivation, and evidence that silently expires is worse than none.
PARTITIONED = {"assets", "failure_pool", "human_evals"}


def _client() -> bigquery.Client:
    return bigquery.Client(project=settings.gcp_project_id, credentials=google_credentials())


def table_ref(name: str) -> str:
    """Fully-qualified `project.dataset.table` for use in SQL."""
    return f"{settings.gcp_project_id}.{settings.bigquery_dataset}.{name}"


def ensure_tables() -> list[str]:
    """Create every table if it does not exist. Idempotent."""
    client = _client()
    created = []
    for name, schema in SCHEMAS.items():
        table = bigquery.Table(table_ref(name), schema=schema)
        if name in PARTITIONED:
            table.time_partitioning = bigquery.TimePartitioning(
                type_=bigquery.TimePartitioningType.DAY,
                field="created_at",
                expiration_ms=settings.retention_days * 24 * 60 * 60 * 1000,
            )
        client.create_table(table, exists_ok=True)
        created.append(name)
    return created


def insert(table_name: str, row: dict[str, Any]) -> None:
    """Stream a single row in. Raises if BigQuery reports row-level errors.

    Streaming inserts are low-latency and cost nothing per insert, but a row may
    take a few seconds to become queryable (the streaming buffer). Fine for our
    write-then-read-later access pattern.
    """
    errors = _client().insert_rows_json(table_ref(table_name), [row])
    if errors:
        raise RuntimeError(f"BigQuery insert into {table_name} failed: {errors}")


def query(sql: str, params: list[bigquery.ScalarQueryParameter] | None = None) -> list[dict]:
    """Run a query and return rows as plain dicts."""
    job_config = bigquery.QueryJobConfig(query_parameters=params or [])
    return [dict(r) for r in _client().query(sql, job_config=job_config).result()]
