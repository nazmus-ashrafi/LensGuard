"""The `runs` ledger — one row per training run (architecture §5.2).

`runs` is permanent (it is the version history), so this is the durable record that
a given `model_version` was trained, with what hyperparameters, to what final loss,
and where its adapter landed. Written by the shell once the core returns and the
adapter is safely in GCS — never speculatively, never on failure without a status.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

from app.storage import bigquery as bq


def write_run(
    run_id: str,
    owner_session_id: str,
    model_version: str,
    base_model: str,
    hyperparams: dict,
    final_loss: float,
    status: str,
    adapter_uri: str | None,
    duration_sec: float,
    wandb_run_url: str | None = None,
    error: str | None = None,
) -> None:
    """Append a run row. `status` is COMPLETED | FAILED | CANCELLED."""
    bq.insert(
        "runs",
        {
            "run_id": run_id,
            "owner_session_id": owner_session_id,
            "model_version": model_version,
            "base_model": base_model,
            "hyperparams": json.dumps(hyperparams),
            "final_loss": final_loss,
            "status": status,
            "error": error,
            "adapter_uri": adapter_uri,
            "wandb_run_url": wandb_run_url,
            "duration_sec": duration_sec,
            "created_at": datetime.now(timezone.utc).isoformat(),
        },
    )
