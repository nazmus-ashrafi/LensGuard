"""The calibration corpus — the evidence the gate's thresholds are derived from.

A threshold nobody can trace back to a judgement is just a number in a config file. This
module holds the two halves that make ours auditable: the **samples** (images plus the
scores the machine gave them) and the **labels** (what a human decided, blind).

Three rules are load-bearing here, and each one is enforced by code below rather than by
remembering:

**The labelling queue never returns a score.** `list_for_labelling()` selects the image,
the prompt and the reference — and nothing else. If the labeller can see `DINO 0.83`
while deciding, the verdict is anchored to the machine's opinion and the derived
threshold is fitted to the model's view of itself. That is circular, and it would look
rigorous, which makes it worse.

**The split is assigned once, at registration, and stored.** Not computed at derivation
time. A split that can be recomputed is a split that can be *re*computed until the
held-out numbers look good.

**The failure tag never enters derivation.** `fetch_for_derivation()` returns the binary
verdict and the scores. Tags describe *why* something failed and drive the dataset brief;
letting them shape the bar would silently turn one binary threshold into a multi-class
model nobody designed.

Unlike `assets` and `failure_pool`, these tables are **not partitioned**: they are the
provenance behind shipped thresholds, so they must outlive the 30-day retention window.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from google.cloud import bigquery

from app.storage import bigquery as bq

SPLITS = {"CALIBRATION", "HELDOUT"}
VERDICTS = {"ACCEPT", "REJECT"}


def register_sample(
    sample_id: str,
    split: str,
    source: str,
    mode: str,
    prompt: str,
    image_uri: str,
    model_version: str,
    seed: int | None = None,
    reference_blob: str | None = None,
    clip_score: float | None = None,
    dino_score: float | None = None,
    lpips_score: float | None = None,
) -> None:
    """Append one corpus sample. `split` is fixed here and never recomputed later."""
    if split not in SPLITS:
        raise ValueError(f"unknown split: {split!r}")
    bq.insert(
        "calibration_samples",
        {
            "sample_id": sample_id,
            "split": split,
            "source": source,
            "mode": mode,
            "prompt": prompt,
            "seed": seed,
            "reference_blob": reference_blob,
            "image_uri": image_uri,
            "clip_score": clip_score,
            "dino_score": dino_score,
            "lpips_score": lpips_score,
            "model_version": model_version,
            "created_at": datetime.now(timezone.utc).isoformat(),
        },
    )


def list_for_labelling(limit: int = 200) -> list[dict]:
    """Unlabelled samples, for the blind labelling queue.

    **Deliberately selects no score column.** See the module docstring: the labeller must
    not be able to see what the machine thought. Both splits are returned — all 100 are
    labelled in one sitting so the definitions cannot drift between sessions; the split
    is what keeps the held-out verdicts out of derivation, not the order of labelling.
    """
    return bq.query(
        f"SELECT sample_id, mode, prompt, image_uri, reference_blob "
        f"FROM `{bq.table_ref('calibration_samples')}` s "
        f"WHERE NOT EXISTS ("
        f"  SELECT 1 FROM `{bq.table_ref('calibration_labels')}` l "
        f"  WHERE l.sample_id = s.sample_id) "
        f"ORDER BY created_at "
        f"LIMIT {int(limit)}",
    )


def submit_label(
    sample_id: str,
    verdict: str,
    failure_vector: str | None = None,
    note: str | None = None,
) -> str:
    """Record one blind human verdict. Returns the new label_id.

    Validated here because this arrives from the browser (backend/AGENTS.md: validate at
    boundaries). A REJECT may carry a tag; an ACCEPT may not — an "accepted failure" is a
    contradiction, and letting one through would put noise in the dataset brief.
    """
    if verdict not in VERDICTS:
        raise ValueError(f"unknown verdict: {verdict!r}")
    if verdict == "ACCEPT" and failure_vector:
        raise ValueError("an ACCEPT cannot carry a failure_vector")

    label_id = str(uuid.uuid4())
    bq.insert(
        "calibration_labels",
        {
            "label_id": label_id,
            "sample_id": sample_id,
            "verdict": verdict,
            "failure_vector": failure_vector,
            "note": note,
            "created_at": datetime.now(timezone.utc).isoformat(),
        },
    )
    return label_id


def fetch_for_derivation(split: str) -> list[dict]:
    """Labelled samples in one split: the scores and the binary verdict, nothing else.

    Tags are omitted on purpose — the bar is fitted to ACCEPT/REJECT alone.
    """
    if split not in SPLITS:
        raise ValueError(f"unknown split: {split!r}")
    return bq.query(
        f"SELECT s.sample_id, s.mode, s.clip_score, s.dino_score, s.lpips_score, l.verdict "
        f"FROM `{bq.table_ref('calibration_samples')}` s "
        f"JOIN `{bq.table_ref('calibration_labels')}` l ON l.sample_id = s.sample_id "
        f"WHERE s.split = @split "
        f"ORDER BY s.sample_id",
        [bigquery.ScalarQueryParameter("split", "STRING", split)],
    )


def corpus_gallery() -> list[dict]:
    """The labelled corpus as browsable evidence: image, prompt, verdict, tag.

    Deliberately returns **only facts that were recorded**, never anything derived. The
    frozen artifact remains the authority on gate outcomes and agreement; this supplies the
    image URL, the prompt and the failure tag, which the artifact omits — the tag on
    purpose, since tags never entered the derivation.

    Safe to expose now in a way `list_for_labelling` is not: blindness protects the
    *labelling*, and that is finished and frozen. Showing the corpus afterwards is how the
    threshold's provenance becomes checkable rather than asserted.
    """
    return bq.query(
        f"SELECT s.sample_id, s.mode, s.prompt, s.split, s.image_uri, "
        f"       l.verdict, l.failure_vector "
        f"FROM `{bq.table_ref('calibration_samples')}` s "
        f"JOIN `{bq.table_ref('calibration_labels')}` l ON l.sample_id = s.sample_id "
        f"ORDER BY s.sample_id",
    )


def registered_sample_ids() -> set[str]:
    """Every sample_id already in the corpus, so a re-run can skip them.

    `register_sample` appends unconditionally — BigQuery has no upsert here — so without
    this a second run would insert every row again. Duplicates would not look like an
    error: they would silently double-weight those samples in the derivation.
    """
    rows = bq.query(f"SELECT sample_id FROM `{bq.table_ref('calibration_samples')}`")
    return {r["sample_id"] for r in rows}


def stray_sample_ids(prefix: str = "_") -> list[str]:
    """Sample ids starting with `prefix` — test rows that must never reach a derivation.

    Queries the samples table directly rather than the labelled join: an unlabelled stray
    is still a stray, and it would be counted in `n` on the calibration page even if it
    never influenced a threshold.
    """
    rows = bq.query(
        f"SELECT sample_id FROM `{bq.table_ref('calibration_samples')}` "
        f"WHERE STARTS_WITH(sample_id, @prefix) ORDER BY sample_id",
        [bigquery.ScalarQueryParameter("prefix", "STRING", prefix)],
    )
    return [r["sample_id"] for r in rows]


def corpus_summary() -> list[dict]:
    """Counts per split and verdict — the honesty panel, and the pre-derivation check.

    Both classes must be populated in both splits before deriving anything; a threshold
    fitted to one class is not a threshold.
    """
    return bq.query(
        f"SELECT s.split, l.verdict, COUNT(*) AS n "
        f"FROM `{bq.table_ref('calibration_samples')}` s "
        f"LEFT JOIN `{bq.table_ref('calibration_labels')}` l ON l.sample_id = s.sample_id "
        f"GROUP BY 1, 2 ORDER BY 1, 2",
    )
