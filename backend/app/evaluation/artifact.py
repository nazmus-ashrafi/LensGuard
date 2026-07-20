"""Read the frozen calibration artifact — the provenance behind the thresholds.

`scripts/derive_thresholds.py` writes it once; everything that displays a threshold, an
interval, or the promotion decision reads it from here. Nothing recomputes those numbers
for display: a UI that re-derives what it shows can drift from what was actually frozen,
and then the page and the record disagree about what the product measured.

Cached for the process. The artifact is immutable by construction — a new derivation is a
new version — so there is nothing to invalidate.
"""

from __future__ import annotations

import json

from app.storage.gcs import GCSClient

ARTIFACT_VERSION = "v1"
ARTIFACT_BLOB = f"calibration/{ARTIFACT_VERSION}/thresholds.json"

_cached: dict | None = None


def load() -> dict | None:
    """The frozen artifact, or None if no derivation has been run yet.

    None rather than a raise: the app must still boot and serve the rest of the product
    before a corpus exists. Callers show the absence honestly instead of inventing a bar.
    """
    global _cached
    if _cached is None:
        gcs = GCSClient()
        if ARTIFACT_BLOB not in gcs.list_prefix(f"calibration/{ARTIFACT_VERSION}/"):
            return None
        _cached = json.loads(gcs.download_text(ARTIFACT_BLOB))
    return _cached
