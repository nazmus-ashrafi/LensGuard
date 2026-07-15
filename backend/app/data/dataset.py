"""Dataset manifest + model provenance — the read side of the data plane.

The manifest (`dataset/manifest.json` in GCS, written by seed_gcs.py) is the single
source of truth for what the dataset contains. Provenance answers "what is the
currently-promoted model, and what did it learn from?" — the disclosure the fast
path shows before a visitor trusts a generation.
"""

from __future__ import annotations

import json

from app.data import promote
from app.storage.gcs import GCSClient

MANIFEST_BLOB = "dataset/manifest.json"


def get_manifest() -> dict:
    """The full dataset manifest: subjects, captions, tokens, image URLs, baseline."""
    return json.loads(GCSClient().download_text(MANIFEST_BLOB))


def get_provenance() -> dict:
    """What the currently-promoted model is and what it was trained on.

    Combines the active-version pointer (the model registry) with the baseline
    subject's dataset entry, so the UI can show the images, count, and captions the
    shipped model actually learned from.
    """
    manifest = get_manifest()
    baseline_subject = manifest["baseline_subject"]
    active = promote.get_active_version()  # None until v1.0.0 is promoted
    return {
        "active_version": active,
        "baseline_subject": baseline_subject,
        "dataset": manifest["subjects"][baseline_subject],
    }
