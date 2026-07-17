"""Fetching the adapter the registry says is live.

The rule this module exists to enforce: **the runtime resolves the promoted pointer;
it never hard-codes a path.** `baseline/v1.0.0/adapter.safetensors` is where today's
adapter happens to live — but if the app read that path directly, promoting `v1.1.0`
would change a row in BigQuery and nothing else. The registry would be decorative, and
"promote to production" would be a button that lies.

**Two caches, and the reason for each is measured, not assumed.**

| | measured cost | strategy |
| --- | --- | --- |
| the pointer | **~2s** per BigQuery query | cached for `POINTER_TTL_SEC` |
| the bytes | ~5s for 3.2MB from GCS | cached forever, keyed by version |

The first row was a surprise and it changed the design. The original plan re-read the
pointer on every call, on the reasoning that "one small query is cheap." It is not:
BigQuery is an **analytical warehouse**, and ~2s of job latency is what it is. That is
fine for an append-only promotion audit trail — which is why `active_version` lives
there — and completely wrong for a per-request lookup. Generation itself is ~0.4s, so
an unchecked pointer read would have been **5x the cost of the actual work**.

⚠️ **It is worse than latency: it is quota.** ZeroGPU bills the *wall-clock duration of
the borrow*, not GPU utilisation — so a 2s query inside a `@spaces.GPU` call spends 2s
of a visitor's ~120s daily ration reading one row. Anything slow must be cached, or
kept outside the borrow, or both.

**So the pointer is cached with a TTL rather than forever.** Forever would mean a
promotion needs a process restart to take effect, which makes the registry decorative
in a subtler way. A TTL bounds the staleness: promote, and within
`POINTER_TTL_SEC` the app serves the new model, at no per-request cost.

*If immediacy is ever required*, the fix is a write-through pointer: have `promote`
also write a small `active.json` to GCS (~50ms to read) and read that here, keeping
BigQuery as the history. Not needed while promotion is rare — noted so the option is
not rediscovered from scratch.

Layering: this is `data/` — cloud I/O, no torch. It returns bytes. The shell
deserialises them and applies them to a U-Net, because that is `pipeline/`'s job and
`pipeline/` may not import the cloud.
"""

from __future__ import annotations

import logging
import time

from app.data import promote
from app.storage.gcs import GCSClient

log = logging.getLogger(__name__)

# How long a resolved pointer may be trusted. This was originally 60 seconds, which
# favoured quick promotion pickup, but models are promoted rarely in this deployment.
# With sporadic generations, the old window could make nearly every request pay the
# measured ~2s BigQuery query. Fifteen minutes keeps the same bounded-staleness logic
# while spending far less visitor quota; a promotion reaches a warm process within
# this window (or immediately after a restart). Kept a module constant rather than
# config because it is a caching detail, not product logic shown to users.
POINTER_TTL_SEC = 15 * 60.0

# Keyed by model_version: an adapter's bytes never change once promoted, so this is a
# safe cache. Process-local and lost on a cold start, which is correct — the Space's
# filesystem is ephemeral and nothing here is worth persisting.
_BYTES_BY_VERSION: dict[str, bytes] = {}
_POINTER: tuple[float, dict | None] | None = None  # (monotonic_when_read, pointer)


def _active_version() -> dict | None:
    """The promoted pointer, re-read at most every POINTER_TTL_SEC."""
    global _POINTER
    now = time.monotonic()
    if _POINTER is not None and now - _POINTER[0] < POINTER_TTL_SEC:
        return _POINTER[1]
    pointer = promote.get_active_version()
    _POINTER = (now, pointer)
    return pointer


class NoActiveVersion(RuntimeError):
    """Nothing has been promoted. The app cannot generate, and must say so plainly."""


def get_active_adapter() -> tuple[str, bytes]:
    """Return (model_version, adapter bytes) for whatever is currently promoted.

    Raises NoActiveVersion if nothing is promoted — a real, explicable state (it was
    ours for two days), not a crash to swallow. The UI should say "no model has been
    promoted yet", never invent one.
    """
    active = _active_version()
    if not active:
        raise NoActiveVersion(
            "no model version has been promoted — the active_version table is empty"
        )

    version = active["model_version"]
    if version in _BYTES_BY_VERSION:
        return version, _BYTES_BY_VERSION[version]

    gcs = GCSClient()
    blob = gcs.blob_path_from_uri(active["adapter_uri"])
    log.info("fetching adapter %s from %s", version, active["adapter_uri"])
    data = gcs.download_bytes(blob)
    _BYTES_BY_VERSION[version] = data
    return version, data
