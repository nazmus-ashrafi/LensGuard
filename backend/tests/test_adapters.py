"""Adapter resolution: the registry must actually govern what gets served.

The tests that matter here are behavioural, not structural:

  1. a promotion takes effect WITHOUT a restart (once the pointer TTL lapses)
  2. the pointer is NOT re-read on every call (it costs ~2s — measured)
  3. the same version is not re-downloaded (the bytes are cached)
  4. nothing promoted -> a clear error, never a guess

(1) and (2) pull against each other, which is exactly why both are pinned. Cache the
pointer forever and (2) stays green while (1) silently breaks — "promote to production"
becomes a button that changes a database row and nothing else, until someone restarts
the Space. Re-read it every call and (1) is perfect while every generation pays a 2s
tax out of the visitor's GPU quota. The TTL is the seam between those, so both sides
of it are asserted.
"""

from __future__ import annotations

import pytest

from app.data import adapters, promote


class FakeGCS:
    """Counts downloads so 'is it cached?' is a measurement, not a hope."""

    def __init__(self, payloads: dict[str, bytes]) -> None:
        self.payloads = payloads
        self.downloads: list[str] = []

    def blob_path_from_uri(self, uri: str) -> str:
        return uri.split("/", 3)[3]

    def download_bytes(self, blob: str) -> bytes:
        self.downloads.append(blob)
        return self.payloads[blob]


@pytest.fixture(autouse=True)
def _clear_cache():
    adapters._BYTES_BY_VERSION.clear()
    adapters._POINTER = None
    yield
    adapters._BYTES_BY_VERSION.clear()
    adapters._POINTER = None


def _wire(monkeypatch, active, gcs) -> list[int]:
    """Wire the fakes; returns a one-element list counting pointer reads."""
    reads = [0]

    def _read():
        reads[0] += 1
        return active()

    monkeypatch.setattr(promote, "get_active_version", _read)
    monkeypatch.setattr(adapters, "GCSClient", lambda: gcs)
    return reads


def test_returns_the_promoted_version(monkeypatch):
    gcs = FakeGCS({"baseline/v1.0.0/adapter.safetensors": b"WEIGHTS-1"})
    _wire(monkeypatch, lambda: {
        "model_version": "v1.0.0",
        "adapter_uri": "gs://b/baseline/v1.0.0/adapter.safetensors",
    }, gcs)

    assert adapters.get_active_adapter() == ("v1.0.0", b"WEIGHTS-1")


def test_same_version_is_downloaded_once(monkeypatch):
    gcs = FakeGCS({"baseline/v1.0.0/adapter.safetensors": b"WEIGHTS-1"})
    _wire(monkeypatch, lambda: {
        "model_version": "v1.0.0",
        "adapter_uri": "gs://b/baseline/v1.0.0/adapter.safetensors",
    }, gcs)

    for _ in range(5):
        adapters.get_active_adapter()
    assert len(gcs.downloads) == 1, f"re-downloaded 3.2MB per call: {gcs.downloads}"


def test_pointer_is_not_reread_on_every_call(monkeypatch):
    """A pointer read is a ~2s BigQuery job, spent from the visitor's GPU quota."""
    gcs = FakeGCS({"baseline/v1.0.0/adapter.safetensors": b"WEIGHTS-1"})
    reads = _wire(monkeypatch, lambda: {
        "model_version": "v1.0.0",
        "adapter_uri": "gs://b/baseline/v1.0.0/adapter.safetensors",
    }, gcs)

    for _ in range(5):
        adapters.get_active_adapter()
    assert reads[0] == 1, f"queried BigQuery {reads[0]}x — ~2s each, per generation"


def test_a_promotion_takes_effect_once_the_ttl_lapses(monkeypatch):
    """The one that stops the registry becoming decorative.

    Pinned by expiring the TTL rather than sleeping: we assert the *mechanism*
    (a lapsed pointer is re-read), not the wall clock.
    """
    gcs = FakeGCS({
        "baseline/v1.0.0/adapter.safetensors": b"WEIGHTS-1",
        "baseline/v1.1.0/adapter.safetensors": b"WEIGHTS-2",
    })
    live = {"model_version": "v1.0.0", "adapter_uri": "gs://b/baseline/v1.0.0/adapter.safetensors"}
    # dict(live), not live: the real get_active_version() builds a fresh dict from each
    # query result. Handing back the same object would let this test mutate the cache
    # in place and "pass" a re-read that never happened.
    _wire(monkeypatch, lambda: dict(live), gcs)

    assert adapters.get_active_adapter() == ("v1.0.0", b"WEIGHTS-1")

    # somebody promotes v1.1.0 — same process, no restart
    live["model_version"] = "v1.1.0"
    live["adapter_uri"] = "gs://b/baseline/v1.1.0/adapter.safetensors"

    # within the TTL the old pointer is still trusted — the deliberate trade
    assert adapters.get_active_adapter()[0] == "v1.0.0"

    # once it lapses, the new version is served, with no restart
    monkeypatch.setattr(adapters, "POINTER_TTL_SEC", 0.0)
    assert adapters.get_active_adapter() == ("v1.1.0", b"WEIGHTS-2"), (
        "still serving the old adapter after the TTL lapsed — the pointer is stuck"
    )


def test_nothing_promoted_raises_rather_than_guesses(monkeypatch):
    gcs = FakeGCS({})
    _wire(monkeypatch, lambda: None, gcs)

    with pytest.raises(adapters.NoActiveVersion):
        adapters.get_active_adapter()
    assert gcs.downloads == [], "tried to download something with nothing promoted"
