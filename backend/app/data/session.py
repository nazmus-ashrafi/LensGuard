"""Anonymous session identity.

There is no login. Each visitor carries an `owner_session_id` — a UUID minted in
the browser and stamped on every run, asset, and failure row, so a visitor sees
their own history and real auth is additive later (never a migration).

Validation lives here because `owner_session_id` arrives from an untrusted client;
everything downstream trusts it.
"""

from __future__ import annotations

import uuid


def normalize_session_id(raw: str | None) -> str:
    """Return a valid session UUID. Accept a well-formed one from the browser;
    otherwise mint a fresh one (covers server-side callers like the seed script)."""
    if raw:
        try:
            return str(uuid.UUID(raw))
        except ValueError:
            pass
    return str(uuid.uuid4())
