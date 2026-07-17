"""Resolve Google credentials from config — shared by the GCS and BigQuery clients.

One field (`GCP_CREDENTIALS_JSON`), two forms: a path to gcp-key.json (local) or the
JSON blob itself (a Space secret). Resolved explicitly here, not via the ambient
GOOGLE_APPLICATION_CREDENTIALS env var, so there is a single, testable code path.

## 🔴 Why this file is paranoid (2026-07-17: it leaked a private key)

The original was three lines:

    candidate = Path(value)
    if candidate.exists():                      # <- the bug
        return ...from_service_account_file(...)
    return ...from_service_account_info(json.loads(value))

`Path(blob).exists()` **asks the filesystem about the secret**. A key blob is not a
valid filename, so the OS raised `ENAMETOOLONG` — and Python puts the offending
filename in the exception message. The "filename" was the entire service-account key.
It went to stdout, into a **public** Space's container logs, and the key had to be
revoked.

Two rules fall out of that, and they are why this file looks like this:

**1. Decide by inspecting the value, never by handing it to an API that might echo it.**
A credential must never be an argument to something that reports failure by quoting
its input. Real JSON starts with `{`; that is a string check, and it cannot throw.

**2. No error from here may contain the value — even indirectly.** Every raise is
`from None`, severing the exception chain, because the *chained* error is exactly what
leaked (nothing here formatted the key; `OSError` did). Messages carry the value's
length, never its bytes.

The deeper lesson, which is not about paths at all: **the blob branch had never once
executed.** Every test and every script ran the local path. A branch nothing has ever
run is not tested, it is merely written — and this one was reached for the first time
by a public server.
"""

from __future__ import annotations

import json
from pathlib import Path

from google.oauth2 import service_account

from app.config import settings

# A filesystem path is never this long; anything longer is a blob we must not stat.
_MAX_PATH_LEN = 512


def _redacted(value: str) -> str:
    """Describe the value without ever revealing it."""
    return f"<{len(value)} chars>"


def google_credentials() -> service_account.Credentials:
    """Build credentials from a JSON blob or a key-file path.

    Raises RuntimeError with a redacted message if the value is neither. Never lets
    the value reach an exception message, a log, or stdout.
    """
    value = settings.gcp_credentials_json
    candidate = value.strip()

    # The blob form (a Space secret). Checked FIRST and by string inspection, so the
    # secret is never passed to the filesystem.
    if candidate.startswith("{"):
        try:
            info = json.loads(candidate)
        except json.JSONDecodeError:
            raise RuntimeError(
                f"GCP_CREDENTIALS_JSON starts with '{{' but is not valid JSON {_redacted(value)}"
            ) from None
        try:
            return service_account.Credentials.from_service_account_info(info)
        except Exception:
            raise RuntimeError(
                "GCP_CREDENTIALS_JSON parsed as JSON but is not a service-account key "
                f"(expected fields like type/client_email/private_key) {_redacted(value)}"
            ) from None

    # The path form (local dev). Length-guarded so a malformed value can never reach
    # the OS as a filename, and OSError is swallowed rather than allowed to quote it.
    try:
        exists = len(candidate) <= _MAX_PATH_LEN and Path(candidate).is_file()
    except OSError:
        exists = False
    if not exists:
        raise RuntimeError(
            "GCP_CREDENTIALS_JSON is neither a JSON blob (it does not start with '{') "
            f"nor a path to an existing file {_redacted(value)}"
        ) from None
    return service_account.Credentials.from_service_account_file(candidate)
