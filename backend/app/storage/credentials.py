"""Resolve Google credentials from config — shared by the GCS and BigQuery clients.

One field (`GCP_CREDENTIALS_JSON`), two forms: a path to gcp-key.json (local) or the
JSON blob itself (the Space). Resolved explicitly here, not via the ambient
GOOGLE_APPLICATION_CREDENTIALS env var, so there is a single, testable code path.
"""

from __future__ import annotations

import json
from pathlib import Path

from google.oauth2 import service_account

from app.config import settings


def google_credentials() -> service_account.Credentials:
    value = settings.gcp_credentials_json
    candidate = Path(value)
    if candidate.exists():
        return service_account.Credentials.from_service_account_file(str(candidate))
    return service_account.Credentials.from_service_account_info(json.loads(value))
