"""Google Cloud Storage client wrapper.

A thin, reusable layer over google-cloud-storage: construct an authenticated
client from config, upload bytes/files, and build public URLs. All GCS access in
the app goes through here — callers never touch the SDK or credentials directly.
"""

from __future__ import annotations

import json
from pathlib import Path

from google.cloud import storage
from google.oauth2 import service_account

from app.config import settings


def _credentials() -> service_account.Credentials:
    """Resolve the credential from config, accepting either form.

    - Local dev: `GCP_CREDENTIALS_JSON` is a path to gcp-key.json.
    - The Space: it is the JSON blob itself (an HF secret).

    One field, both environments, resolved explicitly here rather than relying on
    the ambient GOOGLE_APPLICATION_CREDENTIALS env var.
    """
    value = settings.gcp_credentials_json
    candidate = Path(value)
    if candidate.exists():
        return service_account.Credentials.from_service_account_file(str(candidate))
    return service_account.Credentials.from_service_account_info(json.loads(value))


class GCSClient:
    def __init__(self) -> None:
        self._client = storage.Client(
            project=settings.gcp_project_id, credentials=_credentials()
        )
        self._bucket = self._client.bucket(settings.gcs_bucket)

    def upload_file(self, local_path: str | Path, blob_path: str, content_type: str | None = None) -> str:
        """Upload a local file to `blob_path` in the bucket. Returns the public URL."""
        blob = self._bucket.blob(blob_path)
        blob.upload_from_filename(str(local_path), content_type=content_type)
        return self.public_url(blob_path)

    def upload_bytes(self, data: bytes, blob_path: str, content_type: str) -> str:
        blob = self._bucket.blob(blob_path)
        blob.upload_from_string(data, content_type=content_type)
        return self.public_url(blob_path)

    def public_url(self, blob_path: str) -> str:
        # The bucket grants allUsers Storage Object Viewer, so this URL is readable
        # by the browser without signing.
        return f"https://storage.googleapis.com/{settings.gcs_bucket}/{blob_path}"

    def list_prefix(self, prefix: str) -> list[str]:
        return [b.name for b in self._client.list_blobs(self._bucket, prefix=prefix)]
