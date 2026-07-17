"""Google Cloud Storage client wrapper.

A thin, reusable layer over google-cloud-storage: construct an authenticated
client from config, upload bytes/files, and build public URLs. All GCS access in
the app goes through here — callers never touch the SDK or credentials directly.
"""

from __future__ import annotations

from pathlib import Path

from google.cloud import storage

from app.config import settings
from app.storage.credentials import google_credentials


class GCSClient:
    def __init__(self) -> None:
        self._client = storage.Client(
            project=settings.gcp_project_id, credentials=google_credentials()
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

    def download_text(self, blob_path: str) -> str:
        """Read a blob's contents as text (authenticated, works on private objects too)."""
        return self._bucket.blob(blob_path).download_as_text()

    def download_bytes(self, blob_path: str) -> bytes:
        """Read a blob's raw bytes — how the promoted adapter reaches the GPU."""
        return self._bucket.blob(blob_path).download_as_bytes()

    def blob_path_from_uri(self, uri: str) -> str:
        """`gs://<bucket>/a/b.bin` -> `a/b.bin`, rejecting another bucket's URI.

        The ledger stores fully-qualified `gs://` URIs (they are meaningful outside
        this process); the SDK wants a bucket-relative path. Validated rather than
        string-stripped, because silently reading the wrong bucket is worse than failing.
        """
        prefix = f"gs://{settings.gcs_bucket}/"
        if not uri.startswith(prefix):
            raise ValueError(f"URI is not in bucket {settings.gcs_bucket!r}: {uri!r}")
        return uri[len(prefix):]

    def public_url(self, blob_path: str) -> str:
        # The bucket grants allUsers Storage Object Viewer, so this URL is readable
        # by the browser without signing.
        return f"https://storage.googleapis.com/{settings.gcs_bucket}/{blob_path}"

    def list_prefix(self, prefix: str) -> list[str]:
        return [b.name for b in self._client.list_blobs(self._bucket, prefix=prefix)]
