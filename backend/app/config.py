"""The single source of truth for environment configuration.

Nothing else in the app reads os.environ or calls load_dotenv. Import `settings`
from here. Fail fast at startup if required config is missing (pydantic does this
for us — a missing required field raises on construction).

Only the fields needed so far are declared; more get added as boxes land.
"""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",  # tolerate env vars we haven't declared yet
    )

    # --- Google Cloud ---
    gcp_project_id: str
    gcs_bucket: str
    bigquery_dataset: str
    # Local: a path to gcp-key.json. On the Space: the JSON blob itself (a secret).
    # storage/gcs.py resolves either form.
    gcp_credentials_json: str

    # --- Retention (matches the GCS lifecycle rule + BigQuery table expiry) ---
    retention_days: int = 30


settings = Settings()  # constructed once, imported everywhere
