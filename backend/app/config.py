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

    # --- Model & training (Box 3). These are the knobs the training core reads;
    # no hyperparameter is ever a literal in the loop. bf16 is used on cuda only. ---
    base_model: str = "sd-legacy/stable-diffusion-v1-5"  # tiny-sd is the CPU fallback
    device: str = "cuda"                # cuda (ZeroGPU) | mps (local baseline) | cpu
    lora_rank: int = 4
    learning_rate: float = 1e-4
    resolution: int = 512
    micro_train_steps: int = 300        # the quota-sized live run; baseline uses more
    denoise_strength: float = 0.5       # img2img: noise partway, then denoise

    # --- Weights & Biases (Box 3). Optional: if the key is unset, tracking is a
    # no-op. Tracking failures are logged and swallowed — never fatal to a run. ---
    wandb_api_key: str | None = None
    wandb_project: str = "lensguard"


settings = Settings()  # constructed once, imported everywhere
