"""The single source of truth for environment configuration.

Nothing else in the package reads os.environ or calls load_dotenv — import `settings`
from here. Every field has a default, because `import lensguard` must succeed with no
config present at all; a user only ever sets one to force a device or swap a model.

🔴 A derived threshold is NOT configuration and never appears here. It is fitted evidence
that lives in the frozen `lensguard.json` with its full provenance — candidate, model
snapshot, n, split sizes, J, CI, date. A threshold a human can edit is a threshold a human
can fudge. (AGENTS.md § Configuration.)

The Google Cloud, training, generation, ZeroGPU-reservation, hardcoded-threshold and
Weights & Biases fields that used to live here belonged to the hosted demo app LensGuard
grew out of. Verified to have no consumer in the OSS and removed 2026-07-27;
cloud storage returns, if it returns, as an optional extra whose settings load only when
that extra is installed.
"""

from __future__ import annotations

import logging
import os
import sys
from contextlib import contextmanager
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_cache_root() -> Path:
    """Resolve the platform cache convention in the settings layer, once."""
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local"
    else:
        base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "lensguard"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="LENSGUARD_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",  # tolerate env vars we have not declared
    )

    # Device for the metric candidates. "auto" resolves at use — cuda, then mps, then cpu;
    # an explicit value is honoured. Not "cuda": that was right for the hosted demo's GPU and
    # wrong for every machine `pip install lensguard` runs on, where it raised "Torch not compiled
    # with CUDA enabled" on the first real scoring run.
    device: str = "auto"

    # The models the metric candidates load — established hub implementations, never
    # hand-rolled. Each id is paired with an immutable Hub commit so the same candidate
    # cannot silently change underneath a frozen threshold. Override both fields together
    # when deliberately testing a different checkpoint.
    clip_model: str = "openai/clip-vit-base-patch32"       # image <-> text agreement
    clip_model_revision: str = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
    siglip_model: str = "google/siglip-base-patch16-224"   # image <-> text, sigmoid-trained
    siglip_model_revision: str = "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed"
    dino_model: str = "facebook/dino-vits16"               # subject identity vs the reference
    dino_model_revision: str = "abe3b354cb6a9b6f146096b14a4a9d7eecbcb4bd"
    lpips_net: str = "alex"                                 # perceptual-distance backbone
    resolution: int = 512                                  # square side images are scored at

    ollama_base_url: str = "http://localhost:11434"
    ollama_temperature: float = Field(default=0.0, ge=0)
    ollama_timeout_seconds: float = Field(default=300.0, gt=0)

    label_page_size: int = Field(default=12, gt=0)

    # First-run demo assets. The socket timeout bounds each blocked network operation rather
    # than the whole 24 MB transfer, so a slow but active download can still finish.
    cache_root: Path = Field(default_factory=_default_cache_root)
    demo_download_timeout_seconds: float = Field(default=30.0, gt=0)


settings = Settings()  # constructed once, imported everywhere


@contextmanager
def quiet_checkpoint_reports():
    """Limit model-loading chatter to the duration of a checkpoint load.

    The pinned DINO checkpoint omits an unused pooler. SigLIP reports unused
    special tokens. Keep Hub errors and retry notices visible during downloads.
    """
    from transformers.utils import logging as transformers_log  # noqa: PLC0415

    def skip_token_prompt(record):
        message = record.getMessage()
        return not (record.levelno == logging.WARNING and "HF_TOKEN" in message
                    and "higher rate limits" in message)

    hub = logging.getLogger("huggingface_hub.utils._http")
    previous = transformers_log.get_verbosity()
    progress = transformers_log.is_progress_bar_enabled()
    # Transformers can start a background Hub request for a .bin checkpoint even
    # with local_files_only=True. Conversion would target a different revision.
    conversion = "DISABLE_SAFETENSORS_CONVERSION"
    prior_conversion = os.environ.get(conversion)
    os.environ[conversion] = "1"
    hub.addFilter(skip_token_prompt)
    transformers_log.set_verbosity_error()
    if progress:
        transformers_log.disable_progress_bar()
    try:
        yield
    finally:
        if prior_conversion is None:
            os.environ.pop(conversion, None)
        else:
            os.environ[conversion] = prior_conversion
        if progress:
            transformers_log.enable_progress_bar()
        transformers_log.set_verbosity(previous)
        hub.removeFilter(skip_token_prompt)
