"""The two caches (architecture §2.2) — VAE latents and text embeddings.

The images and captions never change during a run, so the tensors they encode to
never change either. We compute them **once**, here, and hand the core a
`TrainingData` bundle. A training step then spends its GPU time on the U-Net, not on
re-encoding the same six pictures three hundred times.

This runs in the shell (it needs the VAE + text encoder), takes decoded PIL images
in — not URIs — so the actual image fetching stays even further out, in the script.
"""

from __future__ import annotations

import torch

from app.pipeline.models import Models
from app.pipeline.types import TrainingData


def _to_model_input(image, resolution: int, dtype: torch.dtype) -> torch.Tensor:
    """PIL RGB → a (3, H, W) tensor in [-1, 1], the range SD's VAE expects."""
    image = image.convert("RGB").resize((resolution, resolution))
    array = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8).float() / 255.0
    chw = array.view(resolution, resolution, 3).permute(2, 0, 1)
    return (chw * 2.0 - 1.0).to(dtype)


@torch.no_grad()
def encode_images(models: Models, images: list, resolution: int) -> torch.Tensor:
    """VAE-encode images to scaled latents: (N, 4, resolution/8, resolution/8)."""
    batch = torch.stack([_to_model_input(im, resolution, models.dtype) for im in images])
    batch = batch.to(models.device)
    latents = models.vae.encode(batch).latent_dist.sample()
    return (latents * models.vae.config.scaling_factor).detach()


@torch.no_grad()
def encode_prompt(models: Models, caption: str, count: int) -> torch.Tensor:
    """Text-encode one caption and repeat it per image: (count, 77, dim)."""
    tokens = models.tokenizer(
        caption,
        padding="max_length",
        max_length=models.tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    ).input_ids.to(models.device)
    embedding = models.text_encoder(tokens)[0]  # (1, 77, dim)
    return embedding.repeat(count, 1, 1).detach()


def build_training_data(models: Models, images: list, caption: str, resolution: int) -> TrainingData:
    """Encode a subject's images + shared caption into the cached tensors the core trains on."""
    latents = encode_images(models, images, resolution)
    embeddings = encode_prompt(models, caption, count=latents.shape[0])
    return TrainingData(latents=latents, text_embeddings=embeddings)
