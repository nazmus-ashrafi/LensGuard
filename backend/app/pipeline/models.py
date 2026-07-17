"""Model loading and LoRA application — the shell's model factory.

This module owns `diffusers` and `peft`. It builds the SD 1.5 components the pure
core trains on, applies the LoRA adapter to the U-Net, and knows how to save/load
those adapter weights. The core never imports any of this — it receives the U-Net
and scheduler as plain injected objects.

Device policy (architecture §2.1, §2.3): weights load to the configured device;
bf16 on CUDA, fp32 elsewhere (MPS/CPU bf16 is unreliable). The VAE and text encoder
are frozen — only the LoRA params on the U-Net train.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from peft import LoraConfig
from transformers import CLIPTextModel, CLIPTokenizer

# The cross-attention projections LoRA adapts — where the subject/text binding lives.
# rank 4 here is ~0.09% of the U-Net's params (measured, Box 1).
LORA_TARGETS = ["to_q", "to_k", "to_v", "to_out.0"]


def dtype_for(device: str) -> torch.dtype:
    return torch.bfloat16 if torch.device(device).type == "cuda" else torch.float32


@dataclass
class Models:
    """The SD 1.5 components. `noise_scheduler` is the *training* scheduler (DDPM);
    inference uses its own scheduler, built in `infer.py`."""

    tokenizer: CLIPTokenizer
    text_encoder: CLIPTextModel
    vae: AutoencoderKL
    unet: UNet2DConditionModel
    noise_scheduler: DDPMScheduler
    device: str
    dtype: torch.dtype


def load_models(base_model: str, device: str) -> Models:
    """Load every SD 1.5 component to `device`, freeze the ones that never train."""
    dtype = dtype_for(device)
    tokenizer = CLIPTokenizer.from_pretrained(base_model, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(base_model, subfolder="text_encoder", torch_dtype=dtype)
    vae = AutoencoderKL.from_pretrained(base_model, subfolder="vae", torch_dtype=dtype)
    unet = UNet2DConditionModel.from_pretrained(base_model, subfolder="unet", torch_dtype=dtype)
    noise_scheduler = DDPMScheduler.from_pretrained(base_model, subfolder="scheduler")

    text_encoder.to(device).requires_grad_(False).eval()
    vae.to(device).requires_grad_(False).eval()
    unet.to(device)

    return Models(tokenizer, text_encoder, vae, unet, noise_scheduler, device, dtype)


def apply_lora(unet: UNet2DConditionModel, rank: int) -> UNet2DConditionModel:
    """Attach a LoRA adapter to the U-Net's cross-attention and freeze everything else,
    so `p.requires_grad` marks exactly the LoRA tensors the core will train."""
    config = LoraConfig(
        r=rank,
        lora_alpha=rank,
        init_lora_weights="gaussian",
        target_modules=LORA_TARGETS,
    )
    unet.add_adapter(config)
    for name, param in unet.named_parameters():
        param.requires_grad = "lora" in name
    return unet


def load_adapter_weights(unet: UNet2DConditionModel, state_dict: dict[str, torch.Tensor]) -> None:
    """Copy trained LoRA tensors back into a freshly-`apply_lora`'d U-Net, by name.

    The training core produced `state_dict` from `named_parameters()`; re-applying
    LoRA with the same rank reproduces the same parameter names, so this is a plain
    keyed copy — no peft serialization format involved."""
    params = dict(unet.named_parameters())
    with torch.no_grad():
        for name, tensor in state_dict.items():
            params[name].copy_(tensor.to(params[name].device, params[name].dtype))
