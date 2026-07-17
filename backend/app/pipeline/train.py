"""The training core — the Functional Core. Pure math, zero I/O.

This is the engine room. It takes precomputed tensors, a LoRA'd U-Net, and a noise
scheduler (all built by the shell), runs the diffusion training loop, and:

  - **yields** progress events (`Phase`, `Step`, `Sample`) as it goes, and
  - **returns** the trained adapter's weights, in memory (`TrainedAdapter`).

It does not upload, does not log to W&B, does not write a database row, does not
import Gradio. Every one of those side-effects is the shell's job, driven by the
events this function yields and the object it returns. The import-boundary test
(`tests/test_import_boundary.py`) enforces that purity mechanically.

The U-Net and scheduler are *injected* (dependency injection), so the core depends
on their behaviour (`unet(...).sample`, `scheduler.add_noise`) without importing
`diffusers`. That keeps the loop honest and this module trivially unit-testable
with lightweight stand-ins.

The five lines of a diffusion training step (the thing worth understanding):
  1. take a clean image latent, draw random Gaussian `noise`
  2. draw a random `timestep` t, and add t-worth of that noise → `noisy`
  3. ask the U-Net to predict the noise it thinks was added
  4. loss = MSE(prediction, the noise we actually added)
  5. backprop that loss into the LoRA weights, step the optimizer
Repeat. The model learns to *undo* noise, which is the same thing as learning to
*generate* the images it was trained on.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Generator
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from app.events import Phase, Sample, Step, TrainEvent
from app.pipeline.types import TrainedAdapter, TrainingData, TrainRequest

if TYPE_CHECKING:
    from torch import nn


def train_core(
    request: TrainRequest,
    data: TrainingData,
    unet: "nn.Module",
    noise_scheduler,
    sampler: Callable[[], "object"] | None = None,
) -> Generator[TrainEvent, None, TrainedAdapter]:
    """Run the LoRA fine-tune. Yields progress; returns the trained adapter.

    `unet` arrives with LoRA already applied and non-LoRA params frozen (the shell's
    `models.apply_lora` did that), so "the trainable params" is exactly the LoRA set.
    `sampler`, if given, is a zero-arg closure the shell built over the live `unet`
    and a reference image; the core calls it to produce an in-memory preview.
    """
    device = torch.device(request.device)
    n = data.latents.shape[0]
    trainable = [p for p in unet.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=request.learning_rate)
    num_timesteps = noise_scheduler.config.num_train_timesteps

    # bf16 autocast on CUDA only; fp32 on mps/cpu (bf16 is unreliable there).
    use_bf16 = device.type == "cuda"

    torch.manual_seed(request.seed)
    unet.train()
    yield Phase(f"micro-training · {request.steps} steps · lr {request.learning_rate}")

    start = time.perf_counter()
    ema_step_sec: float | None = None
    final_loss = 0.0

    for step in range(request.steps):
        t0 = time.perf_counter()

        idx = int(torch.randint(0, n, (1,)).item())          # one image per step
        latents = data.latents[idx : idx + 1].to(device)
        embeddings = data.text_embeddings[idx : idx + 1].to(device)

        noise = torch.randn_like(latents)
        timesteps = torch.randint(0, num_timesteps, (1,), device=device).long()
        noisy = noise_scheduler.add_noise(latents, noise, timesteps)

        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            predicted = unet(noisy, timesteps, encoder_hidden_states=embeddings).sample
            # SD 1.5 predicts the epsilon (the noise). Compare in fp32 for a stable loss.
            loss = F.mse_loss(predicted.float(), noise.float())

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        final_loss = float(loss.detach().item())

        dt = time.perf_counter() - t0
        ema_step_sec = dt if ema_step_sec is None else 0.9 * ema_step_sec + 0.1 * dt
        eta = ema_step_sec * (request.steps - step - 1)
        yield Step(step=step + 1, total=request.steps, loss=final_loss, eta_sec=eta)

        if sampler and request.sample_every and (step + 1) % request.sample_every == 0:
            unet.eval()
            with torch.no_grad():
                image = sampler()
            unet.train()
            yield Sample(step=step + 1, image=image)

    seconds = time.perf_counter() - start
    # Extract only the trainable (LoRA) tensors, detached to CPU fp32. Pure torch —
    # no peft key-mangling here; the shell applies LoRA the same way before loading,
    # so these keys round-trip by name.
    state_dict = {
        name: param.detach().to("cpu", torch.float32)
        for name, param in unet.named_parameters()
        if param.requires_grad
    }
    return TrainedAdapter(
        state_dict=state_dict, final_loss=final_loss, steps=request.steps, seconds=seconds
    )
