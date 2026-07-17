"""img2img inference core — the shared editing engine.

Takes a reference photo, adds noise partway (strength 0.5), and denoises with the
trained U-Net, so the output is an *edit* of the real product rather than a
generation from scratch (architecture §2, PRD §4.5). Built from the same `Models`
bundle the trainer uses, so it exercises the actual LoRA weights.

Scope (Box 3): a standard multi-step scheduler, for a clean quality view of the
baseline. The 8-step **LCM** fast path — the quota optimisation for the live Space —
is deferred to the app box; it belongs with the `@spaces.GPU` wiring, not here.

This runs device-agnostically. The `gpu/generate.py` endpoint will later wrap it in
`@spaces.GPU`; the `train_baseline.py` script uses it now to produce sample previews
and the final verification edit.
"""

from __future__ import annotations

import torch
from diffusers import DDIMScheduler, StableDiffusionImg2ImgPipeline, StableDiffusionPipeline

from app.pipeline.models import Models


def _pipeline(models: Models) -> StableDiffusionImg2ImgPipeline:
    """Assemble an img2img pipeline over the (possibly LoRA'd) components. No safety
    checker: the dataset is our own product photos, and it would only add a download."""
    scheduler = DDIMScheduler.from_config(models.noise_scheduler.config)
    pipe = StableDiffusionImg2ImgPipeline(
        vae=models.vae,
        text_encoder=models.text_encoder,
        tokenizer=models.tokenizer,
        unet=models.unet,
        scheduler=scheduler,
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False,
    )
    pipe.set_progress_bar_config(disable=True)
    # Attention slicing trades a little speed for much lower peak memory — cheap
    # insurance against MPS blowing up the self-attention buffer on the offline run.
    pipe.enable_attention_slicing()
    return pipe


def txt2img(
    models: Models,
    prompt: str,
    steps: int = 30,
    guidance_scale: float = 7.5,
    seed: int = 0,
    resolution: int = 512,
):
    """Generate from pure noise. Returns a PIL image. Deterministic given `seed`.

    Not the product flow (that is img2img) — this is the **diagnostic**. Starting
    from noise gives the model nowhere to hide: whatever subject appears came from
    the weights, not from a reference photo we handed it. That makes it the honest
    test of whether a LoRA actually bound an identity to its token.
    """
    scheduler = DDIMScheduler.from_config(models.noise_scheduler.config)
    pipe = StableDiffusionPipeline(
        vae=models.vae,
        text_encoder=models.text_encoder,
        tokenizer=models.tokenizer,
        unet=models.unet,
        scheduler=scheduler,
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False,
    )
    pipe.set_progress_bar_config(disable=True)
    pipe.enable_attention_slicing()
    generator = torch.Generator(device="cpu").manual_seed(seed)
    result = pipe(
        prompt=prompt,
        height=resolution,
        width=resolution,
        num_inference_steps=steps,
        guidance_scale=guidance_scale,
        generator=generator,
    )
    return result.images[0]


def img2img(
    models: Models,
    image,
    prompt: str,
    strength: float,
    steps: int = 30,
    guidance_scale: float = 7.5,
    seed: int = 0,
    resolution: int = 512,
):
    """Edit `image` toward `prompt`. Returns a PIL image. Deterministic given `seed`.

    The reference is resized to a `resolution` square first — the same size training
    used. Skipping this feeds the U-Net the photo's native resolution (~1024²), whose
    self-attention matrix is enormous (the '39 GiB buffer' failure)."""
    reference = image.convert("RGB").resize((resolution, resolution))
    generator = torch.Generator(device="cpu").manual_seed(seed)
    result = _pipeline(models)(
        prompt=prompt,
        image=reference,
        strength=strength,
        num_inference_steps=steps,
        guidance_scale=guidance_scale,
        generator=generator,
    )
    return result.images[0]
