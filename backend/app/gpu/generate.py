"""The generate GPU function — the imperative shell around img2img.

One `@spaces.GPU` call produces **two** images (architecture §4.3):

  - the **asset**: the reference photo edited toward the prompt, with the promoted
    adapter applied. This is what the product made, so it is uploaded and recorded.
  - the **comparison**: the same prompt and seed with the adapter **switched off**.
    Base SD 1.5's attempt. It is a *demonstration*, not a product asset — never
    uploaded, never written to `assets`, never scored.

Why the comparison exists: a lone `DINO 0.89 — PASS` is a score without a scale, and
the fast path otherwise never shows that fine-tuning did anything. Two images make the
claim legible in one glance (PRD §5.2).

**Both in one borrow, never two calls.** Two calls means two queue waits and two
allocations to save ~0.4s of compute — the wrong trade against a quota measured in
seconds. Toggling the adapter is nearly free; re-borrowing a GPU is not.

## What is inside the borrow, and why (measured, not assumed)

ZeroGPU bills the **wall-clock duration of the call**, not GPU utilisation. So every
line here spends the visitor's daily ration. Measured, steady state:

    generation  ~0.4s   |   GCS upload  ~0.6s   |   BigQuery insert  ~1.0s

So the I/O really is ~80% of the borrow — `architecture.md` §3's "these are I/O, not
GPU" is wrong that it is *free*. It is, however, **affordable**: a visitor has ~120s
per day and will generate a handful of times, so this costs a few percent of their
ration. Splitting the I/O into a chained event would buy ~1.6s per call and cost real
complexity (two round-trips for the frontend, state passed between events). Not earned.
**If generation ever becomes frequent, this is the first thing to revisit.**

The model is loaded at **import**, not per call, for the same reason: reading ~4GB of
weights inside the borrow would spend the visitor's quota on a file read.
"""

from __future__ import annotations

import io
import logging
import uuid

import spaces
from safetensors.torch import load as load_safetensors

from app.config import settings
from app.data import adapters, assets
from app.data.session import normalize_session_id
from app.pipeline import infer, models
from app.storage.gcs import GCSClient

log = logging.getLogger(__name__)

# Loaded at import — outside any GPU call (architecture §2.1). ZeroGPU's CUDA emulation
# permits this; the real device attaches inside the borrow. LoRA is applied here too,
# so the parameter structure exists once; only the promoted *weights* are copied in
# per version, below.
_BUNDLE = models.load_models(settings.base_model, settings.device)
models.apply_lora(_BUNDLE.unet, settings.lora_rank)

# Build the img2img pipeline at import so the borrow never pays for assembling it.
infer._pipeline(_BUNDLE, lcm=False)

PRODUCT_ADAPTER = "default"  # the name unet.add_adapter() gives our LoRA

EDIT_MODE = "Edit the reference photo"
SCRATCH_MODE = "Generate from scratch"
MODES = [EDIT_MODE, SCRATCH_MODE]

_loaded_version: str | None = None


def _ensure_adapter() -> str:
    """Make the promoted adapter's weights live on the U-Net. Returns its version.

    Reloads only when the promoted version actually changes, so a steady state costs
    nothing. `adapters.get_active_adapter()` resolves the registry pointer — a promotion
    takes effect here, without a redeploy.
    """
    global _loaded_version
    version, blob = adapters.get_active_adapter()
    if version != _loaded_version:
        log.info("loading adapter weights for %s", version)
        models.load_adapter_weights(_BUNDLE.unet, load_safetensors(blob))
        _loaded_version = version
    return version


@spaces.GPU(duration=settings.gpu_generate_duration_sec)
def generate(prompt: str, reference_image, mode: str = EDIT_MODE,
             owner_session_id: str | None = None, seed: int = 0):
    """Make an asset, and show what the un-fine-tuned model does with the same prompt.

    Returns (asset_image, comparison_image, model_version, asset_id).

    Two modes, because they answer different questions and one cannot do the other's job:

      EDIT_MODE    — img2img from the reference. Keeps the real product's pose and
                     framing; the scene follows the prompt only as far as strength allows.
      SCRATCH_MODE — txt2img from pure noise. No reference to anchor it, so the prompt
                     genuinely places the product — and the fine-tune is unmistakable,
                     because the base model has nothing to copy from and produces some
                     other object entirely.

    Wired DIRECTLY to its Gradio event — no wrapper between the decorator and the
    endpoint, or ZeroGPU's startup scan will not find it (a real Box-1 failure).
    """
    session_id = normalize_session_id(owner_session_id)
    version = _ensure_adapter()

    # Both images run the SAME sampler and seed; only the product adapter differs.
    # Letting the asset use one sampler and the comparison another would confound "what
    # fine-tuning did" with "what a different sampler did" — a rigged comparison.
    def _render():
        if mode == SCRATCH_MODE:
            return infer.txt2img(
                _BUNDLE, prompt,
                steps=settings.generate_steps, guidance_scale=settings.guidance_scale,
                seed=seed, resolution=settings.resolution,
            )
        return infer.img2img(
            _BUNDLE, reference_image, prompt,
            strength=settings.denoise_strength,
            steps=settings.generate_steps, guidance_scale=settings.guidance_scale,
            seed=seed, resolution=settings.resolution,
        )

    # 1. The asset: the promoted adapter's work. This is what LensGuard claims to make.
    _BUNDLE.unet.enable_adapters()
    asset_image = _render()

    # 2. The comparison: the product LoRA switched off, everything else identical, so
    #    any visible difference is the fine-tune and nothing else. try/finally because
    #    leaving the adapter off would silently serve base-model output *as the product*.
    try:
        _BUNDLE.unet.disable_adapters()
        comparison_image = _render()
    finally:
        _BUNDLE.unet.enable_adapters()

    # 3. Persist the asset only. The comparison is a demonstration artifact: uploading
    #    or scoring it would put the product's name on an image it never claimed to make.
    asset_id = str(uuid.uuid4())
    buffer = io.BytesIO()
    asset_image.save(buffer, format="PNG")
    image_uri = _upload_asset(asset_id, buffer.getvalue())

    # Scores stay None — the gate is Box 5. NULL means "not measured"; a 0.0 would be a
    # claim that the image is terrible. Absent is not the same as bad.
    #
    # The same rule decides the next two: generating from scratch has no reference and no
    # denoise strength, so both are NULL. Recording 0.75 there would describe an edit that
    # never happened, in the table that is the record of what we made.
    edited = mode != SCRATCH_MODE
    assets.write_asset(
        asset_id=asset_id,
        owner_session_id=session_id,
        model_version=version,
        prompt=prompt,
        reference_image=(getattr(reference_image, "filename", "") or "") if edited else None,
        denoise_strength=settings.denoise_strength if edited else None,
        image_uri=image_uri,
    )
    return asset_image, comparison_image, version, asset_id


def _upload_asset(asset_id: str, png: bytes) -> str:
    blob = f"assets/{asset_id}.png"
    GCSClient().upload_bytes(png, blob, "image/png")
    return f"gs://{settings.gcs_bucket}/{blob}"
