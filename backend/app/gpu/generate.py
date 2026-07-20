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

## What is inside the borrow, and why

The borrow renders **two** images — the asset (adapter on) and the base comparison (adapter
off) — at `settings.generate_steps` DDIM steps each (LCM was dropped: guidance needs the full
schedule), then uploads the asset and writes one BigQuery row. The `@spaces.GPU` reservation is
**dynamic** (`get_generate_duration` below), sized to that work rather than a fixed cap, so a
visitor's small daily quota (~120s anonymous) is not spent on an over-reservation and the call
keeps better queue priority.

Whether ZeroGPU bills the *reserved* duration or the *actual* wall-clock is **measured, not
assumed**: `generate()` logs estimated-vs-actual seconds, and the config constants
(`gpu_generate_base_sec`, `gpu_generate_sec_per_step`) are tightened against that log.

The model is loaded at **import**, not per call: reading ~4GB of weights inside the borrow would
spend the visitor's quota on a file read.
"""

from __future__ import annotations

import io
import logging
import math
import time
import uuid

import spaces
from safetensors.torch import load as load_safetensors

from PIL import Image

from app.config import settings
from app.data import adapters, assets, dataset
from app.data.session import normalize_session_id
from app.evaluation import metrics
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

# The DINO anchor: one canonical photograph of what the product actually looks like, so
# "is this still our duck?" can be asked of every generation including from-scratch ones.
# Fetched at import for the same reason the weights are — a borrow's seconds are the
# visitor's quota, and they should not be spent re-downloading a fixed 100KB file.
_MANIFEST = dataset.get_manifest()
_SUBJECT_REFERENCE = Image.open(
    io.BytesIO(GCSClient().download_bytes(
        _MANIFEST["subjects"][_MANIFEST["baseline_subject"]]["image_blobs"][0]
    ))
).convert("RGB")

# Same reasoning as the weights above: warmed here so no borrow pays to load them.
metrics.warm()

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


def get_generate_duration(
    prompt: str = "", reference_image=None, mode: str = EDIT_MODE,
    owner_session_id: str | None = None, seed: int = 0,
) -> int:
    """The dynamic `@spaces.GPU` reservation, in seconds.

    Same signature as `generate` (ZeroGPU calls it with the same args to size the borrow). One
    call renders TWO images, each `generate_steps` steps, so the estimate scales with `2 * steps`.
    Clamped to `gpu_generate_duration_sec` as a ceiling.

    ⚠️ What we return is NOT what gets scheduled. `spaces/zero/client.py` scales a non-'xlarge'
    request by `duration_factor` (1.5 here), so the visitor is charged ~1.5x this number. Asking
    for 60 is what produced the long-unexplained "90s requested" in the quota error.

    Deliberately conservative — undershooting is the one dangerous direction, because ZeroGPU
    kills a call that outlives its reservation. The measured worst case is ~4.3s (config.py has
    the breakdown); the printed estimated-vs-actual line in `generate` is what we calibrate on.
    """
    estimate = (
        settings.gpu_generate_base_sec
        + 2 * settings.generate_steps * settings.gpu_generate_sec_per_step
        # Box 5 added scoring to the borrow. Reserving for render alone would let the call
        # outlive its reservation, and ZeroGPU kills a call that does.
        + settings.gpu_score_sec
    )
    return min(settings.gpu_generate_duration_sec, math.ceil(estimate))


@spaces.GPU(duration=get_generate_duration)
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
    t_start = time.perf_counter()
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
    t_render = time.perf_counter()

    # 3. Measure the asset. Still inside the borrow: the eval models are tiny (~0.09GB,
    #    ~0.2s) and the alternative is a second GPU trip, which costs a queue wait and an
    #    allocation to save almost nothing.
    #
    #    CLIP and DINO only. LPIPS needs torchvision, which is NOT installed on the Space
    #    (see metrics.py) — and it is not gated anyway, so the choice is between adding a
    #    heavy dependency for a number that decides nothing, or leaving it NULL here and
    #    measuring it offline where torchvision exists. NULL means "not measured".
    scores = {
        "clip": metrics.clip_score(asset_image, prompt),
        "dino": metrics.dino_score(asset_image, _SUBJECT_REFERENCE),
    }
    t_score = time.perf_counter()

    # 4. Persist the asset only. The comparison is a demonstration artifact: uploading
    #    or scoring it would put the product's name on an image it never claimed to make.
    asset_id = str(uuid.uuid4())
    buffer = io.BytesIO()
    asset_image.save(buffer, format="PNG")
    image_uri = _upload_asset(asset_id, buffer.getvalue())

    # 🔴 `gate_passed` stays NULL, deliberately, and this is the product decision of Box 5.
    #
    # The thresholds are derived and real, but the gate FAILED its held-out validation
    # (Youden's J = -0.052 — see config.py), so no verdict is claimed. NULL here means
    # "nobody decided", which is the truth. Writing False would record a rejection we
    # cannot defend; writing True would record a pass that means nothing. The scores are
    # measured and shown; the judgement is withheld until a derivation validates.
    #
    # The same "absent is not zero" rule decides the next two: generating from scratch has
    # no reference and no denoise strength, so both are NULL. Recording 0.75 there would
    # describe an edit that never happened, in the table that is the record of what we made.
    edited = mode != SCRATCH_MODE
    assets.write_asset(
        asset_id=asset_id,
        owner_session_id=session_id,
        model_version=version,
        prompt=prompt,
        reference_image=(getattr(reference_image, "filename", "") or "") if edited else None,
        denoise_strength=settings.denoise_strength if edited else None,
        image_uri=image_uri,
        clip_score=scores["clip"],
        dino_score=scores["dino"],
        # gate_passed is left at its default of None. Not passed at all, rather than
        # passed as None behind a flag — so that enforcing the gate later requires writing
        # the decision here on purpose, not flipping a boolean somewhere else.
    )

    # Calibration signal for the dynamic reservation: is `duration` safely above real work?
    # Also answers whether ZeroGPU bills the reservation or the actual — watch quota vs. these.
    #
    # print(), not log.info(): this is a one-shot calibration probe whose whole value is being
    # readable in the Space's container log, and Gradio reconfigures logging at demo.launch()
    # — after our basicConfig runs. stdout is captured unconditionally, so the measurement
    # cannot be swallowed. The surrounding app logs normally.
    t_io = time.perf_counter()
    print(
        f"generate timing: render={t_render - t_start:.1f}s "
        f"score={t_score - t_render:.1f}s io={t_io - t_score:.1f}s "
        f"total={t_io - t_start:.1f}s "
        f"(reserved={get_generate_duration(prompt, reference_image, mode, owner_session_id, seed)}s, "
        f"mode={mode})",
        flush=True,
    )
    return asset_image, comparison_image, version, asset_id, scores


def _upload_asset(asset_id: str, png: bytes) -> str:
    blob = f"assets/{asset_id}.png"
    GCSClient().upload_bytes(png, blob, "image/png")
    return f"gs://{settings.gcs_bucket}/{blob}"
