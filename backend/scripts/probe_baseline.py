"""The probe: did the fine-tune actually bind the subject's identity?

⚠️ Run this BEFORE promoting an adapter. It is the honest verification, and it
exists because the *dishonest* one nearly shipped: our first check edited the
training photo with img2img at strength 0.5, which reconstructs the subject
regardless of what the LoRA learned. The base model passes that test identically —
so it verifies nothing.

This probe uses **txt2img from pure noise**: no reference image, nowhere to hide.
Whatever subject appears came out of the weights. It renders the same prompt with
the same seed twice — once with the base model, once with the adapter — and puts
them side by side.

    base SD 1.5   →  "a photo of sks toy"  →  some generic toy
    + our adapter →  "a photo of sks toy"  →  *our* duck, if training worked

If the two images are indistinguishable, the fine-tune did nothing and the adapter
is not worth promoting. Read the images, not a number.

This is also the seed of a product feature: the fast path's base-vs-adapter
demonstration (PRD §5.2) is this same comparison with a UI.

    uv run python scripts/probe_baseline.py
    uv run python scripts/probe_baseline.py --steps 40 --seed 7
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from safetensors.torch import load_file

from app.config import settings
from app.pipeline import infer, models

SCRIPTS = Path(__file__).parent
SEED_DIR = SCRIPTS / "seed_out" / "dataset"
OUT_DIR = SCRIPTS / "baseline_out" / "probe"
ADAPTER = SCRIPTS / "baseline_out" / "v1.0.0" / "adapter.safetensors"


def pick_device(requested: str | None) -> str:
    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def side_by_side(images: list[Image.Image], labels: list[str]) -> Image.Image:
    """One canvas, labelled, so the comparison is impossible to misread."""
    w, h = images[0].size
    pad = 26
    canvas = Image.new("RGB", (w * len(images), h + pad), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (image, label) in enumerate(zip(images, labels)):
        canvas.paste(image, (i * w, pad))
        draw.text((i * w + 8, 8), label, fill="black")
    return canvas


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default="duck_toy")
    ap.add_argument("--steps", type=int, default=30, help="denoising steps (diagnostic, so not LCM)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--adapter", default=str(ADAPTER))
    args = ap.parse_args()

    adapter_path = Path(args.adapter)
    if not adapter_path.exists():
        raise SystemExit(f"no adapter at {adapter_path} — run scripts/train_baseline.py first")

    manifest = json.loads((SEED_DIR / "manifest.json").read_text())
    caption = manifest["subjects"][args.subject]["caption"]
    # Two prompts: the training caption tests identity; the unseen scene tests whether
    # that identity survives a context the model never trained on (i.e. did it overfit
    # the photographs instead of learning the object?).
    prompts = [caption, f"{caption} on a rocky mountain ridge at sunrise"]

    device = pick_device(args.device)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"device={device}  subject={args.subject}  seed={args.seed}  steps={args.steps}")
    print(f"adapter={adapter_path}\n")

    print("loading base SD 1.5…", flush=True)
    bundle = models.load_models(settings.base_model, device)

    # BASE first, while the U-Net is still un-adapted. Same seed as the adapter run,
    # so any difference between the two images is the adapter and nothing else.
    base_images = []
    for i, prompt in enumerate(prompts):
        print(f"  [base]    \"{prompt}\"", flush=True)
        base_images.append(infer.txt2img(bundle, prompt, steps=args.steps, seed=args.seed,
                                         resolution=settings.resolution))

    print("\napplying LoRA + loading the trained adapter…", flush=True)
    models.apply_lora(bundle.unet, settings.lora_rank)
    models.load_adapter_weights(bundle.unet, load_file(str(adapter_path)))

    adapter_images = []
    for i, prompt in enumerate(prompts):
        print(f"  [adapter] \"{prompt}\"", flush=True)
        adapter_images.append(infer.txt2img(bundle, prompt, steps=args.steps, seed=args.seed,
                                            resolution=settings.resolution))

    print()
    for i, prompt in enumerate(prompts):
        compare = side_by_side(
            [base_images[i], adapter_images[i]],
            ["BASE SD 1.5 (no fine-tuning)", f"+ ADAPTER v1.0.0 ({args.subject})"],
        )
        path = OUT_DIR / f"compare_{i}.png"
        compare.save(path)
        print(f"  \"{prompt}\"\n     -> {path}")

    print("\n" + "=" * 66)
    print("Look at the images. The question is not 'is it pretty' — it is:")
    print("  1. Does the ADAPTER image show the SPECIFIC subject from the dataset,")
    print("     where the BASE image shows a generic one?")
    print("  2. Does that identity survive the unseen scene (image 2)?")
    print("If the two halves look the same, the fine-tune did nothing and v1.0.0")
    print("is not worth promoting — we retrain with stronger knobs instead.")
    print("=" * 66)


if __name__ == "__main__":
    main()
