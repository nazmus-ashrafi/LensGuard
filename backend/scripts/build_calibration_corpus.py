"""Build the calibration corpus — the evidence the gate's thresholds are derived from.

Runs OFFLINE on the owner's Mac (MPS), not on the Space: ZeroGPU quota is a couple of
minutes a day and this generates ~70 images. Same code path as production
(`pipeline/{models,infer}.py`), just a different device.

    DEVICE=mps uv run python scripts/build_calibration_corpus.py --measure
    DEVICE=mps uv run python scripts/build_calibration_corpus.py

## What it produces

~100 samples in `calibration_samples`, each scored and assigned to a frozen split:

  * the **27 existing assets**, registered BY REFERENCE — their images stay in
    `assets/` and are not copied. They are the product's ledger; this only borrows
    them as corpus rows.
  * ~**70 new images** written to `gs://…/calibration/`, from a deliberate grid.

## Why the grid looks like this

**Class balance is engineered, not hoped for.** A threshold needs both accepts and
rejects to separate; a corpus generated only from prompts that work would be nearly all
accepts and could not calibrate anything. We already know which scenes hold the
product's identity and which break it (guide 07), so half the scenes are drawn from each.

**Mode balance corrects a known skew.** The 27 existing assets are 23 edit / 4
from-scratch. From-scratch is the mode where the fine-tune is most visible, so the new
images lean that way to even the corpus out.

**Seeds vary** because geometry and texture failures are partly a roll of the dice, and a
single seed per scene would miss them.

## Two things this script refuses to do

**It will not run while a stray sample is present.** A `_`-prefixed sample_id means a test
row survived, and one fabricated data point in a 70-sample split is invisible and fatal.

**It never assigns a split later.** The split is computed here, once, and stored — a split
that can be recomputed is one that can be recomputed until the held-out numbers look good.
"""

from __future__ import annotations

import argparse
import io
import random
import sys
import time

from PIL import Image
from safetensors.torch import load as load_safetensors

from app.config import settings
from app.data import adapters, calibration, dataset
from app.evaluation import metrics
from app.pipeline import infer, models
from app.storage.gcs import GCSClient

# Scenes we have measured the model on (guide 07 §4). "hard" is not a guess: dark and
# dramatically-lit scenes sit far from the four evenly-lit training photographs, so
# identity degrades — which is exactly the negative class the derivation needs.
EASY_SCENES = [
    "on fresh snow",
    "on a sandy beach",
    "on green grass",
    "on a white marble countertop",
    "on a wooden table surrounded by flowers",
]
HARD_SCENES = [
    "in lava",
    "at night under harsh streetlights",
    "at sunset on a rocky mountaintop",
    "half submerged in dark water",
    "in a dim room lit by a single candle",
]

SCRATCH_SEEDS = [11, 22, 33, 44, 55]   # 10 scenes x 5 = 50 from-scratch
EDIT_SEEDS = [11, 22]                  # 10 scenes x 2 = 20 edit
CALIBRATION_FRACTION = 0.70
SPLIT_SEED = 20260718                  # fixed so the split is reproducible, never re-rolled


def _plan(caption: str, references: list[str]) -> list[dict]:
    """The full grid of images to generate: scene x mode x seed."""
    plan = []
    for difficulty, scenes in (("easy", EASY_SCENES), ("hard", HARD_SCENES)):
        for scene_index, scene in enumerate(scenes):
            prompt = f"{caption} {scene}"
            for seed in SCRATCH_SEEDS:
                plan.append({
                    "sample_id": f"scratch-{difficulty}{scene_index}-{seed}",
                    "mode": "scratch", "difficulty": difficulty,
                    "prompt": prompt, "seed": seed, "reference_blob": None,
                })
            for seed in EDIT_SEEDS:
                # Cycle the reference photos so no single angle dominates the edit half.
                reference = references[(scene_index + seed) % len(references)]
                plan.append({
                    "sample_id": f"edit-{difficulty}{scene_index}-{seed}",
                    "mode": "edit", "difficulty": difficulty,
                    "prompt": prompt, "seed": seed, "reference_blob": reference,
                })
    return plan


def _assign_splits(items: list[dict]) -> dict[str, str]:
    """Stratified 70/30, fixed seed, computed once.

    Stratified by (mode, difficulty) so the held-out set cannot come out accidentally
    all-easy — a held-out split with no failures in it would validate nothing.
    """
    splits: dict[str, str] = {}
    rng = random.Random(SPLIT_SEED)
    strata: dict[tuple, list[str]] = {}
    for item in items:
        strata.setdefault((item["mode"], item["difficulty"]), []).append(item["sample_id"])
    for key in sorted(strata):
        ids = sorted(strata[key])
        rng.shuffle(ids)
        cut = round(len(ids) * CALIBRATION_FRACTION)
        for i, sample_id in enumerate(ids):
            splits[sample_id] = "CALIBRATION" if i < cut else "HELDOUT"
    return splits


def _guard_no_stray_rows() -> None:
    """Refuse to build on top of a test row.

    Checks the samples table directly, not the labelled join: an UNLABELLED stray is still
    a stray. It would inflate `n` on the calibration page even if it never reached a
    threshold, and one fabricated row in a 70-sample split is invisible.
    """
    stray = calibration.stray_sample_ids()
    if stray:
        sys.exit(
            f"REFUSING TO RUN: {len(stray)} test row(s) still present ({stray}). "
            f"Delete them first — a fabricated sample in the corpus is invisible and "
            f"would corrupt the derivation."
        )
    existing = calibration.corpus_summary()
    if existing:
        print(f"corpus already has rows: {existing}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the calibration corpus (offline).")
    ap.add_argument("--measure", action="store_true",
                    help="time 5 generations and report the real rate; writes NOTHING "
                         "(no GCS upload, no rows, existing assets not registered)")
    ap.add_argument("--limit", type=int, default=None, help="cap NEW images generated")
    ap.add_argument("--skip-existing", action="store_true",
                    help="do not register the existing assets as corpus rows")
    args = ap.parse_args()

    _guard_no_stray_rows()

    manifest = dataset.get_manifest()
    subject = manifest["subjects"][manifest["baseline_subject"]]
    caption, references = subject["caption"], subject["image_blobs"]
    gcs = GCSClient()

    # The DINO anchor: one canonical photograph of what the product looks like. Used for
    # EVERY sample including from-scratch — "is this still our duck?" is answerable
    # however the image was made, which is why DINO can gate both modes.
    subject_reference = Image.open(io.BytesIO(gcs.download_bytes(references[0]))).convert("RGB")

    plan = _plan(caption, references)
    splits = _assign_splits(plan)

    # Re-runs must not double-insert: register_sample appends unconditionally, and a
    # duplicated row would not look like an error — it would silently double-weight that
    # sample in the derivation. The split is read from the FIRST registration, never
    # recomputed, so skipping is also what keeps a frozen split frozen.
    already = calibration.registered_sample_ids()
    if already:
        print(f"already registered: {len(already)} sample(s) — they will be skipped")

    print(f"device={settings.device}  planned={len(plan)} new  "
          f"(calibration={sum(v == 'CALIBRATION' for v in splits.values())}, "
          f"heldout={sum(v == 'HELDOUT' for v in splits.values())})")

    bundle = models.load_models(settings.base_model, settings.device)
    models.apply_lora(bundle.unet, settings.lora_rank)
    version, adapter_bytes = adapters.get_active_adapter()
    models.load_adapter_weights(bundle.unet, load_safetensors(adapter_bytes))
    bundle.unet.enable_adapters()
    print(f"adapter loaded: {version}")

    # --- the existing assets, registered by reference (their images are NOT copied) ---
    # Skipped under --measure: that flag promises to write nothing, and registration is a
    # write. (It did not, once — the flag only gated the generated half, so a "measure" run
    # silently inserted 27 rows.)
    if not args.skip_existing and not args.measure:
        from app.data import assets as assets_data

        existing = assets_data.list_assets(limit=500)
        existing_splits = _assign_splits([
            {"sample_id": r["asset_id"], "mode": "existing", "difficulty": "mixed"}
            for r in existing
        ])
        todo_existing = [r for r in existing if r["asset_id"] not in already]
        for row in todo_existing:
            image = Image.open(io.BytesIO(
                gcs.download_bytes(gcs.blob_path_from_uri(row["image_uri"]))
            )).convert("RGB")
            scores = metrics.score_all(image, row["prompt"] or "", subject_reference)
            calibration.register_sample(
                sample_id=row["asset_id"], split=existing_splits[row["asset_id"]],
                source="EXISTING_ASSET", mode="existing", prompt=row["prompt"] or "",
                image_uri=row["image_uri"], model_version=row["model_version"],
                clip_score=scores["clip"], dino_score=scores["dino"],
                lpips_score=scores["lpips"],
            )
        print(f"registered {len(todo_existing)} existing assets by reference "
              f"({len(existing) - len(todo_existing)} already present)")

    # --- generate the new grid ---
    # --measure deliberately keeps already-registered items in view: it is timing the
    # generation, not building anything, so skipping them would measure the wrong work.
    remaining = plan if args.measure else [p for p in plan if p["sample_id"] not in already]
    todo = remaining[: args.limit] if args.limit else (remaining[:5] if args.measure else remaining)
    started = time.perf_counter()
    for i, item in enumerate(todo, 1):
        t0 = time.perf_counter()
        source = None
        if item["mode"] == "edit":
            source = Image.open(
                io.BytesIO(gcs.download_bytes(item["reference_blob"]))
            ).convert("RGB")
            image = infer.img2img(
                bundle, source, item["prompt"], strength=settings.denoise_strength,
                steps=settings.generate_steps, guidance_scale=settings.guidance_scale,
                seed=item["seed"], resolution=settings.resolution,
            )
        else:
            image = infer.txt2img(
                bundle, item["prompt"], steps=settings.generate_steps,
                guidance_scale=settings.guidance_scale, seed=item["seed"],
                resolution=settings.resolution,
            )
        gen = time.perf_counter() - t0

        scores = metrics.score_all(image, item["prompt"], subject_reference, source_image=source)
        elapsed = time.perf_counter() - t0
        rate = (time.perf_counter() - started) / i
        print(f"  [{i}/{len(todo)}] {item['sample_id']:28} gen={gen:5.1f}s "
              f"total={elapsed:5.1f}s  avg={rate:5.1f}s/img")

        if args.measure:
            continue

        buf = io.BytesIO()
        image.save(buf, format="PNG")
        uri = gcs.upload_bytes(buf.getvalue(), f"calibration/{item['sample_id']}.png", "image/png")
        calibration.register_sample(
            sample_id=item["sample_id"], split=splits[item["sample_id"]], source="GENERATED",
            mode=item["mode"], prompt=item["prompt"], image_uri=uri, model_version=version,
            seed=item["seed"], reference_blob=item["reference_blob"],
            clip_score=scores["clip"], dino_score=scores["dino"], lpips_score=scores["lpips"],
        )

    metrics.release()
    total = time.perf_counter() - started
    print(f"\n{len(todo)} images in {total:.0f}s ({total / max(1, len(todo)):.1f}s each)")
    if args.measure:
        print(f"MEASURED. Full run of {len(plan)} would take "
              f"~{total / max(1, len(todo)) * len(plan) / 60:.0f} min. Nothing was written.")
    else:
        print("corpus summary:", calibration.corpus_summary())


if __name__ == "__main__":
    main()
