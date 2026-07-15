"""Seed the LensGuard dataset: google/dreambooth -> captioned subjects -> GCS.

Stages:
  1. download   pull the chosen subjects from the google/dreambooth dataset
  2. caption    assign each subject a rare identifier token + class-noun caption
  3. manifest   build manifest.json (the single source of truth for the dataset)
  4. upload     push images + manifest to GCS   [requires --upload]

Stages 1-3 are local and touch no cloud. Run the script with no flag to do them
and stage everything under scripts/seed_out/ for a look. Add --upload to do stage 4
(the first real write to GCS), which reads config + gcp-key.json via app.config.

Usage:
    uv run python scripts/seed_gcs.py            # stages 1-3, local only
    uv run python scripts/seed_gcs.py --upload   # + stage 4 (live GCS write)
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download

DATASET_REPO = "google/dreambooth"
IDENTIFIER = "sks"  # the rare token subjects bind to (DreamBooth convention)
MAX_IMAGES = 6

# Chosen subjects. The baseline is text-free (clean first impression); the backpack
# is trainable, its logo a deliberate teaching-moment failure for the ledger.
SUBJECTS = {
    "duck_toy":         {"class_noun": "toy",      "baseline": True},
    "backpack":         {"class_noun": "backpack", "baseline": False},
    "teapot":           {"class_noun": "teapot",   "baseline": False},
    "colorful_sneaker": {"class_noun": "sneaker",  "baseline": False},
}

SCRIPTS = Path(__file__).parent
STAGE_DIR = SCRIPTS / "seed_out"          # local staging (gitignored)
BUCKET_PREFIX = "dataset"                  # gs://<bucket>/dataset/...


def download() -> Path:
    """Stage 1 — pull just our subjects from the dataset repo (not all ~30)."""
    print(f"[1/3] downloading {list(SUBJECTS)} from {DATASET_REPO}", flush=True)
    local = snapshot_download(
        repo_id=DATASET_REPO,
        repo_type="dataset",
        allow_patterns=[f"dataset/{s}/*" for s in SUBJECTS],
    )
    return Path(local) / "dataset"


def stage_and_caption(src_root: Path) -> dict:
    """Stages 2+3 — copy images into the staging dir, caption, build the manifest."""
    if STAGE_DIR.exists():
        shutil.rmtree(STAGE_DIR)
    (STAGE_DIR / BUCKET_PREFIX).mkdir(parents=True)

    subjects_manifest = {}
    for subject, meta in SUBJECTS.items():
        src = src_root / subject
        images = sorted(p for p in src.glob("*.jpg"))[:MAX_IMAGES]
        if not images:
            raise SystemExit(f"no images for '{subject}' under {src} — check the subject name")

        # Copy into staging under the exact bucket layout, so upload is a 1:1 mirror.
        dst = STAGE_DIR / BUCKET_PREFIX / subject / "images"
        dst.mkdir(parents=True)
        blob_paths = []
        for img in images:
            shutil.copy2(img, dst / img.name)
            blob_paths.append(f"{BUCKET_PREFIX}/{subject}/images/{img.name}")

        caption = f"a photo of {IDENTIFIER} {meta['class_noun']}"
        subjects_manifest[subject] = {
            "class_noun": meta["class_noun"],
            "caption": caption,
            "identifier_token": IDENTIFIER,
            "is_baseline": meta["baseline"],
            "image_blobs": blob_paths,   # public URLs are added at upload time
        }
        tag = "BASELINE" if meta["baseline"] else "trainable"
        print(f"[2/3] {subject:18} {len(images)} imgs  ·  \"{caption}\"  ·  {tag}", flush=True)

    manifest = {
        "identifier_token": IDENTIFIER,
        "baseline_subject": next(s for s, m in SUBJECTS.items() if m["baseline"]),
        "subjects": subjects_manifest,
    }
    manifest_path = STAGE_DIR / BUCKET_PREFIX / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"[3/3] manifest -> {manifest_path}", flush=True)
    return manifest


def upload(manifest: dict) -> None:
    """Stage 4 — mirror the staging dir to GCS, then write the manifest with URLs."""
    from app.storage.gcs import GCSClient  # imported here so stages 1-3 need no cloud

    gcs = GCSClient()
    print("[4] uploading images to GCS…", flush=True)
    for subject, entry in manifest["subjects"].items():
        urls = []
        for blob in entry["image_blobs"]:
            url = gcs.upload_file(STAGE_DIR / blob, blob, content_type="image/jpeg")
            urls.append(url)
        entry["image_urls"] = urls
        print(f"    {subject}: {len(urls)} images", flush=True)

    url = gcs.upload_bytes(
        json.dumps(manifest, indent=2).encode(), f"{BUCKET_PREFIX}/manifest.json", "application/json"
    )
    print(f"[4] manifest -> {url}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--upload", action="store_true", help="also run stage 4 (live GCS write)")
    args = ap.parse_args()

    src_root = download()
    manifest = stage_and_caption(src_root)

    if args.upload:
        upload(manifest)
        print("\nDone. Dataset is live in GCS.")
    else:
        print(f"\nStages 1-3 done. Look at the images in {STAGE_DIR / BUCKET_PREFIX}/")
        print("Re-run with --upload to push to GCS once the subjects look right.")


if __name__ == "__main__":
    main()
