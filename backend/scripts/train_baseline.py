"""Train the shipped baseline adapter (v1.0.0) offline — the imperative shell.

This is the human-run half of Box 3. It assembles the world the pure core needs,
drives `train_core`, and handles every side-effect the core refuses to touch:
reading images, encoding the caches, logging to W&B, printing the loss curve, and
serialising the adapter. One code path, run here with many steps on your machine;
the same core later runs quota-sized inside the Space's `@spaces.GPU` generator.

    uv run python scripts/train_baseline.py                 # duck_toy, 1000 steps, auto device
    uv run python scripts/train_baseline.py --steps 1500 --sample-every 250
    uv run python scripts/train_baseline.py --device mps    # force a device

Images are read from the local seed staging dir (run seed_gcs.py first if missing),
so this needs no cloud credentials for the images themselves. The trained adapter is
written under scripts/baseline_out/ for you to inspect; uploading + promoting it to
GCS is the next step, which Claude does once you paste back the loss curve.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import torch
from PIL import Image
from safetensors.torch import save_file

from app.config import settings
from app.pipeline import cache, infer, models
from app.pipeline.train import train_core
from app.pipeline.types import TrainRequest
from app.events import Phase, Sample, Step
from app.tracking import wandb_client

SCRIPTS = Path(__file__).parent
SEED_DIR = SCRIPTS / "seed_out" / "dataset"
OUT_DIR = SCRIPTS / "baseline_out"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pick_device(requested: str | None) -> str:
    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_subject(subject: str) -> tuple[list[Image.Image], str]:
    """Read a subject's images + caption from the local seed staging dir."""
    manifest = json.loads((SEED_DIR / "manifest.json").read_text())
    if subject not in manifest["subjects"]:
        raise SystemExit(f"'{subject}' not in manifest; subjects: {list(manifest['subjects'])}")
    entry = manifest["subjects"][subject]
    image_dir = SEED_DIR / subject / "images"
    paths = sorted(image_dir.glob("*.jpg"))
    if not paths:
        raise SystemExit(f"no images under {image_dir}; run scripts/seed_gcs.py first")
    images = [Image.open(p) for p in paths]
    return images, entry["caption"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default="duck_toy", help="the baseline subject to train on")
    ap.add_argument("--steps", type=int, default=1000, help="training steps (baseline uses more than the live micro-run)")
    ap.add_argument("--device", default=None, help="cuda | mps | cpu (default: auto-detect)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sample-every", type=int, default=0, help="render a preview edit every N steps (0 = off)")
    ap.add_argument("--version", default="v1.0.0", help="the model version this run produces")
    args = ap.parse_args()

    # The run's identity is minted HERE, at training time — this is the run, so this
    # is where its id is born. (It used to be invented at promotion time, which was
    # simply wrong: the run happened days earlier.) One id ties the W&B run, the
    # sidecar, the `runs` row, and the adapter together.
    run_id = str(uuid.uuid4())
    device = pick_device(args.device)
    images, caption = load_subject(args.subject)
    print(f"device={device}  subject={args.subject}  images={len(images)}  caption=\"{caption}\"")
    print(f"steps={args.steps}  rank={settings.lora_rank}  lr={settings.learning_rate}  res={settings.resolution}")

    print("loading SD 1.5 components + applying LoRA…", flush=True)
    bundle = models.load_models(settings.base_model, device)
    models.apply_lora(bundle.unet, settings.lora_rank)

    print("encoding the two caches (latents + text embeddings)…", flush=True)
    data = cache.build_training_data(bundle, images, caption, settings.resolution)

    hyperparams = {
        "subject": args.subject,
        "steps": args.steps,
        "rank": settings.lora_rank,
        "learning_rate": settings.learning_rate,
        "resolution": settings.resolution,
        "base_model": settings.base_model,
        "device": device,
    }
    run = wandb_client.start_run(
        name=f"baseline-{args.subject}-{args.version}",
        config={**hyperparams, "run_id": run_id, "model_version": args.version},
    )

    # The sampler is a zero-arg closure over the live unet + a reference image. The
    # core calls it for Sample events; it never learns what img2img is.
    reference = images[0]
    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / "samples").mkdir(exist_ok=True)

    def sampler():
        return infer.img2img(
            bundle, reference, caption,
            strength=settings.denoise_strength, seed=args.seed, resolution=settings.resolution,
        )

    request = TrainRequest(
        steps=args.steps,
        learning_rate=settings.learning_rate,
        seed=args.seed,
        device=device,
        sample_every=args.sample_every,
    )

    # Drive the pure core. Capture its return value via StopIteration — this is the
    # offline analogue of `result = yield from train_core(...)` in the Space generator.
    generator = train_core(request, data, bundle.unet, bundle.noise_scheduler, sampler)
    log_every = max(1, args.steps // 20)
    losses: list[float] = []
    result = None
    try:
        while True:
            event = next(generator)
            if isinstance(event, Phase):
                print(f"  · {event.message}", flush=True)
            elif isinstance(event, Step):
                losses.append(event.loss)
                run.log({"loss": event.loss}, step=event.step)
                if event.step % log_every == 0 or event.step == event.total:
                    print(f"  step {event.step:>4}/{event.total}  loss={event.loss:.4f}  eta={event.eta_sec:5.1f}s", flush=True)
            elif isinstance(event, Sample):
                path = OUT_DIR / "samples" / f"step_{event.step:04d}.png"
                event.image.save(path)
                run.log_image("sample", event.image, step=event.step)
                print(f"  sample → {path}", flush=True)
    except StopIteration as stop:
        result = stop.value

    # Serialise the adapter (shell I/O the core never does).
    version_dir = OUT_DIR / args.version
    version_dir.mkdir(exist_ok=True)
    adapter_path = version_dir / "adapter.safetensors"
    save_file(
        {k: v.contiguous() for k, v in result.state_dict.items()},
        str(adapter_path),
        metadata={"model_version": args.version, "base_model": settings.base_model, "subject": args.subject},
    )

    # A final verification edit — proof the trained adapter produces a coherent image.
    # NOTE: this is a smoke check, NOT evidence the fine-tune learned anything — an
    # img2img edit of the training photo looks fine even with no adapter at all.
    # scripts/probe_baseline.py is the real test. Run it before promoting.
    verify = sampler()
    verify_path = OUT_DIR / "verify.png"
    verify.save(verify_path)
    url = run.finish()

    # The sidecar: this run's own account of itself, written by the process that has
    # the numbers, so nothing has to be retyped from a terminal to reach the ledger.
    # `promote_baseline.py` reads this and takes no metric arguments at all — a value
    # a human can type is a value a human can typo, and a typo in `runs` (permanent,
    # the version history) is indistinguishable from a lie.
    sidecar = {
        "run_id": run_id,
        "model_version": args.version,
        "subject": args.subject,
        "base_model": settings.base_model,
        "hyperparams": hyperparams,
        "final_loss": result.final_loss,
        "first_loss": losses[0],
        "min_loss": min(losses),
        "duration_sec": result.seconds,
        "device": device,
        "wandb_run_url": url,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        # Binds this sidecar to THIS adapter file. Without it the two can silently
        # drift apart (a half-failed retrain) and ship adapter A with run B's metrics.
        "adapter_sha256": sha256(adapter_path),
    }
    sidecar_path = version_dir / "run.json"
    sidecar_path.write_text(json.dumps(sidecar, indent=2))

    print("\n" + "=" * 60)
    print(f"DONE  final_loss={result.final_loss:.4f}  first_loss={losses[0]:.4f}  "
          f"min_loss={min(losses):.4f}  seconds={result.seconds:.1f}")
    print(f"run_id       {run_id}")
    print(f"adapter      → {adapter_path}  ({adapter_path.stat().st_size / 1e6:.1f} MB)")
    print(f"run.json     → {sidecar_path}")
    print(f"verify image → {verify_path}")
    if url:
        print(f"W&B run      → {url}")
    print("=" * 60)
    print("\nNext: probe it, THEN promote. Neither step needs you to retype a number.")
    print(f"  uv run python scripts/probe_baseline.py --adapter {adapter_path}")
    print(f"  uv run python scripts/promote_baseline.py --run-dir {version_dir} --dry-run")


if __name__ == "__main__":
    main()
