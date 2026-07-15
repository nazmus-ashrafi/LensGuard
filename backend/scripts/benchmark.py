"""ZeroGPU benchmark spike for the LensGuard pipeline.

A throwaway script whose only output is knowledge. After the ZeroGPU pivot
(PRD 1.2.1) the questions are ZeroGPU *behaviours*, not CPU affordability:

  1. Seconds per training step -> how many steps fit one GPU call + the daily quota?
  2. GPU allocation overhead (cold vs warm @spaces.GPU call).
  3. LCM-LoRA generation latency at 4 / 8 steps.
  4. Peak VRAM during training and inference (headroom on the 48GB card).

It measures the pipeline we intend to *ship* -- real gradients, real LoRA adapters,
real img2img -- because a synthetic benchmark would describe a program we don't run.
On CUDA, timings are wrapped in torch.cuda.synchronize(): CUDA is async, so an
un-synced perf_counter would report fiction.

Results stream to disk after every measurement, so a crash costs one row, not the
run. Generated images are saved -- a timing table cannot tell you if 4-step output
is garbage; that judgment is made with eyes.

This script runs standalone (local MPS/CPU, for debugging). To profile the actual
ZeroGPU hardware it is driven by scripts/app_zerogpu.py, which wraps the GPU work
in @spaces.GPU and also verifies the FastAPI-mount pattern (architecture 1.1).

Usage:
    uv run scripts/benchmark.py                 # auto-detect device
    uv run scripts/benchmark.py --device mps    # local debugging on Apple Silicon
    uv run scripts/benchmark.py --quick         # tiny sweep, for debugging the script
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import resource
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import psutil
import torch
import torch.nn.functional as F
from diffusers import (
    AutoencoderKL,
    DDPMScheduler,
    LCMScheduler,
    StableDiffusionImg2ImgPipeline,
    UNet2DConditionModel,
)
from huggingface_hub import snapshot_download
from peft import LoraConfig
from PIL import Image
from transformers import CLIPTextModel, CLIPTokenizer

# --- What we are comparing ----------------------------------------------------

BASE_MODELS = [
    "sd-legacy/stable-diffusion-v1-5",    # PRIMARY: full SD 1.5 (runwayml/ was withdrawn)
    "segmind/tiny-sd",                    # CPU degraded-mode fallback only; measured for comparison
]
LCM_LORA = "latent-consistency/lcm-lora-sdv1-5"

# The gate. Small next to the diffusion U-Net -- but that is a claim we are here to test.
CLIP_MODEL = "openai/clip-vit-base-patch32"
DINO_MODEL = "facebook/dinov2-small"

# google/dreambooth (CC BY 4.0) -- the dataset from the DreamBooth paper.
DATASET_REPO = "google/dreambooth"
SUBJECT = "backpack"
IDENTIFIER = "sks"

PROMPT = f"a photo of {IDENTIFIER} {SUBJECT} on a rocky mountain ridge at sunrise"
DENOISE_STRENGTH = 0.5
LORA_RANK = 4

# The cross-attention projections. This is where the prompt steers the image, and
# therefore the highest-leverage place to adapt.
LORA_TARGETS = ["to_k", "to_q", "to_v", "to_out.0"]

OUT_DIR = Path(__file__).parent / "benchmark_out"


# --- Measurement plumbing -----------------------------------------------------


def rss_gb() -> float:
    """Current resident memory of this process, in GB. Falls when we release a model."""
    return psutil.Process().memory_info().rss / 1024**3


def peak_rss_gb() -> float:
    """High-water mark of resident memory since process start, in GB.

    This is the number that gets us OOM-killed: the Space has 16GB, and it is the
    *peak* that matters, not the average. Cross it and the kernel kills the process
    with no traceback and the app is simply down.

    ru_maxrss is kilobytes on Linux and bytes on macOS. Yes, really.
    """
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = 1024**3 if sys.platform == "darwin" else 1024**2
    return peak / divisor


def to_tensor(img: Image.Image, size: int) -> torch.Tensor:
    """PIL image -> CHW tensor in [-1, 1], which is what the VAE and LPIPS expect."""
    arr = torch.from_numpy(np.array(img.resize((size, size)))).float()
    return (arr / 127.5 - 1.0).permute(2, 0, 1)


def reset_vram() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def peak_vram_gb() -> float | None:
    """Peak VRAM since the last reset, in GB. None off CUDA.

    On a 48GB ZeroGPU this is not a survival constraint the way RSS was on the CPU,
    but it tells us how much headroom we have and whether bf16 buys anything.
    """
    if not torch.cuda.is_available():
        return None
    return round(torch.cuda.max_memory_allocated() / 1024**3, 2)


def gpu_sync() -> None:
    """Block until queued CUDA work finishes. Without this, GPU timings are fiction:
    CUDA calls are async, so perf_counter would stop before the kernel actually ran."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def load_fp32(cls, model_id: str, **kwargs):
    """Load a component, pinned to float32.

    Checkpoints ship in whatever precision their author chose: segmind/tiny-sd stores
    fp16 weights, sd-legacy stores fp32. Load them as-is and you get a text encoder
    emitting fp16 embeddings into an fp32 U-Net, which explodes inside cross-attention
    with 'expected m1 and m2 to have the same dtype'.

    So: pin everything to fp32 on load, and let torch.autocast decide precision
    explicitly. Precision becomes something we control and measure, not something the
    checkpoint decides for us.
    """
    return cls.from_pretrained(model_id, torch_dtype=torch.float32, **kwargs)


def prefetch(model_ids: list[str]) -> None:
    """Download weights before timing anything.

    Otherwise 'load time' is really 'download time' and we'd be benchmarking the
    network. What we want is the cold-start cost from local disk, which is what a
    waking Space actually pays.
    """
    print("\n=== prefetching weights (not timed) ===", flush=True)
    for model_id in model_ids:
        s, _ = timed(snapshot_download, model_id)
        print(f"  {model_id}: {s:.0f}s", flush=True)


@dataclass
class Results:
    """Appends to disk after every measurement, so a crash costs one row, not the run."""

    path: Path
    env: dict = field(default_factory=dict)
    records: list[dict] = field(default_factory=list)

    def add(self, kind: str, **fields) -> None:
        record = {"kind": kind, **fields}
        self.records.append(record)
        self.path.write_text(json.dumps({"env": self.env, "records": self.records}, indent=2))
        detail = "  ".join(f"{k}={v}" for k, v in fields.items())
        print(f"  [{kind}] {detail}", flush=True)


def timed(fn, *args, **kwargs) -> tuple[float, object]:
    """Wall-clock seconds. Wall-clock, not CPU time -- it's what the user waits."""
    start = time.perf_counter()
    out = fn(*args, **kwargs)
    return time.perf_counter() - start, out


def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# --- Step 0: what are we even running on? -------------------------------------


def probe_environment(device: str) -> dict:
    """A results file that doesn't say what produced it is worthless."""
    if device == "cpu":
        # If torch grabs more threads than we have cores it thrashes and every
        # number below is wrong. Pin it to the cores we actually have.
        torch.set_num_threads(psutil.cpu_count(logical=True) or 2)

    env = {
        "device": device,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": psutil.cpu_count(logical=True),
        "torch_threads": torch.get_num_threads(),
        "total_ram_gb": round(psutil.virtual_memory().total / 1024**3, 1),
        "cuda_device": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "total_vram_gb": (
            round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1)
            if device == "cuda"
            else None
        ),
    }
    print("\n=== environment ===", flush=True)
    for k, v in env.items():
        print(f"  {k}: {v}", flush=True)
    return env


# --- Step 1: real images to measure against -----------------------------------


def fetch_images(n: int) -> list[Image.Image]:
    """A few real photographs. Timing the VAE encode only means something on real pixels.

    This is NOT the dataset work (that is a later box) -- it is fuel for a stopwatch.
    """
    print(f"\n=== fetching {n} '{SUBJECT}' images from {DATASET_REPO} ===", flush=True)
    local = snapshot_download(
        repo_id=DATASET_REPO,
        repo_type="dataset",
        allow_patterns=[f"dataset/{SUBJECT}/*", f"{SUBJECT}/*"],
    )
    paths = sorted(
        p for p in Path(local).rglob("*")
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and SUBJECT in str(p)
    )
    if not paths:
        raise SystemExit(
            f"No images found for subject '{SUBJECT}' under {local}. "
            "The dataset layout may have changed -- inspect it and fix the glob."
        )
    print(f"  found {len(paths)} images, using {n}", flush=True)
    return [Image.open(p).convert("RGB") for p in paths[:n]]


# --- Steps 2-4: model load, the two caches, and the training step -------------


def build_caches(
    model_id: str, images: list[Image.Image], resolution: int, device: str, results: Results
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode images -> VAE latents, and captions -> text embeddings. Once.

    The dataset is fixed and the text encoder is frozen, so these tensors are
    identical on every training step. Computing them once is what makes CPU
    training viable at all: the training loop then touches ONLY the U-Net.
    """
    caption = f"a photo of {IDENTIFIER} {SUBJECT}"

    load_s, vae = timed(load_fp32, AutoencoderKL, model_id, subfolder="vae")
    vae.to(device).eval().requires_grad_(False)

    def encode_images():
        pixels = torch.stack([to_tensor(img, resolution) for img in images]).to(device)
        with torch.no_grad():
            dist = vae.encode(pixels).latent_dist
        return dist.sample() * vae.config.scaling_factor

    vae_s, latents = timed(encode_images)
    results.add(
        "cache_latents",
        model=model_id,
        resolution=resolution,
        vae_load_s=round(load_s, 2),
        encode_s=round(vae_s, 2),
        latent_shape=list(latents.shape),
    )

    tok = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
    te_load_s, text_encoder = timed(load_fp32, CLIPTextModel, model_id, subfolder="text_encoder")
    text_encoder.to(device).eval().requires_grad_(False)

    def encode_text():
        ids = tok(
            [caption] * len(images),
            padding="max_length",
            max_length=tok.model_max_length,
            truncation=True,
            return_tensors="pt",
        ).input_ids.to(device)
        with torch.no_grad():
            return text_encoder(ids)[0]

    text_s, embeddings = timed(encode_text)
    results.add(
        "cache_text",
        model=model_id,
        te_load_s=round(te_load_s, 2),
        encode_s=round(text_s, 2),
        embed_shape=list(embeddings.shape),
    )

    # Release them. During training the VAE and text encoder must NOT be resident.
    before = rss_gb()
    vae = text_encoder = tok = None  # drop refs so gc can reclaim
    gc.collect()
    results.add(
        "cache_release",
        model=model_id,
        rss_before_gb=round(before, 2),
        rss_after_gb=round(rss_gb(), 2),
    )

    return latents.detach(), embeddings.detach()


def benchmark_training(
    model_id: str,
    latents: torch.Tensor,
    embeddings: torch.Tensor,
    resolution: int,
    dtype: str,
    device: str,
    steps: int,
    results: Results,
) -> None:
    """The number that decides the product.

    Total training time is roughly (seconds per step) x (number of steps). If a step
    costs 5s, a 120-step run is 10 minutes and 'watch your model train' is not a thing
    a visitor will wait for. If it costs 0.4s, the whole flow works.
    """
    load_s, unet = timed(load_fp32, UNet2DConditionModel, model_id, subfolder="unet")
    unet.to(device)
    unet.requires_grad_(False)  # freeze the base model -- LoRA trains alongside it

    unet.add_adapter(LoraConfig(r=LORA_RANK, lora_alpha=LORA_RANK, target_modules=LORA_TARGETS))
    trainable = [p for p in unet.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in unet.parameters())

    results.add(
        "unet_load",
        model=model_id,
        load_s=round(load_s, 2),
        params_total_m=round(n_total / 1e6, 1),
        params_trainable_m=round(n_trainable / 1e6, 2),
        trainable_pct=round(100 * n_trainable / n_total, 3),
        rss_gb=round(rss_gb(), 2),
    )

    optimizer = torch.optim.AdamW(trainable, lr=1e-4)
    scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler")
    autocast_dtype = torch.bfloat16 if dtype == "bf16" else torch.float32

    def one_step() -> float:
        idx = torch.randint(0, latents.shape[0], (1,))
        lat = latents[idx].to(device)
        emb = embeddings[idx].to(device)

        noise = torch.randn_like(lat)
        t = torch.randint(0, scheduler.config.num_train_timesteps, (1,), device=device).long()
        noisy = scheduler.add_noise(lat, noise, t)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device, dtype=autocast_dtype, enabled=(dtype == "bf16")):
            pred = unet(noisy, t, encoder_hidden_states=emb).sample
            loss = F.mse_loss(pred.float(), noise.float())
        loss.backward()
        optimizer.step()
        return loss.item()

    # Warm-up: the first step pays for lazy init and allocator warm-up. Including it
    # would make the model look slower than it is.
    one_step()
    gpu_sync()
    reset_vram()

    timings, losses = [], []
    for i in range(steps):
        step_s, loss = timed(lambda: (one_step(), gpu_sync())[0])
        timings.append(step_s)
        losses.append(loss)
        print(f"    step {i + 1}/{steps}  {step_s:.2f}s  loss {loss:.4f}", flush=True)

    results.add(
        "train_step",
        model=model_id,
        resolution=resolution,
        dtype=dtype,
        rank=LORA_RANK,
        # Median, not mean: a shared cloud box will occasionally give one step to a
        # noisy neighbour. A mean is dragged around by that; a median is not.
        median_s_per_step=round(statistics.median(timings), 3),
        min_s=round(min(timings), 3),
        max_s=round(max(timings), 3),
        est_300_steps_s=round(statistics.median(timings) * 300, 1),
        first_loss=round(losses[0], 4),
        last_loss=round(losses[-1], 4),
        peak_rss_gb=round(peak_rss_gb(), 2),
        peak_vram_gb=peak_vram_gb(),
    )

    unet = optimizer = trainable = None
    gc.collect()


# --- Step 5: inference, the number the visitor feels --------------------------


def benchmark_inference(
    model_id: str,
    init_image: Image.Image,
    resolution: int,
    device: str,
    results: Results,
    step_counts: list[int],
    use_lcm: bool = False,
) -> None:
    """img2img at strength 0.5 -- the primary user flow.

    We save every image. A timing table cannot tell you whether the output is
    garbage; 4 steps might be fast and produce mush. That judgment is made with eyes.
    """
    load_s, pipe = timed(
        load_fp32,
        StableDiffusionImg2ImgPipeline,
        model_id,
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe.to(device)
    pipe.set_progress_bar_config(disable=True)

    guidance = 7.5
    tag = "base"
    if use_lcm:
        # LCM-LoRA: a distillation that lets the model leap several denoising steps
        # at once. Claims usable images in 4-8 steps instead of ~30. It also removes
        # the need for classifier-free guidance, which halves per-step cost again.
        pipe.load_lora_weights(LCM_LORA)
        pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
        guidance = 1.0
        tag = "lcm"

    init = init_image.resize((resolution, resolution))
    results.add("pipe_load", model=model_id, variant=tag, load_s=round(load_s, 2))

    for n_steps in step_counts:
        gen = torch.Generator(device="cpu").manual_seed(0)  # same seed => comparable images

        def generate():
            out = pipe(
                prompt=PROMPT,
                image=init,
                strength=DENOISE_STRENGTH,
                num_inference_steps=n_steps,
                guidance_scale=guidance,
                generator=gen,
            ).images[0]
            gpu_sync()  # CUDA is async; sync inside the timed region or the number lies
            return out

        reset_vram()
        gen_s, image = timed(generate)

        name = f"{model_id.split('/')[-1]}_{tag}_{resolution}px_{n_steps}steps.png"
        image.save(OUT_DIR / name)

        results.add(
            "img2img",
            model=model_id,
            variant=tag,
            resolution=resolution,
            steps=n_steps,
            strength=DENOISE_STRENGTH,
            seconds=round(gen_s, 2),
            peak_rss_gb=round(peak_rss_gb(), 2),
            peak_vram_gb=peak_vram_gb(),
            image=name,
        )

    pipe = None
    gc.collect()


# --- Step 6: the evaluation models --------------------------------------------


def benchmark_eval_models(image: Image.Image, device: str, results: Results) -> None:
    """CLIP, LPIPS, DINO.

    The claim is that these are cheap next to the diffusion U-Net. That is an
    assertion, not a fact -- and if it is wrong we OOM during scoring, which is the
    worst possible moment, because it is mid-request.
    """
    import lpips
    from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor

    before = rss_gb()

    clip_s, clip = timed(CLIPModel.from_pretrained, CLIP_MODEL)
    clip_proc = CLIPProcessor.from_pretrained(CLIP_MODEL)
    clip.to(device).eval()
    results.add("eval_load", metric="clip", load_s=round(clip_s, 2), rss_gb=round(rss_gb(), 2))

    lpips_s, lpips_net = timed(lpips.LPIPS, net="alex", verbose=False)
    lpips_net.to(device).eval()
    results.add("eval_load", metric="lpips", load_s=round(lpips_s, 2), rss_gb=round(rss_gb(), 2))

    dino_s, dino = timed(AutoModel.from_pretrained, DINO_MODEL)
    dino_proc = AutoImageProcessor.from_pretrained(DINO_MODEL)
    dino.to(device).eval()
    results.add("eval_load", metric="dino", load_s=round(dino_s, 2), rss_gb=round(rss_gb(), 2))

    results.add(
        "eval_all_resident",
        rss_before_gb=round(before, 2),
        rss_with_all_three_gb=round(rss_gb(), 2),
        overhead_gb=round(rss_gb() - before, 2),
    )

    # Now actually score something, so we know what a gate check costs.
    def score_clip():
        inputs = clip_proc(text=[PROMPT], images=image, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            out = clip(**inputs)
        return F.cosine_similarity(out.image_embeds, out.text_embeds).item()

    def score_lpips():
        # Scoring the image against itself: we are timing the metric here, not
        # measuring anything. A real comparison needs the reference photo.
        x = to_tensor(image, 256).unsqueeze(0).to(device)
        with torch.no_grad():
            return lpips_net(x, x).item()

    def score_dino():
        inputs = dino_proc(images=image, return_tensors="pt").to(device)
        with torch.no_grad():
            out = dino(**inputs)
        return out.last_hidden_state[:, 0].mean().item()

    for name, fn in (("clip", score_clip), ("lpips", score_lpips), ("dino", score_dino)):
        s, value = timed(fn)
        results.add("eval_score", metric=name, seconds=round(s, 3), value=round(value, 4))

    after_release = rss_gb()
    clip = clip_proc = lpips_net = dino = dino_proc = None
    gc.collect()
    results.add(
        "eval_release",
        rss_before_gb=round(after_release, 2),
        rss_after_gb=round(rss_gb(), 2),
    )


# --- ZeroGPU: allocation overhead ---------------------------------------------


def measure_gpu_allocation(results: Results) -> None:
    """How long does the GPU take to become usable?

    On ZeroGPU the first real GPU op inside an allocation pays a wake-up cost the
    visitor feels; later ops don't. We measure a tiny matmul cold (first touch) and
    warm (steady state). The gap is the allocation overhead we must budget for in
    the UX.
    """
    if not torch.cuda.is_available():
        results.add("gpu_alloc", note="not on CUDA; skipped")
        return

    def tiny_op():
        a = torch.randn(2048, 2048, device="cuda")
        (a @ a).sum().item()  # .item() forces a sync
        gpu_sync()

    cold_s, _ = timed(tiny_op)
    warm = [timed(tiny_op)[0] for _ in range(5)]
    results.add(
        "gpu_alloc",
        cold_first_op_s=round(cold_s, 3),
        warm_median_s=round(statistics.median(warm), 4),
        overhead_s=round(cold_s - statistics.median(warm), 3),
    )


# --- the lean ZeroGPU sweep ---------------------------------------------------

# The config we actually ship (PRD 4.2). No sweep across resolutions/precisions/
# models -- those dissolved with the CPU. We measure only the ZeroGPU unknowns.
GPU_MODEL = "sd-legacy/stable-diffusion-v1-5"
GPU_RESOLUTION = 512
GPU_DTYPE = "bf16"
GPU_TRAIN_STEPS = 15   # enough for a stable median; a few seconds of GPU
GPU_LCM_STEPS = [4, 8]


def gpu_prefetch_and_images(n_images: int = 5) -> list[Image.Image]:
    """Downloads + dataset fetch. MUST run OUTSIDE the @spaces.GPU call.

    Downloading weights while holding a borrowed GPU would spend the daily quota on
    network I/O instead of compute. So the harness calls this at container startup
    (on CPU, unmetered), and only the compute below runs on the GPU.

    The SD 1.5 repo ships every weight format (single-file .ckpt/.safetensors, .bin
    duplicates, fp16 variants, non-EMA weights) -- ~47GB for the whole thing, which
    also risks the Space's disk limit. from_pretrained needs only the diffusers-
    format fp32 safetensors, so we filter to those (~4GB). The safety checker is
    skipped because our pipeline disables it.
    """
    print(f"  {GPU_MODEL}: diffusers safetensors only…", flush=True)
    snapshot_download(
        GPU_MODEL,
        ignore_patterns=[
            "*.ckpt", "*.bin", "*.pt",     # non-safetensors weight formats
            "v1-5-pruned*",                # giant single-file checkpoints (from_single_file only)
            "*non_ema*",                   # training weights, not for inference
            "*.fp16.safetensors",          # we load fp32
            "safety_checker/*",            # disabled in the pipeline
        ],
    )
    for repo in (CLIP_MODEL, DINO_MODEL, LCM_LORA):  # small; no filter needed
        s, _ = timed(snapshot_download, repo)
        print(f"  {repo}: {s:.0f}s", flush=True)
    return fetch_images(n_images)


def lean_gpu_sweep(device: str, images: list[Image.Image], out_path: str) -> "Results":
    """The quota-sized measurement, meant to run INSIDE a @spaces.GPU call.

    Sized to fit one GPU allocation (~90-120s) with headroom in the daily quota.
    Assumes weights are already downloaded (gpu_prefetch_and_images ran first).
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = Results(path=Path(out_path))
    results.env = probe_environment(device)
    results.env["sweep"] = "lean-zerogpu"

    measure_gpu_allocation(results)  # cold vs warm allocation overhead

    latents, embeddings = build_caches(GPU_MODEL, images, GPU_RESOLUTION, device, results)
    benchmark_training(
        GPU_MODEL, latents, embeddings, GPU_RESOLUTION, GPU_DTYPE, device, GPU_TRAIN_STEPS, results
    )
    latents = embeddings = None
    gc.collect()

    # img2img with LCM only -- the config we ship. Saves images for the eye test.
    benchmark_inference(
        GPU_MODEL, images[0], GPU_RESOLUTION, device, results, GPU_LCM_STEPS, use_lcm=True
    )

    benchmark_eval_models(images[0], device, results)
    return results


# --- main ---------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    ap.add_argument("--steps", type=int, default=10, help="training steps to time")
    ap.add_argument("--images", type=int, default=5)
    ap.add_argument("--quick", action="store_true", help="tiny sweep, for debugging this script")
    ap.add_argument("--out", default=str(OUT_DIR / "results.json"))
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)

    models = BASE_MODELS[:1] if args.quick else BASE_MODELS
    resolutions = [256] if args.quick else [256, 512]
    dtypes = ["fp32"] if args.quick else ["fp32", "bf16"]
    step_counts = [4] if args.quick else [4, 8, 20, 30]
    train_steps = 3 if args.quick else args.steps

    results = Results(path=Path(args.out))
    results.env = probe_environment(device)
    results.env["quick"] = args.quick

    prefetch(models + [CLIP_MODEL, DINO_MODEL] + ([LCM_LORA] if not args.quick else []))
    images = fetch_images(args.images)

    measure_gpu_allocation(results)

    for model_id in models:
        print(f"\n{'=' * 70}\n  {model_id}\n{'=' * 70}", flush=True)

        for resolution in resolutions:
            latents, embeddings = build_caches(model_id, images, resolution, device, results)
            for dtype in dtypes:
                if dtype == "bf16" and device == "mps":
                    continue  # MPS bf16 autocast is unreliable; not our target anyway
                print(f"\n--- training: {resolution}px {dtype} ---", flush=True)
                benchmark_training(
                    model_id, latents, embeddings, resolution, dtype, device, train_steps, results
                )
            del latents, embeddings

        print("\n--- img2img ---", flush=True)
        benchmark_inference(model_id, images[0], 512, device, results, step_counts, use_lcm=False)
        if not args.quick:
            benchmark_inference(model_id, images[0], 512, device, results, [4, 8], use_lcm=True)

    print("\n--- evaluation models ---", flush=True)
    benchmark_eval_models(images[0], device, results)

    print(f"\n\nDone. {len(results.records)} measurements -> {args.out}", flush=True)
    print(f"Generated images -> {OUT_DIR}", flush=True)
    print("\nLook at the images. A timing table cannot tell you if the output is garbage.")


if __name__ == "__main__":
    main()
