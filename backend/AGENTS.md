# Backend — agent notes

The **native Gradio** + PyTorch backend for LensGuard, on Hugging Face **ZeroGPU**.
Read [../AGENTS.md](../AGENTS.md) first — the rules and universal conventions live
there. This file adds backend-specific rules.

Design contract: [../docs/architecture.md](../docs/architecture.md).

## Stack

- Python 3.12+
- **Gradio** (the Space SDK) + `spaces` (the `@spaces.GPU` decorator)
- PyTorch (CUDA on ZeroGPU) + `diffusers` + `transformers` + `peft` (LoRA)
- Pydantic v2 + pydantic-settings
- `google-cloud-storage`, `google-cloud-bigquery`
- `wandb`
- `pytest` for tests
- `uv` for dependency + project management

**No FastAPI, no uvicorn, no Docker.** The backend is a native Gradio app
(`demo.launch()`), because the FastAPI-mounted-on-Gradio pattern breaks ZeroGPU's
`@spaces.GPU` startup detection (verified — architecture §1.1). Every function,
data and GPU alike, is a Gradio endpoint the frontend calls via `@gradio/client`.

---

## 🔴 The ZeroGPU compute model: borrow, run, release

The GPU is **not resident**. It is borrowed inside a `@spaces.GPU` call and
released when the call returns. The scarce resource is the **daily quota**, not
memory (47GB VRAM; measured peak ~6GB). Design descends from the quota.

**GPU functions.**

- **Only `train` and `generate` are `@spaces.GPU`.** Nothing else touches the GPU.
- **Wire the `@spaces.GPU` function DIRECTLY to its Gradio endpoint.** Indirection
  (a wrapper between the decorator and the event) hides it from ZeroGPU's startup
  scan — that was a real Box-1 failure.
- **Quota is charged to the caller.** GPU calls originate from the visitor's
  browser via `@gradio/client`, so the *visitor's* quota is spent. Never invoke a
  `@spaces.GPU` function server-side.
- **A run must fit one GPU call** (duration cap, extendable at quota cost). Size
  `MICRO_TRAIN_STEPS` from the measured `s/step` so `steps × s/step` stays under
  the cap.

**Model loading.** Load the base SD 1.5 to `cuda` at module level (ZeroGPU's CUDA
emulation allows this outside a GPU call; the real device attaches inside one).
Loading inside the borrow would spend the visitor's quota on a ~4GB file read.

Weights are pulled from the **Hub** at startup; nothing but source is committed to the
Space. *(This used to say weights must live in the Space's git-LFS repo so a cold start
never re-downloads gigabytes. Measured 2026-07-17: the Space boots in **45 seconds**
without them — HF pulling from the HF Hub is an internal transfer at ~300MB/s. It was a
CPU-era assumption carried across the pivot and never re-measured.)*

**Precision: bf16** on the GPU (standard/fast on NVIDIA). fp32 only if a numerical
issue appears.

**The two caches — an optimisation, not survival.** VAE-encode the fixed images
once and text-encode the fixed captions once, so a training call spends its GPU
seconds on the U-Net, not on re-deriving tensors that never change. On the GPU this
keeps a run inside one call (out of quota it doesn't need); it is no longer the
life-or-death memory trick it was on the CPU, but still the right thing to do.

**Eval models** (CLIP/LPIPS/DINO) are cheap (~0.09GB, ~0.2s to score); load on
demand and release after — hygiene, not survival.

**Nothing of value touches local disk.** The Space filesystem is ephemeral.
Adapters and assets go to GCS.

---

## Live training: a streaming generator (no lock, no SSE, no background task)

The borrow-and-release model forbids holding a GPU across a background thread, so
training is a **`@spaces.GPU` generator** that holds the GPU for the run and
`yield`s progress. Gradio streams the yields to the browser — that stream *is* the
live chart and the narrated console.

- **No process-wide training lock.** ZeroGPU's scheduler queues independent calls;
  surface queue position honestly.
- **No SSE endpoint, no run state machine in the server.** The generator stream
  replaces both.
- **`eta_sec` is derived from observed `sec_per_step`**, never guessed.
- **W&B is the historian + visual debugger, never the live transport.** Log loss,
  hyperparameters, and sample images from inside the generator. `wandb.Api()`
  powers the "previous runs" panel. **W&B failures are logged and swallowed** —
  tracking must never fail a run (the *only* sanctioned swallow).

## Dependency policy

See universal policy in [../AGENTS.md](../AGENTS.md). Backend-specific:

- **Prefer stdlib:** `pathlib`, `datetime`, `uuid`, `enum`, `dataclasses`, `json`.
- **No job-queue / broker infrastructure.** No Celery, Redis, RQ. ZeroGPU's
  scheduler is the queue; there is no persistent process to coordinate.
- **No FastAPI, no ASGI server, no SSE library.** Gradio is the server.
- **Torch ecosystem:** `diffusers`, `transformers`, `peft`, `safetensors` are fine.
  Metrics (`lpips`, CLIP, DINO) come from established packages / the hub — never
  hand-roll a metric.

## Code style (backend-specific)

- **Type hints on public functions and module-level things.**
- **GPU work lives only in the two `@spaces.GPU` functions.** Everything else is
  plain synchronous Python (data functions doing GCS/BigQuery I/O).
- **The training core is device-agnostic** (cuda / mps / cpu by config) — one code
  path runs on ZeroGPU, on Apple Silicon for the offline baseline, and as the CPU
  fallback.
- **Validate at boundaries only** — untrusted input (the browser's
  `owner_session_id`, a failure_vector) is validated where it enters; internal
  callers are trusted.
- **Every hyperparameter and threshold comes from `config.py`.** No magic numbers
  in the training loop or a gate check.

## Configuration

- `app.config.settings` is the single source of truth. Never `os.getenv` in app
  code, never `load_dotenv`.
- GCP credentials resolve via `app/storage/credentials.py` from
  `GCP_CREDENTIALS_JSON` — a path to `gcp-key.json` locally, or the JSON blob (an
  HF secret) on the Space. All cloud access goes through `storage/gcs.py` and
  `storage/bigquery.py`.
- Fail fast on startup when required env is missing.

## Tests

- **Prefer unit over integration.** Mock at the service boundary.
- Fast suite (`pytest -m "not integration"`) stays green with no network, no GCP,
  no model download.
- Integration tests go behind `@pytest.mark.integration`.
- **Required coverage:** the gate logic (thresholds → PASS/FAIL), the caches, the
  BigQuery row writers, and failure-vector validation. These are where a bug is
  silent and expensive.
- **Do not mock a metric's *value* in a gate test and call it covered.** The gate
  is the product; test its real decision boundaries.

## Anti-patterns (rejected)

- **FastAPI, uvicorn, SSE, a self-run server, or `gr.mount_gradio_app`** — the
  backend is native Gradio. (Verified: the mount breaks ZeroGPU.)
- Indirection between a `@spaces.GPU` decorator and its Gradio event.
- Invoking a `@spaces.GPU` function server-side (charges the owner's quota).
- `os.getenv` / `load_dotenv` in modules.
- A process-wide lock, a job queue, a broker, or a second process.
- Loading a model at import time on the *request* path, or keeping eval models
  resident.
- Writing adapters or assets to local disk as though they persist.
- Polling the W&B API to drive the live chart.
- Over-catching `Exception` to log and re-raise; let it propagate.
- **Any mocked or simulated number that reaches the UI.** (Rule 1.)
