# Backend — agent notes

The FastAPI + PyTorch service for LensGuard. Read [../AGENTS.md](../AGENTS.md)
first — the four rules and the universal conventions live there. This file adds
backend-specific rules.

Design contract: [../docs/architecture.md](../docs/architecture.md).

## Stack

- Python 3.12+
- FastAPI + uvicorn
- PyTorch (CPU) + `diffusers` + `transformers` + `peft` (LoRA)
- Pydantic v2 + pydantic-settings
- `google-cloud-storage`, `google-cloud-bigquery`
- `wandb`
- `structlog` for logging
- `pytest` for tests
- `uv` for dependency + project management
- Docker — a custom image, weights baked in at build time

---

## 🔴 The compute budget: 2 vCPU, 16GB RAM, no GPU

This is the defining constraint. Violating it means the Space OOMs and the
product is down.

**Memory discipline.**

- **Lazy-load every model. Release it when done.** Evaluation models (CLIP,
  LPIPS, DINO) are loaded on demand and explicitly freed after scoring. They are
  never co-resident with a training run.
- **One model registry**, lock-guarded, lazily populated. Never load the same
  weights twice.
- During training, the **VAE and text encoder must not be resident** — their
  outputs are precomputed (below).

**The two mandatory caches.** These are what make CPU training possible. Do not
"simplify" them away.

1. **Latent cache** — the dataset is fixed, so the VAE encoding of each reference
   image never changes across steps. Encode once, cache, reuse.
2. **Text embedding cache** — the captions are fixed and the text encoder is
   frozen, so the embeddings never change. Encode once, cache, reuse.

With both warm, the training step is: sample noise → U-Net forward → loss →
backward → optimizer step on LoRA params only. **Nothing else runs.**

**Precision.** Default **fp32**. `torch.float16` is a trap on CPU — poorly
supported, often *slower* than fp32. If half precision is used at all, it is
**`bfloat16`**, and only where a benchmark shows a real gain. Set
`torch.set_num_threads()` explicitly.

**Weights are baked into the Docker image at build time.** A cold-starting Space
must never download gigabytes on a user's first request.

**Nothing of value touches local disk.** The Space's filesystem is ephemeral.
Adapters and assets go to GCS. Local paths are scratch only.

---

## Long-running work

Training takes minutes. Therefore:

- **Never block an HTTP request on training.** `POST /runs` validates, acquires
  the lock, spawns a background task, and returns a `run_id` immediately.
- **A global training lock** — one run at a time, process-wide. Callers get a
  queue position, surfaced honestly. **Release the lock in a `finally`.**
- **The SSE event stream is the only live transport** (`GET /runs/{id}/events`).
  It carries real measured values — `eta_sec` is derived from observed
  `sec_per_step`, never guessed.
- **Never poll the W&B API for live metrics.** The training process already holds
  them. W&B is the historian (cross-run panel) and the visual debugger (sample
  images), not the live transport. See architecture §7.
- **W&B failures are logged and swallowed.** Tracking must never fail a run. This
  is the *only* sanctioned exception to the never-swallow-exceptions rule.

## Dependency policy

See universal policy in [../AGENTS.md](../AGENTS.md). Backend-specific:

- **Prefer stdlib:** `pathlib`, `datetime`, `uuid`, `enum`, `dataclasses`,
  `asyncio`, `collections`, `itertools`, `json`.
- **Not OK without justification:** `python-dateutil`, `toolz`, `more-itertools`,
  micro-libs, "ergonomic" wrappers over declared SDKs.
- **No job queue infrastructure.** No Celery, no Redis, no RQ. One replica, one
  job, an `asyncio.Lock` and an in-memory queue. Adding a broker means adding a
  service, which means adding cost. (Rule 2.)
- **Torch ecosystem:** `diffusers`, `transformers`, `peft`, `safetensors` are all
  fine. Metric implementations (`lpips`, CLIP, DINO) come from established
  packages or the model hub — do not hand-roll a metric.

## Code style (backend-specific)

- **Type hints on public functions and module-level things.** Don't annotate
  every local.
- **Async in request-path code.** Route handlers are `async def`. **Torch is
  blocking and CPU-bound** — never run it directly on the event loop. Training
  runs in a background task; inference goes through a thread executor. Blocking
  the loop stalls every other request, including the SSE streams.
- **Validate at boundaries only.** HTTP input via Pydantic. Internal callers are
  trusted.
- **Every hyperparameter and threshold comes from `config.py`.** No magic numbers
  in a training loop or a gate check.

## Configuration

- `app.config.settings` is the single source of truth. Never `os.getenv` in app
  code, never `load_dotenv`.
- GCP credentials arrive as a JSON blob in an env var (`GCP_CREDENTIALS_JSON`) —
  the Space has no credential file. Parse it in `config.py`; wrap all cloud
  access in `storage/gcs.py` and `storage/bigquery.py`.
- Fail fast on startup when required env is missing.

## Tests

- **Prefer unit over integration.** Mock at the service boundary.
- Fast suite (`pytest -m "not integration"`) must stay green and hit no network,
  no GCP, no model download.
- Integration tests go behind `@pytest.mark.integration`.
- **Required coverage:** the gate logic (thresholds → PASS/FAIL), the run state
  machine and lock behaviour, the caches, and the BigQuery row writers. These are
  the parts where a bug is silent and expensive.
- **Do not mock a metric's *value* in a gate test and call it covered.** The gate
  is the product; test its real decision boundaries.

## Anti-patterns (rejected)

- `os.getenv` / `load_dotenv` in modules.
- Blocking torch calls on the event loop.
- Loading a model at import time, or keeping eval models resident.
- Writing adapters or assets to local disk as though they persist.
- Polling the W&B API to drive the live chart.
- A queue library, a broker, or a second process.
- Over-catching `Exception` to log and re-raise; let it propagate.
- Shared state through globals instead of `app.state` or DI.
- Silent fallbacks that hide real config errors.
- **Any mocked or simulated number that reaches the UI.** (Rule 1.)
