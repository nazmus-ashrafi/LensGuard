# LensGuard

**A visual asset quality gate.** Fine-tune an image model on a product, generate
new asset variations, and let three automated metrics decide whether they ship.

---

## The problem

Teams shipping AI-generated product imagery hit the same wall: the model works
*most* of the time, and nobody has a defensible answer for the rest. Quality
review gets eyeballed. Model versions ship on vibes. And the signal from "this
one is bad" never makes it back into the training data.

LensGuard makes that loop explicit, measurable, and closed.

## What it does

1. **Ingest** — a small, curated dataset of product photographs.
2. **Train** — a LoRA adapter on an open-weight diffusion model, binding the
   product to its own token. Watch it train, live.
3. **Edit** — re-contextualise a reference photo with a prompt (img2img), using
   the fine-tuned adapter.
4. **Gate** — score every generated asset on three metrics, and refuse to promote
   a model version whose assets don't clear the bar.
5. **Close the loop** — rejected assets are categorised and pooled. Aggregated by
   failure type, they say what the *dataset* is missing.

## The gate

Three metrics, because each one covers the others' blind spot:

| Metric | Asks | Blind to |
| --- | --- | --- |
| **CLIP** | Does it match the prompt? | Whether it's *your* product |
| **DINO** | Is it still the same product? | Whether it matches the prompt |
| **LPIPS** | Is it warped or artefacted? | Both of the above |

A gate on any single one of them is trivially gameable. A gate on all three is
not.

**We deliberately do not compute FID.** FID scores a *distribution* of images, not
a single one, and it is unstable below roughly two thousand samples. On a dataset
this size it would be theatre.

## Constraints, stated up front

LensGuard runs on **two CPU cores and 16GB of RAM, for free, permanently.** There
is no GPU anywhere in this project.

That constraint is the reason for most of the engineering here — cached latents
and text embeddings so the training loop touches only the U-Net, a distilled base
model, img2img instead of text-to-image because it runs half the denoising
schedule. The training is mathematically real: real gradients, real LoRA weights,
real metrics. It is simply scaled to a budget that is honest about what it is.

**Every number this app displays was actually computed.** There are no mocked
losses, no simulated scores, and no fake progress bars anywhere in it.

Generated assets and trained adapters are retained for **60 days**, then deleted.

## Stack

| Layer | |
| --- | --- |
| Frontend | Vite · React · TypeScript · Tailwind · shadcn/ui · Recharts → Vercel |
| Backend | FastAPI · PyTorch · Diffusers · PEFT → Hugging Face Spaces (Docker, CPU) |
| Storage | Google Cloud Storage |
| Analytics | Google BigQuery |
| Tracking | Weights & Biases |

## Repo layout

```text
LensGuard/
├── backend/    # FastAPI service, training pipeline, evaluation gate
└── frontend/   # React SPA
```

## Running locally

To be added during the build.
