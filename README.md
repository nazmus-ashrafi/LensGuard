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

LensGuard runs at **zero ongoing cost, permanently** — on Hugging Face's free
**ZeroGPU** tier (a fast NVIDIA GPU, borrowed per request and rationed by a daily
quota) plus the Google Cloud and Weights & Biases free tiers.

The interesting constraint isn't weak compute — the GPU is powerful — it's the
**metered quota**. That shapes the engineering: a quota-sized LoRA fine-tune,
LCM-accelerated few-step inference, cached latents and text embeddings so a
training run stays inside a single GPU call, and img2img editing (which runs only
the back half of the denoising schedule). The training is mathematically real —
real gradients, real LoRA weights, real metrics — scaled to a quota that's honest
about what it is.

**Every number this app displays was actually computed.** There are no mocked
losses, no simulated scores, and no fake progress bars anywhere in it.

Generated assets and trained adapters are retained for **30 days**, then deleted.

## Stack

| Layer | |
| --- | --- |
| Frontend | Vite · React · TypeScript · Tailwind · shadcn/ui · Recharts → Vercel |
| Backend | **Gradio** · PyTorch · Diffusers · PEFT → Hugging Face **ZeroGPU** |
| Storage | Google Cloud Storage |
| Analytics | Google BigQuery |
| Tracking | Weights & Biases |

The backend is a native Gradio app (the pattern ZeroGPU requires); the React
frontend calls it through `@gradio/client`.

## Repo layout

```text
LensGuard/
├── backend/    # Gradio app, training pipeline, evaluation gate
└── frontend/   # React SPA
```

## Running locally

To be added during the build.
