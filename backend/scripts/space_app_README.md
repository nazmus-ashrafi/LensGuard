---
title: LensGuard
emoji: 🦆
colorFrom: yellow
colorTo: blue
sdk: gradio
sdk_version: 6.20.0
app_file: app.py
pinned: false
short_description: A visual asset quality gate for product imagery
---

# LensGuard

**A visual asset quality gate.** A model fine-tuned on four photographs of one product,
editing that product into scenes it has never been in — and a process for deciding
whether the result can be trusted.

## What this demo does

- **The model** — the provenance of the shipped adapter: every photograph it learned
  from, when it was trained, and with what settings. A gate that is cagey about its own
  origins is a contradiction in terms.
- **Generate** — edit a real product photo toward a prompt, and see the *same prompt,
  seed and sampler* run through the model that never saw this product. The only
  difference between those two images is the fine-tune.
- **Failure pool** — reject an asset and say why. Individually rejections are noise; in
  aggregate they become a ranked, plain-English **dataset brief** addressed to whoever
  holds the camera. That loop is the point.

## Stated honestly

- **Automated scoring is not live yet.** The gate (CLIP · LPIPS · DINO) is not built.
  Its thresholds must be *derived* from a hand-labelled calibration split rather than
  chosen, so publishing numbers now would mean real metrics judged against an invented
  bar. The gap is stated rather than filled.
- **The GPU is free, shared and rationed.** Each visitor gets a couple of minutes of
  GPU per day, borrowed per call and released. If it is busy you are told your place in
  the queue rather than shown a spinner.
- **Generated images are kept for 30 days**, then deleted. The shipped model never
  expires, so the product is never left broken.
- **Every number here was computed.** No simulated progress, no invented scores.

Built with native Gradio on ZeroGPU — no FastAPI, because mounting Gradio on FastAPI
breaks `@spaces.GPU` detection.
