---
title: LensGuard Bench
emoji: ⏱️
colorFrom: gray
colorTo: blue
sdk: gradio
app_file: app.py
pinned: false
---

# LensGuard — ZeroGPU benchmark spike

Throwaway. Profiles the LensGuard pipeline on ZeroGPU and verifies that
`@spaces.GPU` allocates when Gradio is mounted onto FastAPI.

Not the product. Delete after the numbers are read.

- **App tab** → click "Run benchmark on GPU".
- **Logs tab** → live progress.
- `GET /api/health` → proves the FastAPI data-plane mount works.
