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

Throwaway. Profiles the LensGuard pipeline on ZeroGPU (native Gradio — the FastAPI
mount was tested and broke `@spaces.GPU` detection, so the real backend is pure
Gradio too).

Not the product. This is a benchmark harness that lives on the Space until the
real app replaces it.

- **App tab** → click "Run benchmark on GPU".
- **Logs tab** → live progress.
