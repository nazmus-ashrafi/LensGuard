"""ZeroGPU benchmark harness — the throwaway Space entrypoint (push as `app.py`).

A free ZeroGPU Space gives no terminal, and a GPU is only attached inside a
`@spaces.GPU` function. So we cannot just `python benchmark.py` on the Space. This
file is what actually runs there. It does two jobs:

  1. Runs the LEAN sweep (benchmark.lean_gpu_sweep) on a real GPU. Lean because the
     CPU-era questions dissolved with the pivot; we measure only the ZeroGPU
     unknowns, sized to fit one GPU call with headroom in the daily quota.
  2. Verifies the load-bearing architectural assumption (architecture 1.1): that
     `@spaces.GPU` allocates when Gradio is *mounted onto* FastAPI. A FastAPI
     health route alongside the mounted Gradio app is the proof.

Downloads happen at startup, on CPU, OUTSIDE the GPU call -- holding a borrowed GPU
while pulling 4GB of weights would burn quota on network I/O.

Deploy to the (empty) `lensguard` ZeroGPU Space: push this as `app.py`, plus
`requirements.txt` and `README.md`. Watch the Logs tab; read results on the App
tab; hit `/api/health` for the mount verdict. Overwritten later by the real app.

This is a spike. It is not the product.
"""

from __future__ import annotations

import json
import traceback
from pathlib import Path

import gradio as gr
import spaces  # noqa: F401  (registers the ZeroGPU runtime; the decorator needs it)
from fastapi import FastAPI

import benchmark as bench

RESULTS = Path("results.json")

# --- Startup (CPU, unmetered): download weights + dataset ONCE, before any GPU. --
print("Startup: prefetching weights and dataset (no GPU held)…", flush=True)
IMAGES = bench.gpu_prefetch_and_images(5)
print(f"Startup complete: {len(IMAGES)} images ready.", flush=True)


# --- The GPU-profiling function ----------------------------------------------


@spaces.GPU(duration=120)
def run_benchmark() -> str:
    """Run the lean sweep on a borrowed GPU. duration=120: the lean sweep should
    fit comfortably; if it times out, that itself is a finding about the budget."""
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    results = bench.lean_gpu_sweep(device, IMAGES, str(RESULTS))
    return json.dumps({"env": results.env, "records": results.records}, indent=2)


# --- The mount-verification test ---------------------------------------------
#
# FastAPI owns /api/*, Gradio is mounted onto it, one process on 7860. If the Space
# serves BOTH the FastAPI route AND allocates a GPU inside run_benchmark, the
# architecture's core assumption holds.

fastapi_app = FastAPI()


@fastapi_app.get("/api/health")
def health() -> dict:
    """Proves the FastAPI data plane is reachable alongside the mounted Gradio app."""
    return {"status": "ok", "plane": "fastapi-data", "mount": "verified"}


def _safe_run() -> str:
    """Never let a crash blank the UI -- surface the real traceback instead."""
    try:
        return run_benchmark()
    except Exception:
        return "BENCHMARK FAILED:\n\n" + traceback.format_exc()


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="LensGuard ZeroGPU benchmark") as demo:
        gr.Markdown(
            "# LensGuard — ZeroGPU benchmark spike\n"
            "Throwaway. Click **Run** to profile the GPU (lean sweep, ~1 run of quota). "
            "Data-plane health at `/api/health` proves the FastAPI mount works.\n"
        )
        out = gr.Textbox(label="results.json", lines=24, max_lines=40)
        gr.Button("Run benchmark on GPU").click(_safe_run, outputs=out)
    return demo


# Mount Gradio onto FastAPI. THIS is the pattern under test.
demo = build_ui()
app = gr.mount_gradio_app(fastapi_app, demo, path="/")

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=7860)
