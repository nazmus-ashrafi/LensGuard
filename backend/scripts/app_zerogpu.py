"""ZeroGPU benchmark harness — the throwaway Space entrypoint.

A free ZeroGPU Space gives no terminal, and a GPU is only attached inside a
`@spaces.GPU` function. So we cannot just `python benchmark.py` on the Space. This
file is what actually runs there:

  1. It wraps the benchmark sweep in `@spaces.GPU` so it runs on a real GPU.
  2. It ALSO verifies the load-bearing architectural assumption (architecture 1.1):
     that `@spaces.GPU` allocates correctly when Gradio is *mounted onto* FastAPI,
     rather than launched standalone. If this fails, the whole FastAPI-data-plane /
     Gradio-GPU-plane design needs its fallback.

Deploy: push this (as `app.py`) + requirements.txt + README.md to the throwaway
`lensguard-bench` Space. Watch the Logs tab; read results on the App tab. Then
delete the Space.

This is a spike. It is not the product. It gets deleted.
"""

from __future__ import annotations

import json
import traceback
from pathlib import Path

import gradio as gr
import spaces  # noqa: F401  (registers the ZeroGPU runtime; the decorator needs it)
from fastapi import FastAPI

# The benchmark lives next to this file and is imported, not duplicated.
import benchmark as bench

RESULTS = Path("results.json")


# --- The GPU-profiling function ----------------------------------------------


@spaces.GPU(duration=120)
def run_benchmark() -> str:
    """Run the sweep on a borrowed GPU and return the results as text.

    duration=120: a full micro-training sweep plus a few generations should fit,
    but this is exactly what we are here to confirm. If it times out, that itself
    is a finding -- it tells us the per-call budget is tighter than assumed.
    """
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"

    class Args:
        # A lean sweep: full SD 1.5 only, 512px, both precisions, the LCM path.
        # The distilled model and the 256px row are CPU-era comparisons we skip on
        # the GPU to stay inside the daily quota.
        device = device
        steps = 20
        images = 5
        quick = False
        out = str(RESULTS)

    # Reuse the benchmark's own main by faking its parsed args.
    import argparse

    real_parse = argparse.ArgumentParser.parse_args
    argparse.ArgumentParser.parse_args = lambda self, *a, **k: Args()  # type: ignore
    try:
        bench.BASE_MODELS[:] = ["sd-legacy/stable-diffusion-v1-5"]  # GPU: primary only
        bench.main()
    finally:
        argparse.ArgumentParser.parse_args = real_parse  # type: ignore

    return RESULTS.read_text() if RESULTS.exists() else "no results written"


# --- The mount-verification test ---------------------------------------------
#
# Build a FastAPI app, mount Gradio onto it, and expose a plain route. If the Space
# serves BOTH the FastAPI route AND the ZeroGPU function from one process on 7860,
# the architecture's core assumption holds.

fastapi_app = FastAPI()


@fastapi_app.get("/api/health")
def health() -> dict:
    """Proves the FastAPI data plane is reachable alongside the mounted Gradio app.

    This is the pattern the real backend uses: FastAPI owns /api/*, Gradio owns the
    GPU functions, one process, one port. If this route answers AND run_benchmark
    allocates a GPU, the mount pattern is verified.
    """
    return {"status": "ok", "plane": "fastapi-data", "mount": "verified"}


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="LensGuard ZeroGPU benchmark") as demo:
        gr.Markdown(
            "# LensGuard — ZeroGPU benchmark spike\n"
            "Throwaway. Click **Run** to profile the GPU. Data-plane health at "
            "`/api/health` proves the FastAPI mount works.\n"
        )
        out = gr.Textbox(label="results.json", lines=24, max_lines=40)
        gr.Button("Run benchmark on GPU").click(_safe_run, outputs=out)
    return demo


def _safe_run() -> str:
    """Never let a crash blank the UI -- surface the real traceback instead."""
    try:
        raw = run_benchmark()
        return json.dumps(json.loads(raw), indent=2)
    except Exception:
        return "BENCHMARK FAILED:\n\n" + traceback.format_exc()


# Mount Gradio onto FastAPI. THIS is the pattern under test. `path="/"` serves the
# UI at the root; FastAPI keeps /api/*. ZeroGPU runs whatever app is launched here.
demo = build_ui()
app = gr.mount_gradio_app(fastapi_app, demo, path="/")

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=7860)
