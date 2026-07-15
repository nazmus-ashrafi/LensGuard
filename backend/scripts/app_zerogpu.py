"""ZeroGPU benchmark harness — pure Gradio (push as `app.py`).

The mount-verification test (architecture 1.1) came back NEGATIVE:
`gr.mount_gradio_app` (FastAPI wrapping Gradio) breaks ZeroGPU's `@spaces.GPU`
startup detection -- "No @spaces.GPU function detected during startup". So this is
a native Gradio app, which is the only pattern ZeroGPU supports. The real backend
follows the same rule: everything is a Gradio function; there is no FastAPI mount.

Two things the failed first attempt taught us, both fixed here:
  - The @spaces.GPU function is wired DIRECTLY to the button (last time it was
    hidden behind a wrapper, which the startup scan couldn't see).
  - No self-run uvicorn -- `demo.launch()` is the single launch path (the earlier
    uvicorn.run fought the Space's own launcher over port 7860).

Downloads happen at import (startup, CPU, unmetered); the GPU is borrowed only for
the sweep. This is a throwaway spike -- deleted once the numbers are read.
"""

from __future__ import annotations

import json
import traceback

import gradio as gr
import spaces

import benchmark as bench

RESULTS = "results.json"

# --- Startup (CPU, unmetered): download weights + dataset ONCE, before any GPU. --
print("Startup: prefetching weights and dataset (no GPU held)…", flush=True)
IMAGES = bench.gpu_prefetch_and_images(5)
print(f"Startup complete: {len(IMAGES)} images ready.", flush=True)


@spaces.GPU(duration=120)
def run_benchmark():
    """Run the lean sweep on a borrowed GPU. Wired directly to the button so the
    ZeroGPU startup scan sees the decorator. Returns (json_text, gallery). Errors
    are returned, never raised, so a failure surfaces its traceback, not a blank UI.

    The gallery is the eye test: the reference photo beside the LCM 4- and 8-step
    edits, so we can judge whether few-step output is acceptable -- a call no timing
    number can make.
    """
    import torch

    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        results = bench.lean_gpu_sweep(device, IMAGES, RESULTS)

        gallery = [(IMAGES[0], "reference (input)")]
        for rec in results.records:
            if rec.get("kind") == "img2img":
                path = bench.OUT_DIR / rec["image"]
                if path.exists():
                    gallery.append((str(path), f"LCM {rec['steps']} steps · {rec['seconds']}s"))

        return json.dumps({"env": results.env, "records": results.records}, indent=2), gallery
    except Exception:
        return "BENCHMARK FAILED:\n\n" + traceback.format_exc(), []


with gr.Blocks(title="LensGuard ZeroGPU benchmark") as demo:
    gr.Markdown(
        "# LensGuard — ZeroGPU benchmark spike\n"
        "Throwaway. Click **Run** to profile the GPU and see the edits (lean sweep, "
        "~1 run of quota)."
    )
    run_btn = gr.Button("Run benchmark on GPU")
    gallery = gr.Gallery(
        label="reference vs generated — the eye test", columns=3, height=420, object_fit="contain"
    )
    out = gr.Textbox(label="results.json", lines=20, max_lines=40)
    run_btn.click(run_benchmark, outputs=[out, gallery])

demo.launch()
