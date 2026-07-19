"""The LensGuard Space — native Gradio, the fast path end to end.

Run locally:   uv run python app.py      (Gradio on MPS; @spaces.GPU is a no-op)
On the Space:  this file is the entrypoint; ZeroGPU attaches inside generate().

**No FastAPI.** Gradio is the server: mounting Gradio on FastAPI breaks ZeroGPU's
`@spaces.GPU` startup detection (verified, Box 1). Every function below is also an API
endpoint via `api_name=`, which is what makes the React frontend (Box 4b) a skin over
this rather than a rewrite: it calls these same endpoints through `@gradio/client`.

`generate` is wired **directly** to its button — no wrapper between the decorator and
the event, or the startup scan will not find it.

## What this ships, and what it honestly does not

The fast path: see what the model is → edit a product photo → see what the
*un-fine-tuned* model does with the same prompt → reject it into the failure pool and
watch the dataset brief change.

**There are no metric scores here, and the UI says so.** The gate (CLIP/LPIPS/DINO) is
Box 5, and its thresholds must be *derived* from a hand-labelled calibration split
(PRD §5.2.1), never picked. Rendering the placeholder numbers from `.env.example` as a
PASS/FAIL would be real metrics with a fictional bar — the exact failure this product
exists to criticise. An honest gap beats a dishonest number.
"""

from __future__ import annotations

import io
import logging

import gradio as gr

from app.config import settings
from app.data import assets as assets_data
from app.data import calibration, dataset, failures
from app.data.session import normalize_session_id
from app.gpu.generate import EDIT_MODE, MODES, generate  # loads SD 1.5 at import (arch §2.1)
from app.storage.gcs import GCSClient

# Nothing else configured logging, so Python's root logger sat at WARNING and every
# log.info() in this app was silently dropped — the generate timings, the adapter loads,
# the untracked-W&B notice. The Space's container log is stdout/stderr, so route INFO
# there. force=True because Gradio installs its own handlers before this runs.
logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s %(name)s: %(message)s",
    force=True,
)

_MANIFEST = dataset.get_manifest()
_BASELINE = _MANIFEST["baseline_subject"]
_SUBJECT = _MANIFEST["subjects"][_BASELINE]
_REFERENCE_BLOBS = _SUBJECT["image_blobs"]
_REFERENCE_CACHE: dict[str, object] = {}

_NO_GATE_NOTICE = """
> ### ⚠️ Automated scoring is not live yet
> LensGuard's gate (CLIP · LPIPS · DINO) is not built yet, so **no scores are shown
> below**. The thresholds it needs must be *derived* from a hand-labelled calibration
> split — never hand-picked — so showing numbers now would mean real metrics judged
> against an invented bar. That is the exact thing this product exists to argue against,
> so the gap is stated instead of filled.
>
> **What you can judge today** is the comparison: the same prompt through the
> fine-tuned model and through the model that never saw this product.
"""


def _reference_image(blob: str):
    """Fetch a dataset photo. Cached — the dataset never changes."""
    from PIL import Image

    if blob not in _REFERENCE_CACHE:
        _REFERENCE_CACHE[blob] = Image.open(io.BytesIO(GCSClient().download_bytes(blob)))
    return _REFERENCE_CACHE[blob]


def provenance_markdown() -> str:
    """What am I about to trust? Read live — a promotion shows up here."""
    prov = dataset.get_provenance()
    active = prov["active_version"]
    if not active:
        return (
            "### No model has been promoted\n"
            "The registry is empty, so there is nothing to generate with. "
            "(`scripts/promote_baseline.py` ships one.)"
        )
    subject = prov["dataset"]
    return (
        f"### Active model: `{active['model_version']}`\n"
        f"- **Promoted:** {active['promoted_at']}\n"
        f"- **Base model:** `{settings.base_model}`\n"
        f"- **Learned from:** {len(subject['image_blobs'])} photographs of "
        f"*{_BASELINE.replace('_', ' ')}*\n"
        f"- **Caption used:** `{subject['caption']}` — `{subject['identifier_token']}` is a rare "
        f"token carrying almost no prior meaning, so the model binds the *new* concept to it "
        f"rather than polluting a common word.\n\n"
        f"**Four photographs is enough**, and that surprises people. What matters is not how "
        f"many pictures you have but how *different* they are from each other: fifty shots from "
        f"one angle teach the model the object only exists at that angle. Variety beats volume."
    )


def dataset_gallery() -> list:
    return [(_reference_image(b), b.rsplit("/", 1)[-1]) for b in _REFERENCE_BLOBS]


def _public_url(gs_uri: str) -> str:
    """gs://bucket/path -> the public https URL the browser loads directly."""
    return gs_uri.replace("gs://", "https://storage.googleapis.com/")


def produced_gallery() -> list:
    """What the model has already made — including what it got wrong.

    Deliberately unfiltered. A gallery that quietly hides its failures is asking to be
    trusted on faith, which is the opposite of what a quality gate sells.
    """
    rows = assets_data.list_assets(limit=100)
    return [(_public_url(r["image_uri"]), r["prompt"] or "")
            for r in rows if r.get("image_uri")]


def calibration_queue() -> list[dict]:
    """Unlabelled corpus samples, for the owner's blind labelling pass.

    **Returns no scores, ever.** `data/calibration.list_for_labelling()` enforces that at
    the SQL level: a labeller who can see what the machine thought anchors their verdict
    to it, and the threshold derived afterwards is then fitted to the model's opinion of
    itself. The blindness is the method, not a UI preference.

    An operator endpoint, not a product one — hence `api_visibility="undocumented"` below.
    """
    return [
        {
            "sample_id": r["sample_id"],
            "mode": r["mode"] or "",
            "prompt": r["prompt"] or "",
            "image_url": _public_url(r["image_uri"]),
            # The photo this one was edited FROM. Empty for from-scratch, which begins at
            # noise and has no source.
            "source_url": GCSClient().public_url(r["reference_blob"]) if r["reference_blob"] else "",
        }
        for r in calibration.list_for_labelling()
        if r.get("image_uri")
    ]


def calibration_label(
    sample_id: str, verdict: str, failure_vector: str = "", note: str = ""
) -> str:
    """Record one blind verdict. Validation lives in `data/calibration.submit_label`."""
    calibration.submit_label(
        sample_id=sample_id,
        verdict=verdict,
        failure_vector=failure_vector or None,
        note=note or None,
    )
    return f"recorded {verdict} for {sample_id}"


def pick_reference(name: str):
    return _reference_image(name)


def reject_asset(asset_id: str, failure_vector: str, note: str, session_id: str, version: str) -> str:
    if not asset_id:
        return "Generate an asset first — there is nothing to reject yet."
    failures.submit_failure(
        asset_id=asset_id,
        owner_session_id=normalize_session_id(session_id),
        failure_vector=failure_vector,
        model_version=version or "unknown",
        note=note or None,
    )
    return f"Recorded: **{failure_vector}**. The dataset brief below has changed."


def brief_markdown() -> str:
    trends = failures.failure_trends()
    if not trends:
        return "_No rejections logged yet — nothing to request._"
    lines = ["| Failure | Count |", "| --- | --- |"]
    lines += [f"| {t['failure_vector']} | {t['count']} |" for t in trends]
    return "\n".join(lines) + "\n\n---\n\n```\n" + failures.dataset_brief() + "\n```"


with gr.Blocks(title="LensGuard", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# LensGuard\n"
        "**A visual asset quality gate.** A model fine-tuned on four photographs of one "
        "product, editing that product into scenes it has never been in — and a process for "
        "deciding whether the result can be trusted."
    )
    session = gr.BrowserState("")          # the anonymous owner_session_id, in localStorage
    asset_id_state = gr.State("")
    version_state = gr.State("")

    with gr.Tab("The model"):
        gr.Markdown("## What am I about to trust?")
        gr.Markdown(
            "A quality gate that is cagey about its own origins is a contradiction in terms, "
            "so everything the model was allowed to see is shown here, before you use it."
        )
        provenance_md = gr.Markdown()
        gr.Markdown("### The photographs it learned from\n_This is everything._")
        learned_from = gr.Gallery(columns=4, height=240, show_label=False)
        gr.Markdown("### What it has produced\n_Including the ones it got wrong._")
        produced = gr.Gallery(columns=4, height=240, show_label=False)

    with gr.Tab("Generate"):
        gr.Markdown(_NO_GATE_NOTICE)
        with gr.Row():
            with gr.Column():
                reference_picker = gr.Dropdown(
                    choices=_REFERENCE_BLOBS, value=_REFERENCE_BLOBS[0],
                    label="Reference photograph (the real product)",
                )
                reference = gr.Image(type="pil", label="Reference", height=320)
                mode = gr.Radio(
                    choices=MODES, value=EDIT_MODE, label="How should it make the image?",
                    info=(
                        "Edit: keeps the real photo's pose and framing, and changes the scene "
                        "around it — but the photo anchors it, so a big scene change only goes "
                        "so far. From scratch: no photo to copy, so the prompt genuinely places "
                        "the product — and the fine-tune is unmistakable, because the "
                        "un-tuned model has nothing to copy and draws some other object."
                    ),
                )
                prompt = gr.Textbox(
                    label="Put it somewhere new",
                    value=f"{_SUBJECT['caption']} on a rocky mountain ridge at sunrise",
                )
                seed = gr.Number(
                    value=0, label="Seed", precision=0,
                    info=(
                        "The starting random noise. Same seed + same prompt = the same image "
                        "every time; change it to re-roll. It is NOT a quality dial. Both "
                        "images below share this seed — that is what makes the comparison "
                        "fair: they start from identical noise, so any difference is the "
                        "fine-tune and not the dice."
                    ),
                )
                go = gr.Button("Generate", variant="primary")
                gr.Markdown(
                    f"_Editing at denoise strength {settings.denoise_strength}, "
                    f"{settings.generate_steps} steps, guidance {settings.guidance_scale}. "
                    f"The image takes a second or two on the Space — the honest wait is the "
                    f"shared GPU's queue._"
                )
            with gr.Column():
                with gr.Row():
                    asset_out = gr.Image(label="LensGuard (fine-tuned on this product)", height=320)
                    comparison_out = gr.Image(label="Base SD 1.5 (never saw this product)", height=320)
                version_out = gr.Textbox(label="Model version used", interactive=False)
                gr.Markdown(
                    "**Same prompt. Same seed. Same sampler.** The only difference between "
                    "these two images is the fine-tune."
                )

        gr.Markdown("### Not good enough? Say why.")
        gr.Markdown(
            "Rejections are the point. Individually they are noise; in aggregate they become a "
            "specification for the people holding the camera."
        )
        with gr.Row():
            failure_vector = gr.Radio(
                choices=sorted(failures.FAILURE_VECTORS),
                value="GEOMETRY_DISTORTION", label="What was wrong?",
            )
            note = gr.Textbox(label="Note (optional)")
        reject = gr.Button("Reject asset to failure pool", variant="stop")
        reject_status = gr.Markdown()

    with gr.Tab("Failure pool"):
        gr.Markdown(
            "## The loop closing\n"
            "Every rejection, grouped by reason and ranked — then written out as a plain-English "
            "request to whoever produces the training images. **This is the part that is not a "
            "demo of AI, but of a working process.**"
        )
        refresh = gr.Button("Refresh")
        brief_md = gr.Markdown()

    # --- wiring -------------------------------------------------------------------
    # `api_name` is the public contract Box 4b's React calls through @gradio/client, so
    # it is set deliberately on the endpoints that ARE the product, and every internal
    # refresh is marked api_visibility="private". Left to itself Gradio names every
    # event, producing a surface with `brief_markdown_1` and `pick_reference_1` in it —
    # a frontend should not have to guess which of those is real.
    # (Gradio 6: api_name is str|None. `api_name=False` does NOT hide an endpoint here,
    #  it names it "false". Visibility moved to api_visibility.)
    demo.load(normalize_session_id, inputs=session, outputs=session, api_visibility="private")
    demo.load(provenance_markdown, outputs=provenance_md, api_name="provenance")
    demo.load(dataset_gallery, outputs=learned_from, api_name="dataset")
    demo.load(produced_gallery, outputs=produced, api_name="produced")
    demo.load(brief_markdown, outputs=brief_md, api_name="brief")
    demo.load(pick_reference, inputs=reference_picker, outputs=reference, api_visibility="private")

    reference_picker.change(pick_reference, inputs=reference_picker, outputs=reference,
                            api_visibility="private")

    # generate is @spaces.GPU and is wired DIRECTLY here. Do not interpose a wrapper:
    # indirection hides the decorator from ZeroGPU's startup scan (a real Box-1 failure).
    go.click(
        generate,
        inputs=[prompt, reference, mode, session, seed],
        outputs=[asset_out, comparison_out, version_out, asset_id_state],
        api_name="generate",
    ).then(produced_gallery, outputs=produced, api_visibility="private")

    reject.click(
        reject_asset,
        inputs=[asset_id_state, failure_vector, note, session, version_out],
        outputs=reject_status,
        api_name="reject",
    ).then(brief_markdown, outputs=brief_md, api_visibility="private")

    refresh.click(brief_markdown, outputs=brief_md, api_visibility="private")

    # --- calibration (Box 5): operator endpoints, deliberately with NO UI ---------------
    # gr.api registers a callable endpoint without components, so these never appear as a
    # tab a visitor could label through. Only the owner labels the corpus — unvetted
    # labels would move the bar the whole product rests on. `undocumented` keeps them out
    # of the public API listing while the React dev-only /calibrate route can still call
    # them. The real safeguard is not obscurity: the derivation is frozen to a versioned
    # artifact, so labels arriving later cannot move a shipped threshold.
    gr.api(calibration_queue, api_name="calibration_queue", api_visibility="undocumented")
    gr.api(calibration_label, api_name="calibration_label", api_visibility="undocumented")


if __name__ == "__main__":
    demo.launch()
