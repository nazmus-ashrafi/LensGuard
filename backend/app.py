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

**Scores are shown. The verdict is not.** Box 5 derived the thresholds from 97 blind human
labels and then validated them once on a held-out split — where they failed (Youden's
J = -0.052, no better than chance). So every generation is scored and every score is shown
beside its derived threshold, but no PASS/FAIL is claimed and no asset is blocked.

The thresholds were not re-tuned to rescue that result; re-fitting after seeing the
held-out split is the failure the split exists to prevent. The Calibration tab shows the
whole derivation, including the part that did not work. A measured failure stated plainly
is worth more than a green badge nobody can defend.
"""

from __future__ import annotations

import io
import logging

import gradio as gr

from app.config import settings
from app.data import assets as assets_data
from app.data import calibration, dataset, failures, verdicts
from app.data.session import normalize_session_id
from app.evaluation import artifact, gate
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
log = logging.getLogger(__name__)

_MANIFEST = dataset.get_manifest()
_BASELINE = _MANIFEST["baseline_subject"]
_SUBJECT = _MANIFEST["subjects"][_BASELINE]
_REFERENCE_BLOBS = _SUBJECT["image_blobs"]
_REFERENCE_CACHE: dict[str, object] = {}

_UNGATED_NOTICE = """
> ### Scores are measured. The gate is not enforced — on purpose.
> Every image below is scored on CLIP and DINO, and each score is shown next to the
> threshold derived from **97 blind human labels**. But no PASS/FAIL verdict is claimed and
> **nothing is blocked**, because the gate failed its own held-out validation
> (Youden's J = **-0.052**, i.e. no better than chance on data it had not seen).
>
> We did not re-tune the thresholds to fix that. Re-fitting after seeing the held-out
> result is precisely the self-deception the held-out split exists to prevent. A gate that
> cannot demonstrate it discriminates has not earned the right to decide anything — so it
> measures, shows its work, and withholds the verdict. See **Calibration** for the evidence.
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


def produced_provenance() -> list[dict]:
    """Every asset with everything the ledger knows about it.

    Box 6. `produced` returns an image and a caption because a Gradio Gallery consumes it,
    and its shape is deliberately left alone — this is the additive endpoint that carries
    what a provenance view actually needs.

    Before this existed the React table showed dashes over data that was **recorded but
    unreachable**: every live generation is scored, and some carry a rejection with a tag and
    a note, all sitting in BigQuery with no way out. "Not measured" and "not exposed" are
    different claims, and the UI was making the wrong one.

    NULL still means NULL: an asset nobody judged has no verdict, and that is rendered as
    unjudged rather than filled in.
    """
    return [
        {
            "asset_id": r["asset_id"],
            "image_url": _public_url(r["image_uri"]),
            "prompt": r["prompt"] or "",
            "model_version": r["model_version"] or "",
            "created_at": r["created_at"].isoformat() if r["created_at"] else "",
            "mode": r["mode"],
            "denoise_strength": r["denoise_strength"],
            "clip_score": r["clip_score"],
            "dino_score": r["dino_score"],
            "lpips_score": r["lpips_score"],
            # "live_generation" (scored in the GPU borrow) or "calibration_corpus" (scored
            # offline when registered into the corpus). Named rather than blended, so the UI
            # can say where a number came from.
            "score_source": r["score_source"],
            "calibration_split": r["calibration_split"] or "",
            # What the MACHINE decided. NULL on every row: the gate is derived, not enforced.
            "gate_passed": r["gate_passed"],
            # A LIVE human verdict: someone judging an asset the product served them.
            "verdict": r["verdict"],
            "failure_vector": r["failure_vector"] or "",
            "note": r["note"] or "",
            "scores_were_blind": r["scores_were_blind"],
            "judged_at": r["judged_at"].isoformat() if r["judged_at"] else "",
            # A BLIND calibration label on the same image, from the corpus the thresholds
            # were fitted to. Kept in its own fields: it is a different protocol and a
            # different population, and merging the two would misrepresent both.
            "calibration_verdict": r["calibration_verdict"],
            "calibration_failure_vector": r["calibration_failure_vector"] or "",
            "calibration_note": r["calibration_note"] or "",
        }
        for r in assets_data.list_assets_with_verdicts(limit=200)
        if r.get("image_uri")
    ]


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
    """Reject an asset. Kept as its own endpoint because this Gradio UI's button calls it.

    Box 6: writes through `verdicts.submit_verdict` rather than to `failure_pool`, so a
    rejection and an acceptance land in the same table. `scores_were_blind=False` because
    this UI shows the scores above the reject button — the verdict is anchored to the
    machine's opinion, and recording it as blind would poison a future derivation.
    """
    if not asset_id:
        return "Generate an asset first — there is nothing to reject yet."
    verdicts.submit_verdict(
        asset_id=asset_id,
        verdict="REJECT",
        owner_session_id=normalize_session_id(session_id),
        failure_vector=failure_vector,
        note=note or None,
        scores_were_blind=False,
    )
    return f"Recorded: **{failure_vector}**. The dataset brief below has changed."


def submit_verdict(
    asset_id: str,
    verdict: str,
    failure_vector: str = "",
    note: str = "",
    session_id: str = "",
    scores_were_blind: bool = True,
) -> str:
    """Record a human verdict — accept or reject — on a served asset.

    One endpoint for both outcomes, because they are the same decision. Validation lives in
    `data/verdicts.submit_verdict`; this is the boundary that unwraps Gradio's empty strings
    into the NULLs the table expects.

    `scores_were_blind` defaults to True and the React client sends it explicitly: that flow
    hides CLIP and DINO until the visitor has decided, which is what makes these verdicts
    eligible as evidence for a future threshold derivation.
    """
    if not asset_id:
        return "No asset to judge yet."
    verdicts.submit_verdict(
        asset_id=asset_id,
        verdict=verdict,
        owner_session_id=normalize_session_id(session_id),
        failure_vector=failure_vector or None,
        note=note or None,
        scores_were_blind=scores_were_blind,
    )
    return f"recorded {verdict} for {asset_id}"


_METRIC_MEANING = {
    "clip": ("Does the image match the prompt?",
             "Blind to identity — a beautiful photo of the *wrong* duck scores well here."),
    "dino": ("Is it still the same product?",
             "Blind to the prompt — our duck in completely the wrong scene scores well here."),
}


def scores_markdown(scores: dict | None) -> str:
    """Each measured score beside its derived threshold, with no verdict attached.

    The comparison to the threshold is shown because it is informative, and labelled
    'above'/'below' rather than PASS/FAIL because the gate is not promoted. The distinction
    is the whole point: we are reporting a measurement and its reference bar, not issuing a
    judgement we cannot defend.
    """
    if not scores:
        return ""
    thresholds = {"clip": settings.clip_threshold, "dino": settings.dino_threshold}
    lines = ["| Metric | Score | Derived threshold | | What it measures |",
             "| --- | --- | --- | --- | --- |"]
    for name in gate.GATED_METRICS:
        score, threshold = scores.get(name), thresholds[name]
        if score is None:
            continue
        where = "above" if score >= threshold else "below"
        question, blindspot = _METRIC_MEANING[name]
        lines.append(
            f"| **{name.upper()}** | {score:.4f} | {threshold:.4f} | {where} | "
            f"{question} {blindspot} |"
        )
    lines.append("")
    lines.append(
        "_No overall verdict is shown, and nothing was blocked. The thresholds above are "
        "real — derived from 97 blind human labels — but they failed held-out validation, "
        "so they are shown for reference and not enforced. See **Calibration**._"
    )
    lines.append(
        "_LPIPS is not measured here: it needs torchvision, which is not installed on the "
        "Space, and it gates nothing. Not measured is not the same as zero._"
    )
    return "\n".join(lines)


def calibration_markdown() -> str:
    """The calibration tab: how the bar was set, and why it is not being enforced.

    Every number is read from the frozen artifact rather than recomputed, so this page
    cannot drift away from what was actually derived.
    """
    art = artifact.load()
    if art is None:
        return "_No derivation has been run yet._"

    cal, held = art["calibration"], art["heldout"]

    def pct(rate: dict) -> str:
        if rate["estimate"] is None:
            return "n/a"
        return (f"{rate['estimate']:.0%} "
                f"(95% CI {rate['ci_low']:.0%}–{rate['ci_high']:.0%}, "
                f"n={rate['n']})")

    out = [
        "## How the bar was set",
        "",
        "A threshold nobody can trace back to a judgement is just a constant in a config "
        "file. So every image in a 97-sample corpus was labelled **blind** — the labeller "
        "never saw a score, because a verdict made while looking at `DINO 0.83` is anchored "
        "to the machine's opinion and would make the derived threshold circular.",
        "",
        f"**Criterion:** {art['criterion']}.",
        "",
        "### The corpus",
        "",
        "| Split | Accepted | Rejected | Used for |",
        "| --- | --- | --- | --- |",
        f"| CALIBRATION | {cal['sensitivity']['n']} | {cal['specificity']['n']} | "
        f"fitting the thresholds |",
        f"| HELD-OUT | {held['sensitivity']['n']} | {held['specificity']['n']} | "
        f"validating them, once |",
        "",
        "The split was assigned at registration, **before any labelling**, and stored — so "
        "it could not be reshaped once the outcomes were visible.",
        "",
        "### The thresholds it produced",
        "",
        "| Metric | Threshold |",
        "| --- | --- |",
    ]
    out += [f"| {m.upper()} | {v:.4f} |" for m, v in art["thresholds"].items()]
    out += [
        "",
        "### What happened when we tested them on data they had never seen",
        "",
        "| | Fitted (calibration) | **Held-out** |",
        "| --- | --- | --- |",
        f"| Agreement with human | {pct(cal['agreement'])} | **{pct(held['agreement'])}** |",
        f"| Sensitivity (passes what humans liked) | {pct(cal['sensitivity'])} | "
        f"{pct(held['sensitivity'])} |",
        f"| Specificity (catches what humans rejected) | {pct(cal['specificity'])} | "
        f"{pct(held['specificity'])} |",
        f"| **Youden's J** | **{cal['youden_j']:+.3f}** | **{held['youden_j']:+.3f}** |",
        "",
        "> ### 🔴 The gate is NOT enforced",
        f"> Held-out Youden's J came out at **{held['youden_j']:+.3f}**. J is sensitivity + "
        f"specificity − 1, so **zero means no discrimination at all** — and this is below "
        f"zero. On images it had not seen, this gate does not separate good from bad.",
        ">",
        f"> Accuracy would have flattered it: because the corpus is "
        f"{held['majority_baseline_agreement']:.0%} rejects, a rule that simply answered "
        f"REJECT every time would score "
        f"{held['majority_baseline_agreement']:.0%} agreement. That is why J is the number "
        f"quoted here and not accuracy.",
        ">",
        "> **We did not re-tune the thresholds to fix this.** Re-fitting after seeing the "
        "held-out result is exactly the self-deception the held-out split exists to prevent. "
        "The scores are computed and shown; the verdict is withheld until a derivation "
        "actually validates.",
        "",
        "### Known limitations",
        "",
    ]
    out += [f"- {limitation}" for limitation in art["limitations"]]
    out += [
        "",
        f"_Frozen artifact: `{artifact.ARTIFACT_BLOB}`, derived {art['created_at'][:10]}._",
    ]
    return "\n".join(out)


def calibration_report() -> dict:
    """The frozen calibration artifact, for clients that render their own view of it.

    The Gradio tab renders markdown; React draws the score distributions and needs the
    per-sample numbers. Both read the same frozen file, so the two surfaces cannot disagree
    about what was derived.
    """
    return artifact.load() or {}


def calibration_corpus() -> list[dict]:
    """The labelled corpus as images, so the thresholds' provenance can be checked.

    Carries only recorded facts — image, prompt, verdict, failure tag. Everything derived
    (gate outcome, agreement) stays in the frozen artifact, and the client joins the two on
    `sample_id`. That split is why adding this gallery required no re-derivation.
    """
    return [
        {
            "sample_id": r["sample_id"],
            "mode": r["mode"] or "",
            "prompt": r["prompt"] or "",
            "split": r["split"],
            "verdict": r["verdict"],
            "failure_vector": r["failure_vector"] or "",
            "image_url": _public_url(r["image_uri"]),
        }
        for r in calibration.corpus_gallery()
        if r.get("image_uri")
    ]


def brief_markdown() -> str:
    """The rejection distribution and the request it implies.

    Box 6: reads `asset_verdicts` rather than `failure_pool`, so accepts and rejects live in
    one table. The trend is deduplicated per asset (latest verdict wins), which means a
    visitor clicking reject twice cannot inflate the specification handed to whoever produces
    the training images. The historical `failure_pool` rows were copied across, so the
    numbers here did not move when the source did.
    """
    trends = verdicts.rejection_trends()
    if not trends:
        return "_No rejections logged yet — nothing to request._"
    lines = ["| Failure | Count |", "| --- | --- |"]
    lines += [f"| {t['failure_vector']} | {t['count']} |" for t in trends]
    return "\n".join(lines) + "\n\n---\n\n```\n" + failures.dataset_brief(trends) + "\n```"


with gr.Blocks(title="LensGuard") as demo:
    gr.Markdown(
        "# LensGuard\n"
        "**A visual asset quality gate.** A model fine-tuned on four photographs of one "
        "product, editing that product into scenes it has never been in — and a process for "
        "deciding whether the result can be trusted."
    )
    session = gr.BrowserState("")          # the anonymous owner_session_id, in localStorage
    version_state = gr.State("")

    # ⚠️ NOT gr.State. A State's value is session-side and serialises as `null` over the
    # API, so any client calling /generate through @gradio/client got null here — which is
    # why React's reject panel (gated on assetId) never appeared. Hidden components carry
    # their values across the API boundary; State does not.
    #
    # generate returns raw scores rather than markdown, because React formats its own; the
    # Gradio UI renders them in a .then() below.
    asset_id_state = gr.Textbox(visible=False)
    scores_state = gr.JSON(visible=False)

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
        gr.Markdown(_UNGATED_NOTICE)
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
                scores_md = gr.Markdown()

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

    with gr.Tab("Calibration"):
        calibration_md = gr.Markdown()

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
    demo.load(calibration_markdown, outputs=calibration_md, api_name="calibration")
    demo.load(pick_reference, inputs=reference_picker, outputs=reference, api_visibility="private")

    reference_picker.change(pick_reference, inputs=reference_picker, outputs=reference,
                            api_visibility="private")

    # generate is @spaces.GPU and is wired DIRECTLY here. Do not interpose a wrapper:
    # indirection hides the decorator from ZeroGPU's startup scan (a real Box-1 failure).
    go.click(
        generate,
        inputs=[prompt, reference, mode, session, seed],
        outputs=[asset_out, comparison_out, version_out, asset_id_state, scores_state],
        api_name="generate",
    ).then(
        scores_markdown, inputs=scores_state, outputs=scores_md, api_visibility="private"
    ).then(produced_gallery, outputs=produced, api_visibility="private")

    reject.click(
        reject_asset,
        inputs=[asset_id_state, failure_vector, note, session, version_out],
        outputs=reject_status,
        api_name="reject",
    ).then(brief_markdown, outputs=brief_md, api_visibility="private")

    refresh.click(brief_markdown, outputs=brief_md, api_visibility="private")

    # --- calibration (Box 5) ------------------------------------------------------------
    # Two kinds of endpoint, and the difference is the security boundary.
    #
    # READ: the derivation's provenance. Public, and meant to be — a gate that will not show
    # how its bar was set is asking to be trusted on faith.
    #
    # WRITE: blind labelling. Registered ONLY where the owner runs the app. These write to
    # the corpus the thresholds are fitted to, so on the public Space they would be a way
    # for anyone to inject labels into the evidence a future derivation depends on.
    # `undocumented` is obscurity, not a control; not registering them at all is a control.
    # Public, unlike the two below: the derivation's provenance is a thing visitors are
    # meant to read, and it is immutable.
    gr.api(calibration_report, api_name="calibration_report")

    # Box 6. Public and a WRITE, unlike the calibration-labelling endpoints, and the
    # difference is what it can corrupt: this records an opinion about an asset the product
    # served, which is what the failure loop is for. It cannot touch the frozen corpus the
    # thresholds were derived from, so a bad-faith caller adds noise to a dataset brief
    # rather than moving a shipped threshold.
    gr.api(submit_verdict, api_name="submit_verdict")

    # Read-only, and additive: `produced` keeps its shape because this UI's Gallery consumes
    # it. This is what a provenance view needs and `produced` cannot carry.
    gr.api(produced_provenance, api_name="produced_provenance")
    gr.api(calibration_corpus, api_name="calibration_corpus")

    if settings.calibration_labelling_enabled:
        gr.api(calibration_queue, api_name="calibration_queue", api_visibility="undocumented")
        gr.api(calibration_label, api_name="calibration_label", api_visibility="undocumented")
        log.warning(
            "calibration labelling endpoints ARE REGISTERED — owner-only, never the Space"
        )


if __name__ == "__main__":
    # ssr_mode=False: Gradio 6 defaults to putting a Node SSR proxy in front of Python
    # ("Running on ... with SSR ⚡ (Node proxy -> Python :7861)"). Measured on the Space:
    # roughly 1 request in 5 succeeded at the edge while the Python app was healthy and its
    # logs were clean — the signature of the proxy failing, not the app. We gain nothing
    # from server-side rendering: this Space is an API backend for the React SPA plus a
    # plain Gradio UI, neither of which needs it.
    #
    # theme moves here because Gradio 6 deprecated passing it to the Blocks constructor.
    demo.launch(theme=gr.themes.Soft(), ssr_mode=False)
