"""The three measurements. Established implementations from the hub — never hand-rolled.

    clip   — does the image match the PROMPT?     cosine(image_embed, text_embed), higher better
    siglip — the same question, stronger model    cosine(image_embed, text_embed), higher better
    dino   — is it still the SAME PRODUCT?        cosine(image_embed, reference_embed), higher better
    lpips  — how far from the source image?       perceptual distance, LOWER better

Each answers a question the others are blind to, which is why the gate needs more than one:
a gorgeous photo of the *wrong* duck scores well on CLIP; a perfect duck in the *wrong
scene* scores well on DINO.

**Models load lazily and stay cached for the process; `release()` frees them.** They are
small (~0.09GB total) and loading costs seconds, so reloading per image would dominate the
cost of scoring a 100-image corpus. `release()` matters where memory is borrowed rather
than owned; on a local machine scoring a corpus, staying cached is the right default.

⚠️ **`lpips` is imported inside its function, never at module scope.** It depends on
torchvision, which is NOT installed on the Space. A top-level import would make this module
unimportable there and take the whole app down with it.

⚠️ **Both processors pin `backend="pil"`, and that is load-bearing twice over.**

*It keeps the app alive.* transformers picks a torchvision-backed image processor by
default, so `AutoImageProcessor.from_pretrained(...)` raised ImportError on the Space and
— because these are warmed at import — took the whole app down on deploy. Measured, not
guessed: that is exactly how it failed.

*It keeps the numbers comparable.* Without the pin, the same image is preprocessed by
torchvision locally (where it is installed) and by PIL on the Space — two resize paths, two
slightly different scores, one shared set of thresholds. Measured delta is tiny (DINO 7e-6,
CLIP 1.3e-5, far below any distance that matters here), which is why the frozen corpus did
not need rescoring. But "tiny today" is not a property to leave to chance in the one module
whose entire job is producing comparable numbers.
"""

from __future__ import annotations

import gc
import io
import logging
import warnings
from contextlib import contextmanager, redirect_stdout

import numpy as np
import torch
from PIL import Image

from lensguard.config import settings

log = logging.getLogger(__name__)

_clip: tuple | None = None
_siglip: tuple | None = None
_dino: tuple | None = None
_lpips = None


@contextmanager
def quiet_checkpoint_reports():
    """Silence transformers' *load-time* metadata reports. Nothing else.

    Two of our three checkpoints print an alarming-looking table every time they load, and
    both are understood:

    * **DINO** has no pooler, so a MISSING-params report names `pooler.dense.*` as "newly
      initialized". We read the CLS token precisely because the pooler is random — see
      `dino_score`. Nothing downstream touches it.
    * **SigLIP** carries CLIP's `bos_token_id` / `eos_token_id` (49406, 49407) in its config,
      outside its own 0-31999 vocabulary. Its text path does not use them, and the metric
      was verified by measurement — the numbers are in `siglip_score`.

    Left visible, these land in the middle of `bake-off`'s narration and tell a user their
    scores may be garbage, which has been measured to be false. Suppressing something known
    and documented is not the same as hiding a failure: this is scoped to model *loading*,
    inference is untouched, and a genuinely new warning still surfaces where the work
    happens.
    """
    from transformers.utils import logging as hf_logging  # noqa: PLC0415

    previous = hf_logging.get_verbosity()
    hf_logging.set_verbosity_error()
    try:
        yield
    finally:
        hf_logging.set_verbosity(previous)


def _device() -> str:
    """Where to run. `auto` picks the best available, which is the shipped default.

    Resolved at use rather than at import so a machine's hardware is read when it matters,
    and so the answer follows an explicitly configured device when one is set.
    """
    if settings.device != "auto":
        return settings.device
    if torch.cuda.is_available():
        return "cuda"
    # Apple Silicon. Checked before cpu because it is roughly an order of magnitude faster
    # for these models, and scoring a whole corpus is the one place that shows.
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _load_clip():
    global _clip
    if _clip is None:
        from transformers import CLIPModel, CLIPProcessor

        log.info("loading CLIP: %s@%s", settings.clip_model, settings.clip_model_revision)
        with quiet_checkpoint_reports():
            model = CLIPModel.from_pretrained(
                settings.clip_model, revision=settings.clip_model_revision
            ).to(_device()).eval()
            _clip = (
                model,
                CLIPProcessor.from_pretrained(
                    settings.clip_model,
                    revision=settings.clip_model_revision,
                    backend="pil",
                ),
            )
    return _clip


def _load_siglip():
    global _siglip
    if _siglip is None:
        from transformers import AutoProcessor, SiglipModel

        log.info(
            "loading SigLIP: %s@%s",
            settings.siglip_model,
            settings.siglip_model_revision,
        )
        with quiet_checkpoint_reports():
            model = SiglipModel.from_pretrained(
                settings.siglip_model, revision=settings.siglip_model_revision
            ).to(_device()).eval()
        # `backend="pil"` for the same two reasons CLIP pins it: torchvision may be absent,
        # and two preprocessing paths would produce two slightly different scores against
        # one shared threshold.
        _siglip = (
            model,
            AutoProcessor.from_pretrained(
                settings.siglip_model,
                revision=settings.siglip_model_revision,
                backend="pil",
            ),
        )
    return _siglip


# DINO ViT-S/16's preprocessing, read from its own preprocessor_config.json rather than
# assumed: resize to 224x224 bilinear, scale to [0,1], normalise by ImageNet statistics.
# There is no crop step for this checkpoint.
_DINO_SIZE = 224
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def _to_dino_tensor(image: Image.Image) -> torch.Tensor:
    """PIL -> (1,3,224,224), normalised exactly as `AutoImageProcessor` would.

    Hand-rolled for the same reason `_to_lpips_tensor` is: **transformers' image processors
    are gated behind torchvision, which is not installed on the Space.** `AutoImageProcessor`
    there is a stub that raises on any attribute access — before it ever reads a `backend=`
    argument — so the class cannot be talked out of it. Since these models warm at import,
    that ImportError took the entire app down on deploy. Twice.

    This is preprocessing, not a metric: the measurement is still DINO's, and
    `test_metrics.py` pins this to the real processor's output so it cannot silently drift.
    """
    array = np.asarray(
        image.convert("RGB").resize((_DINO_SIZE, _DINO_SIZE), Image.BILINEAR),
        dtype=np.float32,
    ) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
    mean = torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1)
    return ((tensor - mean) / std).to(_device())


def _load_dino():
    global _dino
    if _dino is None:
        from transformers import AutoModel

        log.info("loading DINO: %s@%s", settings.dino_model, settings.dino_model_revision)
        with quiet_checkpoint_reports():
            _dino = AutoModel.from_pretrained(
                settings.dino_model, revision=settings.dino_model_revision
            ).to(_device()).eval()
    return _dino


def _load_lpips():
    global _lpips
    if _lpips is None:
        import lpips as lpips_pkg  # noqa: PLC0415 — see module docstring: torchvision

        log.info("loading LPIPS: %s", settings.lpips_net)
        # The lpips package announces itself with bare `print()` calls ("Setting up
        # [LPIPS] perceptual loss...", "Loading model from: ...") and triggers two
        # torchvision deprecation warnings from inside its own constructor. None of it is
        # actionable by our user, and all of it lands mid-narration during `bake-off`.
        #
        # Scoped to construction, so anything that fails still fails loudly: an error is an
        # exception, not a print.
        with warnings.catch_warnings(), redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore", UserWarning)
            _lpips = lpips_pkg.LPIPS(net=settings.lpips_net).to(_device()).eval()
    return _lpips


def warm() -> None:
    """Load the gated metrics' models now, so a GPU borrow never pays for it.

    For the request path (`gpu/generate.py`), which imports this at startup. The models are
    ~0.09GB together, and the scarce resource on ZeroGPU is the visitor's daily *seconds* —
    reloading a cached checkpoint inside every borrow would spend their quota on a file
    read, which is the same reason the 4GB base model loads at import.

    LPIPS is deliberately not warmed: it needs torchvision, absent on the Space, and it
    gates nothing.
    """
    _load_clip()
    _load_dino()


def release() -> None:
    """Drop the cached models.

    For batch work that scores and then moves on — `scripts/build_calibration_corpus.py`.
    **Not** for the request path: see `warm()`.
    """
    global _clip, _dino, _lpips, _siglip
    _clip = _dino = _lpips = _siglip = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a / a.norm(dim=-1, keepdim=True)
    b = b / b.norm(dim=-1, keepdim=True)
    return float((a @ b.T).squeeze().item())


@torch.no_grad()
def clip_score(image: Image.Image, prompt: str) -> float:
    """Agreement between the image and the prompt. Higher is better.

    Blind to identity: a beautiful photograph of a *different* duck in the requested scene
    scores highly here. DINO is what catches that.
    """
    model, processor = _load_clip()
    inputs = processor(text=[prompt], images=image, return_tensors="pt", padding=True)
    inputs = {k: v.to(_device()) for k, v in inputs.items()}
    out = model(**inputs)
    return _cosine(out.image_embeds, out.text_embeds)


@torch.no_grad()
def dino_score(image: Image.Image, reference: Image.Image) -> float:
    """Subject identity against the reference photo. Higher is better.

    Self-supervised features key on the object rather than the background, which is what
    makes this survive a scene change — the whole point of the product. Blind to the
    prompt: our duck in the wrong scene still scores highly. CLIP is what catches that.
    """
    model = _load_dino()
    inputs = {"pixel_values": torch.cat([_to_dino_tensor(image), _to_dino_tensor(reference)])}

    # ⚠️ CLS token from last_hidden_state — NOT pooler_output. Loading this checkpoint warns
    # "those params were newly initialized because missing from the checkpoint": the pooler
    # is RANDOM. Using it would produce a confident-looking number built on noise. Measured
    # sanity check with the CLS token: duck vs another duck photo 0.80, duck vs a different
    # product 0.14 — it is reading real features.
    embeds = model(**inputs).last_hidden_state[:, 0]
    return _cosine(embeds[0:1], embeds[1:2])


@torch.no_grad()
def siglip_score(image: Image.Image, prompt: str) -> float:
    """Agreement between the image and the prompt. Higher is better.

    Asks the same question as CLIP with a better-trained model — SigLIP is trained with a
    sigmoid loss rather than a softmax over in-batch negatives, which makes it stronger at
    fine-grained image–text agreement. It is **not** an answer to a different question: it
    shares CLIP's blind spot exactly, and scores a beautiful photo of the wrong subject in
    the right scene just as highly.

    That is precisely why it is worth measuring here. Our own corpus found CLIP nearly
    blind to prompt drift (J = 0.121) — the failure mode it is universally assumed to
    catch. Whether a stronger model in the same family fixes that, or reproduces it, is a
    question this tool exists to answer rather than assume.

    ⚠️ Padding is `max_length`, which SigLIP requires — its text tower is trained at a fixed
    64-token length and the processor's default padding produces different embeddings.

    ⚠️ **Loading this checkpoint warns that `bos_token_id` / `eos_token_id` (49406, 49407)
    fall outside its 0–31999 vocabulary, and "may result in unexpected behavior".** Those
    are CLIP's special-token ids, carried into SigLIP's `config.json` upstream; SigLIP's
    text path does not use them. Verified rather than assumed, on a real corpus image:

        a photograph of a rubber duck toy   +0.129
        a yellow rubber duck                +0.115
        a chocolate cake                    -0.024
        a city skyline at night             -0.066

    The metric separates matching from non-matching prompts cleanly, and more sharply than
    CLIP does on the same image (0.35 / 0.33 vs 0.19 / 0.14). The warning is stale metadata,
    not a broken text tower. It is left visible rather than silenced: suppressing library
    warnings inside the compute path is how a real one goes unnoticed later.
    """
    model, processor = _load_siglip()
    inputs = processor(
        text=[prompt], images=image, return_tensors="pt", padding="max_length"
    )
    inputs = {k: v.to(_device()) for k, v in inputs.items()}
    out = model(**inputs)
    return _cosine(out.image_embeds, out.text_embeds)


def _to_lpips_tensor(image: Image.Image, size: int) -> torch.Tensor:
    """PIL -> (1,3,H,W) in [-1,1]. Done by hand because torchvision may not be installed."""
    arr = np.asarray(image.convert("RGB").resize((size, size)), dtype=np.float32) / 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return (t * 2.0 - 1.0).to(_device())


@torch.no_grad()
def lpips_score(image: Image.Image, reference: Image.Image) -> float:
    """Perceptual distance from the reference. LOWER is better.

    **Reported, not gated** — see `gate.py`. It measures distance to a *source*, which is a
    real question when editing a photo and close to meaningless when generating from
    scratch. Requires torchvision, so it runs offline, not on the Space.
    """
    net = _load_lpips()
    size = settings.resolution
    return float(net(_to_lpips_tensor(image, size), _to_lpips_tensor(reference, size)).item())


def score_all(
    image: Image.Image,
    prompt: str,
    subject_reference: Image.Image,
    source_image: Image.Image | None = None,
) -> dict[str, float | None]:
    """Every measurement we can make for this image.

    **The two references are different things, and conflating them was a bug worth naming:**

    - `subject_reference` — a canonical photograph of *what the product looks like*, taken
      from the dataset. It exists for **every** sample, including from-scratch ones, because
      "is this still our duck?" is answerable however the image was made. DINO uses this,
      which is exactly why DINO can gate both modes.
    - `source_image` — the image this generation actually *started from*. It exists **only**
      in edit mode; from-scratch begins at noise. LPIPS uses this, which is exactly why
      LPIPS cannot gate both modes and is reported instead.

    LPIPS is therefore None for from-scratch samples — *not measured*, which is different
    from zero and must stay different all the way to the database.
    """
    return {
        "clip": clip_score(image, prompt),
        "siglip": siglip_score(image, prompt),
        "dino": dino_score(image, subject_reference),
        "lpips": lpips_score(image, source_image) if source_image is not None else None,
    }
