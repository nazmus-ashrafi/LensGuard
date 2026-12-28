"""The four measurements. Established implementations from the hub — never hand-rolled.

    clip   — does the image match the PROMPT?     cosine(image_embed, text_embed), higher better
    siglip — the same question, stronger model    cosine(image_embed, text_embed), higher better
    dino   — is it still the SAME SUBJECT?        cosine(image_embed, reference_embed), higher better
    lpips  — how far from the source image?       perceptual distance, LOWER better

No single question covers everything: a good photograph of the *wrong* subject scores well on
CLIP, and the right subject in the *wrong scene* scores well on DINO.

**Models load lazily and stay cached for the process.** Loading costs seconds, so reloading
per image would dominate the cost of scoring a corpus.

⚠️ **`lpips` is imported inside its function, never at module scope.** It depends on
torchvision, which is not installed everywhere. A top-level import would make this module
unimportable wherever it is absent, and take the whole app down with it.

⚠️ **Both processors pin `backend="pil"`, and that is load-bearing twice over.**

*It keeps the app alive.* transformers picks a torchvision-backed image processor by
default, so `AutoImageProcessor.from_pretrained(...)` raised ImportError where torchvision
was absent and — because these were warmed at import — took the whole app down on deploy. Measured, not
guessed: that is exactly how it failed.

*It keeps the numbers comparable.* Without the pin, the same image is preprocessed by
torchvision where it is installed and by PIL where it is not — two resize paths, two
slightly different scores, one shared set of thresholds. Measured delta is tiny (DINO 7e-6,
CLIP 1.3e-5, far below any distance that matters here), which is why the frozen corpus did
not need rescoring. But "tiny today" is not a property to leave to chance in the one module
whose entire job is producing comparable numbers.
"""

from __future__ import annotations

import io
import logging
import warnings
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from lensguard.config import quiet_checkpoint_reports, settings

log = logging.getLogger(__name__)

_clip: tuple | None = None
_siglip: tuple | None = None
_dino: tuple | None = None
_lpips = None

# The calibration weights of the `lpips` package as plain arrays. NOTICE in that folder names
# their source and license.
_LPIPS_WEIGHTS = Path(__file__).parent / "lpips_weights"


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
                settings.clip_model, revision=settings.clip_model_revision, local_files_only=True
            ).to(_device()).eval()
            _clip = (
                model,
                CLIPProcessor.from_pretrained(
                    settings.clip_model,
                    revision=settings.clip_model_revision, local_files_only=True,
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
                settings.siglip_model, revision=settings.siglip_model_revision, local_files_only=True
            ).to(_device()).eval()
            # `backend="pil"` for the same two reasons CLIP pins it: torchvision may be absent,
            # and two preprocessing paths would produce two slightly different scores against
            # one shared threshold.
            _siglip = (
                model,
                AutoProcessor.from_pretrained(
                    settings.siglip_model,
                    revision=settings.siglip_model_revision, local_files_only=True,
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
    are gated behind torchvision, which is not installed everywhere.** Without it,
    `AutoImageProcessor` is a stub that raises on any attribute access — before it ever reads a `backend=`
    argument — so the class cannot be talked out of it. When these models warmed at import,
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
                settings.dino_model, revision=settings.dino_model_revision, local_files_only=True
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
            # `pretrained=False` skips only the calibration weights inside the package. PyTorch
            # 2.16 refuses that file, which is in the format used before PyTorch 1.6.
            net = lpips_pkg.LPIPS(net=settings.lpips_net, pretrained=False)

        path = _LPIPS_WEIGHTS / f"{settings.lpips_net}.npz"
        try:
            with np.load(path) as layers:
                # Strict by default, and that is needed: a layer left at its random start would
                # still give a score, only a meaningless one.
                net.lins.load_state_dict({n: torch.from_numpy(layers[n]) for n in layers.files})
        except Exception as exc:
            raise RuntimeError(
                f"The LPIPS weights shipped with LensGuard are missing or incomplete ({path}). "
                "Reinstall lensguard."
            ) from exc
        _lpips = net.to(_device()).eval()
    return _lpips


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a / a.norm(dim=-1, keepdim=True)
    b = b / b.norm(dim=-1, keepdim=True)
    return float((a @ b.T).squeeze().item())


@torch.no_grad()
def clip_score(image: Image.Image, prompt: str) -> float:
    """Agreement between the image and the prompt. Higher is better.

    Blind to identity: a beautiful photograph of a *different* subject in the requested
    scene scores highly here.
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
    makes this survive a scene change. Blind to the prompt: the right subject in the wrong
    scene still scores highly.
    """
    model = _load_dino()
    inputs = {"pixel_values": torch.cat([_to_dino_tensor(image), _to_dino_tensor(reference)])}

    # ⚠️ CLS token from last_hidden_state — NOT pooler_output. Loading this checkpoint warns
    # "those params were newly initialized because missing from the checkpoint": the pooler
    # is RANDOM. Using it would produce a confident-looking number built on noise.
    # `test_dino_still_reads_real_features` checks that the CLS token tells different images
    # apart.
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

    ⚠️ Padding is `max_length`, which SigLIP requires — its text tower is trained at a fixed
    64-token length and the processor's default padding produces different embeddings.

    ⚠️ **Loading this checkpoint warns that `bos_token_id` / `eos_token_id` (49406, 49407)
    fall outside its 0–31999 vocabulary, and "may result in unexpected behavior".** Those
    are CLIP's special-token ids, carried into SigLIP's `config.json` upstream; SigLIP's
    text path does not use them. Checked on one photograph: two matching prompts scored
    +0.129 and +0.115, two others -0.024 and -0.066. The warning is stale metadata,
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

    A source image provides a meaningful comparison for photo edits.
    Images generated from scratch have no such reference.
    """
    net = _load_lpips()
    size = settings.resolution
    return float(net(_to_lpips_tensor(image, size), _to_lpips_tensor(reference, size)).item())
