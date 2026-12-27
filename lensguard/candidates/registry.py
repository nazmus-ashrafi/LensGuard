"""What a candidate is: the contract every scorer implements, and the built-in ones.

A **candidate** is anything that turns an image into a number a threshold can be fitted to
— an image-quality metric or an LLM judge. This module is what makes that a
plugin layer rather than a set of strings inferred from CSV column names.

🔴 **Descriptors are stdlib-only and always importable; implementations are not.**

`prepare` checks dependencies and the leaderboard resolves score directions on a bare
install. The descriptors therefore use plain dataclasses. `score()` and `prefetch()`
import model packages only when needed. `Gate.load()` reads only the frozen file.

Metric scores stay on whatever scale the metric naturally produces. Judge ratings use their
declared scalar contract and are normalised to [0, 1]. Thresholds are fitted by sweeping
observed values, so the particular scale never enters the maths. `None` means *not scored*,
which is different from zero and stays different all the way to the ledger.

**Direction is declared here, not inferred.** Until 2026-07-24 the leaderboard hardcoded
`score >= threshold` for everything, so a perfectly separable LPIPS column reported J = 0.0,
"no better than chance". A confidently wrong number is the one output this product must
never produce, and the fix belongs on the contract rather than in a set of names kept
somewhere else.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

# What a candidate needs from a sample beyond the image itself. A sample missing one of
# these is not scored by that candidate — reported as partial coverage, never guessed at.
NEEDS_PROMPT = "prompt"
NEEDS_REFERENCE = "reference"


@dataclass(frozen=True)
class Candidate:
    """One scorer, described well enough to plan around without loading it.

    `measures` and `misses` are part of the contract rather than documentation: the Report
    shows them beside the score, because a number displayed without its blind spot invites
    more trust than it has earned. A candidate that cannot say what it misses has not
    finished explaining itself.
    """

    name: str
    measures: str
    misses: str
    higher_is_better: bool = True
    # The pip extra that provides it; "" when the base install is enough (a local judge is
    # an HTTP call and needs nothing).
    extra: str = ""
    # Importable module names that must be present. Checked with find_spec, never imported.
    requires: tuple[str, ...] = ()
    needs: tuple[str, ...] = ()
    # Rough guidance for the candidate picker and the run's own narration. Not a promise:
    # `cost` is per 1,000 images in USD, and 0.0 means genuinely free, not "unknown".
    cost: float = 0.0
    speed: str = "fast"
    # The model this candidate downloads, or "" when it has no weights of its own. Named
    # here rather than reached for inside the scorer because `prefetch` has to know it
    # without importing anything.
    model_id: str = ""
    # An immutable Hugging Face commit. A mutable branch name here would make an existing
    # candidate produce different scores without changing its name.
    model_revision: str = ""
    # Availability must be checkable without importing the optional scoring stack.
    implemented: bool = True
    judge: dict | None = None
    # A file of scores the researcher supplied, by project-relative path and SHA-256. Its
    # scores are read, never computed, so the file's digest identifies them.
    scores: str = ""
    scores_sha256: str = ""

    @property
    def needs_prompt(self) -> bool:
        return NEEDS_PROMPT in self.needs

    @property
    def needs_reference(self) -> bool:
        return NEEDS_REFERENCE in self.needs

    @property
    def model_snapshot(self) -> str | None:
        """The exact checkpoint identity stored with scores and frozen artifacts."""
        if self.scores:
            return f"{self.scores}@{self.scores_sha256}"
        if not self.model_id:
            return None
        return (
            f"{self.model_id}@{self.model_revision}"
            if self.model_revision
            else self.model_id
        )

    def can_score(self, sample: dict[str, Any]) -> bool:
        """Does this sample carry what the candidate needs?

        Asked before scoring so a gap is reported as coverage rather than discovered as an
        exception part-way through a corpus.
        """
        if self.needs_prompt and not sample.get("prompt"):
            return False
        return not (self.needs_reference and not sample.get("reference"))

    def prompt_tokens(self, prompts: list[str]) -> tuple[int, list[int]]:
        """The most tokens this candidate can read of a prompt, and how many each prompt has.

        A text model has a fixed number of positions, and a longer prompt stops the scorer with
        an error. `prepare` asks here first, because `bake-off` would meet that error only after
        the labelling. Both numbers include the tokens that mark the start and the end.

        The limit is read from the model's configuration, because the settings can name another
        checkpoint. The files are those that `prefetch` has downloaded.
        """
        from transformers import AutoConfig, AutoTokenizer  # noqa: PLC0415

        from lensguard.config import quiet_checkpoint_reports  # noqa: PLC0415

        files = {"revision": self.model_revision, "local_files_only": True}
        with quiet_checkpoint_reports():
            config = AutoConfig.from_pretrained(self.model_id, **files)
            tokenizer = AutoTokenizer.from_pretrained(self.model_id, **files)
            found = tokenizer(prompts, verbose=False)["input_ids"]
        return config.text_config.max_position_embeddings, [len(tokens) for tokens in found]

    def score(
        self,
        image: Any,
        *,
        prompt: str | None = None,
        reference: Any = None,
    ) -> float | None:
        """Measure one image. `None` means this candidate does not apply to this sample.

        The heavy import lives here rather than at module scope: this module has to stay
        importable on an install with no model framework at all.
        """
        if ":" in self.name:
            from lensguard.candidates import judges  # noqa: PLC0415 — base-install path

            return judges.score(
                self.name, image, prompt=prompt, reference=reference, spec=self.judge
            )

        # Reject an unknown descriptor before importing the optional metrics stack. On a
        # base install, importing that stack would otherwise turn our clear contract error
        # into an unrelated "No module named numpy" failure.
        if self.name not in _BY_NAME:
            raise NotImplementedError(f"{self.name} has no scorer yet")

        from lensguard.candidates import metrics  # noqa: PLC0415 — see module docstring

        if self.name == "clip":
            return metrics.clip_score(image, prompt)
        if self.name == "siglip":
            return metrics.siglip_score(image, prompt)
        if self.name == "dino":
            return metrics.dino_score(image, reference)
        if self.name == "lpips":
            return metrics.lpips_score(image, reference)
        raise AssertionError(f"registered candidate {self.name} has no dispatch branch")

    def prefetch(self) -> None:
        """Download this candidate's weights so no run has to.

        The point of downloading before labelling: a 600 MB fetch after someone has spent 25
        minutes labelling is the worst moment in the product to interrupt them. Idempotent
        — the hub cache makes a second call a no-op — so `prepare` can be re-run safely.
        """
        if not self.model_id:
            return
        if self.name == "lpips":
            from lensguard.candidates import metrics  # noqa: PLC0415

            metrics._load_lpips()
            return

        from transformers import AutoModel, AutoProcessor  # noqa: PLC0415

        from lensguard.config import quiet_checkpoint_reports  # noqa: PLC0415

        def fetch(loader, **kwargs):
            # A local lookup also avoids online discovery of optional processor files.
            try:
                loader(self.model_id, revision=self.model_revision, local_files_only=True, **kwargs)
            except OSError:
                loader(self.model_id, revision=self.model_revision, local_files_only=False, **kwargs)

        with quiet_checkpoint_reports():
            fetch(AutoModel.from_pretrained)
            if self.name != "dino":
                fetch(AutoProcessor.from_pretrained, backend="pil")


# The built-ins. Deliberately a plain list rather than a decorator-based plugin system:
# there are a handful of them, and a registration decorator would add indirection for a table
# anyone can read in ten seconds. It becomes an entry-point registry when someone outside
# this repo needs to add one, not before.
BUILTIN: tuple[Candidate, ...] = (
    Candidate(
        name="clip",
        measures="Does the image match the prompt?",
        misses="Blind to identity — a beautiful photo of the wrong subject scores well here.",
        higher_is_better=True,
        extra="metrics",
        requires=("torch", "transformers"),
        needs=(NEEDS_PROMPT,),
        speed="fast",
        model_id="openai/clip-vit-base-patch32",
        model_revision="3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
    ),
    Candidate(
        name="dino",
        measures="Is it still recognisably the same subject?",
        misses="Blind to the prompt — the right subject in completely the wrong scene "
               "scores well here.",
        higher_is_better=True,
        extra="metrics",
        requires=("torch", "transformers"),
        needs=(NEEDS_REFERENCE,),
        speed="fast",
        model_id="facebook/dino-vits16",
        model_revision="abe3b354cb6a9b6f146096b14a4a9d7eecbcb4bd",
    ),
    Candidate(
        name="siglip",
        measures="Does the image match the prompt? (a stronger image–text model than CLIP)",
        # Deliberately near-identical to clip's: this is a better answer to the same
        # question, not an answer to a different one, and implying otherwise would be the
        # kind of overclaim the Report exists to prevent.
        misses="Blind to identity, exactly as CLIP is — the wrong subject in the right "
               "scene scores well here too.",
        higher_is_better=True,
        extra="metrics",
        # sentencepiece is listed because SigLIP's tokenizer needs it and transformers does
        # not depend on it. Declaring it here means the failure surfaces at the availability
        # check with a pip line, rather than part-way through fetching 800 MB of weights.
        requires=("torch", "transformers", "sentencepiece", "google.protobuf"),
        needs=(NEEDS_PROMPT,),
        speed="fast",
        model_id="google/siglip-base-patch16-224",
        model_revision="7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed",
    ),
    Candidate(
        name="lpips",
        measures="How far is the image from its reference, perceptually? (lower is closer)",
        # The direction that broke the leaderboard for two months of this repo's life.
        misses="Measures distance to a source image, which does not exist when generating "
               "from scratch — so it covers only part of most corpora.",
        higher_is_better=False,
        extra="metrics",
        requires=("torch", "lpips"),
        needs=(NEEDS_REFERENCE,),
        speed="fast",
    ),
)

_BY_NAME = {c.name: c for c in BUILTIN}

_MODEL_SETTINGS = {
    "clip": ("clip_model", "clip_model_revision"),
    "siglip": ("siglip_model", "siglip_model_revision"),
    "dino": ("dino_model", "dino_model_revision"),
}

# Judges are addressed `provider:model`, so they match on prefix. Ollama needs nothing at
# all — an HTTP POST to a local server — which is what keeps the default judge working on a
# bare install and keeps the promise that images never leave the machine.
_JUDGE_PROVIDERS: dict[str, tuple[str, tuple[str, ...], float]] = {
    "ollama": ("", (), 0.0),
}

# 🔴 Implementation is provider-specific. This is the exact shape of a bug that reached
# `prepare` and survived a day: a judge
# declares `extra=""` (right — a local judge is an HTTP call), so the availability check
# passed; it has no `model_id`, so the weight pre-fetch was a *successful no-op*; `prepare`
# therefore froze the split, and `bake-off` raised NotImplementedError afterwards — inside
# the protected window, after the user had labelled. A provider enters this set in the same
# change that adds its real scorer, never before.
IMPLEMENTED_JUDGE_PROVIDERS = frozenset({"ollama"})


def get(name: str) -> Candidate | None:
    """The candidate by name, or None if nothing here provides it."""
    if name in _BY_NAME:
        candidate = _BY_NAME[name]
        setting_names = _MODEL_SETTINGS.get(name)
        if setting_names or name == "lpips":
            # Internal settings are a base dependency, but imported only when a configured
            # model is requested. This keeps the descriptor table itself stdlib-only while
            # ensuring prepare and scoring resolve the same id/revision pair.
            from lensguard.config import settings  # noqa: PLC0415

            if name == "lpips":
                return replace(candidate, model_id=f"lpips/{settings.lpips_net}")
            model_field, revision_field = setting_names
            return replace(
                candidate,
                model_id=getattr(settings, model_field),
                model_revision=getattr(settings, revision_field),
            )
        return candidate
    provider, _, model = name.partition(":")
    if not model or provider not in _JUDGE_PROVIDERS:
        return None
    extra, requires, cost = _JUDGE_PROVIDERS[provider]
    return Candidate(
        name=name,
        implemented=provider in IMPLEMENTED_JUDGE_PROVIDERS,
        measures=f"Asks {model} to rate the configured image criteria.",
        misses="A judge is another opinion, not ground truth — it is on this leaderboard "
               "to be measured against human labels, not trusted ahead of them.",
        higher_is_better=True,
        extra=extra,
        requires=requires,
        needs=(NEEDS_PROMPT,),
        cost=cost,
        speed="slow",
    )


def supplied(name: str, scores: str, sha256: str, *, higher_is_better: bool) -> Candidate:
    """A candidate whose scores arrive in a file frozen at `prepare`.

    `get` does not know the name, so availability checks and weight fetches never see it.
    """
    return Candidate(
        name=name,
        measures=f"Scores supplied in {scores}.",
        misses="LensGuard cannot recompute these scores. The file's digest identifies them.",
        higher_is_better=higher_is_better,
        scores=scores,
        scores_sha256=sha256,
    )


def configured(name: str, specs: dict[str, dict]) -> Candidate | None:
    candidate = get(name)
    spec = specs.get(name)
    if candidate is None or not spec:
        return candidate
    needs = []
    if "reference" in spec["images"]:
        needs.append(NEEDS_REFERENCE)
    if "{{prompt}}" in spec["judge_prompt"]:
        needs.append(NEEDS_PROMPT)
    return replace(candidate, judge=spec, needs=tuple(needs),
                   model_id=spec["model"], model_revision=spec["digest"])


def names() -> list[str]:
    """Every built-in candidate name, in declaration order."""
    return [c.name for c in BUILTIN]


def directions(candidates: list[str], overrides: dict[str, bool] | None = None) -> dict[str, bool]:
    """`{candidate: higher_is_better}` for the leaderboard.

    Resolution order is deliberate: an explicit `higher_is_better` in `lensguard.yaml` wins,
    then the registry, then True. The override matters for an **imported** corpus, whose
    `<name>_score` columns are somebody else's metrics and are not in this registry at all
    — `dreambench-concept`'s `clipi_score` is nothing we ship, and only its author can say
    which way it points.

    For an unregistered distance metric, declare `higher_is_better: false` explicitly.
    A gate file records its candidate's direction for `Gate.check()`.
    """
    resolved = {}
    for name in candidates:
        if overrides and name in overrides:
            resolved[name] = overrides[name]
            continue
        candidate = get(name)
        resolved[name] = candidate.higher_is_better if candidate else True
    return resolved
