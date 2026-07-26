"""What a verdict is allowed to say — the reject-reason vocabulary the Label screen offers.

The vocabulary comes from `lensguard.yaml`'s `labels.failure_tags` where a project declares
one. The list below is what a project that has not declared anything gets: our own tags,
from the duck corpus, offered as suggestions rather than imposed as a taxonomy. That is
also why an unrecognised tag is always shown as-is and never filtered — the vocabulary
belongs to whoever is doing the judging.

The Studio reads all of this from the API rather than holding its own copy, which is what
kept the config change here rather than in the screen.
"""

from __future__ import annotations

# Ordered: the Label screen numbers them 1..n and those keys are muscle memory within a
# session, so the order is part of the contract. Append, don't reorder.
DEFAULT_FAILURE_TAGS: list[dict[str, str]] = [
    {
        "value": "GEOMETRY_DISTORTION",
        "label": "Geometry distortion",
        "hint": "the object's shape is wrong",
    },
    {
        "value": "IDENTITY_LOSS",
        "label": "Identity loss",
        "hint": "it isn't recognisably the product",
    },
    {
        "value": "LIGHTING_MISMATCH",
        "label": "Lighting mismatch",
        "hint": "the light doesn't fit the scene",
    },
    {
        "value": "PROMPT_DRIFT",
        "label": "Prompt drift",
        "hint": "it ignored what the prompt asked for",
    },
    {
        "value": "TEXTURE_ARTIFACT",
        "label": "Texture artifact",
        "hint": "the surface looks artificial",
    },
]


def _humanise(tag: str) -> str:
    return tag.replace("_", " ").capitalize()


def _option(tag: str) -> dict[str, str]:
    known = {t["value"]: t for t in DEFAULT_FAILURE_TAGS}
    return known.get(tag, {"value": tag, "label": _humanise(tag), "hint": ""})


def vocabulary(
    used: list[str] | None = None,
    declared: list[str] | None = None,
) -> list[dict[str, str]]:
    """The reject reasons to offer.

    **A declared vocabulary is the whole vocabulary.** When `lensguard.yaml` says what a
    rejection may say, that list is authoritative and ours does not get appended to it: a
    project that deliberately named four reasons has not asked for five more, and quietly
    adding them would put tags in the failure pool the author never sanctioned. It also
    means `failure_tags: []` is a real statement — this project's rejections carry no
    reason, which is the honest shape for a corpus binarised from ratings.

    With nothing declared, tags the project has already used lead and our defaults follow
    as suggestions. A corpus judged in one vocabulary must be labelled in that vocabulary,
    or the failure pool fragments into two naming schemes that mean the same thing.
    """
    if declared is not None:
        return [_option(tag) for tag in declared]
    existing = [_option(tag) for tag in used or []]
    seen = {t["value"] for t in existing}
    return existing + [t for t in DEFAULT_FAILURE_TAGS if t["value"] not in seen]
