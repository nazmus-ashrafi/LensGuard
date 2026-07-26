"""What a verdict is allowed to say — the reject-reason vocabulary the Label screen offers.

This is a **placeholder for configuration, deliberately shaped like the configuration that
replaces it.** `docs/oss/label-model-design.md` puts the label model in `lensguard.yaml`
(`labels.type`, `labels.failure_tags`), and when that loader lands (P5.2) it fills exactly
the structure `vocabulary()` returns. The Studio reads the vocabulary from the API rather
than holding its own copy, so that change is a server change and the screen is untouched.

The tags themselves are not a taxonomy anyone must agree with — they are ours, from the
duck corpus, and a project is expected to declare its own. That is why an unrecognised tag
is always shown as-is and never filtered.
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


def vocabulary(used: list[str] | None = None) -> list[dict[str, str]]:
    """The reject reasons to offer, with any the project already uses listed first.

    A corpus imported with its own vocabulary must be labelled in that vocabulary —
    offering a labeller five tags none of their existing rejections use would fragment the
    failure pool into two naming schemes that mean the same thing. Tags the project already
    carries therefore lead, and the defaults follow as suggestions.
    """
    known = {t["value"]: t for t in DEFAULT_FAILURE_TAGS}
    existing = [known.get(tag, {"value": tag, "label": _humanise(tag), "hint": ""})
                for tag in used or []]
    seen = {t["value"] for t in existing}
    return existing + [t for t in DEFAULT_FAILURE_TAGS if t["value"] not in seen]
