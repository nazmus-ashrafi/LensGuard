"""The failure taxonomy, and the diagnosis rendered from it.

An individual rejection is noise; the *distribution* of rejections is a specification.
`dataset_brief` renders that distribution as a plain-English instruction to whoever produces
the training images. This is what makes LensGuard a process, not just a scoring tool.

**Where the rejections now come from (Box 6).** They are read from `asset_verdicts` via
`data/verdicts.py`, not from `failure_pool`, because a rejection is one half of a verdict and
the accepted half has to live somewhere too. `dataset_brief` therefore takes the trend as an
argument rather than fetching it: `verdicts.py` imports the taxonomy from here, so a read in
the other direction would be a circular import. The renderer stays here with the taxonomy it
renders; the query lives with the table it queries.

`failure_pool` keeps its historical rows and is no longer written to. Those rows were copied
into `asset_verdicts` by `scripts/backfill_verdicts.py`.
"""

from __future__ import annotations

# The failure taxonomy (PRD §6 Step 4). Validated at this boundary.
FAILURE_VECTORS = {
    "TEXTURE_ARTIFACT",
    "GEOMETRY_DISTORTION",
    "PROMPT_DRIFT",
    "IDENTITY_LOSS",
    "LIGHTING_MISMATCH",
}

# Each failure mode maps to what the dataset is missing — the actionable request.
_BRIEF = {
    "GEOMETRY_DISTORTION": "the model has not learned the object's shape. Requested:"
    " additional photographs from unseen angles — overhead, rear, three-quarter.",
    "TEXTURE_ARTIFACT": "surface detail is breaking down. Requested: closer detail"
    " shots under even lighting.",
    "IDENTITY_LOSS": "the product's identity is not holding. Requested: more reference"
    " angles that establish its distinctive features.",
    "LIGHTING_MISMATCH": "relighting is inconsistent. Requested: examples across varied"
    " lighting conditions.",
    "PROMPT_DRIFT": "the edit ignores the prompt. Requested: more varied scene/context"
    " examples so the model separates subject from setting.",
}


def dataset_brief(trends: list[dict], model_version: str | None = None) -> str:
    """Render a rejection distribution into a ranked, plain-English request.

    Pure: the caller supplies the trend (`verdicts.rejection_trends()`), so this renders
    whatever it is given and can be tested without a database. Percentages are of the
    rejections only — an accepted asset is not a failure and is not in this denominator.
    """
    total = sum(t["count"] for t in trends)
    if not total:
        return "No rejections logged yet — nothing to request."

    header = f"Dataset brief{f' — model {model_version}' if model_version else ''}:"
    lines = [header]
    for t in trends:
        pct = round(100 * t["count"] / total)
        instruction = _BRIEF.get(t["failure_vector"], "investigate.")
        lines.append(f"  {pct}% {t['failure_vector']}: {instruction}")
    return "\n".join(lines)
