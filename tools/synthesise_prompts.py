"""Rewrite ImagenHub's target captions into prompts CLIP and SigLIP can actually use.

🔴 **Written from the TEXT FIELDS ONLY. The generated images were never consulted.**

That is the whole safety property. A caption written by looking at the *actual* output
would describe a failed edit faithfully and therefore score it HIGH — inverting the metric
it feeds. Every caption here describes the **intended** output, derived from the
instruction and the source caption, exactly as a person specifying the edit could have
written it before seeing any result.

## What this does, and what it deliberately does NOT do

**It fixes negation and nothing else.** Every other caption is passed through unchanged.

That is narrower than where this started, and the narrowing was driven by evidence rather
than taste — recorded here because the discarded idea is the more tempting one.

The original plan was to *foreground the edit*: prepend the edited element so it is not
buried in shared scene description. Implemented, it rewrote 179 rows and the result was
bad. 83 of them near-fully duplicated the foregrounded phrase in the sentence that
followed, and one came out as literally

    "Three people posing for a picture. Three people posing for a picture."

Two things were wrong with it. Mechanically, repetition-as-emphasis is the prompt-weighting
trick — it does move a CLIP embedding, and a reviewer would be right to call that gaming
the metric rather than describing the image. And empirically it was unnecessary: the target
captions are annotator-written descriptions of the intended output, so the edit is usually
already the grammatical subject — *"A stylish cow wearing a hat walks around a pen on a
farm."* There is nothing to foreground.

What survives is the one change that is a genuine defect rather than a preference:

1. **CLIP cannot represent negation.** Six of the 179 target captions are phrased
   negatively — "a kitchen … *minus the vase on top of the table*", "with fruits *instead
   of* donuts", "a skateboard ramp *without arms*". CLIP embeds the tokens that are there,
   so naming the absent object pushes the embedding *toward* images containing it. Those
   captions score the opposite of what they mean.

This was not chosen by measuring what CLIP likes. **Nothing here was tuned against a
score**; it is a correction to six captions that say the opposite of what they mean. The
change affects 6 of 179 rows, and the other 173 are the dataset's own text, untouched.

⚠️ **A known limit this does not fix, and cannot.** For a removal — *"get rid of the
vase"* — success and failure are both "a kitchen with wooden floors and a stove". No text
distinguishes them, because CLIP cannot verify absence. Those rows are noise for the text
metrics no matter how they are worded, and that is a property of the metric worth
reporting rather than a caption problem to solve.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

FIELDS = Path("/tmp/ih_fields.json")

NEGATION = re.compile(
    r"\b(minus|without|no longer|instead of|not|absent|removed)\b", re.I
)


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().rstrip(".")


def synthesise(row: dict) -> str:
    """One prompt for one row, from its text fields alone."""
    uid = f"sample_{row['img_id']}_{row['turn_index']}"
    if uid in OVERRIDES:
        return OVERRIDES[uid]

    target = _clean(row["target_global_caption"])

    # A negated target cannot be repaired mechanically — saying what remains requires
    # knowing what the scene contains. Those rows are all in OVERRIDES; this guard stops a
    # new one slipping through unnoticed if the dataset ever changes.
    if NEGATION.search(target):
        raise SystemExit(
            f"{uid}: target caption is negated and has no override:\n    {target}\n"
            "Add a positive restatement to OVERRIDES."
        )
    return target + "."


# Hand-written, under the same rule. These are the six rows whose target caption is phrased
# negatively; a positive restatement needs to know what the scene contains, which no rule
# can infer. Written from the instruction and the source caption only — the generated
# images were not looked at.
#
# Note `299200`: "take away the skateboarder's arms" cannot be said without referring to
# arms at all. "Armless" is the closest positive form — one adjective rather than the
# phrase "without arms", which puts *arms* squarely in the embedding.
OVERRIDES: dict[str, str] = {
    # get rid of the vase on top of the table  ← "minus the vase" named the vase
    "sample_100558_1": "A kitchen with wooden floors, a stove top oven, and a bare table.",
    # replace the donuts with fruits           ← "instead of donuts" named the donuts
    "sample_181699_1": "A beautifully decorated wedding cake topped with fresh fruit.",
    # let a woman in a bridal gown stand near the cake
    "sample_181699_2": "A bride admiring a beautifully decorated wedding cake topped with "
                       "fresh fruit.",
    # take away the skateboarder's arms        ← "without arms" named the arms
    "sample_299200_1": "An armless man riding a skateboard on a wooden ramp.",
    # make the ramp cement
    "sample_299200_2": "An armless man riding a skateboard on a cement ramp.",
    # add a street
    "sample_299200_3": "An armless man riding a skateboard on a cement ramp on a city street.",
}


def main() -> None:
    rows = json.loads(FIELDS.read_text())
    out = {}
    for row in rows:
        uid = f"sample_{row['img_id']}_{row['turn_index']}"
        out[uid] = synthesise(row)
    Path("/tmp/ih_prompts.json").write_text(json.dumps(out, indent=1))
    print(f"{len(out)} prompts written")


if __name__ == "__main__":
    main()
