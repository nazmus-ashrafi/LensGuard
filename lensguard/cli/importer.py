"""Load a pre-scored corpus CSV into a project ledger.

This is how a project arrives when the scores already exist — which is exactly the shape
`lensguard demo` needs, since the demo ships pre-computed scores so it can run derivation
live without a 600 MB model download.

It is **not** a shortcut around labelling. Every verdict in the CSV was given by a human
looking at an image with no score visible; this only moves them into the ledger. When
`prepare` and the Label screen exist they replace where the rows come from, and nothing
downstream changes, because nothing downstream ever knew the difference.

Expected columns — `sample_id`, `split`, `image`, `verdict` are required; `prompt`,
`reference`, `note`, `failure_tag` are optional; and any `<name>_score` column becomes a
candidate. An empty score cell means *not scored*, which is not the same as zero.
"""

from __future__ import annotations

import csv
import sqlite3
from pathlib import Path

from lensguard.ledger import store

REQUIRED = ("sample_id", "split", "image", "verdict")
SCORE_SUFFIX = "_score"

# Columns the importer reads as first-class fields. Everything else that is not a
# `<name>_score` column is swept into the sample's `metadata` provenance blob, so a corpus
# can carry the generation model, seed, source, or a raw rating without a schema change.
RESERVED = frozenset(
    {"sample_id", "split", "image", "reference", "prompt", "verdict", "failure_tag", "note"}
)


class CorpusError(Exception):
    """The CSV cannot be loaded, with a reason a human can act on."""


def candidate_columns(fieldnames: list[str]) -> dict[str, str]:
    """`{candidate: column}` for every `<name>_score` column present."""
    return {
        name[: -len(SCORE_SUFFIX)]: name
        for name in fieldnames
        if name.endswith(SCORE_SUFFIX) and len(name) > len(SCORE_SUFFIX)
    }


def load(conn: sqlite3.Connection, csv_path: Path, *, project: str) -> dict:
    """Import the CSV. Returns a summary counted from what was written."""
    if not csv_path.exists():
        raise CorpusError(f"no such file: {csv_path}")

    with csv_path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        fieldnames = reader.fieldnames or []
        missing = [c for c in REQUIRED if c not in fieldnames]
        if missing:
            raise CorpusError(
                f"{csv_path.name} is missing required column(s): {', '.join(missing)}. "
                f"Required: {', '.join(REQUIRED)}."
            )
        candidates = candidate_columns(fieldnames)
        rows = list(reader)

    if not rows:
        raise CorpusError(f"{csv_path.name} has a header but no rows.")

    # A corpus with no scores is only a problem if it also carries verdicts: that is a
    # bake-off corpus with nothing to compare its verdicts against. With neither, it is a
    # corpus waiting to be labelled — which is what `lensguard label` is for, and refusing
    # it would leave the Label screen with no way to reach a project at all.
    #
    # ⚠️ This is `import` standing in for `prepare` (P5.4), which is the real entrance for
    # unlabelled images and which also freezes the split and pre-fetches weights. `import`
    # takes the split from the CSV and fetches nothing.
    if not candidates and any((row.get("verdict") or "").strip() for row in rows):
        raise CorpusError(
            f"{csv_path.name} has verdicts but no '<name>_score' columns, so there is "
            "nothing to compare those verdicts against."
        )

    store.set_project(conn, project)
    scores_written = {name: 0 for name in candidates}
    labelled = 0

    for line, row in enumerate(rows, start=2):  # header is line 1
        sample_id = (row.get("sample_id") or "").strip()
        if not sample_id:
            raise CorpusError(f"{csv_path.name} line {line}: empty sample_id")

        split = (row.get("split") or "").strip().lower()
        if split not in store.SPLITS:
            raise CorpusError(
                f"{csv_path.name} line {line}: split {split!r} is not one of "
                f"{', '.join(store.SPLITS)}"
            )

        metadata = {
            col: value.strip()
            for col, value in row.items()
            if col not in RESERVED
            and not col.endswith(SCORE_SUFFIX)
            and (value or "").strip()
        }
        store.add_sample(
            conn,
            sample_id,
            split,
            image=(row.get("image") or "").strip(),
            prompt=(row.get("prompt") or "").strip() or None,
            reference=(row.get("reference") or "").strip() or None,
            metadata=metadata or None,
        )

        for candidate, column in candidates.items():
            raw = (row.get(column) or "").strip()
            if not raw:
                continue  # not scored — distinct from scored zero, and left absent
            try:
                value = float(raw)
            except ValueError:
                raise CorpusError(
                    f"{csv_path.name} line {line}: {column}={raw!r} is not a number"
                ) from None
            store.add_score(conn, sample_id, candidate, value)
            scores_written[candidate] += 1

        verdict = (row.get("verdict") or "").strip().lower() or None
        if verdict is not None and verdict not in ("accept", "reject"):
            raise CorpusError(
                f"{csv_path.name} line {line}: verdict {verdict!r} is not accept or reject"
            )
        if verdict is not None:
            store.add_label(
                conn,
                sample_id,
                verdict,
                # A CSV says what a human decided; it says nothing about the conditions
                # they decided under. This tool did not run the labelling session, cannot
                # tell whether a score was on screen at the time, and so records the one
                # thing it does know — that the verdict was imported. `scores_were_blind`
                # is left False because it is a claim we would be making up, and
                # `label_provenance` is what the report reads to say so honestly.
                provenance=store.IMPORTED,
                scores_were_blind=False,
                failure_tag=(row.get("failure_tag") or "").strip() or None,
                note=(row.get("note") or "").strip() or None,
            )
            labelled += 1

    conn.commit()
    return {
        "samples": len(rows),
        "labelled": labelled,
        "candidates": scores_written,
        "counts": store.counts(conn),
    }
