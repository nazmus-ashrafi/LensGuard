"""Load a pre-scored corpus CSV into a project ledger.

This is how a project arrives when the scores already exist — which is exactly the shape
`lensguard demo` needs, since the demo ships pre-computed scores so it can run derivation
live without a 600 MB model download.

Verdicts and scores have separate provenance. The importer records declared score
sources and cannot verify the conditions under which human ratings were collected.

Required fields are `sample_id`, `split`, `image` and `verdict`. Optional fields include
`prompt` and `reference`. Each `<name>_score` column defines a candidate.
An empty score cell means the candidate did not score that sample.
"""

from __future__ import annotations

import csv
import sqlite3
from pathlib import Path

from lensguard import demo
from lensguard import project as config_file
from lensguard.cli import inputs
from lensguard.ledger import store

REQUIRED = ("sample_id", "split", "image", "verdict")
SCORE_SUFFIX = "_score"

# Columns the importer reads as first-class fields. Everything else that is not a
# `<name>_score` column is swept into the sample's `metadata` provenance blob, so a corpus
# can carry the generation model, seed, source, or a raw rating without a schema change.
RESERVED = frozenset(
    {"sample_id", "split", "image", "reference", "prompt", "verdict"}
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


def _declaration(value: str | None) -> str | None:
    text = (value or "").strip()
    if text and not text.isprintable():
        raise CorpusError("Score sources and model snapshots must be printable, single-line text.")
    return text or None


def _score_declarations(
    rows: list[dict], candidates: dict[str, str], source: str | None
) -> dict[str, tuple[str | None, str | None]]:
    default = _declaration(source)
    declarations = {}
    for name, column in candidates.items():
        for line, row in enumerate(rows, start=2):
            if not (row.get(column) or "").strip():
                continue
            declared = _declaration(row.get(f"{column}_source"))
            snapshot = _declaration(row.get(f"{column}_snapshot"))
            if default and declared and declared != default:
                raise CorpusError(f"line {line}: {name!r} score source conflicts with --source.")
            identity = (declared or default, snapshot)
            if name in declarations and declarations[name] != identity:
                raise CorpusError(
                    f"line {line}: {name!r} requires one score source and model snapshot. "
                    "Use consistent declarations or separate score columns."
                )
            declarations[name] = identity
    return declarations


def load(
    conn: sqlite3.Connection, csv_path: Path, *, project: str, source: str | None = None
) -> dict:
    """Import the CSV. Returns a summary counted from what was written."""
    return _load(conn, csv_path, project, source, packaged=False)


def load_demo(conn: sqlite3.Connection) -> dict:
    # The packaged scores are independent of the optional preview image archive.
    return _load(conn, demo.CORPUS, demo.PROJECT_NAME, demo.SCORE_SOURCE, packaged=True)


def _load(conn, csv_path: Path, project: str, source: str | None, *, packaged: bool) -> dict:
    workflow = store.workflow(conn)
    if workflow:
        raise CorpusError(f"This project was already {workflow}. Import into a new project folder.")
    if not csv_path.exists():
        raise CorpusError(f"no such file: {csv_path}")

    with csv_path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        fieldnames = reader.fieldnames or []
        if len(set(fieldnames)) != len(fieldnames):
            raise CorpusError("Duplicate CSV column names. Each candidate needs a unique name.")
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
    for line, row in enumerate(rows, start=2):
        if None in row:
            raise CorpusError(f"line {line}: more values than CSV columns.")

    # A corpus with no scores is only a problem if it also carries verdicts: that is a
    # bake-off corpus with nothing to compare its verdicts against. With neither, it is a
    # corpus waiting to be labelled — which is what `lensguard label` is for, and refusing
    # it would leave the Label screen with no way to reach a project at all.
    #
    # ⚠️ This is `import` standing in for `prepare`, which is the real entrance for
    # unlabelled images and which also freezes the split and pre-fetches weights. `import`
    # takes the split from the CSV and fetches nothing.
    if not candidates and any((row.get("verdict") or "").strip() for row in rows):
        raise CorpusError(
            f"{csv_path.name} has verdicts but no '<name>_score' columns, so there is "
            "nothing to compare those verdicts against."
        )

    declarations = _score_declarations(rows, candidates, source)
    declaration_columns = {
        f"{column}_{field}" for column in candidates.values() for field in ("source", "snapshot")
    }
    if not packaged:
        files = [csv_path.name]
        for row in rows:
            files.extend((row[k] or "").strip() for k in ("image", "reference") if row.get(k))
        found = config_file.find(csv_path.parent)
        try:
            manifest = inputs.capture(
                csv_path.parent, files, list(candidates), workflow="imported",
                config=config_file.load(found) if found else None,
            )
        except (inputs.InputError, config_file.ConfigError) as exc:
            raise CorpusError(str(exc)) from exc
    store.set_project(conn, project)
    if not packaged:
        store.record_inputs(conn, manifest)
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
            and col not in declaration_columns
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
            declared, snapshot = declarations[candidate]
            store.add_score(
                conn, sample_id, candidate, value, model_snapshot=snapshot,
                origin=store.IMPORTED, source=declared,
            )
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
            )
            labelled += 1

    conn.commit()
    return {
        "samples": len(rows),
        "labelled": labelled,
        "candidates": scores_written,
        "counts": store.counts(conn),
    }
