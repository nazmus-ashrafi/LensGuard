"""Load a pre-scored corpus CSV into a project ledger.

This is how a project arrives when the scores already exist — which is exactly the shape
`lensguard demo` needs, since the demo ships pre-computed scores so it can run derivation
live without a 600 MB model download.

Verdicts and scores have separate provenance. The importer records declared score
sources and cannot verify the conditions under which human ratings were collected.

Required fields are `sample_id`, `split`, `image` and `verdict`. Optional fields include
`prompt` and `reference`. Each `<name>_score` column defines a candidate.
Every score cell must be filled, and each split must hold both verdicts: a metric scored
on a subset is not comparable with the others, and J is undefined without both verdicts.
"""

from __future__ import annotations

import csv
import math
import sqlite3
from pathlib import Path

from lensguard import demo
from lensguard import project as config_file
from lensguard.candidates import registry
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


def _read(path: Path) -> tuple[list[dict[str, str]], dict[str, str]]:
    try:
        with path.open(newline="", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh, strict=True)
            fields = reader.fieldnames or []
            if len(set(fields)) != len(fields):
                raise CorpusError("Row 1 contains duplicate CSV column names.")
            missing = [key for key in REQUIRED if key not in fields]
            if missing:
                raise CorpusError(f"Row 1 is missing required columns: {', '.join(missing)}.")
            rows = []
            for line, row in enumerate(reader, 2):
                if None in row:
                    raise CorpusError(f"Row {line} has more values than CSV columns.")
                rows.append({key: (value or "").strip() for key, value in row.items()})
    except (OSError, UnicodeError, csv.Error) as exc:
        raise CorpusError(f"Cannot read {path}: {exc}") from exc
    if not rows:
        raise CorpusError(f"{path.name} has a header but no rows.")
    candidates = candidate_columns(fields)
    if not candidates:
        raise CorpusError("Row 1 needs at least one <metric>_score column.")
    return rows, candidates


def _validate_rows(rows: list[dict], candidates: dict[str, str], source: str) -> None:
    seen = {}
    splits = set()
    verdicts: dict[str, set[str]] = {split: set() for split in store.SPLITS}
    for line, row in enumerate(rows, 2):
        for key in REQUIRED:
            if not row[key]:
                raise CorpusError(f"Row {line} is missing `{key}`.")
        sid = row["sample_id"]
        if sid in seen:
            raise CorpusError(f"Row {line} repeats `sample_id` {sid!r} from row {seen[sid]}.")
        seen[sid] = line
        row["split"] = row["split"].lower()
        row["verdict"] = row["verdict"].lower()
        if row["split"] not in store.SPLITS:
            raise CorpusError(f"Row {line} needs `split` set to calibration or heldout.")
        splits.add(row["split"])
        if row["verdict"] not in ("accept", "reject"):
            raise CorpusError(f"Row {line} needs `verdict` set to accept or reject.")
        verdicts[row["split"]].add(row["verdict"])

        for name, column in candidates.items():
            if not row[column]:
                raise CorpusError(
                    f"Row {line} has no value in `{column}`. Every metric must score every "
                    "image, or its J would cover a different set of images from the others."
                )
            try:
                value = float(row[column])
            except ValueError:
                raise CorpusError(f"Row {line} needs a number in `{column}`.") from None
            if not math.isfinite(value):
                raise CorpusError(f"Row {line} needs a finite number in `{column}`.")
            for suffix, label in (("snapshot", "method declaration"), ("source", "provider")):
                field = f"{column}_{suffix}"
                text = row.get(field) or (source if suffix == "source" else "")
                if not text:
                    raise CorpusError(
                        f"Row {line} is missing `{field}`. Enter the same {label} used on "
                        f"the other scored {name.upper()} rows."
                    )
                if not text.isprintable():
                    raise CorpusError(f"Row {line} needs printable single-line text in `{field}`.")
    if len(splits) != 2:
        missing = next(split for split in store.SPLITS if split not in splits)
        raise CorpusError(f"Row {len(rows) + 1} ends the CSV without a `split` of {missing}.")
    for split, seen_verdicts in verdicts.items():
        if seen_verdicts != {"accept", "reject"}:
            raise CorpusError(
                f"The {split} rows need both accept and reject verdicts; they have only "
                f"{', '.join(sorted(seen_verdicts))}. Youden's J compares how a metric treats "
                "accepted and rejected images, so each split needs at least one of each."
            )


def _score_declarations(
    rows: list[dict], candidates: dict[str, str], source: str
) -> dict[str, tuple[str, str]]:
    declarations = {}
    for line, row in enumerate(rows, 2):
        for name, column in candidates.items():
            provider = row.get(f"{column}_source") or source
            if source and provider != source:
                raise CorpusError(f"Row {line} `{column}_source` conflicts with --source.")
            if not row[column]:
                continue
            snapshot = row[f"{column}_snapshot"]
            first = declarations.setdefault(name, (provider, snapshot))
            if first != (provider, snapshot):
                field = "source" if first[0] != provider else "snapshot"
                raise CorpusError(
                    f"Row {line} has a conflicting `{column}_{field}`. "
                    f"Use the same declaration on all scored {name.upper()} rows."
                )
    return declarations


def _manifest(path: Path, rows: list[dict], candidates: dict[str, str]) -> dict:
    root = path.parent.resolve()
    found = config_file.find(root)
    try:
        config = config_file.load(found) if found else None
        if config and config.verdicts is not None:
            raise CorpusError(
                "lensguard.yaml specifies verdicts. Use lensguard prepare for native scoring "
                "or import the pre-scored CSV in a separate project."
            )
        if config and any(c.scores is not None for c in config.candidate_list):
            raise CorpusError(
                "lensguard.yaml declares a scores file, which lensguard prepare freezes with "
                "the split. Import the pre-scored CSV in a separate project."
            )
        manifest = inputs.capture(
            root, [path.name], list(candidates), workflow="imported",
            config=config,
        )
    except (inputs.InputError, config_file.ConfigError) as exc:
        raise CorpusError(str(exc)) from exc
    files = manifest["files"]
    for line, row in enumerate(rows, 2):
        for field in ("image", "reference"):
            name = row.get(field)
            if name and name not in files:
                try:
                    files[name] = inputs.digest(root, name)
                except inputs.InputError as exc:
                    raise CorpusError(f"Row {line} `{field}`: {exc}") from exc
    return manifest


def _check_repeated_outputs(rows: list[dict], files: dict[str, str]) -> None:
    """Refuse an output image listed in more than one row.

    Its rows could carry different verdicts, and could fall on both sides of the split, where a
    threshold would be tested on an image it was fitted on. Files are compared by content, so a
    copy under another name counts as the same image.
    """
    lines: dict[str, list[int]] = {}
    for line, row in enumerate(rows, 2):
        lines.setdefault(files[row["image"]], []).append(line)
    repeated = [found for found in lines.values() if len(found) > 1]
    if repeated:
        images = "1 output image is" if len(repeated) == 1 else f"{len(repeated)} output images are"
        raise CorpusError(
            f"{images} listed more than once, for example in rows {repeated[0][0]} and "
            f"{repeated[0][1]}. Keep one row for each output image."
        )


def _references_on_both_sides(rows: list[dict], files: dict[str, str]) -> tuple[int, int]:
    """How many reference images are on both sides of the split, and how many there are.

    Only counted, because published datasets share some. Files are compared by content.
    """
    sides: dict[str, set[str]] = {}
    for row in rows:
        if row.get("reference"):
            sides.setdefault(files[row["reference"]], set()).add(row["split"])
    return sum(len(found) > 1 for found in sides.values()), len(sides)


def _assumed_directions(candidates: dict[str, str], manifest: dict) -> list[str]:
    """Metrics read as higher-is-better only because nothing states their direction."""
    declared = {
        c["name"] for c in manifest["config"].get("candidates", []) if "higher_is_better" in c
    }
    return [name for name in candidates if name not in declared and registry.get(name) is None]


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
    rows, candidates = _read(csv_path)
    if packaged:
        for row in rows:
            for name, method in demo.SCORE_METHODS.items():
                row[f"{name}_score_snapshot"] = method
    default = (source or "").strip()
    _validate_rows(rows, candidates, default)
    manifest = None if packaged else _manifest(csv_path, rows, candidates)
    shared = (0, 0)
    if manifest:
        _check_repeated_outputs(rows, manifest["files"])
        shared = _references_on_both_sides(rows, manifest["files"])
    declarations = _score_declarations(rows, candidates, default)
    reserved = RESERVED | set(candidates.values()) | {
        f"{column}_{field}" for column in candidates.values() for field in ("source", "snapshot")
    }
    scores_written = dict.fromkeys(candidates, 0)
    with conn:
        if not conn.in_transaction:
            conn.execute("BEGIN IMMEDIATE")
        if store.workflow(conn):
            raise CorpusError("An experiment already exists in this project folder.")
        store.set_project(conn, project)
        if manifest:
            store.record_inputs(conn, manifest)
        for row in rows:
            sid = row["sample_id"]
            metadata = {k: v for k, v in row.items() if v and k not in reserved}
            store.add_sample(
                conn, sid, row["split"], row["image"],
                prompt=row.get("prompt") or None, reference=row.get("reference") or None,
                metadata=metadata or None,
            )
            for candidate, column in candidates.items():
                if row[column]:
                    provider, snapshot = declarations[candidate]
                    store.add_score(
                        conn, sid, candidate, float(row[column]), model_snapshot=snapshot,
                        origin=store.IMPORTED, source=provider,
                    )
                    scores_written[candidate] += 1
            store.add_label(
                conn, sid, row["verdict"], provenance=store.IMPORTED, scores_were_blind=False,
            )
    return {
        "samples": len(rows),
        "labelled": len(rows),
        "candidates": scores_written,
        "counts": store.counts(conn),
        "shared_references": shared,
        "assumed_directions": _assumed_directions(candidates, manifest) if manifest else [],
    }
