"""Scores of a researcher's own metric, supplied in a file and frozen at prepare.

A candidate in lensguard.yaml can name a CSV of its scores in place of a metric LensGuard
runs. `prepare` checks the file and records its SHA-256 with the split, before any verdict
exists, and `bake-off` reads it after labelling. LensGuard runs no code from the file's
author and cannot recompute the scores. The digest identifies them.
"""

from __future__ import annotations

import csv
import hashlib
import io
import math
from pathlib import Path

from lensguard.candidates import registry

HEADER = ["filename", "score"]


class SuppliedError(RuntimeError):
    """A scores file cannot be used, with the file and line to correct."""


def read(root: Path, name: str, *, sha256: str | None = None) -> dict[str, float]:
    """`{filename: score}`: one finite score per row, each filename once.

    `name` is the project-relative path declared in lensguard.yaml, and every message names
    the file by it. Whether it lies inside the project is checked when it is digested.
    With `sha256`, the scores are parsed from the bytes compared with it, so a file replaced
    after an earlier check cannot be read in place of the frozen one.
    """
    scores: dict[str, float] = {}
    try:
        data = (root / name).read_bytes()
        if sha256 is not None and hashlib.sha256(data).hexdigest() != sha256:
            raise SuppliedError(f"{name} changed after prepare.")
        reader = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
        if next(reader, []) != HEADER:
            raise SuppliedError(f"{name} needs exactly the columns filename,score.")
        for row in reader:
            where = f"{name} line {reader.line_num}"
            if len(row) != len(HEADER):
                raise SuppliedError(f"{where} needs two fields.")
            filename, text = row[0].strip(), row[1].strip()
            if not filename:
                raise SuppliedError(f"{where} has no filename.")
            if filename in scores:
                raise SuppliedError(f"{where} repeats {filename}.")
            try:
                value = float(text)
            except ValueError:
                raise SuppliedError(f"{where} needs a number for {filename}.") from None
            if not math.isfinite(value):
                raise SuppliedError(f"{where} needs a finite number for {filename}.")
            scores[filename] = value
    except (OSError, UnicodeError, csv.Error) as exc:
        raise SuppliedError(f"Cannot read {name}: {exc}") from exc
    return scores


def candidates(manifest: dict | None) -> dict[str, registry.Candidate]:
    """The supplied candidates a project froze, with each file's digest from `prepare`.

    Built from the frozen declarations rather than the current lensguard.yaml, so an edit
    made after `prepare` cannot change what they describe.
    """
    if not manifest:
        return {}
    return {
        entry["name"]: registry.supplied(
            entry["name"], entry["scores"], manifest["files"][entry["scores"]],
            higher_is_better=entry["higher_is_better"],
        )
        for entry in manifest["config"].get("candidates", [])
        if "scores" in entry
    }
