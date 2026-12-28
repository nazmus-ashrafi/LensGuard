"""Score a corpus: run every declared candidate over every image it can judge.

🔴 **This runs at `bake-off`, never at `prepare`, and the placement is a methodology
decision rather than a scheduling one.** Scoring at prepare time is tempting — derivation
itself is under a second, so the report would appear the instant the last verdict landed,
and `scores_were_blind` would be structurally true rather than merely enforced. It is
rejected because it creates a leak surface: with scores sitting in the ledger while the
Label screen is open, one bug in one API response could show a score before a verdict, and
that does not crash anything. It silently corrupts the ground truth the entire product
rests on. Today that is impossible for the best possible reason — the scores do not exist
yet. You cannot leak what has not been computed.

Everything here is resumable and idempotent. A candidate skips samples it has already
scored, so `Ctrl-C` at image 400 of 600 costs the remaining 200 and nothing else.
"""

from __future__ import annotations

import sqlite3
import struct
import time
from dataclasses import dataclass
from pathlib import Path

from lensguard.candidates import judges, registry
from lensguard.cli import inputs, supplied
from lensguard.ledger import store


class ScoringError(Exception):
    """Scoring cannot proceed, with a reason a human can act on."""


@dataclass
class CandidateResult:
    """What one candidate managed on this corpus."""

    candidate: str
    scored: int
    skipped: int
    already_had: int
    seconds: float
    # Why samples were skipped, in the candidate's own terms — never a bare count.
    reason: str = ""


def _open(path: Path):
    """The picture as the Label screen shows it, so a metric judges what the person judged.

    A camera can store a photograph sideways and record in its EXIF data how to turn it.
    Chrome follows that for JPEG and PNG, but not for WebP or for an orientation in XMP.
    `ImageOps.exif_transpose` follows all of them and raises on some damaged EXIF data.
    """
    from PIL import Image  # noqa: PLC0415 — the metrics extra; see AGENTS.md

    with Image.open(path) as image:
        pixels = image.convert("RGB")
        if image.format == "WEBP" or "exif" not in image.info:
            return pixels
        exif = Image.Exif()
        try:
            exif.load(image.info["exif"])
        except (SyntaxError, struct.error):
            # Unreadable EXIF data turns nothing in a browser either.
            return pixels
    turn = {
        2: Image.Transpose.FLIP_LEFT_RIGHT,
        3: Image.Transpose.ROTATE_180,
        4: Image.Transpose.FLIP_TOP_BOTTOM,
        5: Image.Transpose.TRANSPOSE,
        6: Image.Transpose.ROTATE_270,
        7: Image.Transpose.TRANSVERSE,
        8: Image.Transpose.ROTATE_90,
    }.get(exif.get(0x0112))  # the EXIF orientation tag
    return pixels if turn is None else pixels.transpose(turn)


def check_sources(conn: sqlite3.Connection, candidates: list[str]) -> None:
    """Check before downloading models or replacing scores with a matching name."""
    try:
        existing = store.score_provenance(conn)
    except ValueError as exc:
        raise ScoringError(str(exc)) from exc
    from_files = supplied.candidates(store.input_manifest(conn))
    for name in candidates:
        expected = store.SUPPLIED if name in from_files else store.LENSGUARD
        if name in existing and existing[name]["origin"] != expected:
            reason = {
                store.IMPORTED: "imported scores",
                store.LENSGUARD: "scores computed by LensGuard",
                store.SUPPLIED: "scores read from a file",
            }.get(existing[name]["origin"], "scores of unknown origin")
            raise ScoringError(
                f"{name!r} already has {reason}. "
                "Remove the matching local candidate from lensguard.yaml or import "
                "the external scores under a distinct name."
            )


def score_corpus(
    conn: sqlite3.Connection,
    candidates: list[str],
    *,
    project_root: Path,
    on_start=None,
    on_progress=None,
    on_finish=None,
) -> list[CandidateResult]:
    """Score every sample each candidate can judge. Returns one result per candidate.

    Commits **per candidate** rather than at the end: a run interrupted half way through
    the third of four candidates keeps the first two, and the next run picks up where it
    stopped. Committing per *image* would be safer still and costs a fsync per sample on a
    corpus where the whole point is to be fast; per candidate is the balance, and the work
    lost is bounded by one candidate's pass. A judge is the exception and commits every
    rating, because one rating takes seconds and a whole pass can take hours.
    """
    check_sources(conn, candidates)
    results: list[CandidateResult] = []
    manifest = store.input_manifest(conn)
    specs = (manifest or {}).get("judges", {})
    from_files = supplied.candidates(manifest)

    for name in candidates:
        candidate = from_files.get(name) or registry.configured(name, specs)
        if candidate is None:
            raise ScoringError(
                f"{name!r} is not a candidate this version knows how to run. "
                f"Known: {', '.join(registry.names())}, ollama:<model>."
            )

        pending = store.samples_to_score(
            conn, name, model_snapshot=candidate.model_snapshot
        )
        total = conn.execute("SELECT COUNT(*) AS n FROM samples").fetchone()["n"]
        already = total - len(pending)

        if on_start:
            on_start(candidate, len(pending))

        started = time.monotonic()
        values = None
        if candidate.scores:
            # Prepare checked one score per sample. Bake-off compared every digest when it
            # began, but slower candidates can run for minutes before this read.
            try:
                values = supplied.read(project_root, candidate.scores,
                                       sha256=candidate.scores_sha256)
            except supplied.SuppliedError as exc:
                raise ScoringError(f"{exc}\n{inputs.CHANGED_EXPERIMENT}") from exc
        scored = skipped = 0
        for completed, sample in enumerate(pending, start=1):
            if values is not None:
                store.add_score(
                    conn,
                    sample["sample_id"],
                    name,
                    values[Path(sample["image"]).name],
                    model_snapshot=candidate.model_snapshot,
                    origin=store.SUPPLIED,
                    source=candidate.scores,
                )
                scored += 1
                if on_progress:
                    on_progress(candidate, completed, len(pending))
                continue
            if not candidate.can_score(sample):
                # Not a scoring failure: a text metric cannot judge an image with no prompt.
                # `prepare` refuses such corpora; for an older project, the count and its
                # reason are printed here and `bake-off` then stops before held-out is read,
                # rather than ranking the metric on the subset it managed.
                skipped += 1
                if on_progress:
                    on_progress(candidate, completed, len(pending))
                continue

            image_path = (project_root / sample["image"]).resolve()
            if not image_path.is_relative_to(project_root.resolve()):
                raise ScoringError(f"{sample['image']} lies outside the project directory.")
            if not image_path.exists():
                raise ScoringError(
                    f"{sample['image']} is recorded for {sample['sample_id']} but is not "
                    "on disk. Nothing has been derived; fix the corpus and run again."
                )
            # Metrics consume decoded pixels. The local Ollama judge consumes file bytes
            # over HTTP and is part of the base install, where Pillow is deliberately not
            # installed. Keeping the path intact here makes that dependency boundary real.
            image = image_path if ":" in candidate.name else _open(image_path)
            reference = None
            if candidate.needs_reference and sample["reference"]:
                path = (project_root / sample["reference"]).resolve()
                if not path.is_relative_to(project_root.resolve()):
                    raise ScoringError("Reference image lies outside the project directory.")
                reference = path if candidate.judge else _open(path)
            try:
                value = candidate.score(
                    image, prompt=sample["prompt"], reference=reference
                )
            except ImportError:
                raise  # `bake-off` says how to install a missing dependency.
            except Exception as exc:  # noqa: BLE001 — every failure here is the user's to see
                # A judge's message is written for the user. Any other one needs its type to be read.
                kind = "" if isinstance(exc, judges.JudgeError) else f"{type(exc).__name__}: "
                raise ScoringError(
                    f"{candidate.name} could not score {sample['sample_id']}: {kind}{exc}"
                ) from exc
            if value is None:
                skipped += 1
            else:
                store.add_score(
                    conn,
                    sample["sample_id"],
                    name,
                    float(value),
                    model_snapshot=candidate.model_snapshot,
                    origin=store.LENSGUARD,
                )
                scored += 1
                if candidate.judge:
                    conn.commit()

            if on_progress:
                on_progress(candidate, completed, len(pending))

        conn.commit()
        result = CandidateResult(
            candidate=name,
            scored=scored,
            skipped=skipped,
            already_had=already,
            seconds=time.monotonic() - started,
            reason=_skip_reason(candidate, skipped),
        )
        results.append(result)
        if on_finish:
            on_finish(result)

    return results


def _skip_reason(candidate: registry.Candidate, skipped: int) -> str:
    """Why this candidate could not judge some samples, in its own terms.

    A count with no reason reads as a malfunction. "12 samples have no prompt" is a fact
    about the corpus the user can act on; "12 skipped" is an invitation to guess.
    """
    if not skipped:
        return ""
    missing = []
    if candidate.needs_prompt:
        missing.append("prompt")
    if candidate.needs_reference:
        missing.append("reference image")
    if not missing:
        return ""
    plural = "sample has" if skipped == 1 else "samples have"
    return f"{skipped} {plural} no {' or '.join(missing)}"
