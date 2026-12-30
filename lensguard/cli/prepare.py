"""Validate all output and reference images before freezing a project split."""

from __future__ import annotations

import csv
import textwrap
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePath

from lensguard.candidates import judges, registry
from lensguard.cli import bakeoff, inputs, supplied
from lensguard.core import leaderboard
from lensguard.core import split as splitter
from lensguard.ledger import store
from lensguard.project import Candidate, Project

IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp"})
PROBLEMS_FILENAME = "image-problems.txt"


def project_relative(path: PurePath, root: PurePath) -> str:
    """A file's name inside the project, written with forward slashes on every platform.

    `str()` would give `images\\a.png` on Windows, so the same project would name its files
    differently depending on where it was prepared, and the names would no longer match the
    forward-slash paths written in the metadata CSV.
    """
    return path.relative_to(root).as_posix()


class PrepareError(Exception):
    """The project cannot be prepared, with a reason a human can act on."""


@dataclass(frozen=True)
class Row:
    """One image, with whatever the metadata knew about it."""

    sample_id: str
    image: str
    prompt: str | None
    reference: str | None
    group_key: str | None
    metadata: dict[str, str]


def scan_images(images_dir: Path) -> list[Path]:
    """Every image in the folder, sorted, recursing into subdirectories.

    Sorted because the sample and the split are seeded, and a seeded choice over an
    unordered input is not reproducible — the ledger would record a split that a second run
    could not produce.
    """
    if not images_dir.is_dir():
        raise PrepareError(f"no image folder at {images_dir}.")
    return sorted(
        p for p in images_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )


def read_metadata(path: Path, problems: list[str]) -> dict[str, dict[str, str]]:
    """The metadata CSV, keyed by filename.

    Matching is on the filename, which is what a user expects and can see for
    themselves. Both `filename` and `image` are accepted as the key column: people
    write both, and refusing one to enforce a preference is a rule for its own sake.
    """
    if not path.exists():
        raise PrepareError(f"no metadata file at {path}.")

    # utf-8-sig: Excel's "CSV UTF-8" starts the file with a byte-order mark, which plain
    # utf-8 would read as part of the first column's name.
    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        fieldnames = reader.fieldnames or []
        key = next((c for c in ("filename", "image") if c in fieldnames), None)
        if key is None:
            raise PrepareError(
                f"{path.name} needs a `filename` (or `image`) column to match images on; "
                f"it has: {', '.join(fieldnames) or '(no columns)'}."
            )
        rows = {}
        for line, row in enumerate(reader, start=2):  # header is line 1
            # A row with more fields than the header lands under `csv`'s restkey — a None
            # key holding a list. Left alone that surfaces several frames later as
            # "'list' object has no attribute 'strip'", which tells a user nothing about
            # the unquoted comma in their prompt that caused it.
            if None in row:
                raise PrepareError(
                    f"{path.name} line {line} has more fields than the header. A prompt "
                    "containing a comma must be quoted."
                )
            name = (row.get(key) or "").strip()
            key_name = Path(name).name
            if not key_name:
                problems.append(f"Row {line} is missing a filename.")
            elif key_name in rows:
                problems.append(f"Row {line} has repeated filename {key_name}.")
            else:
                rows[key_name] = {k: (v or "").strip() for k, v in row.items()}
    return rows


def link(
    images: list[Path],
    metadata: dict[str, dict[str, str]],
    *,
    project_root: Path,
    group_by: str | None,
) -> list[Row]:
    """Join validated file names to metadata, retaining extra columns."""
    rows = []
    for image in images:
        entry = metadata[image.name]
        group = (entry.get(group_by) or None) if group_by else None
        rows.append(
            Row(
                sample_id=image.stem,
                image=project_relative(image, project_root),
                prompt=entry.get("prompt") or None,
                reference=entry.get("reference") or None,
                group_key=group,
                metadata={
                    k: v for k, v in entry.items()
                    if v and k not in {"filename", "image", "prompt", "reference"}
                },
            )
        )
    return rows


def _read_verdicts(path: Path, images: list[Path]) -> dict[str, str]:
    remaining = {image.name for image in images}
    labels = {}
    try:
        with path.open(newline="", encoding="utf-8-sig") as source:
            reader = csv.reader(source, strict=True)
            if next(reader, []) != ["filename", "verdict"]:
                raise PrepareError(f"{path.name} needs exactly filename,verdict with no scores or split.")
            for row in reader:
                where = f"{path.name} line {reader.line_num}"
                if len(row) != 2:
                    raise PrepareError(f"{where} needs two fields.")
                name, verdict = row[0].strip(), row[1].strip().lower()
                if name not in remaining:
                    raise PrepareError(f"{where} has an unknown or repeated filename {name!r}.")
                if verdict not in ("accept", "reject"):
                    raise PrepareError(f"{where} needs accept or reject.")
                remaining.remove(name)
                labels[Path(name).stem] = verdict
    except (OSError, UnicodeError, csv.Error) as exc:
        raise PrepareError(f"Cannot read {path.name}: {exc}") from exc
    if remaining:
        count = "1 verdict" if len(remaining) == 1 else f"{len(remaining)} verdicts"
        raise PrepareError(f"{path.name} lacks {count}, including {min(remaining)}.")
    return labels


def _save_problems(root: Path, detail: str) -> Path:
    """Write every problem to one file, for a list too long to read in the terminal."""
    listing = root / PROBLEMS_FILENAME
    try:
        with listing.open("w", encoding="utf-8") as report:
            report.write(detail + "\n")
    except OSError as exc:
        raise PrepareError(f"{detail}\nCould not write {listing}: {exc}") from exc
    return listing


def _validate_images(root: Path, images: list[Path], metadata: dict, problems: list[str]) -> None:
    from PIL import Image

    paths = {project_relative(image, root) for image in images}
    names = {image.name for image in images}
    if not images:
        problems.append("The image folder contains no images.")
    seen = set()
    for image in images:
        if image.stem in seen:
            problems.append(f"Two images share the filename stem {image.stem!r}.")
        seen.add(image.stem)
        if image.name not in metadata:
            problems.append(f"{image.name} has no usable reference or metadata row.")
    for name, row in metadata.items():
        if name not in names:
            problems.append(f"Output image {name} is missing.")
        if row.get("reference"):
            paths.add(row["reference"])
        else:
            problems.append(f"{name}: no reference image")

    for name in sorted(paths):
        path = root / name
        try:
            if Path(name).is_absolute() or not path.resolve().is_relative_to(root):
                problems.append(f"{name} is outside the project or uses an absolute path.")
            elif not path.exists():
                problems.append(f"{name} is not on disk.")
            else:
                # Opening alone reads headers. Load pixels to catch truncated files.
                with Image.open(path) as image:
                    image.load()
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
            problems.append(f"{name} is unreadable: {exc}")
    if problems:
        detail = "\n".join(problems)
        listing = _save_problems(root, detail)
        raise PrepareError(
            f"Cannot prepare this image-to-image project. Nothing has been frozen.\n{detail}\n"
            f"Full list saved to {listing}"
        )


def check_candidates(config: Project) -> None:
    """Refuse candidate declarations whose consequences appear only after labelling.

    With no candidates, bake-off has nothing to score, and adding one afterwards changes
    the frozen experiment. A reversed direction for a built-in metric fits every threshold
    the wrong way round without raising any error. The override exists for imported and
    supplied scores, whose direction only their author knows. A name listed twice reaches
    the report once, and two scores files under one name could not both be stored.
    """
    if not config.candidate_list:
        raise PrepareError(
            "lensguard.yaml lists no candidates. Add at least one now: the list cannot "
            "change after the split is frozen. Nothing has been frozen."
        )
    seen = set()
    for candidate in config.candidate_list:
        if candidate.name in seen:
            raise PrepareError(
                f"{candidate.name} is listed more than once in lensguard.yaml. Each candidate "
                "needs its own name. Nothing has been frozen."
            )
        seen.add(candidate.name)
        if candidate.scores is not None:
            _check_supplied_declaration(candidate)
            continue
        if candidate.name not in registry.names():
            continue
        if "higher_is_better" not in candidate.model_fields_set:
            continue
        builtin = registry.get(candidate.name)
        if candidate.higher_is_better != builtin.higher_is_better:
            better = "higher" if builtin.higher_is_better else "lower"
            declared = str(candidate.higher_is_better).lower()
            raise PrepareError(
                f"{candidate.name} is built in, and {better} scores are better. "
                f"`higher_is_better: {declared}` would reverse its threshold. Remove that "
                "line from lensguard.yaml. Nothing has been frozen."
            )


def _check_supplied_declaration(candidate: Candidate) -> None:
    """A scores file needs a name of its own and a declared direction, with no default.

    A built-in or judge name would be scored by LensGuard as well as read from the file.
    Without a declared direction, a distance would have every threshold fitted backwards.
    """
    path = candidate.scores.as_posix()
    if not candidate.name.strip():
        raise PrepareError(f"The scores in {path} need a candidate name. Nothing has been frozen.")
    if candidate.name in registry.names() or ":" in candidate.name:
        raise PrepareError(
            f"`{candidate.name}` names a built-in metric or a local judge. Give the scores in "
            f"{path} a different name. Nothing has been frozen."
        )
    if "higher_is_better" not in candidate.model_fields_set:
        raise PrepareError(
            f"{candidate.name} reads its scores from {path}. Add `higher_is_better: true` if "
            "higher scores are better, or `higher_is_better: false` if lower scores are "
            "better. Nothing has been frozen."
        )


def _check_supplied_scores(
    root: Path, candidates: list[registry.Candidate], images: list[Path], rows: list[Row]
) -> None:
    """Refuse a scores file that leaves a selected image without exactly one score.

    Rows for images the sample leaves out are allowed, because a metric is often run over
    the whole folder. A filename that is not in the folder means the file describes other
    images, so it is refused.
    """
    folder = {image.name for image in images}
    selected = {Path(row.image).name for row in rows}
    problems = []
    for candidate in candidates:
        try:
            scores = supplied.read(root, candidate.scores)
        except supplied.SuppliedError as exc:
            raise PrepareError(f"{exc} Nothing has been frozen.") from exc
        unknown = sorted(set(scores) - folder)
        if unknown:
            names = "filename that is" if len(unknown) == 1 else "filenames that are"
            problems.append(f"{candidate.scores} lists {len(unknown)} {names} not in the "
                            f"image folder ({_examples(unknown)}).")
        missing = sorted(selected - set(scores))
        if missing:
            images_word = "image" if len(missing) == 1 else "images"
            problems.append(f"{candidate.scores} has no score for {len(missing)} selected "
                            f"{images_word} ({_examples(missing)}).")
    if problems:
        raise PrepareError(
            "Cannot prepare this project. Nothing has been frozen.\n" + "\n".join(problems)
        )


def _examples(names: list[str]) -> str:
    return ", ".join(names[:3]) + (", …" if len(names) > 3 else "")


def _check_group_column(group_by: str, source: Path, metadata: dict[str, dict[str, str]]) -> None:
    """Refuse a grouping column that would leave images ungrouped without any message.

    A missing column or a blank value gives each affected image a group of its own, so
    related images could fall on both sides of the split while the ledger still records
    the declared grouping.
    """
    columns = list(next(iter(metadata.values())))
    if group_by not in columns:
        raise PrepareError(
            f"split.group_by names `{group_by}`, but {source.name} has no such column. "
            f"Columns: {', '.join(columns)}. Nothing has been frozen."
        )
    blank = sorted(name for name, row in metadata.items() if not row[group_by])
    if blank:
        examples = ", ".join(blank[:3]) + (", …" if len(blank) > 3 else "")
        images = "image" if len(blank) == 1 else "images"
        raise PrepareError(
            f"split.group_by `{group_by}` is blank for {len(blank)} {images} ({examples}). "
            "Give every row a value. Nothing has been frozen."
        )


def _default_groups(rows: list[Row], root: Path) -> tuple[str, dict[str, str | None]]:
    """With no declared grouping column, what keeps images on one side of the split.

    A reference image used for several outputs comes first. Those outputs show the same
    content, so a threshold would be tested on scenes it was fitted on. Files are compared by
    content, so a copy under another name counts as the same reference image. Where no
    reference image repeats, images with the same prompt stay together. The choice looks at
    every image, before `sample` draws from them. The summary counts prompts it separates.

    This is a default with teeth, because the leak is silent. A corpus in which every
    reference image and prompt is different is unaffected: each image is its own group.
    """
    content = {name: inputs.digest(root, name) for name in {row.reference for row in rows}}
    references = {row.sample_id: content[row.reference] for row in rows}
    if 1 < len(set(references.values())) < len(rows):
        return "reference", references
    return "prompt", {row.sample_id: row.prompt for row in rows}


def _check_repeated_outputs(rows: list[Row], files: dict[str, str]) -> None:
    """Refuse one output image listed under two names.

    Its copies could be given different verdicts, and could fall on both sides of the split,
    where a threshold would be tested on an image it was fitted on. Files are compared by
    content. Images that `sample` leaves out are not compared.
    """
    names: dict[str, list[str]] = {}
    for row in rows:
        names.setdefault(files[row.image], []).append(row.image)
    copies = sorted(sorted(found) for found in names.values() if len(found) > 1)
    if copies:
        raise PrepareError(
            "Cannot prepare this project. Nothing has been frozen.\n"
            + "\n".join(f"Same output image: {', '.join(found)}" for found in copies)
            + "\nKeep one file of each, and remove the others with their rows in the CSV files."
        )


def _prompts_on_both_sides(split_of: dict[str, str], by_id: dict[str, Row]) -> tuple[int, int]:
    """How many repeated prompts the split separated, and how many repeat at all."""
    sides: dict[str, list[str]] = {}
    for sample_id, side in split_of.items():
        if prompt := by_id[sample_id].prompt:
            sides.setdefault(prompt, []).append(side)
    repeated = [found for found in sides.values() if len(found) > 1]
    return sum(len(set(found)) > 1 for found in repeated), len(repeated)


def _references_on_both_sides(
    split_of: dict[str, str], by_id: dict[str, Row], files: dict[str, str]
) -> tuple[int, int]:
    """How many reference images, compared by content, are on both sides, and how many exist."""
    sides: dict[str, set[str]] = {}
    for sample_id, side in split_of.items():
        sides.setdefault(files[by_id[sample_id].reference], set()).add(side)
    return sum(len(found) > 1 for found in sides.values()), len(sides)


def _check_candidate_inputs(config: Project, rows: list[Row], specs: dict) -> None:
    """Refuse now if a declared candidate could not score every image.

    A metric that scores only part of the corpus cannot be compared with the others, so
    `bake-off` would have to stop after labelling. Stopping here costs no labelling time.
    """
    problems = []
    for name in (c.name for c in config.candidate_list):
        candidate = registry.configured(name, specs)
        if candidate is None:
            continue
        lacking = [
            row.sample_id for row in rows
            if not candidate.can_score({"prompt": row.prompt, "reference": row.reference})
        ]
        if lacking:
            what = " and ".join(
                need for need, wanted in (
                    ("prompt", candidate.needs_prompt),
                    ("reference image", candidate.needs_reference),
                ) if wanted
            )
            examples = ", ".join(sorted(lacking)[:3]) + (", …" if len(lacking) > 3 else "")
            images = "image lacks" if len(lacking) == 1 else "images lack"
            problems.append(
                f"{name} needs a {what} for every image; {len(lacking)} {images} one "
                f"({examples}). Add it to the metadata, or remove {name} from lensguard.yaml."
            )
    if problems:
        raise PrepareError(
            "Cannot prepare this project. Nothing has been frozen.\n" + "\n".join(problems)
        )


def _check_prompt_lengths(root: Path, config: Project, rows: list[Row], specs: dict) -> None:
    """Refuse a prompt that a declared metric cannot read to its end.

    The scorer would stop at it during `bake-off`, when neither the prompt nor the list of
    metrics can change any more. The prompt is not cut instead: the metric would judge the
    image by the beginning of the prompt, and the person labelling reads all of it.
    """
    metrics, images, problems, listed = [], set(), [], []
    for name in (c.name for c in config.candidate_list):
        candidate = registry.configured(name, specs)
        # A local judge gets the prompt inside its question to Ollama, without this fixed limit.
        if candidate is None or candidate.judge or not candidate.needs_prompt:
            continue
        limit, lengths = candidate.prompt_tokens([row.prompt for row in rows])
        over = sorted((row.sample_id, n) for row, n in zip(rows, lengths, strict=True) if n > limit)
        if not over:
            continue
        metrics.append(name)
        images.update(sample_id for sample_id, _ in over)
        problems.append(
            f"{name} reads up to {limit} tokens of a prompt; {len(over)} "
            f"{'image has' if len(over) == 1 else 'images have'} a longer one "
            f"({_examples([f'{sample_id}: {n}' for sample_id, n in over])})."
        )
        listed += [f"{sample_id}: the prompt has {n} tokens, {name} reads up to {limit}"
                   for sample_id, n in over]
    if not metrics:
        return
    listing = _save_problems(root, "\n".join(listed))
    raise PrepareError(
        "Cannot prepare this project. Nothing has been frozen.\n" + "\n".join(problems) + "\n"
        f"A token is a word or a part of a word. Shorten "
        f"{'this prompt' if len(images) == 1 else 'these prompts'} in {config.metadata}, or "
        f"remove {' and '.join(metrics)} from lensguard.yaml.\n"
        f"Full list saved to {listing}"
    )


def refuse_prepared(conn, project_root: Path) -> None:  # noqa: ANN001 - sqlite3.Connection
    """Refuse to prepare a project twice, and name the command that comes next instead.

    `bake-off` refuses a split without both verdicts, and files or settings that changed after
    `prepare`. Either is reported here, because labelling towards that refusal is wasted work.
    """
    if conn.execute("SELECT 1 FROM samples LIMIT 1").fetchone() is None:
        return
    refusal = "This project is already prepared. Its split was not changed.\n"
    if store.holdout_queries(conn):
        following = "studio"
    else:
        counts = store.label_counts(conn)
        following = "bake-off" if counts["labelled"] == counts["samples"] else "label"
        try:
            # First, because no restored file can bring a missing verdict into a frozen split.
            if following == "bake-off":
                bakeoff.check_verdicts(store.rows_for_split(conn, "calibration"),
                                       store.rows_for_split(conn, "heldout"))
            inputs.check(conn, project_root, ask_ollama=False)
        except RuntimeError as exc:
            raise PrepareError(refusal + textwrap.indent(str(exc), "  ")) from exc
    raise PrepareError(
        f"{refusal}"
        f"  Next: lensguard {following}\n"
        "  Different images, metrics or split settings need a new project folder."
    )


def prepare(
    conn,  # noqa: ANN001 - sqlite3.Connection; the ledger is opened by the caller
    config: Project,
    *,
    project_root: Path,
    specs: dict | None = None,
    check_models: Callable[[int], None] | None = None,
) -> dict:
    """Link the corpus, sample it, and freeze the split. Returns a summary of what was done.

    Refuses to run against a ledger that already holds samples. Re-freezing is not a
    recoverable operation: labels already collected refer to a split that would no longer
    exist, and "just re-run with a different seed" is the exact move the frozen split
    exists to prevent.

    `check_models` receives the number of linked images. It runs after every check that needs
    no model and before anything is written. It may download gigabytes, which would be wasted
    on a project that is then refused.
    """
    # Resolved once, here, rather than trusted from the caller. The CLI's default is
    # `Path(".")` — `cd myproject && lensguard prepare` is the most natural invocation there
    # is — and `scan_images` returns absolute paths, so an unresolved root made
    # `relative_to` raise a bare ValueError traceback on the commonest command in the tool.
    project_root = project_root.resolve()

    refuse_prepared(conn, project_root)

    # The checks below write a new list if problems remain. A list that is present is then current.
    (project_root / PROBLEMS_FILENAME).unlink(missing_ok=True)

    images_dir = (project_root / config.images).resolve()
    if not images_dir.is_relative_to(project_root):
        raise PrepareError(f"{images_dir} is outside the project.")
    images = scan_images(images_dir)
    problems = []
    metadata = {}
    if config.metadata is not None:
        if not (project_root / config.metadata).resolve().is_relative_to(project_root):
            raise PrepareError(f"{config.metadata} is outside the project.")
        try:
            metadata = read_metadata(project_root / config.metadata, problems)
        except (OSError, UnicodeError, csv.Error) as exc:
            raise PrepareError(f"Cannot read {config.metadata}: {exc}") from exc

    _validate_images(project_root, images, metadata, problems)
    group_by = config.split_config.group_by
    if group_by:
        _check_group_column(group_by, config.metadata, metadata)
    rows = link(images, metadata, project_root=project_root, group_by=group_by)
    by_id = {row.sample_id: row for row in rows}

    default, shared = (None, {}) if group_by else _default_groups(rows, project_root)
    keys = [(row.sample_id, row.group_key if group_by else shared[row.sample_id]) for row in rows]
    grouped_by = group_by or (default if any(k for _, k in keys) else None)

    seed = config.split_config.seed
    if config.sample is not None:
        keys = splitter.sample(keys, n=config.sample, seed=seed)
    if specs is None:
        try:
            specs = judges.describe(config.candidate_list)
        except judges.JudgeError as exc:
            raise PrepareError(str(exc)) from exc
    in_use = [by_id[sample_id] for sample_id, _ in keys]
    _check_candidate_inputs(config, in_use, specs)

    assignment = splitter.assign(
        keys,
        heldout_fraction=config.split_config.heldout_fraction,
        seed=seed,
        group_by=grouped_by,
    )

    files = [name for row in rows for name in (row.image, row.reference) if name]
    if config.metadata:
        files.append(config.metadata.as_posix())
    files.extend(c.scores.as_posix() for c in config.candidate_list if c.scores is not None)
    names = [c.name for c in config.candidate_list]
    if config.verdicts is not None:
        if not names:
            raise PrepareError("Specify candidates in lensguard.yaml to score imported verdicts.")
        if any(key.strip().lower() == "split" for entry in metadata.values() for key in entry):
            raise PrepareError("The metadata supplies a split. This workflow creates a new split.")
        files.append(config.verdicts.as_posix())
    labels = {}
    try:
        manifest = inputs.capture(project_root, files, names, workflow="prepared", config=config)
        _check_repeated_outputs([by_id[sample_id] for sample_id, _ in keys], manifest["files"])
        if config.verdicts is not None:
            labels = _read_verdicts(project_root / config.verdicts, images)
            name = config.verdicts.as_posix()
            if inputs.digest(project_root, name) != manifest["files"][name]:
                raise PrepareError(f"{name} changed during preparation.")
        from_files = supplied.candidates(manifest)
        _check_supplied_scores(project_root, list(from_files.values()), images,
                               [by_id[sample_id] for sample_id, _ in keys])
        for candidate in from_files.values():
            # The bytes checked must be the bytes frozen.
            if inputs.digest(project_root, candidate.scores) != candidate.scores_sha256:
                raise PrepareError(f"{candidate.scores} changed during preparation.")
    except inputs.InputError as exc:
        raise PrepareError(str(exc)) from exc

    if check_models is not None:
        check_models(len(images))
    # Counted by the tokenizer of each model, which arrives with its weights.
    _check_prompt_lengths(project_root, config, in_use, specs)

    # Imported verdicts are locked, so nobody labels those images in any order.
    order = [] if labels else splitter.labelling_order(assignment.split_of, seed=seed)
    position = {sample_id: i for i, sample_id in enumerate(order)}
    for sample_id, assigned in sorted(assignment.split_of.items()):
        row = by_id[sample_id]
        store.add_sample(
            conn, sample_id, assigned, row.image,
            prompt=row.prompt,
            reference=row.reference,
            metadata=row.metadata or None,
            group_key=assignment.group_of.get(sample_id),
            label_position=position.get(sample_id),
        )
    store.set_project(conn, config.project)
    if specs:
        manifest["judges"] = specs
    store.record_inputs(conn, manifest)
    for name in names:
        candidate = from_files.get(name) or registry.configured(name, specs)
        if candidate is not None:
            store.record_prepared(conn, name, candidate.model_snapshot or "")
    store.record_split_freeze(
        conn,
        group_by=grouped_by,
        seed=seed,
        heldout_fraction=config.split_config.heldout_fraction,
        groups=assignment.groups,
        units=len(assignment.split_of),
    )
    if labels:
        for sample_id in assignment.split_of:
            store.add_label(conn, sample_id, labels[sample_id], provenance=store.IMPORTED,
                            scores_were_blind=False)
    conn.commit()

    # Before labelling, say whether even perfect agreement could beat chance on held-out:
    # for the verdicts imported here, or for any mix of the verdicts still to be given.
    heldout = [sid for sid, side in assignment.split_of.items() if side == splitter.HELDOUT]
    heldout_verdicts = None
    if labels:
        accepts = sum(labels[sid] == "accept" for sid in heldout)
        heldout_verdicts = {"accept": accepts, "reject": len(heldout) - accepts}
        beats_chance = leaderboard.perfect_agreement_beats_chance(accepts, len(heldout) - accepts)
    else:
        beats_chance = leaderboard.heldout_can_beat_chance(len(heldout))

    return {
        "heldout_beats_chance": beats_chance,
        "heldout_verdicts": heldout_verdicts,
        "imported_verdicts": bool(labels),
        "found": len(images),
        "sampled": len(assignment.split_of),
        "counts": assignment.counts(),
        "groups": assignment.groups,
        "grouped": assignment.grouped,
        "group_by": grouped_by,
        "shared_references": _references_on_both_sides(assignment.split_of, by_id, manifest["files"]),
        "shared_prompts": _prompts_on_both_sides(assignment.split_of, by_id),
        "seed": seed,
        "supplied": {name: candidate.scores for name, candidate in from_files.items()},
    }
