"""Turn a folder of images into a project with a frozen split.

**This is the gate.** Every install, download, credential check and cost prompt belongs here, before the user labels a single image, because labelling ~150 images is ~25 minutes of unpaid effort and being interrupted afterwards is the worst moment in the
product. The ordering is load-bearing — validate, then download, then consent, and
only then freeze — because **the freeze is irreversible**, so a check that fails after it
leaves a project whose split cannot legitimately be redone.

🔴 **What the gate covers today.** Every candidate's packages are checked, and every
candidate's model weights are downloaded (`_fetch_weights` in `cli/main.py`), before the
split is frozen. Having the package and having the weights are different things, and
checking only the first is the trap. There is no credential check or cost prompt yet,
because no paid judge can run yet: `prepare` refuses a judge provider that has no scorer,
rather than freezing a split that `bake-off` would fail on after the labelling.

What it does do is the part that cannot be deferred: link the corpus, report what will be
excluded and why, and freeze a split that does not leak.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from lensguard.candidates import registry
from lensguard.cli import inputs
from lensguard.core import split as splitter
from lensguard.ledger import store
from lensguard.project import Project

IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp"})
ORPHANS_FILENAME = "orphans.txt"
REFERENCE_PROBLEMS_FILENAME = "missing-references.txt"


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
    found = sorted(
        p for p in images_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )
    if not found:
        raise PrepareError(
            f"{images_dir} contains no images "
            f"({', '.join(sorted(IMAGE_SUFFIXES))})."
        )
    return found


def read_metadata(path: Path) -> dict[str, dict[str, str]]:
    """The metadata CSV, keyed by filename.

    Matching is on the filename, which is what a user expects and can see for
    themselves. Both `filename` and `image` are accepted as the key column: people
    write both, and refusing one to enforce a preference is a rule for its own sake.
    """
    if not path.exists():
        raise PrepareError(f"no metadata file at {path}.")

    with path.open(newline="", encoding="utf-8") as fh:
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
            if name:
                # Keyed on the bare filename so a metadata file may write `renders/a.png`
                # or `a.png` and mean the same image.
                rows[Path(name).name] = {k: (v or "").strip() for k, v in row.items()}
    return rows


def link(
    images: list[Path],
    metadata: dict[str, dict[str, str]],
    *,
    images_dir: Path,
    project_root: Path,
    group_by: str | None,
) -> tuple[list[Row], list[str]]:
    """Join images to metadata. Returns the rows and the orphans.

    An orphan is an image with no metadata row. It is **kept**, not dropped: an image
    without a *prompt* is still judgeable by the image-to-image candidates, and deciding for
    the user that it is worthless would be a silent narrowing of their corpus. What matters
    is that the consequence is stated per candidate.

    An image with no *reference* is a different matter — see `check_references`. Under the
    img2img lock nothing can score it at all, so keeping it would mean asking a human to
    spend a verdict on a sample no candidate will ever be compared against.
    """
    rows: list[Row] = []
    orphans: list[str] = []
    for image in images:
        name = image.name
        meta = metadata.get(name)
        if meta is None:
            orphans.append(str(image.relative_to(images_dir)))
        entry = meta or {}
        group = (entry.get(group_by) or None) if group_by else None
        rows.append(
            Row(
                sample_id=image.stem,
                image=str(image.relative_to(project_root)),
                prompt=entry.get("prompt") or None,
                reference=entry.get("reference") or None,
                group_key=group,
                metadata={
                    k: v for k, v in entry.items()
                    if v and k not in {"filename", "image", "prompt", "reference"}
                },
            )
        )
    return rows, orphans


def check_references(rows: list[Row], *, project_root: Path) -> list[str]:
    """Every sample must carry a reference image, and it must be on disk.

    🔴 **v1 is img2img only.** A sample is a *pair* — the source
    image and the generation made from it — and without the source no candidate can score
    it: `dino` and `lpips` compare against it directly, and a corpus where they cannot run
    leaves only the text metrics, which is not the product.

    Checked here, before the freeze, for the same reason weights are fetched here: a
    reference that turns out to be missing at `bake-off` is a failure *after* the labelling,
    and the labelling is the part that cannot be redone.

    Returns the offending sample ids. The caller decides how loudly to fail.
    """
    problems = []
    for row in rows:
        if not row.reference:
            problems.append(f"{row.sample_id}: no reference image")
            continue
        path = (project_root / row.reference).resolve()
        if not path.is_relative_to(project_root.resolve()):
            problems.append(f"{row.sample_id}: reference {row.reference} is outside the project")
        elif not path.exists():
            problems.append(f"{row.sample_id}: reference {row.reference} is not on disk")
    return problems


def _default_group_key(row: Row) -> str | None:
    """With no declared grouping column, group by prompt where there is one.

    This is a default with teeth, so it is worth saying why it is on rather than off.
    Text-to-image corpora repeat prompts — a typical one has ~3 renders per prompt — and
    a per-image split there leaks silently. Defaulting to *no* grouping would make the
    dangerous case the quiet one. A corpus with unique prompts is unaffected: every row
    becomes its own group and the split is per-image anyway.
    """
    return row.prompt


def prepare(
    conn,  # noqa: ANN001 - sqlite3.Connection; the ledger is opened by the caller
    config: Project,
    *,
    project_root: Path,
) -> dict:
    """Link the corpus, sample it, and freeze the split. Returns a summary of what was done.

    Refuses to run against a ledger that already holds samples. Re-freezing is not a
    recoverable operation: labels already collected refer to a split that would no longer
    exist, and "just re-run with a different seed" is the exact move the frozen split
    exists to prevent.
    """
    # Resolved once, here, rather than trusted from the caller. The CLI's default is
    # `Path(".")` — `cd myproject && lensguard prepare` is the most natural invocation there
    # is — and `scan_images` returns absolute paths, so an unresolved root made
    # `relative_to` raise a bare ValueError traceback on the commonest command in the tool.
    project_root = project_root.resolve()

    if conn.execute("SELECT 1 FROM samples LIMIT 1").fetchone() is not None:
        raise PrepareError(
            "this project already has a frozen split. Preparing again would reshape it, "
            "and any labels already collected refer to the split as it stands. Start a "
            "new project directory instead."
        )

    images_dir = (project_root / config.images).resolve()
    images = scan_images(images_dir)

    metadata: dict[str, dict[str, str]] = {}
    if config.metadata is not None:
        metadata = read_metadata((project_root / config.metadata).resolve())

    group_by = config.split_config.group_by
    rows, orphans = link(
        images, metadata,
        images_dir=images_dir, project_root=project_root, group_by=group_by,
    )

    by_id = {row.sample_id: row for row in rows}
    if len(by_id) != len(rows):
        seen: set[str] = set()
        clash = next(r.sample_id for r in rows if r.sample_id in seen or seen.add(r.sample_id))
        raise PrepareError(
            f"two images share the filename {clash!r} in different subfolders, so they "
            "cannot both be identified by it. Rename one."
        )

    # 🔴 The img2img lock, enforced before anything is frozen.
    missing_refs = check_references(rows, project_root=project_root)
    if missing_refs:
        listing = project_root / REFERENCE_PROBLEMS_FILENAME
        listing.write_text("\n".join(missing_refs) + "\n", encoding="utf-8")
        # The first few inline: "12 samples have no usable reference" does not say whether
        # the column is absent, a file is missing, or a path escapes the project — three
        # different fixes. The file has them all; the message shows enough to act on.
        examples = "\n".join(f"      {p}" for p in missing_refs[:3])
        more = f"\n      … and {len(missing_refs) - 3} more" if len(missing_refs) > 3 else ""
        raise PrepareError(
            f"{len(missing_refs)} of {len(rows)} samples have no usable reference image.\n"
            f"{examples}{more}\n"
            "    LensGuard v1 evaluates image-to-image generation: every sample is a source\n"
            "    image plus the generation made from it, and without the source neither\n"
            "    `dino` nor `lpips` can score it.\n"
            "    Add a `reference` column to your metadata, or remove those images.\n"
            f"    Full list → {listing}\n"
            "    Nothing has been frozen."
        )

    keys = [
        (row.sample_id, row.group_key if group_by else _default_group_key(row))
        for row in rows
    ]
    grouped_by = group_by or ("prompt" if any(k for _, k in keys) else None)

    seed = config.split_config.seed
    if config.sample is not None:
        keys = splitter.sample(keys, n=config.sample, seed=seed)

    assignment = splitter.assign(
        keys,
        heldout_fraction=config.split_config.heldout_fraction,
        seed=seed,
        group_by=grouped_by,
    )

    files = [name for row in rows for name in (row.image, row.reference) if name]
    if config.metadata:
        files.append(str(config.metadata))
    names = [c.name for c in config.candidate_list]
    try:
        manifest = inputs.capture(project_root, files, names, workflow="prepared", config=config)
    except inputs.InputError as exc:
        raise PrepareError(str(exc)) from exc

    for sample_id, assigned in sorted(assignment.split_of.items()):
        row = by_id[sample_id]
        store.add_sample(
            conn, sample_id, assigned, row.image,
            prompt=row.prompt,
            reference=row.reference,
            metadata=row.metadata or None,
            group_key=assignment.group_of.get(sample_id),
        )
    store.set_project(conn, config.project)
    store.record_inputs(conn, manifest)
    for name in names:
        candidate = registry.get(name)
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
    conn.commit()

    orphan_file = None
    if orphans:
        orphan_file = project_root / ORPHANS_FILENAME
        orphan_file.write_text("\n".join(orphans) + "\n", encoding="utf-8")

    return {
        "found": len(images),
        "matched": len(images) - len(orphans),
        "orphans": orphans,
        "orphan_file": orphan_file,
        "sampled": len(assignment.split_of),
        "counts": assignment.counts(),
        "groups": assignment.groups,
        "grouped": assignment.grouped,
        "group_by": grouped_by,
        "seed": seed,
    }
