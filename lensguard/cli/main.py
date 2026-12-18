"""The `lensguard` command.

Output style is deliberate: elapsed facts, never a percentage we cannot compute, and every
limitation stated where the number it qualifies is shown rather than in a footnote. If the
report is unpleasant reading, that is the report being right.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Annotated

import typer

from lensguard import project as config_file
from lensguard.cli import bakeoff, importer, prepare, scoring
from lensguard.core import artifact, leaderboard
from lensguard.core import split as splitter
from lensguard.ledger import db, store

app = typer.Typer(
    name="lensguard",
    help="Measure how well each image-quality metric agrees with blind human judgements "
    "on images it has not seen, and screen out the ones that do not beat chance.",
    no_args_is_help=True,
    add_completion=False,
)

DEFAULT_DB = Path(db.DB_FILENAME)


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{100 * value:.1f}%"


def _signed(value: float | None) -> str:
    return "—" if value is None else f"{value:+.2f}"


def _project_name(directory: Path) -> str:
    """The project's declared name, or the fallback.

    A broken config is reported here rather than ignored: silently falling back to
    "corpus" would let someone import a whole corpus under the wrong name and only find
    out when the Studio showed it.
    """
    found = config_file.find(directory)
    if found is None:
        return "corpus"
    try:
        return config_file.load(found).project
    except config_file.ConfigError as exc:
        typer.secho(f"✗ {exc}", fg=typer.colors.RED)
        raise typer.Exit(1) from None


EXAMPLE_CONFIG = """\
# LensGuard project — edit the two paths, the rest is sensible defaults.
# `init` writes this config only; it never copies or generates your data.
# Recommended layout: ./images, ./references, and ./metadata.csv.
#
# LensGuard v1 evaluates image-to-image generation, so every row needs a `reference`:
# the source image its generation started from. `filename,prompt,reference`.

images:   ./images            # ← your generated images
metadata: ./metadata.csv      # ← CSV: filename, prompt, reference

sample: 150        # about 150 for a first test, about 250 to compare close candidates
split:  0.7        # calibration / held-out. Frozen at prepare time, never recomputed.

candidates:
  - clip
  - dino
  - siglip
"""


def _prepare_demo() -> Path:
    """Assemble the demo project and return it ready to serve.

    Extracted from the command so it is testable without starting the server. The image fetch
    can fail (offline, or the asset not yet public); the report is computed from the corpus
    scores, so this degrades to blank thumbnails rather than no demo. Idempotent — a second
    run neither re-imports nor re-derives.
    """
    from lensguard import demo  # noqa: PLC0415 — package data, keeps `--help` fast

    project = demo.demo_project_dir()
    try:
        demo.ensure_demo_project()
    except demo.DemoError as exc:
        typer.secho(f"\n  ⚠ Couldn't fetch the demo images: {exc}", fg=typer.colors.YELLOW)
        typer.secho(
            "  Opening the report without them — the leaderboard is from the scores, not the "
            "images.",
            fg=typer.colors.YELLOW,
        )

    with db.open_ledger(project / db.DB_FILENAME) as conn:
        if store.counts(conn)["samples"] == 0:
            typer.echo("  Building the demo ledger and deriving (one time)…")
            importer.load(
                conn, demo.CORPUS, project=demo.PROJECT_NAME, source=demo.SCORE_SOURCE
            )
        if store.latest_run(conn) is None:
            bakeoff.run(conn, project / artifact.DEFAULT_FILENAME)
    return project


@app.command("demo")
def demo_command(
    port: Annotated[int | None, typer.Option("--port", help="Preferred port.")] = None,
    no_browser: Annotated[bool, typer.Option("--no-browser")] = False,
) -> None:
    """Open the Studio on a pre-scored demo project.

    The demo ships pre-computed scores (DreamBench++ concept preservation),
    so the report is derived live with no model download, account or
    configuration. Images are fetched once on first run and cached; without
    them the report opens with blank thumbnails.
    """
    from lensguard.server.run import serve  # noqa: PLC0415 — keeps `--help` fast

    typer.echo("\n  Opening the demo: DreamBench++ concept preservation.")
    typer.secho(
        "  150 image pairs rated by one DreamBench++ rater; the report derives live, with no "
        "model download.",
        fg=typer.colors.BRIGHT_BLACK,
    )
    project = _prepare_demo()
    serve(project, port=port, open_browser=not no_browser)


@app.command("init")
def init(
    directory: Annotated[Path, typer.Argument(help="Project directory.")] = Path("."),
    example: Annotated[bool, typer.Option("--example", help="Write a working config.")] = False,
) -> None:
    """Write a working `lensguard.yaml`; do not copy or generate any user data.

    The command may create the project directory, but the only file it writes is the config.
    Point that config at your generated images and metadata CSV before running `prepare`.
    """
    if not example:
        typer.secho(
            "  ⓘ Run `lensguard init --example` to write a working configuration;\n"
            "    `init` without `--example` writes nothing.",
            fg=typer.colors.YELLOW,
        )
        raise typer.Exit(1)

    target = directory / config_file.CONFIG_FILENAME
    if target.exists():
        typer.secho(f"{target} already exists — not overwriting it.", fg=typer.colors.RED)
        raise typer.Exit(1)

    directory.mkdir(parents=True, exist_ok=True)
    target.write_text(EXAMPLE_CONFIG, encoding="utf-8")
    typer.echo(f"\n  Wrote {target}")
    typer.echo("  Edit the two paths at the top, then run: lensguard prepare\n")


@app.command("prepare")
def prepare_project(
    directory: Annotated[Path, typer.Argument(help="Project directory.")] = Path("."),
) -> None:
    """Link the corpus, report what will be excluded, and freeze the split.

    The split cannot be changed afterwards, so a disappointing result
    cannot be improved by splitting again. Everything that can be checked
    is checked first.
    """
    ledger_path = directory / db.DB_FILENAME
    found = config_file.find(directory)
    if found is None:
        typer.secho(
            f"no {config_file.CONFIG_FILENAME} in {directory}. "
            "Run `lensguard init --example` to write one.",
            fg=typer.colors.RED,
        )
        raise typer.Exit(1)

    try:
        config = config_file.load(found)
    except config_file.ConfigError as exc:
        typer.secho(f"✗ {exc}", fg=typer.colors.RED)
        raise typer.Exit(1) from None

    names = [c.name for c in config.candidate_list]
    if names and not _report_availability(names):
        raise typer.Exit(1)

    with db.open_ledger(ledger_path) as conn:
        try:
            summary = prepare.prepare(conn, config, project_root=directory)
        except (prepare.PrepareError, splitter.SplitError) as exc:
            typer.secho(f"✗ {exc}", fg=typer.colors.RED)
            raise typer.Exit(1) from None
        # Recorded after the corpus is accepted, so a run that failed validation does not
        # leave the ledger claiming candidates were prepared for a project that has none.
        _record_prepared(conn, names)
        conn.commit()

    _print_prepare(summary, ledger_path)


def _report_availability(names: list[str]) -> bool:
    """Check what can be checked, and be explicit about what cannot.

    Returns False when something is missing. Package and weights are separate checks
    because they are separate failures — and the second is the expensive one, which is why
    `_fetch_weights` runs here rather than at the first scoring run.
    """
    from lensguard.candidates import availability, registry  # noqa: PLC0415 — keeps --help lean

    results = availability.check(names)
    unknown = [r.candidate for r in results if not r.known]
    if unknown:
        typer.secho(
            f"✗ unknown candidate(s): {', '.join(unknown)}.\n"
            "    Known: " + ", ".join(registry.names()) + ", ollama:<model>, openai:<model>",
            fg=typer.colors.RED,
        )
        return False

    # 🔴 A separate message from "unknown", because it is a different fact. We know exactly
    # what `openai:gpt-4o-mini` is; we cannot run it yet. Calling that unknown would send someone
    # hunting for a typo, and letting it through is worse still: a judge passes the extras
    # check (it needs none) and the weight pre-fetch (it has no weights), so `prepare` would
    # freeze the split and `bake-off` would fail *after* the corpus was labelled.
    unimplemented = [r.candidate for r in results if r.known and not r.implemented]
    if unimplemented:
        typer.secho(
            f"✗ not implemented yet: {', '.join(unimplemented)}.\n"
            "    This judge provider has no scorer yet, so a run naming it would fail\n"
            "    after you had labelled. Remove it from lensguard.yaml for now.\n"
            f"    Working today: {', '.join(registry.names())}, ollama:<model>.",
            fg=typer.colors.RED,
        )
        return False

    hint = availability.install_hint(results)
    if hint:
        missing = ", ".join(r.candidate for r in results if r.missing)
        typer.secho(f"✗ {missing} need a dependency you don't have.\n    {hint}",
                    fg=typer.colors.RED)
        return False

    typer.echo(f"\n  Candidates available: {', '.join(r.candidate for r in results)}")
    return _fetch_weights(names)


def _fetch_weights(names: list[str]) -> bool:
    """Download every candidate's weights now, so nothing downloads mid-run.

    🔴 This is the point of doing every download before labelling. Labelling ~150 images is ~25 minutes of
    unpaid effort, and a 600 MB fetch *after* that is the moment someone closes the
    terminal for good. Having the package and having the weights are different things, and
    catching only the first is the trap.

    Idempotent: the hub cache makes a second run a no-op, so a re-run costs nothing and the
    second line of output tells the truth about that.
    """
    from lensguard.candidates import registry  # noqa: PLC0415 — stdlib-only

    wanted = [c for c in (registry.get(n) for n in names) if c and c.model_id]
    if not wanted:
        typer.secho(
            "  ⓘ No candidate here downloads weights, so nothing to fetch.",
            fg=typer.colors.BRIGHT_BLACK,
        )
        return True

    typer.echo("\n  Fetching model weights, so nothing downloads mid-run:")
    for candidate in wanted:
        # On its own line, finished with a newline: a first fetch prints the hub's real
        # byte-count progress bar, and sharing a line with it garbles both. Elapsed time
        # follows underneath.
        typer.echo(f"    {candidate.name:<8} {candidate.model_snapshot}")
        start = time.monotonic()
        try:
            candidate.prefetch()
        except Exception as exc:  # noqa: BLE001 — every failure here is the user's to see
            typer.secho(f"    {'':<8} failed", fg=typer.colors.RED)
            # Named in full: a truncated network error sends someone to the wrong problem.
            typer.secho(f"      {type(exc).__name__}: {exc}", fg=typer.colors.RED)
            typer.secho(
                "    Nothing has been frozen. Fix this and run `lensguard prepare` again.",
                fg=typer.colors.RED,
            )
            return False
        # Elapsed, never a percentage — the hub reports its own progress and we cannot
        # compute one for a cached no-op.
        typer.secho(f"    {'':<8} done ({time.monotonic() - start:.1f}s)",
                    fg=typer.colors.GREEN)
    return True


def _record_prepared(conn, names: list[str]) -> None:  # noqa: ANN001 - sqlite3.Connection
    from lensguard.candidates import registry  # noqa: PLC0415 — stdlib-only

    for name in names:
        candidate = registry.get(name)
        if candidate is not None:
            store.record_prepared(conn, name, candidate.model_snapshot or "")


def _print_prepare(summary: dict, ledger_path: Path) -> None:
    counts = summary["counts"]
    typer.echo(f"\n  Scanned {summary['found']} images  ·  {summary['matched']} matched metadata")

    if summary["orphans"]:
        n = len(summary["orphans"])
        typer.secho(
            f"\n  ⚠ {n} image(s) have no metadata row.\n"
            "     Excluded from: any candidate that needs a prompt (clip, judges).\n"
            "     Still usable by: reference-only candidates (dino).\n"
            f"     Full list → {summary['orphan_file']}",
            fg=typer.colors.YELLOW,
        )

    typer.echo(
        f"\n  🔒 Split frozen: {counts['calibration']} calibration / "
        f"{counts['heldout']} held-out  (seed {summary['seed']})"
    )
    typer.echo("     Locked in the ledger before labelling — it cannot be reshaped later.")

    if summary["grouped"]:
        # The honest disclosure the grouping buys. The interval maths still uses the image
        # count, so saying nothing here would let the report overstate its own precision.
        typer.secho(
            f"\n  ⓘ Grouped by {summary['group_by']}: {summary['sampled']} images in "
            f"{summary['groups']} groups.\n"
            "    Images sharing a group stay on the same side, so no group is fitted and\n"
            "    validated at once. But the effective sample size is the group count, and\n"
            f"    confidence intervals are computed on {summary['sampled']} — they will be\n"
            "    narrower than the evidence supports. Read them with that in mind.",
            fg=typer.colors.BRIGHT_BLACK,
        )

    typer.echo(f"\n  Ready → {ledger_path}")
    typer.echo("  Next: lensguard label\n")


@app.command("import")
def import_corpus(
    csv_path: Annotated[Path, typer.Argument(help="A CSV of samples, scores and verdicts.")],
    project: Annotated[
        str | None, typer.Option(help="Project name. Defaults to lensguard.yaml's.")
    ] = None,
    ledger: Annotated[Path, typer.Option("--db", help="Ledger file.")] = DEFAULT_DB,
    source: Annotated[
        str | None, typer.Option("--source", help="Declared source for all imported scores.")
    ] = None,
) -> None:
    """Load a pre-scored corpus into a ledger.

    This is the path for a corpus whose scores and human verdicts already exist. LensGuard
    records the verdicts as imported; it cannot verify whether the labellers could see
    candidate scores.

    Each candidate requires one scoring procedure. For separate sources, use
    <name>_score_source and optionally <name>_score_snapshot in the CSV.
    """
    if ledger.exists():
        typer.secho(
            f"{ledger} already exists. Delete it or pass --db to import somewhere else.",
            fg=typer.colors.RED,
        )
        raise typer.Exit(1)

    name = project or _project_name(ledger.parent)

    try:
        with db.open_ledger(ledger) as conn:
            summary = importer.load(conn, csv_path, project=name, source=source)
    except importer.CorpusError as exc:
        # `open_ledger` creates and migrates the file the moment it opens — before `load`
        # validates the CSV — so a rejected corpus would otherwise leave an empty ledger
        # behind, and the guard above would then refuse the retry with "already exists".
        # That guard proved the file did not exist on entry, so removing it here deletes
        # only what this command just created.
        ledger.unlink(missing_ok=True)
        typer.secho(f"✗ {exc}", fg=typer.colors.RED)
        raise typer.Exit(1) from None

    counts = summary["counts"]
    typer.echo(f"\n  {summary['samples']} samples → {ledger}")
    typer.echo(f"  {summary['labelled']} labelled  ·  " + "  ·  ".join(
        f"{k} {v}" for k, v in sorted(counts["verdicts"].items())
    ))
    typer.echo("  splits: " + "  ".join(
        f"{k} {v}" for k, v in sorted(counts["splits"].items())
    ))
    total = summary["samples"]
    if summary["candidates"]:
        typer.echo("\n  scored:")
        for candidate, n in sorted(summary["candidates"].items()):
            note = "" if n == total else f"   ← only {n} of {total}"
            typer.echo(f"    {candidate:<12} {n:>4}{note}")
    # A corpus arrives either ready to derive from or waiting to be judged, and pointing at
    # `bake-off` before a single verdict exists sends someone to a screen that can only tell
    # them there is nothing to report.
    nxt = "lensguard bake-off" if summary["labelled"] else "lensguard label"
    typer.echo(f"\n  Next: {nxt}\n")


def _prepare_late_additions(conn, names: list[str]) -> bool:  # noqa: ANN001 - sqlite3.Connection
    """Fetch weights for anything added to the config since `prepare`.

    🔴 The protected window has a back door without this. `prepare` fetches what the config
    named *at the time*; edit `lensguard.yaml` afterwards to add `siglip`, and the first
    `bake-off` would download 800 MB part-way through a run — exactly the surprise the gate
    exists to prevent, arriving after the labelling rather than before it.

    This step is allowed ("two candidates added since prepare — preparing them first")
    because the user chose it seconds ago and it announces itself before any compute
    starts. What it may never do is happen silently, mid-run.
    """
    from lensguard.candidates import registry  # noqa: PLC0415 — stdlib-only

    prepared = store.prepared_snapshots(conn)
    late = []
    for name in names:
        candidate = registry.get(name)
        expected = candidate.model_snapshot if candidate else None
        if prepared.get(name) != (expected or ""):
            late.append(name)
    if not late:
        return True

    if not _report_availability(late):
        return False
    _record_prepared(conn, late)
    conn.commit()
    return True


def _score_corpus(conn, project_root: Path) -> bool:  # noqa: ANN001 - sqlite3.Connection
    """Run every candidate the config declares. Returns False if it could not finish.

    A project with no config has nothing to score — that is the `import` path, where the
    scores arrived in the CSV. Saying so is better than silently doing nothing, because
    "no scoring happened" and "scoring found nothing to do" look identical afterwards.
    """
    found = config_file.find(project_root)
    if found is None:
        return True
    try:
        config = config_file.load(found)
    except config_file.ConfigError as exc:
        typer.secho(f"✗ {exc}", fg=typer.colors.RED)
        return False

    names = [c.name for c in config.candidate_list]
    if not names:
        return True
    try:
        scoring.check_sources(conn, names)
    except scoring.ScoringError as exc:
        typer.secho(f"✗ {exc}", fg=typer.colors.RED)
        return False
    if not _prepare_late_additions(conn, names):
        return False

    def started(candidate, pending: int) -> None:
        if pending == 0:
            typer.secho(
                f"  {candidate.name:<20} already scored — nothing to recompute",
                fg=typer.colors.BRIGHT_BLACK,
            )
            return
        # Named before the work starts (so a long pass is legible while it runs, not only
        # in hindsight) and finished with a newline: loading a checkpoint prints its own
        # progress bar, and sharing a line with it garbles both. Same shape as the weight
        # fetch above.
        typer.echo(f"  {candidate.name:<20} scoring {pending} images")
        if ":" in candidate.name:
            typer.secho(
                f"  {'':<20} waiting for Ollama — the first response may load the model",
                fg=typer.colors.BRIGHT_BLACK,
            )

    def progressed(candidate, completed: int, total: int) -> None:  # noqa: ARG001
        # This percentage is exact work completed, not an ETA. Image costs vary, especially
        # when the first request loads a model, so LensGuard deliberately predicts no time.
        percent = completed * 100 // total
        typer.echo(
            f"\r  {'':<20} processed {completed}/{total} images ({percent:>3}%)",
            nl=completed == total,
        )

    def finished(result: scoring.CandidateResult) -> None:
        if result.scored == 0 and result.skipped == 0:
            return
        # Elapsed is retrospective; the progress percentage above never pretends it is an ETA.
        minutes, seconds = divmod(int(result.seconds), 60)
        typer.secho(f"  {'':<20} done ({minutes}:{seconds:02d})", fg=typer.colors.GREEN)
        if result.reason:
            typer.secho(f"  {'':<20} ⚠ {result.reason}", fg=typer.colors.YELLOW)

    typer.echo("")
    try:
        scoring.score_corpus(
            conn,
            names,
            project_root=project_root,
            on_start=started,
            on_progress=progressed,
            on_finish=finished,
        )
    except scoring.ScoringError as exc:
        typer.secho(f"\n✗ {exc}", fg=typer.colors.RED)
        return False
    except ImportError as exc:
        # The metrics extra is missing. `prepare` checks for this, but a project can be
        # moved to another machine between the two commands.
        typer.secho(
            f"\n✗ scoring needs a dependency that is not installed: {exc}\n"
            '    pip install "lensguard[metrics]"',
            fg=typer.colors.RED,
        )
        return False
    return True


@app.command("bake-off")
def bake_off(
    ledger: Annotated[Path, typer.Option("--db", help="Ledger file.")] = DEFAULT_DB,
    out: Annotated[Path, typer.Option("--out", help="Where to freeze the result.")] = Path(
        artifact.DEFAULT_FILENAME
    ),
) -> None:
    """Score the corpus, fit thresholds on calibration, validate once on held-out, freeze.

    Scores are computed here rather than at `prepare`, so that no score
    exists while verdicts are being collected.
    """
    if not ledger.exists():
        typer.secho(f"no ledger at {ledger}. Run `lensguard import` first.", fg=typer.colors.RED)
        raise typer.Exit(1)

    with db.open_ledger(ledger) as conn:
        # After the first successful held-out evaluation, even computing a newly-added
        # candidate would be wasted work: this project can only return its exact cached
        # result. Check the lock before model loading or image scoring.
        locked = bool(store.holdout_queries(conn))
        if not locked and not _score_corpus(conn, ledger.parent):
            raise typer.Exit(1)
        try:
            report, cached = bakeoff.run(conn, out)
        except RuntimeError as exc:
            typer.secho(f"✗ {exc}", fg=typer.colors.RED)
            raise typer.Exit(1) from None

        _print_report(report, cached=cached, out=out, conn=conn)


@app.command("label")
def label(
    project: Annotated[Path, typer.Argument(help="Project directory.")] = Path("."),
    port: Annotated[int | None, typer.Option("--port", help="Preferred port.")] = None,
    no_browser: Annotated[bool, typer.Option("--no-browser")] = False,
) -> None:
    """Open the Studio's Label screen and collect blind verdicts.

    Each verdict is saved as it is given, so labelling can be stopped and resumed.
    Blind labelling cannot be repeated by someone who has already seen the images,
    so a lost verdict could not be redone.
    """
    from lensguard.server.run import serve  # noqa: PLC0415 — keeps `--help` fast

    ledger = project / db.DB_FILENAME
    if not ledger.exists():
        typer.secho(
            f"no ledger at {ledger}. Run `lensguard import` in that directory first.",
            fg=typer.colors.RED,
        )
        raise typer.Exit(1)

    with db.open_ledger(ledger) as conn:
        counts = store.counts(conn)
        remaining = len(store.unlabelled_samples(conn))

    if remaining == 0:
        typer.secho(
            f"  ⓘ All {counts['samples']} samples already carry a verdict — there is "
            "nothing to label.\n    Run `lensguard bake-off` to derive from them.",
            fg=typer.colors.YELLOW,
        )
    else:
        typer.echo(f"\n  {remaining} of {counts['samples']} samples still need a verdict.")
        typer.secho(
            "  Scores are computed only by `bake-off`, so none can be shown during "
            "labelling.",
            fg=typer.colors.BRIGHT_BLACK,
        )

    serve(project, port=port, open_browser=not no_browser, screen="label")


@app.command("studio")
def studio(
    project: Annotated[Path, typer.Argument(help="Project directory.")] = Path("."),
    port: Annotated[int | None, typer.Option("--port", help="Preferred port.")] = None,
    no_browser: Annotated[bool, typer.Option("--no-browser")] = False,
) -> None:
    """Open the Studio on this project's report.

    The Studio shows the stored result of the last bake-off and cannot start a new
    one, so opening or refreshing it never re-reads held-out data.
    """
    from lensguard.server.run import serve  # noqa: PLC0415 — keeps `--help` fast

    ledger = project / db.DB_FILENAME
    if not ledger.exists():
        typer.secho(
            f"no ledger at {ledger}. Run `lensguard import` in that directory first.",
            fg=typer.colors.RED,
        )
        raise typer.Exit(1)

    with db.open_ledger(ledger) as conn:
        if store.latest_run(conn) is None:
            typer.secho(
                "  ⓘ No bake-off has been run yet, so the report will be empty.\n"
                "    Run `lensguard bake-off` to produce one.",
                fg=typer.colors.YELLOW,
            )

    serve(project, port=port, open_browser=not no_browser)


def _score_credit(report: dict, candidate: str) -> str:
    info = report.get("score_provenance", {}).get(candidate, {})
    if info.get("origin") == store.LENSGUARD:
        return "Computed by LensGuard"
    if info.get("origin") == store.IMPORTED:
        return f"Imported · {info['source']}" if info.get("source") else "Imported"
    return "Source unknown"


def _print_report(report: dict, *, cached: bool, out: Path, conn) -> None:
    corpus = report["corpus"]

    typer.echo("")
    if cached:
        typer.secho(
            "  Nothing changed since the last run — showing the stored result.\n"
            "  Held-out data was not evaluated again.",
            fg=typer.colors.BRIGHT_BLACK,
        )
        typer.echo("")

    typer.echo(
        f"  {report['project']}  ·  {corpus['labelled']} labelled  ·  "
        f"{corpus['calibration']} calibration / {corpus['heldout']} held-out"
    )
    if corpus.get("label_provenance") in ("imported", "mixed"):
        typer.secho(
            "  ⓘ These verdicts were imported, not collected by LensGuard. Whether the\n"
            "    labeller could see a score is the source's claim, not something this\n"
            "    tool verified.",
            fg=typer.colors.YELLOW,
        )
    if not corpus["all_labels_blind"]:
        typer.secho(
            "  ⚠ Some labels were made with a score visible. The derivation is circular.",
            fg=typer.colors.RED,
        )
    frozen = corpus.get("split_freeze")
    if frozen and frozen["grouped"]:
        # The disclosure grouping buys. The intervals below are computed on the row count,
        # so leaving this unsaid would let them overstate their own precision.
        typer.secho(
            f"  ⓘ Split grouped by {frozen['group_by']}: {frozen['units']} images in "
            f"{frozen['groups']} groups. No group is fitted and validated at once, but\n"
            f"    the effective sample size is {frozen['groups']}, and the intervals below "
            f"are computed on {frozen['units']}.\n"
            "    Read them as narrower than the evidence supports.",
            fg=typer.colors.YELLOW,
        )
    typer.echo("")

    typer.echo(f"  {'candidate':<14}{'held-out J':>12}   {'95% CI':<18}{'verdict'}")
    typer.echo(f"  {'─' * 62}")
    for row in report["leaderboard"]:
        credit = _score_credit(report, row["candidate"])
        if not row["applicable"]:
            typer.secho(
                f"  {row['candidate']:<14}{'skipped':>12}   {row['skipped_reason']}",
                fg=typer.colors.BRIGHT_BLACK,
            )
            if row["coverage"] and not row.get("composite"):
                typer.echo(f"    {credit}")
            continue
        h = row["heldout"]
        ci = f"({_signed(h['j_low'])} – {_signed(h['j_high'])})"
        if h["beats_chance"]:
            verdict, colour = "beats chance", typer.colors.GREEN
        elif row["ties_with"]:
            verdict, colour = f"ties {', '.join(row['ties_with'])}", typer.colors.YELLOW
        else:
            verdict, colour = "no better than chance", typer.colors.RED
        typer.secho(
            f"  {row['candidate']:<14}{_signed(h['youden_j']):>12}   {ci:<18}{verdict}",
            fg=colour,
        )
        if not row.get("composite"):
            typer.echo(f"    {credit}")

    honesty = report["honesty"]
    typer.echo("")
    if honesty["selection_effect"]:
        typer.secho(f"  ⚠ Selection effect. {honesty['selection_effect']}", fg=typer.colors.YELLOW)
    if honesty["labels_to_separate"]:
        label_estimate = honesty["labels_to_separate"]
        if type(label_estimate) in (int, float):
            label_estimate = leaderboard.rough_label_scale(label_estimate)
        typer.secho(
            f"  ⚠ Cannot separate the leaders at this sample size. "
            f"A rough estimate suggests {label_estimate} more labels "
            "would be needed.",
            fg=typer.colors.YELLOW,
        )
    if honesty["majority_baseline"]:
        typer.secho(
            f"  ⓘ Always answering with the majority class agrees "
            f"{_pct(honesty['majority_baseline'])} of the time — which is why this reports "
            "J, not accuracy.",
            fg=typer.colors.BRIGHT_BLACK,
        )

    queries = store.holdout_queries(conn)
    if len(queries) > 1:
        typer.secho(
            f"  ⚠ The held-out split has now been read {len(queries)} times under different "
            "inputs. Only the first reading was unbiased.",
            fg=typer.colors.YELLOW,
        )

    typer.echo("")
    if honesty["no_candidate_beat_chance"]:
        typer.secho(
            "  ✗ No candidate beat chance on held-out data.\n"
            f"    On {corpus['heldout']} held-out images, no candidate agreed with the human verdicts better\n"
            "    than chance; this evidence supports none of them as a gate. Further\n"
            "    evaluation requires a new project with fresh held-out images.",
            fg=typer.colors.RED,
        )
    else:
        c = report["chosen"]
        typer.secho(
            f"  ✓ {c['candidate']} at {c['threshold']:.4f}  (J {_signed(c['youden_j'])})",
            fg=typer.colors.GREEN,
        )
    typer.echo(f"\n  🔒 Frozen → {out}\n")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
