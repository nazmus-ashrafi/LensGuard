"""The `lensguard` command.

Output style is deliberate: elapsed facts, never a percentage we cannot compute, and every
limitation stated where the number it qualifies is shown rather than in a footnote. If the
report is unpleasant reading, that is the report being right.
"""

from __future__ import annotations

import shlex
import sys
import textwrap
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

import typer

from lensguard import project as config_file
from lensguard.cli import bakeoff, importer, inputs, prepare, scoring
from lensguard.core import artifact, leaderboard
from lensguard.core import split as splitter
from lensguard.ledger import db, store

app = typer.Typer(
    name="lensguard",
    help="Compare image-quality metrics with human verdicts on held-out images "
    "and report uncertainty.",
    no_args_is_help=True,
    add_completion=False,
)

def _existing_ledger(directory: Path) -> Path:
    ledger = directory / db.DB_FILENAME
    if not ledger.is_file():
        typer.secho(
            f"No ledger at {ledger}. Run `lensguard prepare` or use `lensguard import` "
            "for a pre-scored CSV.", fg=typer.colors.RED,
        )
        raise typer.Exit(1)
    return ledger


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
# Each row pairs an output image with its reference image.
# Use the prompt column for candidates that evaluate a description.

images:   ./images            # ← your output images
metadata: ./metadata.csv      # ← CSV: filename,prompt,reference
# verdicts: ./verdicts.csv    # Optional CSV: filename,verdict (accept or reject). Skips label.

sample: 150        # Maximum number of pairs for this example.
split:  0.7        # calibration / held-out. Frozen at prepare time, never recomputed.

candidates:
  - clip
  - dino
  - siglip
  # Optional local judge. Use an exact vision model tag from ollama list.
  # - name: ollama:qwen3.5:4b
  #   images: [reference, output]
  #   judge_prompt: |
  #     Rate how well the output preserves the subject in the reference.
  #     1 means a different subject and 5 means the same subject.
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
            importer.load_demo(conn)
        if store.latest_run(conn) is None:
            bakeoff.run(conn, project)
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
) -> None:
    """Write a project config (lensguard.yaml).

    Write only the config and do not copy or generate any user data.

    Create the directory if needed. Keep existing configs intact.
    """
    target = directory / config_file.CONFIG_FILENAME
    directory.mkdir(parents=True, exist_ok=True)
    try:
        with target.open("x", encoding="utf-8") as output:
            output.write(EXAMPLE_CONFIG)
    except FileExistsError:
        typer.secho(f"{target} already exists — not overwriting it.", fg=typer.colors.RED)
        raise typer.Exit(1) from None
    typer.echo(f"\n  Wrote {target}")
    typer.echo("  Edit the two paths at the top, then run: lensguard prepare\n")


@app.command("prepare")
def prepare_project(
    directory: Annotated[Path, typer.Argument(help="Project directory.")] = Path("."),
) -> None:
    """Check all image pairs and freeze the split.

    The split cannot be changed afterwards, so a disappointing result
    cannot be improved by splitting again. Everything that can be checked
    is checked first.
    """
    ledger_path = directory / db.DB_FILENAME
    if ledger_path.exists():
        with db.open_ledger(ledger_path) as conn:
            if store.workflow(conn) == "imported":
                typer.echo("This project was imported. Prepare images in a new project folder.")
                raise typer.Exit(1)
    found = config_file.find(directory)
    if found is None:
        typer.secho(
            f"no {config_file.CONFIG_FILENAME} in {directory}. "
            "Run `lensguard init` to write one.",
            fg=typer.colors.RED,
        )
        raise typer.Exit(1)

    try:
        config = config_file.load(found)
    except config_file.ConfigError as exc:
        typer.secho(f"✗ {exc}", fg=typer.colors.RED)
        raise typer.Exit(1) from None

    from lensguard.candidates import judges  # noqa: PLC0415

    names = [c.name for c in config.candidate_list]
    if any(name.startswith("ollama:") for name in names):
        typer.echo("  Checking local Ollama model names, versions and vision support")
    try:
        specs = judges.describe(config.candidate_list)
    except judges.JudgeError as exc:
        typer.secho(f"✗ {exc}", fg=typer.colors.RED)
        raise typer.Exit(1) from None
    if names and not _report_availability(names):
        raise typer.Exit(1)

    with db.open_ledger(ledger_path) as conn:
        try:
            summary = prepare.prepare(conn, config, project_root=directory, specs=specs)
        except (prepare.PrepareError, splitter.SplitError) as exc:
            typer.secho(f"✗ {exc}", fg=typer.colors.RED)
            raise typer.Exit(1) from None
        _print_prepare(summary, ledger_path)
        if summary["imported_verdicts"]:
            try:
                bakeoff.check_verdicts(
                    store.rows_for_split(conn, "calibration"), store.rows_for_split(conn, "heldout")
                )
            except RuntimeError as exc:
                typer.secho(f"✗ {exc}", fg=typer.colors.RED)
                raise typer.Exit(1) from None
            typer.echo("  Next: lensguard bake-off to compute scores locally.\n")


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
            "    Known: " + ", ".join(registry.names()) + ", ollama:<model>",
            fg=typer.colors.RED,
        )
        return False

    # A judge can pass the package and weight checks even if it lacks a scorer.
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
    """Check the model cache before labelling and report the time spent per candidate."""
    from lensguard.candidates import registry  # noqa: PLC0415 — stdlib-only

    wanted = [c for c in (registry.get(n) for n in names) if c and c.model_id]
    if not wanted:
        return True

    typer.echo("\n  Checking model weights and downloading missing files")
    for candidate in wanted:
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
        typer.secho(f"    {'':<8} done ({time.monotonic() - start:.1f}s)",
                    fg=typer.colors.GREEN)
    return True


def _print_prepare(summary: dict, ledger_path: Path) -> None:
    counts = summary["counts"]
    typer.echo(f"\n  Scanned {summary['found']} images  ·  {summary['matched']} matched metadata")

    typer.echo(
        f"\n  🔒 Split frozen: {counts['calibration']} calibration / "
        f"{counts['heldout']} held-out  (seed {summary['seed']})"
    )
    if summary["imported_verdicts"]:
        typer.echo(f"  Imported and locked {summary['sampled']} verdicts after freezing the split.")
        typer.echo("  LensGuard cannot verify whether the original labellers saw scores.")
    else:
        typer.echo("     Locked in the ledger before labelling — it cannot be reshaped later.")

    if summary["grouped"]:
        # The honest disclosure the grouping buys. The interval maths still uses the image
        # count, so saying nothing here would let the report overstate its own precision.
        typer.secho(
            f"\n  ⓘ Grouped by {summary['group_by']}: {summary['sampled']} images in "
            f"{summary['groups']} groups.\n"
            "    Each group stays on one side of the split. Intervals count images and\n"
            "    may be too narrow if images within a group are correlated.",
            fg=typer.colors.BRIGHT_BLACK,
        )

    typer.echo(f"\n  Ledger → {ledger_path}")
    if not summary["imported_verdicts"]:
        typer.echo("  Next: lensguard label\n")


@app.command("import")
def import_corpus(
    csv_path: Annotated[Path, typer.Argument(help="A CSV of samples, scores and verdicts.")],
    project: Annotated[
        str | None, typer.Option("--name", help="Project name. Defaults to lensguard.yaml's.")
    ] = None,
    source: Annotated[
        str | None, typer.Option("--source", help="Declared source for all imported scores.")
    ] = None,
) -> None:
    """Import a CSV of images, scores and human verdicts.

    Import into a fresh project folder. Each image needs a unique ID, a relative
    path, a split and a verdict. Include both splits. Each scored metric needs
    a consistent method and provider. Use --source for a shared provider.

    Illustrative CSV

    \b
    sample_id,image,split,verdict,dino_score,dino_score_snapshot,dino_score_source
    img-001,images/001.png,calibration,accept,0.72,DINO V1,DreamBench++
    img-002,images/002.png,heldout,reject,0.41,DINO V1,DreamBench++

    LensGuard cannot verify whether the labellers could see candidate scores.
    """
    ledger = csv_path.parent / db.DB_FILENAME
    if not csv_path.is_file():
        typer.echo(f"No CSV file at {csv_path}.")
        raise typer.Exit(1)

    name = project or _project_name(ledger.parent)

    try:
        if ledger.exists():
            with db.open_ledger(ledger) as conn:
                summary = importer.load(conn, csv_path, project=name, source=source)
        else:
            # Publish a complete database only. A racing import cannot replace or delete it.
            with TemporaryDirectory(dir=ledger.parent) as scratch:
                temporary = Path(scratch) / db.DB_FILENAME
                with db.open_ledger(temporary) as conn:
                    summary = importer.load(conn, csv_path, project=name, source=source)
                ledger.hardlink_to(temporary)
    except (importer.CorpusError, OSError) as exc:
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
    typer.echo("\n  Run `lensguard bake-off` to evaluate the imported scores.\n")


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


def _interactive() -> bool:
    return all(stream is not None and stream.isatty() for stream in (sys.stdin, sys.stdout))


def _confirm_evaluation(conn, yes: bool) -> None:
    counts = store.label_counts(conn)
    missing = counts["samples"] - counts["labelled"]
    if missing:
        noun = "image needs" if missing == 1 else "images need"
        typer.secho(f"{missing} {noun} a verdict. Run `lensguard label` first.", fg=typer.colors.RED)
        raise typer.Exit(1)
    # Before the prompt, the lock and any scoring: a split of one verdict cannot be evaluated.
    bakeoff.check_verdicts(
        store.rows_for_split(conn, "calibration"), store.rows_for_split(conn, "heldout")
    )

    manifest = store.input_manifest(conn)
    if manifest and manifest["config"].get("verdicts"):
        typer.echo("Imported verdicts are locked. LensGuard will compute the scores locally.")
    else:
        typer.echo("Scoring locks verdicts.")
    typer.echo("Held-out data can be evaluated only once.")
    if yes:
        return
    if not _interactive():
        typer.echo("A terminal is required for confirmation. Use --yes to proceed in a script.")
        raise typer.Exit(1)
    if not typer.confirm("Proceed?", default=False):
        raise typer.Abort()


@app.command("bake-off")
def bake_off(
    directory: Annotated[Path, typer.Argument(help="Project directory.")] = Path("."),
    yes: Annotated[
        bool, typer.Option("--yes", help="Confirm one evaluation and skip the Studio prompt.")
    ] = False,
) -> None:
    """Fit thresholds, validate once and freeze the result.

    Fit on calibration data and validate on held-out data. Prepared projects
    are scored after labelling. Imported projects use the scores in the CSV.
    """
    ledger = _existing_ledger(directory)
    out = directory / artifact.DEFAULT_FILENAME
    with db.open_ledger(ledger) as conn:
        # After the first successful held-out evaluation, even computing a newly-added
        # candidate would be wasted work: this project can only return its exact cached
        # result. Check the lock before model loading or image scoring.
        locked = bool(store.holdout_queries(conn))
        try:
            if not locked:
                artifact.require_new_file(out)
                _confirm_evaluation(conn, yes)
                inputs.check(conn, directory)
                if store.workflow(conn) == "prepared" and not _score_corpus(conn, directory):
                    raise typer.Exit(1)
            report, status = bakeoff.run(conn, directory)
        except (RuntimeError, artifact.ArtifactError, OSError) as exc:
            typer.secho(f"✗ {exc}", fg=typer.colors.RED)
            raise typer.Exit(1) from None

        _print_report(report, status=status, out=out, conn=conn)

    if not yes and _interactive():
        typer.echo("  Explore the saved report, score plots and thresholds in Studio.")
        if typer.confirm("  Open Studio now?", default=True):
            studio(directory)
            return

    command = "lensguard studio"
    if directory != Path("."):
        path = str(directory)
        if path.startswith("-"):
            command += " --"
        if sys.platform == "win32" and shlex.quote(path) != path:
            command += " '" + path.replace("'", "''") + "'"
        else:
            command += " " + shlex.quote(path)
    typer.echo(f"  View the saved report later with `{command}`.")


@app.command("label")
def label(
    project: Annotated[Path, typer.Argument(help="Project directory.")] = Path("."),
    port: Annotated[int | None, typer.Option("--port", help="Preferred port.")] = None,
    no_browser: Annotated[bool, typer.Option("--no-browser")] = False,
) -> None:
    """Collect blind verdicts in the Studio.

    Each verdict is saved as it is given, so labelling can be stopped and resumed.
    Blind labelling cannot be repeated by someone who has already seen the images,
    so a lost verdict could not be redone.
    """
    from lensguard.server.run import serve  # noqa: PLC0415 — keeps `--help` fast

    ledger = _existing_ledger(project)

    with db.open_ledger(ledger) as conn:
        counts = store.label_counts(conn)
        remaining = counts["samples"] - counts["labelled"]
        reason = store.label_lock_reason(conn)
        unbalanced = None
        if not reason and remaining == 0:
            try:
                bakeoff.check_verdicts(
                    store.rows_for_split(conn, "calibration"),
                    store.rows_for_split(conn, "heldout"),
                )
            except RuntimeError as exc:
                unbalanced = str(exc)

    if reason:
        typer.secho(f"  {reason}", fg=typer.colors.YELLOW)
    elif unbalanced:
        # Said now, while labelling, rather than after `bake-off` has been started.
        typer.secho(f"  All images have a verdict, but {unbalanced}", fg=typer.colors.RED)
    elif remaining == 0:
        typer.echo("  All images have a verdict. Review them here or run `lensguard bake-off`.")
    else:
        typer.echo(f"\n  {remaining} of {counts['samples']} samples still need a verdict.")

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

    ledger = _existing_ledger(project)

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


def _names(names: list[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def _tie_ending(rows: list[dict]) -> str:
    """Why no gate was frozen although at least one candidate beat chance.

    The leader overlaps another candidate's interval. When that candidate also beat chance
    the two are equally supported; when it did not, this evidence still cannot rule out that
    it is as good as the leader, so ranking either one would rank inside the noise.
    """
    usable = [row for row in rows if row["applicable"] and row["heldout"]["youden_j"] is not None]
    winners = [row["candidate"] for row in usable if row["heldout"]["beats_chance"]]
    leader = next(row for row in usable if row["heldout"]["beats_chance"])
    tied_winners = [name for name in leader["ties_with"] if name in winners]
    if tied_winners:
        names = _names([leader["candidate"], *tied_winners])
        return (
            f"{names} beat chance, but their intervals overlap, so this evidence "
            "cannot separate them and no gate was frozen."
        )
    others = leader["ties_with"]
    verb = "does" if len(others) == 1 else "do"
    return (
        f"{leader['candidate']} beats chance, but its interval overlaps {_names(others)}, "
        f"which {verb} not, so this evidence cannot separate them and no gate was frozen."
    )


def _print_report(report: dict, *, status: bakeoff.ExportStatus, out: Path, conn) -> None:
    corpus = report["corpus"]

    typer.echo("")
    if status != "frozen":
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

    rows = artifact.candidate_rows(report)
    width = max(14, max((len(row["candidate"]) for row in rows), default=0) + 2)
    typer.echo(f"  {'candidate':<{width}}{'held-out J':>12}   {'95% CI':<18}{'verdict'}")
    typer.echo(f"  {'─' * (width + 48)}")
    for row in rows:
        credit = _score_credit(report, row["candidate"])
        if not row["applicable"]:
            typer.secho(
                f"  {row['candidate']:<{width}}{'skipped':>12}   {row['skipped_reason']}",
                fg=typer.colors.BRIGHT_BLACK,
            )
            if row["coverage"]:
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
            f"  {row['candidate']:<{width}}{_signed(h['youden_j']):>12}   {ci:<18}{verdict}",
            fg=colour,
        )
        typer.echo(f"    {credit}")
        if row.get("rating_rule"):
            typer.echo(f"    Calibration threshold {row['threshold']} · {row['rating_rule']}")

    honesty = report["honesty"]
    typer.echo("")
    if honesty["selection_effect"]:
        note = textwrap.fill(
            f"Selection effect. {honesty['selection_effect']}",
            width=78, initial_indent="  ⚠ ", subsequent_indent="    ",
        )
        typer.secho(note, fg=typer.colors.YELLOW)
    if honesty["labels_to_separate"]:
        label_estimate = honesty["labels_to_separate"]
        if type(label_estimate) in (int, float):
            label_estimate = leaderboard.rough_label_scale(label_estimate)
        note = textwrap.fill(
            "Cannot separate the leaders at this sample size. If the gap observed here "
            "reflects a real difference, separating them would take on the order of "
            f"{label_estimate} more labels in a new project; a smaller real difference "
            "would take more, and there may be none.",
            width=78, initial_indent="  ⚠ ", subsequent_indent="    ",
        )
        typer.secho(note, fg=typer.colors.YELLOW)
    # Earlier reports stored a baseline across both splits. Leave the frozen data intact.
    baseline = bakeoff.majority_baseline([r for r in report["samples"] if r["split"] == "heldout"])
    if baseline is not None:
        typer.secho(
            f"  ⓘ The majority class agrees with {_pct(baseline)} of held-out verdicts. "
            "J measures discrimination even when one class dominates.",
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
    elif report["chosen"] is None:
        ending = textwrap.fill(
            _tie_ending(rows), width=78, initial_indent="  ⚠ ", subsequent_indent="    "
        )
        typer.secho(ending, fg=typer.colors.YELLOW)
    else:
        c = report["chosen"]
        typer.secho(
            f"  ✓ {c['candidate']} at {c['threshold']:.4f}  (J {_signed(c['youden_j'])})",
            fg=typer.colors.GREEN,
        )
    message = {
        "frozen": "Frozen →",
        "restored": "Restored from the ledger →",
        "unchanged": "Already frozen at",
    }[status]
    typer.echo(f"\n  🔒 {message} {out}\n")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
