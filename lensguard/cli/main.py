"""The `lensguard` command.

Output style is deliberate: elapsed facts, never a percentage we cannot compute, and every
limitation stated where the number it qualifies is shown rather than in a footnote. If the
report is unpleasant reading, that is the report being right.
"""

from __future__ import annotations

import json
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
    problem = f"No ledger at {ledger}."
    if ledger.is_file():
        with db.open_ledger(ledger) as conn:
            if store.workflow(conn):
                return ledger
        # `prepare` creates the file before it checks the images, which it can still refuse.
        problem = "This project is not prepared."
    typer.secho(
        f"{problem} Run `lensguard prepare` or use `lensguard import` for a pre-scored CSV.",
        fg=typer.colors.RED,
    )
    raise typer.Exit(1)


def _signed(value: float | None) -> str:
    if value is None:
        return "—"
    # More digits for a number that would otherwise look like zero, up to six.
    texts = [f"{value:+.{digits}f}" for digits in range(2, 7)]
    return next((text for text in texts if float(text)), texts[0])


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
# LensGuard project. The paths fit the recommended layout. The candidates are a first choice.
# `init` writes this config only; it never copies or generates your data.
# Recommended layout: ./images, ./references, and ./metadata.csv.
#
# Each row pairs an output image with its reference image.
# Use the prompt column for candidates that evaluate a description.

project:  PROJECT_NAME

images:   ./images            # ← your output images
metadata: ./metadata.csv      # ← CSV: filename,prompt,reference
# verdicts: ./verdicts.csv    # Optional CSV: filename,verdict (accept or reject). Skips label.
# criterion: Accept the output if it preserves the subject.   # Optional. Shown while labelling.

sample: 150        # Maximum number of pairs for this example.
split:  0.7        # calibration / held-out. Frozen at prepare time, never recomputed.

candidates:
  - dino
  - lpips
  # clip and siglip compare the output image with its prompt, so every row needs a prompt.
  # - clip
  # - siglip
  # Optional local judge. Use an exact vision model tag from ollama list.
  # It always rates from 1 (worst) to 5 (best). Describe every number.
  # - name: ollama:qwen3.5:4b
  #   images: [reference, output]
  #   judge_prompt: Rate how well the output preserves the subject in the reference.
  #   ratings:
  #     1: A different subject.
  #     2: A similar subject with major differences.
  #     3: The same kind of subject with clear differences.
  #     4: The same subject with small differences.
  #     5: The same subject.
  # Optional scores of another metric, frozen at prepare. CSV columns: filename,score.
  # - name: mymetric
  #   scores: ./mymetric.csv
  #   higher_is_better: true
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
            "  Opening the report without them. Its results come from the scores, not from the "
            "images.",
            fg=typer.colors.YELLOW,
        )

    _discard_outdated_demo(project)
    with db.open_ledger(project / db.DB_FILENAME) as conn:
        if store.counts(conn)["samples"] == 0:
            typer.echo("  Building the demo ledger and deriving (one time)…")
            importer.load_demo(conn)
        if store.latest_run(conn) is None:
            bakeoff.run(conn, project)
    return project


def _discard_outdated_demo(project: Path) -> None:
    """Remove a demo result frozen by another LensGuard version, so it is derived again.

    The demo is built from packaged scores in LensGuard's own cache. Unlike a user's
    project, rebuilding it changes no evidence; the cached images are kept.
    """
    ledger = project / db.DB_FILENAME
    if not ledger.is_file():
        return
    with db.open_ledger(ledger) as conn:
        run = store.latest_run(conn)
    if run is None or not artifact.version_problem(json.loads(run["metrics"])):
        return
    for name in (db.DB_FILENAME, f"{db.DB_FILENAME}-wal", f"{db.DB_FILENAME}-shm",
                 artifact.DEFAULT_FILENAME, artifact.GATE_FILENAME):
        (project / name).unlink(missing_ok=True)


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
            # Quoted, because YAML would read a folder named 2024 as a number.
            name = json.dumps(directory.resolve().name, ensure_ascii=False)
            output.write(EXAMPLE_CONFIG.replace("PROJECT_NAME", name))
    except FileExistsError:
        typer.secho(f"{target} already exists — not overwriting it.", fg=typer.colors.RED)
        raise typer.Exit(1) from None
    typer.echo(f"\n  Wrote {target}")
    typer.echo("  Check the paths and choose the candidates, then run: lensguard prepare\n")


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
            # Before the models are checked, which can take a download and changes nothing here.
            try:
                prepare.refuse_prepared(conn, directory)
            except prepare.PrepareError as exc:
                typer.secho(f"✗ {exc}", fg=typer.colors.RED)
                raise typer.Exit(1) from None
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

    try:
        prepare.check_candidates(config)
    except prepare.PrepareError as exc:
        typer.secho(f"✗ {exc}", fg=typer.colors.RED)
        raise typer.Exit(1) from None

    from lensguard.candidates import judges  # noqa: PLC0415

    names = [c.name for c in config.candidate_list]
    # Supplied scores are read from their file, so there is nothing to install or download.
    computed = [c.name for c in config.candidate_list if c.scores is None]
    if any(name.startswith("ollama:") for name in names):
        typer.echo("  Checking local Ollama model names, versions and vision support")
    try:
        specs = judges.describe(config.candidate_list)
    except judges.JudgeError as exc:
        typer.secho(f"✗ {exc}", fg=typer.colors.RED)
        raise typer.Exit(1) from None

    def check_models(images: int) -> None:
        # Said before the models, so that a long download starts with files known to be complete.
        typer.echo(f"\n  Scanned {images} images  ·  {images} matched metadata")
        if computed and not _report_availability(computed):
            raise typer.Exit(1)

    with db.open_ledger(ledger_path) as conn:
        try:
            summary = prepare.prepare(
                conn, config, project_root=directory, specs=specs, check_models=check_models
            )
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
            local = " to compute scores locally" if computed else ""
            typer.echo(f"  Next: lensguard bake-off{local}.\n")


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
            f"✗ unknown candidate(s): {', '.join(unknown)}. Nothing has been frozen.\n"
            "    Known: " + ", ".join(registry.names()) + ", ollama:<model>\n"
            "    Another metric needs `scores:` with a CSV of filename,score and `higher_is_better`.",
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
        lacking = [r for r in results if r.missing]
        packages = dict.fromkeys(package for r in lacking for package in r.missing)
        # The Python is named because the packages may be installed in another environment.
        typer.secho(
            f"✗ Missing packages for {', '.join(r.candidate for r in lacking)}: "
            f"{', '.join(packages)}\n"
            f"    Python in use: {sys.executable}\n"
            f"    {hint}",
            fg=typer.colors.RED,
        )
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


def _warn_no_metric_can_beat_chance(heldout: str, mix: str = "") -> None:
    typer.secho(
        f"  ⚠ With {heldout}, no metric can beat chance: even one that matches every verdict\n"
        f"     could not show a held-out J interval entirely above zero{mix}.\n"
        "     A new project with more images, or a larger held-out share, avoids this.",
        fg=typer.colors.YELLOW,
    )


def _grouping(before: str, group_by: str, after: str) -> str:
    """What the split was grouped by. A name that LensGuard did not choose is a metadata column."""
    named = {"reference": "reference image", "prompt": "prompt"}.get(group_by, f"the column `{group_by}`")
    green = typer.colors.GREEN
    return (typer.style(f"{before} by ", fg=green) + typer.style(named, fg=green, bold=True)
            + typer.style(after, fg=green))


def _print_prepare(summary: dict, ledger_path: Path) -> None:
    counts = summary["counts"]
    typer.secho(
        f"\n  🔒 Split frozen: {counts['calibration']} calibration / "
        f"{counts['heldout']} held-out  (seed {summary['seed']})",
        fg=typer.colors.GREEN,
    )
    if summary["imported_verdicts"]:
        typer.echo(f"  Imported and locked {summary['sampled']} verdicts after freezing the split.")
    else:
        typer.echo("     Locked in the ledger before labelling — it cannot be reshaped later.")
    if not summary["heldout_beats_chance"]:
        held = summary["heldout_verdicts"]
        if held:
            _warn_no_metric_can_beat_chance(
                f"{held['accept']} accepted and {held['reject']} rejected held-out images"
            )
        else:
            _warn_no_metric_can_beat_chance(
                f"{counts['heldout']} held-out images", ", whatever the mix of accepts and rejects"
            )
    for name, path in summary["supplied"].items():
        typer.echo(f"  🔒 Scores frozen: {name} ({path}). A changed file stops bake-off.")

    if summary["grouped"]:
        # No interval exists yet. The caveat that intervals count individual images is
        # stated where the intervals appear: the bake-off summary and the report.
        typer.echo(_grouping(
            "\n  ⓘ Grouped", summary["group_by"],
            f": {summary['sampled']} images in {summary['groups']} groups.\n"
            "    Each group stays on one side of the split.",
        ))
    shared, references = summary["shared_references"]
    if shared:
        typer.secho(f"\n  ⓘ Reference images on both sides of the split: {shared} of {references}", fg=typer.colors.YELLOW)
    shared, repeated = summary["shared_prompts"]
    if shared:
        typer.secho(f"\n  ⓘ Repeated prompts on both sides of the split: {shared} of {repeated}", fg=typer.colors.YELLOW)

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

    LensGuard records these verdicts as imported.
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
    shared, references = summary["shared_references"]
    if shared:
        typer.secho(f"  ⓘ Reference images on both sides of the split: {shared} of {references}", fg=typer.colors.YELLOW)
    total = summary["samples"]
    if summary["candidates"]:
        typer.echo("\n  scored:")
        width = max(12, *map(len, summary["candidates"]))
        for candidate, n in sorted(summary["candidates"].items()):
            note = "" if n == total else f"   ← only {n} of {total}"
            typer.echo(f"    {candidate:<{width}} {n:>4}{note}")
    if summary["assumed_directions"]:
        names = ", ".join(summary["assumed_directions"])
        typer.secho(
            f"\n  ⓘ No score direction is declared for {names}. Higher scores are read as better "
            "for undeclared directions.\n"
            "    If lower scores are better, set `higher_is_better: false` for the metric in\n"
            "    lensguard.yaml and import again into a new project folder.",
            fg=typer.colors.YELLOW,
        )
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
    width = max(20, *map(len, names))

    def started(candidate, pending: int) -> None:
        if pending == 0:
            done = (f"already read from {candidate.scores}" if candidate.scores
                    else "already scored — nothing to recompute")
            typer.secho(f"  {candidate.name:<{width}} {done}", fg=typer.colors.BRIGHT_BLACK)
            return
        if candidate.scores:
            typer.echo(
                f"  {candidate.name:<{width}} reading {pending} supplied scores from {candidate.scores}"
            )
            return
        # Named before the work starts (so a long pass is legible while it runs, not only
        # in hindsight) and finished with a newline: loading a checkpoint prints its own
        # progress bar, and sharing a line with it garbles both. Same shape as the weight
        # fetch above.
        typer.echo(f"  {candidate.name:<{width}} scoring {pending} images")
        if ":" in candidate.name:
            typer.secho(
                f"  {'':<{width}} waiting for Ollama — the first response may load the model",
                fg=typer.colors.BRIGHT_BLACK,
            )

    def progressed(candidate, completed: int, total: int) -> None:  # noqa: ARG001
        # This percentage is exact work completed, not an ETA. Image costs vary, especially
        # when the first request loads a model, so LensGuard deliberately predicts no time.
        percent = completed * 100 // total
        typer.echo(
            f"\r  {'':<{width}} processed {completed}/{total} images ({percent:>3}%)",
            nl=completed == total,
        )

    def finished(result: scoring.CandidateResult) -> None:
        if result.scored == 0 and result.skipped == 0:
            return
        # Elapsed is retrospective; the progress percentage above never pretends it is an ETA.
        minutes, seconds = divmod(int(result.seconds), 60)
        typer.secho(f"  {'':<{width}} done ({minutes}:{seconds:02d})", fg=typer.colors.GREEN)
        if result.reason:
            typer.secho(f"  {'':<{width}} ⚠ {result.reason}", fg=typer.colors.YELLOW)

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


def _state_heldout_verdicts(rows: list[dict]) -> None:
    """State how many held-out images were accepted and rejected, before the one evaluation.

    With few accepted or few rejected images even a high J can be inconclusive. Only the
    verdicts are counted, no score is read. Call this once the verdicts are locked: before
    that, the counts could influence them. The Label screen shows only the project's totals.
    """
    typer.echo("")
    accepts = sum(r["verdict"] == "ACCEPT" for r in rows)
    rejects = len(rows) - accepts
    if not leaderboard.perfect_agreement_beats_chance(accepts, rejects):
        _warn_no_metric_can_beat_chance(
            f"{accepts} accepted and {rejects} rejected held-out images"
        )
        return
    typer.echo(f"  Held-out verdicts: {accepts} accepted and {rejects} rejected.")
    typer.echo("  With few accepted or few rejected images, even a high J can be inconclusive.")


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
        computed = any("scores" not in c for c in manifest["config"]["candidates"])
        local = " LensGuard will compute the scores locally." if computed else ""
        typer.echo(f"Imported verdicts are locked.{local}")
    elif store.workflow(conn) == "imported":
        typer.echo("Imported verdicts are locked.")
    else:
        typer.echo("Scoring locks verdicts.")
    typer.secho("Held-out data can be evaluated only once.", fg=typer.colors.GREEN)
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
                # Imported verdicts were locked from the start, and scoring has locked the others.
                _state_heldout_verdicts(store.rows_for_split(conn, "heldout"))
            report, status = bakeoff.run(conn, directory)
        except typer.Exit:
            # Click's Exit is a RuntimeError, and its reason has already been printed.
            raise
        except (RuntimeError, artifact.ArtifactError, OSError) as exc:
            typer.secho(f"✗ {exc}", fg=typer.colors.RED)
            raise typer.Exit(1) from None

        _print_report(report, status=status, out=out)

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
        if not reason:
            # Before the screen opens, because verdicts given now would only meet this refusal
            # at `bake-off`. Locked verdicts can be viewed whatever happened to the files.
            try:
                inputs.check(conn, project, ask_ollama=False)
            except inputs.InputError as exc:
                typer.secho(
                    "✗ The Label screen was not opened, because `lensguard bake-off` would refuse "
                    f"this project.\n{textwrap.indent(str(exc), '  ')}",
                    fg=typer.colors.RED,
                )
                raise typer.Exit(1) from None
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
        run = store.latest_run(conn)
        if run is None:
            typer.secho(
                "  ⓘ No bake-off has been run yet, so the report will be empty.\n"
                "    Run `lensguard bake-off` to produce one.",
                fg=typer.colors.YELLOW,
            )
        elif problem := artifact.version_problem(json.loads(run["metrics"])):
            typer.secho(f"✗ This project's saved report cannot be shown. {problem}",
                        fg=typer.colors.RED)
            raise typer.Exit(1)

    serve(project, port=port, open_browser=not no_browser)


def _score_credit(report: dict, candidate: str) -> str:
    info = report.get("score_provenance", {}).get(candidate, {})
    if info.get("origin") == store.LENSGUARD:
        return "Computed by LensGuard"
    if info.get("origin") == store.IMPORTED:
        return f"Imported · {info['source']}" if info.get("source") else "Imported"
    if info.get("origin") == store.SUPPLIED:
        return f"Supplied · {info['source']}"
    return "Source unknown"


def _names(names: list[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def _interval_label(h: dict) -> str:
    if h["j_low"] is None or h["j_high"] is None:
        return "CI unavailable"
    if h["beats_chance"]:
        return "CI above 0"
    return "CI below 0" if h["j_high"] < 0 else "CI includes 0"


def _print_report(report: dict, *, status: bakeoff.ExportStatus, out: Path) -> None:
    corpus = report["corpus"]

    typer.echo("")
    if status != "frozen":
        typer.secho(
            "  Nothing changed since the last run — showing the stored result.\n"
            "  Held-out data was not evaluated again.",
            fg=typer.colors.GREEN,
        )
        typer.echo("")

    typer.echo(
        f"  {report['project']}  ·  {corpus['labelled']} labelled  ·  "
        f"{corpus['calibration']} calibration / {corpus['heldout']} held-out"
    )
    frozen = corpus.get("split_freeze")
    if frozen and frozen["grouped"]:
        # A fact about this run; what it means for the intervals is stated in the README.
        typer.echo(_grouping(
            "  Split grouped", frozen["group_by"],
            f": {frozen['units']} images in {frozen['groups']} groups.",
        ))
    typer.echo("")

    rows = artifact.candidate_rows(report)
    credits = {_score_credit(report, row["candidate"]) for row in rows if row["coverage"]}
    if len(credits) == 1:
        typer.echo(f"  Scores · {next(iter(credits))}\n")
    width = max(14, max((len(row["candidate"]) for row in rows), default=0) + 2)
    typer.echo(f"  {'candidate':<{width}}{'held-out J':>12}   {'95% CI':<18}{'verdict'}")
    typer.echo(f"  {'─' * (width + 48)}")
    for row in rows:
        if not row["applicable"]:
            typer.secho(
                f"  {row['candidate']:<{width}}{'skipped':>12}   {row['skipped_reason']}",
                fg=typer.colors.BRIGHT_BLACK,
            )
        else:
            h = row["heldout"]
            ci = f"({_signed(h['j_low'])} – {_signed(h['j_high'])})"
            typer.secho(
                f"  {row['candidate']:<{width}}{_signed(h['youden_j']):>12}   "
                f"{ci:<18}{_interval_label(h)}",
                fg=typer.colors.GREEN if h["beats_chance"] else typer.colors.YELLOW,
            )
        if len(credits) > 1 and row["coverage"]:
            typer.echo(f"    {_score_credit(report, row['candidate'])}")
        if not row["applicable"]:
            continue
        if row.get("rating_rule"):
            typer.echo(f"    Calibration threshold {row['threshold']} · {row['rating_rule']}")

    typer.echo("")
    above = [r["candidate"] for r in rows if r["applicable"] and r["heldout"]["beats_chance"]]
    if above:
        typer.secho(f"  Held-out CI above 0: {_names(above)}.", fg=typer.colors.GREEN)
        typer.echo("  Create a gate in Studio (lensguard studio) if one is needed.")
    else:
        typer.secho(
            "  No held-out CI lies above 0.\n"
            "  Further evaluation requires a new project with fresh held-out images.",
            fg=typer.colors.YELLOW,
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
