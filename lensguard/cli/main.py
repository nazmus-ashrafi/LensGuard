"""The `lensguard` command.

Output style is deliberate: elapsed facts, never a percentage we cannot compute, and every
limitation stated where the number it qualifies is shown rather than in a footnote. If the
report is unpleasant reading, that is the report being right.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from lensguard import project as config_file
from lensguard.cli import bakeoff, importer
from lensguard.core import artifact
from lensguard.ledger import db, store

app = typer.Typer(
    name="lensguard",
    help="Find out which image-quality metric can stand in for human judgement "
    "on your own data — and whether any of them can.",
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


@app.command("import")
def import_corpus(
    csv_path: Annotated[Path, typer.Argument(help="A CSV of samples, scores and verdicts.")],
    project: Annotated[
        str | None, typer.Option(help="Project name. Defaults to lensguard.yaml's.")
    ] = None,
    ledger: Annotated[Path, typer.Option("--db", help="Ledger file.")] = DEFAULT_DB,
) -> None:
    """Load a pre-scored corpus into a ledger.

    This is the path a project takes when its scores already exist. It does not replace
    labelling: every verdict in the CSV was given by a human who could not see a score.
    """
    if ledger.exists():
        typer.secho(
            f"{ledger} already exists. Delete it or pass --db to import somewhere else.",
            fg=typer.colors.RED,
        )
        raise typer.Exit(1)

    name = project or _project_name(ledger.parent)

    # database is created before the CSV is read
    with db.open_ledger(ledger) as conn:
        try:
            summary = importer.load(conn, csv_path, project=name)
        except importer.CorpusError as exc:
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
        # A corpus arrives either ready to derive from or waiting to be judged, and
        # pointing at `bake-off` before a single verdict exists sends someone to a screen
        # that can only tell them there is nothing to report.
        nxt = "lensguard bake-off" if summary["labelled"] else "lensguard label"
        typer.echo(f"\n  Next: {nxt}\n")


@app.command("bake-off")
def bake_off(
    ledger: Annotated[Path, typer.Option("--db", help="Ledger file.")] = DEFAULT_DB,
    out: Annotated[Path, typer.Option("--out", help="Where to freeze the result.")] = Path(
        artifact.DEFAULT_FILENAME
    ),
    force: Annotated[bool, typer.Option("--force", help="Re-read held-out even if nothing changed.")] = False,
) -> None:
    """Fit thresholds on calibration, validate once on held-out, freeze the result."""
    if not ledger.exists():
        typer.secho(f"no ledger at {ledger}. Run `lensguard import` first.", fg=typer.colors.RED)
        raise typer.Exit(1)

    with db.open_ledger(ledger) as conn:
        try:
            report, cached = bakeoff.run(conn, out, force=force)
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

    Every verdict is committed to the ledger as it is given, so this can be stopped and
    resumed at will — the queue is whatever is still unjudged, and there is no cursor to
    lose. That matters more than it sounds: blind labelling cannot be repeated by someone
    who has already seen the images, so work lost here cannot be redone.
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
            "  Scores are not computed until `bake-off`, so there is nothing to see and "
            "nothing to leak.",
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

    Reading is never computing: the Studio shows the last bake-off's stored result and
    cannot start a new one, so opening or refreshing it can never re-read held-out data.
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


def _print_report(report: dict, *, cached: bool, out: Path, conn) -> None:
    corpus = report["corpus"]

    typer.echo("")
    if cached:
        typer.secho(
            "  Nothing changed since the last run — showing the stored result.\n"
            "  Held-out data was not re-read. Use --force to override.",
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
    typer.echo("")

    typer.echo(f"  {'candidate':<14}{'held-out J':>12}   {'95% CI':<18}{'verdict'}")
    typer.echo(f"  {'─' * 62}")
    for row in report["leaderboard"]:
        if not row["applicable"]:
            typer.secho(
                f"  {row['candidate']:<14}{'skipped':>12}   {row['skipped_reason']}",
                fg=typer.colors.BRIGHT_BLACK,
            )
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

    honesty = report["honesty"]
    typer.echo("")
    if honesty["selection_effect"]:
        typer.secho(f"  ⚠ Selection effect. {honesty['selection_effect']}", fg=typer.colors.YELLOW)
    if honesty["labels_to_separate"]:
        typer.secho(
            f"  ⚠ Cannot separate the leaders at this sample size. "
            f"~{honesty['labels_to_separate']} more labels would.",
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
            "    That is a finding, not a failure — none of these can stand in for human\n"
            "    judgement on this corpus, and shipping one would be theatre.",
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
