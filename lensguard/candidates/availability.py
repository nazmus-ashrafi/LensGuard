"""Which candidates can actually run here, and what to type if they cannot.

The base install ships no model framework, so naming `clip` in `lensguard.yaml` on a bare
install is a normal, expected situation — not a crash. This module answers "can this
candidate run?" **without importing it**, so the answer can be given before any work starts.

Why that matters more than it looks: labelling ~150 images is ~25 minutes of unpaid human
effort. Discovering a missing dependency *after* that is the worst moment in the product to
interrupt someone, so `prepare` checks everything up front and refuses to freeze the split
until it passes (`docs/oss/02-tasks.md` §8). `Gate.load()` uses the same check, so a frozen
artifact naming a candidate you cannot run says so in one line instead of raising
ImportError from three frames down.

**Nothing here may import a heavy dependency** — that would defeat the purpose. Detection is
`importlib.util.find_spec`, which resolves a module without executing it. The import-boundary
tripwire holds this file to the stdlib-only tier, and `candidates/registry.py` is held to it
by a test for the same reason.

Requirements come from the registry, which is where a candidate declares them. This module
answers only "is it installed?" — **weights are a separate question**, asked by
`prepare` through `Candidate.prefetch()`. Having the package and having the weights are
different things, and conflating them is precisely how a 600 MB download ambushes someone
who was told everything was ready.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass

from lensguard.candidates import registry

@dataclass(frozen=True)
class Availability:
    """Whether one named candidate can run, and what is missing if not."""

    candidate: str
    known: bool
    extra: str
    missing: tuple[str, ...]

    @property
    def usable(self) -> bool:
        return self.known and not self.missing


def _requirements(candidate: str) -> tuple[str, tuple[str, ...]] | None:
    """What this candidate needs, or None if nothing provides it.

    The registry owns this now. It used to be a table here, which meant a new candidate had
    to be added in two places and an author outside this file could not declare anything.
    """
    known = registry.get(candidate)
    return None if known is None else (known.extra, known.requires)


def _installed(module: str) -> bool:
    """True if the module can be imported, without importing it."""
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        # A namespace package with a broken parent raises rather than returning None.
        return False


def check(candidates: list[str]) -> list[Availability]:
    """Report every candidate's status, in the order given."""
    results = []
    for candidate in candidates:
        requirements = _requirements(candidate)
        if requirements is None:
            results.append(Availability(candidate, known=False, extra="", missing=()))
            continue
        extra, modules = requirements
        missing = tuple(m for m in modules if not _installed(m))
        results.append(Availability(candidate, known=True, extra=extra, missing=missing))
    return results


def install_hint(results: list[Availability]) -> str | None:
    """The pip command that would fix these, or None if nothing is missing.

    Extras are combined into one command: telling someone to run pip twice when once will
    do is the kind of small rudeness that makes a tool feel unfinished.
    """
    extras = sorted({r.extra for r in results if r.known and r.missing and r.extra})
    if not extras:
        return None
    return f'pip install "lensguard[{",".join(extras)}]"'
