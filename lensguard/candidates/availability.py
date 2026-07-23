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
tripwire holds this file to the stdlib-only tier.

Model *weights* are not checked yet: knowing where they live means knowing each candidate's
model id, which arrives with the plugin registry in P1.3. Until then this reports packages
only, and `prepare` must not claim more than that.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass

# candidate -> (extra that provides it, modules that must be importable).
# An empty extra means the base install covers it. This table is deliberately small and
# explicit; P1.3 replaces it with the real plugin registry, where each candidate declares
# its own requirements instead of being listed here.
_REQUIREMENTS: dict[str, tuple[str, tuple[str, ...]]] = {
    "clip": ("metrics", ("torch", "transformers")),
    "dino": ("metrics", ("torch", "transformers")),
    "siglip": ("metrics", ("torch", "transformers")),
    "lpips": ("metrics", ("torch", "lpips")),
}

# Judges are addressed as `provider:model`, so they match on prefix rather than exact name.
# Ollama needs nothing at all: it is an HTTP POST to a local server, which is what keeps the
# default judge working on a bare install.
_JUDGE_REQUIREMENTS: dict[str, tuple[str, tuple[str, ...]]] = {
    "ollama": ("", ()),
    "openai": ("openai", ("openai",)),
}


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
    if candidate in _REQUIREMENTS:
        return _REQUIREMENTS[candidate]
    provider, _, _model = candidate.partition(":")
    return _JUDGE_REQUIREMENTS.get(provider) if _model else None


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
