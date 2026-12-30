"""Read the hand-written project configuration in lensguard.yaml.

The project selects images, metadata, sampling, the calibration split and
candidates. Candidate declarations can specify score direction and describe
what each metric measures or misses. Internal settings live in config.py.
Only the frozen lensguard.json records fitted thresholds.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

CONFIG_FILENAME = "lensguard.yaml"


class ConfigError(Exception):
    """The config cannot be used, with a reason naming the file and the key."""


class Candidate(BaseModel):
    """One thing that scores an image, and what it is blind to.

    `measures` and `misses` are not documentation — they are shown beside the score in the
    Report. A number displayed without its blind spot invites more trust than it has
    earned, which is the failure this product exists to argue against, so a candidate that
    explains itself is worth the two lines.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    higher_is_better: bool = True
    judge_prompt: str | None = None
    # What the answers of a local judge mean, from 1 (worst) to 5 (best). They have a place of
    # their own because a scale inside the text of `judge_prompt` cannot be checked.
    ratings: dict[int, str] | None = None
    images: list[str] | None = None
    # A CSV of this candidate's own scores (filename,score). `prepare` freezes it with the
    # split, so the scores cannot be shaped after anyone has seen a verdict.
    scores: Path | None = None
    measures: str = ""
    misses: str = ""


class Split(BaseModel):
    """The calibration / held-out division. Frozen once, never recomputed."""

    model_config = ConfigDict(extra="forbid")

    heldout_fraction: float = Field(default=0.3, gt=0.0, lt=1.0)
    seed: int = 42
    # The column whose value must never appear in both halves. Our own corpus samples
    # ~150 images across ~47 prompts, so a per-image split puts the same prompt on both
    # sides and J inflates silently. Declared here; enforced by `prepare`. Without it,
    # `prepare` keeps a repeated reference image on one side, or else a repeated prompt.
    group_by: str | None = None


class Project(BaseModel):
    """A whole `lensguard.yaml`."""

    model_config = ConfigDict(extra="forbid")

    project: str = "corpus"
    images: Path
    metadata: Path | None = None
    verdicts: Path | None = None
    # What makes an output acceptable. A verdict means nothing without it, so it is shown to the
    # labeler, frozen with the split and saved with the result.
    criterion: (
        Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] | None
    ) = None

    sample: int | None = Field(default=None, gt=0)
    # The minimal config writes `split: 0.7` — the calibration share, which reads more naturally
    # than a held-out fraction. Both spellings are accepted and reconciled below; they are
    # the same number seen from opposite ends, and refusing the shorter one would cost the
    # nine-line file a line to gain nothing.
    #
    # The bound is not decoration. Unbounded, `split: 3.0` parsed happily and came back
    # out of `split_config` as a held-out fraction of -2.0 — no error, no crash, just a
    # nonsense split for whatever read it next.
    split: Annotated[float, Field(gt=0.0, lt=1.0)] | Split | None = None

    candidates: list[str | Candidate] = Field(default_factory=list)

    @property
    def split_config(self) -> Split:
        """The split, whichever way it was spelled."""
        if isinstance(self.split, Split):
            return self.split
        if isinstance(self.split, float):
            return Split(heldout_fraction=round(1.0 - self.split, 10))
        return Split()

    @property
    def candidate_list(self) -> list[Candidate]:
        """Candidates as objects, whether they were written as bare names or in full."""
        return [Candidate(name=c) if isinstance(c, str) else c for c in self.candidates]


def _key(error: dict[str, Any]) -> str:
    """The config key a human would go and edit, without pydantic's internals.

    A field that accepts more than one shape — `split`, which takes a bare number or a
    block — reports one error per branch, tagged with the branch's internal name. Left
    alone that surfaces as `split.constrained-float` and `split.Split`: two lines, two
    pieces of jargon, one actual mistake. The tag is dropped and the branches collapse to
    one line naming `split`. The `[key]` that marks a wrong name inside a block is dropped too.
    """
    parts = [str(p) for p in error["loc"] if p != "[key]"]
    if parts[:1] == ["candidates"] and parts[2:3] == ["Candidate"]:
        return ".".join(parts[:2] + parts[3:])
    if len(parts) > 1 and not parts[-1].islower():
        parts = parts[:-1]  # a model name, e.g. `Split`
    elif len(parts) > 1 and "-" in parts[-1]:
        parts = parts[:-1]  # a scalar branch tag, e.g. `constrained-float`
    return ".".join(parts) or "(top level)"


def _describe(errors: list[dict[str, Any]]) -> str:
    """Every problem as one line each, one line per key."""
    seen: dict[str, str] = {}
    for error in errors:
        # A candidate written as a mapping only needs the errors from the mapping branch.
        loc = error["loc"]
        if loc[:1] == ("candidates",) and loc[2:] == ("str",) and isinstance(error["input"], dict):
            continue
        # First message per key wins: union branches are reported in declaration order, so
        # the first is the one matching how the value was actually written.
        seen.setdefault(_key(error), error["msg"])
    return "\n".join(f"  {key}: {msg}" for key, msg in seen.items())


def parse(data: Any, *, source: str = CONFIG_FILENAME) -> Project:
    """Validate an already-loaded mapping.

    Errors name every problem at once rather than the first. Someone fixing a config file
    should not have to run the command five times to discover five typos.
    """
    if data is None:
        raise ConfigError(f"{source} is empty. `lensguard init` writes a working one.")
    if not isinstance(data, dict):
        raise ConfigError(f"{source} must be a mapping of settings, not {type(data).__name__}.")
    try:
        return Project.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(f"{source} is not valid:\n{_describe(exc.errors())}") from None


def load(path: Path) -> Project:
    """Read and validate a `lensguard.yaml`."""
    if not path.exists():
        raise ConfigError(
            f"no {path} here. `lensguard init` writes a working one."
        )
    # Imported inside the function purely for CLI start-up cost; pyyaml is a core
    # dependency, so this is not the extras rule.
    import yaml  # noqa: PLC0415

    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path} is not valid YAML:\n  {exc}") from None
    return parse(data, source=str(path))


def find(start: Path) -> Path | None:
    """The config in a project directory, or None. No upward search.

    Walking up to a parent would let a command silently pick up someone else's project
    from a directory above the one they are standing in, and every LensGuard command
    already treats the working directory as the project.
    """
    candidate = start / CONFIG_FILENAME
    return candidate if candidate.exists() else None
