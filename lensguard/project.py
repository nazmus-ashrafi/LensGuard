"""`lensguard.yaml` — the project config, authored by hand.

**This is not `config.py`.** The two are different layers and confusing them is how a
derived number ends up looking like a setting:

- `config.py` — *our* internal settings. Model ids, limits, ports.
- `lensguard.yaml` — *the user's* experiment. Which images, which candidates, what a
  verdict means. Authoritative and hand-edited; the Studio never writes it.
- `lensguard.json` — the *derivation's* output. Read-only forever.

🔴 **A threshold never appears in any of them but the third.** It is fitted evidence, not
configuration, and a threshold a human can edit is a threshold a human can fudge.

## Why almost everything is optional

`docs/oss/00-the-story.md` makes a load-bearing claim about this file: nine lines, three of
which are never touched. That compactness is the entire argument for having no setup
screens, so the minimal file has to stay minimal:

    images:   ./renders
    metadata: ./metadata.csv

    sample: 150
    split:  0.7

    candidates: [clip, dino, siglip]

Everything below `dataset` exists so a richer experiment — a third-party benchmark with
ordinal ratings, its own reject vocabulary, its own candidate explanations — is expressible
*in the same schema*, without inflating the file a first-time user meets. Defaults are
chosen to match the story exactly, because a default nobody sees is a decision made on
their behalf.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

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
    # Present only for an imported corpus that carries scores. A candidate LensGuard
    # computes itself needs no column — it produces the values.
    column: str | None = None
    higher_is_better: bool = True
    measures: str = ""
    misses: str = ""


class Binarise(BaseModel):
    """How an ordinal rating becomes accept/reject.

    🔴 This rule must be written down **before** any score is seen and never revised
    afterwards. Two fitted parameters — a binarisation cut chosen after looking at the
    result, plus a fitted threshold — is a way to manufacture a positive J out of noise.
    Putting the rule in a file a reviewer can read is what makes the pre-registration real
    rather than asserted.
    """

    model_config = ConfigDict(extra="forbid")

    accept_when: str = Field(description="e.g. 'rating >= 3'")


class Labels(BaseModel):
    """What a verdict is, where it came from, and what a rejection may say."""

    model_config = ConfigDict(extra="forbid")

    # 'verdict' — a native accept/reject given blind in the Studio, optionally tagged.
    # 'rating' — an ordinal judgement from elsewhere, cut into accept/reject by `binarise`.
    type: Literal["verdict", "rating"] = "verdict"
    # Whether LensGuard collected these labels itself. It is recorded per row in the
    # ledger; this declares what to expect for labels that arrive by import.
    provenance: Literal["studio", "imported"] = "studio"
    dimension: str = ""
    scale: tuple[int, int] | None = None
    binarise: Binarise | None = None
    # 🔴 None and [] are different answers and the distinction is load-bearing. Absent
    # means "no opinion, offer the built-in suggestions". An explicit `failure_tags: []`
    # means "this project's rejections carry no reason" — the honest state for a corpus
    # binarised from ratings, and the difference between a Failure pool that is empty
    # because nobody tagged anything and one that is empty by declaration.
    failure_tags: list[str] | None = None

    @model_validator(mode="after")
    def _check_shape(self) -> Labels:
        if self.type == "rating" and self.binarise is None:
            raise ValueError(
                "labels.type is 'rating', so labels.binarise is required — an ordinal "
                "rating cannot become accept/reject without a declared rule, and that "
                "rule must be fixed before any score is seen"
            )
        if self.type == "verdict" and self.binarise is not None:
            raise ValueError(
                "labels.binarise only applies to labels.type 'rating'; a verdict is "
                "already accept/reject"
            )
        return self


class Split(BaseModel):
    """The calibration / held-out division. Frozen once, never recomputed."""

    model_config = ConfigDict(extra="forbid")

    heldout_fraction: float = Field(default=0.3, gt=0.0, lt=1.0)
    seed: int = 42
    # The column whose value must never appear in both halves. Our own corpus samples
    # ~150 images across ~47 prompts, so a per-image split puts the same prompt on both
    # sides and J inflates silently. Declared here; enforced by `prepare` (P5.4).
    group_by: str | None = None


class Dataset(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # 'scan' — a folder of images plus a metadata CSV, the story's path.
    # 'import' — a single CSV that already carries scores and verdicts.
    source: Literal["scan", "import"] = "scan"
    path: Path | None = None


class Project(BaseModel):
    """A whole `lensguard.yaml`."""

    model_config = ConfigDict(extra="forbid")

    project: str = "corpus"
    description: str = ""

    images: Path | None = None
    metadata: Path | None = None
    dataset: Dataset | None = None

    sample: int | None = Field(default=None, gt=0)
    # The story writes `split: 0.7` — the calibration share, which reads more naturally
    # than a held-out fraction. Both spellings are accepted and reconciled below; they are
    # the same number seen from opposite ends, and refusing the shorter one would cost the
    # nine-line file a line to gain nothing.
    #
    # The bound is not decoration. Unbounded, `split: 3.0` parsed happily and came back
    # out of `split_config` as a held-out fraction of -2.0 — no error, no crash, just a
    # nonsense split for whatever read it next.
    split: Annotated[float, Field(gt=0.0, lt=1.0)] | Split | None = None

    candidates: list[str | Candidate] = Field(default_factory=list)
    labels: Labels = Field(default_factory=Labels)

    @model_validator(mode="after")
    def _needs_somewhere_to_read_images(self) -> Project:
        if self.images is None and self.dataset is None:
            raise ValueError(
                "a project needs either `images:` (a folder to scan) or `dataset:` "
                "(a CSV to import); it has neither"
            )
        return self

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
    one line naming `split`.
    """
    parts = [str(p) for p in error["loc"]]
    if len(parts) > 1 and not parts[-1].islower():
        parts = parts[:-1]  # a model name, e.g. `Split`
    elif len(parts) > 1 and "-" in parts[-1]:
        parts = parts[:-1]  # a scalar branch tag, e.g. `constrained-float`
    return ".".join(parts) or "(top level)"


def _describe(errors: list[dict[str, Any]]) -> str:
    """Every problem as one line each, one line per key."""
    seen: dict[str, str] = {}
    for error in errors:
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
        raise ConfigError(f"{source} is empty. `lensguard init --example` writes a working one.")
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
            f"no {path} here. `lensguard init --example` writes a working one, or pass "
            "--config to point at another."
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
