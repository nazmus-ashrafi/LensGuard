"""The streamed event contract (architecture §4).

These are the messages the training run emits as it runs. They are split by who
produces them, and that split *is* the Functional-Core / Imperative-Shell seam:

  Produced by the pure core (`pipeline/train.py`), carrying primitives and
  in-memory artifacts only — never a URI, never a row:
    - Phase   : a human-readable stage change (drives the narrated console)
    - Step    : one training step's real numbers (drives the live loss chart)
    - Sample  : an in-memory preview image (the shell decides whether to persist it)

  Produced by the shell (`scripts/train_baseline.py` now, `gpu/train.py` later),
  after it has done the I/O the core refuses to do:
    - Done    : terminal success — carries the *uploaded* adapter's GCS URI
    - Error   : terminal failure — carries the real traceback

The core cannot emit Done/Error because it cannot mint a URI (that needs an upload)
and it does not catch its own exceptions (the shell does, and converts them). This
is why `Sample.image` is a PIL image, not a `gs://` string: the core has the pixels
in memory; only the shell turns them into a URL.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Union

if TYPE_CHECKING:
    from PIL.Image import Image


@dataclass(frozen=True)
class Phase:
    message: str


@dataclass(frozen=True)
class Step:
    step: int
    total: int
    loss: float
    eta_sec: float


@dataclass(frozen=True)
class Sample:
    step: int
    image: "Image"  # in memory; the shell uploads it and mints the URI


@dataclass(frozen=True)
class Done:
    adapter_uri: str
    expires_at: str | None


@dataclass(frozen=True)
class Error:
    message: str
    traceback: str


# What the pure core is allowed to yield. Done/Error are the shell's to emit.
TrainEvent = Union[Phase, Step, Sample]
