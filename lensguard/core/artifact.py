"""Read and write `lensguard.json` — the frozen result and its provenance.

A threshold without provenance is a magic number. This file records which candidate was
chosen, from how many labels, on what split, with what interval, and when — so that six
weeks later the number can still be attributed to the evidence that produced it.

**Immutable by construction.** A new derivation is a new file, never an edit to this one.
Writing refuses to overwrite without an explicit `force`, because a threshold quietly
replaced after someone disagreed with it is exactly the failure this product exists to
catch elsewhere.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ARTIFACT_VERSION = 2
DEFAULT_FILENAME = "lensguard.json"


def candidate_rows(report: dict) -> list[dict]:
    """Omit the aggregate row when displaying an earlier run from the ledger."""
    return [row for row in report["leaderboard"] if not row.get("composite")]


class ArtifactError(Exception):
    """The artifact is missing, unreadable, or from an incompatible version."""


@dataclass(frozen=True)
class Gate:
    """The frozen decision, loadable in a user's own pipeline.

        from lensguard import Gate
        gate = Gate.load("lensguard.json")
        if gate.check(scores) == "failed":
            route_to_human_review(image)
    """

    candidate: str
    model_snapshot: str | None
    threshold: float
    #: False for a distance like LPIPS, where a LOW score is good. Frozen with the threshold
    #: because a gate evaluated in the wrong direction passes exactly what it should block.
    higher_is_better: bool
    youden_j: float | None
    j_low: float | None
    j_high: float | None
    n_calibration: int
    n_heldout: int
    derived_at: str
    enforceable: bool
    caveat: str | None

    @classmethod
    def load(cls, path: str | Path = DEFAULT_FILENAME) -> Gate:
        path = Path(path)
        if not path.exists():
            raise ArtifactError(
                f"no artifact at {path}. Run `lensguard bake-off` to produce one."
            )
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ArtifactError(f"{path} is not valid JSON: {exc}") from None

        version = data.get("artifact_version")
        if version != ARTIFACT_VERSION:
            raise ArtifactError(
                f"{path} was written by a different version of lensguard "
                f"(artifact_version {version!r}, this build expects {ARTIFACT_VERSION}). "
                "Re-run `lensguard bake-off` rather than editing the file."
            )

        chosen = data.get("chosen")
        if not chosen:
            raise ArtifactError(
                f"{path} records no usable candidate — every one failed validation. "
                "That is a finding, not a file to load: there is no gate to enforce."
            )
        return cls(
            candidate=chosen["candidate"],
            model_snapshot=chosen.get("model_snapshot"),
            threshold=chosen["threshold"],
            # Defaults True only so an artifact written before this field existed still
            # loads; every artifact this build writes carries it explicitly.
            higher_is_better=chosen.get("higher_is_better", True),
            youden_j=chosen.get("youden_j"),
            j_low=chosen.get("j_low"),
            j_high=chosen.get("j_high"),
            n_calibration=data["corpus"]["calibration"],
            n_heldout=data["corpus"]["heldout"],
            derived_at=data["derived_at"],
            enforceable=chosen.get("enforceable", False),
            caveat=chosen.get("caveat"),
        )

    def check(self, scores: dict[str, float]) -> str:
        """`"passed"` / `"failed"`, or `"not_scored"` when this candidate has no score.

        A missing score is reported rather than treated as a failure. Silently failing an
        unscored image would send it to review while claiming the gate judged it, and a
        verdict nobody computed is the one thing this must never produce.
        """
        value = scores.get(self.candidate)
        if value is None:
            return "not_scored"
        cleared = value >= self.threshold if self.higher_is_better else value <= self.threshold
        return "passed" if cleared else "failed"


def write(path: Path, payload: dict[str, Any], *, force: bool = False) -> None:
    if path.exists() and not force:
        raise ArtifactError(
            f"{path} already exists. A derivation is frozen evidence, not a draft — "
            "write a new derivation to a new path instead of replacing it."
        )
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
