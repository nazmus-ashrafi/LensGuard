"""Read and write `lensguard.json` — the frozen result and its provenance.

A threshold without provenance is a magic number. This file records which candidate was
chosen, from how many labels, on what split, with what interval, and when — so that six
weeks later the number can still be attributed to the evidence that produced it.

**Immutable by construction.** A new derivation is a new file, never an edit to this one.
A missing export can be recovered from the ledger without repeating the evaluation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

ARTIFACT_VERSION = 2
DEFAULT_FILENAME = "lensguard.json"


def candidate_rows(report: dict) -> list[dict]:
    """Omit the aggregate row when displaying an earlier run from the ledger."""
    return [row for row in report["leaderboard"] if not row.get("composite")]


def _why_no_gate(data: dict) -> str:
    """The reason the report gives for freezing no gate, so the error does not guess one."""
    beat_chance_none = (data.get("honesty") or {}).get("no_candidate_beat_chance")
    if beat_chance_none is True:
        return "no candidate beat chance on held-out data, so there is no gate to enforce."
    if beat_chance_none is False:
        return (
            "the leading candidate beat chance, but its interval overlaps another "
            "candidate's, so this evidence cannot separate them and there is no gate to enforce."
        )
    return "the file names no chosen candidate, so there is no gate to enforce."


class ArtifactError(Exception):
    """The artifact is missing, unreadable, or from an incompatible version."""


@dataclass(frozen=True)
class Gate:
    """The frozen decision, loadable in a user's own pipeline.

    Scores passed to `Gate.check()` must come from the model snapshot recorded
    in the file. The caller is responsible for matching that snapshot.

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
            raise ArtifactError(f"{path} records no gate: {_why_no_gate(data)}")
        if not isinstance(chosen.get("higher_is_better"), bool):
            raise ArtifactError(f"{path} must record higher_is_better as true or false.")
        return cls(
            candidate=chosen["candidate"],
            model_snapshot=chosen.get("model_snapshot"),
            threshold=chosen["threshold"],
            higher_is_better=chosen["higher_is_better"],
            youden_j=chosen.get("youden_j"),
            j_low=chosen.get("j_low"),
            j_high=chosen.get("j_high"),
            n_calibration=data["corpus"]["calibration"],
            n_heldout=data["corpus"]["heldout"],
            derived_at=data["derived_at"],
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


def _serialise(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=2) + "\n"


def require_new_file(path: Path) -> None:
    if path.exists() or path.is_symlink():
        raise ArtifactError(f"{path} already exists. Refusing to replace frozen evidence.")


def write(path: Path, payload: dict[str, Any]) -> None:
    # Publish only complete files. Linking fails if another writer won the race.
    with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as output:
        output.write(_serialise(payload).encode("utf-8"))
        output.close()
        try:
            path.hardlink_to(output.name)
        except FileExistsError:
            raise ArtifactError(
                f"{path} already exists. Refusing to replace frozen evidence."
            ) from None


def recover(path: Path, report: dict) -> bool:
    """Restore a missing file. Never modify an existing one."""
    if not path.exists():
        write(path, report)
        return True
    if path.read_bytes() != _serialise(report).encode("utf-8"):
        raise ArtifactError(f"{path} differs from the stored result. Refusing to overwrite it.")
    return False
