"""Read and write `lensguard.json` — the frozen result and its provenance.

A threshold without provenance is a magic number. `lensguard.json` records every
candidate's threshold, held-out J and interval, from how many labels and on what split.
A gate is a separate file, `lensguard-gate.json`, written only when the researcher
chooses one, so that a deployed threshold can still be attributed to its evidence.

**Immutable by construction.** A new derivation is a new file, never an edit to this one.
A missing export can be recovered from the ledger without repeating the evaluation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

ARTIFACT_VERSION = 3
DEFAULT_FILENAME = "lensguard.json"
GATE_FILENAME = "lensguard-gate.json"


def candidate_rows(report: dict) -> list[dict]:
    """Omit the aggregate row when displaying an earlier run from the ledger."""
    return [row for row in report["leaderboard"] if not row.get("composite")]


class ArtifactError(Exception):
    """The artifact is missing, unreadable, or from an incompatible version."""


def version_problem(data: dict) -> str | None:
    """Why this build cannot read a saved result, or None.

    Projects frozen by another version are evaluated again in a new folder, never adapted.
    """
    version = data.get("artifact_version")
    if version == ARTIFACT_VERSION:
        return None
    return (
        f"It was written by a different version of LensGuard (artifact_version {version!r}, "
        f"this build expects {ARTIFACT_VERSION}). Evaluate the corpus again in a new project "
        "folder."
    )


@dataclass(frozen=True)
class Gate:
    """A gate the researcher selected in the Studio, loadable in another pipeline.

    Scores passed to `Gate.check()` must come from the model snapshot recorded
    in the file. The caller is responsible for matching that snapshot.

        from lensguard import Gate
        gate = Gate.load("lensguard-gate.json")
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
    def load(cls, path: str | Path = GATE_FILENAME) -> Gate:
        path = Path(path)
        if not path.exists():
            raise ArtifactError(
                f"no gate at {path}. Create one in Studio after `lensguard bake-off`."
            )
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ArtifactError(f"{path} is not valid JSON: {exc}") from None

        if problem := version_problem(data):
            raise ArtifactError(f"{path} cannot be loaded. {problem} Do not edit the file.")

        chosen = data.get("chosen")
        if not chosen:
            if (data.get("honesty") or {}).get("no_candidate_beat_chance"):
                reason = "No held-out J interval lies entirely above 0, so no gate can be created."
            else:
                reason = f"Create one in Studio. It is saved as {GATE_FILENAME}."
            raise ArtifactError(f"{path} records no gate. {reason}")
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
