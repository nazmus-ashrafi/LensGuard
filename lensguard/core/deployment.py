"""A gate is the researcher's explicit choice, exported from an existing evaluation.

LensGuard chooses nothing itself. Any candidate whose held-out J interval lies entirely
above zero can be exported, with the threshold it was fitted with on calibration.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from lensguard.core import artifact

FILENAME = artifact.GATE_FILENAME


def options(report: dict) -> dict[str, bool]:
    """Return only complete candidates with a positive lower interval endpoint."""
    if (report.get("artifact_version") != artifact.ARTIFACT_VERSION
            or not report.get("run_id") or report["honesty"]["no_candidate_beat_chance"]):
        return {}
    directions = {}
    for entry in artifact.candidate_rows(report):
        low = entry["heldout"]["j_low"]
        if (not entry["applicable"] or entry["coverage"] != report["corpus"]["total"]
                or entry["threshold"] is None or low is None or low <= 0):
            continue
        direction = entry.get("higher_is_better")
        if isinstance(direction, bool):
            directions[entry["candidate"]] = direction
    return directions


def _export(report: dict, name: str, selected_at: str) -> dict:
    directions = options(report)
    if name not in directions:
        raise artifact.ArtifactError("This candidate is unavailable as a gate.")
    entry = next(e for e in artifact.candidate_rows(report) if e["candidate"] == name)
    chosen = {
        "candidate": name, "higher_is_better": directions[name],
        "threshold": entry["threshold"], "model_snapshot": entry.get("model_snapshot"),
        **{key: entry["heldout"][key] for key in ("youden_j", "j_low", "j_high")},
        **{key: entry[key] for key in ("judge", "rating_rule") if key in entry},
    }
    return {
        **{key: report[key] for key in (
            "artifact_version", "run_id", "derived_at", "project", "corpus", "honesty",
            "inputs_hash", "interval_method", "lensguard_version",
        ) if key in report},
        "selection": {"mode": "manual", "selected_at": selected_at},
        "score_provenance": {name: report.get("score_provenance", {}).get(name)},
        "chosen": chosen,
    }


def _read(path: Path) -> dict:
    if path.is_symlink() or not path.is_file():
        raise artifact.ArtifactError(f"Cannot verify {path.name} in the project folder.")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise artifact.ArtifactError(f"Invalid gate file at {path.name}.")
    return data


def status(root: Path, report: dict) -> dict:
    """Describe only gates that can be loaded from this project's saved files."""
    state = {"directions": {}, "selected": None, "error": None}
    if problem := artifact.version_problem(report):
        return {**state, "error": problem}
    try:
        path = root / FILENAME
        if not path.exists() and not path.is_symlink():
            return {**state, "directions": options(report)}
        saved = _read(path)
        name = saved["chosen"]["candidate"]
        timestamp = saved["selection"]["selected_at"]
        if not isinstance(timestamp, str) or saved != _export(report, name, timestamp):
            raise artifact.ArtifactError(f"{FILENAME} does not match the saved report.")
        return {**state, "directions": options(report), "selected": name}
    except (OSError, ValueError, KeyError, TypeError, artifact.ArtifactError):
        return {**state, "error": "The gate file is missing, unreadable or inconsistent with "
                                  "the saved report. Check the project folder before using it."}


def export(root: Path, report: dict, name: str) -> dict:
    payload = _export(report, name, datetime.now(UTC).isoformat())
    artifact.write(root / FILENAME, payload)
    return status(root, report)
