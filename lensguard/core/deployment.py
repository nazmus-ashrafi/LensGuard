"""A user-selected gate is a separate export of an existing calibration decision."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from lensguard.core import artifact, leaderboard

FILENAME = "lensguard-gate.json"


def _direction(report: dict, entry: dict) -> bool | None:
    if "higher_is_better" in entry:
        value = entry["higher_is_better"]
        return value if isinstance(value, bool) else None

    # Earlier v2 reports stored calibration decisions, but no per-row direction.
    # Use only those decisions. Today's registry or YAML may have changed.
    name = entry["candidate"]
    possible = {True, False}
    for sample in report.get("samples", []):
        if sample["split"] != "calibration":
            continue
        score = sample.get(f"{name}_score")
        passed = sample.get("gate", {}).get(name)
        if score is None or not isinstance(passed, bool):
            return None
        possible = {d for d in possible if leaderboard.passes(score, entry["threshold"], d) == passed}
    return possible.pop() if len(possible) == 1 else None


def options(report: dict) -> dict[str, bool]:
    """Return only complete candidates with a positive lower interval endpoint."""
    if (report.get("artifact_version") != artifact.ARTIFACT_VERSION or report.get("chosen")
            or not report.get("run_id") or report["honesty"]["no_candidate_beat_chance"]):
        return {}
    directions = {}
    for entry in artifact.candidate_rows(report):
        low = entry["heldout"]["j_low"]
        if (not entry["applicable"] or entry["coverage"] != report["corpus"]["total"]
                or entry["threshold"] is None or low is None or low <= 0):
            continue
        direction = _direction(report, entry)
        if direction is not None:
            directions[entry["candidate"]] = direction
    return directions


def _export(report: dict, name: str, selected_at: str) -> dict:
    directions = options(report)
    if name not in directions:
        raise artifact.ArtifactError("This candidate is unavailable for manual selection.")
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
        "selection": {"mode": "manual", "selected_at": selected_at,
                      "overlaps": entry["ties_with"], "automatic_choice": None},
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
    if report.get("artifact_version") != artifact.ARTIFACT_VERSION:
        return {**state, "error": "This historical report uses an older gate format."}
    try:
        if report["chosen"]:
            if _read(root / artifact.DEFAULT_FILENAME) != report:
                raise artifact.ArtifactError("lensguard.json differs from the saved report.")
            return {**state, "selected": report["chosen"]["candidate"]}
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
