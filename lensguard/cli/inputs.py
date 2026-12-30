"""Identify experiment files by content and keep their names relative to the project."""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Iterable
from pathlib import Path

from lensguard import project
from lensguard.candidates import judges, registry
from lensguard.cli import supplied
from lensguard.ledger import store

CHANGED_EXPERIMENT = (
    "Restore the original to continue this project. A changed experiment needs a new project "
    "folder and fresh held-out images."
)


class InputError(RuntimeError):
    """The experiment cannot be identified or has changed since it was frozen."""


def digest(root: Path, name: str) -> str:
    path = (root / name).resolve()
    if Path(name).is_absolute() or not path.is_relative_to(root):
        raise InputError(f"{name} must be a relative path inside the project folder.")
    try:
        with path.open("rb") as source:
            return hashlib.file_digest(source, "sha256").hexdigest()
    except OSError as exc:
        raise InputError(f"Cannot read {name}: {exc.strerror}") from exc


def _declaration(candidate: project.Candidate) -> dict:
    # Explanations do not affect the experiment. JSON mode, because the ledger keeps this as JSON,
    # which turns the numbers in `ratings` into text.
    result = candidate.model_dump(
        mode="json", exclude_unset=True,
        include={"name", "higher_is_better", "judge_prompt", "ratings", "images"},
    )
    if candidate.scores is not None:
        # The same spelling as the digested file's name, on every platform.
        result["scores"] = candidate.scores.as_posix()
    return result


def configuration(config: project.Project | None, workflow: str) -> dict:
    if config is None:
        return {}
    # The display name does not affect the experiment.
    result = {"candidates": [_declaration(c) for c in config.candidate_list]}
    if workflow == "prepared":
        result.update(config.model_dump(mode="json", include={"images", "metadata", "sample"}))
        result["split"] = config.split_config.model_dump()
    if config.verdicts is not None:
        result["verdicts"] = config.verdicts.as_posix()
    if config.criterion is not None:
        result["criterion"] = config.criterion
    return result


def capture(root: Path, files: Iterable[str], candidates: list[str], *,
            workflow: str, config: project.Project | None) -> dict:
    root = root.resolve()
    return {
        "workflow": workflow,
        "files": {name: digest(root, name) for name in sorted(set(files))},
        "candidates": candidates,
        "config": configuration(config, workflow),
    }


def check(conn: sqlite3.Connection, root: Path, *, ask_ollama: bool = True) -> None:
    """Refuse an experiment that differs from the one frozen at `prepare`.

    `ask_ollama=False` leaves out the one comparison that needs a running Ollama.
    """
    manifest = store.input_manifest(conn)
    if manifest is None:
        if store.holdout_queries(conn):
            return
        raise InputError("The ledger predates file verification. "
                         "Use a new project folder and fresh held-out images.")

    root = root.resolve()
    problems = []
    for name, expected in manifest["files"].items():
        try:
            if digest(root, name) != expected:
                problems.append(f"{name} changed")
        except InputError as exc:
            problems.append(str(exc))
    found = project.find(root)
    try:
        config = project.load(found) if found else None
    except project.ConfigError as exc:
        raise InputError(f"{exc}\n{CHANGED_EXPERIMENT}") from exc
    current = configuration(config, manifest["workflow"])
    if current != manifest["config"]:
        before = manifest["config"].get("candidates", [])
        after = current.get("candidates", [])
        if before != after:
            old = [c["name"] for c in before]
            new = [c["name"] for c in after]
            if old == new:
                problems.append("lensguard.yaml candidates or directions changed "
                                "(including judge settings and scores files)")
            else:
                problems.append(f"lensguard.yaml candidates or directions changed ({old} to {new})")
        else:
            problems.append("lensguard.yaml preparation settings changed")
    if manifest["workflow"] == "prepared" and not store.holdout_queries(conn):
        specs = manifest.get("judges", {})
        if ask_ollama and config and not problems:
            try:
                current_specs = judges.describe(config.candidate_list)
            except judges.JudgeError as exc:
                raise InputError(str(exc)) from exc
            if current_specs != specs:
                problems.append("Ollama model digest, runtime version or judge protocol changed")
        prepared = store.prepared_snapshots(conn)
        from_files = supplied.candidates(manifest)
        for name in manifest["candidates"]:
            candidate = from_files.get(name) or registry.configured(name, specs)
            if candidate is None or prepared.get(name) != (candidate.model_snapshot or ""):
                problems.append(f"{name} model snapshot changed")
    if problems:
        raise InputError("\n".join([*problems, CHANGED_EXPERIMENT]))
