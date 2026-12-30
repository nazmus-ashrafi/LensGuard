"""Fit every candidate on calibration, read held-out once, freeze the result.

The order here is the methodology, so it is worth naming: thresholds are fitted from the
calibration split alone, then the held-out split is read **once**, then the artifact is
frozen. Nothing loops back.

The cached-run guard sits in front of all of it. Scoring is deterministic, so a bake-off
over identical inputs would reproduce its result exactly — and the only reason to re-run is
that something changed, which is precisely when re-reading held-out data begins to fit to
it. So an unchanged re-run returns the stored result and no held-out query is recorded.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sqlite3
import uuid
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Literal

from lensguard.candidates import judges, registry
from lensguard.cli import inputs
from lensguard.core import artifact, leaderboard
from lensguard.ledger import store


def inputs_hash(
    calibration: list[dict],
    heldout: list[dict],
    candidates: list[str],
    *,
    model_snapshots: dict[str, str | None] | None = None,
    score_provenance: dict[str, dict[str, str | None]] | None = None,
    manifest: dict | None = None,
) -> str:
    """A digest of everything that could change the answer.

    Deliberately covers the labels themselves, not just their count: relabelling one image
    without touching anything else genuinely changes the result, and a guard that missed
    that would serve a stale number as though it were current.
    """
    material = {
        "candidates": sorted(candidates),
        # A pinned model revision is part of the input even if it happens to produce the
        # same floating-point scores. Otherwise a cached artifact could keep naming the
        # previous snapshot after the implementation deliberately changes checkpoints.
        "model_snapshots": model_snapshots or {},
        "rows": [
            [r["sample_id"], r["verdict"], *(
                f"{k}={r[k]!r}" for k in sorted(r) if k.endswith("_score")
            )]
            for r in sorted(calibration + heldout, key=lambda r: r["sample_id"])
        ],
    }
    if manifest is not None:
        material["manifest"] = manifest
        material["heldout"] = sorted(r["sample_id"] for r in heldout)
    if score_provenance:
        material["score_provenance"] = score_provenance
    blob = json.dumps(material, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def split_sha256(rows: list[dict], files: dict[str, str]) -> str | None:
    """One code for the images on one side of the split, or None if any was not recorded.

    `files` holds each file's digest from `prepare` or `import`. The code is built from these
    and not from the names, because unrelated corpora often number their images alike, and one
    seed then splits them alike. `_measurement_methods` states the recipe for the reader.
    """
    digests = [files.get(r["image"]) for r in rows]
    if None in digests:
        return None
    return hashlib.sha256("".join(f"{d}\n" for d in sorted(digests)).encode()).hexdigest()


def _performance_dict(p: leaderboard.Performance) -> dict:
    return {
        "n": p.n,
        "accepts": p.accepts,
        "rejects": p.rejects,
        "sensitivity": p.sensitivity,
        "specificity": p.specificity,
        "youden_j": p.youden_j,
        "j_low": p.j_low,
        "j_high": p.j_high,
        "sens_low": p.sens_low,
        "sens_high": p.sens_high,
        "spec_low": p.spec_low,
        "spec_high": p.spec_high,
        "beats_chance": p.beats_chance,
    }


def _roc(entry: leaderboard.Entry) -> dict | None:
    """The calibration staircase plus the single held-out point.

    Skipped candidates have no curve.
    """
    if not entry.applicable:
        return None
    curve = entry.calibration_curve
    if not curve:
        return None
    cal, held = entry.calibration, entry.heldout
    return {
        "curve": curve,
        # Where the fitted threshold sits on the curve above.
        "fitted": {
            "fpr": None if cal.specificity is None else 1 - cal.specificity,
            "tpr": cal.sensitivity,
            "threshold": entry.threshold,
        },
        # One dot, with an interval on each axis — five held-out accepts cannot support a
        # point estimate presented without one.
        "heldout": {
            "fpr": None if held.specificity is None else 1 - held.specificity,
            "tpr": held.sensitivity,
            "fpr_low": None if held.spec_high is None else 1 - held.spec_high,
            "fpr_high": None if held.spec_low is None else 1 - held.spec_low,
            "tpr_low": held.sens_low,
            "tpr_high": held.sens_high,
        },
    }


def rating_rule(threshold: float) -> str:
    accepted = [n for n in judges.RATINGS if leaderboard.passes(judges.normalized(n), threshold, True)]
    if not accepted:
        return "Reject all ratings"
    if len(accepted) == len(judges.RATINGS):
        return "Accept all ratings"
    if len(accepted) == 1:
        return "Accept only 5/5"
    return f"Accept {accepted[0]}/5 or higher"


def _scoring_environment() -> dict[str, str | None]:
    """The libraries behind the built-in metrics and the device they run on.

    Either can change the last digits of a score. Read when the result is created, so None
    means that the library was not installed, or torch could not be loaded, at that moment.
    """
    found: dict[str, str | None] = {}
    for name in ("torch", "torchvision", "transformers", "lpips", "pillow"):
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            found[name] = None
    found["device"] = None
    if found["torch"]:
        try:
            from lensguard.candidates import metrics  # noqa: PLC0415, needs the optional torch

            found["device"] = metrics._device()
        except (ImportError, OSError):
            # The scores exist already, so a broken torch must not cost the result.
            pass
    return found


def _measurement_methods() -> dict:
    """Record the measurement environment once, alongside the results it produced."""
    return {
        "versions": {
            "python": platform.python_version(),
            **{name: version(name) for name in ("numpy", "scipy", "scikit-learn")},
        },
        "split": (
            "split_sha256 identifies the images on each side of the split. LensGuard sorted the "
            "SHA-256 digests of the image files, one per sample and each followed by a newline, "
            "and took the SHA-256 of that text. File names, prompts, references and verdicts are "
            "not part of it. It is null if the image files were not recorded."
        ),
        "calibration": (
            "LensGuard tested every distinct decision on the calibration images, including "
            "passing all or none. It used scikit-learn roc_curve with drop_intermediate=False "
            "and reversed the sign of lower-is-better scores."
        ),
        "threshold": (
            "LensGuard chose the highest Youden’s J (sensitivity + specificity − 1). "
            "It compared whole counts so exact ties went to the stricter cutoff. "
            "Between two scores it used their midpoint, or the passing score if the "
            "midpoint rounded to an endpoint. A score equal to the cutoff passes."
        ),
        "validation": (
            "LensGuard applied each fixed cutoff once on held-out images. "
            "It used scikit-learn confusion_matrix to count correct and incorrect decisions "
            "and calculated sensitivity and specificity from those counts."
        ),
        "intervals": (
            "SciPy binomtest(...).proportion_ci supplied 95% Wilson intervals for sensitivity "
            "and specificity (wilson). LensGuard combined continuity-corrected bounds "
            "(wilsoncc) for the interval around J."
        ),
        "selection": (
            "A candidate beat chance only if its entire J interval was above zero. "
            "LensGuard listed every candidate in the configured order and selected none. "
            "A gate is the researcher's choice, and choosing the highest held-out J tends "
            "to overstate that candidate's performance."
        ),
    }


def build_report(
    conn: sqlite3.Connection,
    candidates: list[str] | None = None,
    *,
    overrides: dict[str, bool] | None = None,
) -> dict:
    """Everything the terminal prints and the Studio renders, computed once.

    `overrides` carries `higher_is_better` as declared in `lensguard.yaml`. Built-ins
    resolve from the registry without it; an imported corpus needs it, because its
    `<name>_score` columns are somebody else's metrics and nothing here knows which way
    they point.
    """
    provenance = store.score_provenance(conn)
    manifest = store.input_manifest(conn) or {}
    specs = manifest.get("judges", {})
    score_snapshots = store.score_snapshots(conn)
    calibration = store.rows_for_split(conn, "calibration")
    heldout = store.rows_for_split(conn, "heldout")
    names = candidates or store.candidates_present(conn)

    directions = registry.directions(names, overrides=overrides)
    entries = leaderboard.build(calibration, heldout, names, directions)
    usable = [
        e for e in entries
        if e.applicable and e.heldout.youden_j is not None
    ]
    winners = [e for e in usable if e.heldout.beats_chance]
    counts = store.counts(conn)
    methods = _measurement_methods()
    if any(provenance.get(name, {}).get("origin") == store.LENSGUARD
           for name in names if name in registry.names()):
        methods["scoring"] = _scoring_environment()
    codes = {split: split_sha256(rows, manifest.get("files", {}))
             for split, rows in (("calibration", calibration), ("heldout", heldout))}

    return {
        "artifact_version": artifact.ARTIFACT_VERSION,
        "interval_method": leaderboard.INTERVAL_METHOD,
        "methods": methods,
        "score_provenance": provenance,
        "derived_at": datetime.now(UTC).isoformat(),
        "project": store.project_name(conn),
        "corpus": {
            "total": counts["samples"],
            "labelled": counts["labelled"],
            "calibration": len(calibration),
            "heldout": len(heldout),
            "verdicts": counts["verdicts"],
            "label_provenance": counts["label_provenance"],
            "all_labels_blind": counts["all_labels_blind"],
            # "random" when `prepare` drew the labelling order, None when no order was drawn.
            "label_order": store.label_order(conn),
            "criterion": store.criterion(conn),
            # How the split was frozen, carried into the artifact so a reader six weeks
            # later can see what it was grouped by. None for an imported ledger, which
            # took its split from the CSV and never froze one here.
            "split_freeze": store.split_freeze(conn),
            # Two reports with equal codes used the same images. `inputs_hash` cannot show
            # that, because it also changes with the verdicts, the scores and the candidates.
            "split_sha256": codes if all(codes.values()) else None,
        },
        "leaderboard": [
            {
                "candidate": e.candidate,
                "model_snapshot": score_snapshots.get(e.candidate),
                "higher_is_better": directions[e.candidate],
                "threshold": e.threshold if e.applicable else None,
                **({"judge": specs[e.candidate], "rating_rule": rating_rule(e.threshold)}
                   if e.candidate in specs and e.applicable else {}),
                "applicable": e.applicable,
                "skipped_reason": e.skipped_reason,
                "coverage": e.coverage,
                "total": e.total,
                "calibration": _performance_dict(e.calibration),
                "heldout": _performance_dict(e.heldout),
                "roc": _roc(e),
            }
            for e in entries
        ],
        "honesty": {"no_candidate_beat_chance": not winners},
        "samples": [
            {
                "sample_id": r["sample_id"],
                "split": split,
                "image": r["image"],
                "reference": r["reference"],
                "metadata": r["metadata"],
                "prompt": r["prompt"],
                "verdict": r["verdict"],
                # What each candidate's frozen threshold would have decided, computed here
                # rather than in the browser. A page that re-derives what it displays can
                # drift from the statistics printed beside it, and a confusion matrix that
                # contradicts the sensitivity above it discredits both.
                "gate": _gate_decisions(r, entries, directions),
                **({"ratings": {name: int(4 * r[f"{name}_score"] + 1) for name in specs}}
                   if specs else {}),
                **{k: v for k, v in r.items() if k.endswith("_score")},
            }
            for split, rows in (("calibration", calibration), ("heldout", heldout))
            for r in rows
        ],
    }


def _gate_decisions(
    row: dict, entries: list[leaderboard.Entry], directions: dict[str, bool]
) -> dict[str, bool | None]:
    """`{candidate: passed}` for this sample. None where the candidate did not score it.

    None rather than False: an unscored sample was not judged and failed, it was not judged
    at all, and collapsing the two would put it in a confusion-matrix cell it does not
    belong in.
    """
    decisions: dict[str, bool | None] = {}
    for entry in entries:
        if not entry.applicable:
            continue
        value = row.get(f"{entry.candidate}_score")
        decisions[entry.candidate] = (
            None
            if value is None
            else leaderboard.passes(
                value, entry.threshold, directions[entry.candidate]
            )
        )
    return decisions


def declared_directions(project_root: Path, manifest: dict | None = None) -> dict[str, bool]:
    """Resolve explicit directions from the same declarations that identify the run."""
    if manifest is not None:
        declarations = manifest["config"].get("candidates", [])
    else:
        # Older ledgers have no saved declarations.
        from lensguard import project as config_file  # noqa: PLC0415

        found = config_file.find(project_root)
        if found is None:
            return {}
        try:
            config = config_file.load(found)
        except config_file.ConfigError as exc:
            raise inputs.InputError(str(exc)) from exc
        declarations = inputs.configuration(config, "prepared")["candidates"]

    return registry.directions(
        [c["name"] for c in declarations],
        overrides={c["name"]: c["higher_is_better"] for c in declarations
                   if "higher_is_better" in c},
    )


def configured_order(order: list[str], members: set[str]) -> list[str]:
    """`members` in the order the researcher configured them, then any others by name.

    The report lists candidates in this order and ranks nothing.
    """
    ordered = [name for name in dict.fromkeys(order) if name in members]
    return ordered + sorted(members - set(ordered))


ExportStatus = Literal["frozen", "restored", "unchanged"]


def check_verdicts(calibration: list[dict], heldout: list[dict]) -> None:
    """Refuse unless each split holds both verdicts: J is undefined without them.

    The split is frozen before labelling, so it cannot be balanced by verdict, and a small
    or lopsided project can end with a split of one verdict. Relabelling to fix that would
    reshape the evidence after the fact, so the remedy is a new project.
    """
    for split, rows in (("calibration", calibration), ("held-out", heldout)):
        accepted = sum(1 for r in rows if r["verdict"] == "ACCEPT")
        rejected = len(rows) - accepted
        if not accepted or not rejected:
            raise RuntimeError(
                f"{split} has {accepted} accepted and {rejected} rejected images. Youden's J "
                "compares how a metric treats accepted and rejected images, so each split "
                "needs at least one of each. The split remains frozen. No performance was "
                "evaluated. Use a new project with more images."
            )


def check_coverage(rows: list[dict], names: list[str], workflow: str | None) -> None:
    """Refuse unless every metric scored every image, naming the gaps and the fix."""
    gaps = []
    unscoreable = False
    for name in names:
        missing = [r for r in rows if r.get(f"{name}_score") is None]
        if missing:
            ids = sorted(r["sample_id"] for r in missing)
            examples = ", ".join(ids[:3]) + (", …" if len(ids) > 3 else "")
            gaps.append(f"{name} failed to score {len(ids)} of {len(rows)} images ({examples})")
            candidate = registry.get(name)
            if candidate is not None and not all(candidate.can_score(r) for r in missing):
                unscoreable = True
    if not gaps:
        return
    if workflow == "imported":
        fix = "Fix the CSV and import it into a new project folder."
    elif unscoreable:
        # The metadata and the candidate list are fixed at `prepare`, so this cannot be
        # repaired in place.
        fix = (
            "Some of these images lack the prompt or reference image the metric needs, so "
            "running again cannot fill them. A new project with complete metadata is needed."
        )
    else:
        fix = (
            "Run `lensguard bake-off` again: scores already computed are kept and only the "
            "missing ones are retried."
        )
    raise RuntimeError(
        "; ".join(gaps) + ". Every metric must score every image, or its J would cover a "
        "different set of images from the others. Nothing was frozen and held-out data was "
        f"not read. {fix}"
    )


def run(conn: sqlite3.Connection, project_root: Path) -> tuple[dict, ExportStatus]:
    """Run once, then verify or recover the export on subsequent calls."""
    out = project_root / artifact.DEFAULT_FILENAME
    manifest = store.input_manifest(conn)
    if manifest is not None:
        inputs.check(conn, project_root)
    try:
        provenance = store.score_provenance(conn)
        snapshots = store.score_snapshots(conn)
    except ValueError as exc:
        raise RuntimeError(str(exc)) from exc
    calibration = store.rows_for_split(conn, "calibration")
    heldout = store.rows_for_split(conn, "heldout")
    if not calibration:
        raise RuntimeError("no labelled calibration samples — nothing to fit a threshold on")
    if not heldout:
        raise RuntimeError("no labelled held-out samples — nothing to validate against")
    # A project already evaluated returns its stored result, or refuses changed inputs, below.
    # The checks guard a new evaluation only: they must not block restoring an older export.
    locked = bool(store.holdout_queries(conn))
    if not locked:
        check_verdicts(calibration, heldout)

    scored = store.candidates_present(conn)
    directions = declared_directions(project_root, manifest)
    # A candidate the project declared but which scored nothing is kept in `names`, so the
    # coverage check below stops the run and names it. Dropping it instead would let `dino`
    # on a corpus with no reference images simply vanish, and an absence reads as "we did
    # not try it".
    if manifest and manifest["workflow"] == "imported":
        names = configured_order([*directions, *manifest["candidates"]],
                                 set(scored) | set(manifest["candidates"]))
    else:
        names = configured_order(list(directions), set(scored) | set(directions))
    # 🔴 With no scores, every downstream step still "succeeds": the leaderboard is empty,
    # nothing beat chance, and the report announced "No candidate beat chance on held-out
    # data — that is a finding, not a failure" over candidates that were never measured.
    # A confident empirical claim about work that did not happen is the one thing this
    # tool may never do, so it refuses to freeze instead.
    if not scored:
        raise RuntimeError(
            "no candidate has scored a single sample, so there is nothing to compare "
            "against these labels and no result can be frozen."
        )
    if not locked:
        check_coverage(calibration + heldout, names, store.workflow(conn))
    digest = inputs_hash(
        calibration,
        heldout,
        names,
        model_snapshots=snapshots,
        score_provenance=provenance,
        manifest=manifest,
    )

    cached = store.find_run(conn, digest)
    if cached is not None:
        report = json.loads(cached["metrics"])
        if problem := artifact.version_problem(report):
            raise RuntimeError(f"This project's saved result cannot be used. {problem}")
        return report, "restored" if artifact.recover(out, report) else "unchanged"

    if store.holdout_queries(conn):
        raise RuntimeError(
            "this project's held-out data has already been evaluated. The stored result "
            "remains available through `lensguard studio`, but changed labels, scores, or "
            "candidates need a new project with fresh held-out samples."
        )

    artifact.require_new_file(out)
    run_id = str(uuid.uuid4())
    store.start_run(conn, run_id, "bake-off", digest, names, len(calibration) + len(heldout))
    try:
        report = build_report(conn, names, overrides=directions)
        report["lensguard_version"] = version("lensguard")
        report["inputs_hash"] = digest
    except Exception as exc:
        store.fail_run(conn, run_id, str(exc))
        conn.commit()
        raise

    report["run_id"] = run_id
    store.finish_run(conn, run_id, report)
    # The row is the lock as well as the audit record. Once it exists, only the exact cached
    # result above may be returned; changed evidence must bring fresh held-out samples.
    store.record_holdout_query(conn, run_id, digest, len(names), len(heldout))
    conn.commit()

    artifact.write(out, report)
    return report, "frozen"
