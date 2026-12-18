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
import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path

from lensguard.candidates import registry
from lensguard.core import artifact, leaderboard
from lensguard.ledger import store


def inputs_hash(
    calibration: list[dict],
    heldout: list[dict],
    candidates: list[str],
    *,
    model_snapshots: dict[str, str | None] | None = None,
    score_provenance: dict[str, dict[str, str | None]] | None = None,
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
    # Ledgers that predate source tracking must retain their original cache key.
    if score_provenance and any(p["origin"] != "unknown" for p in score_provenance.values()):
        material["score_provenance"] = score_provenance
    blob = json.dumps(material, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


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


def _roc(
    entry: leaderboard.Entry, calibration: list[dict], ascending: bool
) -> dict | None:
    """The calibration staircase plus the single held-out point.

    None for a skipped candidate and for the composite — a conjunction has no single score
    axis to sweep along, so it has no curve. The held-out side is one point by construction:
    the chosen threshold, read once.
    """
    if not entry.applicable or entry.is_composite:
        return None
    curve = leaderboard.roc_points(calibration, entry.candidate, ascending=ascending)
    if not curve:
        return None
    cal, held = entry.calibration, entry.heldout
    return {
        "curve": curve,
        # Where the fitted threshold sits on the curve above.
        "chosen": {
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
    score_snapshots = store.score_snapshots(conn)
    calibration = store.rows_for_split(conn, "calibration")
    heldout = store.rows_for_split(conn, "heldout")
    names = candidates or store.candidates_present(conn)

    directions = registry.directions(names, overrides=overrides)
    entries = leaderboard.build(calibration, heldout, names, directions)
    combined = leaderboard.composite(entries, calibration, heldout, directions)
    if combined is not None:
        entries = [*entries, combined]

    # `chosen` stays a single candidate. The composite is reported, never selected: it was
    # not fitted as a whole, and `Gate.check()` takes one candidate and one threshold, so
    # freezing a conjunction would mean an artifact the public API cannot load.
    usable = [
        e for e in entries
        if e.applicable and not e.is_composite and e.heldout.youden_j is not None
    ]
    winners = [e for e in usable if e.heldout.beats_chance]
    # A leading row is not a supported choice when its interval overlaps another
    # candidate's. Freezing the first row anyway would turn arbitrary sort order into a
    # deployable gate, contradicting the refusal to rank inside the noise band.
    chosen = winners[0] if winners and not winners[0].ties_with else None
    counts = store.counts(conn)

    return {
        "artifact_version": artifact.ARTIFACT_VERSION,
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
            # How the split was frozen, carried into the artifact so a reader six weeks
            # later can see what it was grouped by. None for an imported ledger, which
            # took its split from the CSV and never froze one here.
            "split_freeze": store.split_freeze(conn),
        },
        "leaderboard": [
            {
                "candidate": e.candidate,
                "model_snapshot": score_snapshots.get(e.candidate),
                # A conjunction has no single threshold — it is its components' thresholds.
                "threshold": None if (e.skipped_reason or e.is_composite) else e.threshold,
                "applicable": e.applicable,
                "skipped_reason": e.skipped_reason,
                "coverage": e.coverage,
                "total": e.total,
                "composite": e.is_composite,
                "components": e.components,
                "calibration": _performance_dict(e.calibration),
                "heldout": _performance_dict(e.heldout),
                "roc": _roc(e, calibration, directions.get(e.candidate, True)),
                "ties_with": e.ties_with,
            }
            for e in entries
        ],
        "chosen": (
            {
                "candidate": chosen.candidate,
                "model_snapshot": score_snapshots.get(chosen.candidate),
                "threshold": chosen.threshold,
                # Frozen with the threshold: without it, `Gate.check()` in a user's own
                # pipeline would evaluate a distance backwards and pass exactly the images
                # it should block.
                "higher_is_better": directions[chosen.candidate],
                "youden_j": chosen.heldout.youden_j,
                "j_low": chosen.heldout.j_low,
                "j_high": chosen.heldout.j_high,
                "enforceable": True,
                "caveat": None,
            }
            if chosen else None
        ),
        "honesty": {
            "selection_effect": leaderboard.selection_effect(entries, len(heldout)),
            "labels_to_separate": leaderboard.labels_needed_to_separate(entries),
            # Stated rather than left to be noticed: on a lopsided corpus, a rule that
            # always answers with the majority class scores well without discriminating.
            "majority_baseline": (
                max(counts["verdicts"].values()) / counts["labelled"]
                if counts["labelled"] and counts["verdicts"] else None
            ),
            "no_candidate_beat_chance": not winners,
        },
        "samples": [
            {
                "sample_id": r["sample_id"],
                "split": split,
                "image": r["image"],
                "reference": r["reference"],
                "metadata": r["metadata"],
                "prompt": r["prompt"],
                "verdict": r["verdict"],
                "failure_tag": r["failure_tag"],
                "note": r["note"],
                # What each candidate's frozen threshold would have decided, computed here
                # rather than in the browser. A page that re-derives what it displays can
                # drift from the statistics printed beside it, and a confusion matrix that
                # contradicts the sensitivity above it discredits both.
                "gate": _gate_decisions(r, entries, directions),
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
    by_name = {e.candidate: e for e in entries}
    decisions: dict[str, bool | None] = {}
    for entry in entries:
        if not entry.applicable:
            continue
        if entry.is_composite:
            # The conjunction, so the matrix works for it too — which is the view the demo
            # app showed. Undefined, not failed, when any component is missing a score.
            parts = [
                leaderboard.passes(
                    row[f"{c}_score"], by_name[c].threshold, directions[c]
                )
                for c in entry.components
                if row.get(f"{c}_score") is not None
            ]
            complete = len(parts) == len(entry.components)
            decisions[entry.candidate] = all(parts) if complete else None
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


def declared_directions(project_root: Path) -> dict[str, bool]:
    """`higher_is_better` for every candidate the project's config declares.

    Empty when there is no config, which is the `import`-created case. A candidate the
    registry does not know and the config does not declare falls back to higher-is-better —
    the assumption that was wrong for LPIPS, and the reason the config key exists.
    """
    from lensguard import project as config_file  # noqa: PLC0415 — keeps this module light

    found = config_file.find(project_root)
    if found is None:
        return {}
    try:
        config = config_file.load(found)
    except config_file.ConfigError:
        # A broken config is reported by the commands that own it (`prepare`, `import`).
        # Failing the bake-off over it would block a report the ledger can produce anyway.
        return {}
    return {c.name: c.higher_is_better for c in config.candidate_list}


def run(conn: sqlite3.Connection, out: Path) -> tuple[dict, bool]:
    """Run the bake-off. Returns `(report, was_cached)`."""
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

    scored = store.candidates_present(conn)
    # A candidate the project declared but which scored nothing still appears on the
    # leaderboard, skipped with its reason. Dropping it would break the rule that a skipped
    # candidate is always reported: `dino` on a corpus with no reference images would
    # simply vanish, and an absence reads as "we did not try it".
    names = sorted(set(scored) | set(declared_directions(out.parent)))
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
    digest = inputs_hash(
        calibration,
        heldout,
        names,
        model_snapshots=snapshots,
        score_provenance=provenance,
    )

    cached = store.find_run(conn, digest)
    if cached is not None:
        return json.loads(cached["metrics"]), True

    if store.holdout_queries(conn):
        raise RuntimeError(
            "this project's held-out data has already been evaluated. The stored result "
            "remains available through `lensguard studio`, but changed labels, scores, or "
            "candidates need a new project with fresh held-out samples."
        )

    run_id = str(uuid.uuid4())
    store.start_run(conn, run_id, "bake-off", digest, names, len(calibration) + len(heldout))
    try:
        report = build_report(conn, names, overrides=declared_directions(out.parent))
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

    artifact.write(out, report, force=True)
    return report, False
