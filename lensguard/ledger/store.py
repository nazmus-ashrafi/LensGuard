"""Typed reads and writes over the ledger. Plain SQL, no abstraction over it.

Every query here is small enough to read in one sitting, which is the point: what the
product measures should be legible from what it stores, without an ORM in between.

The one non-obvious query is `latest_labels`. Labels are append-only, so a sample can
carry several rows and the most recent one wins — including when that row's verdict is
NULL, which is how an undo reads back as "no verdict" without destroying the history of
what was decided.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from typing import Any

SPLITS = ("calibration", "heldout")

# Where a verdict came from. `STUDIO` means a human gave it in the Label screen, where
# blindness is checked against the ledger at the moment of writing; `IMPORTED` means it
# arrived in a CSV and this tool knows nothing about how it was collected.
STUDIO = "studio"
IMPORTED = "imported"
LENSGUARD = "lensguard"
PROVENANCES = (STUDIO, IMPORTED)


def _now() -> str:
    return datetime.now(UTC).isoformat()


# --- writes ---------------------------------------------------------------------

def set_project(conn: sqlite3.Connection, name: str) -> None:
    conn.execute(
        "INSERT INTO project (id, name, created_at) VALUES (1, ?, ?) "
        "ON CONFLICT(id) DO UPDATE SET name = excluded.name",
        (name, _now()),
    )


def add_sample(
    conn: sqlite3.Connection,
    sample_id: str,
    split: str,
    image: str,
    prompt: str | None = None,
    reference: str | None = None,
    metadata: dict[str, str] | None = None,
    group_key: str | None = None,
) -> None:
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    conn.execute(
        "INSERT INTO samples (sample_id, split, image, prompt, reference, metadata, "
        "group_key, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (sample_id, split, image, prompt, reference,
         json.dumps(metadata) if metadata else None, group_key, _now()),
    )


def record_split_freeze(
    conn: sqlite3.Connection,
    *,
    group_by: str | None,
    seed: int,
    heldout_fraction: float,
    groups: int,
    units: int,
) -> None:
    """Record how the split was assigned. Written once, at `prepare`.

    Stored rather than recomputed on demand, because a split that can be recomputed is a
    split that can be recomputed until the answer improves. This row is the evidence that
    the frozen assignment is the one that was actually used.
    """
    conn.execute(
        "INSERT INTO split_freeze (id, group_by, seed, heldout_fraction, groups, units, "
        "frozen_at) VALUES (1, ?, ?, ?, ?, ?, ?) ON CONFLICT(id) DO NOTHING",
        (group_by, seed, heldout_fraction, groups, units, _now()),
    )


def split_freeze(conn: sqlite3.Connection) -> dict[str, Any] | None:
    """How this project's split was assigned, or None for a ledger that arrived via import.

    `grouped` is derived here rather than stored: it is the question every consumer
    actually asks — did grouping merge anything, and therefore is the effective sample
    size smaller than the row count the intervals were computed on?
    """
    row = conn.execute("SELECT * FROM split_freeze WHERE id = 1").fetchone()
    if row is None:
        return None
    out = dict(row)
    out.pop("id")
    out["grouped"] = out["groups"] < out["units"]
    return out


def record_prepared(
    conn: sqlite3.Connection, candidate: str, model_snapshot: str
) -> None:
    """Note that this candidate's weights have been fetched.

    Latest write wins: re-preparing after a model revision changes should update the
    record, not keep the stale one.
    """
    conn.execute(
        "INSERT INTO prepared (candidate, model_snapshot, prepared_at) VALUES (?, ?, ?) "
        "ON CONFLICT(candidate) DO UPDATE SET "
        "  model_snapshot = excluded.model_snapshot, prepared_at = excluded.prepared_at",
        (candidate, model_snapshot, _now()),
    )


def prepared_snapshots(conn: sqlite3.Connection) -> dict[str, str]:
    """Exact candidate snapshots `prepare` has already fetched.

    What `bake-off` diffs against the current registry, so both a newly added candidate and
    a changed revision are fetched before compute starts rather than part-way through it.
    """
    return {
        r["candidate"]: r["model_snapshot"]
        for r in conn.execute("SELECT candidate, model_snapshot FROM prepared")
    }


def _metadata(row: sqlite3.Row) -> dict[str, str]:
    """A sample's provenance blob, or `{}` — an absent column and an empty one read alike."""
    raw = row["metadata"]
    return json.loads(raw) if raw else {}


def add_score(
    conn: sqlite3.Connection,
    sample_id: str,
    candidate: str,
    value: float,
    *,
    model_snapshot: str | None = None,
    origin: str = "unknown",
    source: str | None = None,
) -> None:
    written = conn.execute(
        "INSERT INTO scores "
        "(sample_id, candidate, value, scored_at, model_snapshot, origin, source) "
        "VALUES (?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT(sample_id, candidate) DO UPDATE SET "
        "  value = excluded.value, scored_at = excluded.scored_at, "
        "  model_snapshot = excluded.model_snapshot "
        "WHERE scores.origin = excluded.origin AND scores.source IS excluded.source",
        (sample_id, candidate, value, _now(), model_snapshot, origin, source),
    )
    if not written.rowcount:
        raise ValueError(f"Cannot replace {candidate!r} scores from another source.")


def add_label(
    conn: sqlite3.Connection,
    sample_id: str,
    verdict: str | None,
    *,
    provenance: str,
    scores_were_blind: bool,
    failure_tag: str | None = None,
    note: str | None = None,
) -> None:
    """Append a verdict. `verdict=None` is an undo: it supersedes without erasing.

    `provenance` has no default on purpose. A writer that does not say where its verdict
    came from would inherit whatever default seemed reasonable the day this was written,
    which is exactly how `import` ended up asserting blindness it could not verify.
    """
    if provenance not in PROVENANCES:
        raise ValueError(f"unknown provenance {provenance!r}; expected one of {PROVENANCES}")
    conn.execute(
        "INSERT INTO labels (sample_id, verdict, failure_tag, note, scores_were_blind, "
        "provenance, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (sample_id, verdict, failure_tag, note, int(scores_were_blind), provenance, _now()),
    )


def has_score(conn: sqlite3.Connection, sample_id: str) -> bool:
    """Does any candidate already have a score for this sample?

    The Label screen writes `scores_were_blind` from this rather than asserting it. Today
    the answer is always False during labelling — nothing computes scores before
    `bake-off`, which is deliberate. But a claim that
    is checked stays true when that changes, and a claim that is hardcoded does not.
    """
    return conn.execute(
        "SELECT 1 FROM scores WHERE sample_id = ? LIMIT 1", (sample_id,)
    ).fetchone() is not None


# --- reads ----------------------------------------------------------------------

def project_name(conn: sqlite3.Connection) -> str | None:
    row = conn.execute("SELECT name FROM project WHERE id = 1").fetchone()
    return row["name"] if row else None


def candidates_present(conn: sqlite3.Connection) -> list[str]:
    """Candidates that have at least one score, in a stable order."""
    return [r["candidate"] for r in conn.execute(
        "SELECT DISTINCT candidate FROM scores ORDER BY candidate"
    )]


def coverage(conn: sqlite3.Connection) -> dict[str, int]:
    """How many samples each candidate actually scored.

    Surfaced rather than assumed: a candidate that could only score part of the corpus
    (LPIPS without a source image, a text metric without a prompt) must be reported as
    partial, never silently averaged over whatever it happened to cover.
    """
    return {
        r["candidate"]: r["n"]
        for r in conn.execute(
            "SELECT candidate, COUNT(*) AS n FROM scores GROUP BY candidate ORDER BY candidate"
        )
    }


def latest_labels(conn: sqlite3.Connection) -> dict[str, sqlite3.Row]:
    """The winning label per sample — the highest `label_id`, undo included."""
    return {
        r["sample_id"]: r
        for r in conn.execute(
            "SELECT l.* FROM labels l JOIN ("
            "  SELECT sample_id, MAX(label_id) AS label_id FROM labels GROUP BY sample_id"
            ") m ON l.label_id = m.label_id"
        )
    }


def unlabelled_samples(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """The labelling queue: samples carrying no current verdict, in a stable order.

    🔴 **This query does not touch the `scores` table, and must never be changed to.** It
    is what the Label screen reads, and a blind verdict is blind because the score is not
    reachable — not because the UI declines to render it. Filtering `all_samples()` here
    would put every score one JSON field away from the labeller, and a leak there does not
    crash anything: it silently anchors the ground truth the whole product rests on.

    `split` is withheld for the same reason. Knowing an image is held-out is a weaker
    anchor than a score, but it is free to not send it.

    Order is by `sample_id` so the queue is identical on every load. Combined with "only
    unlabelled rows appear", that is the whole of resumability: reload the page and you are
    on the same image, with no cursor stored anywhere.
    """
    labelled = {sid for sid, row in latest_labels(conn).items() if row["verdict"] is not None}
    return [
        {
            "sample_id": r["sample_id"],
            "prompt": r["prompt"],
            "has_reference": bool(r["reference"]),
        }
        for r in conn.execute(
            "SELECT sample_id, prompt, reference FROM samples ORDER BY sample_id"
        )
        if r["sample_id"] not in labelled
    ]


def samples_to_score(
    conn: sqlite3.Connection,
    candidate: str,
    *,
    model_snapshot: str | None = None,
) -> list[dict[str, Any]]:
    """Samples this exact candidate snapshot has not scored yet, in a stable order.

    Already-scored samples are skipped rather than recomputed. Scoring is deterministic, so
    a second pass would produce identical numbers at full cost — and it makes an
    interrupted run resumable, which matters most on the corpus where it matters at all:
    the big one, where someone pressed Ctrl-C at image 400.
    """
    if model_snapshot is None:
        where = (
            "SELECT 1 FROM scores sc "
            "WHERE sc.sample_id = s.sample_id AND sc.candidate = ?"
        )
        params = (candidate,)
    else:
        where = (
            "SELECT 1 FROM scores sc "
            "WHERE sc.sample_id = s.sample_id AND sc.candidate = ? "
            "AND sc.model_snapshot = ?"
        )
        params = (candidate, model_snapshot)

    return [
        {
            "sample_id": r["sample_id"],
            "image": r["image"],
            "prompt": r["prompt"],
            "reference": r["reference"],
        }
        for r in conn.execute(
            "SELECT s.sample_id, s.image, s.prompt, s.reference FROM samples s "
            f"WHERE NOT EXISTS ({where}) ORDER BY s.sample_id",
            params,
        )
    ]


def score_provenance(conn: sqlite3.Connection) -> dict[str, dict[str, str | None]]:
    """One origin per candidate. Older ledgers carry no score attribution."""
    sources = {}
    for row in conn.execute("SELECT DISTINCT candidate, origin, source FROM scores"):
        name = row["candidate"]
        if name in sources:
            raise ValueError(
                f"{name!r} has conflicting score sources. Use a separate candidate name "
                "for each scoring procedure."
            )
        sources[name] = {"origin": row["origin"], "source": row["source"]}
    return sources


def score_snapshots(conn: sqlite3.Connection) -> dict[str, str | None]:
    """The one snapshot that produced each candidate's stored scores.

    Mixed snapshots are refused rather than attributed to whichever row happened to be
    read first. The normal scoring path replaces every stale row before derivation, so a
    mixture means the ledger is incomplete or was written outside that path.
    """
    grouped: dict[str, set[str | None]] = {}
    for row in conn.execute("SELECT candidate, model_snapshot FROM scores"):
        grouped.setdefault(row["candidate"], set()).add(row["model_snapshot"])

    snapshots: dict[str, str | None] = {}
    for candidate, values in grouped.items():
        if len(values) != 1:
            rendered = ", ".join(sorted(value or "unknown" for value in values))
            raise ValueError(
                f"{candidate} has scores from multiple model snapshots: {rendered}. "
                "Re-run scoring before deriving a threshold."
            )
        snapshots[candidate] = next(iter(values))
    return snapshots


def failure_tags_used(conn: sqlite3.Connection) -> list[str]:
    """Every failure tag this project's rejections already carry, alphabetically.

    A corpus imported with its own vocabulary should offer that vocabulary rather than
    ours: the tags belong to whoever is doing the judging.
    """
    return [
        r["failure_tag"]
        for r in conn.execute(
            "SELECT DISTINCT failure_tag FROM labels "
            "WHERE failure_tag IS NOT NULL AND failure_tag != '' ORDER BY failure_tag"
        )
    ]


def rows_for_split(conn: sqlite3.Connection, split: str) -> list[dict[str, Any]]:
    """Labelled samples in one split, shaped for `core.derivation`.

    Scores are stored long (one row per sample/candidate) and widened here into the
    `{candidate}_score` keys derivation reads. The widening lives at this boundary
    deliberately: the store stays plugin-shaped, so a new candidate needs no migration.

    Unlabelled samples are excluded — there is nothing to compare a score against.
    """
    labels = latest_labels(conn)
    scores: dict[str, dict[str, float]] = {}
    for r in conn.execute("SELECT sample_id, candidate, value FROM scores"):
        scores.setdefault(r["sample_id"], {})[r["candidate"]] = r["value"]

    rows = []
    for s in conn.execute(
        "SELECT * FROM samples WHERE split = ? ORDER BY sample_id", (split,)
    ):
        label = labels.get(s["sample_id"])
        if label is None or label["verdict"] is None:
            continue
        row: dict[str, Any] = {
            "sample_id": s["sample_id"],
            "prompt": s["prompt"],
            "image": s["image"],
            "reference": s["reference"],
            "metadata": _metadata(s),
            # derivation compares against uppercase ACCEPT / REJECT; the ledger stores
            # lowercase. One translation, at one boundary.
            "verdict": label["verdict"].upper(),
            "failure_tag": label["failure_tag"],
            "note": label["note"],
        }
        for candidate, value in scores.get(s["sample_id"], {}).items():
            row[f"{candidate}_score"] = value
        rows.append(row)
    return rows


def counts(conn: sqlite3.Connection) -> dict[str, Any]:
    """Headline numbers for the project chip and the report header.

    Two fields describe how much the labels can be trusted, and they answer different
    questions — collapsing them into one is what made `import` dishonest:

    - `label_provenance` — 'studio', 'imported', 'mixed', or None. Whether *this tool*
      collected the verdicts at all.
    - `all_labels_blind` — whether any verdict **this tool collected** was given with a
      score already in the ledger. Imported rows are excluded from it rather than counted
      as False: we do not know how they were collected, and "unknown" reported as "a score
      was visible" would put a red *"these numbers cannot be trusted"* banner over a
      perfectly sound third-party corpus. Unknown is its own answer, and it is
      `label_provenance` that says so.
    """
    total = conn.execute("SELECT COUNT(*) AS n FROM samples").fetchone()["n"]
    labels = latest_labels(conn)
    labelled = sum(1 for row in labels.values() if row["verdict"] is not None)
    by_split = {
        r["split"]: r["n"]
        for r in conn.execute("SELECT split, COUNT(*) AS n FROM samples GROUP BY split")
    }
    verdicts: dict[str, int] = {}
    for row in labels.values():
        if row["verdict"]:
            verdicts[row["verdict"]] = verdicts.get(row["verdict"], 0) + 1

    sources = {row["provenance"] for row in labels.values()}
    provenance = sources.pop() if len(sources) == 1 else ("mixed" if sources else None)
    collected_here = [r for r in labels.values() if r["provenance"] == STUDIO]
    return {
        "samples": total,
        "labelled": labelled,
        "splits": by_split,
        "verdicts": verdicts,
        "label_provenance": provenance,
        "all_labels_blind": all(r["scores_were_blind"] for r in collected_here),
    }


# --- runs -----------------------------------------------------------------------

def find_run(conn: sqlite3.Connection, inputs_hash: str) -> sqlite3.Row | None:
    """A succeeded run over identical inputs — the cached-run guard's lookup.

    The pipeline is deterministic, so a matching run would reproduce its result exactly.
    Returning it instead of recomputing is not only a speed-up: re-running is only ever
    motivated by something having changed, which is precisely when re-reading held-out
    data starts to fit to it.
    """
    return conn.execute(
        "SELECT * FROM runs WHERE inputs_hash = ? AND status = 'succeeded' "
        "ORDER BY started_at DESC LIMIT 1",
        (inputs_hash,),
    ).fetchone()


def start_run(
    conn: sqlite3.Connection, run_id: str, kind: str, inputs_hash: str,
    candidates: list[str], total: int,
) -> None:
    conn.execute(
        "INSERT INTO runs (run_id, kind, status, inputs_hash, candidates, metrics, "
        "progress_done, progress_total, started_at) VALUES (?, ?, 'running', ?, ?, '{}', 0, ?, ?)",
        (run_id, kind, inputs_hash, json.dumps(candidates), total, _now()),
    )


def finish_run(conn: sqlite3.Connection, run_id: str, metrics: dict[str, Any]) -> None:
    conn.execute(
        "UPDATE runs SET status = 'succeeded', metrics = ?, finished_at = ?, "
        "progress_done = progress_total WHERE run_id = ?",
        (json.dumps(metrics), _now(), run_id),
    )


def fail_run(conn: sqlite3.Connection, run_id: str, error: str) -> None:
    conn.execute(
        "UPDATE runs SET status = 'failed', error = ?, finished_at = ? WHERE run_id = ?",
        (error, _now(), run_id),
    )


def record_holdout_query(
    conn: sqlite3.Connection, run_id: str, inputs_hash: str,
    n_candidates: int, n_heldout: int,
) -> None:
    """Record the successful held-out evaluation that locks this project.

    An identical rerun is served from the run cache and records nothing. Once this row
    exists, the bake-off refuses every different input hash: new evidence needs a new
    project with fresh held-out samples.
    """
    conn.execute(
        "INSERT INTO holdout_queries (run_id, inputs_hash, n_candidates, n_heldout, "
        "queried_at) VALUES (?, ?, ?, ?, ?)",
        (run_id, inputs_hash, n_candidates, n_heldout, _now()),
    )


def all_samples(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Every sample with its latest label and every score, labelled or not.

    Unlike `rows_for_split` this keeps the unlabelled ones. Browsing a corpus is a
    different job from fitting a threshold on it, and a sample nobody has judged is a fact
    worth showing rather than a row to drop.
    """
    labels = latest_labels(conn)
    scores: dict[str, dict[str, float]] = {}
    for r in conn.execute("SELECT sample_id, candidate, value FROM scores"):
        scores.setdefault(r["sample_id"], {})[r["candidate"]] = r["value"]

    out = []
    for s in conn.execute("SELECT * FROM samples ORDER BY split, sample_id"):
        label = labels.get(s["sample_id"])
        out.append({
            "sample_id": s["sample_id"],
            "split": s["split"],
            "image": s["image"],
            "reference": s["reference"],
            "metadata": _metadata(s),
            "prompt": s["prompt"],
            # None, not "unlabelled": a missing verdict is an absence, and inventing a
            # third category would let it be counted alongside the real two.
            "verdict": (label["verdict"].upper() if label and label["verdict"] else None),
            "failure_tag": label["failure_tag"] if label else None,
            "note": label["note"] if label else None,
            "scores": scores.get(s["sample_id"], {}),
        })
    return out


def failure_summary(conn: sqlite3.Connection) -> dict[str, Any]:
    """What the rejections say the dataset is missing.

    Aggregated over the *latest* label per sample, so a verdict that was changed counts
    once, under whatever the human last decided.
    """
    labels = latest_labels(conn)
    rejected = [r for r in labels.values() if r["verdict"] == "reject"]

    tags: dict[str, dict[str, Any]] = {}
    untagged = 0
    for row in rejected:
        tag = row["failure_tag"]
        if not tag:
            untagged += 1
            continue
        entry = tags.setdefault(tag, {"tag": tag, "count": 0, "notes": []})
        entry["count"] += 1
        if row["note"]:
            entry["notes"].append({"sample_id": row["sample_id"], "note": row["note"]})

    total = len(rejected)
    ranked = sorted(tags.values(), key=lambda t: (-t["count"], t["tag"]))
    for entry in ranked:
        entry["share"] = entry["count"] / total if total else None

    return {
        "labelled": sum(1 for r in labels.values() if r["verdict"]),
        "rejected": total,
        "accepted": sum(1 for r in labels.values() if r["verdict"] == "accept"),
        "untagged": untagged,
        "tags": ranked,
    }


def latest_run(conn: sqlite3.Connection, kind: str = "bake-off") -> sqlite3.Row | None:
    """The most recent succeeded run of this kind.

    This is what the Studio reads. It deliberately **returns a stored result and never
    computes one**: opening the report in a browser, or refreshing it, must not be capable
    of re-reading the held-out split. Running a bake-off is an explicit act, not a
    side effect of looking.
    """
    return conn.execute(
        "SELECT * FROM runs WHERE kind = ? AND status = 'succeeded' "
        "ORDER BY started_at DESC LIMIT 1",
        (kind,),
    ).fetchone()


def image_path_for(conn: sqlite3.Connection, sample_id: str) -> str | None:
    row = conn.execute(
        "SELECT image FROM samples WHERE sample_id = ?", (sample_id,)
    ).fetchone()
    return row["image"] if row else None


def reference_path_for(conn: sqlite3.Connection, sample_id: str) -> str | None:
    """The img2img origin image for a sample, or None when the corpus recorded none.

    Empty string and NULL both read back as None: a corpus with no reference column and
    one that left this row blank are the same absence, and the server serves neither.
    """
    row = conn.execute(
        "SELECT reference FROM samples WHERE sample_id = ?", (sample_id,)
    ).fetchone()
    return (row["reference"] or None) if row else None


def holdout_queries(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    """Every held-out evaluation, oldest first; new projects enforce at most one."""
    return list(conn.execute("SELECT * FROM holdout_queries ORDER BY id"))
