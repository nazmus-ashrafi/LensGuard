"""The ledger's schema, as an ordered list of migrations.

Adding a migration: append a new `(version, statements)` pair. **Never edit an existing
one** — someone's database has already applied it, and rewriting history here means their
file and this list disagree about what happened.

Two shapes worth understanding before adding tables.

**Scores are long, not wide.** `scores(sample_id, candidate, value)` — one row per pair —
rather than a column per metric. The demo app used `clip_score` / `dino_score` columns,
which is exactly why adding SigLIP to it would have required a schema change. Candidates
are a plugin layer; the store must not need migrating every time someone writes one.

**Labels are append-only, latest wins.** A relabel appends; it does not update. An undo
appends a row with `verdict = NULL`, which reads back as "no verdict" while leaving the
history intact. Nothing a human decided is ever destroyed, which matters because those
decisions are the most expensive thing in the product and cannot be regenerated.
"""

from __future__ import annotations

# (version, [statements]). Applied in order, each inside its own transaction.
MIGRATIONS: list[tuple[int, list[str]]] = [
    (
        1,
        [
            # One project per database file, so the row is pinned to id = 1. A CHECK
            # constraint is cheaper than remembering the convention.
            """
            CREATE TABLE project (
                id          INTEGER PRIMARY KEY CHECK (id = 1),
                name        TEXT NOT NULL,
                created_at  TEXT NOT NULL
            )
            """,
            # `split` is written once, at import, and never recomputed. A split that can
            # be recomputed is a split that can be re-computed until the answer improves.
            """
            CREATE TABLE samples (
                sample_id   TEXT PRIMARY KEY,
                split       TEXT NOT NULL CHECK (split IN ('calibration', 'heldout')),
                image       TEXT NOT NULL,
                prompt      TEXT,
                reference   TEXT,
                created_at  TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE scores (
                sample_id   TEXT NOT NULL REFERENCES samples(sample_id),
                candidate   TEXT NOT NULL,
                value       REAL NOT NULL,
                scored_at   TEXT NOT NULL,
                PRIMARY KEY (sample_id, candidate)
            )
            """,
            # `scores_were_blind` records whether any score existed in the ledger for this
            # sample when the human decided. It is the auditable form of the product's central
            # claim, which is why it is a stored fact and not an assertion in a docstring.
            # Scores supplied in a file exist outside the ledger, and the report says so.
            """
            CREATE TABLE labels (
                label_id           INTEGER PRIMARY KEY AUTOINCREMENT,
                sample_id          TEXT NOT NULL REFERENCES samples(sample_id),
                verdict            TEXT CHECK (verdict IN ('accept', 'reject') OR verdict IS NULL),
                failure_tag        TEXT,
                note               TEXT,
                scores_were_blind  INTEGER NOT NULL,
                created_at         TEXT NOT NULL
            )
            """,
            "CREATE INDEX idx_labels_sample ON labels(sample_id, label_id)",
            # `inputs_hash` is the cached-run guard's identity: a digest of everything
            # that could change the answer. A run whose hash matches a succeeded run
            # returns that result rather than re-reading held-out data.
            # `metrics` is deliberately schemaless — new statistics land without a migration.
            """
            CREATE TABLE runs (
                run_id           TEXT PRIMARY KEY,
                kind             TEXT NOT NULL,
                status           TEXT NOT NULL,
                inputs_hash      TEXT NOT NULL,
                candidates       TEXT NOT NULL,
                metrics          TEXT NOT NULL,
                progress_done    INTEGER NOT NULL DEFAULT 0,
                progress_total   INTEGER NOT NULL DEFAULT 0,
                started_at       TEXT NOT NULL,
                finished_at      TEXT,
                error            TEXT
            )
            """,
            "CREATE INDEX idx_runs_hash ON runs(inputs_hash, status)",
            # The held-out lock and its audit record. New projects write one row after the
            # first successful evaluation; the bake-off then returns only that exact cached
            # run and refuses changed evidence. Older ledgers may retain several rows from
            # before the lock became enforcing.
            """
            CREATE TABLE holdout_queries (
                id             INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id         TEXT NOT NULL REFERENCES runs(run_id),
                inputs_hash    TEXT NOT NULL,
                n_candidates   INTEGER NOT NULL,
                n_heldout      INTEGER NOT NULL,
                queried_at     TEXT NOT NULL
            )
            """,
        ],
    ),
    (
        2,
        [
            # Schemaless per-sample provenance: a JSON blob of whatever extra facts a corpus
            # carried about an image — the generation model, seed, source, a raw pre-binarised
            # rating. Deliberately not columns: like `runs.metrics`, new provenance lands
            # without a migration, and it is display-only, so it never enters `inputs_hash`.
            "ALTER TABLE samples ADD COLUMN metadata TEXT",
        ],
    ),
    (
        3,
        [
            # Where a verdict came from: 'studio' (a human labelled it here, blind, and
            # `scores_were_blind` is a fact we checked) or 'imported' (it arrived in a CSV,
            # and we know nothing about the conditions it was given under).
            #
            # Without this column the two are indistinguishable, and `import` had to pick a
            # value for `scores_were_blind` — it picked True, asserting a blindness it cannot
            # verify. That is the claim the whole product rests on, so guessing it is worse
            # than admitting the gap.
            "ALTER TABLE labels ADD COLUMN provenance TEXT",
            # Every row already in a ledger was written by `import`, directly or carried
            # forward by the note endpoint — that was the only writer before this migration.
            "UPDATE labels SET provenance = 'imported'",
        ],
    ),
    (
        4,
        [
            # What a sample was grouped by when the split was frozen. Images sharing a
            # group must land on the same side, or the threshold is fitted on prompts it
            # is later validated against and Youden's J inflates with nothing crashing.
            "ALTER TABLE samples ADD COLUMN group_key TEXT",
            # The freeze, recorded so it can be stated and checked rather than trusted.
            #
            # `groups` is here because it is the **effective sample size**: 150 images
            # across 47 prompts is much closer to n=47 than n=150 for a confidence
            # interval. The interval maths deliberately still uses the image count
            # (cluster-robust intervals are v2), so this number is what lets the report
            # say so out loud instead of quietly overstating its own precision.
            """
            CREATE TABLE split_freeze (
                id                INTEGER PRIMARY KEY CHECK (id = 1),
                group_by          TEXT,
                seed              INTEGER NOT NULL,
                heldout_fraction  REAL NOT NULL,
                groups            INTEGER NOT NULL,
                units             INTEGER NOT NULL,
                frozen_at         TEXT NOT NULL
            )
            """,
        ],
    ),
    (
        5,
        [
            # What `prepare` actually fetched weights for.
            #
            # Without it, `bake-off` cannot tell a candidate that was prepared from one the
            # user added to lensguard.yaml afterwards — and the second kind downloads
            # weights mid-run, inside the window `prepare` exists to protect. Recorded
            # rather than probed because checking the model cache means importing
            # huggingface_hub, which is on the retired list.
            """
            CREATE TABLE prepared (
                candidate    TEXT PRIMARY KEY,
                model_id     TEXT NOT NULL,
                prepared_at  TEXT NOT NULL
            )
            """,
        ],
    ),
    (
        6,
        [
            # A score without the checkpoint that produced it is not safely reusable.
            # Existing rows become NULL deliberately: their model revision is unknown, so
            # a future built-in scoring pass recomputes them instead of guessing.
            "ALTER TABLE scores ADD COLUMN model_snapshot TEXT",
            # This table always stored what prepare fetched; now the value includes the
            # immutable revision, so name it after the fact it actually carries.
            "ALTER TABLE prepared RENAME COLUMN model_id TO model_snapshot",
        ],
    ),
    (
        7,
        [
            "ALTER TABLE scores ADD COLUMN origin TEXT NOT NULL DEFAULT 'unknown' "
            "CHECK (origin IN ('unknown', 'imported', 'lensguard'))",
            "ALTER TABLE scores ADD COLUMN source TEXT "
            "CHECK (source IS NULL OR (origin = 'imported' AND length(trim(source)) > 0))",
        ],
    ),
    (8, ["ALTER TABLE labels DROP COLUMN note"]),
    (9, ["ALTER TABLE labels DROP COLUMN failure_tag"]),
    (10, ["ALTER TABLE project ADD COLUMN input_manifest TEXT"]),
    (
        11,
        [
            # 'supplied': scores read from a file the project declares, frozen at `prepare`
            # before any verdict and read at `bake-off`. Such a score always names its file.
            # SQLite cannot alter a CHECK constraint, so the table is rebuilt and every row
            # copied unchanged. Nothing references `scores`, so the drop breaks no key.
            """
            CREATE TABLE scores_rebuilt (
                sample_id       TEXT NOT NULL REFERENCES samples(sample_id),
                candidate       TEXT NOT NULL,
                value           REAL NOT NULL,
                scored_at       TEXT NOT NULL,
                model_snapshot  TEXT,
                origin          TEXT NOT NULL DEFAULT 'unknown'
                    CHECK (origin IN ('unknown', 'imported', 'lensguard', 'supplied')),
                source          TEXT
                    CHECK (source IS NULL
                           OR (origin IN ('imported', 'supplied') AND length(trim(source)) > 0)),
                CHECK (origin != 'supplied' OR source IS NOT NULL),
                PRIMARY KEY (sample_id, candidate)
            )
            """,
            "INSERT INTO scores_rebuilt "
            "(sample_id, candidate, value, scored_at, model_snapshot, origin, source) "
            "SELECT sample_id, candidate, value, scored_at, model_snapshot, origin, source "
            "FROM scores",
            "DROP TABLE scores",
            "ALTER TABLE scores_rebuilt RENAME TO scores",
        ],
    ),
    (
        12,
        [
            # An image's place in the labelling queue: a random order, drawn once at `prepare`.
            # NULL where none was drawn (a project prepared earlier, or imported verdicts), and
            # that queue stays in sample_id order.
            "ALTER TABLE samples ADD COLUMN label_position INTEGER",
        ],
    ),
]

LATEST_VERSION = MIGRATIONS[-1][0]
