"""The migration runner — the thing standing between a release and someone's labels.

The ledger holds verdicts that took ~25 minutes of unpaid human effort and cannot be
regenerated. A migration that half-applies, or that bumps the version stamp without
running its statements, corrupts the one artifact in this product that has no backup.

So the rollback behaviour is not assumed here; it is provoked with a deliberately broken
migration and asserted. A guard nobody has watched fail is a guess.
"""

from __future__ import annotations

import sqlite3

import pytest

from lensguard.ledger import db, store
from lensguard.ledger.schema import LATEST_VERSION


@pytest.fixture
def ledger(tmp_path):
    with db.open_ledger(tmp_path / "lensguard.db") as conn:
        yield conn


class TestAFreshLedger:
    def test_is_stamped_at_the_latest_version(self, ledger):
        assert db.user_version(ledger) == LATEST_VERSION
        assert db.is_current(ledger)

    def test_has_every_table(self, ledger):
        names = {
            r["name"]
            for r in ledger.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        assert {
            "project", "samples", "scores", "labels", "runs", "holdout_queries"
        } <= names

    def test_creates_missing_parent_directories(self, tmp_path):
        # `lensguard prepare` writes into a project subdirectory that may not exist yet.
        with db.open_ledger(tmp_path / "nested" / "deeper" / "lensguard.db") as conn:
            assert db.is_current(conn)


class TestMigrationIsSafeToRepeat:
    def test_a_second_run_applies_nothing(self, ledger):
        assert db.migrate(ledger) == []

    def test_reopening_an_existing_ledger_preserves_data(self, tmp_path):
        path = tmp_path / "lensguard.db"
        with db.open_ledger(path) as conn:
            conn.execute(
                "INSERT INTO samples (sample_id, split, image, prompt, created_at) "
                "VALUES ('s1','calibration','a.png','p','2026-01-01')"
            )
            conn.commit()
        with db.open_ledger(path) as conn:
            assert conn.execute("SELECT COUNT(*) c FROM samples").fetchone()["c"] == 1


class TestAFailedMigrationLeavesNothingBehind:
    """Provoked, not assumed — this is the behaviour the user's labels depend on."""

    def test_a_broken_statement_rolls_back_the_whole_step(self, tmp_path, monkeypatch):
        good = "CREATE TABLE should_not_survive (x INTEGER)"
        broken = "CREATE TABLE oops (this is not valid sql"
        monkeypatch.setattr(db, "MIGRATIONS", [(1, [good, broken])])

        conn = sqlite3.connect(tmp_path / "lensguard.db")
        with pytest.raises(sqlite3.OperationalError):
            db.migrate(conn)

        tables = {
            r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        assert "should_not_survive" not in tables, (
            "the first statement committed even though a later one failed — a partially "
            "migrated ledger is exactly what must never happen"
        )
        assert db.user_version(conn) == 0, (
            "the version stamp advanced past a migration that did not apply; the file now "
            "lies about its own shape"
        )
        conn.close()

    def test_a_later_migration_failing_keeps_the_earlier_one(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            db,
            "MIGRATIONS",
            [(1, ["CREATE TABLE kept (x INTEGER)"]), (2, ["NOT VALID SQL"])],
        )
        conn = sqlite3.connect(tmp_path / "lensguard.db")
        with pytest.raises(sqlite3.OperationalError):
            db.migrate(conn)

        tables = {
            r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        assert "kept" in tables, "a completed migration must not be undone by a later failure"
        assert db.user_version(conn) == 1
        conn.close()


class TestUpgradingAnExistingLedger:
    """A v1 ledger — someone's labels — must gain new columns without losing a row."""

    def test_metadata_column_is_added_and_old_rows_survive(self, tmp_path, monkeypatch):
        path = tmp_path / "lensguard.db"
        # Build a ledger stamped at v1 only (before the metadata column existed).
        v1 = next(m for m in db.MIGRATIONS if m[0] == 1)
        monkeypatch.setattr(db, "MIGRATIONS", [v1])
        with db.open_ledger(path) as conn:
            conn.execute(
                "INSERT INTO samples VALUES ('s1','calibration','a.png','p',NULL,'2026-01-01')"
            )
            conn.commit()
            assert db.user_version(conn) == 1
            assert "metadata" not in {r[1] for r in conn.execute("PRAGMA table_info(samples)")}

        # Now open with the full migration list — the upgrade must run in place.
        monkeypatch.undo()
        with db.open_ledger(path) as conn:
            assert db.user_version(conn) == LATEST_VERSION
            cols = {r[1] for r in conn.execute("PRAGMA table_info(samples)")}
            assert "metadata" in cols
            row = conn.execute("SELECT * FROM samples WHERE sample_id = 's1'").fetchone()
            assert row is not None, "the pre-existing label row must survive the upgrade"
            assert row["metadata"] is None, "an upgraded row has no provenance until re-imported"

    def test_existing_labels_are_backfilled_as_imported(self, tmp_path, monkeypatch):
        """A v2 ledger's verdicts came from `import` — the only writer that existed then.

        Leaving them NULL would read as "provenance unknown" for rows whose provenance we
        do in fact know, and the report would go quiet about exactly the thing this
        migration exists to say out loud.
        """
        path = tmp_path / "lensguard.db"
        older = [m for m in db.MIGRATIONS if m[0] <= 2]
        monkeypatch.setattr(db, "MIGRATIONS", older)
        with db.open_ledger(path) as conn:
            conn.execute(
                "INSERT INTO samples VALUES "
                "('s1','calibration','a.png','p',NULL,'2026-01-01',NULL)"
            )
            conn.execute(
                "INSERT INTO labels (sample_id, verdict, scores_were_blind, created_at) "
                "VALUES ('s1', 'accept', 1, '2026-01-01')"
            )
            conn.commit()
            assert db.user_version(conn) == 2

        monkeypatch.undo()
        with db.open_ledger(path) as conn:
            assert db.user_version(conn) == LATEST_VERSION
            row = conn.execute("SELECT * FROM labels WHERE sample_id = 's1'").fetchone()
            assert row is not None, "an upgrade must never cost a human verdict"
            assert row["verdict"] == "accept"
            assert row["provenance"] == "imported"

    def test_existing_scores_survive_and_become_explicitly_unpinned(
        self, tmp_path, monkeypatch
    ):
        path = tmp_path / "lensguard.db"
        older = [m for m in db.MIGRATIONS if m[0] <= 5]
        monkeypatch.setattr(db, "MIGRATIONS", older)
        with db.open_ledger(path) as conn:
            conn.execute(
                "INSERT INTO samples "
                "(sample_id, split, image, prompt, reference, created_at) "
                "VALUES ('s1','calibration','a.png','p',NULL,'2026-01-01')"
            )
            conn.execute(
                "INSERT INTO scores (sample_id, candidate, value, scored_at) "
                "VALUES ('s1','clip',0.5,'2026-01-01')"
            )
            conn.execute(
                "INSERT INTO prepared (candidate, model_id, prepared_at) "
                "VALUES ('clip','openai/clip-vit-base-patch32','2026-01-01')"
            )
            conn.commit()

        monkeypatch.undo()
        with db.open_ledger(path) as conn:
            score = conn.execute("SELECT * FROM scores").fetchone()
            assert score["value"] == 0.5
            assert score["model_snapshot"] is None
            assert score["origin"] == "unknown"
            assert score["source"] is None
            prepared = conn.execute("SELECT * FROM prepared").fetchone()
            assert prepared["model_snapshot"] == "openai/clip-vit-base-patch32"
            assert "model_id" not in {
                row[1] for row in conn.execute("PRAGMA table_info(prepared)")
            }


def test_each_annotation_migration_preserves_the_rest_of_label_history(tmp_path, monkeypatch):
    path = tmp_path / "lensguard.db"
    with monkeypatch.context() as old:
        old.setattr(db, "MIGRATIONS", [m for m in db.MIGRATIONS if m[0] <= 7])
        with db.open_ledger(path) as conn:
            conn.execute(
                "INSERT INTO samples (sample_id, split, image, created_at) "
                "VALUES ('s', 'heldout', 'a.png', '2026-01-01')"
            )
            conn.execute(
                "INSERT INTO labels (sample_id, verdict, failure_tag, note, scores_were_blind, "
                "provenance, created_at) VALUES "
                "('s', 'reject', 'BLUR', 'Soft edges', 1, 'studio', '2026-01-01'), "
                "('s', NULL, NULL, NULL, 1, 'studio', '2026-01-02')"
            )
            conn.commit()
            before = [dict(r) for r in conn.execute("SELECT * FROM labels ORDER BY label_id")]

    for version, column in [(8, "note"), (9, "failure_tag")]:
        with monkeypatch.context() as step:
            step.setattr(db, "MIGRATIONS", [m for m in db.MIGRATIONS if m[0] <= version])
            with db.open_ledger(path) as conn:
                assert db.user_version(conn) == version
                for row in before:
                    del row[column]
                rows = conn.execute("SELECT * FROM labels ORDER BY label_id")
                assert [dict(r) for r in rows] == before


def test_existing_projects_upgrade_without_inventing_input_hashes(tmp_path, monkeypatch):
    path = tmp_path / db.DB_FILENAME
    with monkeypatch.context() as old:
        old.setattr(db, "MIGRATIONS", [m for m in db.MIGRATIONS if m[0] <= 9])
        with db.open_ledger(path) as conn:
            conn.execute("INSERT INTO project VALUES (1, 'sample', '2026-01-01')")
            conn.commit()
    with db.open_ledger(path) as conn:
        row = conn.execute("SELECT name, input_manifest FROM project").fetchone()
        assert tuple(row) == ("sample", None)


def test_the_scores_table_is_rebuilt_to_admit_supplied_scores(tmp_path, monkeypatch):
    """SQLite cannot alter a CHECK constraint, so migration 11 copies every row to a new table."""
    path = tmp_path / db.DB_FILENAME
    columns = "sample_id, candidate, value, scored_at, model_snapshot, origin, source"
    rows = [
        ("s1", "clip", 0.5, "2026-01-01", "openai/clip@abc", "lensguard", None),
        ("s1", "x", 0.25, "2026-01-02", "v1", "imported", "Lab A"),
        ("s2", "old", 0.75, "2026-01-03", None, "unknown", None),
    ]
    with monkeypatch.context() as old:
        old.setattr(db, "MIGRATIONS", [m for m in db.MIGRATIONS if m[0] <= 10])
        with db.open_ledger(path) as conn:
            for sid in ("s1", "s2"):
                conn.execute(
                    "INSERT INTO samples (sample_id, split, image, created_at) "
                    "VALUES (?, 'calibration', 'a.png', '2026-01-01')", (sid,),
                )
            conn.executemany(f"INSERT INTO scores ({columns}) VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
            conn.commit()

    insert = f"INSERT INTO scores ({columns}) VALUES (?, ?, 1.0, 'now', NULL, ?, ?)"
    with db.open_ledger(path) as conn:
        assert db.user_version(conn) == LATEST_VERSION
        stored = conn.execute(f"SELECT {columns} FROM scores ORDER BY sample_id, candidate")
        assert [tuple(row) for row in stored] == rows
        conn.execute(insert, ("s2", "mymetric", "supplied", "scores/m.csv"))
        for origin, source in [("supplied", None), ("supplied", " "), ("lensguard", "m.csv"),
                               ("computed", None)]:
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(insert, ("s2", "other", origin, source))
        with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
            conn.execute(insert, ("missing", "other", "lensguard", None))
        with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
            conn.execute(insert, ("s1", "clip", "lensguard", None))


class TestTheSchemaEnforcesWhatItClaims:
    def test_split_is_constrained(self, ledger):
        with pytest.raises(sqlite3.IntegrityError):
            ledger.execute(
                "INSERT INTO samples (sample_id, split, image, created_at) "
                "VALUES ('s','trainingish','a.png','2026-01-01')"
            )

    def test_verdict_is_constrained_but_allows_null_for_an_undo(self, ledger):
        ledger.execute(
            "INSERT INTO samples (sample_id, split, image, created_at) "
            "VALUES ('s','calibration','a.png','2026-01-01')"
        )
        # NULL is a real value here: it is how an undo reads back as "no verdict"
        # without destroying the history of what was decided.
        ledger.execute(
            "INSERT INTO labels (sample_id, verdict, scores_were_blind, created_at) "
            "VALUES ('s', NULL, 1, '2026-01-01')"
        )
        with pytest.raises(sqlite3.IntegrityError):
            ledger.execute(
                "INSERT INTO labels (sample_id, verdict, scores_were_blind, created_at) "
                "VALUES ('s', 'maybe', 1, '2026-01-01')"
            )

    def test_a_score_cannot_reference_a_missing_sample(self, ledger):
        with pytest.raises(sqlite3.IntegrityError):
            ledger.execute(
                "INSERT INTO scores (sample_id, candidate, value, scored_at) "
                "VALUES ('ghost','clip',0.5,'2026-01-01')"
            )

    def test_one_score_per_sample_per_candidate(self, ledger):
        ledger.execute(
            "INSERT INTO samples (sample_id, split, image, created_at) "
            "VALUES ('s','calibration','a.png','2026-01-01')"
        )
        ledger.execute(
            "INSERT INTO scores (sample_id, candidate, value, scored_at) "
            "VALUES ('s','clip',0.5,'2026-01-01')"
        )
        with pytest.raises(sqlite3.IntegrityError):
            ledger.execute(
                "INSERT INTO scores (sample_id, candidate, value, scored_at) "
                "VALUES ('s','clip',0.9,'2026-01-01')"
            )

    def test_the_project_table_holds_exactly_one_row(self, ledger):
        ledger.execute("INSERT INTO project (id, name, created_at) VALUES (1,'demo','2026-01-01')")
        with pytest.raises(sqlite3.IntegrityError):
            ledger.execute("INSERT INTO project (id, name, created_at) VALUES (2,'other','2026-01-01')")


def test_a_project_prepared_before_the_random_order_keeps_its_queue(tmp_path, monkeypatch):
    path = tmp_path / db.DB_FILENAME
    rows = "SELECT sample_id, split, image, created_at FROM samples ORDER BY rowid"
    with monkeypatch.context() as old:
        old.setattr(db, "MIGRATIONS", [m for m in db.MIGRATIONS if m[0] <= 11])
        with db.open_ledger(path) as conn:
            for sid in ("b", "a", "c"):
                conn.execute(
                    "INSERT INTO samples (sample_id, split, image, created_at) "
                    "VALUES (?, 'calibration', 'images/x.png', '2026-01-01')", (sid,),
                )
            conn.execute(
                "INSERT INTO labels (sample_id, verdict, scores_were_blind, provenance, created_at) "
                "VALUES ('a', 'accept', 1, 'studio', '2026-01-02')"
            )
            conn.commit()
            before = [tuple(row) for row in conn.execute(rows)]

    with db.open_ledger(path) as conn:
        assert db.user_version(conn) == LATEST_VERSION >= 12
        assert [tuple(row) for row in conn.execute(rows)] == before
        assert store.label_order(conn) is None
        assert [row["sample_id"] for row in store.label_page(conn, 0, 10)] == ["a", "b", "c"]
        assert store.next_label_index(conn) == 1
