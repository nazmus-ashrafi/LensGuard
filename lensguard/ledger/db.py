"""Open a project's ledger, migrating it forward if it was written by an older version.

One SQLite file per project directory. It holds the user's labels — roughly twenty-five
minutes of unpaid human effort that **cannot be regenerated**, because blind labelling
cannot be repeated by someone who has already seen the images. That makes this file more
precious than the frozen `lensguard.json`, which is always re-derivable from it, and it is
why migrations exist from the first commit rather than being added when they hurt.

Version is tracked in SQLite's own `PRAGMA user_version`, which exists for exactly this.
No ORM and no migration framework: the schema is seven flat tables, and a user may hold
several project files written by different releases, which a version stamp handles as well
as anything heavier would. See docs/oss/open-questions.md for the full reasoning.

    from lensguard.ledger import db
    with db.open_ledger(Path("lensguard.db")) as conn:
        ...
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from lensguard.ledger.schema import LATEST_VERSION, MIGRATIONS

DB_FILENAME = "lensguard.db"


def user_version(conn: sqlite3.Connection) -> int:
    return int(conn.execute("PRAGMA user_version").fetchone()[0])


def migrate(conn: sqlite3.Connection) -> list[int]:
    """Apply every migration newer than the file's version. Returns those applied.

    Each migration runs inside an explicit transaction, so a failure leaves the file
    exactly as it was rather than half-migrated. SQLite's DDL is transactional, which is
    what makes that guarantee real — the version stamp is bumped in the same transaction
    as the statements it describes, so the two can never disagree.

    BEGIN is issued explicitly rather than relying on `with conn:`. Python's sqlite3 does
    not open a transaction implicitly before DDL under its default isolation handling, so
    the context manager alone would leave these statements outside any transaction.
    """
    applied = []
    for version, statements in MIGRATIONS:
        if version <= user_version(conn):
            continue
        conn.execute("BEGIN")
        try:
            for statement in statements:
                conn.execute(statement)
            # Not parameterisable — PRAGMA takes no placeholders. `version` is an int
            # from our own list, never user input.
            conn.execute(f"PRAGMA user_version = {version}")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        conn.execute("COMMIT")
        applied.append(version)
    return applied


def connect(path: Path) -> sqlite3.Connection:
    """Open (creating if absent) and bring the schema up to date."""
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    # Off by default in SQLite, and we rely on the REFERENCES clauses in the schema to
    # keep scores and labels attached to a real sample.
    conn.execute("PRAGMA foreign_keys = ON")
    migrate(conn)
    return conn


@contextmanager
def open_ledger(path: Path) -> Iterator[sqlite3.Connection]:
    conn = connect(path)
    try:
        yield conn
    finally:
        conn.close()


def is_current(conn: sqlite3.Connection) -> bool:
    return user_version(conn) == LATEST_VERSION
