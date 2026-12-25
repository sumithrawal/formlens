"""Apply new SQL migrations in order.

    python -m scripts.migrate            # uses DATABASE_URL (same default as the app)

Each file in db/migrations/ (NNN_name.sql) runs once, inside its own transaction, and is
recorded in schema_migrations with a checksum. If an already-applied file is edited later,
the runner stops: write a new migration instead of changing history.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import psycopg

MIGRATIONS_DIR = Path(__file__).resolve().parent.parent / "db" / "migrations"
DEFAULT_URL = "postgresql://formlens:formlens@localhost:5432/formlens"

_BOOKKEEPING = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    filename    text        PRIMARY KEY,
    checksum    text        NOT NULL,
    applied_at  timestamptz NOT NULL DEFAULT now()
)"""


def apply_migrations(conn: psycopg.Connection, folder: Path = MIGRATIONS_DIR) -> list[str]:
    """Apply every not-yet-applied .sql file in name order. Returns the names applied.

    conn must be in autocommit mode, so each conn.transaction() is a real BEGIN/COMMIT.
    """
    if not conn.autocommit:
        raise ValueError("open the connection with autocommit=True")
    conn.execute(_BOOKKEEPING)
    applied = dict(conn.execute("SELECT filename, checksum FROM schema_migrations").fetchall())

    done = []
    for path in sorted(folder.glob("*.sql")):
        sql = path.read_text()
        checksum = hashlib.sha256(sql.encode()).hexdigest()
        if path.name in applied:
            if applied[path.name] != checksum:
                raise RuntimeError(f"{path.name} was changed after it was applied; "
                                   "add a new migration instead")
            continue
        with conn.transaction():  # the file and its bookkeeping row commit together, or not at all
            conn.execute(sql)
            conn.execute(
                "INSERT INTO schema_migrations (filename, checksum) VALUES (%s, %s)",
                (path.name, checksum),
            )
        done.append(path.name)
    return done


def main() -> None:
    url = os.getenv("DATABASE_URL", DEFAULT_URL)
    with psycopg.connect(url, autocommit=True) as conn:
        done = apply_migrations(conn)
    print("Applied: " + ", ".join(done) if done else "Up to date: nothing to apply.")


if __name__ == "__main__":
    main()
