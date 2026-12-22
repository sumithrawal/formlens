import os
from collections.abc import Iterator

import psycopg
from psycopg.rows import dict_row


def database_url() -> str:
    return os.getenv("DATABASE_URL", "postgresql://formlens:formlens@localhost:5432/formlens")


def get_conn() -> Iterator[psycopg.Connection]:
    """One connection per request. Commits on success, rolls back on error."""
    with psycopg.connect(database_url(), row_factory=dict_row) as conn:
        yield conn
