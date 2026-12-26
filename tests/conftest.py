"""Shared fixtures. Database fixtures skip the test when Postgres isn't reachable."""
import uuid

import psycopg
import pytest
from psycopg import sql

from app.db import database_url
from scripts.migrate import MIGRATIONS_DIR, apply_migrations


def _db_up() -> bool:
    try:
        with psycopg.connect(database_url(), connect_timeout=2):
            return True
    except Exception:
        return False


def _throwaway_db():
    if not _db_up():
        pytest.skip("Postgres not reachable")
    name = f"formlens_test_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(database_url(), autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    url = psycopg.conninfo.make_conninfo(database_url(), dbname=name)
    with psycopg.connect(url, autocommit=True) as conn:
        assert apply_migrations(conn) == sorted(p.name for p in MIGRATIONS_DIR.glob("*.sql"))
    yield url
    with psycopg.connect(database_url(), autocommit=True) as admin:
        admin.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(name)))


@pytest.fixture(scope="module")
def test_db_url():
    """A throwaway database with every migration applied; dropped afterwards."""
    yield from _throwaway_db()


@pytest.fixture
def fresh_db_url():
    """Like test_db_url but one per test: for code that commits (the matcher), so tests can't see each other."""
    yield from _throwaway_db()


@pytest.fixture
def conn(test_db_url):
    """One transaction per test, rolled back at the end, so tests can't affect each other."""
    with psycopg.connect(test_db_url) as c:
        yield c
        c.rollback()


@pytest.fixture(autouse=True)
def _no_local_photo_type_model(tmp_path_factory, monkeypatch):
    """Tests never pick up a model trained on this box (models/photo_type/): no classifier unless a test adds one."""
    from app.routing import photo_type
    monkeypatch.setattr(photo_type, "ROOT", tmp_path_factory.mktemp("no_photo_type"))
    photo_type._cache.clear()
    yield
    photo_type._cache.clear()
