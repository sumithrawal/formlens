"""Integration tests: an empty database, every migration, then the constraints must hold.

Each run creates a throwaway database (formlens_test_<random>) and drops it afterwards,
so your dev data is never touched. Skipped if Postgres isn't reachable.
"""
import uuid

import psycopg
import pytest
from psycopg import errors, sql

from app.db import database_url
from scripts.migrate import MIGRATIONS_DIR, apply_migrations


def _db_up() -> bool:
    try:
        with psycopg.connect(database_url(), connect_timeout=2):
            return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _db_up(), reason="Postgres not reachable")


@pytest.fixture(scope="module")
def test_db_url():
    name = f"formlens_test_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(database_url(), autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    url = psycopg.conninfo.make_conninfo(database_url(), dbname=name)
    with psycopg.connect(url, autocommit=True) as conn:
        assert apply_migrations(conn) == ["001_initial.sql", "002_cascade_tables.sql"]
    yield url
    with psycopg.connect(database_url(), autocommit=True) as admin:
        admin.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(name)))


@pytest.fixture
def conn(test_db_url):
    """One transaction per test, rolled back at the end, so tests can't affect each other."""
    with psycopg.connect(test_db_url) as c:
        yield c
        c.rollback()


def _document(conn, template_id=None) -> int:
    return conn.execute(
        "INSERT INTO documents (image_path, template_id) VALUES (%s, %s) RETURNING id",
        (f"uploads/{uuid.uuid4()}.png", template_id),
    ).fetchone()[0]


def _attempt(conn, doc_id, **kw):
    row = {"document_id": doc_id, "field_name": "age", "stage": "ocr", "value": "34",
           "confidence": 0.9, "cost_inr": 0, "model": "tesseract-5", "accepted": False, **kw}
    conn.execute(
        """INSERT INTO extraction_attempts
           (document_id, field_name, stage, value, confidence, cost_inr, model, accepted)
           VALUES (%(document_id)s, %(field_name)s, %(stage)s, %(value)s, %(confidence)s,
                   %(cost_inr)s, %(model)s, %(accepted)s)""",
        row,
    )


# ---------- the runner ----------
def test_rerun_applies_nothing(test_db_url):
    with psycopg.connect(test_db_url, autocommit=True) as c:
        assert apply_migrations(c) == []


def test_edited_migration_is_refused(test_db_url, tmp_path):
    for f in sorted(MIGRATIONS_DIR.glob("*.sql")):
        (tmp_path / f.name).write_text(f.read_text())
    (tmp_path / "001_initial.sql").write_text("-- edited\n" + (tmp_path / "001_initial.sql").read_text())
    with psycopg.connect(test_db_url, autocommit=True) as c:
        with pytest.raises(RuntimeError, match="changed after it was applied"):
            apply_migrations(c, tmp_path)


def test_failed_migration_leaves_nothing_behind(test_db_url, tmp_path):
    for f in sorted(MIGRATIONS_DIR.glob("*.sql")):
        (tmp_path / f.name).write_text(f.read_text())
    (tmp_path / "003_broken.sql").write_text("CREATE TABLE half_done (id int); SELECT 1/0;")
    with psycopg.connect(test_db_url, autocommit=True) as c:
        with pytest.raises(errors.DivisionByZero):
            apply_migrations(c, tmp_path)
        assert c.execute("SELECT to_regclass('half_done')").fetchone()[0] is None
        assert c.execute("SELECT count(*) FROM schema_migrations WHERE filename = '003_broken.sql'"
                         ).fetchone()[0] == 0


# ---------- constraints reject bad rows ----------
def test_confidence_above_one_rejected(conn):
    with pytest.raises(errors.CheckViolation):
        _attempt(conn, _document(conn), confidence=1.5)


def test_negative_cost_rejected(conn):
    with pytest.raises(errors.CheckViolation):
        _attempt(conn, _document(conn), cost_inr=-0.01)


def test_unknown_stage_rejected(conn):
    with pytest.raises(errors.CheckViolation):
        _attempt(conn, _document(conn), stage="magic")


def test_attempt_for_missing_document_rejected(conn):
    with pytest.raises(errors.ForeignKeyViolation):
        _attempt(conn, 999_999_999)


def test_deleting_template_with_documents_rejected(conn):
    tid = conn.execute(
        "INSERT INTO form_templates (name, fields) VALUES (%s, '[]') RETURNING id", (f"t-{uuid.uuid4()}",)
    ).fetchone()[0]
    _document(conn, tid)
    with pytest.raises(errors.ForeignKeyViolation):
        conn.execute("DELETE FROM form_templates WHERE id = %s", (tid,))


def test_accepting_an_empty_value_rejected(conn):
    with pytest.raises(errors.CheckViolation):
        _attempt(conn, _document(conn), value=None, accepted=True)


def test_bad_status_rejected(conn):
    with pytest.raises(errors.CheckViolation):
        conn.execute("INSERT INTO documents (image_path, status) VALUES ('x.png', 'Done')")


def test_duplicate_gold_value_rejected(conn):
    d = _document(conn)
    conn.execute("INSERT INTO gold_values VALUES (%s, 'age', '34')", (d,))
    with pytest.raises(errors.UniqueViolation):
        conn.execute("INSERT INTO gold_values VALUES (%s, 'age', '35')", (d,))


# ---------- behaviour that should work ----------
def test_deleting_document_cascades_to_attempts_and_gold(conn):
    d = _document(conn)
    _attempt(conn, d)
    conn.execute("INSERT INTO gold_values VALUES (%s, 'age', '34')", (d,))
    conn.execute("DELETE FROM documents WHERE id = %s", (d,))
    assert conn.execute("SELECT count(*) FROM extraction_attempts WHERE document_id = %s", (d,)).fetchone()[0] == 0
    assert conn.execute("SELECT count(*) FROM gold_values WHERE document_id = %s", (d,)).fetchone()[0] == 0


def test_final_fields_picks_latest_accepted_attempt(conn):
    d = _document(conn)
    _attempt(conn, d, value="31", confidence=0.4)                                  # not accepted
    _attempt(conn, d, stage="vision", value="34", confidence=0.95, accepted=True, model="openai/gpt-4o")
    _attempt(conn, d, stage="human", value="35", confidence=1.0, accepted=True, model="human")
    _attempt(conn, d, field_name="name", value="Asha", confidence=0.3)             # never accepted
    rows = conn.execute(
        "SELECT field_name, value, stage FROM final_fields WHERE document_id = %s", (d,)
    ).fetchall()
    assert rows == [("age", "35", "human")]
