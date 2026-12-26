"""Loading into quality_alerts: idempotent, rejected rows reported, indexes usable. Needs Postgres."""
import json
import shutil
from pathlib import Path

import psycopg
import pytest

from app.alerts import load

FIX = Path(__file__).parent / "fixtures" / "alerts"


@pytest.fixture
def raw_root(tmp_path):
    for source, name in [("cdsco_portal", "portal_nsq_2026-11.json"), ("cdsco_pdf", "nsq_sample.pdf"),
                         ("mh_fda", "mh_nsq_alerts.html")]:
        (tmp_path / source).mkdir()
        shutil.copy(FIX / name, tmp_path / source / name)
    (tmp_path / "cdsco_portal" / "portal_nsq_2026-11.json.meta.json").write_text(json.dumps(
        {"url": "https://example.invalid/filteredNsqDrugTable", "fetched_at": "2026-12-01T00:00:00+00:00", "kind": "nsq"}))
    return tmp_path


def _fake_ocr(png):
    return {"readable": True, "words": 0}


def test_load_twice_adds_nothing_the_second_time(test_db_url, raw_root, tmp_path):
    files = load.discover(raw_root)
    assert [s for s, _ in files] == ["cdsco_portal", "cdsco_pdf", "mh_fda"]
    with psycopg.connect(test_db_url, autocommit=True) as conn:
        first = load.load_files(conn, files, ocr=_fake_ocr)
        second = load.load_files(conn, files, ocr=_fake_ocr)
        count = conn.execute("SELECT count(*) FROM quality_alerts").fetchone()[0]
        url, fetched = conn.execute("SELECT source_url, fetched_at::text FROM quality_alerts "
                                    "WHERE source = 'cdsco_portal' LIMIT 1").fetchone()
    t1, t2 = first["totals"], second["totals"]
    # portal: 7 rows parsed (the kit gives 3; one entry rejected), one is an exact repeat
    assert t1["cdsco_portal"]["rows_parsed"] == 7 and t1["cdsco_portal"]["rows_loaded"] == 6
    assert t1["cdsco_pdf"]["rows_loaded"] == 5 and t1["mh_fda"]["rows_loaded"] == 6
    assert count == 6 + 5 + 6
    assert all(t["rows_loaded"] == 0 and t["already_present"] == t["rows_parsed"] for t in t2.values())
    assert url == "https://example.invalid/filteredNsqDrugTable" and fetched.startswith("2026-12-01")
    md = load.report_markdown(first)
    assert "no product name: 2" in md and "original lost: 1" in md and "nsq_sample.pdf page 3" in md


def test_rejected_rows_are_in_the_report_with_raw_cells(test_db_url, raw_root, tmp_path):
    with psycopg.connect(test_db_url, autocommit=True) as conn:
        rep = load.load_files(conn, [("mh_fda", raw_root / "mh_fda" / "mh_nsq_alerts.html")])
    f = rep["files"][0]
    assert f["rejected"] == 1 and f["rejected_rows"][0]["raw"]["batch"] == "26-Jan"
    md = load.write_report(rep, tmp_path / "reports")
    assert md.exists() and md.with_suffix(".json").exists()


def test_wrong_format_for_source_is_rejected(test_db_url, raw_root):
    with psycopg.connect(test_db_url, autocommit=True) as conn:
        rep = load.load_files(conn, [("mh_fda", raw_root / "cdsco_pdf" / "nsq_sample.pdf")])
    assert rep["files"][0]["rows_loaded"] == 0
    assert "not a mh_fda format" in next(iter(rep["files"][0]["rejected_by_reason"]))


def test_constraints_and_trigram_search(test_db_url, raw_root):
    with psycopg.connect(test_db_url, autocommit=True) as conn:
        load.load_files(conn, load.discover(raw_root), ocr=_fake_ocr)
        # a bill line, spelled differently from the list
        hit = conn.execute("SELECT product_raw FROM quality_alerts WHERE product_norm % 'examplol tablet' "
                           "ORDER BY similarity(product_norm, 'examplol tablet') DESC LIMIT 1").fetchone()
        assert hit and hit[0].startswith("Examplol")
        # one OCR misread in a batch number still finds it, for a person to confirm
        near = conn.execute("SELECT batch_norm FROM quality_alerts WHERE batch_norm % '8NG022'").fetchall()
        assert ("4NG022",) in near
        with pytest.raises(psycopg.errors.CheckViolation):
            conn.execute("""INSERT INTO quality_alerts (kind, product_raw, product_norm, batch_norm, source,
                            fetched_at, raw_sha256) VALUES ('nsq', 'x', 'x', 'psv-02', 'mh_fda', now(), 'x')""")
