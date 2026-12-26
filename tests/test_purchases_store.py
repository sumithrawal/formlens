"""One normaliser for both tables, the purchases table itself, idempotent saves and the API."""
import random
import re
from pathlib import Path

import cv2
import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg.rows import dict_row

from app import main
from app.alerts import normalise
from app.db import get_conn
from app.purchases import api, pipeline, store
from scripts.synth_purchases import SHOPS, _item, bill, pdf_invoice

MIGRATION = Path("db/migrations/005_purchases.sql")


def test_store_and_alert_loader_use_the_same_functions():
    # WHY identity, not equality of outputs: a copy of the function would pass an output test today
    # and drift tomorrow.
    assert store.batch_norm is normalise.batch_norm
    assert store.product_norm is normalise.product_norm
    assert store.parse_month is normalise.parse_month
    assert pipeline.n is normalise
    from app.alerts import sources
    assert sources.n is normalise                         # the alert parsers use the same module


def test_migration_has_no_patient_or_doctor_columns():
    cols = re.findall(r"^\s{4}(\w+)\s", MIGRATION.read_text(), re.M)
    assert "batch_norm" in cols and "photo_sha256" in cols
    assert not [c for c in cols if re.search(r"patient|doctor|customer|prescri|phone|address", c)]


def test_renormalise_recomputes_from_raw():
    row = store.renormalise({"batch_raw": "B.No. 0AB-12", "batch_norm": "WRONG", "product_raw": "Examplol 500 Tablets IP",
                             "brand_raw": None, "mfg_raw": None, "exp_raw": "MAR-27"})
    assert row["batch_norm"] == normalise.batch_norm("B.No. 0AB-12")
    assert row["exp_date"].isoformat() == "2027-03-01"


def _bill_png():
    rng = random.Random(21)
    img, label = bill(SHOPS[0], [_item(rng) for _ in range(2)], invoice_no="777", date="02/03/2026", rng=rng)
    return cv2.imencode(".jpg", img)[1].tobytes(), label


def test_same_raw_batch_gives_the_same_norm_in_both_tables(conn, tmp_path):
    raws = ["0AB1234", "B.No. ab-1234", "Batch: AB 1234", "ab/1234"]
    for i, raw in enumerate(raws):
        # (a different lab each: with equal batch_norms the natural key would merge them, which is the point)
        conn.execute("""INSERT INTO quality_alerts (kind, product_raw, product_norm, batch_raw, batch_norm, lab, source,
                        fetched_at, raw_sha256) VALUES ('nsq', 'Examplol', 'examplol', %s, %s, %s, 'mh_fda', now(), %s)""",
                     (raw, normalise.batch_norm(raw), f"lab {i}", f"t{i}"))
        read = pipeline.PurchaseRead(f"{i:064x}", "strip", [{
            "line_no": 1, "input_type": "strip", "batch_raw": raw, "product_raw": "Examplol", "read_path": "ocr",
            "field_confidence": {}, "preprocess_steps": []}])
        store.save(conn, read, tmp_path)
    pairs = conn.execute("""SELECT a.batch_raw, a.batch_norm, p.batch_norm FROM quality_alerts a
                            JOIN purchases p ON p.batch_raw = a.batch_raw""").fetchall()
    assert len(pairs) == len(raws) and all(a == p for _, a, p in pairs)
    matched = conn.execute("SELECT count(*) FROM purchases p JOIN quality_alerts a USING (batch_norm)").fetchone()[0]
    assert matched == len(raws) ** 2


def test_save_is_idempotent_and_stores_only_the_redacted_page(conn, tmp_path):
    data, _ = _bill_png()
    read = pipeline.read_upload(data, "bill", pipeline.load_purchase_config())
    ids = store.save(conn, read, tmp_path)
    assert store.save(conn, read, tmp_path) == ids
    assert conn.execute("SELECT count(*) FROM purchases WHERE photo_sha256 = %s", (read.photo_sha256,)).fetchone()[0] == len(ids)
    files = list(tmp_path.iterdir())
    assert [f.name for f in files] == [f"{read.photo_sha256}.png"] and files[0].read_bytes() == read.redacted_png
    with pytest.raises(psycopg.errors.CheckViolation):
        conn.execute("INSERT INTO purchases (photo_sha256, input_type, read_path) VALUES (%s, 'bill', 'guess')", ("a" * 64,))


@pytest.fixture
def client(test_db_url, tmp_path, monkeypatch):
    monkeypatch.setattr(store, "STORE_DIR", tmp_path)

    def conn():
        with psycopg.connect(test_db_url, row_factory=dict_row) as c:
            yield c
    cfg = pipeline.load_purchase_config()
    main.app.dependency_overrides[get_conn] = conn
    main.app.dependency_overrides[api.get_reader] = lambda: (lambda d, k: pipeline.read_upload(d, k, cfg))
    yield TestClient(main.app)
    main.app.dependency_overrides.clear()


def test_api_post_and_get(client):
    data, label = _bill_png()
    r = client.post("/purchases", files={"file": ("b.jpg", data)}, data={"input_type": "bill"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["ids"]) == 2 and body["redacted_lines"] == 2 and body["cost_inr"] == 0
    assert {p["batch_norm"] for p in body["purchases"]} == {normalise.batch_norm(i["batch"]) for i in label["items"]}
    one = client.get(f"/purchases/{body['ids'][0]}").json()
    assert one["pharmacy_name"] == "SAMPLE MEDICALS" and one["purchase_date"] == "2026-03-02"
    assert client.post("/purchases", files={"file": ("b.jpg", data)}, data={"input_type": "bill"}).json()["ids"] == body["ids"]
    assert client.get("/purchases/999999").status_code == 404


def test_api_pdf_and_bad_requests(client):
    rng = random.Random(8)
    pdf, _ = pdf_invoice(SHOPS[3], [_item(rng)], invoice_no="I-1", date="01/12/2026")
    r = client.post("/purchases", files={"file": ("i.pdf", pdf)}, data={"input_type": "pdf_invoice"})
    assert r.status_code == 200 and r.json()["purchases"][0]["read_path"] == "table"
    assert client.post("/purchases", files={"file": ("x", b"x")}, data={"input_type": "receipt"}).status_code == 422
    assert client.post("/purchases", files={"file": ("x", b"")}, data={"input_type": "bill"}).status_code == 400
    assert client.post("/purchases", files={"file": ("x", b"not an image")}, data={"input_type": "strip"}).status_code == 400
