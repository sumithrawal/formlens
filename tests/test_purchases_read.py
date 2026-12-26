"""Bills, strips and PDF invoices to rows, on generated fixtures. Needs Tesseract (like test_ocr_stage)."""
import random

import cv2
import pytest

from app.alerts import normalise as n
from app.purchases import pipeline
from app.purchases import read_text as rt
from scripts.synth_purchases import SHOPS, _item, bill, pdf_invoice, strip_or_carton

CFG = pipeline.load_purchase_config()


@pytest.fixture(scope="module")
def bill_read():
    rng = random.Random(11)
    items = [_item(rng) for _ in range(3)]
    img, label = bill(SHOPS[1], items, invoice_no="20999", date="05/11/2026", rng=rng)
    return pipeline.read_upload(cv2.imencode(".jpg", img)[1].tobytes(), "bill", CFG), label


def test_bill_header_and_items(bill_read):
    res, label = bill_read
    assert len(res.rows) == 3
    h = res.rows[0]
    assert h["pharmacy_name"] == "DEMO PHARMACY" and h["pharmacy_licence"] == "KA-B12-778201"
    assert h["invoice_no"] == "20999" and h["purchase_date"].isoformat() == "2026-11-05"
    got = {r["batch_norm"] for r in res.rows}
    assert got == {n.batch_norm(it["batch"]) for it in label["items"]}
    assert all(r["read_path"] == "ocr" for r in res.rows)
    assert [r["line_no"] for r in res.rows] == [1, 2, 3]
    assert res.rows[0]["field_confidence"]["batch"]["calibrated"] is False


def test_bill_patient_and_doctor_are_redacted_from_the_stored_page(bill_read):
    res, _ = bill_read
    assert res.redacted_lines == 2
    gray = cv2.imdecode(__import__("numpy").frombuffer(res.redacted_png, "uint8"), cv2.IMREAD_GRAYSCALE)
    text = " ".join(ln.text for ln in rt.ocr_lines(gray)).lower()
    assert "patient" not in text and "doctor" not in text and "test person" not in text
    assert "demo pharmacy" in text                       # the rest of the page is still there
    assert not any("person" in str(v).lower() for r in res.rows for v in r.values())


def test_redaction_only_above_the_items_table():
    words = [rt.Word("Dr.", 0.9, (10, 500, 40, 520)), rt.Word("Reddy's", 0.9, (45, 500, 120, 520))]
    import numpy as np
    g = np.full((600, 400), 255, np.uint8)
    out, count = rt.redact_people(g, [rt.Line(words)], until_y=300)
    assert count == 0 and (out == 255).all()


@pytest.mark.parametrize("kind", ["strip", "carton"])
def test_strip_and_carton_label(kind):
    img, label = strip_or_carton(kind, random.Random(5))
    row = pipeline.read_upload(cv2.imencode(".png", img)[1].tobytes(), kind, CFG).rows[0]
    want = label["items"][0]
    assert row["batch_norm"] == n.batch_norm(want["batch"])
    assert (row["exp_date"].year, row["exp_date"].month) == (n.parse_month(want["exp"]).value.year,
                                                           n.parse_month(want["exp"]).value.month)
    assert row["product_raw"] == want["product"] and row["qty"] is None


@pytest.mark.parametrize("raw,iso", [("03/27", "2027-03-01"), ("03/2027", "2027-03-01"), ("MAR-27", "2027-03-01"),
                                     ("Mar.2027", "2027-03-01")])
def test_expiry_formats_use_the_shared_parser(raw, iso):
    lines = [rt.Line([rt.Word("EXP.:", 0.9, (0, 0, 50, 20)), rt.Word(raw, 0.9, (60, 0, 140, 20))])]
    assert rt.read_label(lines)["exp"].value.isoformat() == iso
    assert n.parse_month(raw).value.isoformat() == iso


def test_text_layer_pdf_invoice_via_find_tables():
    rng = random.Random(4)
    items = [_item(rng) for _ in range(3)]
    data, label = pdf_invoice(SHOPS[2], items, invoice_no="INV-9", date="03/12/2026")
    res = pipeline.read_upload(data, "pdf_invoice", CFG)
    assert res.steps[0] == "pdf: text layer" and res.redacted_png is None      # PDFs are not stored
    assert [r["batch_norm"] for r in res.rows] == [n.batch_norm(it["batch"]) for it in items]
    assert all(r["read_path"] == "table" for r in res.rows)
    assert res.rows[0]["invoice_no"] == "INV-9" and res.rows[0]["pharmacy_name"] == "FICTIVE CHEMISTS"
    assert [r["qty"] for r in res.rows] == [float(it["qty"]) for it in items]


def test_bad_input_type_and_non_pdf_invoice():
    with pytest.raises(ValueError):
        pipeline.read_upload(b"x", "receipt", CFG)
    with pytest.raises(ValueError):
        pipeline.read_upload(b"\x89PNG....", "pdf_invoice", CFG)


def test_bill_date_is_day_first():
    assert n.parse_bill_date("05/11/2026").value.isoformat() == "2026-11-05"
    assert n.parse_month("05/11/2026").value is None        # alert lists stay strict
