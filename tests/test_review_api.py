"""Cascade API (app/review.py): per-field status, the review rule, and the audit trail.

The cascade itself is replaced by a fake runner, so these tests need Postgres but no OCR model,
no registry and no network.
"""
import io
import json

import psycopg
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from psycopg.rows import dict_row

from app import review
from app.cascade.cascade import DocumentRun
from app.cascade.types import FieldResult
from app.db import get_conn
from app.main import app

FIELDS = [{"name": n, "label": n.title(), "label_box": [10, 10 + 30 * i, 80, 30 + 30 * i]}
          for i, n in enumerate(["date", "total", "account"])]


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (300, 200), "white").save(buf, format="PNG")
    return buf.getvalue()


def fake_runner(readable=True):
    def run(image, fields):
        r = DocumentRun(fields=fields, readable=readable)
        if readable:
            r.ocr = {"date": FieldResult("date", "1999-11-03", 0.95, 0.0, "ocr", "tesseract"),
                     "total": FieldResult("total", "12", 0.20, 0.0, "ocr", "tesseract"),
                     "account": FieldResult("account", None, 0.0, 0.0, "ocr", "tesseract")}
            r.vision = {"total": FieldResult("total", "1,200", 0.61, 0.01, "vision", "m"),
                        "account": FieldResult("account", None, 0.0, 0.0, "vision", "m", error="rate_limited")}
        return r, 0.90, 0.85
    return run


@pytest.fixture
def client(test_db_url, tmp_path, monkeypatch):
    monkeypatch.setattr(review, "UPLOADS", tmp_path)

    def conn():
        with psycopg.connect(test_db_url, row_factory=dict_row) as c:
            yield c
    app.dependency_overrides[get_conn] = conn
    app.dependency_overrides[review.get_runner] = lambda: fake_runner()
    yield TestClient(app)
    app.dependency_overrides.clear()


def _submit(client, image=None):
    r = client.post("/documents", files={"image": ("f.png", image or _png(), "image/png")},
                    data={"fields": json.dumps(FIELDS)})
    assert r.status_code == 201, r.text
    return r.json()


def _by_name(view):
    return {f["name"]: f for f in view["fields"]}


def test_submit_returns_every_field_with_status_colour_and_reason(client):
    v = _submit(client)
    f = _by_name(v)
    assert v["status"] == "needs_review" and v["summary"] == {"fields": 3, "final": 1, "needs_review": 2}
    assert f["date"]["status"] == "final" and f["date"]["colour"] == "green" and f["date"]["value"] == "1999-11-03"
    assert "at or above the threshold 0.90" in f["date"]["reason"]
    assert f["total"]["colour"] == "amber" and "below the threshold 0.85" in f["total"]["reason"]
    assert f["account"]["colour"] == "red" and "rate_limited" in f["account"]["reason"]


def test_low_confidence_value_is_never_returned_as_final(client):
    f = _by_name(_submit(client))["total"]
    assert f["status"] == "needs_review" and f["value"] is None and f["suggested_value"] == "1,200"
    assert f["confidence"] == pytest.approx(0.61)


def test_review_needs_a_named_reviewer(client):
    doc = _submit(client)["document_id"]
    for body in ({"action": "confirm"}, {"action": "confirm", "reviewer": "   "}):
        r = client.post(f"/documents/{doc}/fields/total/review", json=body)
        assert r.status_code == 422
    assert _by_name(client.get(f"/documents/{doc}/fields").json())["total"]["status"] == "needs_review"


def test_person_confirms_or_corrects_and_the_document_is_done(client):
    doc = _submit(client)["document_id"]
    r = client.post(f"/documents/{doc}/fields/total/review", json={"action": "confirm", "reviewer": "Asha"})
    assert r.status_code == 201 and r.json()["colour"] == "blue" and r.json()["value"] == "1,200"
    r = client.post(f"/documents/{doc}/fields/account/review", json={"action": "confirm", "reviewer": "Asha"})
    assert r.status_code == 422                                    # no suggested value to confirm
    r = client.post(f"/documents/{doc}/fields/account/review",
                    json={"action": "correct", "reviewer": "Asha", "value": "AC-17"})
    assert r.status_code == 201 and r.json()["value"] == "AC-17" and "Asha" in r.json()["reason"]
    v = client.get(f"/documents/{doc}/fields").json()
    assert v["status"] == "done" and v["summary"]["needs_review"] == 0


def test_every_attempt_and_review_is_kept_append_only(client, test_db_url):
    doc = _submit(client)["document_id"]
    client.post(f"/documents/{doc}/fields/total/review", json={"action": "correct", "reviewer": "Ravi", "value": "1200"})
    with psycopg.connect(test_db_url) as c:
        rows = c.execute("SELECT field_name, stage, value, accepted FROM extraction_attempts "
                         "WHERE document_id = %s AND field_name = 'total' ORDER BY id", (doc,)).fetchall()
    assert rows == [("total", "ocr", "12", False), ("total", "vision", "1,200", False), ("total", "human", "1200", True)]


def test_unreadable_page_sends_every_field_to_a_person(client):
    app.dependency_overrides[review.get_runner] = lambda: fake_runner(readable=False)
    v = _submit(client, image=_png() + b"unreadable")
    assert {f["colour"] for f in v["fields"]} == {"red"}
    assert all("blurred" in f["reason"] for f in v["fields"])


@pytest.mark.parametrize("fields", ["not json", "[]", json.dumps([{"name": "a"}]),
                                    json.dumps([FIELDS[0], FIELDS[0]])])
def test_bad_field_lists_are_refused(client, fields):
    r = client.post("/documents", files={"image": ("f.png", _png(), "image/png")}, data={"fields": fields})
    assert r.status_code == 422


def test_unknown_document_and_field(client):
    assert client.get("/documents/999999/fields").status_code == 404
    doc = _submit(client)["document_id"]
    r = client.post(f"/documents/{doc}/fields/nope/review", json={"action": "confirm", "reviewer": "A"})
    assert r.status_code == 404


def test_field_view_without_a_threshold_still_explains():
    a = {"id": 1, "stage": "vision", "value": "x", "confidence": 0.4, "accepted": False, "model": "m",
         "error": None, "raw": {}}
    v = review.field_view([a])
    assert v["colour"] == "amber" and "below the threshold" in v["reason"] and v["value"] is None
