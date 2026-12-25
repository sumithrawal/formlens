"""End-to-end test against a real Postgres. Skipped if the database is unreachable."""
import io

import psycopg
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.db import database_url
from app.main import app


def _db_up() -> bool:
    try:
        with psycopg.connect(database_url(), connect_timeout=2):
            return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _db_up(), reason="Postgres not reachable")
client = TestClient(app)


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (200, 300), "white").save(buf, format="PNG")
    return buf.getvalue()


def _scan():
    r = client.post("/templates/scan", files={"image": ("form.png", _png(), "image/png")})
    assert r.status_code == 201, r.text
    return r.json()


def test_full_flow_correct_then_submit():
    draft = _scan()
    assert draft["status"] == "draft"
    tid = draft["id"]

    # drafts cannot take submissions
    r = client.post(f"/forms/{tid}/submissions", json={"answers": {}})
    assert r.status_code == 409

    r = client.post(f"/templates/{tid}/decision", json={"action": "correct"})
    assert r.status_code == 200 and r.json()["status"] == "confirmed"

    # can't decide twice
    assert client.post(f"/templates/{tid}/decision", json={"action": "correct"}).status_code == 409

    bad = client.post(f"/forms/{tid}/submissions", json={"answers": {"age": "x"}})
    assert bad.status_code == 422
    assert bad.json()["detail"]["errors"]["full_name"] == "required"

    ok = client.post(
        f"/forms/{tid}/submissions",
        json={"answers": {"full_name": "Asha", "date_of_birth": "1990-05-01", "age": "34"}},
    )
    assert ok.status_code == 201, ok.text
    assert ok.json()["answers"]["age"] == 34

    listing = client.get(f"/forms/{tid}/submissions").json()
    assert listing["count"] == 1


def test_edit_and_reject_paths():
    draft = _scan()
    fields = draft["fields"]
    fields[0]["label"] = "Patient name"
    fields.append({"name": "notes", "label": "Notes", "type": "text", "required": False, "options": []})
    r = client.post(
        f"/templates/{draft['id']}/decision",
        json={"action": "edited", "name": "Clinic intake edited", "fields": fields},
    )
    assert r.status_code == 200
    assert r.json()["name"] == "Clinic intake edited"
    assert len(r.json()["fields"]) == len(fields)

    # invalid edit is refused with reasons
    d2 = _scan()
    r = client.post(
        f"/templates/{d2['id']}/decision",
        json={"action": "edited", "fields": [{"name": "Bad Name", "label": "x", "type": "text"}]},
    )
    assert r.status_code == 422

    # reject
    d3 = _scan()
    r = client.post(f"/templates/{d3['id']}/decision", json={"action": "rejected"})
    assert r.json()["status"] == "rejected"
    assert client.post(f"/forms/{d3['id']}/submissions", json={"answers": {}}).status_code == 409


def test_bad_upload_is_rejected():
    r = client.post("/templates/scan", files={"image": ("x.png", b"not an image", "image/png")})
    assert r.status_code == 400


def test_template_label_boxes_come_back_ready_for_the_cascade():
    draft = _scan()
    fields = [dict(f) for f in draft["fields"]]
    fields[0]["label_box"] = [10, 20, 90, 40]
    r = client.post(f"/templates/{draft['id']}/decision", json={"action": "edited", "fields": fields})
    assert r.status_code == 200, r.text
    t = client.get(f"/templates/{draft['id']}").json()
    assert t["cascade_fields"] == [{"name": fields[0]["name"], "label": fields[0]["label"], "label_box": [10, 20, 90, 40]}]
    assert t["has_label_boxes"] is (len(fields) == 1)


def test_template_without_label_boxes_says_so():
    t = client.get(f"/templates/{_scan()['id']}").json()
    assert t["cascade_fields"] == [] and t["has_label_boxes"] is False


def test_bad_label_box_is_refused():
    draft = _scan()
    fields = [dict(f) for f in draft["fields"]]
    fields[0]["label_box"] = [90, 20, 10, 40]          # x0 > x1
    r = client.post(f"/templates/{draft['id']}/decision", json={"action": "edited", "fields": fields})
    assert r.status_code == 422 and "label_box" in r.text
