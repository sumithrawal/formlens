"""Matching: confusion distance, tiers, idempotent runs, watermarks, the append-only audit trail,
the decision API and the safety text. Synthetic rows only."""
import hashlib
from datetime import date

import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg.rows import dict_row

from app import main
from app.alerts.normalise import batch_norm, product_norm
from app.db import get_conn
from app.matching import api, confusion, matcher

ST = matcher.Settings(method="confusion", max_cost=0.25, product_similar=0.8, product_different=0.2)
SAFETY = "Don't stop a prescribed medicine on your own; show this to your pharmacist or doctor."


# ---------- no database ----------
def test_confusion_distance():
    assert confusion.distance("8NG022", "BNG022") == confusion.CHEAP
    assert confusion.distance("4NG022", "4NG023") == 1.0           # the next batch is a real edit
    assert confusion.distance("S0I5", "5OL5") == 3 * confusion.CHEAP
    assert confusion.cost("O4AB", "4AB") == confusion.CHEAP        # O for 0, then the zero is dropped
    assert "4010026" in confusion.cheap_variants("O4010026")


def test_two_swap_match_is_possible_at_most():
    st2 = matcher.Settings(method="confusion", max_cost=0.5, product_similar=0.8, product_different=0.2)
    two = {"exact": False, "cost": 0.5, "trgm": 0.3, "product": 1.0, "expiry": "same"}
    assert matcher.tier(two, st2) == "possible" and matcher.tier(two, ST) is None
    for cost in (0.0, 0.25, 0.5):                                    # never strong without the exact batch
        assert matcher.tier({**two, "cost": cost}, st2) != "strong"


def _f(exact=True, cost=0.0, trgm=1.0, product=0.9):
    return {"exact": exact, "cost": cost, "trgm": trgm, "product": product, "expiry": "unknown"}


@pytest.mark.parametrize("f,want", [
    (_f(), "strong"),
    (_f(product=0.5), "possible"),                                  # exact, product unclear
    (_f(product=None), "possible"),                                 # exact, no product on the bill
    (_f(product=0.1), "weak"),                                      # exact, clearly another product
    (_f(exact=False, cost=0.25, trgm=0.4), "possible"),             # one cheap swap, product similar
    (_f(exact=False, cost=0.25, trgm=0.4, product=0.5), None),      # one swap and unclear: not proposed
    (_f(exact=False, cost=0.5, trgm=0.3), None),                    # two swaps: beyond the rule
    (_f(exact=False, cost=1.0, trgm=0.7), None),                    # an ordinary edit
])
def test_tiers(f, want):
    assert matcher.tier(f, ST) == want


def test_trigram_method_uses_similarity():
    st = matcher.Settings(method="trigram", trgm_batch=0.6, product_similar=0.8, product_different=0.2)
    assert matcher.tier(_f(exact=False, cost=1.0, trgm=0.65), st) == "possible"
    assert matcher.tier(_f(exact=False, cost=0.25, trgm=0.4), st) is None


def test_settings_validated_and_loaded():
    with pytest.raises(ValueError):
        matcher.Settings(method="soundex")
    with pytest.raises(ValueError):
        matcher.Settings(product_similar=0.2, product_different=0.5)
    assert matcher.load_settings().method == "confusion"


def test_safety_text():
    assert api.SAFETY == SAFETY
    alert = {"kind": "nsq", "alert_month": date(2026, 10, 1)}
    assert api.message("confirmed", alert).endswith(SAFETY)
    assert SAFETY in api.message("pending", alert)


# ---------- database ----------
def _alert(conn, batch, product, lab="L", exp=None, kind="nsq"):
    return conn.execute(
        """INSERT INTO quality_alerts (kind, product_raw, product_norm, batch_raw, batch_norm, exp_date, lab, source,
                                       fetched_at, raw_sha256, alert_month)
           VALUES (%s, %s, %s, %s, %s, %s, %s, 'cdsco_portal', now(), 'x', '2026-10-01') RETURNING id""",
        (kind, product, product_norm(product), batch, batch_norm(batch), exp, lab)).fetchone()[0]


def _purchase(conn, batch, product, exp=None, stored=None):
    sha = hashlib.sha256(f"{batch}{product}{exp}".encode()).hexdigest()
    return conn.execute(
        """INSERT INTO purchases (photo_sha256, input_type, product_raw, product_norm, batch_raw, batch_norm, exp_date,
                                  read_path, stored_image) VALUES (%s, 'strip', %s, %s, %s, %s, %s, 'ocr', %s) RETURNING id""",
        (sha, product, product_norm(product) if product else None, batch, batch_norm(batch), exp, stored)).fetchone()[0]


@pytest.fixture
def db(fresh_db_url):
    with psycopg.connect(fresh_db_url) as c:
        yield c


def _tiers(conn):
    return {(p, a): t for p, a, t in conn.execute("SELECT purchase_id, alert_id, tier FROM matches")}


def test_purchase_direction_tiers_and_reasons(db):
    a1 = _alert(db, "EXL-24017", "Examplol 500 Tablets IP", exp=date(2027, 3, 1))
    a2 = _alert(db, "ZQ8801", "Zorbacin 250 Capsules")
    p_strong = _purchase(db, "EXL24017", "EXAMPLOL 500 TAB", exp=date(2027, 3, 1))
    p_swap = _purchase(db, "EXL24O17", "Examplol 500")                     # 0 read as O
    p_unclear = _purchase(db, "ZQ8801", None)                              # no product read
    p_weak = _purchase(db, "EXL-24017", "Paracetamol 650 Tablets")         # same number, other product
    p_next = _purchase(db, "EXL24018", "Examplol 500 Tablets")             # the next batch: not a match
    db.commit()
    r = matcher.run(db, "purchases", ST)
    assert r["proposed"] == 4 and r["strong"] == 1 and r["possible"] == 2 and r["weak"] == 1
    t = _tiers(db)
    assert t == {(p_strong, a1): "strong", (p_swap, a1): "possible", (p_unclear, a2): "possible", (p_weak, a1): "weak"}
    assert (p_next, a1) not in t
    why = db.execute("SELECT reasons FROM matches WHERE purchase_id = %s", (p_swap,)).fetchone()[0]
    assert why["batch"]["state"] == "near" and why["batch"]["confusion_cost"] == 0.25
    assert why["product"]["state"] == "similar" and why["thresholds"]["max_cost"] == 0.25
    strong = db.execute("SELECT reasons FROM matches WHERE purchase_id = %s", (p_strong,)).fetchone()[0]
    assert strong["expiry"] == "agree"
    # every proposal has its 'proposed' event with both rows in the snapshot; nothing is confirmed
    ev = db.execute("SELECT actor, action, evidence_snapshot FROM match_events").fetchall()
    assert len(ev) == 4 and all(a == "proposed" and act.startswith("matcher:run") for act, a, _ in ev)
    assert {"purchase", "alert", "stored_image", "reasons"} <= set(ev[0][2])
    assert db.execute("SELECT count(*) FROM matches WHERE status <> 'pending'").fetchone()[0] == 0


def test_rerun_is_idempotent_and_keeps_decisions(db):
    a = _alert(db, "AB1234", "Examplol 500 Tablets")
    _purchase(db, "AB1234", "Examplol 500")
    db.commit()
    assert matcher.run(db, "purchases", ST)["proposed"] == 1
    db.execute("UPDATE matches SET status = 'rejected'")
    db.commit()
    again = matcher.run(db, "purchases", ST, full=True)
    assert again["proposed"] == 0 and again["already"] == 1
    assert matcher.run(db, "alerts", ST)["already"] == 1                    # the other direction finds the same pair
    assert db.execute("SELECT count(*), min(status) FROM matches WHERE alert_id = %s", (a,)).fetchone() == (1, "rejected")


def test_alert_watermark_reads_only_new_rows(db):
    _purchase(db, "QW7781", "Examplol 500")
    _alert(db, "ZZ0001", "Other Product")
    db.commit()
    first = matcher.run(db, "alerts", ST)
    assert first["watermark_from"] == 0 and first["source_rows"] == 1 and first["proposed"] == 0
    new = _alert(db, "QW7781", "Examplol 500 Tablets", lab="new month")
    db.commit()
    second = matcher.run(db, "alerts", ST)
    assert second["watermark_from"] == first["watermark"] and second["source_rows"] == 1
    assert second["strong"] == 1 and second["watermark"] == new
    third = matcher.run(db, "alerts", ST)
    assert third["source_rows"] == 0 and third["watermark"] == new
    runs = db.execute("SELECT finished_at IS NOT NULL FROM matcher_runs ORDER BY id").fetchall()
    assert [r[0] for r in runs] == [True, True, True]


def test_match_events_cannot_be_changed(db):
    _alert(db, "AB1234", "Examplol 500 Tablets")
    _purchase(db, "AB1234", "Examplol 500")
    db.commit()
    matcher.run(db, "purchases", ST)
    for stmt in ("UPDATE match_events SET reason = 'edited'", "DELETE FROM match_events", "TRUNCATE match_events"):
        with pytest.raises(psycopg.errors.InsufficientPrivilege, match="append-only"):
            db.execute(stmt)
        db.rollback()
    with pytest.raises(psycopg.errors.ForeignKeyViolation):              # nor can its match be deleted
        db.execute("DELETE FROM matches")
    db.rollback()
    with pytest.raises(psycopg.errors.CheckViolation):                   # a decision needs a reason
        db.execute("INSERT INTO match_events (match_id, actor, action, evidence_snapshot) "
                   "SELECT id, 'me', 'rejected', '{}' FROM matches")
    db.rollback()
    assert db.execute("SELECT count(*) FROM match_events").fetchone()[0] == 1


@pytest.fixture
def client(fresh_db_url, tmp_path, monkeypatch):
    monkeypatch.setattr(api, "STORE_ROOT", tmp_path)

    def conn():
        with psycopg.connect(fresh_db_url, row_factory=dict_row) as c:
            yield c
    main.app.dependency_overrides[get_conn] = conn
    with psycopg.connect(fresh_db_url) as c:
        page = tmp_path / "page.png"
        page.write_bytes(b"\x89PNG fake")
        _alert(c, "AB1234", "Examplol 500 Tablets", kind="spurious")
        _purchase(c, "AB1234", "Examplol 500", stored=str(page))
        _purchase(c, "AB1234", "Zorbacin 250", stored="/etc/passwd")
        c.commit()
        matcher.run(c, "purchases", ST)
    yield TestClient(main.app), fresh_db_url
    main.app.dependency_overrides.clear()


def test_decision_api_and_audit(client):
    c, url = client
    pending = c.get("/matches", params={"status": "pending"}).json()
    assert pending["count"] == 1 and pending["matches"][0]["tier"] == "strong"      # weak is not in the default queue
    weak = c.get("/matches", params={"status": "pending", "tier": "weak"}).json()
    assert weak["count"] == 1 and weak["matches"][0]["tier"] == "weak"
    both = c.get("/matches", params=[("status", "pending"), ("tier", "strong"), ("tier", "weak")]).json()
    assert both["count"] == 2 and both["tiers"] == ["strong", "weak"]
    mid = pending["matches"][0]["id"]
    one = c.get(f"/matches/{mid}").json()
    assert one["purchase"]["batch_norm"] == one["alert"]["batch_norm"] == "AB1234"
    assert one["reasons"]["batch"]["state"] == "exact" and SAFETY in one["message"]
    assert c.get(one["crop_url"]).content == b"\x89PNG fake"
    assert c.post(f"/matches/{mid}/decision", json={"action": "confirm", "reason": " ", "actor": "S"}).status_code == 422
    r = c.post(f"/matches/{mid}/decision", json={"action": "confirm", "reason": "batch and maker agree", "actor": "Reviewer A"})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "confirmed" and body["message"].endswith(SAFETY) and "spurious" in body["message"]
    assert [e["action"] for e in body["events"]] == ["proposed", "confirmed"]
    assert c.post(f"/matches/{mid}/decision", json={"action": "confirm", "reason": "again", "actor": "B"}).status_code == 409
    reopened = c.post(f"/matches/{mid}/decision", json={"action": "reopen", "reason": "wrong strip", "actor": "B"})
    assert reopened.json()["status"] == "pending"
    with psycopg.connect(url) as conn:
        ev = conn.execute("SELECT actor, action, reason, evidence_snapshot FROM match_events WHERE match_id = %s ORDER BY id",
                          (mid,)).fetchall()
    assert [(a, act) for a, act, _, _ in ev] == [(ev[0][0], "proposed"), ("Reviewer A", "confirmed"), ("B", "reopened")]
    snap = ev[1][3]
    assert snap["match"]["status_before"] == "pending" and snap["alert"]["kind"] == "spurious"
    assert snap["purchase"]["batch_norm"] == "AB1234"
    other = weak["matches"][0]["id"]
    assert c.get(f"/matches/{other}/crop").status_code == 404           # outside uploads/purchases: never served
    assert c.get("/matches/999999").status_code == 404
    assert c.get("/matches", params={"status": "confirmed"}).json()["count"] == 0


def test_new_purchase_upload_runs_the_matcher(fresh_db_url, tmp_path, monkeypatch):
    from app.purchases import api as papi
    from app.purchases import pipeline, store
    monkeypatch.setattr(store, "STORE_DIR", tmp_path)
    with psycopg.connect(fresh_db_url) as c:
        _alert(c, "PQ5501", "Examplol 500 Tablets")
        c.commit()

    def conn():
        with psycopg.connect(fresh_db_url, row_factory=dict_row) as cx:
            yield cx

    def reader(data, kind):
        return pipeline.PurchaseRead("e" * 64, kind, [{"line_no": 1, "input_type": kind, "batch_raw": "PQ55O1",
                                                       "product_raw": "Examplol 500", "read_path": "ocr",
                                                       "field_confidence": {}, "preprocess_steps": []}])
    main.app.dependency_overrides[get_conn] = conn
    main.app.dependency_overrides[papi.get_reader] = lambda: reader
    try:
        r = TestClient(main.app).post("/purchases", files={"file": ("s.png", b"x")}, data={"input_type": "strip"})
    finally:
        main.app.dependency_overrides.clear()
    assert r.status_code == 200 and r.json()["matching"]["possible"] == 1


def test_demo_runs_on_synthetic_data_and_leaves_the_real_tables_alone(fresh_db_url):
    import psycopg

    from scripts import build_planted_set as planted
    from scripts import demo
    lines: list[str] = []
    with psycopg.connect(fresh_db_url) as conn:
        try:
            res = demo.run(conn, out=lines.append)
        finally:
            conn.rollback()
            planted.drop(conn, demo.SCHEMA)
            conn.commit()
        for t in ("quality_alerts", "purchases", "matches", "match_events"):
            assert conn.execute(f"SELECT count(*) FROM public.{t}").fetchone()[0] == 0     # noqa: S608
    assert res["match"]["status"] == "confirmed"
    assert [e["action"] for e in res["match"]["events"]] == ["proposed", "confirmed"]
    assert "Don't stop a prescribed medicine on your own" in res["match"]["message"]
    assert any(x.startswith("4. Confirmed") for x in lines)
