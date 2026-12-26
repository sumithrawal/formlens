"""BatchWatch in one minute, on synthetic data only: no real lists, no real photos, no network, Rs 0.

    python -m scripts.demo            # needs Postgres (docker compose up -d) and Tesseract
    python -m scripts.demo --keep     # keep schema bw_demo afterwards, to look around

1. Load the synthetic alert list (tests/fixtures/batchwatch/alerts.jsonl, 147 invented rows) into a private
   schema bw_demo (the real tables are never touched).
2. Draw a pharmacy bill (scripts/e2e_render.py) with one medicine whose batch is on that list and one that is
   not, and read it the way POST /purchases does (photo type, QR, Stage 0, OCR, redaction, store, matcher).
3. Show the pending match and why it was proposed (GET /matches, GET /matches/{id}).
4. Confirm it as a named reviewer (POST /matches/{id}/decision), then print the audit trail (match_events)
   and the text the household would see, safety sentence included.
"""
from __future__ import annotations

import argparse
import json
import random
import tempfile
from datetime import date
from pathlib import Path

import cv2
import psycopg
from fastapi.testclient import TestClient
from psycopg.rows import dict_row

from app import main as app_main
from app.db import database_url, get_conn
from app.matching import matcher
from app.purchases import pipeline, store
from app.routing import photo_type
from scripts import build_planted_set as planted
from scripts import e2e_render as rd
from scripts.run_e2e_eval import load_fixture_alerts

SCHEMA = "bw_demo"
FIXTURE = Path("tests/fixtures/batchwatch/alerts.jsonl")


def pick_alert(conn: psycopg.Connection) -> dict:
    """A listed row whose batch is unique on the list (a clean demo: one match, not several)."""
    with conn.cursor(row_factory=dict_row) as cur:
        return cur.execute("""SELECT id, kind, product_raw, batch_raw, exp_date, lab, alert_month FROM quality_alerts
                              WHERE kind = 'nsq' AND batch_norm IN (SELECT batch_norm FROM quality_alerts
                                                                   GROUP BY 1 HAVING count(*) = 1)
                                AND batch_raw !~ '[O0I1L5S8B2Z6G]{2}'
                              ORDER BY id LIMIT 1""").fetchone()


def bill_jpeg(alert: dict) -> bytes:
    items = [{"product": alert["product_raw"], "batch": alert["batch_raw"], "exp": alert["exp_date"]},
             {"product": "Examplol 500 Tablets", "batch": "EXM7734", "exp": date(2028, 3, 1)}]   # not on the list
    img = rd.bill_image(items, random.Random(4), 0)
    h, w = img.shape[:2]
    s = rd.LONG_SIDE / max(h, w)
    img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_CUBIC)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()


def run(conn: psycopg.Connection, out=print) -> dict:
    planted.create_schema(conn, SCHEMA, copy_alerts=False)            # search_path -> bw_demo, public
    n = load_fixture_alerts(conn, FIXTURE)
    conn.commit()
    alert = pick_alert(conn)
    out(f"1. Loaded {n} synthetic alert rows into schema {SCHEMA}. One of them: {alert['kind'].upper()} "
        f"{alert['product_raw']!r}, batch {alert['batch_raw']} ({alert['lab']}, {alert['alert_month']:%b %Y}).")

    data = bill_jpeg(alert)
    decision = photo_type.classify(data, "bill")
    read = pipeline.read_upload(data, "bill", pipeline.load_purchase_config())
    if read.needs_retake:
        raise SystemExit(f"the drawn bill was rejected by Stage 0: {read.needs_retake}")
    read.steps.insert(0, decision.step())
    with tempfile.TemporaryDirectory() as tmp:
        ids = store.save(conn, read, Path(tmp))                         # as POST /purchases, page kept in a temp dir
    run_info = matcher.run(conn, "purchases")
    conn.commit()
    out(f"2. Read a drawn bill: {len(ids)} medicine rows stored, {read.redacted_lines} header line(s) redacted. "
        f"Steps: {'; '.join(read.steps)}.")
    for i in ids:
        p = store.get(conn, i)
        out(f"   purchase {i}: {p['product_raw']!r}, batch read {p['batch_raw']!r}, expiry {p['exp_date']}")
    out(f"   matcher run (purchases direction): {json.dumps(run_info, default=str)}")

    def conn_dep():
        yield conn
    app_main.app.dependency_overrides[get_conn] = conn_dep
    try:
        api = TestClient(app_main.app)
        queue = api.get("/matches").json()
        out(f"3. Review queue (GET /matches, strong + possible): {queue['count']} pending.")
        if not queue["count"]:
            raise SystemExit("no pending match: OCR did not read the listed batch on the drawn bill")
        m = api.get(f"/matches/{queue['matches'][0]['id']}").json()
        r = m["reasons"]
        out(f"   match {m['id']}: tier {m['tier']}, score {m['score']}")
        out(f"   batch: read {r['batch']['purchase']} vs listed {r['batch']['alert']} -> {r['batch']['state']} "
            f"(confusion cost {r['batch']['confusion_cost']})")
        out(f"   product: {r['product']['state']} (similarity {r['product']['similarity']}); expiry: {r['expiry']}")
        out(f"   shown now: {m['message']}")
        done = api.post(f"/matches/{m['id']}/decision", json={
            "action": "confirm", "actor": "demo reviewer",
            "reason": "Batch and product on the bill match the listed row character for character."}).json()
        out(f"4. Confirmed by 'demo reviewer'. Status: {done['status']}. Audit trail (match_events, append-only):")
        for e in done["events"]:
            out(f"   {e['at']}  {e['action']:<9} by {e['actor']}: {e['reason'] or ''}")
        out(f"   The household sees: {done['message']}")
    finally:
        app_main.app.dependency_overrides.clear()
    return {"alert": alert, "purchases": ids, "match": done}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keep", action="store_true", help=f"keep schema {SCHEMA}")
    a = ap.parse_args()
    with psycopg.connect(database_url()) as conn:
        try:
            run(conn)
        finally:
            if not a.keep:
                conn.rollback()
                planted.drop(conn, SCHEMA)
                conn.commit()
                print(f"(schema {SCHEMA} dropped; nothing was written to the real tables)")


if __name__ == "__main__":
    main()
