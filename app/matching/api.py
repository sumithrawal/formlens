"""Review matches: GET /matches?status=pending, GET /matches/{id}, GET /matches/{id}/crop,
POST /matches/{id}/decision. Localhost only, no login: the decision names its reviewer.

Every decision writes a match_events row (append-only, with a snapshot of both rows) in the same
transaction as the status change, so the status can never change without its record.
"""
from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

import psycopg
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse
from psycopg.rows import dict_row
from pydantic import BaseModel, Field, field_validator

from app.db import get_conn

router = APIRouter(prefix="/matches", tags=["matches"])

SAFETY = "Don't stop a prescribed medicine on your own; show this to your pharmacist or doctor."
STORE_ROOT = Path("uploads/purchases")
DEFAULT_TIERS = ("possible", "strong")     # what GET /matches lists unless tier= is given

# action -> (allowed from, new status)
TRANSITIONS = {"confirm": ({"pending"}, "confirmed"), "reject": ({"pending"}, "rejected"),
               "reopen": ({"confirmed", "rejected"}, "pending")}
EVENT = {"confirm": "confirmed", "reject": "rejected", "reopen": "reopened"}


class Decision(BaseModel):
    action: Literal["confirm", "reject", "reopen"]
    reason: str = Field(min_length=3, max_length=2000)
    actor: str = Field(min_length=1, max_length=100, description="who decides (no login yet)")

    @field_validator("reason", "actor")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must not be blank")
        return v.strip()


def _j(v: Any) -> Any:
    if isinstance(v, Decimal):
        return float(v)
    if isinstance(v, (date, datetime)):
        return v.isoformat()
    if isinstance(v, dict):
        return {k: _j(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_j(x) for x in v]
    return str(v) if v.__class__.__name__ == "UUID" else v


def message(status: str, alert: dict[str, Any]) -> str:
    what = "spurious (fake) medicine" if alert["kind"] == "spurious" else "Not of Standard Quality"
    when = f" ({alert['alert_month']:%b %Y})" if alert.get("alert_month") else ""
    if status == "confirmed":
        return (f"Confirmed: this purchase matches a batch the regulator listed as {what}{when}. "
                "Keep the pack and the bill. " + SAFETY)
    if status == "rejected":
        return "Rejected by a reviewer: judged not the listed batch. The record is kept."
    return (f"Possible match with a {what} alert{when}, not confirmed. A person must compare the batch "
            "and product with the list. " + SAFETY)


def _load(conn: psycopg.Connection, match_id: int, lock: bool = False) -> dict[str, Any]:
    with conn.cursor(row_factory=dict_row) as cur:
        m = cur.execute("SELECT * FROM matches WHERE id = %s" + (" FOR UPDATE" if lock else ""), (match_id,)).fetchone()
        if m is None:
            raise HTTPException(404, "no such match")
        m["purchase"] = cur.execute("SELECT * FROM purchases WHERE id = %s", (m["purchase_id"],)).fetchone()
        m["alert"] = cur.execute("SELECT * FROM quality_alerts WHERE id = %s", (m["alert_id"],)).fetchone()
    return m


def _view(conn: psycopg.Connection, m: dict[str, Any]) -> dict[str, Any]:
    with conn.cursor(row_factory=dict_row) as cur:
        events = cur.execute("SELECT id, actor, action, reason, at FROM match_events WHERE match_id = %s ORDER BY at, id",
                             (m["id"],)).fetchall()
    crop = m["purchase"].get("stored_image")
    return _j({**{k: m[k] for k in ("id", "tier", "score", "status", "reasons", "created_at", "run_id")},
               "purchase": m["purchase"], "alert": m["alert"], "events": events,
               "crop_url": f"/matches/{m['id']}/crop" if crop else None,
               "message": message(m["status"], m["alert"])})


@router.get("")
def list_matches(status: Literal["pending", "confirmed", "rejected"] = "pending", limit: int = Query(50, ge=1, le=500),
                 tier: list[Literal["strong", "possible", "weak"]] | None = Query(None),
                 conn: psycopg.Connection = Depends(get_conn)):
    """Default queue: strong and possible only. Weak (the batch is listed for a clearly different product)
    is shown only when asked for (tier=weak, or several: tier=strong&tier=weak): it would otherwise make up
    a quarter of the queue (docs/matching.md, review items per 100 purchases)."""
    tiers = sorted(set(tier)) if tier else list(DEFAULT_TIERS)
    tier_order = "CASE m.tier WHEN 'strong' THEN 0 WHEN 'possible' THEN 1 ELSE 2 END"
    with conn.cursor(row_factory=dict_row) as cur:
        rows = cur.execute(
            f"""SELECT m.id, m.tier, m.score, m.status, m.created_at, p.product_raw AS purchase_product,
                       p.batch_raw AS purchase_batch, a.product_raw AS alert_product, a.batch_raw AS alert_batch,
                       a.kind, a.source, a.alert_month
                FROM matches m JOIN purchases p ON p.id = m.purchase_id JOIN quality_alerts a ON a.id = m.alert_id
                WHERE m.status = %s AND m.tier = ANY(%s) ORDER BY {tier_order}, m.score DESC, m.id LIMIT %s""",  # noqa: S608
            (status, tiers, limit)).fetchall()
    return {"status": status, "tiers": tiers, "count": len(rows), "matches": _j(rows)}


@router.get("/{match_id}")
def get_match(match_id: int, conn: psycopg.Connection = Depends(get_conn)):
    return _view(conn, _load(conn, match_id))


@router.get("/{match_id}/crop")
def get_crop(match_id: int, conn: psycopg.Connection = Depends(get_conn)):
    """The stored (redacted) page of the purchase. Only files under uploads/purchases/ are served."""
    m = _load(conn, match_id)
    path = m["purchase"].get("stored_image")
    if not path:
        raise HTTPException(404, "no stored page for this purchase")
    p = Path(path).resolve()
    if STORE_ROOT.resolve() not in p.parents or not p.is_file():
        raise HTTPException(404, "stored page not available")
    return FileResponse(p, media_type="image/png")


@router.post("/{match_id}/decision")
def decide(match_id: int, d: Decision, conn: psycopg.Connection = Depends(get_conn)):
    m = _load(conn, match_id, lock=True)
    allowed, new = TRANSITIONS[d.action]
    if m["status"] not in allowed:
        raise HTTPException(409, f"cannot {d.action} a {m['status']} match")
    with conn.cursor() as cur:
        cur.execute("UPDATE matches SET status = %s WHERE id = %s", (new, match_id))
        cur.execute(
            """INSERT INTO match_events (match_id, actor, action, reason, evidence_snapshot)
               SELECT m.id, %s, %s, %s,
                      jsonb_build_object('purchase', to_jsonb(p), 'alert', to_jsonb(a), 'stored_image', p.stored_image,
                                         'match', jsonb_build_object('tier', m.tier, 'score', m.score, 'reasons', m.reasons,
                                                                     'status_before', %s::text))
               FROM matches m JOIN purchases p ON p.id = m.purchase_id JOIN quality_alerts a ON a.id = m.alert_id
               WHERE m.id = %s""",
            (d.actor, EVENT[d.action], d.reason, m["status"], match_id))
    conn.commit()
    return _view(conn, _load(conn, match_id))
