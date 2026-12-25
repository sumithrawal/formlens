"""Cascade API: submit a scan, read every field with its confidence, and let a person review.

    POST /documents                               image + field list -> runs the cascade, stores attempts
    GET  /documents/{id}/fields                   every field: status, colour, confidence, reason
    POST /documents/{id}/fields/{name}/review     a named person confirms or corrects one field

The rule this module enforces: a field becomes final only when a machine stage accepted it
(calibrated confidence >= threshold) or a named person reviewed it. A below-threshold value is
returned as `suggested_value`, never as `value`, and there is no endpoint that accepts it without
a reviewer. Every answer and every review is a row in extraction_attempts (append-only).

Colours (docs/reviewer-guide.md): green = accepted by the machine, blue = set by a person,
amber = needs review with a suggested value, red = needs review with no value.
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, Protocol

import psycopg
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from psycopg.types.json import Jsonb
from pydantic import BaseModel, Field, ValidationError, field_validator

from .cascade.config import load_config
from .cascade.store import save_attempts
from .db import get_conn
from .preprocess import BadImage

router = APIRouter()
UPLOADS = Path("uploads")
MAX_BYTES = 10 * 1024 * 1024


class FieldIn(BaseModel):
    name: str = Field(min_length=1)
    label: str = ""
    label_box: list[float] = Field(min_length=4, max_length=4)   # x0, y0, x1, y1 on the original image


class ReviewIn(BaseModel):
    action: Literal["confirm", "correct"]       # confirm = the suggested value is right; correct = type it
    reviewer: str = Field(min_length=1, max_length=200)
    value: str | None = None

    @field_validator("reviewer")
    @classmethod
    def _named(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("a review needs the reviewer's name")
        return v.strip()


class Runner(Protocol):
    """Runs the cascade on one page. Returns (DocumentRun, ocr_threshold, vision_threshold)."""
    def __call__(self, image: bytes, fields: list[dict[str, Any]]) -> tuple[Any, float, float]: ...


@lru_cache(maxsize=1)
def _default_runner() -> Runner:
    """Stage 0 + 1 (+ Stage 2 when a model with a key is configured), calibrators from the registry."""
    from .cascade import registry
    from .cascade.cascade import run_document
    from .cascade.ocr_stage import OcrStage
    from .cascade.vision_stage import VisionStage, load_vision_config
    cfg, vcfg = load_config(), load_vision_config()
    ocr_cal, _ = registry.load_champion(registry.OCR)
    ocr = OcrStage(calibrator=ocr_cal)
    vision = None
    spec = next((m for m in vcfg.models if m.enabled and m.has_key()), None)
    if spec is not None:
        vis_cal, _ = registry.load_champion(registry.vision_name(spec.id))
        vision = VisionStage(spec, vcfg, calibrator=vis_cal)

    def run(image: bytes, fields: list[dict[str, Any]]):
        return run_document(image, fields, ocr, cfg.threshold, vision, cfg.blur_threshold), cfg.threshold, cfg.threshold
    return run


def get_runner() -> Runner:
    return _default_runner()


def _threshold(raw: dict[str, Any] | None) -> float | None:
    raw = raw or {}
    t = raw.get("threshold", raw.get("stage2_threshold"))
    return float(t) if t is not None else None


def field_view(attempts: list[dict[str, Any]]) -> dict[str, Any]:
    """One field's state from its attempts (oldest first). Pure: tested without a database."""
    accepted = [a for a in attempts if a["accepted"]]
    machine = [a for a in attempts if a["stage"] != "human"]
    last = machine[-1] if machine else None
    if accepted:
        a = accepted[-1]
        if a["stage"] == "human":
            who = (a["raw"] or {}).get("reviewer", "a person")
            colour, reason = "blue", f"set by {who} ({(a['raw'] or {}).get('action', 'review')})"
        else:
            t = _threshold(a["raw"])
            colour = "green"
            reason = (f"{a['stage']} confidence {a['confidence']:.2f} is at or above the threshold {t:.2f}"
                      if t is not None else f"{a['stage']} confidence {a['confidence']:.2f} cleared the threshold")
        return {"status": "final", "colour": colour, "value": a["value"], "suggested_value": None,
                "confidence": a["confidence"], "stage": a["stage"], "model": a["model"], "reason": reason,
                "attempt_id": a["id"]}
    if last is not None and last["value"] not in (None, "") and not last["error"]:
        t = _threshold(last["raw"])
        reason = (f"{last['stage']} confidence {last['confidence']:.2f} is below the threshold {t:.2f}"
                  if t is not None else f"{last['stage']} confidence {last['confidence']:.2f} is below the threshold")
        colour = "amber"
    else:
        err = last["error"] if last else None
        reason = {"unreadable": "the page was too blurred to read", None: "no value was found"}.get(
            err, f"the reading failed ({err})")
        colour = "red"
    return {"status": "needs_review", "colour": colour, "value": None,
            "suggested_value": last["value"] if colour == "amber" else None,
            "confidence": last["confidence"] if last else 0.0, "stage": last["stage"] if last else None,
            "model": last["model"] if last else None, "reason": reason, "attempt_id": last["id"] if last else None}


def document_view(conn: psycopg.Connection, document_id: int) -> dict[str, Any]:
    doc = conn.execute("SELECT id, status FROM documents WHERE id = %s", (document_id,)).fetchone()
    if not doc:
        raise HTTPException(404, "document not found")
    rows = conn.execute(
        """SELECT id, field_name, stage, value, confidence, accepted, model, error, raw
           FROM extraction_attempts WHERE document_id = %s ORDER BY created_at, id""", (document_id,)).fetchall()
    by_field: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_field.setdefault(r["field_name"], []).append(r)
    fields = [{"name": n, **field_view(a)} for n, a in by_field.items()]
    open_ = sum(f["status"] == "needs_review" for f in fields)
    return {"document_id": doc["id"], "status": doc["status"],
            "summary": {"fields": len(fields), "final": len(fields) - open_, "needs_review": open_},
            "fields": fields}


def _set_status(conn: psycopg.Connection, document_id: int) -> None:
    v = document_view(conn, document_id)
    status = "done" if v["summary"]["needs_review"] == 0 and v["summary"]["fields"] else "needs_review"
    conn.execute("UPDATE documents SET status = %s WHERE id = %s", (status, document_id))


@router.post("/documents", status_code=201)
async def submit_document(image: UploadFile = File(...), fields: str = Form(...),
                          conn: psycopg.Connection = Depends(get_conn), runner: Runner = Depends(get_runner)):
    """Run the cascade on one page and store every attempt. `fields`: JSON list of {name, label, label_box}."""
    data = await image.read()
    if not data or len(data) > MAX_BYTES:
        raise HTTPException(413 if data else 400, "image must be 1 byte to 10 MB")
    try:
        parsed = [FieldIn(**f).model_dump() for f in json.loads(fields)]
    except (json.JSONDecodeError, TypeError, ValidationError) as e:
        raise HTTPException(422, f"fields must be a JSON list of {{name, label, label_box}}: {e}") from None
    if not parsed or len({f["name"] for f in parsed}) != len(parsed):
        raise HTTPException(422, "fields must be a non-empty list with unique names")
    try:
        run, t1, t2 = runner(data, parsed)
    except BadImage as e:
        raise HTTPException(400, str(e)) from None
    UPLOADS.mkdir(exist_ok=True)
    path = UPLOADS / f"{hashlib.sha256(data).hexdigest()}{Path(image.filename or '').suffix or '.png'}"
    path.write_bytes(data)
    doc = conn.execute(
        """INSERT INTO documents (image_path) VALUES (%s)
           ON CONFLICT (image_path) DO UPDATE SET image_path = EXCLUDED.image_path RETURNING id""",
        (str(path),)).fetchone()
    ocr = list(run.ocr.values())
    if not run.readable:     # no stage could read the page: one 'unreadable' attempt per field, to a person
        from .cascade.types import FieldResult
        ocr = [FieldResult(f["name"], None, 0.0, 0.0, "ocr", "tesseract", error="unreadable") for f in parsed]
    save_attempts(conn, doc["id"], ocr, t1, {"threshold": t1})
    save_attempts(conn, doc["id"], list(run.vision.values()), t2, {"threshold": t2})
    _set_status(conn, doc["id"])
    return document_view(conn, doc["id"])


@router.get("/documents/{document_id}/fields")
def get_fields(document_id: int, conn: psycopg.Connection = Depends(get_conn)):
    return document_view(conn, document_id)


@router.post("/documents/{document_id}/fields/{name}/review", status_code=201)
def review_field(document_id: int, name: str, body: ReviewIn, conn: psycopg.Connection = Depends(get_conn)):
    """A named person makes one field final. Appends a 'human' attempt; nothing is overwritten."""
    from .cascade.vision_stage import load_vision_config
    view = document_view(conn, document_id)
    f = next((x for x in view["fields"] if x["name"] == name), None)
    if f is None:
        raise HTTPException(404, "field not found on this document")
    if body.action == "confirm":
        value = f["suggested_value"] if f["status"] == "needs_review" else f["value"]
        if value in (None, ""):
            raise HTTPException(422, "nothing to confirm: this field has no value; use action 'correct' with a value")
    else:
        if body.value is None or not body.value.strip():
            raise HTTPException(422, "action 'correct' needs a value")
        value = body.value.strip()
    conn.execute(
        """INSERT INTO extraction_attempts (document_id, field_name, stage, value, confidence, accepted, cost_inr,
                                            model, raw)
           VALUES (%s, %s, 'human', %s, 1.0, true, %s, 'human', %s)""",
        (document_id, name, value, load_vision_config().human_review_inr_per_field,
         Jsonb({"reviewer": body.reviewer, "action": body.action, "replaces_attempt_id": f["attempt_id"]})))
    _set_status(conn, document_id)
    return next(x for x in document_view(conn, document_id)["fields"] if x["name"] == name)
