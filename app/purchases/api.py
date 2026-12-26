"""POST /purchases (a photo or a PDF + its input_type), GET /purchases/{id}. Localhost only, no login
(like the rest of the app). The response never contains the original upload, only rows."""
from __future__ import annotations

import uuid
from datetime import date
from decimal import Decimal
from functools import lru_cache
from typing import Any, Callable

import psycopg
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from app.db import get_conn
from app.preprocess import BadImage
from app.routing import photo_type

from . import pipeline, store

router = APIRouter(prefix="/purchases", tags=["purchases"])
MAX_BYTES = 15 * 1024 * 1024
Reader = Callable[[bytes, str], pipeline.PurchaseRead]
PhotoRouter = Callable[[bytes, str], photo_type.Decision]


@lru_cache(maxsize=1)
def _default_reader() -> Reader:
    cfg = pipeline.load_purchase_config()
    vision = None
    if cfg.get("vision_model"):   # off by default: every upload would be a paid call
        from app.cascade.providers import load_vision_config
        from app.cascade.vision_stage import VisionStage
        vcfg = load_vision_config()
        vision = VisionStage(vcfg.model(cfg["vision_model"]), vcfg, calibrator=None)
    return lambda data, kind: pipeline.read_upload(data, kind, cfg, vision=vision)


def get_reader() -> Reader:
    return _default_reader()


def get_photo_router() -> PhotoRouter:
    """Photo type in front of the readers (app/routing/photo_type.py): shadow mode until a champion exists."""
    return photo_type.classify


def _json(v: Any) -> Any:
    if isinstance(v, Decimal):
        return float(v)
    if isinstance(v, date):
        return v.isoformat()
    if isinstance(v, uuid.UUID):
        return str(v)
    return v


def _out(row: dict[str, Any]) -> dict[str, Any]:
    return {k: _json(v) for k, v in row.items()}


@router.post("")
async def create_purchase(file: UploadFile = File(...), input_type: str = Form(...),
                          conn: psycopg.Connection = Depends(get_conn), reader: Reader = Depends(get_reader),
                          route: PhotoRouter = Depends(get_photo_router)):
    if input_type not in pipeline.INPUT_TYPES:
        raise HTTPException(422, f"input_type must be one of {list(pipeline.INPUT_TYPES)}")
    data = await file.read()
    if not data:
        raise HTTPException(400, "empty file")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "file over 15 MB")
    decision = None
    if input_type != "pdf_invoice":
        decision = route(data, input_type)
        if decision.status == "needs_user_label":
            # A champion classifier is unsure, sees "other", or disagrees with the declared type: ask, store nothing.
            return {"status": "needs_user_label", "photo_type": decision.as_dict(),
                    "advice": "Tell us what this photo shows (bill, strip or carton) and upload it again."}
        input_type = decision.input_type
    try:
        read = reader(data, input_type)
    except (BadImage, ValueError) as e:
        raise HTTPException(400, str(e)) from e
    if decision is not None:
        read.steps.insert(0, decision.step())       # stored in preprocess_steps: the shadow log
    if read.needs_retake:
        # Stage 0 could not read it: say so and why, store nothing (no row, no image), match nothing.
        return {"status": "needs_retake", "reason": read.needs_retake, "photo_sha256": read.photo_sha256,
                "input_type": read.input_type, "steps": read.steps, "latency_ms": read.latency_ms,
                "photo_type": decision.as_dict() if decision else None}
    ids = store.save(conn, read)
    # New purchases are matched against every alert at once; a failure here keeps the purchase
    # (already committed) and the next run picks it up (watermark).
    try:
        from app.matching import matcher
        matching = matcher.run(conn, "purchases")
    except Exception as e:  # noqa: BLE001
        conn.rollback()
        matching = {"error": f"{type(e).__name__}: {e}"}
    return {"status": "read", "photo_sha256": read.photo_sha256, "input_type": read.input_type, "ids": ids,
            "steps": read.steps, "qr": read.qr, "redacted_lines": read.redacted_lines,
            "cost_inr": read.cost_inr, "latency_ms": read.latency_ms,
            "purchases": [_out(store.get(conn, i)) for i in ids], "matching": matching,
            "photo_type": decision.as_dict() if decision else None}


@router.get("/{purchase_id}")
def get_purchase(purchase_id: int, conn: psycopg.Connection = Depends(get_conn)):
    row = store.get(conn, purchase_id)
    if row is None:
        raise HTTPException(404, "no such purchase")
    return _out(row)
