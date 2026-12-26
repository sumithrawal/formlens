"""FormLens API (stages 0-3): scan -> review -> confirm -> validated entries."""
from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Literal

import psycopg
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from psycopg.types.json import Jsonb
from pydantic import BaseModel

from .db import get_conn
from .extractor import get_extractor
from .matching.api import router as matches_router
from .preprocess import BadImage, clean_image
from .purchases.api import router as purchases_router
from .review import router as review_router
from .validation import check_field_definitions, validate_answers

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

app = FastAPI(title="FormLens", version="0.1.0")
app.include_router(review_router)   # cascade: /documents (app/review.py)
app.include_router(purchases_router)   # BatchWatch: /purchases (app/purchases/api.py)
app.include_router(matches_router)   # BatchWatch: /matches (app/matching/api.py)


# ---------- request models ----------
class FieldDef(BaseModel):
    name: str
    label: str
    type: str
    required: bool = False
    options: list[str] = []
    confidence: float | None = None
    # Where the field's label sits on the template image: [x0, y0, x1, y1] in pixels. Optional;
    # the cascade (POST /documents) needs it, and GET /templates/{id} lists the fields that have one.
    label_box: list[float] | None = None


class Decision(BaseModel):
    action: Literal["correct", "edited", "rejected"]
    name: str | None = None            # only used when action == "edited"
    fields: list[FieldDef] | None = None  # only used when action == "edited"


class SubmissionIn(BaseModel):
    answers: dict[str, Any]
    source: Literal["api", "scan", "voice"] = "api"


# ---------- helpers ----------
def _get_template(conn: psycopg.Connection, template_id: uuid.UUID) -> dict[str, Any]:
    row = conn.execute("SELECT * FROM form_templates WHERE id = %s", (template_id,)).fetchone()
    if not row:
        raise HTTPException(404, "template not found")
    return row


def _public(row: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in row.items() if k != "image_embedding"}


# ---------- endpoints ----------
@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/templates/scan", status_code=201)
async def scan_form(image: UploadFile = File(...), conn: psycopg.Connection = Depends(get_conn)):
    """Upload a photo. Returns a DRAFT template for the user to review."""
    data = await image.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "image larger than 10 MB")
    try:
        png = clean_image(data)
    except BadImage as exc:
        raise HTTPException(400, str(exc)) from exc

    try:
        proposal = get_extractor().propose(png)
    except Exception as exc:  # model down, bad JSON, timeout
        raise HTTPException(502, f"could not read the form: {exc}") from exc
    if not proposal["fields"]:
        raise HTTPException(422, "no fields were detected; try a clearer photo")

    path = UPLOAD_DIR / f"{uuid.uuid4()}.png"
    path.write_bytes(png)

    version = (
        conn.execute(
            "SELECT COALESCE(MAX(version), 0) + 1 AS v FROM form_templates WHERE name = %s",
            (proposal["name"],),
        ).fetchone()["v"]
    )
    row = conn.execute(
        """INSERT INTO form_templates (name, version, status, fields, source_image)
           VALUES (%s, %s, 'draft', %s, %s) RETURNING *""",
        (proposal["name"], version, Jsonb(proposal["fields"]), str(path)),
    ).fetchone()
    return _public(row)


@app.get("/templates/{template_id}")
def get_template(template_id: uuid.UUID, conn: psycopg.Connection = Depends(get_conn)):
    """The template, plus `cascade_fields`: the fields that have a label box, in the exact shape
    POST /documents takes. `has_label_boxes` is true only when every field has one."""
    row = _public(_get_template(conn, template_id))
    boxed = [{"name": f["name"], "label": f.get("label", ""), "label_box": f["label_box"]}
             for f in row["fields"] if f.get("label_box")]
    return {**row, "cascade_fields": boxed, "has_label_boxes": bool(row["fields"]) and len(boxed) == len(row["fields"])}


@app.post("/templates/{template_id}/decision")
def decide(template_id: uuid.UUID, decision: Decision, conn: psycopg.Connection = Depends(get_conn)):
    """The review step: correct, edited, or rejected. Only drafts can be decided."""
    tpl = _get_template(conn, template_id)
    if tpl["status"] != "draft":
        raise HTTPException(409, f"template is already {tpl['status']}")

    proposed = {"name": tpl["name"], "fields": tpl["fields"]}

    if decision.action == "rejected":
        conn.execute("UPDATE form_templates SET status = 'rejected' WHERE id = %s", (template_id,))
        conn.execute(
            "INSERT INTO review_events (template_id, action, proposed) VALUES (%s, 'rejected', %s)",
            (template_id, Jsonb(proposed)),
        )
        return {"id": template_id, "status": "rejected"}

    name, fields = tpl["name"], tpl["fields"]
    if decision.action == "edited":
        if not decision.fields:
            raise HTTPException(422, "edited decisions must include the corrected fields")
        fields = [f.model_dump() for f in decision.fields]
        name = decision.name or name
        problems = check_field_definitions(fields)
        if problems:
            raise HTTPException(422, {"problems": problems})

    try:
        row = conn.execute(
            """UPDATE form_templates
               SET status = 'confirmed', name = %s, fields = %s, confirmed_at = now()
               WHERE id = %s RETURNING *""",
            (name, Jsonb(fields), template_id),
        ).fetchone()
    except psycopg.errors.UniqueViolation:
        raise HTTPException(409, "a template with this name and version already exists") from None
    conn.execute(
        "INSERT INTO review_events (template_id, action, proposed, final) VALUES (%s, %s, %s, %s)",
        (template_id, decision.action, Jsonb(proposed), Jsonb({"name": name, "fields": fields})),
    )
    return _public(row)


@app.post("/forms/{template_id}/submissions", status_code=201)
def submit(template_id: uuid.UUID, body: SubmissionIn, conn: psycopg.Connection = Depends(get_conn)):
    """Validate an entry against the template's rules, then store it."""
    tpl = _get_template(conn, template_id)
    if tpl["status"] != "confirmed":
        raise HTTPException(409, "only confirmed templates accept submissions")

    clean, errors = validate_answers(tpl["fields"], body.answers)
    if errors:
        raise HTTPException(422, {"errors": errors})

    row = conn.execute(
        """INSERT INTO submissions (template_id, answers, source)
           VALUES (%s, %s, %s) RETURNING id, template_id, answers, source, created_at""",
        (template_id, Jsonb(clean), body.source),
    ).fetchone()
    return row


@app.get("/forms/{template_id}/submissions")
def list_submissions(template_id: uuid.UUID, limit: int = 50, conn: psycopg.Connection = Depends(get_conn)):
    _get_template(conn, template_id)
    limit = max(1, min(limit, 500))
    rows = conn.execute(
        "SELECT id, answers, source, created_at FROM submissions "
        "WHERE template_id = %s ORDER BY id DESC LIMIT %s",
        (template_id, limit),
    ).fetchall()
    return {"count": len(rows), "items": rows}
