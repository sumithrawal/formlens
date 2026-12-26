"""One upload -> purchase rows. QR first, then Stage 0 additions, Stage A (bills), Stage 1, Stage 2.

    bill / strip / carton photo:
      clean -> QR decode (on the cleaned photo: highlight masking would erase a QR's white border)
            -> Stage 0 additions per input type (perspective / deskew / highlight mask / CLAHE)
            -> bills: redact patient and doctor lines; Stage A (registered pharmacy layout)
            -> Stage 1: Tesseract lines + rules (bill header + items table; label panel)
            -> Stage 2 (only if purchases.vision_model is set) for fields still missing
    pdf_invoice: text layer -> header rules + find_tables items (read_path "table");
                 a scanned PDF page is rendered and treated as a bill photo.

A URL in a QR code is stored in qr_url and NEVER fetched (no network client exists here).
Nothing in this module normalises a batch, a product or a date itself: every value goes through
app/alerts/normalise.py, the same functions the alert lists use.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
import yaml

from app.alerts import normalise as n
from app.cascade.config import DEFAULT_PATH
from app.cascade.preprocess import preprocess_photo
from app.preprocess import clean_image

from . import qr as qrmod
from . import read_text as rt

INPUT_TYPES = ("bill", "strip", "carton", "pdf_invoice")
ITEM_FIELDS = ("product", "batch", "mfg", "exp", "qty", "mrp")
HEADER_FIELDS = ("pharmacy_name", "pharmacy_licence", "invoice_no", "purchase_date")

# What Stage 2 is asked for (only when a model is configured). Labels are what a person would
# look for on the pack; "items" asks for the whole table as JSON text in one field.
VISION_LABEL_FIELDS = [
    {"name": "product", "label": "product / brand name (largest text)"},
    {"name": "batch", "label": "batch number (B.No., Batch, Lot)"},
    {"name": "mfg", "label": "manufacturing date (Mfg, Mfd, DOM) exactly as printed"},
    {"name": "exp", "label": "expiry date (Exp, Use before) exactly as printed"},
    {"name": "mrp", "label": "M.R.P. in rupees, number only"},
]
VISION_BILL_FIELDS = [
    {"name": "pharmacy_name", "label": "pharmacy (shop) name"},
    {"name": "pharmacy_licence", "label": "drug licence number (D.L. No.)"},
    {"name": "invoice_no", "label": "bill or invoice number"},
    {"name": "purchase_date", "label": "bill date, exactly as printed"},
    {"name": "items", "label": "every medicine line as a JSON array of objects with keys product, batch, "
                               "exp, qty, mrp (strings, exactly as printed). Do not include patient or doctor names"},
]


class VisionLike(Protocol):
    model: str

    def run(self, image_png: bytes, fields: list[dict[str, Any]]) -> list[Any]: ...


@dataclass
class PurchaseRead:
    photo_sha256: str
    input_type: str
    rows: list[dict[str, Any]]                       # one per medicine, ready for store.insert
    steps: list[str] = field(default_factory=list)
    qr: dict[str, Any] | None = None
    redacted_lines: int = 0
    template_id: str | None = None
    template_zone: str | None = None
    cost_inr: float = 0.0
    latency_ms: int = 0
    redacted_png: bytes | None = None                # what gets stored (never the original)
    # Set when Stage 0 cannot read the photo (and no QR code was decoded): the API answers needs_retake
    # with this reason and stores nothing. A rejected photo is never turned into a silent "no match".
    needs_retake: dict[str, Any] | None = None


RETAKE_ADVICE = ("The photo is too blurry to read the batch number. Hold the phone steady (rest your elbows), "
                 "fill the frame with the printed batch and expiry, use even light without glare, and take it again.")


def load_purchase_config(path: str | Path = DEFAULT_PATH) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text()).get("purchases", {})


# ---------- turning reads into rows ----------
def _row(item: dict[str, rt.Read], header: dict[str, rt.Read], input_type: str) -> dict[str, Any]:
    """Raw + normalised columns from field reads. Normalisation: app/alerts/normalise.py only."""
    def raw(name: str, src: dict[str, rt.Read]) -> str | None:
        r = src.get(name)
        return None if r is None else (r.raw if r.raw is not None else str(r.value))

    product_raw = raw("product", item)
    batch_raw = raw("batch", item)
    mfg_raw, exp_raw = raw("mfg", item), raw("exp", item)
    paths = {k: v.path for k, v in item.items()}
    batch_path = paths.get("batch")
    row = {
        "input_type": input_type,
        "product_raw": product_raw,
        "product_norm": n.product_norm(product_raw, raw("brand", item)) or None if product_raw else None,
        "brand_raw": raw("brand", item),
        "batch_raw": batch_raw,
        "batch_norm": n.batch_norm(batch_raw),
        "mfg_raw": mfg_raw, "mfg_date": n.parse_month(mfg_raw).value if mfg_raw else None,
        "exp_raw": exp_raw, "exp_date": n.parse_month(exp_raw).value if exp_raw else None,
        "mrp": item["mrp"].value if "mrp" in item else None,
        "qty": item["qty"].value if "qty" in item else None,
        "pharmacy_name": raw("pharmacy_name", header),
        "pharmacy_licence": raw("pharmacy_licence", header),
        "invoice_no": raw("invoice_no", header),
        "purchase_date": header["purchase_date"].value if "purchase_date" in header else None,
        # the row's path is how its batch (the matching key) was read; no batch -> a person must
        "read_path": batch_path if batch_path else "manual",
        "field_confidence": {k: v.as_meta() for k, v in {**header, **item}.items()},
    }
    return row


def _qr_reads(read: qrmod.QrRead | None) -> dict[str, rt.Read]:
    """QR fields as reads. Confidence 1.0: a decoded QR is error-corrected, either right or unread."""
    if read is None or read.kind != "fields":
        return {}
    f, out = read.fields, {}
    for name, key in (("product", "product"), ("brand", "brand"), ("batch", "batch")):
        if f.get(key):
            out[name] = rt.Read(f[key], f[key], 1.0, "qr")
    for name in ("mfg", "exp"):
        v = f.get(name)
        if v:
            p = n.parse_gs1_date(v) if re.fullmatch(r"\d{6}", v) else n.parse_month(v)
            if p.value:
                # store a raw form the shared month parser reads back (GS1 YYMMDD -> MM/YYYY)
                raw = f"{p.value:%m/%Y}" if p.rule == "gs1_yymmdd" else v
                out[name] = rt.Read(p.value, raw, 1.0, "qr")
    return out


# ---------- Stage 2 (optional) ----------
def _vision_fill(vision: VisionLike | None, png: bytes, item: dict[str, rt.Read],
                 wanted: list[dict[str, Any]]) -> tuple[dict[str, rt.Read], float]:
    todo = [f for f in wanted if f["name"] not in item]
    if vision is None or not todo:
        return item, 0.0
    results = vision.run(png, todo)
    cost = sum(r.cost_inr for r in results)
    out = dict(item)
    for r in results:
        if r.value is None or r.error:
            continue
        v: Any = r.value
        if r.field in ("mfg", "exp") and n.parse_month(v).value is None:
            continue
        if r.field == "mrp":
            v = rt._parse_money(str(v))
            if v is None:
                continue
        if r.field == "batch" and not n.batch_norm(v):
            continue
        val = n.batch_norm(v) if r.field == "batch" else (n.parse_month(v).value if r.field in ("mfg", "exp") else v)
        out[r.field] = rt.Read(val, str(r.value), r.confidence, "vision")
    return out, cost


def _vision_bill(vision: VisionLike | None, png: bytes, header: dict[str, rt.Read],
                 items: list[dict[str, rt.Read]]) -> tuple[dict[str, rt.Read], list[dict[str, rt.Read]], float]:
    """Stage 2 for a bill: only when OCR found no item rows, or missed a header field."""
    if vision is None:
        return header, items, 0.0
    todo = [f for f in VISION_BILL_FIELDS if (f["name"] == "items" and not items) or
            (f["name"] != "items" and f["name"] not in header)]
    if not todo:
        return header, items, 0.0
    results = {r.field: r for r in vision.run(png, todo)}
    cost = sum(r.cost_inr for r in results.values())
    header = dict(header)
    for name in HEADER_FIELDS:
        r = results.get(name)
        if r and r.value and not r.error:
            if name == "purchase_date":
                p = n.parse_bill_date(r.value)
                if p.value:
                    header[name] = rt.Read(p.value, r.value, r.confidence, "vision")
            else:
                header[name] = rt.Read(r.value, r.value, r.confidence, "vision")
    if (r := results.get("items")) and r.value and not r.error and not items:
        try:
            rows = json.loads(r.value)
        except ValueError:
            rows = []
        for it in rows if isinstance(rows, list) else []:
            if not isinstance(it, dict) or not it.get("product"):
                continue
            row = {"product": rt.Read(str(it["product"]), str(it["product"]), r.confidence, "vision")}
            if (b := it.get("batch")) and n.batch_norm(str(b)):
                row["batch"] = rt.Read(n.batch_norm(str(b)), str(b), r.confidence, "vision")
            if (e := it.get("exp")) and (p := n.parse_month(str(e))).value:
                row["exp"] = rt.Read(p.value, str(e), r.confidence, "vision")
            if (q := it.get("qty")) and (v := rt._parse_qty(str(q))) is not None:
                row["qty"] = rt.Read(v, str(q), r.confidence, "vision")
            if (m := it.get("mrp")) and (v := rt._parse_money(str(m))) is not None:
                row["mrp"] = rt.Read(v, str(m), r.confidence, "vision")
            items.append(row)
    return header, items, cost


# ---------- photos ----------
def read_photo(data: bytes, input_type: str, cfg: dict[str, Any], *, vision: VisionLike | None = None,
               memory: Any = None) -> PurchaseRead:
    t0 = time.perf_counter()
    sha = hashlib.sha256(data).hexdigest()
    cleaned = cv2.imdecode(np.frombuffer(clean_image(data), np.uint8), cv2.IMREAD_GRAYSCALE)
    reads = qrmod.decode(cleaned)
    code = qrmod.best(reads)
    prep = preprocess_photo(data, input_type, cfg.get("preprocess", {}), cfg.get("blur_threshold", 100.0))
    steps = [f"qr: {code.kind} ({code.decoder})" if code else "qr: none found", *prep.steps]
    res = PurchaseRead(sha, input_type, [], steps, qrmod.as_dict(code))
    qr_items = _qr_reads(code)
    gray, cost = prep.gray, 0.0
    if not prep.readable and not qr_items:
        thr = float(cfg.get("blur_threshold", 100.0))
        res.needs_retake = {"reason": "blur", "blur_score": round(float(prep.blur_score), 1), "blur_threshold": thr,
                            "advice": RETAKE_ADVICE}
        res.latency_ms = int((time.perf_counter() - t0) * 1000)
        return res
    elif input_type == "bill":
        lines = rt.ocr_lines(gray) if prep.readable else []
        header, items, table_y = rt.read_bill(lines)
        gray, res.redacted_lines = rt.redact_people(gray, lines, table_y)
        steps.append(f"redact {res.redacted_lines} line(s)")
        if memory is not None:
            # Stage A: which registered pharmacy layout is this? A reuse hit supplies the shop's
            # fixed header fields (name, licence) where OCR missed them.
            hit = memory.match(_png(gray))
            res.template_id, res.template_zone = hit.template_id, hit.zone
            steps.append(f"stage_a: {hit.zone}" + (f" {hit.distance:.4f}" if hit.distance is not None else ""))
            if hit.zone == "reuse":
                for k, v in hit.defaults.items():
                    header.setdefault(k, rt.Read(v, v, 1.0, "template"))
        png = _png(gray)
        header, items, cost = _vision_bill(vision, png, header, items)
        res.rows = [_row(it, header, input_type) for it in items] or [{**_row({}, header, input_type)}]
    else:
        lines = rt.ocr_lines(gray) if prep.readable else []
        item = {**rt.read_label(lines), **qr_items}        # QR wins over OCR where both read a field
        item, cost = _vision_fill(vision, _png(gray), item, VISION_LABEL_FIELDS)
        res.rows = [_row(item, {}, input_type)]
    url = code.url if code else None
    for i, r in enumerate(res.rows):
        r.update(line_no=i + 1, qr_url=url, qr_payload=code.raw if code else None,
                 preprocess_steps=steps, template_id=res.template_id)
    res.cost_inr = cost
    res.redacted_png = _png(gray)
    res.latency_ms = int((time.perf_counter() - t0) * 1000)
    return res


def _png(gray: np.ndarray) -> bytes:
    return cv2.imencode(".png", gray)[1].tobytes()


# ---------- PDF invoices ----------
_PDF_ROLES = [("batch", r"batch|b\.?no|lot"), ("exp", r"exp"), ("mfg", r"mfg|mfd"), ("qty", r"qty|quantity|qnty"),
              ("mrp", r"m\.?r\.?p|rate|price"), ("product", r"product|item|description|particulars|medicine|name")]


def read_pdf(data: bytes, cfg: dict[str, Any], *, vision: VisionLike | None = None, memory: Any = None) -> PurchaseRead:
    import pymupdf
    t0 = time.perf_counter()
    sha = hashlib.sha256(data).hexdigest()
    doc = pymupdf.open(stream=data, filetype="pdf")
    if not any(p.get_text().strip() for p in doc):
        # a scanned invoice: render page 1 and read it like a bill photo
        res = read_photo(doc[0].get_pixmap(dpi=200).tobytes("png"), "bill", cfg, vision=vision, memory=memory)
        res.photo_sha256, res.input_type = sha, "pdf_invoice"
        res.steps.insert(0, "pdf: no text layer, rendered at 200 dpi")
        for r in res.rows:
            r["input_type"] = "pdf_invoice"
        return res
    text_lines = [ln for p in doc for ln in p.get_text().splitlines() if ln.strip()]
    header: dict[str, rt.Read] = {}
    for ln in text_lines:
        for name, rx in rt._HEADER_FIELDS.items():
            if name not in header and (m := rx.search(ln)):
                raw = m[1].strip()
                if name == "purchase_date":
                    if (p := n.parse_bill_date(raw)).value:
                        header[name] = rt.Read(p.value, raw, 1.0, "table")
                else:
                    header[name] = rt.Read(raw, raw, 1.0, "table")
    if text_lines and not rt._PERSON.match(text_lines[0]):
        header["pharmacy_name"] = rt.Read(text_lines[0].strip(), text_lines[0].strip(), 0.9, "table")
    items: list[dict[str, rt.Read]] = []
    for page in doc:
        for table in page.find_tables().tables:
            rows = table.extract()
            if not rows:
                continue
            roles: dict[str, int] = {}
            for i, c in enumerate(rows[0]):
                h = (c or "").strip().lower()
                for role, rx in _PDF_ROLES:
                    if role not in roles and re.search(rx, h):
                        roles[role] = i
                        break
            if "product" not in roles:
                continue
            for r in rows[1:]:
                cell = {k: (r[i] or "").strip() for k, i in roles.items() if i < len(r)}
                if not cell.get("product"):
                    continue
                it = {"product": rt.Read(cell["product"], cell["product"], 1.0, "table")}
                if (b := cell.get("batch")) and n.batch_norm(b):
                    it["batch"] = rt.Read(n.batch_norm(b), b, 1.0, "table")
                for d in ("exp", "mfg"):
                    if (v := cell.get(d)) and (p := n.parse_month(v)).value:
                        it[d] = rt.Read(p.value, v, 1.0, "table")
                if (q := cell.get("qty")) and (v := rt._parse_qty(q)) is not None:
                    it["qty"] = rt.Read(v, q, 1.0, "table")
                if (m := cell.get("mrp")) and (v := rt._parse_money(m)) is not None:
                    it["mrp"] = rt.Read(v, m, 1.0, "table")
                items.append(it)
    steps = ["pdf: text layer", f"find_tables: {len(items)} item row(s)"]
    res = PurchaseRead(sha, "pdf_invoice", [_row(it, header, "pdf_invoice") for it in items]
                       or [_row({}, header, "pdf_invoice")], steps)
    for i, r in enumerate(res.rows):
        r.update(line_no=i + 1, qr_url=None, qr_payload=None, preprocess_steps=steps, template_id=None)
    res.latency_ms = int((time.perf_counter() - t0) * 1000)
    return res


def read_upload(data: bytes, input_type: str, cfg: dict[str, Any] | None = None, **kw) -> PurchaseRead:
    if input_type not in INPUT_TYPES:
        raise ValueError(f"input_type must be one of {INPUT_TYPES}")
    cfg = load_purchase_config() if cfg is None else cfg
    if input_type == "pdf_invoice" or data[:4] == b"%PDF":
        if data[:4] != b"%PDF":
            raise ValueError("pdf_invoice needs a PDF file")
        return read_pdf(data, cfg, **kw)
    return read_photo(data, input_type, cfg, **kw)


__all__ = ["INPUT_TYPES", "PurchaseRead", "load_purchase_config", "read_photo", "read_pdf", "read_upload"]
