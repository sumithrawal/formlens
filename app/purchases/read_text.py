"""Stage 1 for purchases: Tesseract lines + rules. No label boxes needed (cold bills, strips).

Confidences are Tesseract word confidences averaged over the value's words: RAW, not
calibrated (no labelled purchases yet), and stored with calibrated=false.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import pytesseract

from app.alerts import normalise as n

Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class Word:
    text: str
    conf: float
    box: Box


@dataclass
class Line:
    words: list[Word]

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)

    @property
    def box(self) -> Box:
        return (min(w.box[0] for w in self.words), min(w.box[1] for w in self.words),
                max(w.box[2] for w in self.words), max(w.box[3] for w in self.words))

    @property
    def height(self) -> float:
        return float(np.median([w.box[3] - w.box[1] for w in self.words]))

    @property
    def conf(self) -> float:
        return float(np.mean([w.conf for w in self.words]))


@dataclass(frozen=True)
class Read:
    value: Any
    raw: str | None
    confidence: float
    path: str = "ocr"

    def as_meta(self) -> dict[str, Any]:
        return {"path": self.path, "confidence": round(self.confidence, 3), "calibrated": False}


def ocr_lines(gray: np.ndarray, psm: int = 4) -> list[Line]:
    """Words grouped into Tesseract's lines, top to bottom. psm 4: a single column of text of
    variable sizes, which keeps a bill's table row on one line."""
    d = pytesseract.image_to_data(gray, config=f"--psm {psm}", output_type=pytesseract.Output.DICT)
    groups: dict[tuple[int, int, int], list[Word]] = {}
    for i, t in enumerate(d["text"]):
        if t.strip() and float(d["conf"][i]) >= 0:
            key = (d["block_num"][i], d["par_num"][i], d["line_num"][i])
            x, y, w, h = d["left"][i], d["top"][i], d["width"][i], d["height"][i]
            groups.setdefault(key, []).append(Word(t.strip(), float(d["conf"][i]) / 100, (x, y, x + w, y + h)))
    lines = [Line(sorted(ws, key=lambda w: w.box[0])) for ws in groups.values()]
    return sorted(lines, key=lambda ln: ln.box[1])


def _conf(words: list[Word]) -> float:
    return float(np.mean([w.conf for w in words])) if words else 0.0


# ---------- privacy ----------
_PERSON = re.compile(r"^\s*(?:patient|pt\.?\s*name|name\s+of\s+(?:the\s+)?patient|customer|cust\.?\s*name|"
                     r"dr\.?\s|doctor|prescribed\s+by|ref(?:erred)?\.?\s*by|consultant)", re.I)


def redact_people(gray: np.ndarray, lines: list[Line], until_y: int | None = None) -> tuple[np.ndarray, int]:
    """Black out lines that name a patient or doctor ("Patient: …", "Dr. …", "Ref. by …").

    Only above `until_y` (the items table), because "Dr." inside the table is usually a maker
    ("Dr. Reddy's"). Returns the redacted copy and how many lines were blacked out.
    """
    out, count = gray.copy(), 0
    for ln in lines:
        x0, y0, x1, y1 = ln.box
        if until_y is not None and y0 >= until_y:
            continue
        if _PERSON.match(ln.text):
            pad = max(4, int(0.2 * (y1 - y0)))
            cv2.rectangle(out, (max(0, x0 - pad), max(0, y0 - pad)), (out.shape[1] - 1, y1 + pad), 0, -1)
            count += 1
    return out, count


# ---------- strips and cartons ----------
_BATCH = re.compile(r"\b(?:b\.?\s*no|batch(?:\s*no)?|lot(?:\s*no)?)\b\.?\s*[:.\-]?\s*([A-Za-z0-9][A-Za-z0-9\-/.]*)", re.I)
_MFG = re.compile(r"\b(?:mfd|mfg|d\.?o\.?m|manufactured|mfg\.?\s*date|mfd\.?\s*date)\b\.?\s*(?:date|on)?\s*[:.\-]?\s*(.+)$", re.I)
_EXP = re.compile(r"\b(?:exp|expiry|use\s+before|best\s+before)\b\.?\s*(?:date)?\s*[:.\-]?\s*(.+)$", re.I)
_MRP = re.compile(r"\bm\.?\s*r\.?\s*p\.?\b.*?(\d+(?:[.,]\d{1,2})?)\s*(?:/-)?", re.I)
_DATE_TOKEN = re.compile(r"[A-Za-z]{3,9}[\s\-/.']*\d{2,4}|\d{1,2}\s*[/\-.]\s*\d{2,4}")
_KEYWORDS = re.compile(r"\b(b\.?\s*no|batch|lot|mfd|mfg|exp|expiry|m\.?r\.?p|rs\.?|price|incl|taxes|mfd\.?\s*by|"
                       r"manufactured|marketed|lic|store|keep|dosage|schedule|warning)\b", re.I)


def _value_words(line: Line, start_char: int) -> list[Word]:
    """Words of `line` whose text starts at or after character offset start_char."""
    out, pos = [], 0
    for w in line.words:
        if pos >= start_char - 1:
            out.append(w)
        pos += len(w.text) + 1
    return out


def _date_from(line: Line, m: re.Match) -> Read | None:
    tok = _DATE_TOKEN.search(m[1])
    if not tok:
        return None
    p = n.parse_month(tok[0])
    if p.value is None:
        return None
    return Read(p.value, tok[0].strip(), _conf(_value_words(line, m.start(1) + tok.start())))


def read_label(lines: list[Line]) -> dict[str, Read]:
    """Batch, mfg, expiry, MRP and product from a strip's or carton's printed panel."""
    out: dict[str, Read] = {}
    for ln in lines:
        t = ln.text
        if "batch" not in out and (m := _BATCH.search(t)):
            raw = m[1].strip(".:")
            if n.batch_norm(raw):
                out["batch"] = Read(n.batch_norm(raw), raw, _conf(_value_words(ln, m.start(1))))
        if "mfg" not in out and not re.search(r"\bby\b", t, re.I) and (m := _MFG.search(t)):
            if r := _date_from(ln, m):
                out["mfg"] = r
        if "exp" not in out and (m := _EXP.search(t)):
            if r := _date_from(ln, m):
                out["exp"] = r
        if "mrp" not in out and (m := _MRP.search(t)):
            out["mrp"] = Read(float(m[1].replace(",", ".")), m[1], _conf(_value_words(ln, m.start(1))))
    # Product: the tallest line that is not a keyword line and has real words in it.
    cands = [ln for ln in lines if not _KEYWORDS.search(ln.text) and len(re.findall(r"[A-Za-z]{3,}", ln.text)) >= 1]
    if cands:
        top = max(cands, key=lambda ln: ln.height)
        out["product"] = Read(top.text, top.text, top.conf * 0.8)   # 0.8: picking the line is itself a guess
    return out


# ---------- bills ----------
_COLS = {
    "product": {"product", "item", "items", "description", "particulars", "medicine", "name", "drug"},
    "batch": {"batch", "b.no", "b.no.", "lot", "batch.no"},
    "exp": {"exp", "exp.", "expiry", "exp.date"},
    "qty": {"qty", "qty.", "quantity", "qnty"},
    "mrp": {"mrp", "m.r.p", "m.r.p.", "rate", "price"},
}
_HEADER_FIELDS = {
    "pharmacy_licence": re.compile(
        r"\b(?:d\.?\s*l\.?|drug\s*lic(?:en[cs]e)?|lic(?:en[cs]e)?)\s*(?:no\.?)?\s*[:.\-]\s*(\S.*)$", re.I),
    "invoice_no": re.compile(r"\b(?:bill|invoice|inv|cash\s*memo)\s*(?:no\.?|number|#)\s*[:.\-]?\s*([A-Za-z0-9\-/]+)", re.I),
    "purchase_date": re.compile(r"\bdate\s*[:.\-]?\s*(\d{1,2}\s*[/\-.]\s*\d{1,2}\s*[/\-.]\s*\d{2,4})", re.I),
}


def _col_of(word: str) -> str | None:
    w = word.lower().strip(":")
    return next((c for c, names in _COLS.items() if w in names), None)


def find_table_header(lines: list[Line]) -> tuple[int, dict[str, int]] | None:
    """(line index, column -> left x) of the first line naming at least 3 item columns."""
    for i, ln in enumerate(lines):
        cols: dict[str, int] = {}
        for w in ln.words:
            c = _col_of(w.text)
            if c and c not in cols:
                cols[c] = w.box[0]
        if len(cols) >= 3 and "product" in cols:
            return i, cols
    return None


def _parse_qty(s: str) -> float | None:
    m = re.search(r"\d+(?:\.\d+)?", s)
    return float(m[0]) if m and float(m[0]) > 0 else None


def _parse_money(s: str) -> float | None:
    m = re.search(r"\d+(?:[.,]\d{1,2})?", s.replace(" ", ""))
    return float(m[0].replace(",", ".")) if m else None


def read_bill(lines: list[Line]) -> tuple[dict[str, Read], list[dict[str, Read]], int | None]:
    """Header fields, item rows, and the y where the items table starts (for redaction)."""
    header: dict[str, Read] = {}
    found = find_table_header(lines)
    table_y = lines[found[0]].box[1] if found else None
    top = [ln for ln in lines if table_y is None or ln.box[1] < table_y]
    for ln in top:
        for name, rx in _HEADER_FIELDS.items():
            if name not in header and (m := rx.search(ln.text)):
                raw = m[1].strip()
                if name == "purchase_date":
                    p = n.parse_bill_date(raw)
                    if p.value is None:
                        continue
                    header[name] = Read(p.value, raw, _conf(_value_words(ln, m.start(1))))
                else:
                    header[name] = Read(raw, raw, _conf(_value_words(ln, m.start(1))))
    names = [ln for ln in top if re.search(r"[A-Za-z]{3,}", ln.text) and not _PERSON.match(ln.text)
             and not any(rx.search(ln.text) for rx in _HEADER_FIELDS.values())]
    if names:   # the shop name: the biggest text at the top
        big = max(names[:4], key=lambda ln: ln.height)
        header["pharmacy_name"] = Read(big.text, big.text, big.conf * 0.8)
    items: list[dict[str, Read]] = []
    if not found:
        return header, items, None
    idx, cols = found
    order = sorted(cols.items(), key=lambda kv: kv[1])
    for ln in lines[idx + 1:]:
        if re.search(r"\b(total|grand|net\s+amount|amount\s+payable|discount|gst|cgst|sgst)\b", ln.text, re.I):
            break
        cells: dict[str, list[Word]] = {}
        for w in ln.words:
            # a word belongs to the right-most column whose title starts left of it (left-aligned columns)
            col = order[0][0]
            for c, x in order:
                if w.box[0] >= x - 12:
                    col = c
            cells.setdefault(col, []).append(w)
        text = {c: " ".join(w.text for w in ws) for c, ws in cells.items()}
        if not text.get("product") or not re.search(r"[A-Za-z]{3,}", text["product"]):
            continue
        row: dict[str, Read] = {"product": Read(text["product"], text["product"], _conf(cells["product"]))}
        if (b := text.get("batch")) and n.batch_norm(b):
            row["batch"] = Read(n.batch_norm(b), b, _conf(cells["batch"]))
        if (e := text.get("exp")) and (p := n.parse_month(e)).value:
            row["exp"] = Read(p.value, e, _conf(cells["exp"]))
        if (q := text.get("qty")) and (v := _parse_qty(q)) is not None:
            row["qty"] = Read(v, q, _conf(cells["qty"]))
        if (mr := text.get("mrp")) and (v := _parse_money(mr)) is not None:
            row["mrp"] = Read(v, mr, _conf(cells["mrp"]))
        items.append(row)
    return header, items, table_y
