"""QR first: read the pack's code before any OCR. Never fetch a URL found in it.

Schedule H2 (Drugs Rules 1945; G.S.R. 823(E), 17 Nov 2022) makes the code carry: unique product
identification code, proper/generic name, brand name, manufacturer name and address, batch,
manufacturing date, expiry date and manufacturing licence number. It does NOT fix a payload
format (the product code follows the maker's own SOP), so three shapes are handled:
  - GS1 element strings: (01) GTIN, (10) batch, (11) mfg YYMMDD, (17) expiry YYMMDD, (21) serial
  - "key: value" text, one field per line (or separated by | or ;), or a JSON object
  - a URL (often a maker's verification page): kept in qr_url, never opened
Sources: docs/purchases.md, "QR codes".
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

try:  # fallback decoder; needs the zbar system library (apt libzbar0t64)
    from pyzbar import pyzbar as _pyzbar
except Exception:  # pragma: no cover - depends on the system library
    _pyzbar = None

FIELDS = ("upic", "gtin", "product", "brand", "manufacturer", "batch", "mfg", "exp", "licence", "serial")

# Normalised key (lower case, letters and digits only) -> field. Exact matches only: "mfg"
# (a date) and "mfgby" (a maker) and "mfglicno" (a licence) must not be confused.
_KEYS = {
    "upic": "upic", "uniqueproductidentificationcode": "upic", "uniqueproductcode": "upic",
    "productcode": "upic", "uid": "upic", "upc": "upic",
    "gtin": "gtin",
    "genericname": "product", "propername": "product", "properandgenericname": "product",
    "product": "product", "productname": "product", "name": "product", "drug": "product", "drugname": "product",
    "brand": "brand", "brandname": "brand",
    "manufacturer": "manufacturer", "mfr": "manufacturer", "mfdby": "manufacturer", "mfgby": "manufacturer",
    "manufacturedby": "manufacturer", "manufactureraddress": "manufacturer",
    "nameandaddressofthemanufacturer": "manufacturer",
    "batch": "batch", "batchno": "batch", "batchnumber": "batch", "bno": "batch", "lot": "batch", "lotno": "batch",
    "mfg": "mfg", "mfd": "mfg", "mfgdate": "mfg", "mfddate": "mfg", "dom": "mfg", "dateofmanufacture": "mfg",
    "dateofmanufacturing": "mfg", "manufacturingdate": "mfg",
    "exp": "exp", "expiry": "exp", "expdate": "exp", "expirydate": "exp", "dateofexpiry": "exp", "useby": "exp",
    "usebefore": "exp",
    "licence": "licence", "license": "licence", "mfglic": "licence", "mfglicno": "licence", "mlno": "licence",
    "manufacturinglicencenumber": "licence", "manufacturinglicenseno": "licence", "manufacturinglicenceno": "licence",
    "licno": "licence", "mfglicenceno": "licence",
    "serial": "serial", "serialno": "serial", "sno": "serial",
}
_GS = "\x1d"                                          # FNC1 / group separator in raw GS1 strings
_GS1_FIXED = {"01": 14, "11": 6, "17": 6}             # application identifiers with a fixed length
_GS1_VAR = {"10": "batch", "21": "serial", "240": "upic"}
_URL = re.compile(r"(https?://\S+|www\.\S+)", re.I)


@dataclass
class QrRead:
    raw: str
    decoder: str                                      # "opencv" | "pyzbar"
    kind: str                                         # "fields" | "url" | "text"
    fields: dict[str, str] = field(default_factory=dict)
    url: str | None = None


def _key(k: str) -> str | None:
    return _KEYS.get(re.sub(r"[^a-z0-9]", "", k.lower()))


def parse_gs1(text: str) -> dict[str, str] | None:
    """GS1 element string, with brackets "(01)…(10)…" or raw with FNC1 separators."""
    out: dict[str, str] = {}
    if text.startswith("("):
        parts = re.findall(r"\((\d{2,4})\)([^(]*)", text)
        if not parts:
            return None
        for ai, val in parts:
            out[_ai_name(ai)] = val.strip()
        return out if {"gtin", "batch"} & out.keys() else None
    s = text.lstrip("]Q3d2C1")                        # symbology prefixes some scanners add
    if not re.match(r"^(01\d{14}|10|11\d{6}|17\d{6})", s):
        return None
    i = 0
    while i < len(s):
        ai = s[i:i + 2] if s[i:i + 2] in _GS1_FIXED or s[i:i + 2] in _GS1_VAR else s[i:i + 3]
        if ai in _GS1_FIXED:
            n = _GS1_FIXED[ai]
            out[_ai_name(ai)] = s[i + len(ai):i + len(ai) + n]
            i += len(ai) + n
        elif ai in _GS1_VAR:
            end = s.find(_GS, i)
            end = len(s) if end < 0 else end
            out[_ai_name(ai)] = s[i + len(ai):end]
            i = end + 1
        else:
            return out or None                          # an AI we do not know: stop, keep what we have
    return out if {"gtin", "batch"} & out.keys() else None


def _ai_name(ai: str) -> str:
    return {"01": "gtin", "11": "mfg", "17": "exp"}.get(ai) or _GS1_VAR.get(ai) or f"ai_{ai}"


def parse_key_values(text: str) -> dict[str, str]:
    """'Batch No: AB123' lines (or | / ; separated), or a JSON object with such keys."""
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return {f: str(v).strip() for k, v in data.items() if (f := _key(str(k))) and v not in (None, "")}
    except ValueError:
        pass
    out: dict[str, str] = {}
    for part in re.split(r"[\n|;]+", text):
        m = re.match(r"\s*([A-Za-z][A-Za-z .&/]{0,45}?)\s*[:=]\s*(.+?)\s*$", part)
        if m and (f := _key(m[1])) and f not in out:
            out[f] = m[2]
    return out


def parse_payload(raw: str, decoder: str = "opencv") -> QrRead:
    text = raw.strip()
    gs1 = parse_gs1(text)
    if gs1:
        return QrRead(raw, decoder, "fields", {k: v for k, v in gs1.items() if v})
    kv = parse_key_values(text)
    url = m[1] if (m := _URL.search(text)) else None
    if len(kv) >= 2:                                   # one stray "x: y" is not a structured payload
        return QrRead(raw, decoder, "fields", kv, url)
    if url:
        return QrRead(raw, decoder, "url", {}, url)
    return QrRead(raw, decoder, "text")


def decode(gray: np.ndarray) -> list[QrRead]:
    """Every QR payload on the image. OpenCV first (no system library), pyzbar if it finds none."""
    texts: list[tuple[str, str]] = []
    det = cv2.QRCodeDetector()
    for img in (gray, cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)):
        try:
            ok, decoded, _pts, _ = det.detectAndDecodeMulti(img)
        except cv2.error:
            ok, decoded = False, ()
        found = [t for t in (decoded or ()) if t] if ok else []
        if not found:
            t, _pts, _ = det.detectAndDecode(img)
            found = [t] if t else []
        if found:
            texts = [(t, "opencv") for t in found]
            break
    if not texts and _pyzbar is not None:
        texts = [(s.data.decode("utf-8", "replace"), "pyzbar") for s in _pyzbar.decode(gray)
                 if s.type == "QRCODE"]
    seen, out = set(), []
    for t, d in texts:
        if t not in seen:
            seen.add(t)
            out.append(parse_payload(t, d))
    return out


def best(reads: list[QrRead]) -> QrRead | None:
    """The most useful code on a pack: one with fields beats a URL beats plain text."""
    order = {"fields": 0, "url": 1, "text": 2}
    return min(reads, key=lambda r: (order[r.kind], -len(r.fields))) if reads else None


def as_dict(read: QrRead | None) -> dict[str, Any] | None:
    return None if read is None else {"kind": read.kind, "decoder": read.decoder, "fields": read.fields, "url": read.url}
