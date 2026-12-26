"""Parse the three alert sources into rows for quality_alerts. No network, no database here.

- cdsco_portal: JSON behind cdscoonline.gov.in/CDSCO/viewPublicNSQDrug (one file per month and list)
- cdsco_pdf:    CDSCO monthly NSQ / spurious alert PDFs (text layer; discontinued after June 2025)
- mh_fda:       the single HTML table on fda.maharashtra.gov.in/nsq-alerts/

Every parser returns a ParseResult: rows to insert, rows rejected (with the reason and the raw
cells, so a person can fix the list by hand), and counted warnings. A row is rejected only when
loading it would be wrong; a merely imperfect row (no batch, unreadable date) is loaded with
NULLs and counted, because a missing alert is worse than an imprecise one.
"""
from __future__ import annotations

import html as htmllib
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Callable

from app.alerts import normalise as n


@dataclass
class ParseResult:
    rows: list[dict[str, Any]] = field(default_factory=list)
    rejected: list[dict[str, Any]] = field(default_factory=list)   # {"reason", "raw"}
    warnings: Counter = field(default_factory=Counter)
    skipped: int = 0                                                  # headers, section titles
    image_pages: list[dict[str, Any]] = field(default_factory=list)  # pages with no text layer


def build_rows(result: ParseResult, *, kind: str, product: str | None, brand: str | None,
               batch: str | None, mfg: str | None, exp: str | None, manufacturer: str | None,
               reason: str | None, lab: str | None, alert_month: date | None,
               spreadsheet_source: bool = False) -> None:
    """Validate and normalise one published entry; append its row(s) or a rejection."""
    raw = {"product": product, "brand": brand, "batch": batch, "mfg": mfg, "exp": exp,
           "manufacturer": manufacturer, "reason": reason, "lab": lab}
    product_raw = n.text_clean(product)
    if not product_raw:
        result.rejected.append({"reason": "no product name", "raw": raw})
        return
    if n.batch_looks_like_date(batch):
        result.rejected.append({"reason": "batch number was turned into a date by a spreadsheet; original lost",
                                "raw": raw})
        return
    mfg_p = n.parse_month(mfg, spreadsheet_source=spreadsheet_source)
    exp_p = n.parse_month(exp, spreadsheet_source=spreadsheet_source)
    result.warnings[f"mfg_date:{mfg_p.rule}"] += 1
    result.warnings[f"exp_date:{exp_p.rule}"] += 1
    if mfg_p.value and exp_p.value and exp_p.value <= mfg_p.value:
        result.warnings["expiry not after manufacture"] += 1
    brand_raw = n.text_clean(brand)
    parts = n.split_batches(batch)
    if len(parts) > 1:
        result.warnings["several batches in one cell (one row each)"] += 1
    if not parts:
        result.warnings["no batch number (product-level alert)"] += 1
    keys = list(dict.fromkeys(k for p in parts if (k := n.batch_norm(p)))) or [None]
    for key in keys:
        result.rows.append({
            "kind": kind,
            "product_raw": product_raw,
            "product_norm": n.product_norm(product_raw, brand_raw),
            "brand_raw": brand_raw,
            "batch_raw": n.text_clean(batch),
            "batch_norm": key,
            "mfg_raw": n.text_clean(mfg), "mfg_date": mfg_p.value,
            "exp_raw": n.text_clean(exp), "exp_date": exp_p.value,
            "manufacturer": n.text_clean(manufacturer),
            "reason": n.text_clean(reason),
            "lab": n.text_clean(lab),
            "alert_month": alert_month,
        })


def _decode(data: bytes) -> str:
    # The portal declares ISO-8859-1 but sends UTF-8; try UTF-8 first.
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("latin-1")


# ---------- CDSCO portal (JSON) ----------
def parse_portal_json(data: bytes, kind: str) -> ParseResult:
    """One response of publicNsqDrugTable / filteredNsqDrugTable / ...SpuriousDrugTable."""
    result = ParseResult()
    try:
        payload = json.loads(_decode(data))
        records = payload["aaData"]
    except (ValueError, KeyError, TypeError) as exc:
        result.rejected.append({"reason": f"not a portal response ({type(exc).__name__})", "raw": _decode(data)[:200]})
        return result
    if payload.get("iTotalRecords") not in (None, len(records)):
        result.warnings["portal total differs from rows returned"] += 1
    for r in records:
        build_rows(
            result, kind=kind,
            # The NSQ tab names it str_product_name; the spurious tab product_name_from_dtl.
            product=r.get("str_product_name") or r.get("product_name_from_dtl"),
            brand=r.get("str_brand_name"), batch=r.get("str_batch_no"),
            mfg=r.get("dt_manufacturing_date"), exp=r.get("dt_expiry_date"),
            manufacturer=r.get("str_manufactured_by"), reason=r.get("str_nsq_result"),
            lab=r.get("str_reported_by_lab_or_state"),
            alert_month=n.parse_alert_month(r.get("dt_reporting_month_year")),
        )
    return result


# ---------- tables: shared by PDF and HTML ----------
# Header keyword -> column role, matched against the header text with all spaces removed
# (PDF headers wrap mid-word: "Manufact\nuring\nDate"). The first role a header matches wins.
_ROLES = [
    ("mfg", r"manufactur\w*date|dateofmanufactur|mfg"),
    ("exp", r"expiry|exp\.?date|dateofexpiry"),
    ("batch", r"batch"),
    ("manufacturer", r"manufacturedby|manufacturer"),
    ("reason", r"nsqresult|reason"),
    ("lab", r"reportedby|drawnby"),
    ("product", r"product|nameof"),
    ("serial", r"^s\.?no|^sr\.?no"),
]


def header_map(cells: list[str | None]) -> dict[str, int] | None:
    """Column index per role if this row is a table header (it names a batch column).

    Two extra keys: "_width" (cells in the header row) and "_collapsed", the same map for a
    continuation table where the header's merged cells (None) are missing: a header spanning
    3 cells on page 1 is 1 cell on page 2, so every later column shifts left.
    """
    roles: dict[str, Any] = {}
    for i, c in enumerate(cells):
        text = re.sub(r"\s+", "", (c or "")).lower()
        if not text or len(text) > 40:        # a header is short; a "Firm's reply" cell that
            continue                          # mentions "batch" and "product" is not one
        for role, pattern in _ROLES:
            if role not in roles and re.search(pattern, text):
                roles[role] = i
                break
    if not {"batch", "product"} <= roles.keys():
        return None
    kept = [i for i, c in enumerate(cells) if c is not None]
    roles["_collapsed"] = {r: kept.index(i) for r, i in roles.items() if i in kept}
    roles["_kept"] = len(kept)
    roles["_width"] = len(cells)
    # A merged header cell owns the None cells after it; text found there (a product name
    # that wrapped into a sub-column) belongs to the owner's column.
    owner, last = [], 0
    for i, c in enumerate(cells):
        last = i if c is not None else last
        owner.append(last)
    roles["_owner"] = owner
    return roles


def _cell(cells: list[str | None], roles: dict[str, Any], role: str) -> str | None:
    i = roles.get(role)
    return cells[i] if i is not None and i < len(cells) else None


Entry = tuple[list[str], dict[str, int]]          # cells, and the header map they follow


def _fold(cells: list[str], owner: list[int] | None) -> list[str]:
    """Move text from a merged header's sub-columns into the column that owns them."""
    if not owner:
        return cells
    out = list(cells)
    for k, c in enumerate(cells):
        o = owner[k] if k < len(owner) else k
        if c and o != k:
            out[o] = f"{out[o]} {c}".strip()
            out[k] = ""
    return out


def table_entries(rows: list[list[str | None]], roles: dict[str, Any] | None, result: ParseResult,
                  entries: list[Entry] | None = None) -> tuple[list[Entry], dict[str, Any] | None]:
    """Group the raw rows of one table into entries.

    A row whose serial cell is empty continues the previous entry (cells that spill onto extra
    rows, or onto the next page: pass the same `entries` list for every table of a document).
    A table with no header of its own reuses the previous header; if it is narrower by exactly
    the header's merged cells, the collapsed column map is used.
    """
    entries = [] if entries is None else entries
    active = roles                                      # the map for this table's rows
    if roles is not None and rows and len(rows[0]) != roles["_width"] \
            and len(rows[0]) == roles["_kept"] and not header_map(rows[0]):
        active = {**roles["_collapsed"], "_width": len(rows[0]), "_kept": len(rows[0]),
                  "_collapsed": roles["_collapsed"], "_owner": list(range(len(rows[0])))}
    for r in rows:
        hm = header_map([c.strip() if c is not None else None for c in r])
        if hm:
            roles = active = hm
            result.skipped += 1
            continue
        cells = _fold([(c or "").strip() for c in r], active["_owner"] if active else None)
        filled = [i for i, c in enumerate(cells) if c]
        if not filled:
            continue
        # One filled cell in the first column that is not a serial number: a section or page
        # title ("A. CDSCO/Central Laboratories"). One filled cell elsewhere: a spill-over line.
        if active is None or (len(filled) == 1 and filled[0] == 0 and not re.match(r"^\d+\.?$", cells[0])):
            result.skipped += 1
            continue
        serial = cells[active["serial"]] if "serial" in active and active["serial"] < len(cells) else cells[0]
        if re.match(r"^\d+\.?$", serial) or not entries:
            entries.append((cells, active))
        else:
            prev = entries[-1][0]
            prev.extend([""] * (len(cells) - len(prev)))
            for k, c in enumerate(cells):
                if c:
                    prev[k] = f"{prev[k]}\n{c}" if prev[k] else c
    return entries, roles


def _entries_to_rows(entries: list[Entry], result: ParseResult, *,
                     kind_of: Callable[[str | None], str], alert_month: date | None,
                     spreadsheet_source: bool = False) -> None:
    for e, roles in entries:
        if len(e) <= max(v for k, v in roles.items() if not k.startswith("_")):
            result.rejected.append({"reason": "row has fewer cells than the header", "raw": e})
            continue
        reason = _cell(e, roles, "reason")
        build_rows(result, kind=kind_of(reason), product=_cell(e, roles, "product"), brand=None,
                   batch=_cell(e, roles, "batch"), mfg=_cell(e, roles, "mfg"), exp=_cell(e, roles, "exp"),
                   manufacturer=_cell(e, roles, "manufacturer"), reason=reason, lab=_cell(e, roles, "lab"),
                   alert_month=alert_month, spreadsheet_source=spreadsheet_source)


# ---------- CDSCO monthly PDFs ----------
def pdf_kind(title: str) -> str:
    t = title.lower()
    return "spurious" if "spurious" in t and "standard quality" not in t else "nsq"


def ocr_image_page(png: bytes) -> dict[str, Any]:
    """Stage 0 (blur check, deskew) and Stage 1 (Tesseract words) of the cascade on a scanned page.

    The text is kept for a person; rows are not loaded automatically, because the cascade reads
    one value per labelled field and alert tables have no fixed template (see docs/alerts.md).
    """
    from app.cascade.ocr_stage import ocr_words
    from app.cascade.preprocess import preprocess
    pre = preprocess(png)
    info: dict[str, Any] = {"readable": pre.readable, "blur_score": round(pre.blur_score, 1)}
    if pre.readable:
        words = ocr_words(pre.gray, psm=4)                 # psm 4: columns of text, like a table
        info["words"] = len(words)
        info["text"] = " ".join(w.text for w in words)[:4000]
    return info


def parse_pdf(data: bytes, *, ocr: Callable[[bytes], dict[str, Any]] | None = ocr_image_page,
              title_hint: str | None = None) -> ParseResult:
    """Tables from a text-layer PDF (PyMuPDF find_tables); scanned pages go to `ocr`.

    title_hint: the list title from the download page, used for the month and the kind when the
    PDF's own first page has none (some spurious lists open with a page of definitions).
    """
    import pymupdf

    result = ParseResult()
    doc = pymupdf.open(stream=data, filetype="pdf")
    first_text = doc[0].get_text() if doc.page_count else ""
    title = re.sub(r"\s+", " ", first_text[:400])
    kind = pdf_kind(title)
    m = re.search(r"month\s+of\s+([A-Za-z]+\s*[-–]?\s*\d{4})", title, re.I)
    alert_month = n.parse_alert_month(m[1]) if m else None
    if alert_month is None and title_hint:
        m = re.search(r"month\s+of\s+(.{3,20}?\d{4})", title_hint, re.I)
        alert_month = n.parse_alert_month(m[1]) if m else None
        if alert_month:
            result.warnings["month taken from the download page title"] += 1
            kind = pdf_kind(title_hint)
    if alert_month is None:
        result.warnings["no month in the title"] += 1
    roles, entries = None, []
    for page in doc:
        if not page.get_text().strip():
            if not page.get_images():
                result.warnings["blank page"] += 1        # no text and no image: nothing to read
                continue
            info = {"page": page.number + 1, "images": len(page.get_images())}
            if ocr is not None:
                info |= ocr(page.get_pixmap(dpi=200).tobytes("png"))
            result.image_pages.append(info)
            continue
        for table in page.find_tables().tables:
            entries, roles = table_entries(table.extract(), roles, result, entries)
    _entries_to_rows(entries, result, kind_of=lambda _r: kind, alert_month=alert_month)
    return result


# ---------- Maharashtra FDA (HTML) ----------
def _html_rows(page: str) -> list[list[str]]:
    table = re.search(r"<table.*?</table>", page, flags=re.S | re.I)
    if not table:
        return []
    out = []
    for tr in re.findall(r"<tr.*?</tr>", table[0], flags=re.S | re.I):
        cells = re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", tr, flags=re.S | re.I)
        out.append([re.sub(r"\s+", " ", htmllib.unescape(re.sub(r"<[^>]+>", " ", c))).strip() for c in cells])
    return out


def parse_mh_html(data: bytes) -> ParseResult:
    """The Maharashtra FDA table: cumulative, no month, dates pasted from a spreadsheet."""
    result = ParseResult()
    rows = _html_rows(_decode(data))
    if not rows:
        result.rejected.append({"reason": "no table on the page", "raw": None})
        return result
    entries, roles = table_entries(rows, None, result)
    if roles is None:
        result.rejected.append({"reason": "table has no recognisable header", "raw": rows[0]})
        return result
    # One list mixes NSQ and spurious; the reason column says which ("IDENTIFICATION TEST,SPURIOUS").
    _entries_to_rows(entries, result,
                     kind_of=lambda r: "spurious" if r and "spurious" in r.lower() else "nsq",
                     alert_month=None, spreadsheet_source=True)
    return result
