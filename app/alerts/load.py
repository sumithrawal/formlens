"""Load cached alert files (data/alerts/raw/<source>/...) into quality_alerts, with a report.

A file is either downloaded by scripts/fetch_alerts.py (it then has a `<name>.meta.json`
sidecar with url and fetch time) or put there by hand. Hand-placed files are first-class:
the source comes from the folder name, fetched_at from the file's modification time.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psycopg

from app.alerts import sources

SOURCES = ("cdsco_portal", "cdsco_pdf", "mh_fda")
SUFFIXES = {".json": "json", ".pdf": "pdf", ".html": "html", ".htm": "html"}

_INSERT = """
INSERT INTO quality_alerts
    (kind, product_raw, product_norm, brand_raw, batch_raw, batch_norm, mfg_raw, mfg_date,
     exp_raw, exp_date, manufacturer, reason, lab, source, source_url, alert_month,
     fetched_at, raw_sha256)
VALUES
    (%(kind)s, %(product_raw)s, %(product_norm)s, %(brand_raw)s, %(batch_raw)s, %(batch_norm)s,
     %(mfg_raw)s, %(mfg_date)s, %(exp_raw)s, %(exp_date)s, %(manufacturer)s, %(reason)s, %(lab)s,
     %(source)s, %(source_url)s, %(alert_month)s, %(fetched_at)s, %(raw_sha256)s)
ON CONFLICT ON CONSTRAINT quality_alerts_natural_key DO NOTHING
RETURNING id
"""


def meta_path(path: Path) -> Path:
    return path.with_name(path.name + ".meta.json")


def read_meta(path: Path) -> dict[str, Any]:
    mp = meta_path(path)
    meta = json.loads(mp.read_text()) if mp.exists() else {}
    meta.setdefault("fetched_at", datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat())
    meta.setdefault("url", None)
    return meta


def discover(root: Path) -> list[tuple[str, Path]]:
    """(source, file) for every alert file under root/<source>/, in a stable order."""
    found = []
    for source in SOURCES:
        for p in sorted((root / source).rglob("*")):
            if p.is_file() and p.suffix.lower() in SUFFIXES and not p.name.endswith(".meta.json"):
                found.append((source, p))
    return found


def parse_file(source: str, path: Path, meta: dict[str, Any], ocr=sources.ocr_image_page) -> sources.ParseResult:
    data = path.read_bytes()
    fmt = SUFFIXES[path.suffix.lower()]
    if source == "cdsco_portal" and fmt == "json":
        kind = meta.get("kind") or ("spurious" if "spurious" in path.name.lower() else "nsq")
        return sources.parse_portal_json(data, kind)
    if source == "cdsco_pdf" and fmt == "pdf":
        return sources.parse_pdf(data, ocr=ocr, title_hint=meta.get("title"))
    if source == "mh_fda" and fmt == "html":
        return sources.parse_mh_html(data)
    res = sources.ParseResult()
    res.rejected.append({"reason": f"a .{fmt} file is not a {source} format", "raw": path.name})
    return res


def insert_rows(conn: psycopg.Connection, rows: list[dict[str, Any]]) -> int:
    """Insert; rows already present (same natural key) are skipped. Returns rows added."""
    added = 0
    with conn.cursor() as cur:
        for row in rows:
            cur.execute(_INSERT, row)
            added += cur.fetchone() is not None
    return added


def load_files(conn: psycopg.Connection, files: list[tuple[str, Path]], ocr=sources.ocr_image_page) -> dict[str, Any]:
    """Parse and insert every file, one transaction per file. Returns the run report."""
    report: dict[str, Any] = {"run_at": datetime.now(timezone.utc).isoformat(), "files": []}
    for source, path in files:
        meta = read_meta(path)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        res = parse_file(source, path, meta, ocr=ocr)
        rows = [{**r, "source": source, "source_url": meta["url"], "fetched_at": meta["fetched_at"],
                 "raw_sha256": sha} for r in res.rows]
        with conn.transaction():
            added = insert_rows(conn, rows)
        report["files"].append({
            "source": source, "file": str(path), "sha256": sha, "url": meta["url"],
            "rows_parsed": len(rows), "rows_loaded": added, "already_present": len(rows) - added,
            "rejected": len(res.rejected),
            "rejected_by_reason": dict(Counter(r["reason"] for r in res.rejected)),
            "rejected_rows": res.rejected[:50],
            "skipped_non_data_rows": res.skipped,
            "warnings": dict(sorted(res.warnings.items())),
            "image_pages": res.image_pages,
        })
    totals: dict[str, Counter] = {}
    for f in report["files"]:
        t = totals.setdefault(f["source"], Counter())
        t.update({"files": 1, "rows_parsed": f["rows_parsed"], "rows_loaded": f["rows_loaded"],
                  "already_present": f["already_present"], "rejected": f["rejected"],
                  "image_pages": len(f["image_pages"])})
    report["totals"] = {s: dict(c) for s, c in totals.items()}
    return report


def report_markdown(report: dict[str, Any]) -> str:
    lines = [f"# Alert load {report['run_at']}", "",
             "| source | files | rows parsed | loaded | already present | rejected | image pages |",
             "|---|---|---|---|---|---|---|"]
    for s, t in report["totals"].items():
        lines.append(f"| {s} | {t.get('files', 0)} | {t.get('rows_parsed', 0)} | {t.get('rows_loaded', 0)} | "
                     f"{t.get('already_present', 0)} | {t.get('rejected', 0)} | {t.get('image_pages', 0)} |")
    reasons: Counter = Counter()
    warnings: Counter = Counter()
    for f in report["files"]:
        reasons.update(f["rejected_by_reason"])
        warnings.update(f["warnings"])
    lines += ["", "## Rejected rows, by reason", ""]
    lines += [f"- {r}: {c}" for r, c in reasons.most_common()] or ["- none"]
    lines += ["", "## Warnings (rows loaded, but check)", ""]
    lines += [f"- {w}: {c}" for w, c in warnings.most_common() if not w.endswith((":mon_year", ":mm_yyyy"))] or ["- none"]
    pages = [(f["file"], p) for f in report["files"] for p in f["image_pages"]]
    if pages:
        lines += ["", "## Scanned pages (not loaded; a person reads them)", ""]
        lines += [f"- {Path(fp).name} page {p['page']}: readable={p.get('readable')}, "
                  f"{p.get('words', 0)} words OCR'd" for fp, p in pages]
    return "\n".join(lines) + "\n"


def write_report(report: dict[str, Any], folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    stamp = report["run_at"].replace(":", "").replace("-", "")[:15]
    (folder / f"load_{stamp}.json").write_text(json.dumps(report, indent=2, default=str))
    md = folder / f"load_{stamp}.md"
    md.write_text(report_markdown(report))
    return md
