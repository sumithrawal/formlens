"""Write purchase rows. Batch / product / date normalisation is imported from the alert module, so a
purchase and an alert with the same printed batch always get the same batch_norm (the join key).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import psycopg
from psycopg.types.json import Jsonb

# WHY: one normaliser for both tables. tests/test_purchases_store.py checks these are the same objects.
from app.alerts.normalise import batch_norm, parse_month, product_norm

from .pipeline import PurchaseRead

STORE_DIR = Path("uploads/purchases")   # redacted pages only; uploads/ is git-ignored
COLUMNS = ("photo_sha256", "line_no", "input_type", "product_raw", "product_norm", "brand_raw", "batch_raw",
           "batch_norm", "mfg_raw", "mfg_date", "exp_raw", "exp_date", "mrp", "qty", "pharmacy_name",
           "pharmacy_licence", "invoice_no", "purchase_date", "read_path", "field_confidence", "qr_url",
           "qr_payload", "template_id", "preprocess_steps", "cost_inr", "latency_ms", "stored_image")
JSON_COLS = {"field_confidence", "preprocess_steps"}


def renormalise(row: dict[str, Any]) -> dict[str, Any]:
    """Recompute every *_norm / *_date column from its raw text with the shared functions, so a row
    can never carry a normalised value the alert side would compute differently."""
    out = dict(row)
    out["batch_norm"] = batch_norm(row.get("batch_raw"))
    out["product_norm"] = product_norm(row["product_raw"], row.get("brand_raw")) or None if row.get("product_raw") else None
    for raw, col in (("mfg_raw", "mfg_date"), ("exp_raw", "exp_date")):
        out[col] = parse_month(row[raw]).value if row.get(raw) else None
    return out


def save(conn: psycopg.Connection, read: PurchaseRead, store_dir: Path = STORE_DIR) -> list[int]:
    """Insert all rows of one upload; re-uploading the same file returns the existing ids."""
    stored = None
    if read.redacted_png is not None:
        store_dir.mkdir(parents=True, exist_ok=True)
        stored = store_dir / f"{read.photo_sha256}.png"
        stored.write_bytes(read.redacted_png)
    ids = []
    for r in read.rows:
        row = renormalise({**r, "photo_sha256": read.photo_sha256, "cost_inr": read.cost_inr if r["line_no"] == 1 else 0,
                           "latency_ms": read.latency_ms, "stored_image": str(stored) if stored else None})
        vals = [Jsonb(row.get(c)) if c in JSON_COLS else row.get(c) for c in COLUMNS]
        got = conn.execute(
            f"INSERT INTO purchases ({', '.join(COLUMNS)}) VALUES ({', '.join(['%s'] * len(COLUMNS))}) "
            "ON CONFLICT (photo_sha256, line_no) DO NOTHING RETURNING id", vals).fetchone()
        if got is None:
            got = conn.execute("SELECT id FROM purchases WHERE photo_sha256 = %s AND line_no = %s",
                               (read.photo_sha256, row["line_no"])).fetchone()
        ids.append(got["id"] if isinstance(got, dict) else got[0])   # get_conn uses dict rows
    conn.commit()
    return ids


def get(conn: psycopg.Connection, purchase_id: int) -> dict[str, Any] | None:
    cur = conn.execute("SELECT * FROM purchases WHERE id = %s", (purchase_id,))
    row = cur.fetchone()
    if row is None or isinstance(row, dict):
        return row
    return dict(zip([d.name for d in cur.description], row))
