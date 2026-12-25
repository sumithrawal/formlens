"""Write stage results to extraction_attempts (the audit trail)."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import psycopg
from psycopg.types.json import Jsonb

from .types import FieldResult


def save_attempts(conn: psycopg.Connection, document_id: int, results: Sequence[FieldResult],
                  threshold: float, extra_raw: dict[str, Any] | None = None) -> int:
    """Insert one row per result. accepted = the routing decision under this threshold."""
    rows = [
        (document_id, r.field, r.stage, None if r.value is None else str(r.value), r.confidence,
         r.is_resolved(threshold), r.cost_inr, r.model or r.stage, r.error,
         Jsonb({**(r.raw or {}), **(extra_raw or {})}), r.created_at)
        for r in results
    ]
    with conn.cursor() as cur:
        cur.executemany(
            """INSERT INTO extraction_attempts
               (document_id, field_name, stage, value, confidence, accepted, cost_inr,
                model, error, raw, created_at)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
            rows,
        )
    return len(rows)
