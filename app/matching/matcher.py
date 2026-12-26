"""Match purchases against quality_alerts. Proposes candidates only; a person decides (app/matching/api.py).

Per source row (a purchase, or a new alert):
  1. candidates: one indexed query on the other table: batch_norm exact (btree), batch_norm in the
     cheap-swap variants (btree), or batch_norm % the batch (pg_trgm GIN). Loose on purpose: the
     tiering below decides, and the eval re-tiers the same candidates under other thresholds.
  2. features per pair: exact?, trigram similarity, confusion-weighted distance, product similarity
     (pg_trgm on normalise.product_key of product_norm, and of brand_raw), expiry agreement.
  3. tier (see tier()), score, reasons -> matches (ON CONFLICT DO NOTHING) + a 'proposed' event.

Two directions, each with a watermark in matcher_runs:
  purchases: purchases with id > watermark against all alerts (after an upload)
  alerts:    alerts with id > watermark against all purchases (after each alert load)
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import psycopg
import yaml
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from app.alerts.normalise import product_key
from app.cascade.config import DEFAULT_PATH

from . import confusion

DIRECTIONS = {"purchases": ("purchases", "quality_alerts"), "alerts": ("quality_alerts", "purchases")}
TIERS = ("strong", "possible", "weak")
CANDIDATE_TRGM = 0.3        # loosest trigram similarity that becomes a candidate (the eval's grid floor)
CANDIDATE_SWAPS = 2         # cheap swaps tried as exact lookups


@dataclass(frozen=True)
class Settings:
    method: str = "confusion"          # "confusion" | "trigram": how a near (not identical) batch is judged
    max_cost: float = 0.25             # confusion: near if weighted distance <= this (0.25 = one cheap swap)
    trgm_batch: float = 0.6            # trigram: near if similarity >= this
    product_similar: float = 0.5       # product similarity >= this: similar
    product_different: float = 0.2     # < this: clearly different; between: unclear

    def __post_init__(self) -> None:
        if self.method not in ("confusion", "trigram"):
            raise ValueError("method must be confusion or trigram")
        if not 0 <= self.product_different <= self.product_similar <= 1:
            raise ValueError("need 0 <= product_different <= product_similar <= 1")


def load_settings(path: str | Path = DEFAULT_PATH) -> Settings:
    raw = (yaml.safe_load(Path(path).read_text()) or {}).get("matching") or {}
    return Settings(**{k: v for k, v in raw.items() if k in Settings.__dataclass_fields__})


# ---------- candidates and features ----------
_CANDIDATES = """
SELECT id, batch_norm, product_norm, brand_raw, exp_date, similarity(batch_norm, %(b)s) AS trgm
FROM {table}
WHERE batch_norm IS NOT NULL
  AND (batch_norm = %(b)s OR batch_norm = ANY(%(variants)s) OR batch_norm %% %(b)s)
"""
_PRODUCT_SCORES = """
SELECT greatest(similarity(p, a), word_similarity(p, a), word_similarity(a, p),
                CASE WHEN ab <> '' THEN word_similarity(ab, p) ELSE 0 END,
                CASE WHEN pb <> '' THEN word_similarity(pb, a) ELSE 0 END) AS s
FROM unnest(%s::text[], %s::text[], %s::text[], %s::text[]) WITH ORDINALITY AS t(p, a, ab, pb, i) ORDER BY i
"""


def _cur(conn: psycopg.Connection):
    return conn.cursor(row_factory=dict_row)      # whatever row factory the caller's connection uses


def set_trgm_threshold(conn: psycopg.Connection, value: float = CANDIDATE_TRGM) -> None:
    # WHY per session, not per query: % uses the GIN index only with the GUC, not with similarity() >= x.
    conn.execute("SELECT set_config('pg_trgm.similarity_threshold', %s, false)", (str(value),))


def candidates(conn: psycopg.Connection, table: str, batch: str) -> list[dict[str, Any]]:
    variants = sorted(confusion.cheap_variants(batch, CANDIDATE_SWAPS))
    with _cur(conn) as cur:
        return cur.execute(_CANDIDATES.format(table=table), {"b": batch, "variants": variants}).fetchall()


def _expiry(a, b) -> str:
    if a is None or b is None:
        return "unknown"
    return "agree" if (a.year, a.month) == (b.year, b.month) else "disagree"


def features(conn: psycopg.Connection, source: dict[str, Any], direction: str) -> list[dict[str, Any]]:
    """One dict per candidate pair: ids, batch evidence, product similarity, expiry agreement."""
    _, target = DIRECTIONS[direction]
    cands = candidates(conn, target, source["batch_norm"])
    if not cands:
        return []
    purchase_side = direction == "purchases"
    pk_src, bk_src = product_key(source["product_norm"]), product_key((source.get("brand_raw") or "").lower())
    p_keys, a_keys, ab_keys, pb_keys = [], [], [], []
    for c in cands:
        pk_c, bk_c = product_key(c["product_norm"]), product_key((c.get("brand_raw") or "").lower())
        p, a, pb, ab = (pk_src, pk_c, bk_src, bk_c) if purchase_side else (pk_c, pk_src, bk_c, bk_src)
        p_keys.append(p)
        a_keys.append(a)
        ab_keys.append(ab)
        pb_keys.append(pb)
    with _cur(conn) as cur:
        scores = [r["s"] for r in cur.execute(_PRODUCT_SCORES, (p_keys, a_keys, ab_keys, pb_keys)).fetchall()]
    out = []
    for c, s, p, a in zip(cands, scores, p_keys, a_keys):
        exact = c["batch_norm"] == source["batch_norm"]
        purchase_id, alert_id = (source["id"], c["id"]) if purchase_side else (c["id"], source["id"])
        p_batch, a_batch = (source["batch_norm"], c["batch_norm"]) if purchase_side else (c["batch_norm"], source["batch_norm"])
        out.append({
            "purchase_id": purchase_id, "alert_id": alert_id, "purchase_batch": p_batch, "alert_batch": a_batch,
            "exact": exact, "trgm": round(float(c["trgm"]), 4),
            "cost": 0.0 if exact else confusion.cost(p_batch, a_batch),
            # WHY None when the purchase has no product text: "unknown" is not "different".
            "product": round(float(s), 4) if p and a else None,
            "expiry": _expiry(source["exp_date"], c["exp_date"]),
        })
    return out


# ---------- tiers ----------
def batch_state(f: dict[str, Any], st: Settings) -> str | None:
    if f["exact"]:
        return "exact"
    if st.method == "confusion":
        return "near" if f["cost"] <= st.max_cost + 1e-9 else None
    return "near" if f["trgm"] >= st.trgm_batch else None


def product_state(f: dict[str, Any], st: Settings) -> str:
    s = f["product"]
    if s is None:
        return "unclear"
    if s >= st.product_similar:
        return "similar"
    return "different" if s < st.product_different else "unclear"


def tier(f: dict[str, Any], st: Settings) -> str | None:
    """strong   = batch exact + product similar
       possible = batch near (cheap edits up to max_cost, or trigram) + product similar, or batch exact + product
                  unclear. A near batch is never strong, however cheap: strong needs the exact listed batch.
       weak     = batch exact + product clearly different
       None     = not proposed (a near batch with an unclear or different product is too likely another batch)"""
    b, p = batch_state(f, st), product_state(f, st)
    if b == "exact":
        return {"similar": "strong", "unclear": "possible", "different": "weak"}[p]
    if b == "near" and p == "similar":
        return "possible"
    return None


def score(f: dict[str, Any], st: Settings) -> float:
    """Ordering inside a tier, 0..1: batch 0.6, product 0.3, expiry 0.1. Not a probability."""
    if f["exact"]:
        b = 1.0
    elif st.method == "confusion":
        b = max(0.0, 1.0 - f["cost"])
    else:
        b = f["trgm"]
    p = 0.5 if f["product"] is None else f["product"]
    e = {"agree": 1.0, "unknown": 0.5, "disagree": 0.0}[f["expiry"]]
    return round(0.6 * b + 0.3 * p + 0.1 * e, 4)


def reasons(f: dict[str, Any], st: Settings) -> dict[str, Any]:
    return {
        "batch": {"state": batch_state(f, st), "purchase": f["purchase_batch"], "alert": f["alert_batch"],
                  "method": st.method, "confusion_cost": f["cost"], "trigram": f["trgm"]},
        "product": {"state": product_state(f, st), "similarity": f["product"]},
        "expiry": f["expiry"],
        "thresholds": asdict(st),
    }


# ---------- runs ----------
_INSERT = """
WITH m AS (
    INSERT INTO matches (purchase_id, alert_id, tier, score, reasons, run_id)
    VALUES (%(purchase_id)s, %(alert_id)s, %(tier)s, %(score)s, %(reasons)s, %(run_id)s)
    ON CONFLICT (purchase_id, alert_id) DO NOTHING
    RETURNING id, purchase_id, alert_id
)
INSERT INTO match_events (match_id, actor, action, evidence_snapshot)
SELECT m.id, %(actor)s, 'proposed',
       jsonb_build_object('purchase', to_jsonb(p), 'alert', to_jsonb(a), 'stored_image', p.stored_image,
                          'reasons', %(reasons)s::jsonb)
FROM m JOIN purchases p ON p.id = m.purchase_id JOIN quality_alerts a ON a.id = m.alert_id
RETURNING match_id
"""


def last_watermark(conn: psycopg.Connection, direction: str) -> int:
    with _cur(conn) as cur:
        row = cur.execute("SELECT max(watermark) AS w FROM matcher_runs WHERE direction = %s AND finished_at IS NOT NULL",
                          (direction,)).fetchone()
    return int(row["w"] or 0)


def run(conn: psycopg.Connection, direction: str, settings: Settings | None = None, *, full: bool = False) -> dict[str, Any]:
    """Match the source rows above the watermark (all of them with full=True) and commit.

    Idempotent: a pair already in matches is skipped (its decision is never reset). Two runs of one
    direction cannot overlap (advisory lock), so the watermark never skips rows of a parallel run.
    """
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {list(DIRECTIONS)}")
    st = settings or load_settings()
    source, _ = DIRECTIONS[direction]
    conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (f"batchwatch-matcher-{direction}",))
    set_trgm_threshold(conn)
    wm_from = 0 if full else last_watermark(conn, direction)
    with _cur(conn) as cur:
        hi = cur.execute(f"SELECT coalesce(max(id), 0) AS hi FROM {source}").fetchone()["hi"]  # noqa: S608
        run_id = cur.execute("INSERT INTO matcher_runs (direction, watermark_from, settings) VALUES (%s, %s, %s) "
                             "RETURNING id", (direction, wm_from, Jsonb(asdict(st)))).fetchone()["id"]
        rows = cur.execute(f"SELECT id, batch_norm, product_norm, brand_raw, exp_date FROM {source} "  # noqa: S608
                           "WHERE id > %s AND id <= %s AND batch_norm IS NOT NULL ORDER BY id", (wm_from, hi)).fetchall()
    counts = {"source_rows": len(rows), "candidates": 0, "proposed": 0, "already": 0, **{t: 0 for t in TIERS}}
    actor = f"matcher:run {run_id}"
    for src in rows:
        for f in features(conn, src, direction):
            counts["candidates"] += 1
            t = tier(f, st)
            if t is None:
                continue
            why = reasons(f, st)
            got = conn.execute(_INSERT, {"purchase_id": f["purchase_id"], "alert_id": f["alert_id"], "tier": t,
                                         "score": score(f, st), "reasons": Jsonb(why), "run_id": run_id,
                                         "actor": actor}).fetchone()
            if got is None:
                counts["already"] += 1
            else:
                counts["proposed"] += 1
                counts[t] += 1
    conn.execute("UPDATE matcher_runs SET watermark = %s, counts = %s, finished_at = now() WHERE id = %s",
                 (hi, Jsonb(counts), run_id))
    conn.commit()
    return {"run_id": run_id, "direction": direction, "watermark_from": wm_from, "watermark": hi, **counts}


def summary_line(r: dict[str, Any]) -> str:
    return json.dumps({k: r[k] for k in ("direction", "watermark_from", "watermark", "source_rows", "proposed",
                                         "already", *TIERS)})
