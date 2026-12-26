"""Planted purchases for the matching eval, built from REAL quality_alerts rows, in schema bw_planted.

    python -m scripts.build_planted_set            # (re)build bw_planted
    python -m scripts.build_planted_set --drop     # remove it

Nothing touches the real tables. bw_planted gets its own copies of quality_alerts (same ids),
purchases, matches, match_events and matcher_runs, made by running migrations 004-006 inside
it; the matcher's SQL is unqualified, so `SET search_path = bw_planted, public` points it there.
scripts/run_matching_eval.py drops the schema when it is done.

Per alert group (alert rows sharing a batch_norm; the split is by group, so the PDF and portal copies
of one alert never straddle validation and test):
  positive        a purchase of the listed batch with realistic damage, one of:
                  clean | ocr_swap (one 0/O, 1/I, 5/S, 8/B, 2/Z, 6/G swap) | ocr_swap2 | punct (separators
                  dropped or added) | brand (brand name instead of the generic) | no_expiry |
                  leading_zero (the bill prints the zero that the portal dropped; real cases only)
  hard_edit       the same product, a batch one ordinary edit away (e.g. the next batch off the line),
                  not on any list: must NOT be strong/possible
  other_product   the listed batch number on an unrelated product (makers reuse numbers): weak at most
  hard_2swap      the same product, a batch TWO cheap swaps (0/O, 1/I, 5/S, 8/B, 2/Z, 6/G) from the listed
                  one, itself on no list and not one swap from any listed batch: what max_cost 0.5 risks
                  calling "possible". Drawn from its own random stream, so every other row is as in Phase 10.
  easy            a listed product with a fresh batch number nowhere near any list entry
"""
from __future__ import annotations

import argparse
import hashlib
import random
import re
from collections import defaultdict
from pathlib import Path

import psycopg
from psycopg.types.json import Jsonb

from app.alerts.normalise import batch_norm, product_key, split_batches
from app.db import database_url
from app.matching.confusion import _PARTNERS, cheap_variants

SCHEMA = "bw_planted"
MIGRATIONS = [Path("db/migrations") / f for f in ("004_quality_alerts.sql", "005_purchases.sql", "006_matches.sql")]
DAMAGES = ["clean", "ocr_swap", "ocr_swap", "ocr_swap2", "punct", "brand", "no_expiry", "clean", "ocr_swap", "punct",
           "brand", "no_expiry"]
_DIGIT_NEXT = {str(d): str((d + 1) % 10) for d in range(10)}
_SAFE_LETTERS = "ACDEFHJKMNPRTUVWXY"          # letters with no cheap partner


def split_of(key: str) -> str:
    return "validation" if int(hashlib.sha256(key.encode()).hexdigest(), 16) % 2 == 0 else "test"


def ocr_swap(raw: str, rng: random.Random, n: int = 1) -> str | None:
    pos = [i for i, c in enumerate(raw.upper()) if c in _PARTNERS]
    if len(pos) < n:
        return None
    s = list(raw.upper())
    for i in rng.sample(pos, n):
        s[i] = rng.choice(_PARTNERS[s[i]])
    return "".join(s)


def punct(raw: str, rng: random.Random) -> str:
    if re.search(r"[^A-Za-z0-9]", raw):
        return re.sub(r"[^A-Za-z0-9]", "", raw)
    i = rng.randint(1, max(1, len(raw) - 1))
    return raw[:i] + rng.choice(["-", " ", "/"]) + raw[i:]


def brand_variant(product_raw: str, brand_raw: str | None) -> str:
    m = re.search(r"\(([^()]{3,40})\)", product_raw)
    b = (brand_raw or "").strip(" ()") or (m[1] if m else "")
    if b:
        return f"{b.upper()} TAB"
    s = re.sub(r"\b(?:I\.?P\.?|USP|BP)\b", "", product_raw, flags=re.I)
    s = re.sub(r"\bTablets?\b", "TAB", s, flags=re.I)
    s = re.sub(r"\bCapsules?\b", "CAP", s, flags=re.I)
    s = re.sub(r"\bInjection\b", "INJ", s, flags=re.I)
    return re.sub(r"\s+", " ", re.sub(r"(\d)\s+mg", r"\1MG", s, flags=re.I)).strip().upper()


def one_edit(key: str, rng: random.Random) -> str:
    """An ordinary (not cheap) substitution: the last digit +1, else a letter with no OCR partner."""
    digits = [i for i, c in enumerate(key) if c.isdigit()]
    s = list(key)
    if digits:
        i = digits[-1] if rng.random() < 0.7 else rng.choice(digits)
        s[i] = _DIGIT_NEXT[s[i]]
    else:
        i = rng.randrange(len(s))
        s[i] = rng.choice([c for c in _SAFE_LETTERS if c != s[i]])
    return "".join(s)


def far_from(key: str, alert_keys: set[str]) -> bool:
    """Not on any list, and no list entry is one cheap swap (or two) away."""
    return key not in alert_keys and not (cheap_variants(key) & alert_keys)


def fresh_batch(rng: random.Random, template: str) -> str:
    return "".join(rng.choice("0123456789") if c.isdigit() else rng.choice(_SAFE_LETTERS) if c.isalpha() else c
                   for c in template)


def create_schema(conn: psycopg.Connection, schema: str = SCHEMA, copy_alerts: bool = True) -> None:
    """A private copy of tables 004-006 in `schema` (search_path points there afterwards). copy_alerts=False
    leaves quality_alerts empty, for a caller that loads its own (the CI fixture list)."""
    conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
    conn.execute(f"CREATE SCHEMA {schema}")
    conn.execute(f"SET search_path = {schema}, public")
    for m in MIGRATIONS:
        conn.execute(m.read_text())
    if copy_alerts:
        conn.execute(f"INSERT INTO {schema}.quality_alerts SELECT * FROM public.quality_alerts")
        conn.execute(f"SELECT setval('{schema}.quality_alerts_id_seq', (SELECT max(id) FROM {schema}.quality_alerts))")
    conn.execute(f"""CREATE TABLE {schema}.truth (
        purchase_id bigint PRIMARY KEY, split text NOT NULL, kind text NOT NULL, damage text,
        source_alert_id bigint, truth_alert_ids bigint[] NOT NULL DEFAULT '{{}}')""")


def build(conn: psycopg.Connection, seed: int = 10, max_groups: int | None = None) -> dict[str, int]:
    create_schema(conn)
    insert(conn, plan(conn, seed, max_groups), seed)
    conn.commit()
    return dict(conn.execute("SELECT split || ':' || kind, count(*) FROM truth GROUP BY 1 ORDER BY 1").fetchall())


def plan(conn: psycopg.Connection, seed: int = 10, max_groups: int | None = None, *, damages: list[str] = DAMAGES,
         only_split: str | None = None) -> list[dict]:
    """The planted purchases (dicts) from the quality_alerts on the search_path. With only_split, groups of the
    other split are skipped and max_groups counts groups of this split only (the e2e eval renders test only)."""
    rng = random.Random(seed)
    rng2 = random.Random(seed * 1000 + 2)               # hard_2swap only: keeps the Phase 10 rows identical
    rows = conn.execute("""SELECT id, product_raw, product_norm, brand_raw, batch_raw, batch_norm, exp_date, source
                           FROM quality_alerts WHERE batch_norm IS NOT NULL AND length(batch_norm) >= 4
                           ORDER BY id""").fetchall()
    alert_keys = {r[0] for r in conn.execute("SELECT batch_norm FROM quality_alerts WHERE batch_norm IS NOT NULL")}
    groups: dict[str, list[tuple]] = defaultdict(list)
    for r in rows:
        groups[r[5]].append(r)
    keys = sorted(groups)
    rng.shuffle(keys)
    if only_split:
        keys = [k for k in keys if split_of(k) == only_split]
    if max_groups:
        keys = keys[:max_groups]
    all_products = [(r[1], r[2], r[3]) for r in rows]
    purchases: list[dict] = []

    def add(split, kind, damage, src, truth, product_raw, brand_raw, batch_raw, exp_date):
        purchases.append({"split": split, "kind": kind, "damage": damage, "src": src, "truth": truth,
                          "product_raw": product_raw, "brand_raw": brand_raw, "batch_raw": batch_raw,
                          "exp_date": exp_date})

    for gi, key in enumerate(keys):
        g = groups[key]
        split = split_of(key)
        # where the group has a copy with a leading zero (a PDF) and one without (the portal), plant the
        # bill on the copy without it: the real case the zero-dropping in batch_norm is for
        nonzero = [r for r in g if r[4] and not r[4].strip().startswith("0")]
        rep = rng.choice(nonzero) if nonzero and len(nonzero) < len(g) else rng.choice(g)
        rid, product_raw, pnorm, brand_raw, batch_raw, _, exp_date, _ = rep
        if batch_norm(batch_raw) != key:     # a cell with several batches ("A, B"): the bill prints this one
            batch_raw = next((part for part in split_batches(batch_raw) if batch_norm(part) == key), key)
        words = {w for w in product_key(pnorm).split() if len(w) >= 4}
        # truth: every row of the group about the same product (the PDF and the portal copy of one alert)
        truth = [r[0] for r in g if words & set(product_key(r[2]).split()) or r[0] == rid]
        zero_rows = [r for r in g if r[4] and r[4].strip().startswith("0") and r[0] in truth]
        damage = damages[gi % len(damages)]
        b_raw, p_raw, exp = batch_raw, product_raw, exp_date
        if zero_rows and not batch_raw.strip().startswith("0"):
            damage, b_raw = "leading_zero", zero_rows[0][4]
        elif damage == "ocr_swap":
            b_raw = ocr_swap(batch_raw, rng) or punct(batch_raw, rng)
            damage = "ocr_swap" if b_raw != batch_raw and batch_norm(b_raw) != key else "punct"
        elif damage == "ocr_swap2":
            b_raw = ocr_swap(batch_raw, rng, 2)
            if b_raw is None:
                b_raw, damage = punct(batch_raw, rng), "punct"
        elif damage == "punct":
            b_raw = punct(batch_raw, rng)
        elif damage == "brand":
            p_raw = brand_variant(product_raw, brand_raw)
        elif damage == "no_expiry":
            exp = None
        add(split, "positive", damage, rid, truth, p_raw, None, b_raw, exp)
        if gi % 2 == 0:                                   # hard negative: same product, next batch
            for _ in range(5):
                k = one_edit(key, rng)
                if far_from(k, alert_keys):
                    add(split, "hard_edit", None, rid, [], product_raw, None, k, exp_date)
                    break
        if gi % 4 == 1:                                   # hard negative: same number, unrelated product
            for _ in range(20):
                op_raw, op_norm, _ = rng.choice(all_products)
                if not (words & set(product_key(op_norm).split())):
                    add(split, "other_product", None, rid, [], op_raw, None, batch_raw, None)
                    break
        if gi % 2 == 1:                                   # hard negative: same product, two cheap swaps away
            for _ in range(10):
                k = ocr_swap(batch_raw, rng2, 2)
                kn = batch_norm(k) if k else None
                if kn and kn not in alert_keys and not (cheap_variants(kn, 1) & alert_keys):
                    add(split, "hard_2swap", None, rid, [], product_raw, None, k, exp_date)
                    break
        for _ in range(5):                                # easy negative
            k = fresh_batch(rng, batch_raw)
            if batch_norm(k) and far_from(batch_norm(k), alert_keys):
                op_raw, _, _ = rng.choice(all_products)
                add(split, "easy", None, None, [], op_raw, None, k, None)
                break

    return purchases


def insert(conn: psycopg.Connection, purchases: list[dict], seed: int) -> None:
    """Planted purchases straight into purchases + truth (no image: the Phase 10 matching eval)."""
    from app.alerts.normalise import product_norm
    for i, p in enumerate(purchases):
        sha = hashlib.sha256(f"planted-{seed}-{i}".encode()).hexdigest()
        pid = conn.execute(
            """INSERT INTO purchases (photo_sha256, input_type, product_raw, product_norm, brand_raw, batch_raw,
                                      batch_norm, exp_date, read_path, field_confidence)
               VALUES (%s, 'strip', %s, %s, %s, %s, %s, %s, 'ocr', %s) RETURNING id""",
            (sha, p["product_raw"], product_norm(p["product_raw"], p["brand_raw"]) or None, p["brand_raw"],
             p["batch_raw"], batch_norm(p["batch_raw"]), p["exp_date"], Jsonb({"planted": True}))).fetchone()[0]
        conn.execute("INSERT INTO truth VALUES (%s, %s, %s, %s, %s, %s)",
                     (pid, p["split"], p["kind"], p["damage"], p["src"], p["truth"]))


def drop(conn: psycopg.Connection, schema: str = SCHEMA) -> None:
    conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
    conn.commit()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drop", action="store_true")
    ap.add_argument("--seed", type=int, default=10)
    ap.add_argument("--max-groups", type=int)
    a = ap.parse_args()
    with psycopg.connect(database_url()) as conn:
        if a.drop:
            drop(conn)
            print(f"dropped {SCHEMA}")
        else:
            print(build(conn, a.seed, a.max_groups))


if __name__ == "__main__":
    main()
