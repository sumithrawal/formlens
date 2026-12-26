"""Matching eval on planted purchases (scripts/build_planted_set.py): trigram vs confusion-weighted batch matching.

    python -m scripts.run_matching_eval              # build bw_planted, evaluate, write the report, drop bw_planted
    python -m scripts.run_matching_eval --keep       # keep bw_planted afterwards (inspect it in psql)

Protocol: candidates and features are computed once (loose); every threshold setting is then a re-tiering.
Thresholds are chosen on the VALIDATION split only, by one rule: highest recall at strong+possible with
at most 1.0 false alarm (a strong/possible match on a purchase that is on no list) per 100 negative
purchases; ties go to fewer items in the default review queue
(strong + possible). The TEST split is scored once, with the chosen settings.
Also measured: dropping leading zeros in batch_norm, and EXPLAIN ANALYZE of the candidate query on the
real quality_alerts. MLflow experiment `batchwatch-matching`. Report: reports/matching/ (git-ignored).
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np
import psycopg
from psycopg.rows import dict_row

from app.alerts.normalise import batch_norm
from app.cascade.tracking import Tracker
from app.db import database_url
from app.matching import confusion, matcher
from scripts import build_planted_set as planted

EXPERIMENT = "batchwatch-matching"
REPORTS = Path("reports/matching")
FA_LIMIT = 1.0                       # false alarms per 100 negative purchases allowed when choosing
TIER_CODE = {"strong": 3, "possible": 2, "weak": 1, None: 0}
NEGATIVE = ("hard_edit", "hard_2swap", "other_product", "easy")
GRID_PRODUCT = [(s, d) for s in (0.4, 0.5, 0.6, 0.7, 0.8) for d in (0.1, 0.2, 0.3) if d < s]
# WHY only 0.25 for the chosen confusion setting: the tier rule is "possible = ONE cheap batch edit".
# Two swaps (0.5) is reported as its own row, as an option, not chosen behind the rule's back.
# Phase 10 follow-up: 0.5 (two swaps) is now a candidate for the chosen setting too, under the same rule, with
# hard_2swap negatives planted to measure its cost. A two-swap match is "possible" at most, never "strong"
# (tier(): strong needs an exact batch).
GRID = {"confusion": [{"max_cost": 0.25}, {"max_cost": 0.5}], "confusion-1swap": [{"max_cost": 0.25}],
        "confusion-2swaps": [{"max_cost": 0.5}],
        "trigram": [{"trgm_batch": round(t, 2)} for t in np.arange(0.3, 0.91, 0.05)]}


# ---------- features once ----------
def collect(conn: psycopg.Connection) -> tuple[list[dict], dict[int, dict]]:
    truth = {r[0]: {"split": r[1], "kind": r[2], "damage": r[3], "truth": set(r[4] or [])}
             for r in conn.execute("SELECT purchase_id, split, kind, damage, truth_alert_ids FROM truth")}
    matcher.set_trgm_threshold(conn)
    feats: list[dict] = []
    with conn.cursor(row_factory=dict_row) as cur:
        rows = cur.execute("SELECT id, batch_norm, product_norm, brand_raw, exp_date FROM purchases "
                           "WHERE batch_norm IS NOT NULL ORDER BY id").fetchall()
    for r in rows:
        feats.extend(matcher.features(conn, r, "purchases"))
    return feats, truth


class Arrays:
    """Features as numpy columns, for re-tiering thousands of pairs per threshold setting."""

    def __init__(self, feats: list[dict], truth: dict[int, dict]) -> None:
        self.pids = np.array(sorted(truth))
        self.index = {p: i for i, p in enumerate(self.pids)}
        self.pi = np.array([self.index[f["purchase_id"]] for f in feats], dtype=int)
        self.exact = np.array([f["exact"] for f in feats], dtype=bool)
        self.trgm = np.array([f["trgm"] for f in feats], dtype=float)
        self.cost = np.array([f["cost"] for f in feats], dtype=float)
        self.product = np.array([np.nan if f["product"] is None else f["product"] for f in feats], dtype=float)
        self.is_truth = np.array([f["alert_id"] in truth[f["purchase_id"]]["truth"] for f in feats], dtype=bool)
        self.split = np.array([truth[p]["split"] for p in self.pids])
        self.kind = np.array([truth[p]["kind"] for p in self.pids])
        self.damage = np.array([truth[p]["damage"] or "" for p in self.pids])

    def tiers(self, st: matcher.Settings) -> np.ndarray:
        near = (~self.exact) & ((self.cost <= st.max_cost + 1e-9) if st.method == "confusion" else (self.trgm >= st.trgm_batch))
        unknown = np.isnan(self.product)
        similar = ~unknown & (self.product >= st.product_similar)
        different = ~unknown & (self.product < st.product_different)
        unclear = ~similar & ~different
        t = np.zeros(len(self.exact), dtype=int)
        t[self.exact & similar] = 3
        t[(self.exact & unclear) | (near & similar)] = 2
        t[self.exact & different] = 1
        return t


def metrics(A: Arrays, st: matcher.Settings, split: str) -> dict:
    t = A.tiers(st)
    n = len(A.pids)
    best_truth = np.zeros(n, dtype=int)
    np.maximum.at(best_truth, A.pi, np.where(A.is_truth, t, 0))
    best_other = np.zeros(n, dtype=int)
    np.maximum.at(best_other, A.pi, np.where(~A.is_truth, t, 0))
    items = np.zeros(n, dtype=int)
    np.add.at(items, A.pi, (t > 0).astype(int))
    in_split = A.split == split
    pos = in_split & (A.kind == "positive")
    neg = in_split & np.isin(A.kind, NEGATIVE)
    out = {"positives": int(pos.sum()), "negatives": int(neg.sum()), "purchases": int(in_split.sum())}
    for name, code in (("strong", 3), ("possible", 2), ("weak", 1)):
        out[f"recall_{name}"] = round(float((best_truth[pos] == code).mean()), 4)
    out["recall_strong_possible"] = round(float((best_truth[pos] >= 2).mean()), 4)
    out["recall_any"] = round(float((best_truth[pos] >= 1).mean()), 4)
    out["false_alarms_per_100_neg"] = round(float((best_other[neg] >= 2).mean() * 100), 2)
    out["weak_on_negatives_per_100_neg"] = round(float(((best_other[neg] == 1)).mean() * 100), 2)
    out["review_items_per_100"] = round(float(items[in_split].sum() / in_split.sum() * 100), 2)
    queue = np.zeros(n, dtype=int)                                    # GET /matches default: strong + possible
    np.add.at(queue, A.pi, (t >= 2).astype(int))
    out["queue_items_per_100"] = round(float(queue[in_split].sum() / in_split.sum() * 100), 2)
    out["by_damage"] = {d: {"n": int((pos & (A.damage == d)).sum()),
                            "strong_possible": round(float((best_truth[pos & (A.damage == d)] >= 2).mean()), 3),
                            "any": round(float((best_truth[pos & (A.damage == d)] >= 1).mean()), 3)}
                        for d in sorted(set(A.damage[pos]))}
    out["false_alarms_by_kind"] = {k: round(float((best_other[in_split & (A.kind == k)] >= 2).mean() * 100), 2)
                                   for k in NEGATIVE}
    out["weak_by_kind"] = {k: round(float((best_other[in_split & (A.kind == k)] == 1).mean() * 100), 2) for k in NEGATIVE}
    return out


def matrix_row(A: Arrays, st: matcher.Settings, split: str, latency_s: float | None):
    """The BatchWatch matrix row: the same rates as metrics(), with bootstrap intervals over purchases."""
    from app.evals.rows import Row
    from app.evals.stats import bootstrap_rate
    t = A.tiers(st)
    n = len(A.pids)
    best_truth, best_other = np.zeros(n, dtype=int), np.zeros(n, dtype=int)
    np.maximum.at(best_truth, A.pi, np.where(A.is_truth, t, 0))
    np.maximum.at(best_other, A.pi, np.where(~A.is_truth, t, 0))
    pos = (A.split == split) & (A.kind == "positive")
    neg = (A.split == split) & np.isin(A.kind, NEGATIVE)
    b = best_truth[pos]
    rates = {"recall_strong": bootstrap_rate(b == 3), "recall_possible": bootstrap_rate(b == 2),
             "recall_strong_possible": bootstrap_rate(b >= 2), "recall_any": bootstrap_rate(b >= 1),
             "false_alarms_per_100": bootstrap_rate(best_other[neg] >= 2)}
    return Row("matching", "planted", split, rates, cost_inr=0.0, latency_s=latency_s,
               params={k: str(v) for k, v in asdict(st).items()}, note="planted rows, no images (Phase 10)")


def choose(A: Arrays, method: str) -> tuple[matcher.Settings, dict, list[dict]]:
    tried = []
    for (sim, diff), extra in itertools.product(GRID_PRODUCT, GRID[method]):
        st = matcher.Settings(method=method.split("-")[0], product_similar=sim, product_different=diff, **extra)
        m = metrics(A, st, "validation")
        tried.append({"settings": asdict(st), **{k: v for k, v in m.items() if not isinstance(v, dict)}})
    ok = [x for x in tried if x["false_alarms_per_100_neg"] <= FA_LIMIT] or tried
    best = max(ok, key=lambda x: (x["recall_strong_possible"], x["recall_any"], -x["queue_items_per_100"]))
    st = matcher.Settings(**best["settings"])
    return st, metrics(A, st, "validation"), tried


# ---------- leading zeros ----------
def leading_zero_effect(conn: psycopg.Connection, A: Arrays, truth: dict, feats: list[dict],
                        st: matcher.Settings) -> dict:
    """What dropping leading zeros in batch_norm gains (real list rows that now meet) and costs (rows of
    different products that now collide), on the real alert table and on the planted test positives."""
    rows = conn.execute("SELECT id, batch_raw, product_norm FROM public.quality_alerts WHERE batch_norm IS NOT NULL").fetchall()
    by_norm: dict[str, list] = defaultdict(list)
    for i, raw, prod in rows:
        by_norm[batch_norm(raw)].append((i, batch_norm(raw, keep_leading_zeros=True), prod))
    merged_same, merged_diff, groups_joined = 0, 0, 0
    from app.alerts.normalise import product_key
    for _, rs in by_norm.items():
        kz = {k for _, k, _ in rs}
        if len(kz) < 2:
            continue
        groups_joined += 1
        for (_, k1, p1), (_, k2, p2) in itertools.combinations(rs, 2):
            if k1 != k2:
                w1 = {w for w in product_key(p1).split() if len(w) >= 4}
                same = bool(w1 & set(product_key(p2).split()))
                merged_same += same
                merged_diff += not same
    # planted test positives: is the truth reachable by an exact key with and without zero-dropping?
    raw_alert = {i: raw for i, raw, _ in rows}
    praw = dict(conn.execute("SELECT id, batch_raw FROM purchases").fetchall())
    with_strip = without = 0
    test_pos = [p for p, t in truth.items() if t["split"] == "test" and t["kind"] == "positive"]
    for p in test_pos:
        tr = truth[p]["truth"]
        a = {batch_norm(raw_alert[i]) for i in tr}
        b = {batch_norm(raw_alert[i], keep_leading_zeros=True) for i in tr}
        with_strip += batch_norm(praw[p]) in a
        without += batch_norm(praw[p], keep_leading_zeros=True) in b
    # matches proposed with the chosen settings whose batches are equal only after zero-dropping
    t = A.tiers(st)
    only_by_zero = {"truth": 0, "not_truth_strong_possible": 0, "not_truth_weak": 0}
    for f, tier_code, is_t in zip(feats, t, A.is_truth):
        if tier_code and f["exact"] and truth[f["purchase_id"]]["split"] == "test":
            a = batch_norm(raw_alert[f["alert_id"]], keep_leading_zeros=True)
            p = batch_norm(praw[f["purchase_id"]], keep_leading_zeros=True)
            if a != p:
                key = "truth" if is_t else ("not_truth_strong_possible" if tier_code >= 2 else "not_truth_weak")
                only_by_zero[key] += 1
    return {"test_matches_existing_only_by_zero_dropping": only_by_zero,
            "alert_groups_joined_only_by_zero_dropping": groups_joined,
            "row_pairs_joined_same_product": merged_same, "row_pairs_joined_different_product": merged_diff,
            "test_positives": len(test_pos), "test_exact_batch_hits_with_zero_dropping": with_strip,
            "test_exact_batch_hits_keeping_zeros": without}


def explain(conn: psycopg.Connection, batch: str) -> str:
    conn.execute("SET search_path = public")
    matcher.set_trgm_threshold(conn)
    variants = sorted(confusion.cheap_variants(batch, matcher.CANDIDATE_SWAPS))
    q = "EXPLAIN (ANALYZE, BUFFERS, COSTS OFF) " + matcher._CANDIDATES.format(table="quality_alerts")
    plan = "\n".join(r[0] for r in conn.execute(q, {"b": batch, "variants": variants}).fetchall())
    conn.execute(f"SET search_path = {planted.SCHEMA}, public")
    return plan


def table_md(rows: list[tuple[str, dict]]) -> str:
    cols = ["recall_strong", "recall_possible", "recall_weak", "recall_strong_possible", "recall_any",
            "false_alarms_per_100_neg", "weak_on_negatives_per_100_neg", "review_items_per_100", "queue_items_per_100"]
    out = ["| method / split | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for name, m in rows:
        out.append(f"| {name} | " + " | ".join(str(m[c]) for c in cols) + " |")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--seed", type=int, default=10)
    ap.add_argument("--no-mlflow", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    with psycopg.connect(database_url()) as conn:
        counts = planted.build(conn, a.seed)
        conn.execute(f"SET search_path = {planted.SCHEMA}, public")
        try:
            feats, truth = collect(conn)
            A = Arrays(feats, truth)
            chosen, val, grids = {}, {}, {}
            for method in ("confusion", "confusion-1swap", "confusion-2swaps", "trigram"):
                chosen[method], val[method], grids[method] = choose(A, method)
            test = {m: metrics(A, chosen[m], "test") for m in chosen}       # scored once
            # for the comparison: trigram at its best recall whatever the false alarms (validation-chosen too)
            loose = max(grids["trigram"], key=lambda x: (x["recall_strong_possible"], -x["false_alarms_per_100_neg"]))
            st_loose = matcher.Settings(**loose["settings"])
            val["trigram-max-recall"] = metrics(A, st_loose, "validation")
            test["trigram-max-recall"] = metrics(A, st_loose, "test")
            # pick the method on VALIDATION (same rule), then report its test numbers
            pick = max(("confusion", "trigram"), key=lambda m: (val[m]["false_alarms_per_100_neg"] <= FA_LIMIT,
                                              val[m]["recall_strong_possible"], -val[m]["queue_items_per_100"]))
            # cross-check: the production code path (matcher.run) proposes what the vectorised tiering says
            t_run = time.time()
            run = matcher.run(conn, "purchases", chosen[pick], full=True)
            latency_s = round((time.time() - t_run) / max(1, run["source_rows"]), 4)   # matcher seconds per purchase
            vec = A.tiers(chosen[pick])
            assert run["proposed"] == int((vec > 0).sum()), (run, int((vec > 0).sum()))
            lz = leading_zero_effect(conn, A, truth, feats, chosen[pick])
            sample = conn.execute("SELECT batch_norm FROM purchases p JOIN truth t ON t.purchase_id = p.id "
                                  "WHERE t.damage = 'ocr_swap' ORDER BY p.id LIMIT 1").fetchone()[0]
            plan = explain(conn, sample)
            # what the same thresholds do at 0 (no leading-zero dropping) is in lz; robustness to settings:
            near = {m: sorted(grids[m], key=lambda x: -x["recall_strong_possible"])[:5] for m in grids}
        finally:
            if not a.keep:
                conn.rollback()
                planted.drop(conn)
    REPORTS.mkdir(parents=True, exist_ok=True)
    md = [f"# Matching eval {stamp}", "", f"Planted set (from real quality_alerts rows): {json.dumps(counts)}", "",
          "## Validation (thresholds chosen here) and test (scored once)", "",
          table_md([(f"{m} / validation", val[m]) for m in val] + [(f"{m} / test", test[m]) for m in test]), "",
          f"trigram-max-recall settings: {json.dumps(asdict(st_loose))}", "",
          f"Chosen method: **{pick}**", "", "Chosen settings:", "```",
          json.dumps({m: asdict(s) for m, s in chosen.items()}, indent=2), "```",
          "", "## Recall by damage (test)", "```", json.dumps({m: test[m]["by_damage"] for m in test}, indent=2), "```",
          "", "## False alarms by negative kind (test, per 100)", "```",
          json.dumps({m: {"strong_possible": test[m]["false_alarms_by_kind"], "weak": test[m]["weak_by_kind"]}
                      for m in test}, indent=2), "```",
          "", "## Leading zeros", "```", json.dumps(lz, indent=2), "```",
          "", f"## EXPLAIN ANALYZE (candidate query, real quality_alerts, batch {sample})", "```", plan, "```",
          "", "## Top validation settings per method", "```", json.dumps(near, indent=2), "```",
          "", f"matcher.run cross-check: {json.dumps(run)}"]
    path = REPORTS / f"matching-eval-{stamp}.md"
    path.write_text("\n".join(md) + "\n")
    tracker = Tracker("run_matching_eval", enabled=not a.no_mlflow, experiment=EXPERIMENT)
    with tracker.parent(f"matching-{stamp}", {"seed": a.seed, "fa_limit_per_100": FA_LIMIT, "chosen_method": pick,
                                               **{f"planted_{k}": v for k, v in counts.items()}}):
        for m in val:
            st_m = chosen.get(m, st_loose)
            with tracker.child("matching", {**asdict(st_m), "split": "validation+test"}, run_name=m):
                tracker.metrics({f"val_{k}": v for k, v in val[m].items() if not isinstance(v, dict)})
                tracker.metrics({f"test_{k}": v for k, v in test[m].items() if not isinstance(v, dict)})
        tracker.metrics({f"leading_zero_{k}": v for k, v in lz.items() if not isinstance(v, dict)})
        tracker.artifacts(path)
    from app.evals.rows import log_rows
    log_rows(EXPERIMENT, "run_matching_eval", [matrix_row(A, chosen[pick], "test", latency_s)],
             {"seed": a.seed, "chosen_method": pick}, enabled=not a.no_mlflow)
    print("\n".join(md))
    print(f"\n{path} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()

