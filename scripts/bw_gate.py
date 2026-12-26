"""CI gate for BatchWatch: planted matching + rendered end-to-end on the synthetic fixture list (replay gate).

    python -m scripts.bw_gate                   # run, write reports/ci/batchwatch_gate.{json,md}, compare, exit 0/1
    python -m scripts.bw_gate --write-baseline  # on purpose only: make this run reports/baseline.json["batchwatch"]

Everything comes from files in the repo: the alert rows from tests/fixtures/batchwatch/alerts.jsonl
(synthetic, scripts/make_bw_fixture.py), the purchases from the Phase 10 planting code with a fixed seed,
the images from scripts/e2e_render.py with fixed seeds. No network, no paid call, no real data. With the
same code and the same Tesseract/OpenCV the numbers are identical run to run, so any change is caused by
a change in code or dependencies, and the gate asks whether that change made things worse.

Fails (exit 1) when, against reports/baseline.json["batchwatch"]:
  recall (strong+possible) drops by more than tolerance.recall_drop, or
  false alarms per 100 clean purchases rise by more than tolerance.fa_rise_per_100,
for either the planted matching set or the end-to-end set, or (end-to-end only) the silently missed share of
positives (read, stored, no strong/possible match, nothing said) rises by more than
tolerance.silent_miss_rise. Why these tolerances: docs/ci-cd.md.
Uses two throwaway schemas (bw_ci, bw_ci_e2e), dropped afterwards.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import psycopg

from app.db import database_url
from app.evals.rows import Row, log_rows
from app.evals.stats import bootstrap_rate
from app.matching import matcher
from scripts import build_planted_set as planted
from scripts import run_e2e_eval as e2e

FIXTURE = Path("tests/fixtures/batchwatch/alerts.jsonl")
BASELINE = Path("reports/baseline.json")
OUT = Path("reports/ci/batchwatch_gate")
SEED = 10
E2E_GROUPS = 40          # alert groups of the test split rendered (about 100 items on about 70 images)
TOLERANCE = {"recall_drop": 0.05, "fa_rise_per_100": 1.0, "silent_miss_rise": 0.05}
GATED = ("recall_strong_possible", "false_alarms_per_100")
GATED_E2E = (*GATED, "silently_missed")      # the safety number: told nothing, and the batch was listed


def planted_matching(conn: psycopg.Connection, schema: str = "bw_ci") -> dict:
    """Phase 10 planting on the fixture list (both splits: CI has no thresholds to choose), matcher, scored."""
    planted.create_schema(conn, schema, copy_alerts=False)
    try:
        e2e.load_fixture_alerts(conn, FIXTURE)
        planted.insert(conn, planted.plan(conn, SEED), SEED)
        matcher.run(conn, "purchases", matcher.load_settings(), full=True)
        tier = {"strong": 3, "possible": 2, "weak": 1}
        best_truth, best_other = {}, {}
        for pid, aid, t, truth in conn.execute(
                "SELECT m.purchase_id, m.alert_id, m.tier, tr.truth_alert_ids FROM matches m "
                "JOIN truth tr ON tr.purchase_id = m.purchase_id"):
            d = best_truth if aid in (truth or []) else best_other
            d[pid] = max(d.get(pid, 0), tier[t])
        kinds = conn.execute("SELECT purchase_id, kind FROM truth ORDER BY purchase_id").fetchall()
    finally:
        conn.rollback()
        planted.drop(conn, schema)
        conn.commit()
    pos = [best_truth.get(p, 0) for p, k in kinds if k == "positive"]
    neg = [best_other.get(p, 0) >= 2 for p, k in kinds if k != "positive"]
    return {"recall_strong": bootstrap_rate([b == 3 for b in pos]),
            "recall_strong_possible": bootstrap_rate([b >= 2 for b in pos]),
            "recall_any": bootstrap_rate([b >= 1 for b in pos]),
            "false_alarms_per_100": bootstrap_rate(neg)}


def flat(rates: dict) -> dict:
    return {k: {"value": v.value, "lo": v.lo, "hi": v.hi, "n": v.n} for k, v in rates.items()}


def gate(current: dict, baseline: dict | None) -> list[str]:
    """Reasons to fail; empty = pass. Missing baseline is a failure (create it on purpose)."""
    if not baseline:
        return ["no batchwatch baseline in reports/baseline.json: create one on purpose with --write-baseline"]
    tol = baseline.get("tolerance", TOLERANCE)
    fails = []
    for part in ("matching", "end_to_end"):
        cur, base = current[part], baseline.get(part, {})
        for k in (GATED_E2E if part == "end_to_end" else GATED):
            if k not in base or cur[k]["value"] is None:
                fails.append(f"{part}.{k}: missing ({'baseline' if k not in base else 'current'})")
                continue
            c, b = cur[k]["value"], base[k]["value"]
            if k.startswith("recall") and c < b - tol["recall_drop"] - 1e-9:
                fails.append(f"{part}.{k} dropped {b:.3f} -> {c:.3f} (tolerance {tol['recall_drop']})")
            if k == "silently_missed" and c > b + tol.get("silent_miss_rise", TOLERANCE["silent_miss_rise"]) + 1e-9:
                fails.append(f"{part}.{k} rose {b:.3f} -> {c:.3f} (tolerance {tol.get('silent_miss_rise')})")
            if k == "false_alarms_per_100" and c * 100 > b * 100 + tol["fa_rise_per_100"] + 1e-9:
                fails.append(f"{part}.{k} rose {b * 100:.2f} -> {c * 100:.2f} per 100 (tolerance {tol['fa_rise_per_100']})")
    return fails


def markdown(current: dict, baseline: dict | None, fails: list[str]) -> str:
    b = baseline or {}
    out = ["## BatchWatch gate (synthetic fixture list, planted + rendered, no network)", "",
           "| set | metric | baseline | this run [95% CI] (n) |", "|---|---|---:|---|"]
    for part in ("matching", "end_to_end"):
        for k, v in current[part].items():
            if not isinstance(v, dict) or "value" not in v:
                continue
            bv = b.get(part, {}).get(k, {}).get("value")
            s = 100 if k.startswith("false") else 1
            f = [("–" if x is None else f"{x * s:.3f}") for x in (bv, v["value"], v["lo"], v["hi"])]
            gated = k in (GATED_E2E if part == "end_to_end" else GATED)
            out.append(f"| {part} | {k}{' (gated)' if gated else ''} | {f[0]} | {f[1]} [{f[2]}–{f[3]}] ({v['n']}) |")
    m = current["end_to_end_misses"]
    out += ["", "End-to-end silently missed, by where: " + ", ".join(f"{k}: {v}" for k, v in m.items()), "",
            f"Tolerance: {json.dumps(b.get('tolerance', TOLERANCE))} (docs/ci-cd.md)", "",
            "**Gate: PASS**" if not fails else "**Gate: FAIL**\n\n" + "\n".join(f"- {f}" for f in fails)]
    return "\n".join(out) + "\n"


def run_all(conn: psycopg.Connection) -> tuple[dict, dict]:
    match_rates = planted_matching(conn)
    res = e2e.run(conn, seed=SEED, groups=E2E_GROUPS, split="test", workers=2, alerts_fixture=FIXTURE, schema="bw_ci_e2e")
    a = res["by_type"]["all"]
    current = {"matching": flat(match_rates),
               "end_to_end": flat({k: a[k] for k in ("silently_missed", "needs_retake", "caught", "recall_strong",
                                                    "recall_strong_possible", "recall_any", "false_alarms_per_100")}),
               "end_to_end_misses": {k: a["misses"].get(k, 0) for k in e2e.MISS_KINDS},
               "end_to_end_images": a["images"], "seed": SEED, "e2e_groups": E2E_GROUPS, "fixture": str(FIXTURE)}
    return current, {"match_rates": match_rates, "e2e": res}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write-baseline", action="store_true")
    ap.add_argument("--mlflow", action="store_true", help="also log the matrix rows (CI: a throwaway store)")
    a = ap.parse_args()
    with psycopg.connect(database_url()) as conn:
        current, raw = run_all(conn)
    whole = json.loads(BASELINE.read_text()) if BASELINE.exists() else {}
    if a.write_baseline:
        whole["batchwatch"] = {**{k: current[k] for k in ("matching", "end_to_end", "seed", "e2e_groups", "fixture")},
                               "tolerance": TOLERANCE}
        BASELINE.write_text(json.dumps(whole, indent=1) + "\n")
        print(f"Wrote the batchwatch baseline into {BASELINE}")
    fails = gate(current, whole.get("batchwatch"))
    md = markdown(current, whole.get("batchwatch"), fails)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.with_suffix(".json").write_text(json.dumps(current, indent=1))
    OUT.with_suffix(".md").write_text(md)
    if a.mlflow:
        rows = [Row("matching", "synthetic", "all", raw["match_rates"], cost_inr=0.0, note="CI fixture list")]
        rows += e2e.matrix_rows(raw["e2e"])          # tagged synthetic: invented alert rows, drawn images
        log_rows("batchwatch-ci", "bw_gate", rows, {"seed": SEED})
    print(md)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
