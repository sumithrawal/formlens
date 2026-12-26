"""Matrix rows for the alert side, on the real lists (data tag real): parsing checks and freshness.

    python -m scripts.run_alert_evals            # reads quality_alerts + matcher_runs, logs to MLflow batchwatch-alerts

alert parsing  There is no hand-labelled gold for the lists, so these are cross-checks, not accuracy:
               - PDF batch also on portal: distinct (batch, month) of the PDF lists found on the portal
                 list for the same month (two parsers, two formats, one regulator: disagreement = a bug
                 in one of them, or a row one source left out);
               - expiry parsed: rows whose expiry text became a date;
               - batch present: rows with a usable batch number.
freshness      For each alert row, the first finished alerts-direction matcher run that covered it
               (watermark >= its id): days from the file being fetched to that re-check, and for the
               newest alert month, days from the month's start to the re-check (how stale a warning is
               when it reaches a purchase). Rows never re-checked are counted. Needs at least one
               `python -m scripts.run_matcher --direction alerts`; until then the row stays pending.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone

import numpy as np
import psycopg

from app.db import database_url
from app.evals.rows import Row, log_rows
from app.evals.stats import bootstrap_median, bootstrap_rate

EXPERIMENT = "batchwatch-alerts"


def parsing_row(conn: psycopg.Connection) -> Row:
    pdf = conn.execute("""SELECT DISTINCT batch_norm, alert_month FROM quality_alerts
                          WHERE source = 'cdsco_pdf' AND batch_norm IS NOT NULL""").fetchall()
    portal = set(conn.execute("""SELECT batch_norm, alert_month FROM quality_alerts
                                 WHERE source = 'cdsco_portal' AND batch_norm IS NOT NULL""").fetchall())
    exp = conn.execute("SELECT exp_date IS NOT NULL FROM quality_alerts WHERE exp_raw IS NOT NULL").fetchall()
    batch = conn.execute("SELECT batch_norm IS NOT NULL FROM quality_alerts").fetchall()
    rates = {"pdf_batch_on_portal": bootstrap_rate([k in portal for k in pdf]),
             "exp_parsed": bootstrap_rate([r[0] for r in exp]), "batch_present": bootstrap_rate([r[0] for r in batch])}
    return Row("alert parsing", "real", "all", rates, cost_inr=0.0,
               note="cross-checks between sources, not accuracy against a gold label")


def freshness_row(conn: psycopg.Connection) -> Row | None:
    runs = conn.execute("""SELECT watermark, finished_at FROM matcher_runs
                           WHERE direction = 'alerts' AND finished_at IS NOT NULL ORDER BY finished_at""").fetchall()
    if not runs:
        return None
    alerts = conn.execute("SELECT id, fetched_at, alert_month FROM quality_alerts").fetchall()
    newest = max((a[2] for a in alerts if a[2]), default=None)
    fetch_days, month_days, covered = [], [], []
    for aid, fetched, month in alerts:
        first = next((fin for wm, fin in runs if wm >= aid and fin >= fetched), None)
        covered.append(first is not None)
        if first is None:
            continue
        fetch_days.append((first - fetched).total_seconds() / 86400)
        if month and month == newest:
            start = datetime(month.year, month.month, 1, tzinfo=timezone.utc)
            month_days.append((first - start).total_seconds() / 86400)
    rates = {"rechecked": bootstrap_rate(covered),
             "days_fetch_to_recheck_median": bootstrap_median(fetch_days),
             "days_month_to_recheck_median": bootstrap_median(month_days)}
    return Row("freshness", "real", "all", rates, cost_inr=0.0,
               params={"alerts_runs": len(runs), "newest_alert_month": str(newest),
                       "fetch_to_recheck_p90_days": round(float(np.percentile(fetch_days, 90)), 2) if fetch_days else None},
               note=f"newest alert month {newest}; month→re-check uses that month's rows only")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-mlflow", action="store_true")
    a = ap.parse_args()
    with psycopg.connect(database_url()) as conn:
        rows = [parsing_row(conn)]
        fr = freshness_row(conn)
    if fr is None:
        print("freshness: pending, no alerts-direction matcher run yet (python -m scripts.run_matcher --direction alerts)")
    else:
        rows.append(fr)
    for r in rows:
        print(r.bw_row, f"[{r.data_tag}]", {k: v.fmt() for k, v in r.rates.items()}, r.note)
    log_rows(EXPERIMENT, "run_alert_evals", rows, {}, enabled=not a.no_mlflow)


if __name__ == "__main__":
    main()
