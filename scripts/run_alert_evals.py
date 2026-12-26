"""Matrix rows for the alert side, on the real lists (data tag real): parsing checks and freshness.

    python -m scripts.run_alert_evals            # reads quality_alerts + matcher_runs, logs to MLflow batchwatch-alerts

alert parsing  There is no hand-labelled gold for the lists, so these are cross-checks, not accuracy:
               - PDF batch also on portal: distinct (batch, month) of the PDF lists found on the portal
                 list for the same month (two parsers, two formats, one regulator: disagreement = a bug
                 in one of them, or a row one source left out);
               - expiry parsed: rows whose expiry text became a date;
               - batch present: rows with a usable batch number.
freshness      Split in two (freshness_rows): "our delay" = fetch -> our re-check of past purchases (what
               we control; needs an alerts-direction matcher run, else pending) and "regulator lag" =
               alert month -> the first fetch that saw it (what the regulator controls; an upper bound,
               since the lists carry no publication date).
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


def freshness_rows(conn: psycopg.Connection) -> list[Row]:
    """Two rows. "our delay": per alert row, days from fetching its file to the first finished alerts-direction
    matcher run that covered it (watermark >= id). "regulator lag": per alert month, days from the month's
    start to the first fetch that saw its rows. That is an upper bound on publication (the lists carry no
    publication date), and only months first seen by a regular fetch count: months that came in with the
    first backfill say when the backfill ran, except the newest month of it."""
    alerts = conn.execute("SELECT id, fetched_at, alert_month FROM quality_alerts").fetchall()
    rows = []
    if alerts:
        first_session = min(a[1] for a in alerts)
        seen: dict = {}
        for _, fetched, month in alerts:
            if month and (month not in seen or fetched < seen[month]):
                seen[month] = fetched
        backfill = {m for m, f in seen.items() if (f - first_session).total_seconds() < 86400}
        newest_backfill = max(backfill, default=None)
        months = sorted(m for m in seen if m not in backfill or m == newest_backfill)
        lag = [(seen[m] - datetime(m.year, m.month, 1, tzinfo=timezone.utc)).total_seconds() / 86400 for m in months]
        rows.append(Row("freshness: regulator lag", "real", "all", {"regulator_lag_days_median": bootstrap_median(lag)},
                        params={"months": ",".join(str(m)[:7] for m in months),
                                "backfill_months_left_out": len(backfill) - (1 if newest_backfill else 0)},
                        note="alert month start -> first fetch that saw it (upper bound on publication); unit = month"))
    runs = conn.execute("""SELECT watermark, finished_at FROM matcher_runs
                           WHERE direction = 'alerts' AND finished_at IS NOT NULL ORDER BY finished_at""").fetchall()
    if runs:
        fetch_days, covered = [], []
        for aid, fetched, _ in alerts:
            first = next((fin for wm, fin in runs if wm >= aid and fin >= fetched), None)
            covered.append(first is not None)
            if first is not None:
                fetch_days.append((first - fetched).total_seconds() / 86400)
        rows.append(Row("freshness: our delay", "real", "all",
                        {"days_fetch_to_recheck_median": bootstrap_median(fetch_days), "rechecked": bootstrap_rate(covered)},
                        cost_inr=0.0,
                        params={"alerts_runs": len(runs),
                                "fetch_to_recheck_p90_days":
                                    round(float(np.percentile(fetch_days, 90)), 2) if fetch_days else None},
                        note="fetch -> first alerts-direction re-check covering the row; unit = alert row"))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-mlflow", action="store_true")
    a = ap.parse_args()
    with psycopg.connect(database_url()) as conn:
        rows = [parsing_row(conn), *freshness_rows(conn)]
    if not any(r.bw_row == "freshness: our delay" for r in rows):
        print("freshness (our delay): pending, no alerts-direction matcher run yet "
              "(python -m scripts.run_matcher --direction alerts)")
    for r in rows:
        print(r.bw_row, f"[{r.data_tag}]", {k: v.fmt() for k, v in r.rates.items()}, r.note)
    log_rows(EXPERIMENT, "run_alert_evals", rows, {}, enabled=not a.no_mlflow)


if __name__ == "__main__":
    main()
