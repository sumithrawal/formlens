"""Run the matcher: new purchases against all alerts, and/or new alerts against all purchases.

    python -m scripts.run_matcher                     # both directions, rows above each watermark
    python -m scripts.run_matcher --direction alerts  # after an alert load (scripts/alerts_monthly.sh)
    python -m scripts.run_matcher --full              # everything again (idempotent: existing pairs kept)

Proposes matches only; nothing is confirmed without a person (POST /matches/{id}/decision).
"""
from __future__ import annotations

import argparse

import psycopg

from app.db import database_url
from app.matching import matcher


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--direction", choices=["both", *matcher.DIRECTIONS], default="both")
    ap.add_argument("--full", action="store_true", help="ignore the watermark")
    a = ap.parse_args(argv)
    dirs = list(matcher.DIRECTIONS) if a.direction == "both" else [a.direction]
    with psycopg.connect(database_url()) as conn:
        for d in dirs:
            print(matcher.summary_line(matcher.run(conn, d, full=a.full)))


if __name__ == "__main__":
    main()
