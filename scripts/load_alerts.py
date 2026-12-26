"""Load cached alert files into quality_alerts and write a validation report.

    python -m scripts.load_alerts                       # everything under data/alerts/raw/
    python -m scripts.load_alerts --source mh_fda       # one source
    python -m scripts.load_alerts --file my.pdf --source cdsco_pdf   # a file you downloaded

Idempotent: a row already in the table (same natural key) is counted, not added again.
Report: data/alerts/reports/load_<time>.md and .json (rows loaded, rejected and why).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import psycopg

from app.alerts import load
from scripts.migrate import DEFAULT_URL


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("data/alerts/raw"))
    ap.add_argument("--source", choices=load.SOURCES)
    ap.add_argument("--file", type=Path, action="append", help="load these files (needs --source)")
    ap.add_argument("--reports", type=Path, default=Path("data/alerts/reports"))
    a = ap.parse_args(argv)
    if a.file:
        if not a.source:
            ap.error("--file needs --source")
        files = [(a.source, f) for f in a.file]
    else:
        files = [(s, f) for s, f in load.discover(a.root) if a.source in (None, s)]
    with psycopg.connect(os.getenv("DATABASE_URL", DEFAULT_URL), autocommit=True) as conn:
        report = load.load_files(conn, files)
    md = load.write_report(report, a.reports)
    print(load.report_markdown(report))
    print(f"report: {md}")


if __name__ == "__main__":
    main()
