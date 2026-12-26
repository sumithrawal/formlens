"""Download the alert lists into data/alerts/raw/ (polite: one request every 5 s, cached).

    python -m scripts.fetch_alerts                      # CDSCO portal, all years (first run ~15 min)
    python -m scripts.fetch_alerts --source mh_fda      # Maharashtra FDA table
    python -m scripts.fetch_alerts --source cdsco_pdf   # archive of monthly PDFs (to June 2025)

Only public pages are read. Nothing is fetched twice except the last --refresh-months months.
If you would rather not fetch automatically, download the files yourself into
data/alerts/raw/<source>/ and run scripts.load_alerts (docs/alerts.md).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from app.alerts import fetch

ROOT = Path("data/alerts/raw")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["cdsco_portal", "cdsco_pdf", "mh_fda", "all"], default="cdsco_portal")
    ap.add_argument("--since-year", type=int, help="portal: skip years before this")
    ap.add_argument("--refresh-months", type=int, default=3, help="portal: re-fetch this many recent months")
    ap.add_argument("--pdf-limit", type=int, help="cdsco_pdf: newest N list rows only")
    ap.add_argument("--min-interval", type=float, default=5.0, help="seconds between requests (minimum 2)")
    ap.add_argument("--root", type=Path, default=ROOT)
    a = ap.parse_args(argv)
    polite = fetch.Polite(fetch.make_client(), min_interval=max(a.min_interval, 2.0))
    saved: list[Path] = []
    try:
        if a.source in ("cdsco_portal", "all"):
            saved += fetch.fetch_portal(polite, a.root, since_year=a.since_year, refresh_months=a.refresh_months)
        if a.source in ("cdsco_pdf", "all"):
            saved += fetch.fetch_cdsco_pdfs(polite, a.root, limit=a.pdf_limit)
        if a.source in ("mh_fda", "all"):
            saved += fetch.fetch_mh(polite, a.root)
    finally:
        print(f"{polite.requests} requests, {len(saved)} files saved under {a.root}/")


if __name__ == "__main__":
    main()
