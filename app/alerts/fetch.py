"""Polite downloads of the alert lists into data/alerts/raw/<source>/. No parsing here.

Polite means: one request at a time, at least `min_interval` seconds apart, an honest user
agent, a cache (a file already downloaded is not fetched again, except the recent months that
may still be revised), backoff on server errors, and a full stop on 403/429.
Every saved file gets `<name>.meta.json`: url, fetch time, sha256, user agent.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Callable

import httpx

USER_AGENT = "BatchWatch/0.1 (household medicine-safety checker; low-rate monthly fetch)"
PORTAL = "https://cdscoonline.gov.in/CDSCO"
CDSCO_WEB = "https://cdsco.gov.in"
CDSCO_ALERTS = f"{CDSCO_WEB}/opencms/opencms/en/Notifications/Alerts/"
MH_NSQ = "https://fda.maharashtra.gov.in/nsq-alerts/"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


class Refused(RuntimeError):
    """The site said no (403 / 429). Stop the whole run; do not retry."""


class Polite:
    def __init__(self, client: httpx.Client, min_interval: float = 5.0,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic,
                 retries: int = 3) -> None:
        self.client, self.min_interval, self.sleep, self.clock, self.retries = client, min_interval, sleep, clock, retries
        self._last: float | None = None
        self.requests = 0

    def get(self, url: str, **params) -> httpx.Response:
        for attempt in range(self.retries):
            if self._last is not None:
                wait = self.min_interval - (self.clock() - self._last)
                if wait > 0:
                    self.sleep(wait)
            self._last = self.clock()
            self.requests += 1
            try:
                r = self.client.get(url, params=params or None)
            except httpx.TransportError:
                if attempt == self.retries - 1:
                    raise
                self.sleep(self.min_interval * 2 ** (attempt + 1))
                continue
            if r.status_code in (403, 429):
                raise Refused(f"{r.status_code} from {url}; stopping")
            if r.status_code >= 500 and attempt < self.retries - 1:
                self.sleep(self.min_interval * 2 ** (attempt + 1))
                continue
            r.raise_for_status()
            return r
        raise RuntimeError("unreachable")


def make_client(transport: httpx.BaseTransport | None = None) -> httpx.Client:
    return httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=60, follow_redirects=True,
                        transport=transport)


def save(path: Path, content: bytes, url: str, **extra) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    meta = {"url": url, "fetched_at": datetime.now(timezone.utc).isoformat(),
            "sha256": hashlib.sha256(content).hexdigest(), "user_agent": USER_AGENT, **extra}
    path.with_name(path.name + ".meta.json").write_text(json.dumps(meta, indent=2))
    return path


# ---------- CDSCO portal ----------
def _recent(month: date, today: date, refresh_months: int) -> bool:
    return (today.year - month.year) * 12 + today.month - month.month < refresh_months


def fetch_portal(p: Polite, root: Path, *, kinds=("nsq", "spurious"), since_year: int | None = None,
                 refresh_months: int = 3, today: date | None = None) -> list[Path]:
    """One JSON file per list and reporting month: root/cdsco_portal/<kind>_<YYYY-MM>.json.

    Months older than `refresh_months` are fetched once and then served from the cache;
    recent ones are fetched again because the regulator can still add rows to them.
    """
    today = today or date.today()
    out = root / "cdsco_portal"
    saved = []
    p.get(f"{PORTAL}/viewPublicNSQDrug")                       # the page sets the session cookie
    for kind in kinds:
        years = [int(y) for y in p.get(f"{PORTAL}/reportingYears", tab=kind).json()]
        for year in sorted(y for y in years if since_year is None or y >= since_year):
            months = p.get(f"{PORTAL}/publicReportingMonths", year=year, tab=kind).json()
            for mon in months:
                month = date(year, MONTHS.index(mon[:3].title()) + 1, 1)
                path = out / f"{kind}_{month:%Y-%m}.json"
                if path.exists() and not _recent(month, today, refresh_months):
                    continue
                endpoint = "filteredNsqDrugTable" if kind == "nsq" else "filteredSpuriousDrugTable"
                params = {"month": f"{mon}-{year}", "source": "All", "tab": kind}
                r = p.get(f"{PORTAL}/{endpoint}", **params)
                url = str(r.request.url)
                saved.append(save(path, r.content, url, kind=kind, alert_month=f"{month:%Y-%m}"))
    return saved


# ---------- CDSCO monthly PDFs (archive: none published after June 2025) ----------
_ALERT_TITLE = re.compile(r"(NSQ|not\s+of\s+standard|spurious|drug\s+alert)", re.I)


def list_cdsco_pdfs(page: str) -> list[tuple[str, str]]:
    """(title, download url) for every monthly alert row on the CDSCO Alerts page."""
    out = []
    for row in re.findall(r"<tr.*?</tr>", page, flags=re.S):
        title = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", row)).strip()
        link = re.search(r"""href=["']([^"']*download_file_division\.jsp\?num_id=[^"']+)["']""", row)
        if link and _ALERT_TITLE.search(title) and re.search(r"month", title, re.I):
            out.append((title, CDSCO_WEB + link[1]))
    return out


def fetch_cdsco_pdfs(p: Polite, root: Path, limit: int | None = None) -> list[Path]:
    out = root / "cdsco_pdf"
    saved = []
    for title, url in list_cdsco_pdfs(p.get(CDSCO_ALERTS).text)[:limit]:
        num_id = url.split("num_id=", 1)[1]                    # base64 id, e.g. "MTI5Mjc="
        path = out / f"cdsco_{re.sub(r'[^A-Za-z0-9]+', '', num_id)}.pdf"
        if path.exists():                                      # a published PDF does not change
            continue
        frame = p.get(url).text                                 # an HTML page with the PDF in an iframe
        src = re.search(r"src=['\"]([^'\"]+\.pdf)['\"]", frame, re.I)
        if not src:
            continue
        pdf_url = CDSCO_WEB + src[1].replace(" ", "%20")
        r = p.get(pdf_url)
        if r.content[:4] == b"%PDF":
            saved.append(save(path, r.content, pdf_url, title=title))
    return saved


# ---------- Maharashtra FDA ----------
def fetch_mh(p: Polite, root: Path, today: date | None = None) -> list[Path]:
    """The cumulative table page; a new copy is kept only when the page changed."""
    out = root / "mh_fda"
    r = p.get(MH_NSQ)
    sha = hashlib.sha256(r.content).hexdigest()
    for meta in out.glob("*.meta.json"):
        if json.loads(meta.read_text()).get("sha256") == sha:
            return []
    return [save(out / f"nsq-alerts_{(today or date.today()):%Y-%m-%d}.html", r.content, MH_NSQ)]
