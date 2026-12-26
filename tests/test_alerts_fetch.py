"""The polite fetcher, against httpx.MockTransport: no network, no real sleeping."""
import json
from datetime import date
from pathlib import Path

import httpx
import pytest

from app.alerts import fetch

FIX = Path(__file__).parent / "fixtures" / "alerts"


class FakeClock:
    def __init__(self):
        self.t, self.slept = 0.0, []

    def now(self):
        return self.t

    def sleep(self, s):
        self.slept.append(round(s, 3))
        self.t += s


def portal_handler(log):
    body = (FIX / "portal_nsq_2026-11.json").read_bytes()

    def handle(req: httpx.Request) -> httpx.Response:
        log.append(req)
        path, q = req.url.path, dict(req.url.params)
        if path.endswith("/viewPublicNSQDrug"):
            return httpx.Response(200, text="<html></html>")
        if path.endswith("/reportingYears"):
            return httpx.Response(200, json=["2025", "2026"] if q["tab"] == "nsq" else ["2026"])
        if path.endswith("/publicReportingMonths"):
            return httpx.Response(200, json=["Oct", "Nov"] if q["year"] == "2026" else ["Dec"])
        if path.endswith(("/filteredNsqDrugTable", "/filteredSpuriousDrugTable")):
            return httpx.Response(200, content=body)
        return httpx.Response(404)
    return handle


def polite(handler, clock, **kw):
    return fetch.Polite(fetch.make_client(httpx.MockTransport(handler)), min_interval=5, sleep=clock.sleep,
                        clock=clock.now, **kw)


def test_portal_fetch_is_polite_and_cached(tmp_path):
    log, clock = [], FakeClock()
    p = polite(portal_handler(log), clock)
    saved = fetch.fetch_portal(p, tmp_path, today=date(2026, 12, 20))
    names = sorted(f.name for f in saved)
    assert names == ["nsq_2025-12.json", "nsq_2026-10.json", "nsq_2026-11.json",
                     "spurious_2026-10.json", "spurious_2026-11.json"]
    assert all(r.headers["user-agent"] == fetch.USER_AGENT for r in log)
    assert clock.slept and all(s == 5 for s in clock.slept)               # one request every 5 s
    meta = json.loads((tmp_path / "cdsco_portal" / "nsq_2026-11.json.meta.json").read_text())
    assert meta["kind"] == "nsq" and "month=Nov-2026" in meta["url"] and len(meta["sha256"]) == 64
    q = dict(next(r for r in log if r.url.path.endswith("filteredNsqDrugTable")).url.params)
    assert q == {"month": "Dec-2025", "source": "All", "tab": "nsq"}

    # second run: Dec 2025 is older than 3 months -> cached; Oct/Nov 2026 are re-fetched
    log.clear()
    again = fetch.fetch_portal(polite(portal_handler(log), FakeClock()), tmp_path, today=date(2026, 12, 20))
    assert sorted(f.name for f in again) == ["nsq_2026-10.json", "nsq_2026-11.json",
                                             "spurious_2026-10.json", "spurious_2026-11.json"]
    assert not any(r.url.params.get("month") == "Dec-2025" for r in log)


def test_refusal_stops_the_run(tmp_path):
    clock = FakeClock()
    p = polite(lambda req: httpx.Response(429), clock)
    with pytest.raises(fetch.Refused):
        fetch.fetch_portal(p, tmp_path)
    assert p.requests == 1                                                # no retry after a 429


def test_server_error_is_retried_with_backoff(tmp_path):
    calls, clock = [], FakeClock()

    def flaky(req):
        calls.append(req)
        return httpx.Response(503) if len(calls) < 3 else httpx.Response(200, text="ok")
    p = polite(flaky, clock)
    assert p.get("https://example.invalid/x").text == "ok"
    assert len(calls) == 3 and 10 in clock.slept and 20 in clock.slept   # 5*2, 5*4


def test_cdsco_pdf_list_and_iframe(tmp_path):
    page = ('<table><tr><td>6</td><td>CDSCO NSQ ALERT FOR THE MONTH OF June 2025</td><td>2025-Jul-18</td>'
            '<td><a href="/opencms/x/download_file_division.jsp?num_id=MTI5Mjc=">pdf</a></td></tr>'
            '<tr><td>5</td><td>Alert on theft of drug products</td><td>2025-Aug-21</td>'
            '<td><a href="/opencms/x/download_file_division.jsp?num_id=MTMxNzQ=">pdf</a></td></tr></table>')
    pdf = (FIX / "nsq_sample.pdf").read_bytes()

    def handle(req):
        if req.url.path.endswith("/Alerts/"):
            return httpx.Response(200, text=page)
        if "download_file_division" in req.url.path:
            return httpx.Response(200, text="<iframe src='/opencms/resources/Upload/CDSCO NSQ june25.pdf'></iframe>")
        if req.url.path.endswith(".pdf"):
            assert "%20" in str(req.url) or " " in req.url.path
            return httpx.Response(200, content=pdf)
        return httpx.Response(404)
    assert [t for t, _ in fetch.list_cdsco_pdfs(page)] == ["6 CDSCO NSQ ALERT FOR THE MONTH OF June 2025 2025-Jul-18 pdf"]
    saved = fetch.fetch_cdsco_pdfs(polite(handle, FakeClock()), tmp_path)
    assert [f.name for f in saved] == ["cdsco_MTI5Mjc.pdf"]
    assert fetch.fetch_cdsco_pdfs(polite(handle, FakeClock()), tmp_path) == []   # cached


def test_mh_page_saved_only_when_changed(tmp_path):
    html = (FIX / "mh_nsq_alerts.html").read_bytes()
    handler = lambda req: httpx.Response(200, content=html)  # noqa: E731
    assert len(fetch.fetch_mh(polite(handler, FakeClock()), tmp_path, today=date(2026, 12, 1))) == 1
    assert fetch.fetch_mh(polite(handler, FakeClock()), tmp_path, today=date(2026, 12, 2)) == []
