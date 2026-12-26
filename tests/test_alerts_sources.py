"""Parsing the three formats from fixtures (synthetic rows, real layouts). No network, no DB."""
from datetime import date
from pathlib import Path

from app.alerts import sources

FIX = Path(__file__).parent / "fixtures" / "alerts"


def _by_batch(res):
    return {r["batch_norm"]: r for r in res.rows}


def test_portal_json():
    res = sources.parse_portal_json((FIX / "portal_nsq_2026-11.json").read_bytes(), "nsq")
    rows = _by_batch(res)
    assert rows["PSV0226"]["batch_raw"] == "PSV-02/26" and rows["PSV0226"]["lab"] == "FDAL, Mumbai"
    assert rows["PSV0226"]["alert_month"] == date(2026, 11, 1) and rows["PSV0226"]["mfg_date"] == date(2026, 6, 1)
    assert rows["4NG022"]["brand_raw"] == "Examfine 5" and "examfine 5" in rows["4NG022"]["product_norm"]
    assert {"325864AB", "325864A", "325864B"} <= rows.keys()              # a kit: one row per part
    assert rows["325864A"]["batch_raw"] == "325-864AB;PartA:325-864A,PartB;325-864B"   # raw kept whole
    assert rows[None]["product_raw"] == "Mockacillin Capsules"           # no batch: still loaded
    assert [r["reason"] for r in res.rejected] == ["no product name"]
    assert res.warnings["mfg_date:missing"] == 1


def test_not_a_portal_response_is_rejected_not_crashed():
    res = sources.parse_portal_json(b"<html>maintenance</html>", "nsq")
    assert res.rows == [] and res.rejected[0]["reason"].startswith("not a portal response")


def test_pdf_tables_and_scanned_page():
    seen = []
    res = sources.parse_pdf((FIX / "nsq_sample.pdf").read_bytes(), ocr=lambda png: seen.append(png) or {"ok": 1})
    rows = _by_batch(res)
    assert set(rows) == {"SCF240049", "TST1480C", "TST1480B", None, "MCK221"}
    assert all(r["alert_month"] == date(2025, 6, 1) and r["kind"] == "nsq" for r in res.rows)
    assert rows["SCF240049"]["product_raw"] == "Examplol Tablets IP (Examfine 5)"
    assert rows["SCF240049"]["mfg_date"] == date(2024, 5, 1)
    assert rows[None]["exp_date"] == date(2026, 9, 11)                  # "11-09-\n2026"
    # entry 4's address spilled onto page 2, into a table without a header
    assert rows["MCK221"]["manufacturer"] == "M/s. Invented Healthcare, Plot 7, Nowhere Estate"
    assert [r["reason"] for r in res.rejected] == ["no product name"]   # entry 5
    assert res.skipped == 2                                             # header + section title
    assert len(seen) == 1 and seen[0][:4] == b"\x89PNG"                 # page 3 went to OCR
    assert res.image_pages == [{"page": 3, "images": 1, "ok": 1}]


def test_long_cell_mentioning_batch_is_not_a_header():
    cells = ["1.", "Cefixime", "24460967", "Jul-2024", "Jun-2026", "Under Investigation", "Assay",
             "Drugs Inspector", "The actual manufacturer has informed that the impugned batch of the product is spurious"]
    assert sources.header_map(cells) is None


def test_continuation_table_with_collapsed_merged_header():
    # Real spurious PDF: the product header spans 3 cells on page 1; page 2's table has 2 fewer.
    header = ["S.No.", "Name of Drugs", None, None, "Batch No.", "Date of Manufacture", "Date of Expiry",
              "Manufactured By", "Reason for failure", "Drawn By"]
    page1 = [header, ["1.", "", None, None, "B1", "Jul-2024", "Jun-2026", "X", "Assay", "DI"],
             [None, "Ointment of", None, None, None, None, None, None, None, None],
             [None, "", "Nicotinate", "", None, None, None, None, None, None]]
    page2 = [["2.", "Rosuvas F 20", "SIF2736A", "12-2024", "05-2027", "X", "Assay", "DI"]]
    res = sources.ParseResult()
    entries, roles = sources.table_entries(page1, None, res)
    entries, roles = sources.table_entries(page2, roles, res, entries)
    sources._entries_to_rows(entries, res, kind_of=lambda _r: "spurious", alert_month=None)
    assert [(r["product_raw"], r["batch_norm"], r["exp_date"]) for r in res.rows] == [
        ("Ointment of Nicotinate", "B1", date(2026, 6, 1)), ("Rosuvas F 20", "SIF2736A", date(2027, 5, 1))]


def test_mh_html():
    res = sources.parse_mh_html((FIX / "mh_nsq_alerts.html").read_bytes())
    rows = _by_batch(res)
    got = {k: (r["mfg_date"], r["exp_date"]) for k, r in rows.items()}
    assert got["GTCO2149"] == (date(2026, 3, 1), date(2028, 2, 1))
    assert got["KT26012"] == (date(2026, 3, 1), date(2028, 2, 1))       # 1/3/2026: day 1, month 3
    assert got["UGT26103"] == (date(2025, 10, 1), date(2027, 9, 1))     # 10/1/2025: month first
    assert got["SPT840"] == (date(2025, 2, 1), date(2027, 1, 1))        # "25-02-26" repaired
    assert got["BSG08"] == (date(2025, 10, 1), date(2027, 9, 1))        # "25-Oct" repaired
    assert rows[None]["kind"] == "spurious" and rows[None]["exp_date"] is None
    assert all(r["alert_month"] is None for r in res.rows)
    assert [r["reason"] for r in res.rejected] == ["batch number was turned into a date by a spreadsheet; original lost"]


def test_month_from_download_title_and_blank_page_skipped():
    import pymupdf
    doc = pymupdf.open()
    doc.new_page().insert_text((50, 80), "Spurious Drugs: A drug shall be deemed to be spurious if ...")
    doc.new_page()                                                       # blank: no text, no image
    res = sources.parse_pdf(doc.tobytes(), ocr=lambda png: {"called": True},
                            title_hint="List of Drugs declared as Spurious for the Month of June-2025")
    assert res.warnings["month taken from the download page title"] == 1
    assert res.warnings["blank page"] == 1 and res.image_pages == []
