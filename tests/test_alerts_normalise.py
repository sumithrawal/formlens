"""Normalisation rules, each from a value seen in a real list (December 2026).

Sources of the examples: P = CDSCO portal JSON, C = CDSCO monthly PDFs, M = Maharashtra FDA page.
"""
from datetime import date

import pytest

from app.alerts.normalise import (
    batch_looks_like_date,
    batch_norm,
    is_missing,
    parse_alert_month,
    parse_month,
    product_norm,
    split_batches,
)


@pytest.mark.parametrize("raw, key", [
    ("PSV-02/26", "PSV0226"),            # P, M: dash and slash
    ("UGT -26103", "UGT26103"),          # M: space before the dash
    ("B 0426009 D", "B0426009D"),        # P: spaces inside
    ("DPT.231", "DPT231"),               # P: a dot
    ("(N)252286", "N252286"),            # P: brackets
    ("SCF/24/004\n9", "SCF240049"),      # C: the PDF cell wrapped mid-number
    ("DEMT-\n242366B", "DEMT242366B"),   # C: wrapped after a dash
    ("4ng022", "4NG022"),                # case
    ("T\u20132507055", "T2507055"),      # an en dash
    ("B.no:\nIEW1480C", "IEW1480C"),     # C: label inside the cell
    ("０４ＮＧ", "4NG"),                   # full-width characters (NFKC)
    ("04010026", "4010026"),             # C has the zero, P stored the batch as a number
    ("00 57", "57"),                     # C
    ("000", "0"),
])
def test_batch_norm(raw, key):
    assert batch_norm(raw) == key


@pytest.mark.parametrize("raw", ["Not Mentioned", "NOT MENTIONED ON SAMPLE", "NA", "–", "", None, "Not mentioned"])
def test_missing_batch_is_none(raw):
    assert batch_norm(raw) is None and is_missing(raw)


def test_unlabelled_product_is_not_missing():
    assert not is_missing("Unlabelled filled transparent fluid vial")    # P: a spurious product


def test_o_and_zero_are_not_folded():
    # Folding would merge genuinely different batches; OCR confusion is left to fuzzy search.
    assert batch_norm("BO26") != batch_norm("B026")


@pytest.mark.parametrize("raw, parts", [
    ("B.no:\nIEW1480C,\nIEW-1480B", ["B.no:\nIEW1480C", "IEW-1480B"]),                          # C
    ("325-864AB;PartA:325-864A,PartB;325-864B", ["325-864AB", "PartA:325-864A", "325-864B"]),  # P: a kit
    ("4NG022", ["4NG022"]),
    ("Not Mentioned", []),
])
def test_split_batches(raw, parts):
    assert split_batches(raw) == parts


def test_kit_parts_normalise_without_their_label():
    assert [batch_norm(p) for p in split_batches("325-864AB;PartA:325-864A,PartB;325-864B")] == \
        ["325864AB", "325864A", "325864B"]


def test_spreadsheet_damaged_batch_is_recognised():
    assert batch_looks_like_date("26-Jan")          # M: was probably "JAN-26"
    assert not batch_looks_like_date("26-JAN-01")


@pytest.mark.parametrize("raw, expected, rule", [
    ("Jun-2026", date(2026, 6, 1), "mon_year"),       # P
    ("03/24", date(2024, 3, 1), "mm_yy"),             # C (2023-24 PDFs)
    ("09/2024.", date(2024, 9, 1), "mm_yyyy"),        # C: trailing dot
    ("12/2023 .", date(2023, 12, 1), "mm_yyyy"),      # C
    ("Dec/202 3", date(2023, 12, 1), "mon_year"),     # C: the cell wrapped inside the year
    ("22.01.2 024", date(2024, 1, 22), "dd_mm_yyyy"), # C: dots, and wrapped
    ("D/M: 06/2023", date(2023, 6, 1), "mm_yyyy"),    # C: label inside the cell
    ("D/E: 05/2025", date(2025, 5, 1), "mm_yyyy"),    # C
    ("45261", date(2023, 12, 1), "spreadsheet_serial"),  # C: a spreadsheet day number
    ("Apr-24", date(2024, 4, 1), "mon_year"),         # C state labs, M
    ("Apr/2026", date(2026, 4, 1), "mon_year"),       # C
    ("Apr--2026", date(2026, 4, 1), "mon_year"),      # C: doubled dash
    ("Sept-2024", date(2024, 9, 1), "mon_year"),
    ("01/2025", date(2025, 1, 1), "mm_yyyy"),         # C central labs
    ("12-2024", date(2024, 12, 1), "mm_yyyy"),        # C spurious list
    ("12-09-2024", date(2024, 9, 12), "dd_mm_yyyy"),  # C: a full date, day first
    ("11-09-\n2026", date(2026, 9, 11), "dd_mm_yyyy"),  # C: wrapped
    ("1/10/2025", date(2025, 10, 1), "d1_m_yyyy"),    # M: day 1 first ...
    ("10/1/2025", date(2025, 10, 1), "m_d1_yyyy"),    # M: ... and month first, same table
    ("1/1/2025", date(2025, 1, 1), "d1_m_yyyy"),
    ("2025-06", date(2025, 6, 1), "iso"),
])
def test_parse_month(raw, expected, rule):
    p = parse_month(raw)
    assert (p.value, p.rule) == (expected, rule)


@pytest.mark.parametrize("raw, rule", [
    ("NM", "missing"), ("–", "missing"), ("", "missing"), (None, "missing"), ("NOT MENTIONED", "missing"),
    ("(AS PER FORM 18) 09/2027 (AS PER SAMPLE) 09/2024", "ambiguous"),   # M: two dates in one cell
    ("7/5/2025", "ambiguous"),                                            # neither part is 1, both ≤ 12
    ("01-1101", "out_of_range"),                                          # M: month 01 of year 1101
    ("sometime in 2025", "unparsed"),
    ("5 Yrs from the date of Mfg.", "unparsed"),                          # C: a shelf life, not a date
    ("08/2023 (for Ifosfamide) 08/2023 (for Mesna)", "ambiguous"),        # C: a kit, two dates
    ("12345", "unparsed"),                                                # 5 digits but not a plausible day number
    ("13/2025", "out_of_range"),
])
def test_unusable_dates_say_why(raw, rule):
    p = parse_month(raw)
    assert p.value is None and p.rule == rule


def test_spreadsheet_repairs_only_when_asked():
    # M: "Feb-25" became 25 Feb 2026 in a spreadsheet and was published as "25-02-26".
    assert parse_month("25-02-26", spreadsheet_source=True).value == date(2025, 2, 1)
    assert parse_month("25-Oct", spreadsheet_source=True).value == date(2025, 10, 1)
    # Elsewhere a two-digit-year date is read the Indian way, day first.
    assert parse_month("25-02-26").value == date(2026, 2, 25)
    assert parse_month("25-Oct").value is None


def test_alert_month():
    assert parse_alert_month("NOV-2026") == date(2026, 11, 1)                                   # P
    assert parse_alert_month("NOT OF STANDARD QUALITY (NSQ) ALERT FOR THE MONTH OF JUNE-2025") == date(2025, 6, 1)
    assert parse_alert_month("ALERT FOR THE MONTH OF FEBRURARY-2025") == date(2025, 2, 1)   # C: misspelt
    assert parse_alert_month("no month here") is None


def test_product_norm():
    assert product_norm("Ramipril Tablets IP", "Cardace 5") == "ramipril tablets cardace 5"           # P
    assert product_norm("RAMIPRIL TABLETS I.P.") == "ramipril tablets"
    assert product_norm("Dextrose Injection I.P.\n5%w/v (D5)") == "dextrose injection 5%w v d5"       # C
    assert product_norm("Ramigo-2.5 Tablets", "NA") == "ramigo 2.5 tablets"
    assert product_norm("Telapp MT 25 (Telmisartan)", "Telapp MT 25") == "telapp mt 25 telmisartan"  # brand already in name
