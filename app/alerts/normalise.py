"""The one place where alert-list values are normalised. Raw text is always kept next to it.

Every rule here comes from a value seen in a real list (CDSCO portal, CDSCO monthly PDFs,
Maharashtra FDA page, December 2026); the examples are in tests/test_alerts_normalise.py.
Cleaning is deliberately conservative: when a value is ambiguous we return None and say why,
because a wrong batch or date silently hides a match, while a missing one is visible to a person.
"""
from __future__ import annotations

import calendar
import re
import unicodedata
from dataclasses import dataclass
from datetime import date, timedelta

# ---------- shared ----------
_DASHES = "\u2010\u2011\u2012\u2013\u2014\u2015\u2212"          # hyphen, en/em dash, minus sign
_MISSING = re.compile(
    r"^(?:|-+|na|n/?a|nm|nil|none|not\s*(?:mentioned|given|available|known)(?:\s+on\s+(?:the\s+)?(?:sample|label))?|"
    r"under\s+investigation)$", re.I)
# Not "unlabelled": "Unlabelled filled transparent fluid vial" is a real (spurious) product.


def _clean(raw: str | None) -> str:
    """NFKC (full-width digits, ligatures), one kind of dash, no surrounding space."""
    s = unicodedata.normalize("NFKC", raw or "")
    for d in _DASHES:
        s = s.replace(d, "-")
    return s.strip()


def is_missing(raw: str | None) -> bool:
    """'NA', 'Not Mentioned', '–', '' and friends: the list says there is no value."""
    return bool(_MISSING.match(re.sub(r"\s+", " ", _clean(raw))))


# ---------- batch numbers ----------
# A label prefix some PDFs put inside the cell ("B.no: IEW1480C"); "Part A:" in kit entries.
_BATCH_PREFIX = re.compile(r"^\s*(?:b\.?\s*no\.?|batch\s*(?:no\.?|number)?|lot\s*(?:no\.?)?|part\s*[a-z0-9]?)\s*[:.\-]?\s*", re.I)
# Spreadsheet damage: a batch like "JAN-26" turned into the date "26-Jan". The original is lost.
_BATCH_IS_DATE = re.compile(r"^\d{1,2}-(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)$", re.I)


def batch_norm(raw: str | None, *, keep_leading_zeros: bool = False) -> str | None:
    """Matching key for a batch number: upper case, letters and digits only. None if missing.

    WHY strip every separator, not only spaces and dashes: the same batch is written
    "PSV-02/26", "UGT -26103", "B 0426009 D", "DPT.231", and PDF cells wrap mid-number
    ("SCF/24/004\\n9"). Two real batches that differ only in punctuation are not plausible;
    a bill that prints the batch without its slash is. O/0 and I/1 are NOT folded: that would
    merge genuinely different batches, so OCR confusions are left to fuzzy matching later.

    WHY leading zeros are dropped: the CDSCO portal stores some batches as numbers. The same
    alert reads "04010026" in the PDF and "4010026" on the portal ("0110" -> "110", "0004" -> "4"),
    and a bill will print the zeros. Two batches of one product differing only in leading
    zeros are not plausible; missing the portal row is a real risk. keep_leading_zeros=True exists only
    to measure that choice (scripts/run_matching_eval.py); nothing stores keys made with it.
    """
    s = _BATCH_PREFIX.sub("", _clean(raw))
    if is_missing(s):
        return None
    key = re.sub(r"[^A-Z0-9]", "", s.upper())
    if not key:
        return None
    return key if keep_leading_zeros else (key.lstrip("0") or "0")


def split_batches(raw: str | None) -> list[str]:
    """One cell can hold several batches ("B.no: IEW1480C, IEW-1480B"). Returns the raw parts.

    Splits on ',' ';' and '&'. Parts with no digit are dropped ("PartB" in a kit entry).
    A cell with one batch comes back as a one-item list; a missing one as [].
    """
    s = _clean(raw)
    if is_missing(s):
        return []
    parts = [p.strip() for p in re.split(r"[,;&]", s)]
    parts = [p for p in parts if re.search(r"\d", p)]
    return parts or [s]


def batch_looks_like_date(raw: str | None) -> bool:
    return bool(_BATCH_IS_DATE.match(_clean(raw)))


# ---------- product names ----------
# Pharmacopoeia marks are written inconsistently ("Tablets IP", "Tablets I.P.", "USP") and say
# nothing about which product it is, so they are dropped from the matching key.
_PHARMACOPOEIA = re.compile(r"\b(?:i\.?\s?p\.?|u\.?s\.?p\.?|b\.?p\.?|ph\.?\s?eur\.?)(?=\s|$|[),])", re.I)


def product_norm(product: str | None, brand: str | None = None) -> str:
    """Lower case words for trigram search; the brand is appended if the name lacks it.

    Bills usually print the brand ("CARDACE 5 TAB") while lists often lead with the generic
    ("Ramipril Tablets IP"), so both belong in the searchable text.
    """
    s = _clean(product)
    b = _clean(brand)
    if b and not is_missing(b) and b.lower() not in s.lower():
        s = f"{s} {b}"
    s = _PHARMACOPOEIA.sub(" ", s.lower())
    s = re.sub(r"[^\w%.+]+", " ", s)               # keep 5% and 2.5, drop brackets and commas
    s = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", s)       # a dot survives only inside a number
    return re.sub(r"\s+", " ", s).strip()


def text_clean(raw: str | None) -> str | None:
    """Free text (manufacturer, reason, lab): one line, single spaces. None if missing."""
    s = re.sub(r"\s+", " ", _clean(raw))
    return None if is_missing(s) else s


# ---------- dates ----------
_MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_abbr) if m}
_MONTHS |= {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
_MONTHS |= {"sept": 9}
_MON = r"(" + "|".join(sorted(_MONTHS, key=len, reverse=True)) + ")"   # longest first: "june" before "jun"
_SEP = r"\s*[-/.,' ]+\s*"


@dataclass(frozen=True)
class ParsedDate:
    value: date | None
    rule: str          # which format matched; "missing", "ambiguous", "unparsed", "out_of_range"


def _year(y: str) -> int:
    return 2000 + int(y) if len(y) == 2 else int(y)


def _ok(y: int, m: int, d: int, rule: str) -> ParsedDate:
    # Alert lists start in 2019; shelf lives run to ~5 years. Outside 2000-2045 it's a typo.
    if not (2000 <= y <= 2045 and 1 <= m <= 12):
        return ParsedDate(None, "out_of_range")
    try:
        return ParsedDate(date(y, m, d), rule)
    except ValueError:
        return ParsedDate(None, "out_of_range")


def parse_month(raw: str | None, *, spreadsheet_source: bool = False) -> ParsedDate:
    """Parse a manufacturing / expiry date as written in an alert list.

    Most lists give a month, so the result is the 1st of that month unless a day is written.
    spreadsheet_source=True turns on the two repairs for lists pasted from a spreadsheet that
    auto-converted "Feb-25" into a date (Maharashtra FDA): "25-02-26" and "25-Oct".
    """
    s = re.sub(r"\s+", " ", _clean(raw))
    s = re.sub(r"\s*-\s*", "-", re.sub(r"-{2,}", "-", s))        # "Apr--2026", "11-09-\n2026"
    s = re.sub(r"(?<=\d)\s+(?=\d)", "", s)                           # PDF wrap inside a number: "Dec/202 3"
    s = re.sub(r"^(?:d\s*/\s*[me]|mfg|exp)\.?\s*:\s*", "", s, flags=re.I)   # "D/M: 06/2023", "D/E: 05/2025"
    s = s.rstrip(".,; ")                                           # "09/2024.", "12/2023 ."
    if is_missing(s):
        return ParsedDate(None, "missing")
    if len(re.findall(r"\d{1,2}[/-]\d{4}|\d{4}", s)) > 1 and "(" in s:
        return ParsedDate(None, "ambiguous")                       # "(AS PER FORM 18) 09/2027 (AS PER SAMPLE) 09/2024"
    low = s.lower()

    if m := re.fullmatch(_MON + _SEP + r"(\d{4}|\d{2})", low):                      # Jun-2026, Apr-24, Apr/2026
        return _ok(_year(m[2]), _MONTHS[m[1]], 1, "mon_year")
    if m := re.fullmatch(r"(\d{1,2})" + _SEP + r"(\d{4})", low):                     # 01/2025, 12-2024
        return _ok(int(m[2]), int(m[1]), 1, "mm_yyyy")
    if m := re.fullmatch(r"(\d{1,2})/(\d{2})", low):                                 # 03/24 (CDSCO PDFs)
        return _ok(_year(m[2]), int(m[1]), 1, "mm_yy")
    if m := re.fullmatch(r"(\d{5})", low):
        # "45261": a spreadsheet's day count from 1899-12-30, pasted as a number (= 2023-12-01).
        # Only 5-digit values in 2010-2045 qualify, so a batch-like number is not taken for one.
        serial = int(m[1])
        if 40179 <= serial <= 52596:
            d = date(1899, 12, 30) + timedelta(days=serial)
            return ParsedDate(d, "spreadsheet_serial")
        return ParsedDate(None, "unparsed")
    if m := re.fullmatch(r"(\d{4})-(\d{1,2})(?:-(\d{1,2}))?", low):                  # 2025-06, 2025-06-01
        return _ok(int(m[1]), int(m[2]), int(m[3] or 1), "iso")
    if m := re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{4})", low):
        a, b, y = int(m[1]), int(m[2]), int(m[3])
        # Month-precision dates written as a full date put day 1 somewhere: 1/10/2025 (d/m)
        # and 10/1/2025 (m/d) both occur in the same Maharashtra table.
        if a == 1:
            return _ok(y, b, 1, "d1_m_yyyy")
        if b == 1:
            return _ok(y, a, 1, "m_d1_yyyy")
        if a > 12:
            return _ok(y, b, a, "dd_mm_yyyy")
        if b > 12:
            return _ok(y, a, b, "mm_dd_yyyy")
        return ParsedDate(None, "ambiguous")
    if spreadsheet_source and (m := re.fullmatch(r"(\d{1,2})-(\d{1,2})-(\d{2})", low)):
        # "25-02-26": the spreadsheet read "Feb-25" as 25 Feb of the year it was typed (2026).
        # The real date is month 02 of year 25. Seen 191 times, the last part always "26".
        return _ok(_year(m[1]), int(m[2]), 1, "spreadsheet_yy_mm")
    if m := re.fullmatch(r"(\d{1,2})[-.](\d{1,2})[-.](\d{4}|\d{2})", low):          # 12-09-2024, 22.01.2024 (day first)
        return _ok(_year(m[3]), int(m[2]), int(m[1]), "dd_mm_yyyy")
    if spreadsheet_source and (m := re.fullmatch(r"(\d{2})-" + _MON, low)):           # "25-Oct" was "Oct-25"
        return _ok(_year(m[1]), _MONTHS[m[2]], 1, "spreadsheet_yy_mon")
    return ParsedDate(None, "unparsed")


def parse_alert_month(raw: str | None) -> date | None:
    """The month a list covers: 'NOV-2026' (portal) or 'FOR THE MONTH OF JUNE-2025' (PDF title).

    Matched on the first three letters, because titles misspell months ("FEBRURARY-2025").
    """
    s = _clean(raw).lower()
    m = re.search(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*" + _SEP + r"(\d{4})\b", s)
    return date(int(m[2]), _MONTHS[m[1]], 1) if m else None


def parse_gs1_date(raw: str | None) -> ParsedDate:
    """A GS1 date element (AI 11 production, AI 17 expiry): YYMMDD. Day 00 means "the month".

    Separate from parse_month on purpose: six bare digits are only a date when a GS1 code says
    so (on a label, "270531" could be a batch number).
    """
    s = _clean(raw)
    m = re.fullmatch(r"(\d{2})(\d{2})(\d{2})", s)
    if not m:
        return ParsedDate(None, "unparsed")
    return _ok(2000 + int(m[1]), int(m[2]), int(m[3]) or 1, "gs1_yymmdd")


def parse_bill_date(raw: str | None) -> ParsedDate:
    """A purchase date printed on an Indian bill: day first (05/11/2026 = 5 Nov 2026).

    parse_month refuses 05/11/2026 as ambiguous, which is right for alert lists (month-precision
    dates typed as full dates); a bill's date is a real calendar day, printed day first.
    """
    s = re.sub(r"\s+", "", _clean(raw))
    if m := re.fullmatch(r"(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{4}|\d{2})", s):
        return _ok(_year(m[3]), int(m[2]), int(m[1]), "bill_dd_mm_yyyy")
    return parse_month(raw)


# Dosage-form and pack words say how a medicine is packed, not which one it is. Left in, two
# unrelated products ("paracetamol tablets", "amlodipine tablets") look alike to trigram matching.
# Units are dropped but their numbers kept: strength matters ("500" vs "650").
_FORM_WORDS = re.compile(
    r"\b(?:tablets?|tabs?|capsules?|caps?|syrup|suspension|injections?|inj|infusion|cream|ointment|gel|"
    r"drops?|solution|oral|film|coated|uncoated|dispersible|chewable|vials?|ampoules?|sachets?|strips?|"
    r"powder|lotion|for|of|and|with|mg|mcg|ml|gm?|kg|iu|w/w|w/v|v/v)\b")


def product_key(product_norm_text: str | None) -> str:
    """Matching key for comparing product names (Phase 10): product_norm without form and unit words.

    Input is product_norm output (lower case). "Samplofen 400 Tablets IP" and "SAMPLOFEN-400 TAB"
    both give "samplofen 400". A number glued to its unit ("500mg") is split first.
    """
    s = re.sub(r"(\d)([a-z])", r"\1 \2", (product_norm_text or "").lower())
    s = re.sub(r"[-/]", " ", s)
    s = _FORM_WORDS.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()
