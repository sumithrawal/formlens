"""One place that decides when two field values are "the same".

Used by scoring, calibration and the eval runner, so a value counts as correct the same
way everywhere. Normalising both sides the same way means ambiguous choices (US m/d dates)
only need to be consistent, not universally right.
"""
from __future__ import annotations

import re
import unicodedata
from datetime import date
from decimal import Decimal, InvalidOperation

# Bump when a rule changes: logged with every eval run, so scores from different rules are never mixed up.
# 1 = original rules; 2 = class-(b) rules from the 2026-12-25 error analysis.
NORMALIZER_VERSION = "2"

_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}
_NUMERIC_DATE = re.compile(r"^(\d{1,2})[/.-](\d{1,2})[/.-](\d{2}|\d{4})$")      # 3/4/99, 03-04-1999
_ISO_DATE = re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})$")                         # 1999-03-04
_MDY_WORDS = re.compile(r"^([a-z]{3})[a-z]*\.?\s+(\d{1,2}),?\s+(\d{2}|\d{4})$")  # march 4, 1999
_DMY_WORDS = re.compile(r"^(\d{1,2})\s+([a-z]{3})[a-z]*\.?,?\s+(\d{2}|\d{4})$")  # 4 march 1999
_DIGIT_SEP_SPACES = re.compile(r"(?<=\d)\s*([/.\-])\s*(?=\d)")        # "9/ 3/ 92" -> "9/3/92"
# Class-(b) rules from the 2026-12-25 error analysis (docs/DESIGN.md). Each is symmetric (applied to
# both sides) and none merges "." with ",": 311.455 (a decimal) never equals 311,455.
_LETTER_DIGIT = re.compile(r"(?<=[a-z])(?=\d)")                      # "march3" -> "march 3"
_COMMA_SPACES = re.compile(r"(?<=\d)\s*,\s*(?=\d{3}(?!\d))")         # "58 ,000", "270, 000" -> "58,000"
_SPACE_THOUSANDS = re.compile(r"^([$₹£€]?\s*-?\d{1,3})((?: \d{3})+)(\.\d+)?$")   # "21 017", "$100 600"
_SPACE_DATE = re.compile(r"^(\d{1,2}) (\d{1,2}) (\d{2}|\d{4})$")       # "11 18 83" -> "11/18/83"
_PUNCT = re.compile(r"[^\w\s]")
_NUMBER = re.compile(r"^[$₹£€]?\s*-?(\d{1,3}(,\d{3})+|\d+)(\.\d+)?$")


def _year(y: str) -> int:
    n = int(y)
    if len(y) == 2:
        n += 2000 if n < 50 else 1900
    return n


def _as_date(s: str) -> str | None:
    try:
        if m := _NUMERIC_DATE.match(s):          # US order: month first (FUNSD is US paperwork)
            return date(_year(m[3]), int(m[1]), int(m[2])).isoformat()
        if m := _ISO_DATE.match(s):
            return date(int(m[1]), int(m[2]), int(m[3])).isoformat()
        if (m := _MDY_WORDS.match(s)) and m[1] in _MONTHS:
            return date(_year(m[3]), _MONTHS[m[1]], int(m[2])).isoformat()
        if (m := _DMY_WORDS.match(s)) and m[2] in _MONTHS:
            return date(_year(m[3]), _MONTHS[m[2]], int(m[1])).isoformat()
    except ValueError:                           # e.g. 13/45/99 is not a date
        return None
    return None


def _as_number(s: str) -> str | None:
    """'$1,234.50' -> '1234.5'. Plain digit strings are left alone (keeps zip codes, IDs)."""
    m = _NUMBER.match(s)
    if not m or not (m[2] or m[3] or s[0] in "$₹£€"):
        return None
    try:
        d = Decimal(re.sub(r"[^\d.\-]", "", s)).normalize()
    except InvalidOperation:
        return None
    return f"{d:f}"


def _prepare(value: str | None) -> str | None:
    """Trim, collapse spaces, case-fold, and the separator clean-ups that are always safe."""
    if value is None:
        return None
    s = " ".join(unicodedata.normalize("NFKC", str(value)).split()).casefold()
    s = _DIGIT_SEP_SPACES.sub(r"\1", s)
    s = _LETTER_DIGIT.sub(" ", s)
    return _COMMA_SPACES.sub(",", s) or None


def _space_rules(s: str) -> str:
    """'21 017' -> '21,017', '11 18 83' -> '11/18/83': a space read as a separator."""
    s = _SPACE_THOUSANDS.sub(lambda m: m[1] + m[2].replace(" ", ",") + (m[3] or ""), s)
    return _SPACE_DATE.sub(r"\1/\2/\3", s)


def _text(s: str) -> str | None:
    return " ".join(_PUNCT.sub(" ", s).split()) or None


def normalize_value(value: str | None) -> str | None:
    """Trim, collapse spaces, case-fold, then canonical dates (YYYY-MM-DD) and numbers.

    Anything that is not a date or number also loses its punctuation: scanned answer keys and
    OCR disagree constantly about stray commas and full stops ("P, Harper" vs "P. Harper").
    """
    s = _prepare(value)
    if s is None:
        return None
    if canonical := _as_date(s := _space_rules(s)) or _as_number(s):
        return canonical
    return _text(s)


def values_match(predicted: str | None, expected: str | None) -> bool:
    """True when both normalise to the same non-empty value.

    One more case: a value that is a number or date ONLY because a space was read as a separator
    ("642 149") also matches the same characters written as plain text ("642-149", an ID). It
    never matches a different number this way: "1 000" still differs from "1.000".
    """
    p, e = normalize_value(predicted), normalize_value(expected)
    if p is None or e is None:
        return False
    if p == e:
        return True
    pp, ep = _prepare(predicted), _prepare(expected)
    for a, b in ((pp, ep), (ep, pp)):
        spaced = _space_rules(a) != a and (_as_date(_space_rules(a)) or _as_number(_space_rules(a)))
        other_plain = not (_as_date(_space_rules(b)) or _as_number(_space_rules(b)))
        if spaced and other_plain and _text(a) == _text(b):
            return True
    return False
