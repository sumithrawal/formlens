import pytest

from app.cascade.normalize import normalize_value, values_match


@pytest.mark.parametrize("raw, expected", [
    ("  Hello   World ", "hello world"),          # trim, collapse spaces, case-fold
    ("M. Hamann, P. Harper", "m hamann p harper"),  # punctuation ignored in plain text
    ("9/ 3/ 92", "1992-09-03"),                   # FUNSD-style spaced date, US order
    ("3/4/1999", "1999-03-04"),
    ("1999-03-04", "1999-03-04"),
    ("March 4, 1999", "1999-03-04"),
    ("4 Mar 1999", "1999-03-04"),
    ("$1,234.50", "1234.5"),                      # currency and thousands separators
    ("12.00", "12"),
    ("100.0", "100"),                             # not "1E+2"
    ("02134", "02134"),                           # plain digits keep leading zeros (zip, IDs)
    ("13/45/99", "13 45 99"),                     # not a real date: falls back to text
    ("", None),
    ("  :  ", None),                              # punctuation only = empty
    (None, None),
])
def test_normalize_value(raw, expected):
    assert normalize_value(raw) == expected


def test_values_match():
    assert values_match("9/3/92", "9/ 3/ 92")
    assert values_match("P, Harper", "p. harper")
    assert not values_match("Harper", "Harpur")
    assert not values_match(None, "x")
    assert not values_match("", "")       # two empties are not a correct read


# ---------- class-(b) rules (error analysis 2026-12-25) ----------

@pytest.mark.parametrize("model, gold", [
    ("58,000", "58 ,000"),               # spaces beside a thousands separator
    ("270,000", "270, 000"),
    ("21,017", "21 017"),                # a space as the thousands separator
    ("$100,600", "$100 600"),
    ("$76,600", "$76 600"),
    ("1,234,567", "1 234 567"),
    ("11/18/83", "11 18 83"),            # spaces as date separators
    ("3/4/1999", "3 4 1999"),
    ("March 3, 1995", "March3, 1995"),   # missing space between a letter and a digit
    ("Room 803E", "Room803E"),
    ("642-149", "642 149"),              # an ID with a space still matches its hyphenated form
    ("11-18-83 x", "11 18 83 x"),
])
def test_class_b_rules_match(model, gold):
    assert values_match(model, gold)


@pytest.mark.parametrize("a, b", [
    ("311.455", "311,455"),              # "." is a decimal point, "," a thousands separator
    ("1,000", "1.000"),
    ("400.400", "400,400"),
    ("1 000", "1.000"),
    ("11 18 83", "11 19 83"),            # two different dates stay different
    ("11/18/83", "11 18 84"),
    ("3 4 99", "4 3 99"),                # month/day order still matters
    ("11/1381", "11/13/81"),             # no digits-only date rule
    ("21 017", "21 018"),
    ("58 ,000", "58,001"),
    ("12 34", "1234"),                   # two digits then two: not a thousands group
    ("5, 1000", "51000"),                # comma before 4 digits: not a thousands separator
    ("-14,165,00", "-14, 165. 00"),      # "," written for the decimal point is a different number
    ("642 149", "642 150"),
])
def test_class_b_rules_create_no_false_matches(a, b):
    assert not values_match(a, b)


@pytest.mark.parametrize("raw, expected", [
    ("21 017", "21017"), ("$100 600", "100600"), ("58 ,000", "58000"), ("1 234.5", "1234.5"),
    ("11 18 83", "1983-11-18"), ("March3, 1995", "1995-03-03"),
    ("13 45 99", "13 45 99"),            # not a real date: stays text
    ("Exhibit 1(a)", "exhibit 1 a"),
])
def test_class_b_canonical_forms(raw, expected):
    assert normalize_value(raw) == expected
