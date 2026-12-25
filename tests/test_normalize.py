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
