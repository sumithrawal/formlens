"""Helpers shared by the engine and BatchWatch (app/common.py)."""
from app.common import FIELD_TYPES, to_snake


def test_to_snake():
    assert to_snake("Date of Birth (DD/MM)") == "date_of_birth_dd_mm"
    assert to_snake("123") == "field_123"


def test_field_types():
    assert FIELD_TYPES == {"text", "integer", "number", "date", "boolean", "choice"}
