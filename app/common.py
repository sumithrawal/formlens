"""Small helpers shared by the engine and BatchWatch (moved from app/extractor.py and app/validation.py in v1.1.0)."""
from __future__ import annotations

import re

# Field types a template field may have (cascade.yaml fields, form_templates.fields).
FIELD_TYPES = {"text", "integer", "number", "date", "boolean", "choice"}


def to_snake(label: str) -> str:
    """'Date of Birth (DD/MM)' -> 'date_of_birth_dd_mm'."""
    s = re.sub(r"[^a-zA-Z0-9]+", "_", label.strip().lower()).strip("_")
    if not s or not s[0].isalpha():
        s = "field_" + s
    return s[:64]
