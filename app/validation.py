"""Validation rules built from stored template metadata.

Rules live in code, not in the model: the AI proposes a template, but
types, required flags and choices are enforced here, deterministically.
"""
from __future__ import annotations

import re
from datetime import date
from typing import Any

FIELD_TYPES = {"text", "integer", "number", "date", "boolean", "choice"}
_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_TRUE = {"true", "yes", "y", "1", "checked"}
_FALSE = {"false", "no", "n", "0", "unchecked"}


def check_field_definitions(fields: list[dict[str, Any]]) -> list[str]:
    """Return a list of problems with a template's field list (empty = valid)."""
    problems: list[str] = []
    if not fields:
        return ["a template needs at least one field"]
    seen: set[str] = set()
    for i, f in enumerate(fields):
        name = f.get("name", "")
        where = f"field {i + 1} ({name or 'unnamed'})"
        if not _NAME_RE.match(name):
            problems.append(f"{where}: name must be snake_case letters, digits, underscores")
        if name in seen:
            problems.append(f"{where}: duplicate name")
        seen.add(name)
        if f.get("type") not in FIELD_TYPES:
            problems.append(f"{where}: type must be one of {sorted(FIELD_TYPES)}")
        if f.get("type") == "choice" and not f.get("options"):
            problems.append(f"{where}: a choice field needs options")
        box = f.get("label_box")
        if box is not None:
            ok = (isinstance(box, (list, tuple)) and len(box) == 4
                  and all(isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0 for v in box)
                  and box[0] < box[2] and box[1] < box[3])
            if not ok:
                problems.append(f"{where}: label_box must be [x0, y0, x1, y1] pixels with x0 < x1 and y0 < y1")
    return problems


def _coerce(ftype: str, value: Any, options: list[str] | None) -> Any:
    """Convert one value to its field type or raise ValueError with a clear message."""
    if ftype == "text":
        if not isinstance(value, str):
            raise ValueError("must be text")
        return value.strip()
    if ftype == "integer":
        if isinstance(value, bool):
            raise ValueError("must be a whole number")
        if isinstance(value, int):
            return value
        if isinstance(value, str) and re.fullmatch(r"-?\d+", value.strip()):
            return int(value.strip())
        raise ValueError("must be a whole number")
    if ftype == "number":
        if isinstance(value, bool):
            raise ValueError("must be a number")
        if isinstance(value, (int, float)):
            return value
        if isinstance(value, str):
            try:
                return float(value.strip())
            except ValueError:
                pass
        raise ValueError("must be a number")
    if ftype == "date":
        if isinstance(value, str):
            try:
                return date.fromisoformat(value.strip()).isoformat()
            except ValueError:
                pass
        raise ValueError("must be a date in YYYY-MM-DD format")
    if ftype == "boolean":
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            v = value.strip().lower()
            if v in _TRUE:
                return True
            if v in _FALSE:
                return False
        raise ValueError("must be true or false")
    if ftype == "choice":
        if isinstance(value, str) and value.strip() in (options or []):
            return value.strip()
        raise ValueError(f"must be one of {options}")
    raise ValueError(f"unknown field type {ftype}")


def validate_answers(
    fields: list[dict[str, Any]], answers: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, str]]:
    """Validate answers against field definitions.

    Returns (clean_answers, errors). errors maps field name to a message,
    so a client can highlight exactly which inputs to fix.
    """
    clean: dict[str, Any] = {}
    errors: dict[str, str] = {}
    known = {f["name"] for f in fields}

    for key in answers:
        if key not in known:
            errors[key] = "unknown field"

    for f in fields:
        name = f["name"]
        value = answers.get(name)
        empty = value is None or (isinstance(value, str) and not value.strip())
        if empty:
            if f.get("required"):
                errors[name] = "required"
            continue
        try:
            clean[name] = _coerce(f["type"], value, f.get("options"))
        except ValueError as exc:
            errors[name] = str(exc)
    return clean, errors
