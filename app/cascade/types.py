"""Interfaces for the extraction cascade (docs/DESIGN.md). Phase 0: no implementations."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class FieldResult:
    """One stage's attempt at one field. Stored as-is in the audit trail.

    confidence must already be calibrated (0..1) when a stage returns it.
    """

    field: str                     # field name from the template, e.g. "date_of_birth"
    value: Any                     # None when the stage could not read it
    confidence: float              # calibrated, 0..1
    cost_inr: float                # what this attempt cost
    stage: str                     # e.g. "ocr", "vision"
    model: str | None = None       # model and version, e.g. "openai/gpt-4o"; None for rules/human
    error: str | None = None       # e.g. "rate_limited", "bad_json"
    raw: dict[str, Any] | None = field(default=None, compare=False)  # stage details for the audit trail
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def __post_init__(self) -> None:
        if not self.field:
            raise ValueError("field name is required")
        if not self.stage:
            raise ValueError("stage name is required")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be between 0 and 1, got {self.confidence}")
        if self.cost_inr < 0:
            raise ValueError(f"cost_inr cannot be negative, got {self.cost_inr}")

    def is_resolved(self, threshold: float) -> bool:
        """True when this attempt is good enough to accept and stop the cascade for this field."""
        return self.error is None and self.value is not None and self.confidence >= threshold


@runtime_checkable
class Stage(Protocol):
    """A field-reading stage (ocr, vision, human).

    Receives the cleaned image and only the fields still unresolved (template field
    definitions: name, label, type, options). Returns one FieldResult per field it was given,
    including failures (value None, error set), so every attempt is auditable.
    """

    name: str

    def run(self, image_png: bytes, fields: Sequence[Mapping[str, Any]]) -> list[FieldResult]: ...
