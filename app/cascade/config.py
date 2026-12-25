"""Load and check cascade.yaml."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from app.validation import FIELD_TYPES

DEFAULT_PATH = Path(__file__).with_name("cascade.yaml")
KNOWN_STAGES = {"preprocess", "template_memory", "ocr", "vision", "human"}


@dataclass(frozen=True)
class CascadeConfig:
    threshold: float
    stages: tuple[str, ...]
    field_type_thresholds: dict[str, float] = field(default_factory=dict)
    accuracy_floor_f1: float = 0.95
    blur_threshold: float = 100.0   # stage 0: variance of Laplacian below this = unreadable

    def threshold_for(self, field_type: str) -> float:
        return self.field_type_thresholds.get(field_type, self.threshold)


def _prob(name: str, v: Any) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0.0 <= v <= 1.0:
        raise ValueError(f"{name} must be a number between 0 and 1, got {v!r}")
    return float(v)


def load_config(path: str | Path = DEFAULT_PATH) -> CascadeConfig:
    """Read the YAML file and raise ValueError with a clear message if anything is wrong."""
    raw = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(raw, dict):
        raise ValueError("cascade config must be a mapping")

    threshold = _prob("threshold", raw.get("threshold"))
    floor = _prob("accuracy_floor_f1", raw.get("accuracy_floor_f1", 0.95))

    overrides = raw.get("field_type_thresholds") or {}
    if not isinstance(overrides, dict):
        raise ValueError("field_type_thresholds must be a mapping")
    for ftype in overrides:
        if ftype not in FIELD_TYPES:
            raise ValueError(f"unknown field type in field_type_thresholds: {ftype!r}")
    overrides = {k: _prob(f"field_type_thresholds.{k}", v) for k, v in overrides.items()}

    blur = raw.get("preprocess", {}).get("blur_threshold", 100.0)
    if isinstance(blur, bool) or not isinstance(blur, (int, float)) or blur < 0:
        raise ValueError(f"preprocess.blur_threshold must be a number >= 0, got {blur!r}")

    stages = raw.get("stages")
    if not isinstance(stages, list) or not stages:
        raise ValueError("stages must be a non-empty list")
    unknown = [s for s in stages if s not in KNOWN_STAGES]
    if unknown:
        raise ValueError(f"unknown stages: {unknown}; known: {sorted(KNOWN_STAGES)}")
    if len(set(stages)) != len(stages):
        raise ValueError("stages must not repeat")
    if stages[0] != "preprocess" or stages[-1] != "human":
        raise ValueError("stages must start with preprocess and end with human")

    return CascadeConfig(
        threshold=threshold,
        stages=tuple(stages),
        field_type_thresholds=overrides,
        accuracy_floor_f1=floor,
        blur_threshold=float(blur),
    )
