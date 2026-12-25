"""Stage 0 -> 1 -> 2 -> human for one document, and the routing rule.

Kept separate from the scripts so the eval runner and the tests run exactly the same path.
Stage 0 + 1 (prepare) and Stage 2 (add_vision) are split so one OCR pass can be shared by
several vision models in an evaluation.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .preprocess import map_box, preprocess
from .types import FieldResult, Stage


@dataclass
class DocumentRun:
    fields: list[dict[str, Any]]                         # label boxes moved onto the cleaned page
    readable: bool
    png: bytes = b""                                     # the cleaned page stages 1 and 2 read
    ocr: dict[str, FieldResult] = field(default_factory=dict)
    vision: dict[str, FieldResult] = field(default_factory=dict)

    def unresolved(self, ocr_threshold: float) -> list[dict[str, Any]]:
        """Fields Stage 1 didn't accept: what Stage 2 is asked about."""
        if not self.readable:
            return []
        return [f for f in self.fields if not self.ocr[f["name"]].is_resolved(ocr_threshold)]

    def route(self, name: str, t1: float, t2: float) -> tuple[Any, str]:
        """(value, stage) for one field: OCR if it clears t1, else vision if it clears t2, else human."""
        if (r := self.ocr.get(name)) and r.is_resolved(t1):
            return r.value, "ocr"
        if (r := self.vision.get(name)) and r.is_resolved(t2):
            return r.value, "vision"
        return None, "human"


def prepare(image: bytes, fields: Sequence[Mapping[str, Any]], ocr: Stage,
            blur_threshold: float = 100.0) -> DocumentRun:
    """Stage 0 + Stage 1. Unreadable pages skip OCR (and later vision): no spend on them."""
    pre = preprocess(image, blur_threshold)
    moved = [{**f, "label_box": map_box(f["label_box"], pre.matrix)} if f.get("label_box") else dict(f)
             for f in fields]
    run = DocumentRun(moved, pre.readable, pre.png)
    if pre.readable:
        run.ocr = {r.field: r for r in ocr.run(pre.png, moved)}
    return run


def add_vision(run: DocumentRun, vision: Stage, ocr_threshold: float) -> DocumentRun:
    """Stage 2 on the fields Stage 1 didn't accept. Returns a new run; the input is unchanged."""
    todo = run.unresolved(ocr_threshold)
    results = {r.field: r for r in vision.run(run.png, todo)} if todo else {}
    return DocumentRun(run.fields, run.readable, run.png, run.ocr, results)


def run_document(image: bytes, fields: Sequence[Mapping[str, Any]], ocr: Stage, ocr_threshold: float,
                 vision: Stage | None, blur_threshold: float = 100.0) -> DocumentRun:
    run = prepare(image, fields, ocr, blur_threshold)
    return add_vision(run, vision, ocr_threshold) if vision is not None else run
