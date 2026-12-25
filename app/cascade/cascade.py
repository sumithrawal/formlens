"""Stage 0 -> A -> 1 -> 2 -> human for one document, and the routing rule.

Stage A (template memory) only decides WHICH fields stages 1 and 2 read:
- reuse:   the best confirmed template is close enough -> use its stored field list
- partial: a person picks one of the top 3 (pick callback); no pick -> today's flow
- cold:    nothing close -> today's flow (the caller's proposed fields)
Any Stage A problem (no memory, lookup error, template with no fields, unreadable page) also
falls back to today's flow, so Stage A can only save work, never block a document.

Kept separate from the scripts so the eval runner and the tests run exactly the same path.
Stage 0 + 1 (prepare) and Stage 2 (add_vision) are split so one OCR pass can be shared by
several vision models in an evaluation.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol

from .preprocess import map_box, preprocess
from .types import FieldResult, Stage

if TYPE_CHECKING:  # typing only; template_memory imports psycopg and yaml
    from .template_memory import LookupResult, Match


class TemplateLookup(Protocol):
    """What the cascade needs from Stage A (TemplateMemory satisfies it)."""
    def lookup(self, png: bytes) -> LookupResult: ...
    def fields(self, template_id: str) -> list[dict[str, Any]]: ...


Picker = Callable[[Sequence["Match"]], "str | None"]   # partial zone: a person picks a template id, or None


@dataclass(frozen=True)
class TemplateChoice:
    """Stage A's decision for one document, kept for the audit trail."""
    zone: Literal["reuse", "partial", "cold"]
    source: Literal["memory", "person", "fallback"]     # where the field list came from
    fields: list[dict[str, Any]]
    template_id: str | None = None
    distance: float | None = None                       # best match's cosine distance
    candidates: tuple = ()                              # the top-k Match objects
    reason: str = ""


def choose_template(png: bytes, fallback_fields: Sequence[Mapping[str, Any]],
                    memory: TemplateLookup | None, pick: Picker | None = None) -> TemplateChoice:
    """Stage A. fallback_fields = today's flow (already in cleaned-page coordinates)."""
    fallback = [dict(f) for f in fallback_fields]
    if memory is None:
        return TemplateChoice("cold", "fallback", fallback, reason="no template memory")
    try:
        res = memory.lookup(png)
    except Exception as e:   # Stage A is an optimisation: a broken lookup must not stop the document
        return TemplateChoice("cold", "fallback", fallback, reason=f"lookup failed: {type(e).__name__}")
    best = res.best
    base = dict(distance=best.distance if best else None, candidates=tuple(res.matches))
    if res.zone == "cold" or best is None:
        return TemplateChoice("cold", "fallback", fallback, reason="no template close enough", **base)

    chosen, source = best.template_id, "memory"
    if res.zone == "partial":
        picked = pick(res.matches) if pick else None
        if picked is None:
            return TemplateChoice("partial", "fallback", fallback, reason="no template picked", **base)
        if picked not in {m.template_id for m in res.matches}:
            return TemplateChoice("partial", "fallback", fallback, reason="picked id not among candidates", **base)
        chosen, source = picked, "person"
    try:
        tfields = memory.fields(chosen)
    except Exception as e:
        return TemplateChoice(res.zone, "fallback", fallback, chosen,
                              reason=f"template fields failed: {type(e).__name__}", **base)
    if not tfields:
        return TemplateChoice(res.zone, "fallback", fallback, chosen, reason="template has no fields", **base)
    return TemplateChoice(res.zone, source, [dict(f) for f in tfields], chosen,
                          reason="reused template" if source == "memory" else "person picked template", **base)


@dataclass
class DocumentRun:
    fields: list[dict[str, Any]]                         # label boxes moved onto the cleaned page
    readable: bool
    png: bytes = b""                                     # the cleaned page stages 1 and 2 read
    ocr: dict[str, FieldResult] = field(default_factory=dict)
    vision: dict[str, FieldResult] = field(default_factory=dict)
    template: TemplateChoice | None = None               # Stage A's decision (None = Stage A not run)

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
            blur_threshold: float = 100.0, memory: TemplateLookup | None = None,
            pick: Picker | None = None) -> DocumentRun:
    """Stage 0 + (Stage A when a memory is given) + Stage 1.

    fields: today's flow (the proposed template), in original-image coordinates.
    Unreadable pages skip Stage A, OCR and later vision: no spend on them.
    A template from memory keeps its stored fields as they are (they belong to a cleaned page).
    """
    pre = preprocess(image, blur_threshold)
    moved = [{**f, "label_box": map_box(f["label_box"], pre.matrix)} if f.get("label_box") else dict(f)
             for f in fields]
    choice = None
    if memory is not None:
        choice = (choose_template(pre.png, moved, memory, pick) if pre.readable else
                  TemplateChoice("cold", "fallback", moved, reason="unreadable page"))
        moved = choice.fields
    run = DocumentRun(moved, pre.readable, pre.png, template=choice)
    if pre.readable:
        run.ocr = {r.field: r for r in ocr.run(pre.png, moved)}
    return run


def add_vision(run: DocumentRun, vision: Stage, ocr_threshold: float) -> DocumentRun:
    """Stage 2 on the fields Stage 1 didn't accept. Returns a new run; the input is unchanged."""
    todo = run.unresolved(ocr_threshold)
    results = {r.field: r for r in vision.run(run.png, todo)} if todo else {}
    return DocumentRun(run.fields, run.readable, run.png, run.ocr, results, run.template)


def run_document(image: bytes, fields: Sequence[Mapping[str, Any]], ocr: Stage, ocr_threshold: float,
                 vision: Stage | None, blur_threshold: float = 100.0,
                 memory: TemplateLookup | None = None, pick: Picker | None = None) -> DocumentRun:
    run = prepare(image, fields, ocr, blur_threshold, memory, pick)
    return add_vision(run, vision, ocr_threshold) if vision is not None else run
