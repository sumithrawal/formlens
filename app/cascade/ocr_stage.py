"""Stage 1: Tesseract OCR + a layout rule that finds each known label's answer.

Warm case: the template already knows where each label sits on the page (field["label_box"],
in the coordinates of the image this stage receives). The rule takes the nearest text to the
right of the label on the same line, or else the first line just below it.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import pytesseract

from .types import FieldResult

Box = tuple[float, float, float, float]   # x0, y0, x1, y1

# How much to trust each way of finding the answer (multiplies the OCR word confidence).
# right: on the label's line, close to it. right_far: on the line but far away (may belong to
# something else). below: nothing on the line, so the first line underneath.
PENALTY = {"right": 1.0, "right_far": 0.8, "below": 0.85}
NEAR = 3.0   # "close" = first word starts within 3 label-heights of the label's right edge


@dataclass(frozen=True)
class Word:
    text: str
    conf: float   # Tesseract's word confidence, 0..1
    box: Box


@dataclass(frozen=True)
class Pick:
    text: str
    words: tuple[Word, ...]
    rule: str     # right | right_far | below


def ocr_words(gray: np.ndarray, psm: int = 11) -> list[Word]:
    """All words on the page with boxes. psm 11 = sparse text: forms are scattered, not prose."""
    d = pytesseract.image_to_data(gray, config=f"--psm {psm}", output_type=pytesseract.Output.DICT)
    words = []
    for text, conf, x, y, w, h in zip(d["text"], d["conf"], d["left"], d["top"], d["width"], d["height"]):
        if text.strip() and float(conf) >= 0:          # conf -1 marks layout rows, not words
            words.append(Word(text.strip(), float(conf) / 100, (x, y, x + w, y + h)))
    return words


def _center_inside(word: Word, box: Box) -> bool:
    cx, cy = (word.box[0] + word.box[2]) / 2, (word.box[1] + word.box[3]) / 2
    return box[0] <= cx <= box[2] and box[1] <= cy <= box[3]


def _v_overlap(a: Box, b: Box) -> float:
    """Vertical overlap as a share of the shorter box: 1.0 = same line."""
    inter = min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, inter) / max(1.0, min(a[3] - a[1], b[3] - b[1]))


def _chain(words: list[Word], start_x: float, max_first_gap: float, max_gap: float, stop_x: float) -> list[Word]:
    """Left-to-right run of words: first within max_first_gap of start_x, then no big gaps."""
    run: list[Word] = []
    for w in sorted(words, key=lambda w: w.box[0]):
        if w.box[2] > stop_x:
            break
        edge = run[-1].box[2] if run else start_x
        if w.box[0] - edge > (max_gap if run else max_first_gap):
            break
        run.append(w)
    return run


def pick_value(label: Box, words: Sequence[Word], label_boxes: Sequence[Box], page_width: float) -> Pick | None:
    """Text right of the label on the same line; only if there is none, the first line below.

    On forms the answer is nearly always beside its label; the line below is often the next
    row's label or answer, so "below" is a fallback, never a competitor.
    """
    h = max(1.0, label[3] - label[1])
    free = [w for w in words if not any(_center_inside(w, b) for b in label_boxes)]  # never read a label

    # Right: same line, starting after the label, stopping at the next label on that line.
    stop = min([b[0] for b in label_boxes if b[0] >= label[2] - 1 and _v_overlap(b, label) >= 0.5],
               default=float("inf"))
    same_line = [w for w in free if w.box[0] >= label[2] - 2 and _v_overlap(w.box, label) >= 0.5]
    right = _chain(same_line, label[2], 0.4 * page_width, 2.5 * h, stop)

    # Below: the first text line under the label, roughly in the label's column.
    under = [w for w in free if label[3] - 2 <= w.box[1] <= label[3] + 3 * h
             and w.box[2] >= label[0] - h and w.box[0] <= label[2] + 0.25 * page_width]
    below: list[Word] = []
    if under:
        top = min(under, key=lambda w: w.box[1])
        line = [w for w in under if _v_overlap(w.box, top.box) >= 0.5]
        blocked = any(b[1] >= label[3] - 2 and b[3] <= top.box[1] + 2 and b[2] >= label[0] and b[0] <= label[2]
                      for b in label_boxes if b != label)   # another label sits between
        if not blocked:
            below = _chain(line, min(w.box[0] for w in line), 0, 2.5 * h, float("inf"))

    if right:
        near = (right[0].box[0] - label[2]) <= NEAR * h
        chosen, rule = right, ("right" if near else "right_far")
    elif below:
        chosen, rule = below, "below"
    else:
        return None
    return Pick(" ".join(w.text for w in chosen), tuple(chosen), rule)


def raw_confidence(pick: Pick | None) -> float:
    """Mean OCR word confidence, scaled down when the rule had to guess. Not calibrated."""
    if pick is None:
        return 0.0
    return float(np.mean([w.conf for w in pick.words])) * PENALTY[pick.rule]


class OcrStage:
    """Implements the Stage protocol. Pass a calibrator to turn raw scores into probabilities."""

    name = "ocr"

    def __init__(self, calibrator: Callable[[float], float] | None = None, psm: int = 11) -> None:
        self.calibrator = calibrator
        self.psm = psm
        self.model = f"tesseract-{pytesseract.get_tesseract_version()}"

    def run(self, image_png: bytes, fields: Sequence[Mapping[str, Any]]) -> list[FieldResult]:
        gray = cv2.imdecode(np.frombuffer(image_png, np.uint8), cv2.IMREAD_GRAYSCALE)
        words = ocr_words(gray, self.psm)
        label_boxes = [tuple(f["label_box"]) for f in fields if f.get("label_box")]
        results = []
        for f in fields:
            if not f.get("label_box"):
                results.append(FieldResult(f["name"], None, 0.0, 0.0, self.name, self.model,
                                           error="no_label_box"))
                continue
            pick = pick_value(tuple(f["label_box"]), words, label_boxes, gray.shape[1])
            raw = raw_confidence(pick)
            conf = float(self.calibrator(raw)) if self.calibrator else raw
            results.append(FieldResult(
                field=f["name"],
                value=pick.text if pick else None,
                confidence=min(1.0, max(0.0, conf)),
                cost_inr=0.0,                      # runs on our own CPU
                stage=self.name,
                model=self.model,
                raw={"raw_confidence": round(raw, 4), "rule": pick.rule if pick else None,
                     "psm": self.psm,
                     "word_confs": [round(w.conf, 2) for w in pick.words] if pick else []},
            ))
        return results
