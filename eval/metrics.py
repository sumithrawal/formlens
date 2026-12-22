"""Score a proposed template against a hand-written answer key.

A proposed field counts as found if its label is close to an unmatched
true label. Precision asks "of what the model listed, how much was real?"
Recall asks "of what is really on the form, how much did the model find?"
"""
from __future__ import annotations

from difflib import SequenceMatcher
from typing import Any

from app.extractor import to_snake

MATCH_THRESHOLD = 0.8


def _sim(a: str, b: str) -> float:
    return SequenceMatcher(None, to_snake(a), to_snake(b)).ratio()


def match_fields(
    predicted: list[dict[str, Any]], truth: list[dict[str, Any]]
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Greedy one-to-one matching of predicted fields to true fields by label."""
    candidates = sorted(
        (
            (_sim(p["label"], t["label"]), i, j)
            for i, p in enumerate(predicted)
            for j, t in enumerate(truth)
        ),
        reverse=True,
    )
    used_p: set[int] = set()
    used_t: set[int] = set()
    pairs = []
    for score, i, j in candidates:
        if score < MATCH_THRESHOLD:
            break
        if i in used_p or j in used_t:
            continue
        used_p.add(i)
        used_t.add(j)
        pairs.append((predicted[i], truth[j]))
    return pairs


def score_form(predicted: list[dict[str, Any]], truth: list[dict[str, Any]]) -> dict[str, int]:
    """Raw counts for one form. Counts (not ratios) so forms can be summed."""
    pairs = match_fields(predicted, truth)
    tp = len(pairs)
    return {
        "tp": tp,
        "fp": len(predicted) - tp,
        "fn": len(truth) - tp,
        "type_correct": sum(1 for p, t in pairs if p["type"] == t["type"]),
    }


def summarize(counts: list[dict[str, int]]) -> dict[str, float]:
    """Combine per-form counts into precision, recall, F1 and type accuracy."""
    tp = sum(c["tp"] for c in counts)
    fp = sum(c["fp"] for c in counts)
    fn = sum(c["fn"] for c in counts)
    typ = sum(c["type_correct"] for c in counts)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "type_accuracy": round(typ / tp, 4) if tp else 0.0,
        "forms": len(counts),
    }
