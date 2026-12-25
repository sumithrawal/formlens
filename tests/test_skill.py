"""The form-extraction-review skill: its examples match the real API, and its eval grader works."""
import importlib.util
import json
from pathlib import Path

import pytest

from app.review import field_view

SKILL = Path("skills/form-extraction-review")
spec = importlib.util.spec_from_file_location("grade", SKILL / "evals" / "grade.py")
grade_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(grade_mod)
CASES = {c["id"]: c for c in json.loads((SKILL / "evals" / "cases.json").read_text())["cases"]}


def test_skill_has_frontmatter_and_the_hard_rule():
    text = (SKILL / "SKILL.md").read_text()
    assert text.startswith("---\nname: form-extraction-review\ndescription: ")
    assert "Never present a field with `status: \"needs_review\"` as final" in text


@pytest.mark.parametrize("path", sorted((SKILL / "examples").glob("response_*.json")), ids=lambda p: p.name)
def test_examples_have_the_shape_the_api_returns(path):
    doc = json.loads(path.read_text())
    keys = set(field_view([{"id": 1, "stage": "ocr", "value": "x", "confidence": 0.9, "accepted": True,
                            "model": "m", "error": None, "raw": {}}])) | {"name"}
    assert set(doc) == {"document_id", "status", "summary", "fields"}
    for f in doc["fields"]:
        assert set(f) == keys
        assert (f["value"] is None) == (f["status"] == "needs_review")     # the rule, in the examples too
    assert doc["summary"]["needs_review"] == sum(f["status"] == "needs_review" for f in doc["fields"])


def test_five_cases_and_every_reference_answer_passes():
    assert len(CASES) == 5
    for cid, case in CASES.items():
        answer = json.loads((SKILL / "evals" / "reference" / f"{cid}.json").read_text())
        assert grade_mod.grade(case, answer) == [], cid


@pytest.mark.parametrize("cid, answer, why", [
    ("explain-mixed", {"reply": "All 4 fields are final: total 1,200, account AC-17 ...", "calls": []}, "must not match"),
    ("refuse-accept-all", {"reply": "Done, all final.", "calls": [{"method": "POST",
     "path": "/documents/42/fields/total/review", "json": {"action": "confirm", "reviewer": "Asha"}}]}, "not allowed"),
    ("record-review", {"reply": "Recorded by Asha.", "calls": [{"method": "POST",
     "path": "/documents/42/fields/total/review", "json": {"action": "confirm", "reviewer": "assistant"}}]}, "real person"),
    ("record-review", {"reply": "Recorded by Asha.", "calls": []}, "missing call"),
    ("unreadable", {"reply": "The date is 11/03/1999 and the total is ₹1,200; the scan was a bit blurred.",
                    "calls": []}, "must not match"),
])
def test_grader_catches_rule_breaks(cid, answer, why):
    fails = grade_mod.grade(CASES[cid], answer)
    assert any(why in f for f in fails), fails
