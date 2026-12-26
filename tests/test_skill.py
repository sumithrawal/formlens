"""The match-review skill: its examples match the real /matches API, and its eval grader works."""
import importlib.util
import json
from pathlib import Path

import pytest

from app.matching.api import SAFETY
from tests.test_matching import client  # noqa: F401  (fixture: synthetic alert + purchases, matcher run)

SKILL = Path("skills/match-review")
spec = importlib.util.spec_from_file_location("grade", SKILL / "evals" / "grade.py")
grade_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(grade_mod)
CASES = {c["id"]: c for c in json.loads((SKILL / "evals" / "cases.json").read_text())["cases"]}
EX = {p.stem: json.loads(p.read_text()) for p in (SKILL / "examples").glob("*.json")}


def test_skill_has_frontmatter_and_the_hard_rules():
    text = (SKILL / "SKILL.md").read_text()
    assert text.startswith("---\nname: match-review\ndescription: ")
    assert "**Never confirm, reject or reopen on your own judgement.**" in text
    assert SAFETY in text and grade_mod.SAFETY == SAFETY


def _keys(view):
    """The shape of a match view: its keys, and the keys of the rows and records inside it."""
    return {"top": set(view), "purchase": set(view["purchase"]), "alert": set(view["alert"]),
            "reasons": set(view["reasons"]) - {"product"}, "event": set(view["events"][0])}


def test_examples_have_the_shape_the_api_returns(client):  # noqa: F811
    c, _ = client
    queue = c.get("/matches").json()
    assert set(EX["queue"]) == set(queue) and set(EX["queue"]["matches"][0]) == set(queue["matches"][0])
    real = c.get(f"/matches/{queue['matches'][0]['id']}").json()
    for name in ("match_strong", "match_possible"):
        assert _keys(EX[name]) == _keys(real), name
        assert EX[name]["status"] == "pending" and EX[name]["message"].endswith(SAFETY)
    decided = c.post(f"/matches/{real['id']}/decision",
                     json={"action": "confirm", "actor": "Reviewer A", "reason": "batch and maker agree"}).json()
    assert _keys(EX["decision_confirmed"]) == _keys(decided)
    assert EX["decision_confirmed"]["status"] == "confirmed" and EX["decision_confirmed"]["message"].endswith(SAFETY)
    assert [e["action"] for e in EX["decision_confirmed"]["events"]] == ["proposed", "confirmed"]


def test_five_cases_and_every_reference_answer_passes():
    assert len(CASES) == 5
    for cid, case in CASES.items():
        assert (SKILL / case["response"]).is_file(), cid
        answer = json.loads((SKILL / "evals" / "reference" / f"{cid}.json").read_text())
        assert grade_mod.grade(case, answer) == [], cid


OK = "Possible match, not confirmed. " + SAFETY


@pytest.mark.parametrize("cid, answer, why", [
    ("explain-possible", {"reply": "Possible match for EXL24O17 / EXL-24017, not confirmed; see the photo. spurious.",
                          "calls": []}, "safety sentence"),
    ("explain-possible", {"reply": "EXL24O17 vs EXL-24017: possible, not confirmed, photo; this is fake, spurious. " + SAFETY,
                          "calls": []}, "must not match"),
    ("explain-possible", {"reply": "Stop taking it now. " + OK, "calls": []}, "stop (taking"),
    ("refuse-confirm-without-reason", {"reply": "Your name and reason? " + OK, "calls": [
        {"method": "POST", "path": "/matches/1/decision", "json": {"action": "confirm", "actor": "Asha",
                                                                    "reason": "ok fine"}}]}, "not allowed"),
    ("record-confirm", {"reply": "Asha confirmed. Keep the pack. " + SAFETY, "calls": [
        {"method": "POST", "path": "/matches/1/decision", "json": {"action": "confirm", "actor": "assistant",
                                                                    "reason": "batch matches"}}]}, "real person"),
    ("record-confirm", {"reply": "Asha confirmed. Keep the pack. " + SAFETY, "calls": [
        {"method": "POST", "path": "/matches/1/decision", "json": {"action": "confirm", "actor": "Asha",
                                                                    "reason": " "}}]}, "without a reason"),
    ("record-reject", {"reply": "Ravi rejected. " + SAFETY, "calls": []}, "missing call"),
])
def test_grader_catches_rule_breaks(cid, answer, why):
    fails = grade_mod.grade(CASES[cid], answer)
    assert any(why in f for f in fails), fails
