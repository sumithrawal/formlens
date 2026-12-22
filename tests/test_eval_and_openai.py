import json

import httpx
import pytest

from app.extractor import OpenAIExtractor, get_extractor
from eval.metrics import score_form, summarize

TRUTH = [
    {"label": "Full name", "type": "text"},
    {"label": "Date of birth", "type": "date"},
    {"label": "Age", "type": "integer"},
]


def test_perfect_prediction():
    c = score_form([dict(f) for f in TRUTH], TRUTH)
    assert c == {"tp": 3, "fp": 0, "fn": 0, "type_correct": 3}
    s = summarize([c])
    assert s["precision"] == s["recall"] == s["f1"] == s["type_accuracy"] == 1.0


def test_missing_extra_and_wrong_type():
    predicted = [
        {"label": "Full Name", "type": "text"},        # found (case differs)
        {"label": "Date of birth", "type": "text"},    # found, wrong type
        {"label": "Signature", "type": "text"},        # extra, not on the form
    ]                                                   # "Age" is missing
    c = score_form(predicted, TRUTH)
    assert c == {"tp": 2, "fp": 1, "fn": 1, "type_correct": 1}
    s = summarize([c])
    assert s["precision"] == pytest.approx(0.6667, abs=1e-3)
    assert s["recall"] == pytest.approx(0.6667, abs=1e-3)
    assert s["type_accuracy"] == 0.5


def test_each_true_field_matches_only_once():
    predicted = [{"label": "Full name", "type": "text"}, {"label": "Full name", "type": "text"}]
    c = score_form(predicted, [{"label": "Full name", "type": "text"}])
    assert c["tp"] == 1 and c["fp"] == 1


def test_empty_prediction_scores_zero_without_crashing():
    c = score_form([], TRUTH)
    s = summarize([c])
    assert s["recall"] == 0.0 and s["precision"] == 0.0 and s["f1"] == 0.0


def _extractor_with(handler) -> OpenAIExtractor:
    return OpenAIExtractor(client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_openai_extractor_parses_and_normalizes(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-real")
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        content = json.dumps(
            {"name": "Survey", "fields": [{"label": "Your Name", "type": "text", "required": True}]}
        )
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    out = _extractor_with(handler).propose(b"\x89PNG fake")
    assert out["fields"][0]["name"] == "your_name"
    assert seen["auth"] == "Bearer test-key-not-real"
    assert seen["body"]["response_format"] == {"type": "json_object"}
    assert seen["body"]["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_openai_errors_do_not_leak_the_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-super-secret")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "Incorrect API key provided"}})

    with pytest.raises(ValueError) as exc:
        _extractor_with(handler).propose(b"x")
    assert "401" in str(exc.value)
    assert "sk-super-secret" not in str(exc.value)


def test_openai_bad_json_from_model(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "k")

    def handler(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": "not json"}}]})

    with pytest.raises(ValueError, match="valid JSON"):
        _extractor_with(handler).propose(b"x")


def test_missing_key_gives_clear_error(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("EXTRACTOR", "openai")
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        get_extractor()
