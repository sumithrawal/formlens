"""Stage 2 without the network: a fake HTTP transport plays back fixture responses."""
import json
import shutil
from dataclasses import replace
from pathlib import Path

import cv2
import httpx
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from app.cascade.cascade import run_document
from app.cascade.ocr_stage import OcrStage
from app.cascade.types import Stage
from app.cascade.vision_stage import (ModelSpec, ResponseCache, VisionConfig, VisionStage, cost_inr,
                                      load_vision_config, parse_answers)
from scripts.run_cascade_eval import choose_model, choose_threshold, sweep

FIX = Path(__file__).parent / "fixtures" / "vision"
FIELDS = [{"name": "name", "label": "Name:", "label_box": (30, 40, 120, 70)},
          {"name": "date", "label": "Date:", "label_box": (30, 150, 110, 180)}]
SPEC = ModelSpec("test/model", "test", "m-1", "https://example.invalid/v1", "TEST_VISION_KEY", 1.0, 2.0)


def fixture(name):
    return json.loads((FIX / name).read_text())


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_VISION_KEY", "sk-test-secret")
    return VisionConfig(models=[SPEC], usd_inr=100.0, human_review_inr_per_field=5.0, max_retries=3,
                        backoff_base_s=1.0, max_wait_s=30.0, cache_dir=str(tmp_path / "cache"))


class Server:
    """Plays back (status, body, headers) responses in order and records the requests."""

    def __init__(self, *responses):
        self.responses, self.requests, self.sleeps = list(responses), [], []

    def handler(self, request):
        self.requests.append(request)
        status, body, headers = self.responses.pop(0)
        return httpx.Response(status, json=body, headers=headers or {})

    def stage(self, cfg, **kw):
        return VisionStage(SPEC, cfg, transport=httpx.MockTransport(self.handler),
                           sleep=self.sleeps.append, **kw)


def ok(name="ok.json"):
    return (200, fixture(name), None)


# ---------- JSON validation + retry ----------
def test_valid_answer_and_request_shape(cfg):
    srv = Server(ok())
    stage = srv.stage(cfg)
    assert isinstance(stage, Stage)
    name, date = stage.run(b"png-bytes", FIELDS)
    assert (name.value, name.confidence, name.error) == ("Asha Rao", 0.92, None)
    assert (date.value, date.raw["raw_confidence"]) == ("12/05/1999", 0.81)
    body = json.loads(srv.requests[0].content)
    assert body["temperature"] == 0 and body["model"] == "m-1"
    assert body["response_format"]["json_schema"]["strict"] is True
    assert set(body["response_format"]["json_schema"]["schema"]["required"]) == {"name", "date"}
    assert body["messages"][1]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert srv.requests[0].headers["authorization"] == "Bearer sk-test-secret"
    assert "sk-test-secret" not in json.dumps([r.raw for r in (name, date)])   # the key is never stored


@pytest.mark.parametrize("bad", ["not_json.json", "wrong_shape.json"])
def test_invalid_json_is_retried_once(cfg, bad):
    srv = Server(ok(bad), ok())
    name, _ = srv.stage(cfg).run(b"png", FIELDS)
    assert len(srv.requests) == 2 and name.value == "Asha Rao"
    retry_msgs = json.loads(srv.requests[1].content)["messages"]
    assert retry_msgs[-1]["role"] == "user" and "not valid JSON" in retry_msgs[-1]["content"]
    assert name.raw["calls"] == 2


def test_invalid_json_twice_goes_to_human(cfg):
    srv = Server(ok("not_json.json"), ok("not_json.json"))
    results = srv.stage(cfg).run(b"png", FIELDS)
    assert len(srv.requests) == 2
    assert all(r.error == "bad_json" and r.value is None and not r.is_resolved(0.0) for r in results)


def test_field_missing_from_answer(cfg):
    srv = Server((200, {**fixture("ok.json"), "choices": [{"message": {"content": json.dumps(
        {"name": {"value": "Asha Rao", "confidence": 0.9}})}}]}, None))
    name, date = srv.stage(cfg).run(b"png", FIELDS)
    assert name.error is None and date.error == "missing_in_response" and date.value is None


def test_parse_answers_rules():
    assert parse_answers('{"a": {"value": 42, "confidence": 0.5}}')["a"].value == "42"   # numbers become text
    assert parse_answers('{"a": {"value": null, "confidence": 0}}')["a"].value is None
    for bad in ["[]", "nope", '{"a": {"value": "x"}}', '{"a": {"value": "x", "confidence": -0.1}}']:
        with pytest.raises(ValueError):
            parse_answers(bad)


# ---------- backoff, then route to human ----------
def test_429_backs_off_then_succeeds(cfg):
    srv = Server((429, {}, None), (503, {}, None), ok())
    name, _ = srv.stage(cfg).run(b"png", FIELDS)
    assert name.value == "Asha Rao" and len(srv.requests) == 3
    assert len(srv.sleeps) == 2 and 1.0 <= srv.sleeps[0] < 1.3 and 2.0 <= srv.sleeps[1] < 2.6  # 1s, then 2s


def test_persistent_429_marks_rate_limited_and_goes_to_human(cfg, tmp_path):
    srv = Server(*[(429, {}, None)] * 4)
    stage = srv.stage(cfg)
    results = stage.run(b"png", FIELDS)
    assert len(srv.requests) == 4 and len(srv.sleeps) == 3          # 1 try + 3 retries
    assert all(r.error == "rate_limited" and r.cost_inr == 0 for r in results)
    from app.cascade.cascade import DocumentRun
    run = DocumentRun(FIELDS, True, b"", ocr={}, vision={r.field: r for r in results})
    assert run.route("name", 0.9, 0.0) == (None, "human")
    assert not list((tmp_path / "cache").glob("*.json"))             # failures are never cached


def test_long_retry_after_gives_up_without_waiting(cfg):
    srv = Server((429, {}, {"retry-after": "3600"}))
    results = srv.stage(cfg).run(b"png", FIELDS)
    assert len(srv.requests) == 1 and srv.sleeps == []
    assert all(r.error == "rate_limited" for r in results)


def test_auth_error_is_not_retried(cfg):
    srv = Server((401, {"error": "bad key sk-test-secret"}, None))
    stage = srv.stage(cfg)
    assert all(r.error == "auth_error" for r in stage.run(b"png", FIELDS))
    assert len(srv.requests) == 1 and "sk-test-secret" not in (stage.stats.last_error or "")


def test_missing_key_makes_no_call(cfg, monkeypatch):
    monkeypatch.delenv("TEST_VISION_KEY")
    srv = Server()
    assert all(r.error == "no_api_key" for r in srv.stage(cfg).run(b"png", FIELDS))
    assert srv.requests == []


# ---------- cache ----------
def test_cache_hit_makes_no_call_and_costs_nothing(cfg):
    srv = Server(ok())
    first = srv.stage(cfg).run(b"png", FIELDS)
    stage2 = srv.stage(cfg)                                          # fresh stage, same cache folder
    again = stage2.run(b"png", FIELDS)
    assert len(srv.requests) == 1 and stage2.stats.calls == 0 and stage2.stats.cache_hits == 1
    assert [r.value for r in again] == [r.value for r in first]
    assert sum(r.cost_inr for r in again) == 0 and again[0].raw["cache_hit"] is True
    assert again[0].raw["notional_cost_inr"] == first[0].raw["notional_cost_inr"]   # reports stay comparable


def test_cache_key_changes_with_image_prompt_model_and_params():
    base = ResponseCache.key(b"img", "prompt", "m", {"temperature": 0})
    assert base == ResponseCache.key(b"img", "prompt", "m", {"temperature": 0})
    assert len({base, ResponseCache.key(b"img2", "prompt", "m", {"temperature": 0}),
                ResponseCache.key(b"img", "prompt2", "m", {"temperature": 0}),
                ResponseCache.key(b"img", "prompt", "m2", {"temperature": 0}),
                ResponseCache.key(b"img", "prompt", "m", {"temperature": 1})}) == 5


def test_different_fields_miss_the_cache(cfg):
    srv = Server(ok(), ok())
    stage = srv.stage(cfg)
    stage.run(b"png", FIELDS)
    assert stage.is_cached(b"png", FIELDS) and not stage.is_cached(b"png", FIELDS[:1])
    stage.run(b"png", FIELDS[:1])
    assert len(srv.requests) == 2


# ---------- cost ----------
def test_cost_from_usage_tokens(cfg):
    # 1000 prompt tokens x $1/1M + 200 completion tokens x $2/1M = $0.0014 -> x 100 INR/USD = 0.14 INR
    assert cost_inr({"prompt_tokens": 1000, "completion_tokens": 200}, SPEC, 100.0) == pytest.approx(0.14)
    assert cost_inr(None, SPEC, 100.0) == 0.0
    srv = Server(ok())
    results = srv.stage(cfg).run(b"png", FIELDS)
    assert sum(r.cost_inr for r in results) == pytest.approx(0.14)   # split across the call's fields


def test_retry_cost_counts_both_calls(cfg):
    srv = Server(ok("not_json.json"), ok())
    results = srv.stage(cfg).run(b"png", FIELDS)
    # not_json: 1000 in + 20 out = 0.104 INR; ok: 0.14 INR
    assert sum(r.cost_inr for r in results) == pytest.approx(0.104 + 0.14)


def test_shipped_vision_config():
    v = load_vision_config()
    assert not v.model("github/openai/gpt-4o").enabled                # retired service
    assert v.model("openai/gpt-4o-mini").usd_per_1m_in > 0 and v.usd_inr > 50
    with pytest.raises(KeyError):
        v.model("nope")


# ---------- threshold choice and model choice ----------
def test_choose_threshold_and_model():
    def r(t, acc, total, per_correct):
        return {"stage2_threshold": t, "accepted_accuracy": acc, "total_inr_per_doc": total,
                "inr_per_correct_doc": per_correct}

    # the cheapest passing row is neither the first nor the lowest passing threshold
    rows = [r(0.5, 0.90, 1.0, 1.0), r(0.7, 0.96, 3.0, 3.5), r(0.9, 0.99, 2.0, 2.5)]
    assert choose_threshold(rows, 0.95)["stage2_threshold"] == 0.9
    assert choose_threshold(rows, 0.995) is None
    # winner is not first, and cost per doc would pick a different model than cost per correct doc
    assert choose_model({"a": r(0.5, 0.99, 1.0, 4.0), "b": r(0.5, 0.96, 2.0, 2.5), "c": None}) == "b"
    assert choose_model({"c": None}) is None


# ---------- end to end on a recorded fixture ----------
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="tesseract not installed")
def test_cascade_end_to_end_on_fixture(cfg):
    img = Image.new("L", (900, 400), 255)
    d = ImageDraw.Draw(img)
    font = ImageFont.truetype(FONT, 30)
    d.text((30, 40), "Name:", font=font, fill=0)
    d.text((180, 40), "Asha Rao", font=font, fill=0)
    d.text((30, 250), "Signature:", font=font, fill=0)                # nothing written: OCR finds no value
    fields = [{"name": "name", "label": "Name:", "label_box": d.textbbox((30, 40), "Name:", font=font)},
              {"name": "signature", "label": "Signature:",
               "label_box": d.textbbox((30, 250), "Signature:", font=font)}]
    png = cv2.imencode(".png", np.array(img))[1].tobytes()

    srv = Server(ok("e2e_signature.json"))
    run = run_document(png, fields, OcrStage(calibrator=lambda raw: raw), 0.5, srv.stage(cfg))

    sent = json.loads(srv.requests[0].content)["messages"][1]["content"][0]["text"]
    assert '"signature"' in sent and '"name"' not in sent             # Stage 2 only got the unresolved field
    assert run.route("name", 0.5, 0.8) == ("Asha Rao", "ocr")
    assert run.route("signature", 0.5, 0.8) == ("A. Rao", "vision")
    assert run.route("signature", 0.5, 0.95) == (None, "human")

    rows = sweep([run], [{"name": "Asha Rao", "signature": "A. Rao"}], 0.5, cfg, "test/model")
    at = {r["stage2_threshold"]: r for r in rows}
    assert at[0.8]["accepted_accuracy"] == 1.0 and at[0.8]["human"] == 0 and at[0.8]["correct_docs"] == 1
    assert at[0.95]["human"] == 1 and at[0.95]["human_inr_per_doc"] == 5.0
    assert at[0.8]["model_inr_per_doc"] == pytest.approx((1200 * 1 + 30 * 2) / 1e6 * 100)


# ---------- hardening: answer checking ----------
@pytest.mark.parametrize("bad", [
    '{"a": {"value": true, "confidence": 0.5}}', '{"a": {"value": "x", "confidence": NaN}}',
    '{"a": "x"}', '{"a": {"confidence": 0.5}}', '```json\n{"a": {"value": "x", "confidence": 0.5}}\n```', "", None])
def test_parse_answers_rejects(bad):
    with pytest.raises(ValueError):
        parse_answers(bad)


def reply(content):
    """A 200 response with the given message content."""
    return (200, {**fixture("ok.json"), "choices": [{"message": {"content": content}}]}, None)


def test_null_content_is_retried_not_a_crash(cfg):
    srv = Server(reply(None), ok())
    name, _ = srv.stage(cfg).run(b"png", FIELDS)
    assert name.value == "Asha Rao" and len(srv.requests) == 2


@pytest.mark.parametrize("body", [{"choices": []}, {"choices": [{"message": None}]}, {}])
def test_200_without_an_answer_goes_to_human(cfg, body):
    srv = Server(*[(200, body, None)] * 4)                # retried like a 5xx: 1 try + 3 retries
    stage = srv.stage(cfg)
    results = stage.run(b"png", FIELDS)
    assert all(r.error == "bad_response" and not r.is_resolved(0.0) for r in results)
    assert len(srv.requests) == 4 and not stage.is_cached(b"png", FIELDS)


def test_200_with_non_json_body_does_not_crash(cfg):
    stage = VisionStage(SPEC, cfg, sleep=lambda s: None,
                        transport=httpx.MockTransport(lambda req: httpx.Response(200, text="<html>oops</html>")))
    results = stage.run(b"png", FIELDS)
    assert all(r.error and r.value is None for r in results)
    assert not stage.is_cached(b"png", FIELDS)                        # a broken reply is never replayed


@pytest.mark.parametrize("failure", [503, httpx.ConnectError])
def test_persistent_server_or_network_failure_is_rate_limited_and_not_cached(cfg, tmp_path, failure):
    seen = []

    def handler(request):
        seen.append(request)
        if failure == 503:
            return httpx.Response(503, json={})
        raise failure("down", request=request)

    stage = VisionStage(SPEC, cfg, transport=httpx.MockTransport(handler), sleep=lambda s: None)
    assert all(r.error == "rate_limited" for r in stage.run(b"png", FIELDS))
    assert len(seen) == 4 and not list((tmp_path / "cache").glob("*.json"))


# ---------- hardening: backoff ----------
@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
def test_retryable_statuses_back_off_exponentially(cfg, status):
    srv = Server(*[(status, {}, None)] * 3, ok())
    name, _ = srv.stage(cfg).run(b"png", FIELDS)
    assert name.error is None and len(srv.sleeps) == 3
    for wait, base in zip(srv.sleeps, (1.0, 2.0, 4.0)):
        assert base <= wait <= base * 1.25


def test_short_retry_after_is_honoured(cfg):
    srv = Server((429, {}, {"retry-after": "7"}), ok())
    stage = srv.stage(cfg)
    assert stage.run(b"png", FIELDS)[0].error is None
    assert srv.sleeps == [7.0] and stage.stats.calls == 2 and stage.stats.retries == 1


def test_network_error_is_retried_like_a_5xx(cfg):
    seen = []

    def handler(request):
        seen.append(request)
        if len(seen) == 1:
            raise httpx.ConnectError("down", request=request)
        return httpx.Response(200, json=fixture("ok.json"))

    stage = VisionStage(SPEC, cfg, transport=httpx.MockTransport(handler), sleep=lambda s: None)
    assert stage.run(b"png", FIELDS)[0].value == "Asha Rao" and len(seen) == 2


def test_other_4xx_is_not_retried(cfg):
    srv = Server((400, {"error": "bad request"}, None))
    stage = srv.stage(cfg)
    assert all(r.error == "http_400" for r in stage.run(b"png", FIELDS))
    assert len(srv.requests) == 1 and srv.sleeps == [] and stage.stats.errors == {"http_400": 1}


def test_rate_limit_during_the_json_retry(cfg):
    srv = Server(ok("not_json.json"), *[(429, {}, None)] * 4)
    results = srv.stage(cfg).run(b"png", FIELDS)
    assert all(r.error == "rate_limited" for r in results)
    assert sum(r.cost_inr for r in results) == pytest.approx(0.104)     # the answered call is still billed


def test_min_interval_paces_calls(cfg):
    srv = Server(ok(), ok())
    stage = VisionStage(replace(SPEC, min_interval_s=50.0), cfg,
                        transport=httpx.MockTransport(srv.handler), sleep=srv.sleeps.append)
    stage.run(b"one", FIELDS)
    stage.run(b"two", FIELDS)
    assert len(srv.sleeps) == 1 and 45 < srv.sleeps[0] <= 50


@pytest.mark.parametrize("status", [400, 401, 403])
def test_key_echoed_by_the_server_is_not_kept(cfg, status):
    srv = Server((status, {"error": "Incorrect API key provided: sk-test-secret"}, None))
    stage = srv.stage(cfg)
    results = stage.run(b"png", FIELDS)
    assert "sk-test-secret" not in (stage.stats.last_error or "")
    assert "sk-test-secret" not in json.dumps([r.raw for r in results])


# ---------- hardening: cache and cost ----------
def test_cache_key_parts_cannot_run_into_each_other():
    assert ResponseCache.key(b"ab", "c", "m", {}) != ResponseCache.key(b"a", "bc", "m", {})


def test_cached_answer_needs_no_key(cfg, monkeypatch):
    Server(ok()).stage(cfg).run(b"png", FIELDS)
    monkeypatch.delenv("TEST_VISION_KEY")
    assert Server().stage(cfg).run(b"png", FIELDS)[0].value == "Asha Rao"


def test_different_image_misses_and_failures_are_retried_next_run(cfg):
    srv = Server((401, {}, None), ok(), ok())
    assert srv.stage(cfg).run(b"one", FIELDS)[0].error == "auth_error"
    assert not srv.stage(cfg).is_cached(b"one", FIELDS)
    srv.stage(cfg).run(b"one", FIELDS)
    srv.stage(cfg).run(b"two", FIELDS)
    assert len(srv.requests) == 3


def test_no_fields_means_no_call(cfg):
    srv = Server()
    stage = srv.stage(cfg)
    assert stage.run(b"png", []) == [] and stage.is_cached(b"png", []) and srv.requests == []


def test_cost_is_split_evenly_and_uses_the_exchange_rate(cfg):
    a, b = Server(ok()).stage(cfg).run(b"png", FIELDS)
    assert a.cost_inr == b.cost_inr == pytest.approx(0.07)
    assert a.raw["notional_cost_inr"] == pytest.approx(0.07)
    assert cost_inr({"prompt_tokens": 1_000_000}, SPEC, 92.0) == pytest.approx(92.0)
    assert cost_inr({"completion_tokens": 1_000_000}, SPEC, 92.0) == pytest.approx(184.0)


@pytest.mark.parametrize("patch", [
    {"usd_inr": 0}, {"providers": {}},
    {"models": [{"id": "a", "provider": "p", "model": "m", "usd_per_1m_in": -1, "usd_per_1m_out": 1}]}])
def test_bad_vision_config_is_rejected(tmp_path, patch):
    good = {"usd_inr": 90, "providers": {"p": {"base_url": "https://example.invalid/v1", "key_env": "K"}},
            "models": [{"id": "a", "provider": "p", "model": "m", "usd_per_1m_in": 1, "usd_per_1m_out": 1}]}
    path = tmp_path / "c.yaml"
    path.write_text(json.dumps({"vision": good}))
    assert load_vision_config(path).models[0].enabled
    path.write_text(json.dumps({"vision": {**good, **patch}}))
    with pytest.raises(ValueError):
        load_vision_config(path)
