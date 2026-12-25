"""app/cascade/providers.py on its own: the HTTP client, without forms or cache."""
import json
import time
from email.utils import formatdate

import httpx
import pytest

from app.cascade.providers import (ModelSpec, ProviderClient, ProviderError, VisionConfig, load_vision_config,
                                   retry_after_seconds)

SPEC = ModelSpec("test/model", "test", "m-1", "https://example.invalid/v1", "TEST_VISION_KEY", 1.0, 2.0)
COMPLETION = {"choices": [{"message": {"content": "{}"}}]}


@pytest.fixture
def cfg(monkeypatch):
    monkeypatch.setenv("TEST_VISION_KEY", " sk-test-secret\n")
    return VisionConfig(models=[SPEC], usd_inr=100.0, human_review_inr_per_field=5.0, max_retries=2,
                        backoff_base_s=1.0, max_wait_s=30.0)


def client(cfg, *responses):
    queue, seen, sleeps = list(responses), [], []

    def handler(request):
        seen.append(request)
        return queue.pop(0)

    return ProviderClient(SPEC, cfg, httpx.MockTransport(handler), sleeps.append), seen, sleeps


def test_chat_posts_with_auth_and_returns_the_completion(cfg):
    c, seen, _ = client(cfg, httpx.Response(200, json=COMPLETION))
    assert c.chat({"model": "m-1"}) == COMPLETION
    assert str(seen[0].url) == "https://example.invalid/v1/chat/completions"
    assert seen[0].headers["authorization"] == "Bearer sk-test-secret"       # whitespace stripped
    assert json.loads(seen[0].content) == {"model": "m-1"} and (c.calls, c.retries) == (1, 0)


def test_chat_retries_then_gives_up_as_rate_limited(cfg):
    c, seen, sleeps = client(cfg, *[httpx.Response(429) for _ in range(3)])
    with pytest.raises(ProviderError) as err:
        c.chat({})
    assert err.value.kind == "rate_limited" and (c.calls, c.retries, len(sleeps)) == (3, 2, 2)


def test_missing_key(cfg, monkeypatch):
    monkeypatch.delenv("TEST_VISION_KEY")
    c, seen, _ = client(cfg)
    with pytest.raises(ProviderError) as err:
        c.chat({})
    assert err.value.kind == "no_api_key" and seen == []


@pytest.mark.parametrize("status,kind", [(401, "auth_error"), (403, "auth_error"), (404, "http_404")])
def test_error_detail_never_carries_a_key(cfg, status, kind):
    body = "bad key sk-test-secret (sk-other123) Bearer abc.def"
    c, _, sleeps = client(cfg, httpx.Response(status, text=body))
    with pytest.raises(ProviderError) as err:
        c.chat({})
    assert err.value.kind == kind and sleeps == []
    for secret in ("sk-test-secret", "sk-other123", "abc.def"):
        assert secret not in err.value.detail


def test_retry_after_header_forms():
    assert retry_after_seconds("7") == 7.0 and retry_after_seconds("-3") == 0.0
    assert retry_after_seconds(formatdate(time.time() + 100, usegmt=True)) == pytest.approx(100, abs=5)
    for junk in (None, "", "soon", "nan", "inf"):
        assert retry_after_seconds(junk) is None


def test_validation_forms_must_be_a_positive_whole_number(tmp_path):
    path = tmp_path / "c.yaml"
    for bad in (0, "ten", 1.5):
        path.write_text(json.dumps({"vision": {"usd_inr": 90, "validation_forms": bad}}))
        with pytest.raises(ValueError, match="validation_forms"):
            load_vision_config(path)
