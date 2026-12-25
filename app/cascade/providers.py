"""Vision providers: which models exist (cascade.yaml), what they cost, and how to call them.

One client for every OpenAI-compatible chat-completions API: auth, pacing, and exponential
backoff on 429/5xx. It knows nothing about forms, prompts or the cache (see vision_stage.py).
The API key is read from the environment at call time and never put in an error or a log.
"""
from __future__ import annotations

import math
import os
import random
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

import httpx
import yaml

from .config import DEFAULT_PATH

RETRYABLE = {429, 500, 502, 503, 504}


# ---------- config ----------
@dataclass(frozen=True)
class ModelSpec:
    id: str                    # our name, e.g. "openai/gpt-4o-mini"; used in reports, cache, DB
    provider: str
    model: str                 # the provider's model id
    base_url: str
    key_env: str
    usd_per_1m_in: float
    usd_per_1m_out: float
    enabled: bool = True
    min_interval_s: float = 0.0

    def has_key(self) -> bool:
        return bool(os.getenv(self.key_env))


@dataclass(frozen=True)
class VisionConfig:
    models: list[ModelSpec]
    usd_inr: float
    human_review_inr_per_field: float
    calibration_forms: int = 30
    max_retries: int = 4
    backoff_base_s: float = 2.0
    max_wait_s: float = 60.0
    cache_dir: str = "data/cache"
    validation_forms: int = 10   # train forms the threshold is picked on

    def model(self, model_id: str) -> ModelSpec:
        for m in self.models:
            if m.id == model_id:
                return m
        raise KeyError(f"unknown model {model_id!r}; known: {[m.id for m in self.models]}")


def load_vision_config(path: str | Path = DEFAULT_PATH) -> VisionConfig:
    raw = (yaml.safe_load(Path(path).read_text()) or {}).get("vision")
    if not isinstance(raw, dict):
        raise ValueError("cascade config has no 'vision' section")
    providers = raw.get("providers") or {}
    models = []
    for m in raw.get("models") or []:
        p = providers.get(m["provider"])
        if p is None:
            raise ValueError(f"model {m['id']} uses unknown provider {m['provider']!r}")
        for k in ("usd_per_1m_in", "usd_per_1m_out"):
            if not isinstance(m.get(k), (int, float)) or m[k] < 0:
                raise ValueError(f"model {m['id']}: {k} must be a number >= 0")
        models.append(ModelSpec(
            id=m["id"], provider=m["provider"], model=m["model"], base_url=p["base_url"].rstrip("/"),
            key_env=p["key_env"], usd_per_1m_in=float(m["usd_per_1m_in"]),
            usd_per_1m_out=float(m["usd_per_1m_out"]),
            enabled=bool(p.get("enabled", True)) and bool(m.get("enabled", True)),
            min_interval_s=float(p.get("min_interval_s", 0)),
        ))
    usd_inr = raw.get("usd_inr")
    if not isinstance(usd_inr, (int, float)) or usd_inr <= 0:
        raise ValueError("vision.usd_inr must be a positive number")
    validation_forms = raw.get("validation_forms", 10)
    if not isinstance(validation_forms, int) or validation_forms < 1:
        raise ValueError("vision.validation_forms must be a whole number >= 1")
    return VisionConfig(
        models=models, usd_inr=float(usd_inr),
        human_review_inr_per_field=float(raw.get("human_review_inr_per_field", 0)),
        calibration_forms=int(raw.get("calibration_forms", 30)),
        max_retries=int(raw.get("max_retries", 4)),
        backoff_base_s=float(raw.get("backoff_base_s", 2.0)),
        max_wait_s=float(raw.get("max_wait_s", 60.0)),
        cache_dir=str(raw.get("cache_dir", "data/cache")),
        validation_forms=validation_forms,
    )


def cost_inr(usage: Mapping[str, Any] | None, spec: ModelSpec, usd_inr: float) -> float:
    """Notional cost from the response's token counts at list prices."""
    usage = usage or {}
    usd = ((usage.get("prompt_tokens") or 0) * spec.usd_per_1m_in
           + (usage.get("completion_tokens") or 0) * spec.usd_per_1m_out) / 1_000_000
    return usd * usd_inr


# ---------- the HTTP call ----------
class ProviderError(Exception):
    """No usable response. kind becomes FieldResult.error."""

    def __init__(self, kind: str, detail: str = "") -> None:
        super().__init__(kind)
        self.kind, self.detail = kind, detail


def retry_after_seconds(header: str | None) -> float | None:
    """Retry-After is seconds or an HTTP date; None if absent or unreadable."""
    if not header:
        return None
    try:
        seconds = float(header)
    except ValueError:
        try:
            seconds = parsedate_to_datetime(header).timestamp() - time.time()
        except (TypeError, ValueError):
            return None
    return max(0.0, seconds) if math.isfinite(seconds) else None


class ProviderClient:
    def __init__(self, spec: ModelSpec, cfg: VisionConfig, transport: httpx.BaseTransport | None = None,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.spec, self.cfg, self.sleep = spec, cfg, sleep
        self.client = httpx.Client(timeout=120, transport=transport)
        self.calls = 0          # HTTP requests sent, retries included
        self.retries = 0
        self._last_call = 0.0

    def chat(self, body: dict[str, Any]) -> dict[str, Any]:
        """One chat completion. Returns only a well-formed 200 response, else raises ProviderError."""
        api_key = (os.getenv(self.spec.key_env) or "").strip()
        if not api_key:
            raise ProviderError("no_api_key", f"{self.spec.key_env} is not set")
        for attempt in range(self.cfg.max_retries + 1):
            wait_more = self.spec.min_interval_s - (time.monotonic() - self._last_call)
            if wait_more > 0:
                self.sleep(wait_more)
            self._last_call = time.monotonic()
            self.calls += 1
            retry_after, kind = None, "rate_limited"
            try:
                r = self.client.post(f"{self.spec.base_url}/chat/completions", json=body,
                                     headers={"Authorization": f"Bearer {api_key}"})
            except httpx.RequestError as exc:      # network blip: treat like a 5xx
                status, detail = 503, type(exc).__name__
            else:
                status, retry_after = r.status_code, r.headers.get("retry-after")
                if status == 200:
                    if (data := self._completion(r)) is not None:
                        return data
                    # proxy page or truncated body: retry like a 5xx, and never cache it
                    status, kind, detail = 502, "bad_response", "HTTP 200 without a chat completion"
                else:                               # scrub anything key-like the server echoed
                    detail = re.sub(r"(sk-|Bearer )[^\s\"']+", "***", r.text.replace(api_key, "***"))[:200]
            if status in (401, 403):                # no body: it can echo part of the key
                raise ProviderError("auth_error", f"HTTP {status}")
            if status not in RETRYABLE:
                raise ProviderError(f"http_{status}", detail)
            wait = retry_after_seconds(retry_after)
            if wait is None:
                wait = min(self.cfg.backoff_base_s * 2 ** attempt * (1 + random.random() * 0.25),
                           self.cfg.max_wait_s)
            if attempt == self.cfg.max_retries or wait > self.cfg.max_wait_s:
                break
            self.retries += 1
            self.sleep(wait)
        if kind == "rate_limited":
            detail = f"HTTP {status}, retry-after {retry_after}"
        raise ProviderError(kind, detail)

    @staticmethod
    def _completion(r: httpx.Response) -> dict[str, Any] | None:
        """The parsed body, or None if this 200 isn't a chat completion."""
        try:
            data = r.json()
            return data if isinstance(data["choices"][0]["message"], dict) else None
        except (ValueError, KeyError, IndexError, TypeError):
            return None
