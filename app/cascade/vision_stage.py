"""Stage 2: a vision model reads only the fields Stage 1 couldn't accept.

One call per document: the page image plus the list of unresolved fields. The model must
answer with strict JSON {field: {value, confidence}}, checked with Pydantic. Bad JSON gets
one retry; rate limits (429) and server errors (5xx) get exponential backoff; after that the
fields are marked (error='rate_limited', 'bad_json', ...) and go to a person.

Any OpenAI-compatible chat-completions provider works; which ones exist is config
(cascade.yaml, section vision). Responses are cached on disk, so re-runs cost nothing.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import random
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from .config import DEFAULT_PATH
from .types import FieldResult

PROMPT_VERSION = "v1"
SYSTEM = "You read the values written on scanned paper forms. You reply with JSON only."
RETRY_NOTE = ("Your previous reply was not valid JSON in the required shape. Reply again with only "
              "the JSON object: one key per field, each {\"value\": string or null, \"confidence\": 0..1}.")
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
    calibration_forms: int = 40
    max_retries: int = 4
    backoff_base_s: float = 2.0
    max_wait_s: float = 60.0
    cache_dir: str = "data/cache"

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
    return VisionConfig(
        models=models, usd_inr=float(usd_inr),
        human_review_inr_per_field=float(raw.get("human_review_inr_per_field", 0)),
        calibration_forms=int(raw.get("calibration_forms", 40)),
        max_retries=int(raw.get("max_retries", 4)),
        backoff_base_s=float(raw.get("backoff_base_s", 2.0)),
        max_wait_s=float(raw.get("max_wait_s", 60.0)),
        cache_dir=str(raw.get("cache_dir", "data/cache")),
    )


# ---------- prompt and answer checking ----------
class FieldAnswer(BaseModel):
    model_config = ConfigDict(extra="ignore")
    value: str | None
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("value", mode="before")
    @classmethod
    def _numbers_as_text(cls, v: Any) -> Any:
        return str(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v


def build_prompt(fields: Sequence[Mapping[str, Any]]) -> str:
    """Field names are the JSON keys (labels can repeat on a form, names can't)."""
    lines = [
        "Read the value written for each field below on this scanned form.",
        "Return one JSON object with exactly these keys. For each key give",
        '{"value": the text exactly as written (not the label), or null if empty or unreadable,',
        ' "confidence": your probability from 0 to 1 that the value is exactly right}.',
        "",
        "Fields:",
    ]
    for f in fields:
        where = ""
        if f.get("label_box"):
            x0, y0 = f["label_box"][0], f["label_box"][1]
            where = f" (label at x={int(x0)}, y={int(y0)} px from the top-left)"
        lines.append(f'- "{f["name"]}": label "{f.get("label", f["name"])}"{where}')
    return "\n".join(lines)


def response_schema(names: Sequence[str]) -> dict[str, Any]:
    """JSON Schema for structured output: every field required, nothing extra."""
    answer = {"type": "object", "additionalProperties": False, "required": ["value", "confidence"],
              "properties": {"value": {"type": ["string", "null"]},
                             "confidence": {"type": "number", "minimum": 0, "maximum": 1}}}
    return {"type": "object", "additionalProperties": False, "required": list(names),
            "properties": {n: answer for n in names}}


def parse_answers(text: str) -> dict[str, FieldAnswer]:
    """Raise ValueError unless text is a JSON object of {name: {value, confidence}}."""
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError(f"not JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("JSON is not an object")
    try:
        return {k: FieldAnswer.model_validate(v) for k, v in data.items()}
    except ValidationError as exc:
        raise ValueError(f"wrong shape: {exc.errors()[0]['msg']}") from exc


def cost_inr(usage: Mapping[str, Any] | None, spec: ModelSpec, usd_inr: float) -> float:
    """Notional cost from the response's token counts at list prices."""
    usage = usage or {}
    usd = (usage.get("prompt_tokens", 0) * spec.usd_per_1m_in
           + usage.get("completion_tokens", 0) * spec.usd_per_1m_out) / 1_000_000
    return usd * usd_inr


# ---------- cache ----------
class ResponseCache:
    """One JSON file per request, named by sha256(image + prompt + model + params)."""

    def __init__(self, folder: str | Path) -> None:
        self.folder = Path(folder)

    @staticmethod
    def key(image: bytes, prompt: str, model: str, params: Mapping[str, Any]) -> str:
        h = hashlib.sha256()
        for part in (image, prompt.encode(), model.encode(), json.dumps(params, sort_keys=True).encode()):
            h.update(hashlib.sha256(part).digest())   # hash each part: no ambiguity at the joins
        return h.hexdigest()

    def get(self, key: str) -> dict[str, Any] | None:
        path = self.folder / f"{key}.json"
        return json.loads(path.read_text()) if path.exists() else None

    def put(self, key: str, response: dict[str, Any]) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        tmp = self.folder / f"{key}.tmp"
        tmp.write_text(json.dumps(response))
        tmp.replace(self.folder / f"{key}.json")       # atomic: never a half-written cache file


class _GiveUp(Exception):
    def __init__(self, kind: str, detail: str = "") -> None:
        super().__init__(kind)
        self.kind, self.detail = kind, detail


# ---------- the stage ----------
@dataclass
class CallStats:
    calls: int = 0
    cache_hits: int = 0
    retries: int = 0
    last_error: str | None = None
    errors: dict[str, int] = field(default_factory=dict)


class VisionStage:
    """Implements the Stage protocol for any OpenAI-compatible vision model."""

    name = "vision"

    def __init__(self, spec: ModelSpec, cfg: VisionConfig, calibrator: Callable[[float], float] | None = None,
                 cache: ResponseCache | None = None, transport: httpx.BaseTransport | None = None,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.spec, self.cfg, self.calibrator = spec, cfg, calibrator
        self.cache = cache or ResponseCache(cfg.cache_dir)
        self.client = httpx.Client(timeout=120, transport=transport)
        self.sleep = sleep
        self.stats = CallStats()
        self._last_call = 0.0

    @property
    def model(self) -> str:
        return self.spec.id

    # ----- one HTTP request, cached, with backoff -----
    def _post(self, image: bytes, prompt: str, body: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        params = {k: v for k, v in body.items() if k != "messages"}
        key = ResponseCache.key(image, prompt, self.spec.model, params)
        if (hit := self.cache.get(key)) is not None:
            self.stats.cache_hits += 1
            return hit, True

        api_key = os.getenv(self.spec.key_env)
        if not api_key:
            raise _GiveUp("no_api_key", f"{self.spec.key_env} is not set")
        for attempt in range(self.cfg.max_retries + 1):
            wait_more = self.spec.min_interval_s - (time.monotonic() - self._last_call)
            if wait_more > 0:
                self.sleep(wait_more)
            self._last_call = time.monotonic()
            self.stats.calls += 1
            try:
                r = self.client.post(f"{self.spec.base_url}/chat/completions", json=body,
                                     headers={"Authorization": f"Bearer {api_key}"})
            except httpx.TransportError as exc:      # network blip: treat like a 5xx
                status, retry_after, detail = 503, None, type(exc).__name__
            else:
                if r.status_code == 200:
                    data = r.json()
                    self.cache.put(key, data)
                    return data, False
                status, retry_after, detail = r.status_code, r.headers.get("retry-after"), r.text[:200]
            if status in (401, 403):
                raise _GiveUp("auth_error", f"HTTP {status}: {detail}")
            if status not in RETRYABLE:
                raise _GiveUp(f"http_{status}", detail)
            wait = (float(retry_after) if retry_after and retry_after.replace(".", "", 1).isdigit()
                    else self.cfg.backoff_base_s * 2 ** attempt * (1 + random.random() * 0.25))
            if attempt == self.cfg.max_retries or wait > self.cfg.max_wait_s:
                raise _GiveUp("rate_limited", f"HTTP {status}, retry-after {retry_after}")
            self.stats.retries += 1
            self.sleep(wait)
        raise _GiveUp("rate_limited")                 # not reached

    def is_cached(self, image_png: bytes, fields: Sequence[Mapping[str, Any]]) -> bool:
        """Would run() be answered from the cache (first attempt)? Makes no call."""
        if not fields:
            return True
        names = [f["name"] for f in fields]
        params = {k: v for k, v in self._body([], names).items() if k != "messages"}
        return self.cache.get(ResponseCache.key(image_png, build_prompt(fields), self.spec.model, params)) is not None

    def _body(self, messages: list[dict[str, Any]], names: Sequence[str]) -> dict[str, Any]:
        return {"model": self.spec.model, "messages": messages, "temperature": 0,
                "response_format": {"type": "json_schema", "json_schema": {
                    "name": "form_fields", "strict": True, "schema": response_schema(names)}}}

    def run(self, image_png: bytes, fields: Sequence[Mapping[str, Any]]) -> list[FieldResult]:
        fields = list(fields)
        if not fields:
            return []
        names = [f["name"] for f in fields]
        prompt = build_prompt(fields)
        image_part = {"type": "image_url",
                      "image_url": {"url": "data:image/png;base64," + base64.b64encode(image_png).decode()}}
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": [{"type": "text", "text": prompt}, image_part]}]

        notional = charged = 0.0
        calls_used, any_hit = 0, False
        answers: dict[str, FieldAnswer] | None = None
        error: str | None = None
        try:
            for attempt in range(2):                  # first try + one retry on bad JSON
                text_key = prompt if attempt == 0 else prompt + "\n\n" + RETRY_NOTE
                data, hit = self._post(image_png, text_key, self._body(messages, names))
                c = cost_inr(data.get("usage"), self.spec, self.cfg.usd_inr)
                notional += c
                charged += 0.0 if hit else c          # a cache hit makes no call and costs nothing
                calls_used += 1
                any_hit = any_hit or hit
                content = (data.get("choices") or [{}])[0].get("message", {}).get("content")
                try:
                    answers = parse_answers(content)
                    break
                except ValueError:
                    messages = messages + [{"role": "assistant", "content": content or ""},
                                           {"role": "user", "content": RETRY_NOTE}]
            if answers is None:
                error = "bad_json"
        except _GiveUp as g:
            error = g.kind
            self.stats.last_error = f"{g.kind}: {g.detail}"
        if error:
            self.stats.errors[error] = self.stats.errors.get(error, 0) + 1

        share_charged, share_notional = charged / len(fields), notional / len(fields)
        results = []
        for f in fields:
            ans = (answers or {}).get(f["name"])
            raw_conf = ans.confidence if ans else 0.0
            value = ((ans.value or "").strip() or None) if ans else None
            conf = float(self.calibrator(raw_conf)) if (self.calibrator and ans) else raw_conf
            field_error = error or (None if ans else "missing_in_response")
            results.append(FieldResult(
                field=f["name"], value=None if field_error else value,
                confidence=0.0 if field_error else min(1.0, max(0.0, conf)),
                cost_inr=share_charged, stage=self.name, model=self.spec.id, error=field_error,
                raw={"raw_confidence": raw_conf, "notional_cost_inr": share_notional,
                     "cache_hit": any_hit, "calls": calls_used, "prompt_version": PROMPT_VERSION},
            ))
        return results
