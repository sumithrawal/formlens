"""Stage 2: a vision model reads only the fields Stage 1 couldn't accept.

One call per document: the page image plus the list of unresolved fields. The model must
answer with strict JSON {field: {value, confidence}}, checked with Pydantic. Bad JSON gets
one retry; rate limits (429) and server errors (5xx) get exponential backoff; after that the
fields are marked (error='rate_limited', 'bad_json', ...) and go to a person.

Which providers exist and how they are called lives in providers.py. Responses are cached on
disk, so re-runs cost nothing. A reply that is a chat completion but not the JSON we asked for is
cached too (it was billed and temperature is 0): delete data/cache/ to ask again.
"""
from __future__ import annotations

import base64
import hashlib
import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from .providers import ModelSpec, ProviderClient, ProviderError, VisionConfig, cost_inr, load_vision_config
from .types import FieldResult

PROMPT_VERSION = "v1"
SYSTEM = "You read the values written on scanned paper forms. You reply with JSON only."
RETRY_NOTE = ("Your previous reply was not valid JSON in the required shape. Reply again with only "
              "the JSON object: one key per field, each {\"value\": string or null, \"confidence\": 0..1}.")

__all__ = ["CallStats", "FieldAnswer", "ModelSpec", "ResponseCache", "VisionConfig", "VisionStage",
           "build_prompt", "cost_inr", "load_vision_config", "parse_answers", "response_schema"]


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


def _content(response: Mapping[str, Any]) -> str | None:
    return response["choices"][0]["message"].get("content")


# ---------- the stage ----------
@dataclass
class CallStats:
    calls: int = 0
    cache_hits: int = 0
    retries: int = 0
    last_error: str | None = None
    errors: dict[str, int] = field(default_factory=dict)
    call_seconds: list[float] = field(default_factory=list)   # wall time of each live call (incl. retries)


class VisionStage:
    """Implements the Stage protocol for any OpenAI-compatible vision model."""

    name = "vision"

    def __init__(self, spec: ModelSpec, cfg: VisionConfig, calibrator: Callable[[float], float] | None = None,
                 cache: ResponseCache | None = None, transport: httpx.BaseTransport | None = None,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.spec, self.cfg, self.calibrator = spec, cfg, calibrator
        self.cache = cache or ResponseCache(cfg.cache_dir)
        self.provider = ProviderClient(spec, cfg, transport, sleep)
        self.stats = CallStats()

    @property
    def model(self) -> str:
        return self.spec.id

    # ----- one request, answered from the cache if possible -----
    def _key(self, image: bytes, prompt: str, body: Mapping[str, Any]) -> str:
        params = {k: v for k, v in body.items() if k != "messages"}
        return ResponseCache.key(image, SYSTEM + "\n\n" + prompt, self.spec.model, params)

    def _post(self, image: bytes, prompt: str, body: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        key = self._key(image, prompt, body)
        if (hit := self.cache.get(key)) is not None:
            self.stats.cache_hits += 1
            return hit, True
        t0 = time.perf_counter()
        try:
            data = self.provider.chat(body)          # raises on failure, so failures aren't cached
            self.stats.call_seconds.append(time.perf_counter() - t0)
        finally:
            self.stats.calls, self.stats.retries = self.provider.calls, self.provider.retries
        self.cache.put(key, data)
        return data, False

    def is_cached(self, image_png: bytes, fields: Sequence[Mapping[str, Any]]) -> bool:
        """Would run() be answered entirely from the cache? Makes no call."""
        if not fields:
            return True
        prompt = build_prompt(fields)
        body = self._body([], [f["name"] for f in fields])
        first = self.cache.get(self._key(image_png, prompt, body))
        if first is None:
            return False
        try:
            parse_answers(_content(first))
        except ValueError:                           # bad JSON: run() also needs the retry's reply
            return self.cache.get(self._key(image_png, prompt + "\n\n" + RETRY_NOTE, body)) is not None
        return True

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
                content = _content(data)
                try:
                    answers = parse_answers(content)
                    break
                except ValueError:
                    messages = messages + [{"role": "assistant", "content": content or ""},
                                           {"role": "user", "content": RETRY_NOTE}]
            if answers is None:
                error = "bad_json"
        except ProviderError as g:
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
