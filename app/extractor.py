"""Turn a form photo into a *proposed* template.

The output is only a proposal. A person reviews it before anything is saved.
Two extractors share one interface:
  - StubExtractor:   fixed sample, so the API runs with no GPU or model.
  - OllamaExtractor: asks a local vision-language model to read the form.
"""
from __future__ import annotations

import base64
import json
import os
import re
from typing import Any, Protocol

import httpx

from .validation import FIELD_TYPES

PROMPT_VERSION = "v2"
PROMPT = """You are reading a photo of a paper form. List every input field a person fills in.
Reply with JSON only, in exactly this shape:
{"name": "<short form title>",
 "fields": [
   {"label": "<label exactly as printed>",
    "type": "text|integer|number|date|boolean|choice",
    "required": true,
    "options": ["only for choice fields"],
    "confidence": 0.0}
 ]}

Rules:
- Every separately printed label is its own field. Never merge two labels into one
  field. If a row has "Employee: Yes / No" and a separate "Plan Choice:" line under it,
  that is TWO fields, "Employee" (boolean) and "Plan Choice" (text).
- If a label appears several times (for example "Plan Choice" three times), list it
  once for each time it appears.
- Use the label text as printed. Do not rename it or add words to it.
- Several circles or boxes that are options of one question make ONE choice field,
  with the printed option names in options. Use the question text as the label, or the
  printed option names joined by "/" if there is no question text.
- Yes/No questions are boolean. Tick boxes are boolean. Dates are date. Money amounts are number.
- Include signature and date areas as fields.
- Do not list buttons (such as Submit), titles, headings or instructions.
confidence is your own 0 to 1 estimate that you read this field correctly."""


class Extractor(Protocol):
    def propose(self, image_png: bytes) -> dict[str, Any]: ...


def to_snake(label: str) -> str:
    """'Date of Birth (DD/MM)' -> 'date_of_birth_dd_mm'."""
    s = re.sub(r"[^a-zA-Z0-9]+", "_", label.strip().lower()).strip("_")
    if not s or not s[0].isalpha():
        s = "field_" + s
    return s[:64]


def normalize_proposal(raw: dict[str, Any]) -> dict[str, Any]:
    """Clean model output into a valid proposal.

    Models make small mistakes (odd types, duplicate names, missing flags).
    Fix what is safe to fix here; the human review catches the rest.
    """
    name = str(raw.get("name") or "Untitled form").strip()[:120]
    fields: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in raw.get("fields") or []:
        if not isinstance(item, dict):
            continue
        label = str(item.get("label") or item.get("name") or "").strip()
        if not label:
            continue
        base = to_snake(label)
        fname, n = base, 2
        while fname in seen:
            fname = f"{base}_{n}"
            n += 1
        seen.add(fname)

        ftype = item.get("type") if item.get("type") in FIELD_TYPES else "text"
        options = [str(o).strip() for o in (item.get("options") or []) if str(o).strip()]
        if ftype == "choice" and not options:
            ftype = "text"  # a choice with no options is not usable
        try:
            conf = max(0.0, min(1.0, float(item.get("confidence", 0.5))))
        except (TypeError, ValueError):
            conf = 0.5
        fields.append(
            {
                "name": fname,
                "label": label,
                "type": ftype,
                "required": bool(item.get("required", False)),
                "options": options if ftype == "choice" else [],
                "confidence": conf,
            }
        )
    return {"name": name, "fields": fields}


class StubExtractor:
    """Fixed sample so you can build and test everything else first."""

    def propose(self, image_png: bytes) -> dict[str, Any]:
        return normalize_proposal(
            {
                "name": "Clinic intake",
                "fields": [
                    {"label": "Full name", "type": "text", "required": True, "confidence": 0.97},
                    {"label": "Date of birth", "type": "date", "required": True, "confidence": 0.9},
                    {"label": "Age", "type": "integer", "required": False, "confidence": 0.8},
                    {"label": "Gender", "type": "choice", "options": ["Female", "Male", "Other"],
                     "required": False, "confidence": 0.7},
                    {"label": "Has allergies", "type": "boolean", "required": False, "confidence": 0.6},
                ],
            }
        )


class OllamaExtractor:
    """Reads the form with a local vision-language model served by Ollama."""

    def __init__(self) -> None:
        self.url = os.getenv("OLLAMA_URL", "http://localhost:11434")
        self.model = os.getenv("VLM_MODEL", "qwen2.5vl:7b")  # set to any vision model you have pulled

    def propose(self, image_png: bytes) -> dict[str, Any]:
        body = {
            "model": self.model,
            "stream": False,
            "format": "json",
            "messages": [
                {
                    "role": "user",
                    "content": PROMPT,
                    "images": [base64.b64encode(image_png).decode()],
                }
            ],
        }
        r = httpx.post(f"{self.url}/api/chat", json=body, timeout=180)
        r.raise_for_status()
        text = r.json()["message"]["content"]
        try:
            raw = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"model did not return valid JSON: {text[:200]}") from exc
        return normalize_proposal(raw)


class OpenAIExtractor:
    """Reads the form with an OpenAI vision model.

    The key is read from the OPENAI_API_KEY environment variable only.
    Never put it in code, in git, or in a chat.
    """

    def __init__(self, client: httpx.Client | None = None) -> None:
        self.key = os.getenv("OPENAI_API_KEY")
        if not self.key:
            raise RuntimeError("OPENAI_API_KEY is not set (put it in your .env file)")
        self.model = os.getenv("OPENAI_MODEL", "gpt-4o")  # any vision-capable model you have access to
        self.base = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        self.client = client or httpx.Client(timeout=120)

    def propose(self, image_png: bytes) -> dict[str, Any]:
        b64 = base64.b64encode(image_png).decode()
        body = {
            "model": self.model,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": PROMPT},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    ],
                }
            ],
        }
        r = self.client.post(
            f"{self.base}/chat/completions",
            json=body,
            headers={"Authorization": f"Bearer {self.key}"},
        )
        if r.status_code >= 400:
            # show the API's message, never the request headers
            raise ValueError(f"OpenAI returned {r.status_code}: {r.text[:300]}")
        text = r.json()["choices"][0]["message"]["content"]
        try:
            raw = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"model did not return valid JSON: {text[:200]}") from exc
        return normalize_proposal(raw)


def get_extractor() -> Extractor:
    """EXTRACTOR = stub (default) | openai | ollama."""
    kind = os.getenv("EXTRACTOR", "stub").lower()
    if kind == "openai":
        return OpenAIExtractor()
    if kind == "ollama":
        return OllamaExtractor()
    return StubExtractor()
