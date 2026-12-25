"""Replay of recorded Stage 2 responses and Stage A embeddings, for CI (tests/fixtures/recorded/).

Recorded = real responses from a past live run (FUNSD is public; responses hold no secrets).
Replay never calls a model and never downloads one: anything not recorded raises ReplayMiss,
which stops the run. A changed prompt, model, schema or field list is a miss on purpose: the
recording no longer matches the code, so re-record (docs/ci-cd.md) instead of letting CI call out.

Recordings are keyed by FORM (its FUNSD stem), not by the bytes of the cleaned image: PNG bytes
can differ between OpenCV / libpng builds, and CI must not fail for that. The caller binds each
cleaned page to its form with `bind(png, stem)` before running the cascade on it.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .providers import ModelSpec, VisionConfig
from .vision_stage import SYSTEM, ResponseCache, VisionStage


class ReplayMiss(RuntimeError):
    """Something the replay has no recording for. Never answered by a live call."""


def replay_key(stem: str, prompt: str, model: str, params: Mapping[str, Any]) -> str:
    """Same recipe as the live cache key, with the form's stem in place of the image bytes."""
    return ResponseCache.key(stem.encode(), prompt, model, params)


class ReplayStore:
    """Loads tests/fixtures/recorded/: stage2/<stem>.json and embeddings.npz."""

    def __init__(self, folder: str | Path) -> None:
        self.folder = Path(folder)
        self.responses: dict[str, dict[str, Any]] = {}
        for f in sorted((self.folder / "stage2").glob("*.json")):
            for rec in json.loads(f.read_text())["responses"]:
                self.responses[rec["key"]] = rec["response"]
        self.embeddings: dict[str, np.ndarray] = {}
        npz = self.folder / "embeddings.npz"
        if npz.exists():
            with np.load(npz, allow_pickle=False) as z:     # plain arrays only: no code runs on load
                self.embeddings = dict(zip(z["names"].tolist(), z["vectors"], strict=True))
        self._stems: dict[str, str] = {}

    @staticmethod
    def _digest(png: bytes) -> str:
        return hashlib.sha256(png).hexdigest()

    def bind(self, png: bytes, stem: str) -> None:
        """Say which form this cleaned page is (one process: same bytes every time)."""
        self._stems[self._digest(png)] = stem

    def stem_for(self, png: bytes) -> str:
        try:
            return self._stems[self._digest(png)]
        except KeyError:
            raise ReplayMiss("page was not bound to a recorded form (call bind first)") from None

    def response(self, key: str) -> dict[str, Any]:
        if key not in self.responses:
            raise ReplayMiss(f"no recorded Stage 2 response for key {key[:12]}...: re-record the fixtures")
        return self.responses[key]

    def embedding(self, name: str) -> list[float]:
        if name not in self.embeddings:
            raise ReplayMiss(f"no recorded embedding for {name!r}")
        return self.embeddings[name].astype(float).tolist()


class _ReplayCache(ResponseCache):
    def __init__(self, store: ReplayStore) -> None:
        super().__init__(store.folder / "stage2")
        self.store = store

    def get(self, key: str) -> dict[str, Any] | None:
        return self.store.response(key)              # raises on a miss: never falls through to a call

    def put(self, key: str, response: dict[str, Any]) -> None:
        raise ReplayMiss("replay is read-only")


class ReplayProvider:
    """Stands in for ProviderClient. Being called at all is a bug."""
    calls = retries = 0

    def chat(self, body: dict[str, Any]) -> dict[str, Any]:
        raise ReplayMiss("a live model call was attempted during replay")


class ReplayVisionStage(VisionStage):
    """VisionStage answered only from recordings (the same parsing, costs and errors as live)."""

    def __init__(self, spec: ModelSpec, cfg: VisionConfig, store: ReplayStore, calibrator=None) -> None:
        super().__init__(spec, cfg, calibrator, cache=_ReplayCache(store))
        self.store = store
        self.provider = ReplayProvider()

    def _key(self, image: bytes, prompt: str, body: Mapping[str, Any]) -> str:
        params = {k: v for k, v in body.items() if k != "messages"}
        return replay_key(self.store.stem_for(image), SYSTEM + "\n\n" + prompt, self.spec.model, params)


class ReplayEmbedder:
    """Stage A embedder from recordings: image embeddings by form, nothing else."""

    def __init__(self, store: ReplayStore, prefix: str = "test/") -> None:
        self.store, self.prefix = store, prefix

    def image(self, png: bytes) -> list[float]:
        return self.store.embedding(self.prefix + self.store.stem_for(png))

    def text(self, text: str) -> list[float]:
        raise ReplayMiss("text embeddings are not recorded (the cascade uses the image embedding)")


def memory_rows(store: ReplayStore, prefix: str = "train/") -> Sequence[tuple[str, list[float]]]:
    """(stem, image embedding) for every recorded memory form."""
    return [(n[len(prefix):], v.astype(float).tolist()) for n, v in sorted(store.embeddings.items())
            if n.startswith(prefix)]
