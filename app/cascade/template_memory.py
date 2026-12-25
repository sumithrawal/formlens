"""Stage A: template memory ("have we confirmed a form that looks like this?").

A confirmed template stores two embeddings:
- image: CLIP ViT-B/32 of the page (512 numbers), "does it look the same?"
- text: all-MiniLM-L6-v2 of its field labels (384 numbers), "does it ask the same things?"
A new page is embedded the same way (its text = the words OCR finds on it, because a new page
has no known labels yet) and compared with cosine distance (pgvector `<=>`, 0 = same direction).

The best match decides a zone:
- reuse:   distance <= reuse threshold  -> use that template's field list directly
- partial: distance <= partial threshold -> show the top 3 to a person to pick from
- cold:    otherwise                    -> cold start: propose a new template (today's flow)

Stage A never reads a value; it only decides which fields the later stages ask for.
Models are loaded lazily and only by SentenceTransformerEmbedder, so tests never download one.
"""
from __future__ import annotations

import io
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import psycopg
import yaml

from app.extractor import to_snake

from .config import DEFAULT_PATH

Kind = Literal["image", "text"]
Zone = Literal["reuse", "partial", "cold"]
DIMS: dict[str, int] = {"image": 512, "text": 384}
COLUMNS: dict[str, str] = {"image": "image_embedding", "text": "text_embedding"}


# ---------- config ----------

@dataclass(frozen=True)
class ZoneThresholds:
    reuse: float
    partial: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.reuse <= self.partial <= 2.0:
            raise ValueError(f"need 0 <= reuse <= partial <= 2, got reuse={self.reuse}, partial={self.partial}")


@dataclass(frozen=True)
class TemplateMemoryConfig:
    embedding: Kind
    top_k: int
    jaccard_match: float
    reuse_min_precision: float
    partial_min_hit_rate: float
    zones: dict[str, ZoneThresholds]


def load_template_config(path: str | Path = DEFAULT_PATH) -> TemplateMemoryConfig:
    raw = (yaml.safe_load(Path(path).read_text()) or {}).get("template_memory")
    if not isinstance(raw, dict):
        raise ValueError("cascade config needs a template_memory section")
    emb = raw.get("embedding", "image")
    if emb not in DIMS:
        raise ValueError(f"template_memory.embedding must be image or text, got {emb!r}")
    k = raw.get("top_k", 3)
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("template_memory.top_k must be an integer >= 1")
    probs = {}
    for name in ("jaccard_match", "reuse_min_precision", "partial_min_hit_rate"):
        v = raw.get(name)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0.0 < v <= 1.0:
            raise ValueError(f"template_memory.{name} must be a number in (0, 1], got {v!r}")
        probs[name] = float(v)
    zones_raw = raw.get("zones") or {}
    zones = {kind: ZoneThresholds(float(zones_raw.get(kind, {}).get("reuse", 0.0)),
                                  float(zones_raw.get(kind, {}).get("partial", 0.0)))
             for kind in DIMS}
    return TemplateMemoryConfig(emb, k, zones=zones, **probs)


# ---------- ground truth and zones (pure) ----------

def label_set(labels: Iterable[str]) -> frozenset[str]:
    """Labels compared as snake_case names, so 'Date:' and 'DATE' count as the same label."""
    return frozenset(s for s in (to_snake(x) for x in labels if x and x.strip()) if s)


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    """|A ∩ B| / |A ∪ B|; two empty sets share nothing to compare, so 0."""
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def zone_for(distance: float | None, t: ZoneThresholds) -> Zone:
    """Zone of the best match. No match at all (empty memory) is a cold start."""
    if distance is None:
        return "cold"
    if distance <= t.reuse:
        return "reuse"
    if distance <= t.partial:
        return "partial"
    return "cold"


# ---------- embeddings ----------

class Embedder(Protocol):
    def image(self, png: bytes) -> list[float]: ...
    def text(self, text: str) -> list[float]: ...


class SentenceTransformerEmbedder:
    """CLIP ViT-B/32 (image) and all-MiniLM-L6-v2 (text), on CPU, unit-length vectors.

    all-MiniLM-L6-v2 reads at most 256 word pieces; longer text is cut, so only the first
    ~150-200 words of a page count.
    """
    IMAGE_MODEL = "clip-ViT-B-32"
    TEXT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

    def __init__(self) -> None:
        self._image = self._text = None

    def image(self, png: bytes) -> list[float]:
        from PIL import Image
        if self._image is None:
            from sentence_transformers import SentenceTransformer
            self._image = SentenceTransformer(self.IMAGE_MODEL, device="cpu")
        img = Image.open(io.BytesIO(png)).convert("RGB")
        return self._image.encode([img], normalize_embeddings=True)[0].tolist()

    def text(self, text: str) -> list[float]:
        if self._text is None:
            from sentence_transformers import SentenceTransformer
            self._text = SentenceTransformer(self.TEXT_MODEL, device="cpu")
        return self._text.encode([text], normalize_embeddings=True)[0].tolist()


def page_text(png: bytes) -> str:
    """The words Tesseract finds on a page, in its reading order."""
    import cv2
    import numpy as np

    from .ocr_stage import ocr_words
    gray = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
    return " ".join(w.text for w in ocr_words(gray))


def labels_text(labels: Sequence[str]) -> str:
    return " ; ".join(x.strip() for x in labels if x and x.strip())


def to_pgvector(v: Sequence[float], kind: Kind) -> str:
    if len(v) != DIMS[kind]:
        raise ValueError(f"{kind} embedding must have {DIMS[kind]} numbers, got {len(v)}")
    return "[" + ",".join(f"{float(x):.7g}" for x in v) + "]"


# ---------- storage and lookup ----------

@dataclass(frozen=True)
class Match:
    template_id: str
    name: str
    distance: float


@dataclass(frozen=True)
class LookupResult:
    kind: Kind
    matches: list[Match]          # best first, at most top_k
    zone: Zone

    @property
    def best(self) -> Match | None:
        return self.matches[0] if self.matches else None


def store_template(conn: psycopg.Connection, name: str, labels: Sequence[str], *,
                   image_embedding: Sequence[float] | None, text_embedding: Sequence[float] | None,
                   dataset: str | None = None, source_image: str | None = None, version: int = 1) -> str:
    """Insert (or refresh, same name + version) a CONFIRMED template with its embeddings; returns its id.

    Embeddings are only ever written together with status 'confirmed' (the table's CHECK
    refuses them on any other status).
    """
    fields = [{"name": to_snake(x), "label": x.strip(), "type": "text"} for x in labels if x and x.strip()]
    row = conn.execute(
        """INSERT INTO form_templates (name, version, status, fields, source_image, dataset,
                                       image_embedding, text_embedding, confirmed_at)
           VALUES (%s, %s, 'confirmed', %s, %s, %s, %s::vector, %s::vector, now())
           ON CONFLICT (name, version) DO UPDATE SET
               status = 'confirmed', fields = EXCLUDED.fields, source_image = EXCLUDED.source_image,
               dataset = EXCLUDED.dataset, image_embedding = EXCLUDED.image_embedding,
               text_embedding = EXCLUDED.text_embedding, confirmed_at = now()
           RETURNING id""",
        (name, version, json.dumps(fields), source_image, dataset,
         to_pgvector(image_embedding, "image") if image_embedding is not None else None,
         to_pgvector(text_embedding, "text") if text_embedding is not None else None)).fetchone()
    return str(row[0])


def lookup_sql(kind: Kind, exclude: bool = False) -> str:
    col = COLUMNS[kind]
    skip = " AND NOT (id = ANY(%(exclude)s::uuid[]))" if exclude else ""
    return (f"SELECT id, name, {col} <=> %(q)s::vector AS distance FROM form_templates "
            f"WHERE status = 'confirmed' AND {col} IS NOT NULL{skip} "
            f"ORDER BY {col} <=> %(q)s::vector LIMIT %(k)s")


def lookup_vector(conn: psycopg.Connection, kind: Kind, vector: Sequence[float], thresholds: ZoneThresholds,
                  k: int = 3, exclude: Sequence[str] = ()) -> LookupResult:
    """Top-k confirmed templates by cosine distance, best first, plus the zone of the best one.

    exclude: template ids to leave out (used for leave-one-out validation).
    """
    params: dict[str, Any] = {"q": to_pgvector(vector, kind), "k": k}
    if exclude:
        params["exclude"] = list(exclude)
    rows = conn.execute(lookup_sql(kind, bool(exclude)), params).fetchall()
    matches = [Match(str(i), n, float(d)) for i, n, d in rows]
    return LookupResult(kind, matches, zone_for(matches[0].distance if matches else None, thresholds))


class TemplateMemory:
    """lookup(page) for the cascade: embed the page, return the top 3 and a zone."""
    name = "template_memory"

    def __init__(self, conn: psycopg.Connection, embedder: Embedder, cfg: TemplateMemoryConfig,
                 kind: Kind | None = None) -> None:
        self.conn, self.embedder, self.cfg = conn, embedder, cfg
        self.kind: Kind = kind or cfg.embedding

    def embed_page(self, png: bytes, text: str | None = None) -> list[float]:
        if self.kind == "image":
            return self.embedder.image(png)
        return self.embedder.text(text if text is not None else page_text(png))

    def lookup(self, png: bytes, text: str | None = None, exclude: Sequence[str] = ()) -> LookupResult:
        return lookup_vector(self.conn, self.kind, self.embed_page(png, text),
                             self.cfg.zones[self.kind], self.cfg.top_k, exclude)

    def fields(self, template_id: str) -> list[dict[str, Any]]:
        """The stored field list of a confirmed template ([] if it is not confirmed any more)."""
        row = self.conn.execute("SELECT fields FROM form_templates WHERE id = %s AND status = 'confirmed'",
                                (template_id,)).fetchone()
        return list(row[0]) if row and row[0] else []
