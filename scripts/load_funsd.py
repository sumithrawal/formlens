"""Load the FUNSD dataset as documents + gold_values (benchmark data for the cascade).

    python -m scripts.migrate                  # tables must exist first
    python -m scripts.load_funsd               # downloads ~17 MB into data/funsd/ (git-ignored)

FUNSD: 199 scanned forms (149 train, 50 test), each annotated with text boxes labelled
question / answer / header / other and links between them. Every linked question -> answer
pair becomes one gold value: field_name from the question text, expected_value from the answer.
Safe to re-run: documents already loaded are left alone, so attempts on them are never lost.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx
import psycopg

from app.extractor import to_snake

URL = "https://guillaumejaume.github.io/FUNSD/dataset.zip"
# Checksum of the official zip (downloaded 2026-12-24). Guards against a corrupt or changed file.
SHA256 = "c31735649e4f441bcbb4fd0f379574f7520b42286e80b01d80b445649d54761f"
SPLITS = {"training_data": "train", "testing_data": "test"}
DEFAULT_URL = "postgresql://formlens:formlens@localhost:5432/formlens"


def _reading_order(entity: dict[str, Any]) -> tuple[int, int]:
    x0, y0, _, _ = entity["box"]
    return (y0, x0)  # top to bottom, then left to right


def fields_from_annotation(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """FUNSD annotation -> one field per linked question: name, label, label_box, value.

    - Links can be listed either way round ([q, a] or [a, q]); both are accepted.
    - A question linked to several answer boxes gets them joined in reading order.
    - A question text seen twice on one form ("Date:") gets field names date, date_2, ...
      in reading order, so (document, field_name) stays unique.
    - Empty questions or answers are skipped.
    label_box is the question's box in the original image, for the warm (template-known) OCR case.
    """
    by_id = {e["id"]: e for e in doc["form"]}
    answers: dict[int, set[int]] = defaultdict(set)
    for e in doc["form"]:
        for a, b in e.get("linking", []):
            for q, ans in ((a, b), (b, a)):
                if by_id.get(q, {}).get("label") == "question" and by_id.get(ans, {}).get("label") == "answer":
                    answers[q].add(ans)

    fields: list[dict[str, Any]] = []
    seen: set[str] = set()
    for qid in sorted(answers, key=lambda i: _reading_order(by_id[i])):
        question = by_id[qid]["text"].strip()
        parts = [by_id[a]["text"].strip() for a in sorted(answers[qid], key=lambda i: _reading_order(by_id[i]))]
        value = " ".join(p for p in parts if p)
        if not question or not value:
            continue
        base = to_snake(question)
        name, n = base, 2
        while name in seen:
            name, n = f"{base}_{n}", n + 1
        seen.add(name)
        fields.append({"name": name, "label": question, "label_box": tuple(by_id[qid]["box"]),
                       "value": value})
    return fields


def pairs_from_annotation(doc: dict[str, Any]) -> list[tuple[str, str]]:
    """[(field_name, expected_value)]: what goes into gold_values."""
    return [(f["name"], f["value"]) for f in fields_from_annotation(doc)]


def read_annotations(zpath: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """{(split, stem): annotation} for every form in the zip."""
    out = {}
    with zipfile.ZipFile(zpath) as z:
        for name in z.namelist():
            parts = name.split("/")
            if (len(parts) == 4 and parts[0] == "dataset" and parts[1] in SPLITS
                    and parts[2] == "annotations" and parts[3].endswith(".json")):
                out[(SPLITS[parts[1]], Path(parts[3]).stem)] = json.load(
                    io.TextIOWrapper(z.open(name), encoding="utf-8"))
    return out


def download(dest: Path) -> Path:
    zpath = dest / "dataset.zip"
    if not zpath.exists():
        dest.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {URL} ...")
        r = httpx.get(URL, follow_redirects=True, timeout=120)
        r.raise_for_status()
        zpath.write_bytes(r.content)
    digest = hashlib.sha256(zpath.read_bytes()).hexdigest()
    if digest != SHA256:
        raise SystemExit(f"{zpath} has checksum {digest}, expected {SHA256}. Delete it and retry.")
    return zpath


def read_zip(zpath: Path, dest: Path) -> dict[str, list[tuple[Path, list[tuple[str, str]]]]]:
    """Extract images and parse annotations. Returns {split: [(image_path, pairs), ...]}."""
    out: dict[str, list] = {s: [] for s in SPLITS.values()}
    with zipfile.ZipFile(zpath) as z:
        for name in sorted(z.namelist()):
            parts = name.split("/")
            # only dataset/<split>/annotations/<id>.json; skips the zip's __MACOSX junk
            if len(parts) != 4 or parts[0] != "dataset" or parts[1] not in SPLITS:
                continue
            if parts[2] != "annotations" or not parts[3].endswith(".json"):
                continue
            split, stem = SPLITS[parts[1]], Path(parts[3]).stem
            img_name = f"dataset/{parts[1]}/images/{stem}.png"
            img_path = dest / split / f"{stem}.png"  # built from our own names, never the zip's paths
            if not img_path.exists():
                img_path.parent.mkdir(parents=True, exist_ok=True)
                img_path.write_bytes(z.read(img_name))
            doc = json.load(io.TextIOWrapper(z.open(name), encoding="utf-8"))
            out[split].append((img_path, pairs_from_annotation(doc)))
    return out


def load(conn: psycopg.Connection, data: dict[str, list]) -> dict[str, dict[str, int]]:
    """Insert into documents + gold_values in one transaction. Returns counts per split."""
    stats = {}
    with conn.transaction():
        for split, items in data.items():
            new_docs = 0
            for img_path, pairs in items:
                path = str(img_path)
                row = conn.execute("SELECT id FROM documents WHERE image_path = %s", (path,)).fetchone()
                if row:
                    doc_id = row[0]
                else:
                    doc_id = conn.execute(
                        """INSERT INTO documents (image_path, status, dataset, split)
                           VALUES (%s, 'pending', 'funsd', %s) RETURNING id""",
                        (path, split),
                    ).fetchone()[0]
                    new_docs += 1
                with conn.cursor() as cur:
                    cur.executemany(
                        """INSERT INTO gold_values (document_id, field_name, expected_value)
                           VALUES (%s, %s, %s) ON CONFLICT DO NOTHING""",
                        [(doc_id, f, v) for f, v in pairs],
                    )
            stats[split] = {
                "forms": len(items),
                "pairs": sum(len(p) for _, p in items),
                "new_forms": new_docs,
            }
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/funsd", help="where to keep the zip and images")
    args = ap.parse_args()
    dest = Path(args.dir)

    data = read_zip(download(dest), dest)
    with psycopg.connect(os.getenv("DATABASE_URL", DEFAULT_URL), autocommit=True) as conn:
        stats = load(conn, data)
    for split, s in stats.items():
        print(f"{split:5}: {s['forms']} forms, {s['pairs']} value pairs ({s['new_forms']} forms newly added)")


if __name__ == "__main__":
    main()
