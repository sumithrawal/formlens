"""Stage A for bills: each pharmacy's bill layout is a confirmed template in form_templates.

A shop prints every bill from the same software, so its layout repeats; its name and licence
never change. Registering a layout = storing the bill page's CLIP image embedding (the same
Stage A machinery as FormLens, app/cascade/template_memory.py) with dataset 'batchwatch-bill' and
the shop's fixed header values. Lookups only consider bill templates, so FUNSD forms never compete.

Zones (cosine distance of the best match) come from cascade.yaml purchases.template_memory.
Reuse is OFF (0.0) until real repeat bills are labelled: the synthetic layouts are far more alike
and far cleaner than real bills, so thresholds picked on them would mean nothing.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import psycopg

from app.cascade.template_memory import Embedder, store_template, to_pgvector

DATASET = "batchwatch-bill"


@dataclass(frozen=True)
class Hit:
    template_id: str | None
    name: str | None
    distance: float | None
    zone: str                                        # reuse | partial | cold
    defaults: dict[str, str] = field(default_factory=dict)
    top: tuple = ()                                  # (template_id, name, distance) best first


class PharmacyTemplates:
    def __init__(self, conn: psycopg.Connection, embedder: Embedder, reuse: float = 0.0, partial: float = 0.0,
                 top_k: int = 3) -> None:
        if not 0.0 <= reuse <= partial <= 2.0:
            raise ValueError("need 0 <= reuse <= partial <= 2")
        self.conn, self.embedder, self.reuse, self.partial, self.top_k = conn, embedder, reuse, partial, top_k

    def register(self, png: bytes, pharmacy_name: str, defaults: dict[str, str] | None = None) -> str:
        """Store (or refresh) the shop's layout. Called after a person confirmed a bill's header."""
        name = f"bill: {pharmacy_name.strip()}"
        tid = store_template(self.conn, name, ["pharmacy name", "drug licence number", "bill number", "bill date"],
                             image_embedding=self.embedder.image(png), text_embedding=None, dataset=DATASET)
        fixed = {"pharmacy_name": pharmacy_name.strip(), **(defaults or {})}
        # The shop's fixed values ride on the template's own field list ("default" per field), so
        # a reuse hit can fill them; source_image is left alone.
        fields = self.conn.execute("SELECT fields FROM form_templates WHERE id = %s", (tid,)).fetchone()[0]
        by_label = {"pharmacy name": "pharmacy_name", "drug licence number": "pharmacy_licence"}
        for f in fields:
            if (key := by_label.get(f["label"])) and fixed.get(key):
                f["default"], f["purchase_field"] = fixed[key], key
        self.conn.execute("UPDATE form_templates SET fields = %s WHERE id = %s", (json.dumps(fields), tid))
        return tid

    def match(self, png: bytes) -> Hit:
        rows = self.conn.execute(
            "SELECT id, name, fields, image_embedding <=> %(q)s::vector AS d FROM form_templates "
            "WHERE status = 'confirmed' AND dataset = %(ds)s AND image_embedding IS NOT NULL "
            "ORDER BY image_embedding <=> %(q)s::vector LIMIT %(k)s",
            {"q": to_pgvector(self.embedder.image(png), "image"), "ds": DATASET, "k": self.top_k}).fetchall()
        if not rows:
            return Hit(None, None, None, "cold")
        top = tuple((str(i), nm, float(d)) for i, nm, _f, d in rows)
        tid, name, tfields, d = rows[0]
        d = float(d)
        zone = "reuse" if d <= self.reuse else "partial" if d <= self.partial else "cold"
        defaults: dict[str, Any] = {}
        if zone == "reuse":
            defaults = {f["purchase_field"]: f["default"] for f in tfields or [] if f.get("purchase_field") and f.get("default")}
        return Hit(str(tid), name, d, zone, defaults, top)
