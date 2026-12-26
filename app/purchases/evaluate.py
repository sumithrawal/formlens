"""Score purchase reads against labels (data/labels/purchases.jsonl, or a synthetic set).

Per input type and per field:
  batch exact    batch_norm(read) == batch_norm(label)            (the alert join key)
  expiry correct same month as the label (via parse_month)
  product        product_norm equal, or one contains the other   (strength / pack words vary)
  mfg, mrp, qty  where labelled
  bill header    pharmacy name, licence, invoice no, date (per bill)
plus the read_path mix, ₹ per purchase (per upload) and latency p50 / p90 per upload.
Rows are matched to labelled items by batch first, then by position, each read row used once.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any

import numpy as np

from app.alerts import normalise as n

ITEM_FIELDS = ("batch", "exp", "mfg", "product", "mrp", "qty")
HEADER_FIELDS = ("pharmacy_name", "pharmacy_licence", "invoice_no", "purchase_date")


def _product_ok(read: str | None, label: str | None) -> bool:
    a, b = n.product_norm(read) if read else "", n.product_norm(label) if label else ""
    return bool(a and b) and (a == b or a in b or b in a)


def _month_ok(read_date: Any, label_raw: str | None) -> bool:
    want = n.parse_month(label_raw).value if label_raw else None
    return want is not None and read_date is not None and (read_date.year, read_date.month) == (want.year, want.month)


def _text_ok(read: str | None, label: str | None) -> bool:
    k = lambda s: re.sub(r"[^A-Z0-9]", "", (s or "").upper())  # noqa: E731
    return bool(k(label)) and k(read) == k(label)


def align(rows: list[dict], items: list[dict]) -> list[dict | None]:
    used: set[int] = set()
    out: list[dict | None] = [None] * len(items)
    for i, it in enumerate(items):
        want = n.batch_norm(it.get("batch"))
        for j, r in enumerate(rows):
            if j not in used and want and r.get("batch_norm") == want:
                out[i] = r
                used.add(j)
                break
    for i in range(len(items)):
        if out[i] is None and i < len(rows) and i not in used:
            out[i] = rows[i]
            used.add(i)
    return out


def score_one(rows: list[dict], label: dict) -> dict[str, list[bool]]:
    """field -> list of per-item (or per-bill) correctness for one upload."""
    res: dict[str, list[bool]] = defaultdict(list)
    items = label.get("items") or []
    for it, r in zip(items, align(rows, items)):
        r = r or {}
        if it.get("batch"):
            res["batch"].append(bool(r.get("batch_norm")) and r.get("batch_norm") == n.batch_norm(it["batch"]))
        if it.get("exp"):
            res["exp"].append(_month_ok(r.get("exp_date"), it["exp"]))
        if it.get("mfg"):
            res["mfg"].append(_month_ok(r.get("mfg_date"), it["mfg"]))
        if it.get("product"):
            res["product"].append(_product_ok(r.get("product_raw"), it["product"]))
        if it.get("mrp") is not None:
            res["mrp"].append(r.get("mrp") is not None and abs(float(r["mrp"]) - float(it["mrp"])) < 0.005)
        if it.get("qty") is not None:
            res["qty"].append(r.get("qty") is not None and float(r["qty"]) == float(it["qty"]))
    res["items_found"].append(len(rows) == len(items) if items else True)
    if label.get("input_type") in ("bill", "pdf_invoice") and rows:
        h = rows[0]
        for f in HEADER_FIELDS:
            if label.get(f):
                if f == "purchase_date":
                    want = n.parse_bill_date(label[f]).value
                    res[f].append(want is not None and h.get(f) == want)
                else:
                    res[f].append(_text_ok(h.get(f), label[f]))
    return res


def summarise(results: list[dict[str, Any]]) -> dict[str, Any]:
    """results: [{input_type, scores, rows, cost_inr, latency_ms}] -> per type + overall."""
    out: dict[str, Any] = {}
    groups: dict[str, list] = defaultdict(list)
    for r in results:
        groups[r["input_type"]].append(r)
        groups["all"].append(r)
    order = [k for k in ("bill", "strip", "carton", "pdf_invoice") if k in groups] + ["all"]
    for kind in order:
        rs = groups[kind]
        fields: dict[str, list[bool]] = defaultdict(list)
        for r in rs:
            for f, v in r["scores"].items():
                fields[f].extend(v)
        lat = [r["latency_ms"] for r in rs]
        paths = Counter(row["read_path"] for r in rs for row in r["rows"])
        total = sum(paths.values())
        out[kind] = {
            "uploads": len(rs),
            "fields": {f: {"correct": sum(v), "n": len(v), "rate": round(sum(v) / len(v), 3) if v else None}
                       for f, v in sorted(fields.items())},
            "read_path": {p: round(c / total, 3) for p, c in sorted(paths.items())},
            "inr_per_purchase": round(sum(r["cost_inr"] for r in rs) / len(rs), 4),
            "latency_p50_ms": int(np.percentile(lat, 50)), "latency_p90_ms": int(np.percentile(lat, 90)),
        }
    return out


def flat_metrics(summary: dict[str, Any]) -> dict[str, float]:
    m: dict[str, float] = {}
    for kind, s in summary.items():
        for f, v in s["fields"].items():
            if v["rate"] is not None:
                m[f"{kind}.{f}"] = v["rate"]
        for p, v in s["read_path"].items():
            m[f"{kind}.path_{p}"] = v
        m[f"{kind}.inr_per_purchase"] = s["inr_per_purchase"]
        m[f"{kind}.latency_p50_ms"] = s["latency_p50_ms"]
        m[f"{kind}.latency_p90_ms"] = s["latency_p90_ms"]
    return m


def markdown(summary: dict[str, Any], title: str) -> str:
    cols = ["batch", "exp", "mfg", "product", "mrp", "qty", "items_found", *HEADER_FIELDS]
    lines = [f"# {title}", "", "| type | uploads | " + " | ".join(cols) + " | read_path | ₹/purchase | p50 ms | p90 ms |",
             "|" + "---|" * (len(cols) + 6)]
    for kind, s in summary.items():
        cell = lambda f, s=s: f"{s['fields'][f]['correct']}/{s['fields'][f]['n']}" if f in s["fields"] else "-"  # noqa: E731
        paths = ", ".join(f"{p} {v:.0%}" for p, v in s["read_path"].items())
        lines.append(f"| {kind} | {s['uploads']} | " + " | ".join(cell(f) for f in cols)
                     + f" | {paths} | {s['inr_per_purchase']:.2f} | {s['latency_p50_ms']} | {s['latency_p90_ms']} |")
    return "\n".join(lines) + "\n"
