"""Purchase eval: per input type and per field, read_path mix, ₹ per purchase, latency. MLflow
experiment `batchwatch-purchases`.

    python -m scripts.run_purchase_eval                         # your labelled photos (data/labels/purchases.jsonl)
    python -m scripts.run_purchase_eval --synthetic             # generated set (scripts/synth_purchases.py), clearly labelled
    python -m scripts.run_purchase_eval --synthetic --templates # + Stage A pharmacy template hit rate (needs Postgres + CLIP)

Real photos: data/photos/{bill,strip,carton,pdf}/ (other/ skipped; app/purchases/photos.py). The input type
comes from the folder, not the label; only labelled photos are scored; groups.csv is rewritten first.

Stage 2 is never called unless you pass --vision MODEL and a --max-inr budget (the plan is printed
first and the run stops before the budget is passed). Reports: reports/purchases/ (git-ignored).
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from app.cascade.tracking import Tracker
from app.purchases import evaluate, pipeline

EXPERIMENT = "batchwatch-purchases"
REPORTS = Path("reports/purchases")
DRAWN = Path("data/photos_synthetic/drawn")           # scripts/synth_purchases.py (tag synthetic)
GENERATED = Path("data/photos_synthetic")             # image-model photos (tag generated), labels below
GENERATED_LABELS = Path("data/labels/generated.jsonl")
RATE_FIELDS = ("batch", "exp", "product")


def matrix_rows(results: list[dict], tag: str) -> list:
    """One matrix row per input type: field accuracy with bootstrap intervals over uploads."""
    from app.evals.rows import Row
    from app.evals.stats import bootstrap_rate, one_tag
    one_tag(r["data_tag"] for r in results)           # never one number over two tags
    rows = []
    sources = sorted({r.get("source") or "" for r in results} - {""})
    for kind, src in [(k, None) for k in ("bill", "strip", "carton", "pdf_invoice")] + \
            [(k, s) for k in ("bill", "strip", "carton", "pdf_invoice") for s in sources]:
        rs = [r for r in results if r["input_type"] == kind and (src is None or r.get("source") == src)]
        if not rs:
            continue
        rates = {f"{f}_accuracy": bootstrap_rate([sum(r["scores"].get(f, [])) for r in rs],
                                                 [len(r["scores"].get(f, [])) for r in rs]) for f in RATE_FIELDS}
        lat = sorted(r["latency_ms"] for r in rs)
        rows.append(Row(f"purchase reading: {kind}" + (f" · {src}" if src else ""), tag, "all", rates,
                        cost_inr=round(sum(r["cost_inr"] for r in rs) / len(rs), 4),
                        latency_s=round(lat[len(lat) // 2] / 1000, 2), params={"uploads": len(rs)}))
    return rows


def load_labels(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def real_labels(labels: list[dict], root: Path) -> list[dict]:
    """Labels for photos that exist in the type folders, with input_type and group from the path."""
    from app.purchases import photos as ph
    ph.write_groups(root)
    found, loose = ph.discover(root)
    by_path = {p.photo: p for p in found}
    out, missing, fixed = [], 0, 0
    for lab in labels:
        p = by_path.get(lab["photo"])
        if p is None:                       # moved, deleted, in other/, or an old flat-layout label
            missing += 1
            continue
        if lab.get("input_type") != p.input_type:
            fixed += 1
        out.append({**lab, "input_type": p.input_type, "group": p.group, "source": p.source})
    print(f"photos: {len(found)} in type folders ({len(out)} labelled); skipped: {len(loose)} outside the folders, "
          f"{missing} label(s) with no photo there; input_type taken from the folder for {fixed}")
    if not out:
        raise SystemExit("no labelled photos in data/photos/{bill,strip,carton,pdf}/: run python -m scripts.label_purchases")
    return out


def run_reads(labels: list[dict], photos: Path, cfg: dict, vision=None, max_inr: float | None = None) -> list[dict]:
    out, spent = [], 0.0
    for lab in labels:
        data = (photos / lab["photo"]).read_bytes()
        read = pipeline.read_upload(data, lab["input_type"], cfg, vision=vision)
        spent += read.cost_inr
        out.append({"photo": lab["photo"], "input_type": lab["input_type"], "source": lab.get("source", ""), "rows": read.rows,
                    "scores": evaluate.score_one(read.rows, lab), "cost_inr": read.cost_inr,
                    "latency_ms": read.latency_ms, "steps": read.steps, "_read": read})
        if max_inr is not None and spent > max_inr:
            print(f"stopped: spent ₹{spent:.2f} > --max-inr {max_inr}")
            break
    return out


def template_hit_rate(results: list[dict], labels: list[dict], cfg: dict) -> dict:
    """Register each shop's FIRST bill as its template, then look up every later bill from that shop.
    Hit = top-1 is the right shop. Runs inside a transaction that is rolled back: nothing is kept."""
    import psycopg

    from app.cascade.template_memory import SentenceTransformerEmbedder
    from app.db import database_url
    from app.purchases.templates import PharmacyTemplates

    tm = cfg.get("template_memory", {})
    bills = [(r, lab) for r, lab in zip(results, labels) if lab["input_type"] == "bill"]
    by_shop: dict[str, list] = defaultdict(list)
    for r, lab in bills:
        by_shop[lab.get("pharmacy_name")].append(r)
    conn = psycopg.connect(database_url())
    try:
        mem = PharmacyTemplates(conn, SentenceTransformerEmbedder(), tm.get("reuse", 0.0), tm.get("partial", 0.0))
        ids = {}
        for shop, rs in by_shop.items():
            ids[shop] = mem.register(rs[0]["_read"].redacted_png, shop)
        hits, n, same, other, zones = 0, 0, [], [], defaultdict(int)
        for shop, rs in by_shop.items():
            for r in rs[1:]:
                h = mem.match(r["_read"].redacted_png)
                n += 1
                hits += h.template_id == ids[shop]
                zones[h.zone] += 1
                for tid, _name, d in h.top:
                    (same if tid == ids[shop] else other).append(d)
    finally:
        conn.rollback()
        conn.close()
    return {"shops": len(by_shop), "repeat_bills": n, "top1_hits": hits, "hit_rate": round(hits / n, 3) if n else None,
            "zones": dict(zones), "same_shop_max_distance": round(max(same), 4) if same else None,
            "other_shop_min_distance": round(min(other), 4) if other else None,
            "reuse_threshold": tm.get("reuse", 0.0)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photos", type=Path, default=Path("data/photos"))
    ap.add_argument("--labels", type=Path, default=Path("data/labels/purchases.jsonl"))
    ap.add_argument("--synthetic", action="store_true", help="generate and use data/photos_synthetic/drawn/")
    ap.add_argument("--generated", action="store_true",
                    help="image-model photos in data/photos_synthetic/ with labels data/labels/generated.jsonl")
    ap.add_argument("--templates", action="store_true", help="also measure the pharmacy template hit rate")
    ap.add_argument("--vision", help="Stage 2 model id for missing fields (paid; needs --max-inr)")
    ap.add_argument("--max-inr", type=float)
    ap.add_argument("--no-mlflow", action="store_true")
    a = ap.parse_args()
    if a.synthetic and a.generated:
        raise SystemExit("--synthetic and --generated are different data tags: run them separately")
    if a.synthetic:
        from scripts.synth_purchases import make_set
        a.photos = DRAWN
        a.labels = make_set(a.photos)
    if a.generated:
        a.photos = GENERATED
        a.labels = GENERATED_LABELS
        if not a.labels.exists():
            print(f"skipped: no {GENERATED_LABELS} (label the generated images first; they are never mixed with real)")
            return
    if not a.labels.exists():
        raise SystemExit(f"no labels at {a.labels}: run python -m scripts.label_purchases first")
    labels = load_labels(a.labels)
    if not (a.synthetic or a.generated):
        labels = real_labels(labels, a.photos)
    cfg = pipeline.load_purchase_config()
    vision = None
    if a.vision:
        if a.max_inr is None:
            raise SystemExit("--vision needs --max-inr (a budget in rupees)")
        from app.cascade.providers import load_vision_config
        from app.cascade.vision_stage import VisionStage
        vcfg = load_vision_config()
        vision = VisionStage(vcfg.model(a.vision), vcfg, calibrator=None)
        print(f"plan: up to {len(labels)} Stage 2 calls on {a.vision}, stop above ₹{a.max_inr}")
    dataset = "synthetic" if a.synthetic else "generated" if a.generated else "real"
    t0 = time.time()
    results = run_reads(labels, a.photos, cfg, vision, a.max_inr)
    for r in results:
        r["data_tag"] = dataset
    summary = evaluate.summarise(results)
    tmpl = template_hit_rate(results, labels, cfg) if a.templates else None
    REPORTS.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    title = f"Purchase eval ({dataset.upper()}), {len(results)} uploads, {stamp}"
    md = evaluate.markdown(summary, title)
    if tmpl:
        md += "\n## Pharmacy template hit rate\n\n" + json.dumps(tmpl, indent=2) + "\n"
    if dataset == "generated":
        md += "\nGENERATED: image-model pictures of invented bills and strips. Reported apart from real, never mixed.\n"
    if dataset == "synthetic":
        md += "\nSYNTHETIC: rendered text on drawn bills. Says the code runs end to end, not how real photos read.\n"
    md_path = REPORTS / f"eval-{dataset}-{stamp}.md"
    md_path.write_text(md)
    json_path = md_path.with_suffix(".json")
    json_path.write_text(json.dumps({"summary": summary, "templates": tmpl,
                                     "uploads": [{k: v for k, v in r.items() if k not in ("_read", "rows")}
                                                 for r in results]}, indent=2, default=str))
    tracker = Tracker("run_purchase_eval", enabled=not a.no_mlflow, experiment=EXPERIMENT)
    with tracker.parent(f"purchases-{dataset}-{stamp}", {"dataset": dataset, "uploads": len(results),
                                                         "vision_model": a.vision or "none",
                                                         "preprocess": json.dumps(cfg.get("preprocess", {}))}):
        tracker.metrics(evaluate.flat_metrics(summary))
        if tmpl:
            tracker.metrics({f"template.{k}": v for k, v in tmpl.items() if isinstance(v, (int, float))})
        tracker.artifacts(md_path, json_path)
    from app.evals.rows import log_rows
    log_rows(EXPERIMENT, "run_purchase_eval", matrix_rows(results, dataset), {"dataset": dataset},
             enabled=not a.no_mlflow)
    print(md)
    print(f"{md_path}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
