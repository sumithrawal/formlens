"""End-to-end BatchWatch eval: planted alert rows -> rendered photos -> Stage 0 -> OCR -> purchases -> matcher.

    python -m scripts.run_e2e_eval                       # 300 test-split alert groups from the real lists
    python -m scripts.run_e2e_eval --groups 50 --keep    # smaller; keep schema bw_e2e to inspect
    python -m scripts.run_e2e_eval --alerts-fixture tests/fixtures/batchwatch/alerts.jsonl   # CI: no real data
    python -m scripts.run_e2e_eval --photos data/photos      # REAL photos (labels: data/labels/purchases.jsonl)

--photos: the labelled real photos instead of rendered ones (data tag real). Half the photo groups (by a hash
of the group, so every shot of one item lands on the same side) get their labelled batch and product planted
as an alert row in bw_e2e: those items are the positives; the other half are clean purchases.

Rows come from scripts/build_planted_set.py (same seed, same validation/test split by batch group as
Phase 10; thresholds were chosen on validation, so this reports the TEST split). Instead of simulated OCR
damage, the batch is printed as the bill would print it (clean, separators, brand name, no expiry, the
leading zero) and the real OCR makes the mistakes. Positives and hard negatives are rendered half on
strips (one per image) and half on bills (1-3 items per bill, so negatives share bills with positives),
then degraded (scripts/e2e_render.py). Everything lives in its own schema (bw_e2e), dropped afterwards;
the public tables are never written. Stage 2 stays off (cascade.yaml purchases.vision_model is null): Rs 0.

Per item: the read row is aligned to the printed item by batch (confusion distance), then
  positive: best tier among matches to the alert rows it was planted from (truth)
  negative: any strong/possible match at all = a false alarm (also counted: OCR "ghost" rows that match)
  every positive has one outcome:
    caught            a strong or possible match to its alert: it reaches the default review queue
    needs_retake      Stage 0 rejected the photo; POST /purchases answers needs_retake with the reason, so the
                      user knows to take it again (these images are also re-read once with the check off,
                      to show what the threshold costs)
    silently_missed   read, stored, and no strong/possible match: the user is told nothing. The headline
                      safety number. Where it was lost:
    not read: no batch found     OCR ran but no row with a batch lines up with the item
    misread beyond matcher   the batch read is not within the matcher's reach of the listed batch
    product mismatch         the batch reached the alert, the product score kept it below possible
    weak only                matched only as weak, which GET /matches leaves out unless tier=weak
Rates carry 95% bootstrap intervals over images (app/evals/stats.py). MLflow: batchwatch-e2e.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import date, datetime, timezone
from pathlib import Path

import psycopg

from app.alerts.normalise import batch_norm, parse_month, product_norm
from app.db import database_url
from app.evals.rows import Row, log_rows
from app.evals.stats import bootstrap_rate
from app.matching import confusion, matcher
from app.purchases import pipeline, store
from scripts import build_planted_set as planted
from scripts import e2e_render as rd

SCHEMA = "bw_e2e"
EXPERIMENT = "batchwatch-e2e"
REPORTS = Path("reports/e2e")
# print variations a real bill or strip has; OCR errors come from the OCR this time, not from planting
PRINT_DAMAGES = ["clean", "clean", "punct", "brand", "no_expiry", "clean"]
TIER = {"strong": 3, "possible": 2, "weak": 1}
OUTCOMES = ("caught", "needs_retake", "silently_missed")
# where a silently missed positive was lost (a needs_retake is not a miss: the user is told to take it again)
MISS_KINDS = ("not read: no batch found", "misread beyond matcher", "product mismatch", "weak only", "other")


# ---------- the set ----------
def load_fixture_alerts(conn: psycopg.Connection, path: Path) -> int:
    """Synthetic alert rows (tests/fixtures/batchwatch/alerts.jsonl) into the schema's quality_alerts."""
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    for r in rows:
        conn.execute(
            """INSERT INTO quality_alerts (kind, product_raw, product_norm, brand_raw, batch_raw, batch_norm, exp_raw,
                   exp_date, manufacturer, reason, lab, source, alert_month, fetched_at, raw_sha256)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
            (r["kind"], r["product_raw"], product_norm(r["product_raw"], r.get("brand_raw")), r.get("brand_raw"),
             r["batch_raw"], batch_norm(r["batch_raw"]), r.get("exp_raw"),
             parse_month(r["exp_raw"]).value if r.get("exp_raw") else None, r.get("manufacturer"), r.get("reason"),
             r["lab"], r["source"], r["alert_month"], r["fetched_at"], "fixture"))
    return len(rows)


def real_set(conn: psycopg.Connection, labels_path: Path, root: Path) -> tuple[list[dict], list[dict]]:
    """Specs + images from labelled real photos; plants the alert rows for the positive half (see module doc)."""
    from scripts.run_purchase_eval import load_labels, real_labels
    if not labels_path.exists():
        raise SystemExit(f"pending: no real data ({labels_path} missing). Label photos with "
                         "python -m scripts.label_purchases, then run python -m scripts.run_e2e_eval --photos data/photos")
    labs = real_labels(load_labels(labels_path), root)
    specs, images, planted_ids = [], [], {}
    for lab in labs:
        plant = planted.split_of(lab["group"]) == "validation"
        idxs = []
        for it in lab.get("items", []):
            b = batch_norm(it.get("batch"))
            pn = product_norm(it.get("product")) if it.get("product") else None
            if not b:
                continue
            kind, truth = "easy", []
            if plant and pn:
                key = (lab["group"], b)
                if key not in planted_ids:
                    planted_ids[key] = conn.execute(
                        """INSERT INTO quality_alerts (kind, product_raw, product_norm, batch_raw, batch_norm, lab, source,
                               fetched_at, raw_sha256) VALUES ('nsq', %s, %s, %s, %s, 'planted from label', 'cdsco_portal',
                               now(), 'planted-from-label') RETURNING id""", (it["product"], pn, it["batch"], b)).fetchone()[0]
                kind, truth = "positive", [planted_ids[key]]
            specs.append({"kind": kind, "damage": "real", "batch_raw": it["batch"], "product_raw": it.get("product") or "",
                          "exp_date": None, "truth": truth, "split": "all"})
            idxs.append(len(specs) - 1)
        if idxs:
            images.append({"id": len(images), "input_type": lab["input_type"], "items": idxs, "path": root / lab["photo"],
                           "seed": 0})
    return specs, images


def layout(specs: list[dict], seed: int) -> list[dict]:
    """Images: strips hold one item, bills 1-3 (shuffled, so negatives share bills with positives)."""
    rng = random.Random(seed * 7919 + 1)
    order = list(range(len(specs)))
    rng.shuffle(order)
    strips = [i for i in order if rng.random() < 0.5]
    bills = [i for i in order if i not in set(strips)]
    images = [{"input_type": "strip", "items": [i]} for i in strips]
    k = 0
    while k < len(bills):
        n = rng.choice([1, 2, 3])
        images.append({"input_type": "bill", "items": bills[k:k + n]})
        k += n
    for j, im in enumerate(images):
        im["id"], im["seed"] = j, seed * 100003 + j
    return images


def printed(spec: dict) -> dict:
    return {"product": spec["product_raw"], "batch": spec["batch_raw"], "exp": spec["exp_date"]}


def render(im: dict, specs: list[dict]) -> tuple[bytes, dict]:
    if im.get("path"):                                  # a real photo: read it as it is
        return Path(im["path"]).read_bytes(), {"condition": "real", "source": im.get("source", "")}
    rng = random.Random(im["seed"])
    cond = rd.pick_condition(rng)
    items = [printed(specs[i]) for i in im["items"]]
    img = rd.strip_image(items[0], rng) if im["input_type"] == "strip" else rd.bill_image(items, rng, im["id"])
    return rd.degrade(img, rng, cond)


# ---------- scoring ----------
def align(rows: list[dict], want: list[str | None]) -> list[int | None]:
    """Row index for each printed batch: exact first, then the smallest confusion distance (<= 3 edits), then
    leftover items and rows in print order (a badly misread batch still belongs to its line)."""
    pairs = []
    for i, w in enumerate(want):
        for j, r in enumerate(rows):
            got = r.get("batch_norm")
            if w and got:
                d = 0.0 if got == w else confusion.distance(got, w)
                if d <= 3.0:
                    pairs.append((d, i, j))
    out: list[int | None] = [None] * len(want)
    used: set[int] = set()
    for _d, i, j in sorted(pairs):
        if out[i] is None and j not in used:
            out[i], used = j, used | {j}
    left = [j for j in range(len(rows)) if j not in used]   # the rest pair up in print order (rows follow lines)
    for i in range(len(want)):
        if out[i] is None and left:
            out[i] = left.pop(0)
    return out


def reached(read_norm: str, alert_norms: list[str], st: matcher.Settings) -> bool:
    return any(read_norm == a or confusion.cost(read_norm, a) <= st.max_cost + 1e-9 for a in alert_norms)


def score(images: list[dict], specs: list[dict], reads: dict[int, dict], matches: dict[int, list[tuple[int, str]]],
          alert_norm: dict[int, str], st: matcher.Settings) -> tuple[list[dict], list[dict]]:
    items, per_image = [], []
    for im in images:
        rd_ = reads[im["id"]]
        rows = rd_["rows"]
        want = [batch_norm(specs[i]["batch_raw"]) for i in im["items"]]
        idx = align(rows, want)
        ghost_fa = sum(1 for j, r in enumerate(rows) if j not in set(idx)
                       and any(TIER[t] >= 2 for _, t in matches.get(r["id"], [])))
        for i, j in zip(im["items"], idx):
            s = specs[i]
            row = rows[j] if j is not None else None
            got = matches.get(row["id"], []) if row else []
            read_norm = row.get("batch_norm") if row else None
            out = {"image": im["id"], "input_type": im["input_type"], "condition": rd_["params"]["condition"],
                   "kind": s["kind"], "damage": s["damage"], "printed": batch_norm(s["batch_raw"]), "read": read_norm}
            if s["kind"] == "positive":
                truth = set(s["truth"])
                best = max([TIER[t] for a, t in got if a in truth], default=0)
                out.update(best=best, wrong_alert=sum(1 for a, t in got if a not in truth and TIER[t] >= 2))
                out["outcome"] = "caught" if best >= 2 else "needs_retake" if rd_["rejected"] else "silently_missed"
                if best < 2:
                    if rd_["rejected"]:
                        dj = align(rd_["diag"], want)[im["items"].index(i)]
                        dn = rd_["diag"][dj].get("batch_norm") if dj is not None else None
                        out["readable_without_blur_check"] = bool(dn) and reached(dn, [alert_norm[a] for a in truth], st)
                    elif not read_norm:
                        out["miss"] = "not read: no batch found"
                    elif not reached(read_norm, [alert_norm[a] for a in truth], st):
                        out["miss"] = "misread beyond matcher" if read_norm != out["printed"] else "other"
                    elif best == 1:
                        out["miss"] = "weak only"
                    else:
                        out["miss"] = "product mismatch"
                out["absorbed_misread"] = best >= 2 and read_norm != out["printed"]
            else:
                out["false_alarm"] = any(TIER[t] >= 2 for _, t in got)
            items.append(out)
        per_image.append({"image": im["id"], "input_type": im["input_type"], "ghost_fa": ghost_fa,
                          "rejected": rd_["rejected"], "condition": rd_["params"]["condition"],
                          "latency_ms": rd_["latency_ms"], "rows": len(rows), "items": len(im["items"])})
    return items, per_image


def summarise(items: list[dict], per_image: list[dict]) -> dict:
    ghosts = {p["image"]: p["ghost_fa"] for p in per_image}
    by_img: dict[int, list[dict]] = defaultdict(list)
    for it in items:
        by_img[it["image"]].append(it)
    imgs = sorted(by_img)

    def rate(pred, pool="positive", extra=None):
        num, den = [], []
        for k in imgs:
            xs = [x for x in by_img[k] if (x["kind"] == "positive") == (pool == "positive")]
            num.append(sum(pred(x) for x in xs) + (extra(k) if extra else 0))
            den.append(len(xs))
        return bootstrap_rate(num, den)

    pos = [x for x in items if x["kind"] == "positive"]
    out = {"images": len(imgs), "positives": len(pos), "clean": len(items) - len(pos),
           "recall_strong": rate(lambda x: x["best"] == 3), "recall_possible": rate(lambda x: x["best"] == 2),
           "recall_strong_possible": rate(lambda x: x["best"] >= 2), "recall_any": rate(lambda x: x["best"] >= 1),
           "false_alarms_per_100": rate(lambda x: x["false_alarm"], "negative", lambda k: ghosts.get(k, 0)),
           **{o: rate(lambda x, o=o: x["outcome"] == o) for o in OUTCOMES},
           "misses": dict(Counter(x.get("miss") for x in pos if x.get("miss"))),
           "weak_only": sum(1 for x in pos if x["best"] == 1),
           "rejected_images": sum(1 for p in per_image if p["rejected"]),
           "needs_retake_positives": sum(1 for x in pos if x["outcome"] == "needs_retake"),
           "rejected_positives_readable_without_check": sum(1 for x in pos if x.get("readable_without_blur_check")),
           "absorbed_misreads": sum(1 for x in pos if x["absorbed_misread"]),
           "batch_read_exact": sum(1 for x in pos if x["read"] == x["printed"]),
           "ghost_false_alarms": sum(ghosts.get(k, 0) for k in imgs),
           "wrong_alert_on_positives": sum(x["wrong_alert"] for x in pos),
           "latency_s_median": round(statistics.median(p["latency_ms"] for p in per_image) / 1000, 2) if per_image else None}
    out["by_condition"] = {c: {"n": sum(1 for x in pos if x["condition"] == c),
                               "recall_strong_possible": round(sum(1 for x in pos if x["condition"] == c and x["best"] >= 2)
                                                               / max(1, sum(1 for x in pos if x["condition"] == c)), 3)}
                           for c in sorted({x["condition"] for x in pos})}
    out["by_damage"] = {d: {"n": sum(1 for x in pos if x["damage"] == d),
                            "recall_strong_possible": round(sum(1 for x in pos if x["damage"] == d and x["best"] >= 2)
                                                            / max(1, sum(1 for x in pos if x["damage"] == d)), 3)}
                        for d in sorted({x["damage"] for x in pos})}
    return out


# ---------- running ----------
def run(conn: psycopg.Connection, *, seed: int = 10, groups: int = 300, split: str = "test", workers: int = 2,
        alerts_fixture: Path | None = None, schema: str = SCHEMA, keep: bool = False,
        photos: Path | None = None, labels: Path = Path("data/labels/purchases.jsonl")) -> dict:
    """Build the schema, render, read, save, match, score. Returns the summary (+ items, per-image rows)."""
    t0 = time.time()
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")          # one Tesseract thread per worker
    planted.create_schema(conn, schema, copy_alerts=alerts_fixture is None)
    try:
        if alerts_fixture:
            load_fixture_alerts(conn, alerts_fixture)
        if photos:
            specs, images = real_set(conn, labels, photos)
            split = "all"
        else:
            specs = planted.plan(conn, seed, groups, damages=PRINT_DAMAGES, only_split=split)
            images = layout(specs, seed)
        alert_norm = dict(conn.execute("SELECT id, batch_norm FROM quality_alerts WHERE batch_norm IS NOT NULL").fetchall())
        cfg = pipeline.load_purchase_config()
        if cfg.get("vision_model"):
            raise SystemExit("cascade.yaml purchases.vision_model is set: this eval runs with Stage 2 off (Rs 0)")

        no_blur = {**cfg, "blur_threshold": 0.0}

        def work(im: dict) -> tuple[dict, pipeline.PurchaseRead, dict, list[dict] | None]:
            data, params = render(im, specs)
            read = pipeline.read_upload(data, im["input_type"], cfg)
            diag = None
            if read.needs_retake:
                diag = [{**r, "batch_norm": batch_norm(r.get("batch_raw"))}
                        for r in pipeline.read_upload(data, im["input_type"], no_blur).rows]
            return im, read, params, diag

        reads: dict[int, dict] = {}
        cost = 0.0
        with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(workers) as pool:
            for im, read, params, diag in pool.map(work, images):
                ids = [] if read.needs_retake else store.save(conn, read, Path(tmp))   # as POST /purchases
                cost += read.cost_inr
                rows = [{**r, "id": pid, "batch_norm": batch_norm(r.get("batch_raw"))} for r, pid in zip(read.rows, ids)]
                reads[im["id"]] = {"rows": rows, "params": params, "latency_ms": read.latency_ms, "diag": diag,
                                   "rejected": diag is not None}
        st = matcher.load_settings()
        t_match = time.time()
        run_info = matcher.run(conn, "purchases", st, full=True)
        match_s = time.time() - t_match
        matches: dict[int, list[tuple[int, str]]] = defaultdict(list)
        for pid, aid, tier in conn.execute("SELECT purchase_id, alert_id, tier FROM matches"):
            matches[pid].append((aid, tier))
        items, per_image = score(images, specs, reads, matches, alert_norm, st)
    finally:
        if not keep:
            conn.rollback()
            planted.drop(conn, schema)
            conn.commit()
    res = {"by_type": {}, "data_tag": "real" if photos else "synthetic" if alerts_fixture else "planted",
           "settings": {"seed": seed, "groups": groups, "split": split, "photos": str(photos) if photos else "rendered",
                                       "alerts": str(alerts_fixture) if alerts_fixture else "public.quality_alerts",
                                       "matcher": asdict(st)},
           "kinds": dict(Counter(s["kind"] for s in specs)), "cost_inr": cost, "matcher_run": run_info,
           "matcher_s": round(match_s, 2), "seconds": round(time.time() - t0, 1)}
    for t in [k for k in pipeline.INPUT_TYPES if any(p["input_type"] == k for p in per_image)] + ["all"]:
        sel = {p["image"] for p in per_image if t == "all" or p["input_type"] == t}
        res["by_type"][t] = summarise([x for x in items if x["image"] in sel], [p for p in per_image if p["image"] in sel])
    res["_items"], res["_images"] = items, per_image
    return res


def per_image_all(res: dict) -> list[dict]:
    return res.get("_images", [])


def markdown(res: dict, title: str) -> str:
    out = [f"# {title}", "", f"Settings: `{json.dumps(res['settings'])}`", f"Planted kinds: `{json.dumps(res['kinds'])}`",
           f"Cost: Rs {res['cost_inr']:.2f} (Stage 2 off). Wall time {res['seconds']} s; matcher {res['matcher_s']} s.", "",
           "Every positive is caught, needs_retake (the user is told to take the photo again) or silently_missed "
           "(the user is told nothing: the safety number).", "",
           "| input | images | silently missed | needs retake | caught | recall strong | false alarms /100 clean | "
           "median read s |", "|---|---:|---|---|---|---|---|---:|"]
    for t, s in res["by_type"].items():
        out.append(f"| {t} | {s['images']} | **{s['silently_missed'].fmt()}** | {s['needs_retake'].fmt()} | "
                   f"{s['caught'].fmt()} | {s['recall_strong'].fmt()} | {s['false_alarms_per_100'].fmt(2, 100)} | "
                   f"{s['latency_s_median']} |")
    out += ["", "Where the silently missed positives were lost:", "", "| input | " + " | ".join(MISS_KINDS) + " |",
            "|---|" + "---:|" * len(MISS_KINDS)]
    for t, s in res["by_type"].items():
        out.append(f"| {t} | " + " | ".join(str(s["misses"].get(k, 0)) for k in MISS_KINDS) + " |")
    a = res["by_type"]["all"]
    out += ["", f"Positives {a['positives']}, clean purchases {a['clean']}. Batch read exactly: {a['batch_read_exact']} "
            f"of {a['positives']}; misreads the matcher still caught: {a['absorbed_misreads']}; caught only as weak: "
            f"{a['weak_only']}; OCR ghost rows with a strong/possible match: {a['ghost_false_alarms']}; extra "
            f"strong/possible matches to other alerts on positives: {a['wrong_alert_on_positives']}.", "",
            f"Stage 0 rejected {a['rejected_images']} of {a['images']} images as too blurry (POST /purchases answers "
            f"needs_retake). Re-read with the blur check off, {a['rejected_positives_readable_without_check']} of the "
            f"{a['needs_retake_positives']} rejected positives would have had a batch within the "
            "matcher's reach.", "",
            "Stage 0 rejections by condition: `" + json.dumps(dict(Counter(p["condition"] for p in per_image_all(res)
                                                                         if p["rejected"]))) + "`", "",
            "By condition (all inputs): `" + json.dumps(a["by_condition"]) + "`", "",
            "By print variation (all inputs): `" + json.dumps(a["by_damage"]) + "`", "",
            "Intervals: 95% bootstrap over images (1,000 resamples, fixed seed). "
            + ("REAL photos; the alert rows are planted from their labels." if res["data_tag"] == "real" else
               "Images are drawn and degraded (scripts/e2e_render.py), not photographed: an upper bound on what real "
               "photos give.")]
    return "\n".join(out) + "\n"


def matrix_rows(res: dict) -> list[Row]:
    tag = res["data_tag"]
    rows = []
    for t, s in res["by_type"].items():
        rates = {k: s[k] for k in ("silently_missed", "needs_retake", "caught", "recall_strong", "recall_possible",
                                   "recall_strong_possible", "recall_any", "false_alarms_per_100")}
        misses = ", ".join(f"{k}: {s['misses'].get(k, 0)}" for k in MISS_KINDS)
        rows.append(Row(f"end-to-end: {t}", tag, res["settings"]["split"], rates, cost_inr=0.0,
                        latency_s=s["latency_s_median"], params={k: v for k, v in res["settings"].items() if k != "matcher"},
                        note=f"silently missed: {misses}; " + ("real photos, labelled batches planted" if tag == "real"
                                                       else "rendered images")))
    return rows


def jsonable(res: dict) -> dict:
    def conv(v):
        if hasattr(v, "fmt"):
            return {"value": v.value, "lo": v.lo, "hi": v.hi, "n": v.n, "units": v.units}
        if isinstance(v, dict):
            return {k: conv(x) for k, x in v.items() if not str(k).startswith("_")}
        if isinstance(v, (date, datetime)):
            return v.isoformat()
        return v
    return conv(res)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groups", type=int, default=300, help="alert groups of the split to plant (default 300)")
    ap.add_argument("--seed", type=int, default=10)
    ap.add_argument("--split", default="test", choices=["test", "validation"])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--alerts-fixture", type=Path, help="synthetic alert list instead of the real one (CI)")
    ap.add_argument("--photos", type=Path, help="labelled REAL photos (type folders) instead of rendered images")
    ap.add_argument("--labels", type=Path, default=Path("data/labels/purchases.jsonl"))
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--no-mlflow", action="store_true")
    a = ap.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    with psycopg.connect(database_url()) as conn:
        res = run(conn, seed=a.seed, groups=a.groups, split=a.split, workers=a.workers, alerts_fixture=a.alerts_fixture,
                  keep=a.keep, photos=a.photos, labels=a.labels)
    REPORTS.mkdir(parents=True, exist_ok=True)
    md = markdown(res, f"End-to-end eval ({res['data_tag'].upper()}) {stamp}")
    path = REPORTS / f"e2e-{stamp}.md"
    path.write_text(md)
    (REPORTS / f"e2e-{stamp}.json").write_text(json.dumps(jsonable(res), indent=1, default=str))
    log_rows(EXPERIMENT, "run_e2e_eval", matrix_rows(res), {"seed": a.seed, "groups": a.groups, "split": a.split},
             enabled=not a.no_mlflow, artifacts=(path,))
    print(md)
    print(path)


if __name__ == "__main__":
    main()
