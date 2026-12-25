"""Stage A robustness eval: does the memory still find a form after a worse scan?

    python -m scripts.run_robustness_eval            # degrades, embeds, queries, writes reports
    python -m scripts.run_robustness_eval --no-mlflow

Steps:
1. Pick 40 FUNSD train forms (fixed seed). Make 3 degraded copies of each with OpenCV, each copy
   one degradation: rotate +-3 deg, Gaussian blur, Gaussian noise, JPEG q=40, scale 0.7.
   Types are dealt round-robin, so each form gets 3 different types and each type 24 copies.
2. Every copy goes through Stage 0 (preprocess, as a real scan would) and is embedded like a
   query page (image = CLIP of the cleaned page; text = MiniLM of its OCR'd words).
3. Query the same memory as scripts/run_template_eval.py (the 149 train forms, original scans).
   True match = the copy's own source form, plus any form whose labels have Jaccard >= 0.8 with
   it (the Phase 4 ground truth). "Nearest wrong form" = the closest form that is not a true match.
4. hit@1, hit@3 and the distances per degradation type.
5. Reuse threshold re-picked on the copies of 20 forms ("pick" half), reported on the copies of
   the other 20 ("report" half). Split by source form, so no form has copies on both sides.
   Cross-check: the same threshold on the Phase 4 leave-one-out queries (different forms).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import statistics
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import psycopg

from app.cascade.config import load_config
from app.cascade.preprocess import preprocess
from app.cascade.template_memory import (Kind, SentenceTransformerEmbedder, ZoneThresholds,
                                         load_template_config, page_text)
from scripts.run_ocr_eval import DEFAULT_URL, REPORTS
from scripts.run_template_eval import (FUNSD_DIR, KINDS, Form, Query, build_memory, embed_all, load_forms,
                                       metrics, pick_thresholds, query_key, rank, true_matches)

SEED = 4
N_FORMS = 40
COPIES = 3
TYPES = ("rotate", "blur", "noise", "jpeg", "scale")
VERSION = "v1"   # bump when a degradation changes, so cached embeddings are not reused
CACHE = Path("data/cache/robustness_embeddings.json")


# ---------- degradations (OpenCV, notes ch 35) ----------

def degrade(gray: np.ndarray, kind: str, rng: random.Random) -> tuple[np.ndarray, str]:
    """One degradation of a grayscale page. Returns (image, parameter note)."""
    if kind == "rotate":            # a page fed in at a slight angle
        angle = rng.choice((-3.0, 3.0))
        h, w = gray.shape
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        return cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=255), f"{angle:+.0f} deg"
    if kind == "blur":              # out-of-focus phone photo
        return cv2.GaussianBlur(gray, (0, 0), sigmaX=1.5), "sigma 1.5"
    if kind == "noise":             # sensor / photocopy grain
        nrng = np.random.default_rng(rng.randrange(2**32))
        noisy = gray.astype(np.float32) + nrng.normal(0, 25, gray.shape)
        return np.clip(noisy, 0, 255).astype(np.uint8), "sigma 25"
    if kind == "jpeg":              # heavy compression (messaging apps)
        ok, buf = cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, 40])
        return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE), "q 40"
    if kind == "scale":             # lower-resolution scan
        h, w = gray.shape
        return cv2.resize(gray, (round(w * 0.7), round(h * 0.7)), interpolation=cv2.INTER_AREA), "x0.7"
    raise ValueError(f"unknown degradation {kind!r}")


def plan_copies(stems: Sequence[str], copies: int = COPIES, types: Sequence[str] = TYPES) -> list[tuple[str, int, str]]:
    """(stem, copy number, type), dealt round-robin: each form gets `copies` different types
    (needs copies <= len(types)) and each type the same share overall."""
    if copies > len(types):
        raise ValueError("more copies than degradation types")
    return [(s, j, types[(copies * i + j) % len(types)]) for i, s in enumerate(stems) for j in range(copies)]


def split_forms(stems: Sequence[str]) -> tuple[list[str], list[str]]:
    """Half the forms pick the threshold, the other half report it. By form, never by copy."""
    half = len(stems) // 2
    return list(stems[:half]), list(stems[half:])


# ---------- per-copy result and summaries (pure, tested) ----------

@dataclass(frozen=True)
class CopyResult:
    stem: str              # source form
    copy: int
    degradation: str
    query: Query           # full ranking of the memory, true = source + Jaccard partners

    @property
    def true_distance(self) -> float | None:
        """Distance to the closest true match."""
        return next((d for s, d in self.query.ranked if s in self.query.true), None)

    @property
    def wrong_distance(self) -> float | None:
        """Distance to the closest form that is NOT a true match."""
        return next((d for s, d in self.query.ranked if s not in self.query.true), None)


def summarise(results: Sequence[CopyResult]) -> dict[str, float | int | None]:
    n = len(results)
    ranks = [r.query.first_true_rank() for r in results]
    td = [r.true_distance for r in results if r.true_distance is not None]
    wd = [r.wrong_distance for r in results if r.wrong_distance is not None]
    closer = [r for r in results if r.true_distance is not None and r.wrong_distance is not None
              and r.true_distance < r.wrong_distance]
    med = lambda xs: statistics.median(xs) if xs else None   # noqa: E731
    return {
        "copies": n,
        "hit_at_1": sum(1 for k in ranks if k == 1) / n if n else None,
        "hit_at_3": sum(1 for k in ranks if k is not None and k <= 3) / n if n else None,
        "true_dist_median": med(td),
        "true_dist_max": max(td) if td else None,
        "wrong_dist_median": med(wd),
        "wrong_dist_min": min(wd) if wd else None,
        "median_margin": med([w - t for t, w in ((r.true_distance, r.wrong_distance) for r in results)
                              if t is not None and w is not None]),
    }


# ---------- embedding ----------

def embed_copies(plan: Sequence[tuple[str, int, str]], blur: float) -> dict[str, dict]:
    """{stem/copy/type: {image, page_text, readable, note}}, cached on disk."""
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    emb = SentenceTransformerEmbedder()
    todo = [p for p in plan if key(*p) not in cache]
    for i, (stem, j, kind) in enumerate(todo, 1):
        gray = cv2.imread(str(FUNSD_DIR / "train" / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
        rng = random.Random(f"{SEED}/{stem}/{j}/{kind}")
        bad, note = degrade(gray, kind, rng)
        ok, buf = cv2.imencode(".png", bad)
        pre = preprocess(buf.tobytes(), blur)
        cache[key(stem, j, kind)] = {"image": emb.image(pre.png), "page_text": emb.text(page_text(pre.png)),
                                     "readable": pre.readable, "angle": pre.angle,
                                     "blur_score": round(pre.blur_score, 1), "note": note}
        if i % 20 == 0 or i == len(todo):
            print(f"    embedded {i}/{len(todo)} degraded copies")
            CACHE.parent.mkdir(parents=True, exist_ok=True)
            CACHE.write_text(json.dumps(cache))
    return cache


def key(stem: str, j: int, kind: str) -> str:
    return f"{VERSION}/{stem}/{j}/{kind}"


def plot(results: dict[str, list[CopyResult]], reuse: dict[str, float], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, kind in zip(axes, KINDS):
        rs = results[kind]
        for i, t in enumerate(TYPES):
            sub = [r for r in rs if r.degradation == t]
            rng = random.Random(i)
            for vals, dx, color, lab in (([r.true_distance for r in sub], -0.17, "#2a6fdb", "true match (own source form)"),
                                         ([r.wrong_distance for r in sub], 0.17, "#9a9a9a", "nearest wrong form")):
                vals = [v for v in vals if v is not None]
                xs = [i + dx + rng.uniform(-0.09, 0.09) for _ in vals]
                ax.scatter(xs, vals, s=12, color=color, alpha=0.8, label=lab if i == 0 else None)
        ax.axhline(reuse[kind], color="#1b8a3a", ls="--", label=f"reuse <= {reuse[kind]:.4f} (picked on half the forms)")
        ax.set_xticks(range(len(TYPES)), TYPES)
        ax.set_title(f"{kind} embedding: 120 degraded copies vs 149-form memory")
        ax.set_ylabel("cosine distance")
        ax.legend(fontsize=7, loc="upper left")
    fig.suptitle("Stage A robustness: distance to the true match vs the nearest wrong form")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ---------- main ----------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    tcfg = load_template_config()
    forms = load_forms()
    train = forms["train"]
    by_stem: dict[str, Form] = {f.stem: f for f in train}
    stems = sorted(random.Random(SEED).sample(sorted(by_stem), N_FORMS))
    random.Random(SEED + 1).shuffle(stems)
    pick_stems, report_stems = split_forms(stems)
    plan = plan_copies(stems)
    print(f"{len(stems)} train forms x {COPIES} degraded copies = {len(plan)} queries "
          f"({len(plan) // len(TYPES)} per type: {', '.join(TYPES)})")

    print("Embedding the originals (cached from Phase 4) and the degraded copies ...")
    emb = embed_all({"train": train, "test": []}, cfg.blur_threshold)
    cemb = embed_copies(plan, cfg.blur_threshold)

    with psycopg.connect(os.getenv("DATABASE_URL", DEFAULT_URL)) as conn:
        ids = build_memory(conn, train, emb)
        id_to_stem = {v: k for k, v in ids.items()}
        results: dict[str, list[CopyResult]] = {}
        phase4: dict[str, list[Query]] = {}
        for kind in KINDS:
            results[kind] = [
                CopyResult(s, j, t, Query(f"{s}/{j}/{t}", rank(conn, kind, cemb[key(s, j, t)][query_key(kind)], id_to_stem),
                                          true_matches(by_stem[s], train, tcfg.jaccard_match) | {s}))
                for s, j, t in plan]
            phase4[kind] = [Query(f.stem, rank(conn, kind, emb[f"train/{f.stem}"][query_key(kind)], id_to_stem, ids[f.stem]),
                                  true_matches(f, train, tcfg.jaccard_match)) for f in train]

    unreadable = [k for k in (key(*p) for p in plan) if not cemb[k]["readable"]]
    rows: list[dict] = []
    reuse: dict[str, float] = {}
    for kind in KINDS:
        rs = results[kind]
        for t in (*TYPES, "all"):
            sub = [r for r in rs if t in ("all", r.degradation)]
            rows.append({"embedding": kind, "half": "all", "degradation": t, **summarise(sub)})
        pick_q = [r.query for r in rs if r.stem in pick_stems]
        rep_q = [r.query for r in rs if r.stem in report_stems]
        th, why = pick_thresholds(pick_q, tcfg.reuse_min_precision, tcfg.partial_min_hit_rate, tcfg.top_k)
        reuse[kind] = th.reuse
        zt = ZoneThresholds(th.reuse, max(th.reuse, tcfg.zones[kind].partial))
        print(f"  {kind}: reuse <= {th.reuse:.4f} ({why['reuse']})")
        for half, qs in (("pick", pick_q), ("report", rep_q), ("phase4_validation", phase4[kind])):
            m = metrics(qs, zt, tcfg.top_k)
            sub = [r for r in rs if (r.stem in pick_stems) == (half == "pick")] if half != "phase4_validation" else []
            rows.append({"embedding": kind, "half": half, "degradation": "all",
                         **(summarise(sub) if sub else {"copies": len(qs)}),
                         "reuse_threshold": round(th.reuse, 4), "reuse_decisions": m["reuse_decisions"],
                         "correct_reuses": m["correct_reuses"], "reuse_precision": m["reuse_precision"],
                         "pct_reuse": m["pct_reuse"]})

    REPORTS.mkdir(exist_ok=True)
    fields = ["embedding", "half", "degradation", "copies", "hit_at_1", "hit_at_3", "true_dist_median",
              "true_dist_max", "wrong_dist_median", "wrong_dist_min", "median_margin", "reuse_threshold",
              "reuse_decisions", "correct_reuses", "reuse_precision", "pct_reuse"]
    csv_path = REPORTS / "robustness_results.csv"
    with csv_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    copies_path = REPORTS / "robustness_copies.csv"
    with copies_path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["embedding", "source_form", "copy", "degradation", "param", "half", "readable",
                    "deskew_angle", "first_true_rank", "true_distance", "nearest_wrong_distance"])
        for kind in KINDS:
            for r in results[kind]:
                c = cemb[key(r.stem, r.copy, r.degradation)]
                w.writerow([kind, r.stem, r.copy, r.degradation, c["note"],
                            "pick" if r.stem in pick_stems else "report", c["readable"], c["angle"],
                            r.query.first_true_rank(), round(r.true_distance, 5), round(r.wrong_distance, 5)])
    png_path = REPORTS / "robustness_distances.png"
    plot(results, reuse, png_path)

    def f(v, p=3):
        return "-" if v is None else (f"{v:.{p}f}" if isinstance(v, float) else str(v))
    print(f"\nPages Stage 0 marked unreadable: {len(unreadable)} of {len(plan)}")
    print("embedding half    degradation copies hit@1 hit@3 true_med wrong_med wrong_min margin  reuse<= reuses correct prec")
    for r in rows:
        print(f"{r['embedding']:9} {r['half']:8} {r['degradation']:11} {r['copies']:>6} {f(r.get('hit_at_1')):>5} "
              f"{f(r.get('hit_at_3')):>5} {f(r.get('true_dist_median'), 4):>8} {f(r.get('wrong_dist_median'), 4):>9} "
              f"{f(r.get('wrong_dist_min'), 4):>9} {f(r.get('median_margin'), 4):>6}  {f(r.get('reuse_threshold'), 4):>7} "
              f"{f(r.get('reuse_decisions')):>6} {f(r.get('correct_reuses')):>7} {f(r.get('reuse_precision')):>4}")
    print(f"Saved {csv_path}, {copies_path}, {png_path}")

    if not args.no_mlflow:
        import mlflow
        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
        mlflow.set_experiment("formlens-template-memory")
        run_id = uuid.uuid4().hex[:12]
        for kind in KINDS:
            with mlflow.start_run(run_name=f"robustness-{kind}-{run_id}"):
                mlflow.log_params({"embedding": kind, "forms": N_FORMS, "copies_per_form": COPIES,
                                   "degradations": ",".join(TYPES), "seed": SEED,
                                   "reuse_threshold": reuse[kind], "unreadable_copies": len(unreadable)})
                for r in rows:
                    if r["embedding"] == kind:
                        mlflow.log_metrics({f"{r['half']}_{r['degradation']}_{k}": float(v) for k, v in r.items()
                                            if isinstance(v, (int, float)) and not isinstance(v, bool)})
                for p in (csv_path, copies_path, png_path):
                    mlflow.log_artifact(str(p))
        print("Logged to MLflow (experiment formlens-template-memory, runs robustness-*).")


if __name__ == "__main__":
    main()
