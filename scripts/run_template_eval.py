"""Stage A eval: does the template memory find the same form, and is "reuse" safe?

    python -m scripts.run_template_eval            # embeds FUNSD, builds the memory, writes reports
    python -m scripts.run_template_eval --no-mlflow

Steps:
1. Embed every FUNSD form: image = CLIP of the cleaned page; text = MiniLM of the gold labels
   (for a stored template) and of the OCR'd page words (for a query: a new page has no labels yet).
   Embeddings are cached in data/cache/template_embeddings.json (git-ignored).
2. Memory: every train form becomes a confirmed template (dataset='funsd').
3. Ground truth: memory form m truly matches query q if Jaccard(labels(q), labels(m)) >= 0.8.
4. Validation = leave-one-out over train (each train form queries the memory without itself).
   The reuse and partial thresholds are picked there, per embedding.
5. Test = FUNSD test forms against the full train memory, at those fixed thresholds.
6. EXPLAIN ANALYZE of the lookup query, CSV, chart, MLflow.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import psycopg

from app.cascade.config import load_config
from app.cascade.preprocess import preprocess
from app.cascade.template_memory import (COLUMNS, DIMS, Kind, SentenceTransformerEmbedder,
                                         TemplateMemoryConfig, ZoneThresholds, jaccard, label_set,
                                         labels_text, load_template_config, lookup_sql, page_text,
                                         store_template, to_pgvector, zone_for)
from scripts.run_ocr_eval import DEFAULT_URL, REPORTS, ZIP
from scripts.load_funsd import read_annotations

EMB_CACHE = Path("data/cache/template_embeddings.json")
FUNSD_DIR = Path("data/funsd")
KINDS: tuple[Kind, ...] = ("image", "text")
DATASET = "funsd"


@dataclass
class Form:
    split: str
    stem: str
    labels: frozenset[str]
    raw_labels: list[str]


@dataclass(frozen=True)
class Query:
    """One query's full ranking of the memory (best first) and its true matches."""
    stem: str
    ranked: list[tuple[str, float]]     # (template stem, cosine distance)
    true: frozenset[str]

    @property
    def best_distance(self) -> float | None:
        return self.ranked[0][1] if self.ranked else None

    def first_true_rank(self) -> int | None:
        for i, (s, _) in enumerate(self.ranked, 1):
            if s in self.true:
                return i
        return None


# ---------- pure pieces (tested) ----------

def true_matches(query: Form, memory: Sequence[Form], threshold: float) -> frozenset[str]:
    return frozenset(m.stem for m in memory
                     if m.stem != query.stem and jaccard(query.labels, m.labels) >= threshold)


def metrics(queries: Sequence[Query], t: ZoneThresholds, k: int = 3) -> dict[str, float | int | None]:
    """hit@k and MRR over queries that HAVE a true match; zones over all queries;
    reuse precision = share of reuse decisions whose best match is a true match."""
    n = len(queries)
    with_true = [q for q in queries if q.true]
    ranks = [q.first_true_rank() for q in with_true]
    zones = [zone_for(q.best_distance, t) for q in queries]
    reuse = [q for q, z in zip(queries, zones) if z == "reuse"]
    correct_reuse = sum(1 for q in reuse if q.ranked[0][0] in q.true)
    return {
        "queries": n,
        "queries_with_true_match": len(with_true),
        "hit_rate_at_3": (sum(1 for r in ranks if r is not None and r <= k) / len(with_true)) if with_true else None,
        "mrr": (sum(1 / r for r in ranks if r is not None) / len(with_true)) if with_true else None,
        "pct_reuse": zones.count("reuse") / n if n else None,
        "pct_partial": zones.count("partial") / n if n else None,
        "pct_cold": zones.count("cold") / n if n else None,
        "reuse_decisions": len(reuse),
        "correct_reuses": correct_reuse,
        "reuse_precision": correct_reuse / len(reuse) if reuse else None,
    }


def pick_thresholds(queries: Sequence[Query], min_precision: float, min_hit_rate: float,
                    k: int = 3) -> tuple[ZoneThresholds, dict[str, str]]:
    """On validation queries. reuse = the largest best-match distance at which the reuse
    decisions so far are still >= min_precision correct; partial = the largest distance (>= reuse)
    at which a true match is in the top k for >= min_hit_rate of the queries so far.
    Nothing qualifies -> 0.0 (never reuse) / = reuse (no partial zone)."""
    ordered = sorted((q for q in queries if q.ranked), key=lambda q: q.best_distance)
    reuse, partial = 0.0, None
    good = hits = 0
    why = {"reuse": "no distance keeps reuse precision at the floor", "partial": "no distance reaches the hit rate"}
    for i, q in enumerate(ordered, 1):
        good += q.ranked[0][0] in q.true
        hits += any(s in q.true for s, _ in q.ranked[:k])
        if good / i >= min_precision:
            reuse = q.best_distance
            why["reuse"] = f"{good}/{i} reuse decisions correct at <= {reuse:.4f}"
        if hits / i >= min_hit_rate:
            partial = q.best_distance
            why["partial"] = f"true match in top {k} for {hits}/{i} queries at <= {partial:.4f}"
    partial = max(reuse, partial if partial is not None else reuse)
    return ZoneThresholds(reuse, partial), why


# ---------- data ----------

def load_forms() -> dict[str, list[Form]]:
    out: dict[str, list[Form]] = {"train": [], "test": []}
    for (split, stem), doc in sorted(read_annotations(ZIP).items()):
        raw = [e["text"].strip() for e in doc["form"] if e.get("label") == "question" and e["text"].strip()]
        out[split].append(Form(split, stem, label_set(raw), raw))
    return out


def embed_all(forms: dict[str, list[Form]], blur: float) -> dict[str, dict[str, list[float]]]:
    """{split/stem: {image, label_text, page_text}}, cached on disk."""
    cache = json.loads(EMB_CACHE.read_text()) if EMB_CACHE.exists() else {}
    emb = SentenceTransformerEmbedder()
    todo = [f for fs in forms.values() for f in fs if f"{f.split}/{f.stem}" not in cache]
    for i, f in enumerate(todo, 1):
        pre = preprocess((FUNSD_DIR / f.split / f"{f.stem}.png").read_bytes(), blur)
        cache[f"{f.split}/{f.stem}"] = {"image": emb.image(pre.png),
                                       "label_text": emb.text(labels_text(f.raw_labels)),
                                       "page_text": emb.text(page_text(pre.png))}
        if i % 25 == 0 or i == len(todo):
            print(f"    embedded {i}/{len(todo)} pages")
            EMB_CACHE.parent.mkdir(parents=True, exist_ok=True)
            EMB_CACHE.write_text(json.dumps(cache))
    return cache


def build_memory(conn: psycopg.Connection, train: Sequence[Form], emb: dict) -> dict[str, str]:
    """Every train form -> a confirmed template. Returns {stem: template id}."""
    ids = {}
    for f in train:
        e = emb[f"train/{f.stem}"]
        ids[f.stem] = store_template(conn, f"funsd:{f.stem}", f.raw_labels, image_embedding=e["image"],
                                     text_embedding=e["label_text"], dataset=DATASET,
                                     source_image=str(FUNSD_DIR / "train" / f"{f.stem}.png"))
    conn.commit()
    return ids


def rank(conn: psycopg.Connection, kind: Kind, vector: list[float], id_to_stem: dict[str, str],
         exclude: str | None = None) -> list[tuple[str, float]]:
    """Full ranking of the FUNSD memory (same ORDER BY <=> as the runtime lookup, without LIMIT 3,
    so MRR can see ranks past 3)."""
    col = COLUMNS[kind]
    rows = conn.execute(
        f"SELECT id, {col} <=> %(q)s::vector FROM form_templates WHERE status = 'confirmed' "
        f"AND dataset = %(ds)s AND {col} IS NOT NULL AND id IS DISTINCT FROM %(ex)s::uuid "
        f"ORDER BY {col} <=> %(q)s::vector",
        {"q": to_pgvector(vector, kind), "ds": DATASET, "ex": exclude}).fetchall()
    return [(id_to_stem[str(i)], float(d)) for i, d in rows]


def query_key(kind: Kind) -> str:
    return "image" if kind == "image" else "page_text"


def explain(conn: psycopg.Connection, kind: Kind, vector: list[float], k: int) -> tuple[str, str]:
    """EXPLAIN ANALYZE of the runtime lookup, as the planner chooses, and with seq scans
    discouraged (to show the HNSW index can serve it)."""
    q = lookup_sql(kind)
    params = {"q": to_pgvector(vector, kind), "k": k}

    def run() -> str:
        text = "\n".join(r[0] for r in conn.execute("EXPLAIN (ANALYZE, BUFFERS) " + q, params))
        return re.sub(r"'\[[^\]]*\]'::vector", f"'[{DIMS[kind]} numbers]'::vector", text)
    plan = run()
    # Plain SET + RESET, not SET LOCAL: inside an open transaction, conn.transaction() is only a
    # savepoint, and SET LOCAL would outlive it and leak into the next EXPLAIN.
    conn.execute("SET enable_seqscan = off")
    try:
        forced = run()
    finally:
        conn.execute("RESET enable_seqscan")
    return plan, forced


def notional_stage2_cost(path: Path = REPORTS / "cascade_results.csv") -> float | None:
    """Average model-only ₹ per document on the test split of the last cascade run."""
    if not path.exists():
        return None
    vals = [float(r["model_inr_per_doc"]) for r in csv.DictReader(path.open())
            if r.get("split") == "test" and r.get("model_inr_per_doc")]
    return sum(vals) / len(vals) if vals else None


def plot(queries: dict[tuple[str, str], list[Query]], th: dict[str, ZoneThresholds], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, kind in zip(axes, KINDS):
        qs = queries[(kind, "test")]
        yes = [q.best_distance for q in qs if q.ranked and q.ranked[0][0] in q.true]
        no = [q.best_distance for q in qs if q.ranked and q.ranked[0][0] not in q.true]
        allv = yes + no
        lo, hi = (min(allv), max(allv)) if allv else (0.0, 1.0)
        bins = [lo + (hi - lo) * i / 20 for i in range(21)] if hi > lo else 20   # shared, so bars line up
        ax.hist(no, bins=bins, alpha=0.6, label=f"best match is NOT the same template ({len(no)})", color="#9a9a9a")
        ax.hist(yes, bins=bins, alpha=0.9, label=f"best match IS the same template ({len(yes)})", color="#2a6fdb")
        ax.axvline(th[kind].reuse, color="#1b8a3a", ls="--", label=f"reuse <= {th[kind].reuse:.3f}")
        ax.axvline(th[kind].partial, color="#d08a00", ls=":", label=f"partial <= {th[kind].partial:.3f}")
        ax.set_title(f"{kind} embedding: test forms vs train memory")
        ax.set_xlabel("cosine distance of the best match")
        ax.legend(fontsize=7, loc="upper right")
    axes[0].set_ylabel("test forms")
    fig.suptitle("Stage A template memory (thresholds picked on validation)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ---------- main ----------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    tcfg: TemplateMemoryConfig = load_template_config()
    forms = load_forms()
    print(f"FUNSD: {len(forms['train'])} train forms (memory + leave-one-out validation), "
          f"{len(forms['test'])} test forms (queries)")
    print("Embedding pages (CLIP ViT-B/32 + all-MiniLM-L6-v2, CPU) ...")
    emb = embed_all(forms, cfg.blur_threshold)

    url = os.getenv("DATABASE_URL", DEFAULT_URL)
    with psycopg.connect(url) as conn:
        ids = build_memory(conn, forms["train"], emb)
        id_to_stem = {v: k for k, v in ids.items()}
        print(f"Memory: {len(ids)} confirmed FUNSD templates")

        queries: dict[tuple[str, str], list[Query]] = {}
        for kind in KINDS:
            queries[(kind, "validation")] = [
                Query(f.stem, rank(conn, kind, emb[f"train/{f.stem}"][query_key(kind)], id_to_stem, ids[f.stem]),
                      true_matches(f, forms["train"], tcfg.jaccard_match)) for f in forms["train"]]
            queries[(kind, "test")] = [
                Query(f.stem, rank(conn, kind, emb[f"test/{f.stem}"][query_key(kind)], id_to_stem),
                      true_matches(f, forms["train"], tcfg.jaccard_match)) for f in forms["test"]]

        # Fresh statistics first: right after loading, the planner still thinks the embedding
        # columns are empty (old stats) or knows nothing (new column), and picks plans on that.
        conn.commit()
        conn.execute("ANALYZE form_templates")
        plans = {}
        sample = emb[f"test/{forms['test'][0].stem}"]
        for kind in KINDS:
            plans[kind] = explain(conn, kind, sample[query_key(kind)], tcfg.top_k)
        n_rows = conn.execute("SELECT count(*) FROM form_templates").fetchone()[0]

    stage2 = notional_stage2_cost()
    run_id = uuid.uuid4().hex[:12]
    th: dict[str, ZoneThresholds] = {}
    rows = []
    print(f"\nGround truth: same template if label-set Jaccard >= {tcfg.jaccard_match}")
    for kind in KINDS:
        th[kind], why = pick_thresholds(queries[(kind, "validation")], tcfg.reuse_min_precision,
                                        tcfg.partial_min_hit_rate, tcfg.top_k)
        print(f"  {kind}: reuse <= {th[kind].reuse:.4f} ({why['reuse']}); "
              f"partial <= {th[kind].partial:.4f} ({why['partial']})")
        for split in ("validation", "test"):
            m = metrics(queries[(kind, split)], th[kind], tcfg.top_k)
            saving = m["correct_reuses"] * stage2 if stage2 is not None else None
            rows.append({"embedding": kind, "split": split, "reuse_threshold": round(th[kind].reuse, 4),
                         "partial_threshold": round(th[kind].partial, 4), **m,
                         "assumed_stage2_inr_per_call": round(stage2, 4) if stage2 is not None else None,
                         "notional_saving_inr": round(saving, 4) if saving is not None else None})

    # Winner: decided on validation (MRR, then hit@3), test only reported.
    val = {r["embedding"]: r for r in rows if r["split"] == "validation"}
    winner = max(KINDS, key=lambda k: (val[k]["mrr"] or 0, val[k]["hit_rate_at_3"] or 0))
    for r in rows:
        r["chosen"] = r["embedding"] == winner

    REPORTS.mkdir(exist_ok=True)
    csv_path = REPORTS / "template_memory_results.csv"
    with csv_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    png_path = REPORTS / "template_memory_distances.png"
    plot(queries, th, png_path)

    explain_path = REPORTS / "template_lookup_explain.txt"
    lines = [f"EXPLAIN ANALYZE of the Stage A lookup (form_templates has {n_rows} rows; "
             f"FUNSD memory {len(ids)} confirmed templates).", ""]
    used = {}
    for kind in KINDS:
        plan, forced = plans[kind]
        used[kind] = "hnsw" in plan.lower()
        lines += [f"== {kind}: lookup query", lookup_sql(kind), "",
                  "-- plan the planner chose:", plan, "",
                  "-- same query with SET enable_seqscan = off (shows the HNSW index can serve it):",
                  forced, ""]
    explain_path.write_text("\n".join(lines))

    def f(v, p=3):
        return "-" if v is None else (f"{v:.{p}f}" if isinstance(v, float) else str(v))
    print("\nembedding split       hit@3   MRR  reuse% partial% cold%  reuse_prec  true-match queries  correct reuses")
    for r in rows:
        print(f"{r['embedding']:9} {r['split']:10} {f(r['hit_rate_at_3']):>6} {f(r['mrr']):>5} "
              f"{f(r['pct_reuse'] and r['pct_reuse'] * 100, 1):>6} {f(r['pct_partial'] and r['pct_partial'] * 100, 1):>8} "
              f"{f(r['pct_cold'] and r['pct_cold'] * 100, 1):>5} {f(r['reuse_precision']):>11} "
              f"{r['queries_with_true_match']:>8} of {r['queries']:<4} {r['correct_reuses']:>12}")
    print(f"\nChosen embedding (on validation MRR): {winner}")
    if stage2 is not None:
        print(f"Notional saving ASSUMPTION: each correct reuse saves one Stage 2 call at "
              f"₹{stage2:.4f} (average model cost per test document, reports/cascade_results.csv).")
    for kind in KINDS:
        print(f"EXPLAIN ({kind}): HNSW index {'USED' if used[kind] else 'NOT used'} by the planner's own choice")
    print(f"Saved {csv_path}, {png_path}, {explain_path}")

    if not args.no_mlflow:
        import mlflow
        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
        mlflow.set_experiment("formlens-template-memory")
        for kind in KINDS:
            with mlflow.start_run(run_name=f"template-{kind}-{run_id}"):
                mlflow.log_params({"embedding": kind, "jaccard_match": tcfg.jaccard_match,
                                   "reuse_min_precision": tcfg.reuse_min_precision,
                                   "partial_min_hit_rate": tcfg.partial_min_hit_rate,
                                   "reuse_threshold": th[kind].reuse, "partial_threshold": th[kind].partial,
                                   "chosen": kind == winner, "hnsw_used": used[kind]})
                for r in rows:
                    if r["embedding"] == kind:
                        mlflow.log_metrics({f"{r['split']}_{k}": float(v) for k, v in r.items()
                                            if isinstance(v, (int, float)) and not isinstance(v, bool)
                                            and k not in ("reuse_threshold", "partial_threshold")})
                for p in (csv_path, png_path, explain_path):
                    mlflow.log_artifact(str(p))
        print("Logged to MLflow (experiment formlens-template-memory).")


if __name__ == "__main__":
    main()
