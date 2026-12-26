"""CI eval gate: the full cascade on 10 FUNSD test forms, from recordings only.

    python -m scripts.smoke_eval                    # run, write reports/smoke.json + smoke.md, gate
    python -m scripts.smoke_eval --write-baseline   # on purpose only: make this run the new baseline

Stage 0 (OpenCV) and Stage 1 (Tesseract) run for real. Stage A (pgvector memory of the 149 FUNSD
train forms) and Stage 2 (meta/muse-ember-1.1) are replayed from tests/fixtures/recorded/: any
miss is a hard error (exit 2), never a live call. Needs Postgres with the migrations applied;
the memory is written inside one transaction that is rolled back, so the database is unchanged.

Gate: hard-fails only on a REGRESSION against reports/baseline.json (exit 1):
- accepted-field accuracy drops below the baseline's, or
- notional ₹ per correct document rises more than 10% above the baseline's;
or on a missing recording (exit 2). The accuracy floor (accuracy_floor_f1 in cascade.yaml) is
reported as a target (✅/❌) but does not fail the run until a model meets it on validation
(docs/ci-cd.md).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import psycopg

from app.cascade.calibration import PointsCalibrator
from app.cascade.cascade import run_document
from app.cascade.config import load_config
from app.cascade.errata import audited, load_errata
from app.cascade.ocr_stage import OcrStage
from app.cascade.preprocess import preprocess
from app.cascade.replay import ReplayEmbedder, ReplayMiss, ReplayStore, ReplayVisionStage, memory_rows
from app.cascade.template_memory import TemplateMemory, load_template_config, store_template
from app.cascade.vision_stage import load_vision_config
from scripts.load_funsd import fields_from_annotation, pairs_from_annotation, read_annotations

FIXTURES = Path("tests/fixtures/recorded")
ZIP = Path("data/funsd/dataset.zip")
REPORTS = Path("reports")
MAX_COST_RISE = 0.10        # fail when ₹ per correct document is more than 10% above the baseline
DEFAULT_URL = "postgresql://formlens:formlens@localhost:5432/formlens"


@dataclass
class SmokeForm:
    stem: str
    image: bytes
    fields: list[dict]
    gold: dict[str, str]


def load_smoke_forms(zpath: Path, stems: list[str], split: str = "test") -> list[SmokeForm]:
    """Images and gold values straight from the FUNSD zip (same fields as the cascade eval)."""
    ann = read_annotations(zpath)
    folder = {"test": "testing_data", "train": "training_data"}[split]
    out = []
    with zipfile.ZipFile(zpath) as z:
        for s in stems:
            doc = ann[(split, s)]
            gold = dict(pairs_from_annotation(doc))
            fields = [f for f in fields_from_annotation(doc) if f["name"] in gold]
            out.append(SmokeForm(s, z.read(f"dataset/{folder}/images/{s}.png"), fields, gold))
    return out


def train_labels(zpath: Path) -> dict[str, list[str]]:
    """Every train form's question labels: what each memory template stores as its fields."""
    return {stem: [e["text"].strip() for e in doc["form"] if e.get("label") == "question" and e["text"].strip()]
            for (split, stem), doc in read_annotations(zpath).items() if split == "train"}


# ---------- scoring and the gate (pure, tested) ----------

def score(runs: list, golds: list[dict[str, str]], t1: float, t2: float, human_inr: float) -> dict:
    """Same rules as scripts.run_cascade_eval.sweep, at one Stage 2 threshold."""
    from app.cascade.normalize import values_match
    accepted = correct = human = correct_docs = 0
    model_inr = sum(v.raw.get("notional_cost_inr", 0.0) for r in runs for v in r.vision.values())
    for run, gold in zip(runs, golds, strict=True):
        ok_doc = True
        for name, expected in gold.items():
            value, stage = run.route(name, t1, t2)
            if stage == "human":
                human += 1                   # a person types it in: assumed correct
                continue
            accepted += 1
            ok = values_match(value, expected)
            correct += ok
            ok_doc = ok_doc and ok
        correct_docs += ok_doc
    total = model_inr + human * human_inr
    return {"docs": len(runs), "fields": accepted + human, "accepted": accepted, "accepted_correct": correct,
            "human": human, "accepted_accuracy": round(correct / accepted, 4) if accepted else None,
            "correct_docs": correct_docs, "model_inr": round(model_inr, 4), "human_inr": round(human * human_inr, 4),
            "inr_per_correct_doc": round(total / correct_docs, 4) if correct_docs else None}


def gate(current: dict, baseline: dict | None, max_rise: float = MAX_COST_RISE) -> list[str]:
    """Reasons to fail (regressions against the baseline only); empty = pass."""
    if baseline is None:
        return ["no reports/baseline.json: create one on purpose with --write-baseline"]
    fails = []
    acc, base_acc = current["accepted_accuracy"], baseline.get("accepted_accuracy")
    if acc is not None and base_acc is not None and acc < base_acc - 1e-9:
        fails.append(f"accepted-field accuracy dropped: {base_acc:.4f} -> {acc:.4f}")
    cur, base = current["inr_per_correct_doc"], baseline.get("inr_per_correct_doc")
    if cur is None and base is not None:
        fails.append("no document is fully correct any more, so ₹ per correct document is undefined")
    elif cur is not None and base is not None and cur > base * (1 + max_rise):
        fails.append(f"₹ per correct document rose {cur / base - 1:+.1%} (₹{base:.2f} -> ₹{cur:.2f}), "
                     f"more than {max_rise:.0%}")
    return fails


def meets_floor(current: dict, floor: float) -> bool | None:
    """The accuracy target. None = nothing was machine-accepted, so there is nothing to judge."""
    acc = current["accepted_accuracy"]
    return None if acc is None else acc >= floor


def markdown(current: dict, baseline: dict | None, floor: float, fails: list[str]) -> str:
    def f(v, p=4):
        return "-" if v is None else (f"{v:.{p}f}" if isinstance(v, float) else str(v))
    b = baseline or {}
    target = {True: "✅ met", False: "❌ not met", None: "- (nothing accepted)"}[meets_floor(current, floor)]
    a = current.get("audited_accepted_accuracy")
    a_target = "-" if a is None else ("✅ met" if a >= floor else "❌ not met")
    rows = [("Accepted-field accuracy (official FUNSD)", "accepted_accuracy", "gate: no drop vs baseline"),
            ("₹ per correct document (official)", "inr_per_correct_doc", f"gate: ≤ baseline +{MAX_COST_RISE:.0%}"),
            ("Accepted-field accuracy (audited gold*)", "audited_accepted_accuracy", "report only"),
            ("₹ per correct document (audited gold*)", "audited_inr_per_correct_doc", "report only"),
            ("Fields machine-accepted", "accepted", ""), ("Accepted and correct", "accepted_correct", ""),
            ("Fields to a person", "human", ""), ("Fully correct documents", "correct_docs", ""),
            ("Model ₹ (notional, 10 docs)", "model_inr", ""), ("Live model calls", "live_calls", "must be 0")]
    lines = ["### Eval gate: cascade smoke set (10 FUNSD test forms, recorded Stage 2)", "",
             "| Metric | This run | Baseline | Rule |", "|---|---|---|---|"]
    lines += [f"| {name} | {f(current.get(k))} | {f(b.get(k))} | {rule} |" for name, k, rule in rows]
    zones = current.get("stage_a_zones") or {}
    lines += ["", f"**Target** (reported, not gating yet): accepted-field accuracy ≥ {floor:.2f}: {target} official, "
              f"{a_target} audited*", "",
              "*Audited gold = official FUNSD with `data/funsd_errata.csv` applied. Only fields where the model "
              "disagreed were checked, so the audited score is biased upward.", "",
              f"Stage A zones: {', '.join(f'{z} {n}' for z, n in sorted(zones.items())) or '-'}; "
              f"model {current.get('model')}; Stage 2 threshold {current.get('stage2_threshold')}.", ""]
    lines.append("**Gate: PASS** (no regression against the baseline)" if not fails
                 else "**Gate: FAIL**\n\n" + "\n".join(f"- {x}" for x in fails))
    return "\n".join(lines) + "\n"


# ---------- run ----------

def run_smoke(conn: psycopg.Connection, fixtures: Path = FIXTURES, zpath: Path = ZIP, extras: dict | None = None) -> dict:
    """The gate's numbers (what baseline.json holds). Pass `extras={}` to also get the runs, golds and
    per-form seconds back, for the eval-matrix rows (log_matrix)."""
    cfg, vcfg, tcfg = load_config(), load_vision_config(), load_template_config()
    manifest = json.loads((fixtures / "smoke_set.json").read_text())
    store = ReplayStore(fixtures)
    spec = vcfg.model(manifest["model"])
    vision = ReplayVisionStage(spec, vcfg, store, PointsCalibrator.load(fixtures / "vision_calibration.json"))
    ocr = OcrStage(calibrator=PointsCalibrator.load(fixtures / "ocr_calibration.json"))

    labels = train_labels(zpath)
    for stem, vec in memory_rows(store):              # Stage A memory: confirmed FUNSD train templates
        store_template(conn, f"funsd:{stem}", labels[stem], image_embedding=vec, text_embedding=None, dataset="funsd")
    memory = TemplateMemory(conn, ReplayEmbedder(store), tcfg, "image")

    forms = load_smoke_forms(zpath, [x["stem"] for x in manifest["forms"]])
    t1 = t2 = cfg.threshold
    runs = []
    seconds = []
    for f in forms:
        store.bind(preprocess(f.image, cfg.blur_threshold).png, f.stem)   # same bytes prepare() makes
        t0 = time.perf_counter()
        runs.append(run_document(f.image, f.fields, ocr, t1, vision, cfg.blur_threshold, memory=memory))
        seconds.append(time.perf_counter() - t0)
    if vision.stats.calls:
        raise ReplayMiss(f"{vision.stats.calls} live calls were made")
    result = score(runs, [f.gold for f in forms], t1, t2, vcfg.human_review_inr_per_field)
    errata = load_errata()        # audited gold: reported next to the official score, never gated on
    aud = score(runs, [audited(f.gold, f.stem, errata) for f in forms], t1, t2, vcfg.human_review_inr_per_field)
    result.update({f"audited_{k}": aud[k] for k in ("accepted_accuracy", "accepted_correct", "correct_docs",
                                                   "inr_per_correct_doc")})
    result.update(model=spec.id, stage2_threshold=t2, live_calls=vision.stats.calls,
                  replayed_responses=vision.stats.cache_hits,
                  stage_a_zones=dict(Counter(r.template.zone for r in runs if r.template)),
                  forms=[f.stem for f in forms])
    if extras is not None:
        extras.update(runs=runs, golds=[f.gold for f in forms],
                      audited_golds=[audited(f.gold, f.stem, errata) for f in forms], seconds=seconds)
    return result


def log_matrix(extras: dict, current: dict) -> None:
    """Eval-matrix rows for the smoke set (split "smoke") into MLflow; scripts.build_eval_matrix reads them.
    Stage 2 is replayed, so latency here is Stage 0+1+A only, and nothing measures consistency."""
    import statistics

    from app.cascade.calibration import expected_calibration_error
    from app.cascade.normalize import values_match
    from app.cascade.tracking import Tracker, common_params
    from scripts.run_cascade_eval import THRESHOLDS
    cfg, vcfg = load_config(), load_vision_config()
    runs, golds, agolds = extras["runs"], extras["golds"], extras["audited_golds"]
    human_inr, t1, model = vcfg.human_review_inr_per_field, cfg.threshold, current["model"]
    pairs = [(v.confidence, values_match(v.value, g[k])) for r, g in zip(runs, golds) for k, v in r.vision.items() if not v.error]
    ocr_pairs = [(v.confidence, values_match(v.value, g[k])) for r, g in zip(runs, golds) for k, v in r.ocr.items()]
    ece2 = expected_calibration_error([c for c, _ in pairs], [o for _, o in pairs]) if pairs else None
    ece1 = expected_calibration_error([c for c, _ in ocr_pairs], [o for _, o in ocr_pairs]) if ocr_pairs else None
    latency = statistics.median(extras["seconds"])

    def row(t2: float, ece: float | None) -> dict:
        o, a = score(runs, golds, t1, t2, human_inr), score(runs, agolds, t1, t2, human_inr)
        total = o["model_inr"] + o["human_inr"]
        return {"official_accuracy": o["accepted_accuracy"], "audited_accuracy": a["accepted_accuracy"],
                "pct_auto_accepted": o["accepted"] / o["fields"], "inr_per_doc": total / o["docs"],
                "inr_per_correct_doc": o["inr_per_correct_doc"], "ece": ece, "median_latency_s": latency,
                "ocr_median_latency_s": latency}

    tracker = Tracker("smoke_eval")
    with tracker.parent("smoke-eval", common_params("smoke", model, t1)):
        for t2 in THRESHOLDS:
            with tracker.child("stage2-vision", common_params("smoke", model, t2), matrix_row=f"{model} @ {t2:.2f}"):
                tracker.metrics(row(t2, ece2))
        with tracker.child("cascade", {**common_params("smoke", model, t1), "threshold_choice": "configured threshold"},
                           matrix_row="Full cascade"):
            tracker.metrics(row(t1, ece2))
        with tracker.child("stage1-ocr", common_params("smoke", "tesseract"), matrix_row="OCR-only"):
            o = score(runs, golds, t1, 1.01, human_inr)   # no Stage 2 answer clears 1.01: OCR or a person
            m = {**row(1.01, ece1), "inr_per_doc": o["human_inr"] / o["docs"],      # no model is paid
                 "inr_per_correct_doc": o["human_inr"] / o["correct_docs"] if o["correct_docs"] else None}
            tracker.metrics(m)
        with tracker.child("human", common_params("smoke", "human"), matrix_row="All-human baseline"):
            per = sum(len(g) for g in golds) * human_inr / len(golds)
            tracker.metrics({"pct_auto_accepted": 0.0, "inr_per_doc": per, "inr_per_correct_doc": per})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--baseline", type=Path, default=REPORTS / "baseline.json")
    ap.add_argument("--out", type=Path, default=REPORTS / "smoke.json")
    ap.add_argument("--markdown", type=Path, default=REPORTS / "smoke.md")
    ap.add_argument("--write-baseline", action="store_true", help="make this run the baseline (on purpose only)")
    ap.add_argument("--mlflow", action="store_true", help="also log eval-matrix rows (split 'smoke') to MLflow")
    args = ap.parse_args()

    floor = load_config().accuracy_floor_f1
    try:
        with psycopg.connect(os.getenv("DATABASE_URL", DEFAULT_URL)) as conn:
            try:
                extras: dict = {}
                result = run_smoke(conn, extras=extras)
            finally:
                conn.rollback()                       # leave the database as it was
    except ReplayMiss as e:
        print(f"REPLAY MISS (hard error, no live call was made): {e}", file=sys.stderr)
        return 2

    if args.mlflow:
        log_matrix(extras, result)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    if args.write_baseline:
        old = json.loads(args.baseline.read_text()) if args.baseline.exists() else {}
        keep = {k: old[k] for k in ("batchwatch",) if k in old}    # scripts/bw_gate.py owns that part
        args.baseline.write_text(json.dumps({**result, **keep}, indent=1) + "\n")
        print(f"Wrote the new baseline {args.baseline}")
    baseline = json.loads(args.baseline.read_text()) if args.baseline.exists() else None
    fails = gate(result, baseline)
    md = markdown(result, baseline, floor, fails)
    args.markdown.write_text(md)
    print(md)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
