"""Full cascade on FUNSD: Stage 0 -> 1 -> 2 -> human, per vision model, with a threshold sweep.

    python -m scripts.run_cascade_eval --plan          # no calls: which models can run, calls needed
    python -m scripts.run_cascade_eval                 # every enabled model whose API key is in .env
    python -m scripts.run_cascade_eval --models openai/gpt-4o-mini

Per model: calibrate its confidence on the first N FUNSD train forms, pick the Stage 2 threshold
on the next M train forms (validation: the cheapest one whose machine-accepted accuracy is at or
above the floor), then report the 50 test forms at that fixed threshold. Test numbers never choose
the threshold or the model: among models with a validation threshold, the lowest validation cost per
correct document wins.
Responses are cached in data/cache/: a stopped run resumes for free where it left off.
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import statistics
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path

import psycopg

from app.cascade.calibration import Calibrator, expected_calibration_error
from app.cascade.cascade import DocumentRun, add_vision, prepare
from app.cascade.config import load_config
from app.cascade.errata import audited, load_errata
from app.cascade.normalize import values_match
from app.cascade.ocr_stage import OcrStage
from app.cascade.store import save_attempts
from app.cascade.vision_stage import ModelSpec, VisionConfig, VisionStage, load_vision_config
from scripts.load_funsd import fields_from_annotation, read_annotations
from scripts.run_ocr_eval import DEFAULT_URL, REPORTS, ZIP

THRESHOLDS = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.97, 0.99]
STOP_ERRORS = {"rate_limited", "auth_error", "no_api_key"}


def load_dotenv(path: str = ".env") -> None:
    """Put KEY=VALUE lines from .env into the environment (existing variables win). Prints nothing."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        m = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$", line)
        if m and not line.lstrip().startswith("#"):
            os.environ.setdefault(m[1], m[2].strip("'\""))


@dataclass
class Doc:
    id: int
    path: str
    fields: list[dict]
    gold: dict[str, str]
    run: DocumentRun | None = None
    seconds: float = 0.0          # Stage 0 + 1 wall time for this page


def load_docs(conn: psycopg.Connection, split: str, limit: int | None = None) -> list[Doc]:
    ann = read_annotations(ZIP)
    gold: dict[int, dict[str, str]] = defaultdict(dict)
    for doc_id, name, value in conn.execute(
            """SELECT g.document_id, g.field_name, g.expected_value FROM gold_values g
               JOIN documents d ON d.id = g.document_id WHERE d.dataset = 'funsd' AND d.split = %s""", (split,)):
        gold[doc_id][name] = value
    docs = []
    for doc_id, path in conn.execute(
            "SELECT id, image_path FROM documents WHERE dataset = 'funsd' AND split = %s ORDER BY id", (split,)):
        fields = [f for f in fields_from_annotation(ann[(split, Path(path).stem)]) if f["name"] in gold[doc_id]]
        if fields:
            docs.append(Doc(doc_id, path, fields, gold[doc_id]))
        if limit and len(docs) >= limit:
            break
    return docs


def ocr_all(docs: list[Doc], ocr: OcrStage, blur: float) -> None:
    for i, d in enumerate(docs, 1):
        if d.run is None:
            t0 = time.perf_counter()
            d.run = prepare(Path(d.path).read_bytes(), d.fields, ocr, blur)
            d.seconds = time.perf_counter() - t0
        if i % 25 == 0:
            print(f"    stage 0+1: {i}/{len(docs)} pages")


@dataclass
class ModelRun:
    spec: ModelSpec
    calib: list[DocumentRun] = field(default_factory=list)   # calibration then validation forms
    test: list[DocumentRun] = field(default_factory=list)
    stopped: str | None = None
    remaining_calls: int = 0
    calls: int = 0
    cache_hits: int = 0
    calibrator: Calibrator | None = None
    cal_version: int | None = None      # registry version of the champion used
    ece_raw: float | None = None
    ece_cal: float | None = None
    ece_val: float | None = None


def vision_pass(stage: VisionStage, docs: list[Doc], t1: float, out: list[DocumentRun]) -> str | None:
    """Stage 2 on each doc, in order. Stops at the first rate limit / auth problem."""
    for d in docs:
        run = add_vision(d.run, stage, t1)
        errs = {r.error for r in run.vision.values()} & STOP_ERRORS
        if errs:
            return sorted(errs)[0]
        out.append(run)
    return None


def needs_call(stage: VisionStage, docs: list[Doc], t1: float) -> int:
    return sum(1 for d in docs if d.run.readable and d.run.unresolved(t1)
               and not stage.is_cached(d.run.png, d.run.unresolved(t1)))


def calibrate_runs(runs: list[DocumentRun], cal: Calibrator) -> list[DocumentRun]:
    """Apply a calibrator to Stage 2 raw confidences (failed fields stay at 0)."""
    out = []
    for r in runs:
        vision = {k: (v if v.error else replace(v, confidence=min(1.0, max(0.0, cal(v.raw["raw_confidence"])))))
                  for k, v in r.vision.items()}
        out.append(DocumentRun(r.fields, r.readable, r.png, r.ocr, vision, r.template))
    return out


def sweep(runs: list[DocumentRun], golds: list[dict[str, str]], t1: float, vcfg: VisionConfig,
          model_id: str) -> list[dict]:
    """One row per Stage 2 threshold. Costs are notional (list price), whether or not cached."""
    n_docs = len(runs)
    model_inr = sum(v.raw.get("notional_cost_inr", 0.0) for r in runs for v in r.vision.values())
    rows = []
    for t2 in THRESHOLDS:
        accepted = correct = human = 0
        by_stage: dict[str, int] = defaultdict(int)
        correct_docs = 0
        for run, gold in zip(runs, golds):
            doc_ok = True
            for name, expected in gold.items():
                value, stage = run.route(name, t1, t2)
                by_stage[stage] += 1
                if stage == "human":
                    human += 1                 # a person types it in: assumed correct
                    continue
                accepted += 1
                ok = values_match(value, expected)
                correct += ok
                doc_ok = doc_ok and ok
            correct_docs += doc_ok
        fields_total = accepted + human
        human_inr = human * vcfg.human_review_inr_per_field
        total = model_inr + human_inr
        rows.append({
            "model": model_id, "stage2_threshold": t2, "fields": fields_total,
            "accepted_ocr": by_stage["ocr"], "accepted_vision": by_stage["vision"], "human": human,
            "accepted_accuracy": round(correct / accepted, 4) if accepted else None,
            "pct_human": round(human / fields_total, 4) if fields_total else None,
            "model_inr_per_doc": round(model_inr / n_docs, 4),
            "human_inr_per_doc": round(human_inr / n_docs, 4),
            "total_inr_per_doc": round(total / n_docs, 4),
            "correct_docs": correct_docs, "docs": n_docs,
            "inr_per_correct_doc": round(total / correct_docs, 4) if correct_docs else None,
        })
    return rows


AUDITED_KEYS = ("accepted_accuracy", "correct_docs", "inr_per_correct_doc")


def add_audited(rows: list[dict], audited_rows: list[dict]) -> list[dict]:
    """Put the audited-gold numbers next to the official ones (same thresholds, same order).
    Thresholds and the model are still chosen on the official numbers only."""
    for r, a in zip(rows, audited_rows, strict=True):
        r.update({f"audited_{k}": a[k] for k in AUDITED_KEYS})
    return rows


def choose_threshold(rows: list[dict], floor: float) -> dict | None:
    """Cheapest threshold whose accepted-field accuracy meets the floor (ties: lower threshold)."""
    ok = [r for r in rows if r["accepted_accuracy"] is not None and r["accepted_accuracy"] >= floor]
    return min(ok, key=lambda r: (r["total_inr_per_doc"], r["stage2_threshold"])) if ok else None


def pick_on_validation(val_rows: list[dict], test_rows: list[dict],
                       floor: float) -> tuple[dict | None, dict | None]:
    """Threshold from validation only; also return the test row at that threshold."""
    val = choose_threshold(val_rows, floor)
    if val is None:
        return None, None
    return val, next(r for r in test_rows if r["stage2_threshold"] == val["stage2_threshold"])


def choose_model(chosen: dict[str, dict | None]) -> str | None:
    """Lowest cost per correct document; models without a row (no validation threshold) are dropped."""
    ok = {m: r for m, r in chosen.items() if r and r["inr_per_correct_doc"] is not None}
    return min(ok, key=lambda m: ok[m]["inr_per_correct_doc"]) if ok else None


def pick_models(rows_by_model: dict[str, tuple[list[dict], list[dict]]],
                floor: float) -> tuple[dict[str, tuple[dict | None, dict | None]], str | None]:
    """{model: (val_rows, test_rows)} -> ({model: (val_row, test_row)}, winner). Validation decides both."""
    picks = {m: pick_on_validation(val, test, floor) for m, (val, test) in rows_by_model.items()}
    return picks, choose_model({m: val for m, (val, _) in picks.items()})


def plot(rows: list[dict], chosen: dict[str, dict | None], floor: float, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    by_model: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if r.get("split", "test") == "test" and r["accepted_accuracy"] is not None and r["inr_per_correct_doc"] is not None:
            by_model[r["model"]].append(r)
    for model, rs in by_model.items():
        line, = ax.plot([r["inr_per_correct_doc"] for r in rs], [r["accepted_accuracy"] for r in rs],
                        marker="o", markersize=4, label=model)
        if (c := chosen.get(model)) and any(c is r for r in rs):     # rs: only plottable rows
            ax.plot(c["inr_per_correct_doc"], c["accepted_accuracy"], marker="*", markersize=14,
                    color=line.get_color(), markeredgecolor="black")
    ax.axhline(floor, color="grey", linestyle="--", linewidth=1, label=f"accuracy floor {floor}")
    ax.set_xlabel("₹ per correctly extracted document (model + human, notional)")
    ax.set_ylabel("test accuracy of machine-accepted fields")
    ax.set_title("FUNSD test: cost vs accuracy per Stage 2 threshold (★ = chosen on validation)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def champion_vision_calibrator(model_id: str, fitted: Calibrator, n_fields: int, offline: bool) -> tuple[Calibrator, int | None]:
    """Register `fitted` as a new version only if it differs from the champion, then use the champion.
    Offline (--no-mlflow): use the fitted calibrator, no version."""
    import numpy as np

    from app.cascade import registry
    if offline:
        return fitted, None
    name = registry.vision_name(model_id)
    grid = np.linspace(0, 1, 201)
    try:
        champ, version = registry.load_champion(name)
        same = bool(np.allclose(champ.many(list(grid)), fitted.many(list(grid)), atol=1e-9))
    except LookupError:
        same = False
    if not same:
        from app.cascade.tracking import Tracker, common_params
        tracker = Tracker("run_cascade_eval")
        with tracker.parent(f"vision-calibration-fit-{model_id}", common_params("train (calibration forms)", model_id)):
            with tracker.child("stage2-vision-calibration", common_params("train (calibration forms)", model_id)):
                tracker.metrics({"fields": n_fields})
                version = registry.register(fitted, name, f"Isotonic, fitted on {n_fields} Stage 2 answers")
        print(f"  registered {name} v{version} (champion)")
    champ, version = registry.load_champion(name)       # the cascade always runs on the champion
    return champ, version


def best_on_validation(val_rows: list[dict], test_rows: list[dict]) -> tuple[dict, dict]:
    """When no threshold meets the floor: the most accurate validation threshold (cheapest on ties)."""
    ok = [(v, t) for v, t in zip(val_rows, test_rows) if v["accepted_accuracy"] is not None]
    return max(ok, key=lambda vt: (vt[0]["accepted_accuracy"], -(vt[0]["inr_per_correct_doc"] or 1e9)))


def matrix_metrics(row: dict, ece: float | None, latency: float | None) -> dict:
    """A sweep row in the eval-matrix metric names (app/cascade/tracking.MATRIX_METRICS)."""
    return {"official_accuracy": row["accepted_accuracy"], "audited_accuracy": row.get("audited_accepted_accuracy"),
            "pct_auto_accepted": None if row["pct_human"] is None else 1 - row["pct_human"],
            "inr_per_doc": row["total_inr_per_doc"], "inr_per_correct_doc": row["inr_per_correct_doc"],
            "ece": ece, "ocr_median_latency_s": latency, "pct_human": row["pct_human"],
            "correct_docs": row["correct_docs"], "docs": row["docs"], "stage2_threshold": row["stage2_threshold"],
            "audited_inr_per_correct_doc": row.get("audited_inr_per_correct_doc")}


def log_cascade_runs(offline, run_id, finished, by_model, picks, winner, cfg, vcfg, n_cal, n_val, ocr_version,
                     docs_by_split, artifacts) -> None:
    """Parent run + one child per (model, threshold, split), the full cascade row and the all-human row."""
    from app.cascade.tracking import Tracker, common_params
    tracker = Tracker("run_cascade_eval", enabled=not offline)
    if not tracker.enabled:
        return
    calib = {"ocr": ocr_version}
    with tracker.parent(f"cascade-eval-{run_id}", {**common_params("validation+test", ",".join(finished), calibration=calib),
                                                   "calibration_forms": n_cal, "validation_forms": n_val,
                                                   "run_id": run_id, "winner": winner or "none"}):
        for split, docs in docs_by_split.items():
            latency = statistics.median(d.seconds for d in docs)
            fields = sum(len(d.gold) for d in docs)
            human_total = fields * vcfg.human_review_inr_per_field
            with tracker.child("human", {**common_params(split, "human"), "human_review_inr_per_field":
                                         vcfg.human_review_inr_per_field}, matrix_row="All-human baseline",
                               run_name=f"human:{split}"):
                # A person types every field: accuracy is assumed, not measured, so it is not logged.
                tracker.metrics({"pct_auto_accepted": 0.0, "inr_per_doc": human_total / len(docs),
                                 "inr_per_correct_doc": human_total / len(docs), "fields": fields, "docs": len(docs)})
        for model_id, mr in finished.items():
            cal = {**calib, "vision": mr.cal_version}
            val_rows, test_rows = by_model[model_id]
            for split, rows, ece in (("validation", val_rows, mr.ece_val), ("test", test_rows, mr.ece_cal)):
                latency = statistics.median(d.seconds for d in docs_by_split[split])
                for r in rows:
                    t2 = r["stage2_threshold"]
                    with tracker.child("stage2-vision", {**common_params(split, model_id, t2, cal),
                                                         "chosen": bool(r.get("chosen"))},
                                       matrix_row=f"{model_id} @ {t2:.2f}", run_name=f"stage2:{model_id}@{t2:.2f}:{split}"):
                        tracker.metrics(matrix_metrics(r, ece, latency))
            vrow, trow = picks[model_id] if picks[model_id][0] else best_on_validation(val_rows, test_rows)
            how = "chosen (meets the floor)" if picks[model_id][0] else "best on validation (floor not met)"
            for split, r, ece in (("validation", vrow, mr.ece_val), ("test", trow, mr.ece_cal)):
                latency = statistics.median(d.seconds for d in docs_by_split[split])
                with tracker.child("cascade", {**common_params(split, model_id, r["stage2_threshold"], cal),
                                               "threshold_choice": how},
                                   matrix_row="Full cascade", run_name=f"cascade:{model_id}:{split}"):
                    tracker.metrics(matrix_metrics(r, ece, latency))
                    tracker.metrics({"calls_made": mr.calls, "cache_hits": mr.cache_hits, "ece_raw": mr.ece_raw})
        tracker.artifacts(*artifacts)
    print("Logged to MLflow (experiment formlens-cascade, parent + child runs).")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", help="model ids from cascade.yaml (default: enabled with a key)")
    ap.add_argument("--plan", action="store_true", help="no calls: show runnable models and calls needed")
    ap.add_argument("--calibration-forms", type=int, default=None)
    ap.add_argument("--validation-forms", type=int, default=None)
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--no-db-write", action="store_true")
    args = ap.parse_args()

    load_dotenv()
    cfg, vcfg = load_config(), load_vision_config()
    t1 = cfg.threshold
    n_cal = vcfg.calibration_forms if args.calibration_forms is None else args.calibration_forms
    n_val = vcfg.validation_forms if args.validation_forms is None else args.validation_forms
    if n_cal < 1 or n_val < 1:
        ap.error("--calibration-forms and --validation-forms must be at least 1")
    specs = [vcfg.model(m) for m in args.models] if args.models else [m for m in vcfg.models if m.enabled]

    print("Models:")
    for m in vcfg.models:
        state = ("disabled" if not m.enabled else "ready" if m.has_key() else f"needs {m.key_env} in .env")
        print(f"  {m.id:28} {state}")
    runnable = [m for m in specs if m.enabled and m.has_key()]

    from app.cascade import registry
    ocr_cal, ocr_version = registry.load_champion(registry.OCR)       # models:/formlens-ocr-calibration@champion
    print(f"\nOCR calibration: {registry.OCR} v{ocr_version} (alias {registry.ALIAS})")
    ocr = OcrStage(calibrator=ocr_cal)
    with psycopg.connect(os.getenv("DATABASE_URL", DEFAULT_URL)) as conn:
        calib_docs, test_docs = load_docs(conn, "train", n_cal + n_val), load_docs(conn, "test")
    if len(calib_docs) <= n_cal:
        ap.error(f"only {len(calib_docs)} train forms: none left for validation after {n_cal} calibration forms")
    print(f"\nStage 0+1 (Tesseract) on {len(calib_docs)} train + {len(test_docs)} test forms, "
          f"OCR threshold {t1} ...")
    ocr_all(calib_docs + test_docs, ocr, cfg.blur_threshold)
    stage2_fields = sum(len(d.run.unresolved(t1)) for d in test_docs)
    print(f"  test: {stage2_fields} of {sum(len(d.gold) for d in test_docs)} fields go to Stage 2")

    if args.plan or not runnable:
        print("\nCalls still needed per model (one per form; cached forms are free):")
        for m in specs:
            st = VisionStage(m, vcfg)
            print(f"  {m.id:28} calibration+validation {needs_call(st, calib_docs, t1):3d} + test "
                  f"{needs_call(st, test_docs, t1):3d}")
        if not runnable:
            print("\nNo model can run: add an API key to .env (see the list above), then rerun.")
        return

    run_id = uuid.uuid4().hex[:12]
    results: dict[str, ModelRun] = {}
    for spec in runnable:
        print(f"\n== {spec.id}")
        stage = VisionStage(spec, vcfg)
        mr = ModelRun(spec)
        results[spec.id] = mr
        mr.stopped = vision_pass(stage, calib_docs, t1, mr.calib)
        if not mr.stopped:
            fit_runs = mr.calib[:n_cal]                 # the rest are validation forms
            raw = [v.raw["raw_confidence"] for r in fit_runs for v in r.vision.values() if not v.error]
            gold = [values_match(v.value, d.gold[k]) for r, d in zip(fit_runs, calib_docs)
                    for k, v in r.vision.items() if not v.error]
            if len(raw) < 2:            # nothing to fit on, e.g. every request was rejected
                mr.stopped = "no_usable_answers"
        if not mr.stopped:
            fitted = Calibrator.fit(raw, gold)
            fitted.save(Path("models") / f"vision_calibration_{spec.id.replace('/', '__')}.pkl")
            mr.calibrator, mr.cal_version = champion_vision_calibrator(spec.id, fitted, len(raw), args.no_mlflow)
            print(f"  calibrated on {len(raw)} train fields (raw accuracy {sum(gold) / max(1, len(gold)):.3f}); "
                  f"using {registry.vision_name(spec.id)} v{mr.cal_version}")
            mr.stopped = vision_pass(stage, test_docs, t1, mr.test)
        mr.calls, mr.cache_hits = stage.stats.calls, stage.stats.cache_hits
        if mr.stopped:
            done = len(mr.calib) + len(mr.test)
            mr.remaining_calls = needs_call(stage, calib_docs + test_docs, t1)
            print(f"  STOPPED ({mr.stopped}: {stage.stats.last_error}). Done {done} forms; "
                  f"{mr.remaining_calls} calls still needed. Everything finished is cached: rerun to resume.")
        else:
            print(f"  calls made {mr.calls}, cache hits {mr.cache_hits}")
        if stage.stats.errors:
            print(f"  failed requests (fields went to a person): {stage.stats.errors}; "
                  f"last: {stage.stats.last_error}")

    finished = {m: r for m, r in results.items() if not r.stopped}
    by_model: dict[str, tuple[list[dict], list[dict]]] = {}
    golds = [d.gold for d in test_docs]
    val_golds = [d.gold for d in calib_docs[n_cal:]]
    errata = load_errata()
    a_golds = [audited(d.gold, Path(d.path).stem, errata) for d in test_docs]
    a_val_golds = [audited(d.gold, Path(d.path).stem, errata) for d in calib_docs[n_cal:]]
    for model_id, mr in finished.items():
        cal_runs = calibrate_runs(mr.test, mr.calibrator)
        raw = [v.raw["raw_confidence"] for r in mr.test for v in r.vision.values() if not v.error]
        calc = [v.confidence for r in cal_runs for v in r.vision.values() if not v.error]
        ok = [values_match(v.value, d.gold[k]) for r, d in zip(mr.test, test_docs)
              for k, v in r.vision.items() if not v.error]
        mr.ece_raw, mr.ece_cal = expected_calibration_error(raw, ok), expected_calibration_error(calc, ok)
        val_runs = calibrate_runs(mr.calib[n_cal:], mr.calibrator)
        val_ok = [values_match(v.value, d.gold[k]) for r, d in zip(val_runs, calib_docs[n_cal:])
                  for k, v in r.vision.items() if not v.error]
        mr.ece_val = expected_calibration_error([v.confidence for r in val_runs for v in r.vision.values()
                                                 if not v.error], val_ok)
        val_rows = add_audited(sweep(val_runs, val_golds, t1, vcfg, model_id),
                               sweep(val_runs, a_val_golds, t1, vcfg, model_id))
        by_model[model_id] = val_rows, add_audited(sweep(cal_runs, golds, t1, vcfg, model_id),
                                                   sweep(cal_runs, a_golds, t1, vcfg, model_id))
        mr.test = cal_runs

    picks, winner = pick_models(by_model, cfg.accuracy_floor_f1)
    validated = {m: val for m, (val, _) in picks.items()}     # validation row that chose the threshold
    chosen = {m: test for m, (_, test) in picks.items()}      # test row at that threshold
    all_rows: list[dict] = []
    for model_id, mr in finished.items():
        for split, split_rows in zip(("validation", "test"), by_model[model_id]):
            for r in split_rows:
                r.update(split=split, calls_made=mr.calls, cache_hits=mr.cache_hits,
                         meets_floor=(r["accepted_accuracy"] is not None
                                      and r["accepted_accuracy"] >= cfg.accuracy_floor_f1),
                         chosen=any(r is p for p in picks[model_id]))
            all_rows += split_rows

    if not finished:
        print("\nNo model finished, so there is nothing to compare yet. Rerun after the limit resets.")
        return

    print(f"\nPer threshold, official FUNSD gold (audited gold in brackets; {len(errata)} errata, "
          "checked only where the model disagreed, so audited is biased upward):")
    for model_id in finished:
        print(f"  {model_id}\n  {'thr':>5}  {'val acc':>15} {'val ₹/correct':>15}  {'test acc':>15} {'test ₹/correct':>15}")
        for v, t in zip(*by_model[model_id], strict=True):
            def two(r, k, p):
                a, b = r[k], r[f"audited_{k}"]
                return f"{'-' if a is None else f'{a:.{p}f}'} ({'-' if b is None else f'{b:.{p}f}'})"
            print(f"  {v['stage2_threshold']:5.2f}  {two(v, 'accepted_accuracy', 3):>15} {two(v, 'inr_per_correct_doc', 2):>15}"
                  f"  {two(t, 'accepted_accuracy', 3):>15} {two(t, 'inr_per_correct_doc', 2):>15}")

    print(f"\nThreshold picked on validation, numbers below are test.\n"
          f"{'model':26} {'thr':>5} {'val acc':>7} {'acc':>6} {'%human':>7} {'₹/doc':>7} {'₹/correct':>9} "
          f"{'calls':>5} {'cached':>6}  ECE raw->cal")
    for model_id, mr in finished.items():
        c, v = chosen[model_id], validated[model_id]
        if c:
            acc = "-" if c["accepted_accuracy"] is None else f"{c['accepted_accuracy']:.3f}"
            per_ok = "-" if c["inr_per_correct_doc"] is None else f"{c['inr_per_correct_doc']:.2f}"
            flag = ("  TEST BELOW FLOOR" if c["accepted_accuracy"] is not None and not c["meets_floor"] else "")
            print(f"{model_id:26} {c['stage2_threshold']:5.2f} {v['accepted_accuracy']:7.3f} {acc:>6} "
                  f"{100 * c['pct_human']:6.1f}% {c['total_inr_per_doc']:7.2f} {per_ok:>9} "
                  f"{mr.calls:5d} {mr.cache_hits:6d}  {mr.ece_raw:.3f}->{mr.ece_cal:.3f}{flag}")
        else:
            print(f"{model_id:26}  no validation threshold reaches the {cfg.accuracy_floor_f1} floor  "
                  f"(calls {mr.calls}, cached {mr.cache_hits})")
    print(f"\nChosen: {winner} at Stage 2 threshold {chosen[winner]['stage2_threshold']}" if winner
          else "\nChosen: none: no model reaches the floor on validation with a correct validation document.")

    REPORTS.mkdir(exist_ok=True)
    csv_path, png_path = REPORTS / "cascade_results.csv", REPORTS / "cost_vs_accuracy.png"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        w.writeheader()
        w.writerows(all_rows)
    plot(all_rows, chosen, cfg.accuracy_floor_f1, png_path)
    print(f"Saved {csv_path} and {png_path}")

    if not args.no_db_write:
        with psycopg.connect(os.getenv("DATABASE_URL", DEFAULT_URL)) as conn:
            n = 0
            for d in test_docs:
                if d.run.readable:
                    n += save_attempts(conn, d.id, list(d.run.ocr.values()), t1, {"run_id": run_id, "eval": "cascade"})
            for model_id, mr in finished.items():
                t2 = chosen[model_id]["stage2_threshold"] if chosen[model_id] else cfg.threshold
                for d, run in zip(test_docs, mr.test):
                    n += save_attempts(conn, d.id, list(run.vision.values()), t2,
                                       {"run_id": run_id, "eval": "cascade", "stage2_threshold": t2})
            conn.commit()
        print(f"Wrote {n} rows to extraction_attempts (run_id {run_id}).")

    log_cascade_runs(args.no_mlflow, run_id, finished, by_model, picks, winner, cfg, vcfg, n_cal, n_val,
                     ocr_version, {"validation": calib_docs[n_cal:], "test": test_docs}, (csv_path, png_path))

    stopped = {m: r for m, r in results.items() if r.stopped}
    if stopped:
        print("\nNot finished (rerun tomorrow to resume from the cache):")
        for m, r in stopped.items():
            print(f"  {m}: {r.remaining_calls} calls still needed ({r.stopped})")


if __name__ == "__main__":
    main()
