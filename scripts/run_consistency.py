"""Consistency: ask Stage 2 again, cache bypassed, and compare with the cached answers.

    python -m scripts.run_consistency --plan          # no calls: calls needed and estimated ₹
    python -m scripts.run_consistency                 # live: one fresh call per validation form

Same model, same prompt, temperature 0, same 40 validation forms (train forms 61-100). Run 1 is
the cached answer every eval uses; run 2 is a fresh call, written to a NEW cache folder
(data/cache/consistency/<run id>/) so the evals' cache is never overwritten. Reports the share
of fields with the same value in both runs and the accuracy difference. Refuses to start, and
stops part-way, if the cost would pass --max-inr (default ₹30).

temperature 0 is not a promise of identical output: providers batch requests, and floating-point
order on the GPU can change a token. This measures how often it happens on this task.
"""
from __future__ import annotations

import argparse
import csv
import os
import statistics
import uuid
from pathlib import Path

import psycopg

from app.cascade import registry
from app.cascade.cascade import add_vision
from app.cascade.config import load_config
from app.cascade.normalize import values_match
from app.cascade.ocr_stage import OcrStage
from app.cascade.vision_stage import ResponseCache, VisionStage, load_vision_config
from scripts.run_cascade_eval import STOP_ERRORS, load_docs, load_dotenv, ocr_all
from scripts.run_ocr_eval import DEFAULT_URL, REPORTS

MODEL = "meta/muse-ember-1.1"
THRESHOLD = 0.85            # best validation threshold (no threshold meets the floor; docs/DESIGN.md)


def compare(pairs: list[dict], t2: float) -> dict:
    """pairs: one per field with value1/value2, cal1/cal2 (calibrated confidence), gold, error1/error2."""
    both = [p for p in pairs if not p["error1"] and not p["error2"]]
    exact = sum(p["value1"] == p["value2"] for p in both)
    same = sum(values_match(p["value1"], p["value2"]) or (p["value1"] in (None, "") and p["value2"] in (None, ""))
               for p in both)

    def acc(k: str) -> float | None:
        ok = [values_match(p[f"value{k}"], p["gold"]) for p in pairs if not p[f"error{k}"]]
        return sum(ok) / len(ok) if ok else None

    def accepted(k: str) -> tuple[int, float | None]:
        a = [p for p in pairs if not p[f"error{k}"] and p[f"value{k}"] not in (None, "") and p[f"cal{k}"] >= t2]
        return len(a), (sum(values_match(p[f"value{k}"], p["gold"]) for p in a) / len(a) if a else None)

    n1, a1 = accepted("1")
    n2, a2 = accepted("2")
    r1, r2 = acc("1"), acc("2")
    flips = sum((p["cal1"] >= t2) != (p["cal2"] >= t2) for p in both)
    return {
        "fields": len(pairs), "compared": len(both),
        "consistency": same / len(both) if both else None,          # same value after normalisation
        "pct_identical_exact": exact / len(both) if both else None,  # same characters
        "pct_same_raw_confidence": (sum(p["raw1"] == p["raw2"] for p in both) / len(both)) if both else None,
        "routing_flips": flips,                                      # accepted in one run, to a person in the other
        "raw_accuracy_run1": r1, "raw_accuracy_run2": r2,
        "raw_accuracy_diff": None if r1 is None or r2 is None else r2 - r1,
        "accepted_run1": n1, "accepted_run2": n2,
        "accepted_accuracy_run1": a1, "accepted_accuracy_run2": a2,
        "accepted_accuracy_diff": None if a1 is None or a2 is None else a2 - a1,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--plan", action="store_true", help="no calls: show calls needed and the ₹ estimate")
    ap.add_argument("--max-inr", type=float, default=30.0, help="refuse / stop above this notional cost")
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()

    load_dotenv()
    cfg, vcfg = load_config(), load_vision_config()
    spec = vcfg.model(MODEL)
    ocr_cal, ocr_v = registry.load_champion(registry.OCR)
    vis_cal, vis_v = registry.load_champion(registry.vision_name(MODEL))
    with psycopg.connect(os.getenv("DATABASE_URL", DEFAULT_URL)) as conn:
        docs = load_docs(conn, "train", vcfg.calibration_forms + vcfg.validation_forms)[vcfg.calibration_forms:]
    ocr_all(docs, OcrStage(calibrator=ocr_cal), cfg.blur_threshold)

    cached = VisionStage(spec, vcfg, calibrator=vis_cal)       # run 1: the answers every eval uses
    runs1 = [add_vision(d.run, cached, cfg.threshold) for d in docs]
    if cached.stats.calls:
        raise SystemExit("run 1 needed a live call: the validation cache is incomplete; run the cascade eval first")
    # Estimate from run 1's real token usage at today's list price (cascade.yaml).
    estimate = sum(v.raw["notional_cost_inr"] for r in runs1 for v in r.vision.values() if v.raw)
    n_calls = sum(1 for d in docs if d.run.unresolved(cfg.threshold))
    print(f"Plan: {n_calls} fresh calls to {MODEL} (one per validation form, cache bypassed, temperature 0).")
    print(f"Estimated cost ₹{estimate:.2f} (run 1's token usage x list price ${spec.usd_per_1m_in}/1M in, "
          f"${spec.usd_per_1m_out}/1M out, ₹{vcfg.usd_inr}/USD). Limit ₹{args.max_inr:.2f}.")
    if args.plan:
        return
    if estimate > args.max_inr:
        raise SystemExit(f"Estimate ₹{estimate:.2f} is above the limit ₹{args.max_inr:.2f}: not running.")
    if not spec.has_key():
        raise SystemExit(f"{spec.key_env} is not set (.env): cannot run live.")

    run_id = uuid.uuid4().hex[:12]
    folder = Path(vcfg.cache_dir) / "consistency" / run_id           # git-ignored, separate from the eval cache
    fresh = VisionStage(spec, vcfg, calibrator=vis_cal, cache=ResponseCache(folder))
    runs2, per_form_s, spent = [], [], 0.0
    for i, d in enumerate(docs, 1):
        before = len(fresh.stats.call_seconds)
        r = add_vision(d.run, fresh, cfg.threshold)
        runs2.append(r)
        per_form_s.append(sum(fresh.stats.call_seconds[before:]))
        spent += sum(v.raw.get("notional_cost_inr", 0.0) for v in r.vision.values() if v.raw)
        if fresh.stats.last_error in STOP_ERRORS:
            raise SystemExit(f"Stopped at form {i}: {fresh.stats.last_error}. Fresh answers so far are in {folder}.")
        if spent > args.max_inr:
            raise SystemExit(f"Stopped at form {i}: spent ₹{spent:.2f} > limit. Answers so far are in {folder}.")
        if i % 10 == 0:
            print(f"  {i}/{len(docs)} forms, ₹{spent:.2f} so far")

    pairs = []
    for d, r1, r2 in zip(docs, runs1, runs2, strict=True):
        for name in r1.vision:
            a, b = r1.vision[name], r2.vision.get(name)
            pairs.append({"form": Path(d.path).stem, "field": name, "gold": d.gold[name],
                          "value1": a.value, "value2": b.value if b else None,
                          "raw1": (a.raw or {}).get("raw_confidence"), "raw2": ((b.raw or {}) if b else {}).get("raw_confidence"),
                          "cal1": a.confidence, "cal2": b.confidence if b else 0.0,
                          "error1": a.error, "error2": b.error if b else "missing"})
    res = compare(pairs, THRESHOLD)
    res.update(forms=len(docs), live_calls=fresh.stats.calls, retries=fresh.stats.retries, inr_spent=spent,
               stage2_median_latency_s=statistics.median(per_form_s) if per_form_s else None,
               stage2_p90_latency_s=sorted(per_form_s)[int(0.9 * (len(per_form_s) - 1))] if per_form_s else None)

    REPORTS.mkdir(exist_ok=True)
    csv_path, md_path = REPORTS / "consistency.csv", REPORTS / "consistency.md"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pairs[0]) + ["same"])
        w.writeheader()
        for p in pairs:
            w.writerow({**p, "same": values_match(p["value1"], p["value2"])})

    def pct(v):
        return "-" if v is None else f"{100 * v:.1f}%"
    md = "\n".join([
        f"# Stage 2 consistency ({MODEL}, temperature 0)", "",
        f"{len(docs)} validation forms, {res['compared']} fields answered in both runs. Run 1: cached answers "
        f"(the ones every eval uses). Run 2: fresh calls, cache bypassed, run {run_id}.", "",
        "| Measure | Value |", "|---|---|",
        f"| Same value after normalisation | {pct(res['consistency'])} |",
        f"| Same characters | {pct(res['pct_identical_exact'])} |",
        f"| Same raw confidence | {pct(res['pct_same_raw_confidence'])} |",
        f"| Fields that switch between machine-accepted and person (threshold {THRESHOLD}) | {res['routing_flips']} |",
        f"| Raw Stage 2 accuracy, run 1 / run 2 | {res['raw_accuracy_run1']:.3f} / {res['raw_accuracy_run2']:.3f} "
        f"({res['raw_accuracy_diff']:+.3f}) |",
        f"| Accepted-field accuracy at {THRESHOLD}, run 1 / run 2 | "
        f"{res['accepted_accuracy_run1']:.3f} ({res['accepted_run1']}) / {res['accepted_accuracy_run2']:.3f} "
        f"({res['accepted_run2']}) ({res['accepted_accuracy_diff']:+.3f}) |",
        f"| Live calls / retries | {res['live_calls']} / {res['retries']} |",
        f"| Cost (notional, list price) | ₹{spent:.2f} |",
        f"| Stage 2 latency per form, median / p90 | {res['stage2_median_latency_s']:.1f} s / "
        f"{res['stage2_p90_latency_s']:.1f} s |", "",
        "Accuracy uses the official FUNSD gold. Per-field detail: `reports/consistency.csv`.", ""])
    md_path.write_text(md)
    print("\n" + md)

    from app.cascade.tracking import Tracker, common_params
    tracker = Tracker("run_consistency", enabled=not args.no_mlflow)
    cal = {"ocr": ocr_v, "vision": vis_v}
    with tracker.parent(f"consistency-{run_id}", {**common_params("validation", MODEL, THRESHOLD, cal), "run_id": run_id}):
        with tracker.child("stage2-vision", {**common_params("validation", MODEL, THRESHOLD, cal), "temperature": 0,
                                             "cache": "bypassed (fresh folder)"},
                           matrix_row="consistency", run_name="stage2-consistency:validation"):
            tracker.metrics(res)
            tracker.artifacts(csv_path, md_path)


if __name__ == "__main__":
    main()
