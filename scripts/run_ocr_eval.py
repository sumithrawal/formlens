"""Run Stage 0 + Stage 1 on the FUNSD test split, store every attempt, report thresholds.

    python -m scripts.fit_ocr_calibration      # first: learn models/ocr_calibration.pkl from train
    python -m scripts.run_ocr_eval             # then: evaluate on test (never used for fitting)

Writes extraction_attempts rows (accepted = calibrated confidence >= cascade.yaml threshold),
prints the threshold table, saves reports/ocr_threshold_curve.png and logs to MLflow.
"""
from __future__ import annotations

import argparse
import csv
import os
import statistics
import time
import uuid
from collections import defaultdict
from pathlib import Path

import psycopg

from app.cascade.calibration import expected_calibration_error, format_table, reliability_table
from app.cascade.config import load_config
from app.cascade.normalize import values_match
from app.cascade.ocr_stage import OcrStage
from app.cascade.preprocess import map_box, preprocess
from app.cascade.store import save_attempts
from app.cascade.types import FieldResult
from scripts.load_funsd import fields_from_annotation, read_annotations

DEFAULT_URL = "postgresql://formlens:formlens@localhost:5432/formlens"
ZIP = Path("data/funsd/dataset.zip")
CALIBRATION = Path("models/ocr_calibration.pkl")
REPORTS = Path("reports")
THRESHOLDS = [round(0.50 + 0.05 * i, 2) for i in range(10)]   # 0.50 ... 0.95


def ocr_split(conn: psycopg.Connection, split: str, stage: OcrStage, blur_threshold: float,
              doc_ids: set[int] | None = None) -> list[dict]:
    """Stage 0 + 1 on every FUNSD document of a split (or only doc_ids). One record per field,
    with the form's stem and the seconds Stage 0 + 1 took for its whole document."""
    ann = read_annotations(ZIP)
    gold: dict[int, dict[str, str]] = defaultdict(dict)
    for doc_id, name, value in conn.execute(
        """SELECT g.document_id, g.field_name, g.expected_value FROM gold_values g
           JOIN documents d ON d.id = g.document_id WHERE d.dataset = 'funsd' AND d.split = %s""",
        (split,),
    ):
        gold[doc_id][name] = value
    docs = conn.execute(
        "SELECT id, image_path FROM documents WHERE dataset = 'funsd' AND split = %s ORDER BY id", (split,)
    ).fetchall()

    records = []
    for i, (doc_id, path) in enumerate(docs, 1):
        fields = [f for f in fields_from_annotation(ann[(split, Path(path).stem)]) if f["name"] in gold[doc_id]]
        if not fields or (doc_ids is not None and doc_id not in doc_ids):
            continue
        t0 = time.perf_counter()
        pre = preprocess(Path(path).read_bytes(), blur_threshold)
        if pre.readable:
            moved = [{**f, "label_box": map_box(f["label_box"], pre.matrix)} for f in fields]
            results = stage.run(pre.png, moved)
        else:   # unreadable: no OCR; every field goes on, with the reason recorded
            results = [FieldResult(f["name"], None, 0.0, 0.0, stage.name, stage.model, error="unreadable",
                                   raw={"raw_confidence": 0.0, "blur_score": round(pre.blur_score, 1)})
                       for f in fields]
        seconds = time.perf_counter() - t0
        for r in results:
            records.append({"document_id": doc_id, "form": Path(path).stem, "seconds": seconds, "result": r,
                            "gold": gold[doc_id][r.field],
                            "raw": (r.raw or {}).get("raw_confidence", 0.0),
                            "correct": values_match(r.value, gold[doc_id][r.field])})
        if i % 25 == 0:
            print(f"  {split}: {i}/{len(docs)} pages")
    return records


def threshold_table(records: list[dict]) -> list[dict]:
    n = len(records)
    rows = []
    for t in THRESHOLDS:
        acc = [r for r in records if r["result"].is_resolved(t)]
        good = sum(r["correct"] for r in acc)
        rows.append({"threshold": t, "accepted": len(acc), "pct_accepted": len(acc) / n if n else 0.0,
                     "accuracy": good / len(acc) if acc else None, "left_for_stage2": n - len(acc)})
    return rows


def print_threshold_table(rows: list[dict], n: int) -> None:
    print(f"\n  threshold  accepted  % accepted  accuracy of accepted  left for stage 2   (of {n} fields)")
    for r in rows:
        acc = f"{r['accuracy']:.3f}" if r["accuracy"] is not None else "  -  "
        print(f"     {r['threshold']:.2f}    {r['accepted']:5d}     {100 * r['pct_accepted']:5.1f}%"
              f"          {acc}              {r['left_for_stage2']:5d}")


def plot_curve(rows: list[dict], floor: float, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = [r["threshold"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(t, [r["pct_accepted"] for r in rows], marker="o", label="share of fields accepted by OCR")
    ax.plot(t, [r["accuracy"] if r["accuracy"] is not None else float("nan") for r in rows],
            marker="s", label="accuracy of accepted fields")
    ax.axhline(floor, color="grey", linestyle="--", linewidth=1, label=f"accuracy floor {floor}")
    ax.set_xlabel("calibrated confidence threshold")
    ax.set_ylim(0, 1.02)
    ax.set_title("Stage 1 (Tesseract) on FUNSD test")
    ax.grid(alpha=0.3)
    ax.legend(loc="center right", fontsize=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def ocr_row(records: list[dict], t: float, human_inr: float) -> dict:
    """OCR only (anything not accepted goes to a person): the eval-matrix numbers for one split."""
    from app.cascade.errata import load_errata
    errata = load_errata()
    acc = [r for r in records if r["result"].is_resolved(t)]
    docs: dict[int, list[dict]] = defaultdict(list)
    for r in records:
        docs[r["document_id"]].append(r)
    correct_docs = sum(all(r["correct"] for r in rs if r["result"].is_resolved(t)) for rs in docs.values())
    human = len(records) - len(acc)
    total = human * human_inr
    audited = [values_match(r["result"].value, errata.get((r["form"], r["result"].field), r["gold"])) for r in acc]
    return {
        "fields": len(records), "docs": len(docs), "accepted": len(acc),
        "official_accuracy": sum(r["correct"] for r in acc) / len(acc) if acc else None,
        "audited_accuracy": sum(audited) / len(acc) if acc else None,
        "pct_auto_accepted": len(acc) / len(records) if records else None,
        "inr_per_doc": total / len(docs) if docs else None,
        "inr_per_correct_doc": total / correct_docs if correct_docs else None,
        "ece": expected_calibration_error([r["result"].confidence for r in records], [r["correct"] for r in records]),
        "ece_raw": expected_calibration_error([r["raw"] for r in records], [r["correct"] for r in records]),
        "raw_accuracy": sum(r["correct"] for r in records) / len(records) if records else None,
        "median_latency_s": statistics.median(rs[0]["seconds"] for rs in docs.values()) if docs else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--no-db-write", action="store_true", help="evaluate without storing attempts")
    args = ap.parse_args()

    from app.cascade import registry
    from app.cascade.tracking import Tracker, common_params
    from app.cascade.vision_stage import load_vision_config
    from scripts.run_cascade_eval import load_docs
    cfg, human_inr = load_config(), load_vision_config().human_review_inr_per_field
    calibrator, cal_version = registry.load_champion(registry.OCR)      # models:/formlens-ocr-calibration@champion
    print(f"OCR calibration: {registry.OCR} v{cal_version} (alias {registry.ALIAS})")
    stage = OcrStage(calibrator=calibrator)
    run_id = uuid.uuid4().hex[:12]

    with psycopg.connect(os.getenv("DATABASE_URL", DEFAULT_URL)) as conn:
        records = ocr_split(conn, "test", stage, cfg.blur_threshold)
        vcfg = load_vision_config()
        val_ids = {d.id for d in load_docs(conn, "train", vcfg.calibration_forms + vcfg.validation_forms)
                   [vcfg.calibration_forms:]}
        val_records = ocr_split(conn, "train", stage, cfg.blur_threshold, doc_ids=val_ids)
        if not args.no_db_write:
            by_doc: dict[int, list[FieldResult]] = defaultdict(list)
            for r in records:
                by_doc[r["document_id"]].append(r["result"])
            written = sum(save_attempts(conn, d, rs, cfg.threshold, {"run_id": run_id, "eval": "funsd-test"})
                          for d, rs in by_doc.items())
            conn.commit()
            print(f"\nWrote {written} rows to extraction_attempts (run_id {run_id}).")

    raw = [r["raw"] for r in records]
    cal = [r["result"].confidence for r in records]
    correct = [r["correct"] for r in records]
    ece_raw, ece_cal = expected_calibration_error(raw, correct), expected_calibration_error(cal, correct)
    print("\nReliability on TEST, raw confidence (before calibration):")
    print(format_table(reliability_table(raw, correct)))
    print(f"  ECE {ece_raw:.3f}")
    print("Reliability on TEST, calibrated (fitted on train only):")
    print(format_table(reliability_table(cal, correct)))
    print(f"  ECE {ece_cal:.3f}")

    rows = threshold_table(records)
    print_threshold_table(rows, len(records))
    at_cfg = threshold_table_at(records, cfg.threshold)
    print(f"\nAt the configured threshold {cfg.threshold}: {at_cfg['accepted']} accepted "
          f"({100 * at_cfg['pct_accepted']:.1f}%), accuracy "
          f"{at_cfg['accuracy'] if at_cfg['accuracy'] is None else round(at_cfg['accuracy'], 3)}, "
          f"{at_cfg['left_for_stage2']} left for stage 2. Raw OCR accuracy, all fields: "
          f"{sum(correct) / len(correct):.3f}")

    png, table_csv = REPORTS / "ocr_threshold_curve.png", REPORTS / "ocr_threshold_table.csv"
    plot_curve(rows, cfg.accuracy_floor_f1, png)
    with open(table_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {png} and {table_csv}")

    tracker = Tracker("run_ocr_eval", enabled=not args.no_mlflow)
    calib = {"ocr": cal_version}
    with tracker.parent(f"ocr-eval-{run_id}", {**common_params("validation+test", stage.model, calibration=calib),
                                               "psm": stage.psm, "run_id": run_id}):
        for split, recs in (("validation", val_records), ("test", records)):
            with tracker.child("stage1-ocr", {**common_params(split, stage.model, calibration=calib), "psm": stage.psm},
                               matrix_row="OCR-only", run_name=f"stage1-ocr:{split}"):
                row = ocr_row(recs, cfg.threshold, human_inr)
                tracker.metrics(row)
                print(f"  {split}: OCR-only accepted {row['accepted']}/{row['fields']}, ECE {row['ece']:.3f}, "
                      f"median {row['median_latency_s']:.2f} s/doc")
                if split == "test":
                    for r in rows:   # the curve, one step per threshold (step = threshold x 100)
                        step = int(round(r["threshold"] * 100))
                        tracker.mlflow.log_metric("curve_pct_accepted", r["pct_accepted"], step=step)
                        if r["accuracy"] is not None:
                            tracker.mlflow.log_metric("curve_accuracy", r["accuracy"], step=step)
        tracker.artifacts(png, table_csv)
    if tracker.enabled:
        print("Logged to MLflow (experiment formlens-cascade, parent + child runs).")


def threshold_table_at(records: list[dict], t: float) -> dict:
    acc = [r for r in records if r["result"].is_resolved(t)]
    return {"accepted": len(acc), "pct_accepted": len(acc) / len(records) if records else 0.0,
            "accuracy": sum(r["correct"] for r in acc) / len(acc) if acc else None,
            "left_for_stage2": len(records) - len(acc)}


if __name__ == "__main__":
    main()
