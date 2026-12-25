"""Run Stage 0 + Stage 1 on the FUNSD test split, store every attempt, report thresholds.

    python -m scripts.fit_ocr_calibration      # first: learn models/ocr_calibration.pkl from train
    python -m scripts.run_ocr_eval             # then: evaluate on test (never used for fitting)

Writes extraction_attempts rows (accepted = calibrated confidence >= cascade.yaml threshold),
prints the threshold table, saves reports/ocr_threshold_curve.png and logs to MLflow.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import uuid
from collections import defaultdict
from pathlib import Path

import psycopg

from app.cascade.calibration import (Calibrator, expected_calibration_error, format_table,
                                     reliability_table)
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


def ocr_split(conn: psycopg.Connection, split: str, stage: OcrStage, blur_threshold: float) -> list[dict]:
    """Stage 0 + 1 on every FUNSD document of a split. One record per field."""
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
        if not fields:
            continue
        pre = preprocess(Path(path).read_bytes(), blur_threshold)
        if pre.readable:
            moved = [{**f, "label_box": map_box(f["label_box"], pre.matrix)} for f in fields]
            results = stage.run(pre.png, moved)
        else:   # unreadable: no OCR; every field goes on, with the reason recorded
            results = [FieldResult(f["name"], None, 0.0, 0.0, stage.name, stage.model, error="unreadable",
                                   raw={"raw_confidence": 0.0, "blur_score": round(pre.blur_score, 1)})
                       for f in fields]
        for r in results:
            records.append({"document_id": doc_id, "result": r,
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--no-db-write", action="store_true", help="evaluate without storing attempts")
    args = ap.parse_args()

    cfg = load_config()
    if not CALIBRATION.exists():
        raise SystemExit(f"{CALIBRATION} not found: run python -m scripts.fit_ocr_calibration first")
    calibrator = Calibrator.load(CALIBRATION)
    stage = OcrStage(calibrator=calibrator)
    run_id = uuid.uuid4().hex[:12]

    with psycopg.connect(os.getenv("DATABASE_URL", DEFAULT_URL)) as conn:
        records = ocr_split(conn, "test", stage, cfg.blur_threshold)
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

    if not args.no_mlflow:
        import mlflow

        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
        mlflow.set_experiment("formlens-cascade")
        with mlflow.start_run(run_name=f"ocr-stage1-{run_id}"):
            mlflow.log_params({
                "stage": "ocr", "model": stage.model, "psm": stage.psm, "split": "test",
                "threshold": cfg.threshold, "blur_threshold": cfg.blur_threshold, "run_id": run_id,
                "calibration_sha256": hashlib.sha256(CALIBRATION.read_bytes()).hexdigest()[:16],
            })
            mlflow.log_metrics({"fields": len(records), "raw_accuracy": sum(correct) / len(correct),
                                "ece_raw": ece_raw, "ece_calibrated": ece_cal,
                                "pct_accepted": at_cfg["pct_accepted"],
                                "left_for_stage2": at_cfg["left_for_stage2"]})
            if at_cfg["accuracy"] is not None:
                mlflow.log_metric("accepted_accuracy", at_cfg["accuracy"])
            for r in rows:   # the curve, one step per threshold (step = threshold x 100)
                step = int(round(r["threshold"] * 100))
                mlflow.log_metric("curve_pct_accepted", r["pct_accepted"], step=step)
                if r["accuracy"] is not None:
                    mlflow.log_metric("curve_accuracy", r["accuracy"], step=step)
            mlflow.log_artifact(str(png))
            mlflow.log_artifact(str(table_csv))
        print("Logged to MLflow (experiment formlens-cascade).")


def threshold_table_at(records: list[dict], t: float) -> dict:
    acc = [r for r in records if r["result"].is_resolved(t)]
    return {"accepted": len(acc), "pct_accepted": len(acc) / len(records) if records else 0.0,
            "accuracy": sum(r["correct"] for r in acc) / len(acc) if acc else None,
            "left_for_stage2": len(records) - len(acc)}


if __name__ == "__main__":
    main()
