"""Fit the Stage 1 calibrator on the FUNSD train split and save it.

    python -m scripts.fit_ocr_calibration     # registers formlens-ocr-calibration, moves "champion" to it
                                              # (also writes models/ocr_calibration.pkl, git-ignored)

Runs Stage 0 + 1 without a calibrator, records (raw confidence, was it correct), fits
isotonic regression, and prints the reliability table before and after.
The "after" table here is on the same forms it was fitted on, so it looks better than it
will on new forms; scripts/run_ocr_eval.py shows the honest version on the test split.
"""
from __future__ import annotations

import argparse
import os
import uuid

import psycopg

from app.cascade.calibration import Calibrator, expected_calibration_error, format_table, reliability_table
from app.cascade.config import load_config
from app.cascade.ocr_stage import OcrStage
from scripts.run_ocr_eval import CALIBRATION, DEFAULT_URL, ocr_split


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-mlflow", action="store_true", help="do not register (the evals load the champion)")
    args = ap.parse_args()
    cfg = load_config()
    with psycopg.connect(os.getenv("DATABASE_URL", DEFAULT_URL)) as conn:
        records = ocr_split(conn, "train", OcrStage(calibrator=None), cfg.blur_threshold)
    raw = [r["raw"] for r in records]
    correct = [r["correct"] for r in records]

    calibrator = Calibrator.fit(raw, correct)
    calibrator.save(CALIBRATION)
    after = calibrator.many(raw)

    print(f"\nTrain: {len(records)} fields, raw OCR accuracy {sum(correct) / len(correct):.3f}")
    print("Reliability on TRAIN, raw confidence (before):")
    print(format_table(reliability_table(raw, correct)))
    print(f"  ECE {expected_calibration_error(raw, correct):.3f}")
    print("Reliability on TRAIN, calibrated (after; in-sample, so optimistic):")
    print(format_table(reliability_table(after, correct)))
    print(f"  ECE {expected_calibration_error(after, correct):.3f}")
    print(f"\nSaved {CALIBRATION}")

    if not args.no_mlflow:
        from app.cascade import registry
        from app.cascade.tracking import Tracker, common_params
        tracker = Tracker("fit_ocr_calibration")
        with tracker.parent(f"ocr-calibration-fit-{uuid.uuid4().hex[:12]}", common_params("train", "tesseract")):
            with tracker.child("stage1-ocr-calibration", common_params("train", "tesseract")):
                tracker.metrics({"fields": len(records), "raw_accuracy": sum(correct) / len(correct),
                                 "ece_raw_train": expected_calibration_error(raw, correct),
                                 "ece_calibrated_train_in_sample": expected_calibration_error(after, correct)})
                version = registry.register(calibrator, registry.OCR,
                                            f"Isotonic, fitted on {len(records)} FUNSD train fields")
        print(f"Registered {registry.OCR} v{version}, alias '{registry.ALIAS}' -> v{version}")


if __name__ == "__main__":
    main()
