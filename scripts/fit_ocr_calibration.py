"""Fit the Stage 1 calibrator on the FUNSD train split and save it.

    python -m scripts.fit_ocr_calibration     # writes models/ocr_calibration.pkl (git-ignored)

Runs Stage 0 + 1 without a calibrator, records (raw confidence, was it correct), fits
isotonic regression, and prints the reliability table before and after.
The "after" table here is on the same forms it was fitted on, so it looks better than it
will on new forms; scripts/run_ocr_eval.py shows the honest version on the test split.
"""
from __future__ import annotations

import os

import psycopg

from app.cascade.calibration import (Calibrator, expected_calibration_error, format_table,
                                     reliability_table)
from app.cascade.config import load_config
from app.cascade.ocr_stage import OcrStage
from scripts.run_ocr_eval import CALIBRATION, DEFAULT_URL, ocr_split


def main() -> None:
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


if __name__ == "__main__":
    main()
