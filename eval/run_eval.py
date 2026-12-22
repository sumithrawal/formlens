"""Evaluate a form extractor on your labeled sample forms and log it to MLflow.

Folder layout (eval/forms/):
    clinic_printed.jpg          the photo
    clinic_printed.json         the answer key:
        {"category": "printed",
         "fields": [{"label": "Full name", "type": "text"}, ...]}

Categories are free text. Use: printed, neat_handwriting, messy_handwriting.

Run:
    EXTRACTOR=openai python -m eval.run_eval
    EXTRACTOR=stub   python -m eval.run_eval --no-mlflow
Then view results:
    mlflow ui --backend-store-uri sqlite:///mlflow.db     (open http://localhost:5000)
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path

from app.extractor import PROMPT_VERSION, get_extractor
from app.preprocess import clean_image
from eval.metrics import score_form, summarize

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def load_cases(folder: Path) -> list[tuple[Path, dict]]:
    cases = []
    for img in sorted(folder.iterdir()):
        if img.suffix.lower() in IMAGE_EXTS and img.with_suffix(".json").exists():
            cases.append((img, json.loads(img.with_suffix(".json").read_text())))
    return cases


def evaluate(folder: Path) -> tuple[dict, dict, list[dict]]:
    """Returns (overall, per_category, predictions)."""
    extractor = get_extractor()
    by_cat: dict[str, list[dict]] = defaultdict(list)
    everything: list[dict] = []
    predictions: list[dict] = []

    for img, truth in load_cases(folder):
        category = truth.get("category", "uncategorized")
        try:
            proposal = extractor.propose(clean_image(img.read_bytes()))
            counts = score_form(proposal["fields"], truth["fields"])
        except Exception as exc:  # a failed read counts as finding nothing
            print(f"  {img.name}: FAILED ({exc})")
            proposal = {"name": None, "fields": [], "error": str(exc)}
            counts = score_form([], truth["fields"])
        by_cat[category].append(counts)
        everything.append(counts)
        predictions.append({"image": img.name, "category": category, "counts": counts, "proposal": proposal})
        print(f"  {img.name} [{category}]: found {counts['tp']}/{counts['tp'] + counts['fn']}, "
              f"extra {counts['fp']}")

    overall = summarize(everything)
    per_cat = {c: summarize(v) for c, v in by_cat.items()}
    return overall, per_cat, predictions


def log_to_mlflow(overall: dict, per_cat: dict, predictions: list[dict], run_name: str) -> None:
    import mlflow  # imported here so the rest works without MLflow installed

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment("formlens-extraction")
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(
            {
                "extractor": os.getenv("EXTRACTOR", "stub"),
                "model": os.getenv("OPENAI_MODEL", os.getenv("VLM_MODEL", "n/a")),
                "prompt_version": PROMPT_VERSION,
                "forms": overall["forms"],
            }
        )
        mlflow.log_metrics({k: v for k, v in overall.items() if k != "forms"})
        for cat, s in per_cat.items():
            safe = cat.replace(" ", "_")
            for k in ("precision", "recall", "f1", "type_accuracy"):
                mlflow.log_metric(f"{safe}_{k}", s[k])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "predictions.json"
            path.write_text(json.dumps(predictions, indent=2))
            mlflow.log_artifact(str(path))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="eval/forms")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()

    folder = Path(args.dir)
    if not load_cases(folder):
        raise SystemExit(f"No image + .json pairs found in {folder}")

    print(f"Extractor: {os.getenv('EXTRACTOR', 'stub')}")
    overall, per_cat, predictions = evaluate(folder)
    print("\nOverall:", overall)
    for cat, s in per_cat.items():
        print(f"  {cat}: {s}")

    if not args.no_mlflow:
        name = args.run_name or f"{os.getenv('EXTRACTOR', 'stub')}-{PROMPT_VERSION}"
        log_to_mlflow(overall, per_cat, predictions, name)
        print("\nLogged to MLflow. Run `mlflow ui` to compare runs.")


if __name__ == "__main__":
    main()
