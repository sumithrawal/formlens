"""Show exactly what the extractor got wrong in the latest MLflow run.

Reads the predictions.json saved by eval.run_eval, so it makes NO model calls.

    python -m eval.show_misses                 # latest run
    python -m eval.show_misses --run-name openai-v1
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import mlflow

from eval.metrics import match_fields

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")


def find_run(run_name: str | None):
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    runs = mlflow.search_runs(experiment_names=["formlens-extraction"], order_by=["start_time DESC"])
    if run_name:
        runs = runs[runs["tags.mlflow.runName"] == run_name]
    if runs.empty:
        raise SystemExit("No matching run found. Run `python -m eval.run_eval` first.")
    return runs.iloc[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="eval/forms")
    ap.add_argument("--run-name", default=None)
    args = ap.parse_args()

    run = find_run(args.run_name)
    print(f"Run: {run['tags.mlflow.runName']}  (extractor={run['params.extractor']}, "
          f"model={run['params.model']}, prompt={run['params.prompt_version']})\n")

    with tempfile.TemporaryDirectory() as d:
        path = mlflow.artifacts.download_artifacts(run_id=run["run_id"], artifact_path="predictions.json", dst_path=d)
        predictions = json.loads(Path(path).read_text())

    for item in predictions:
        truth_file = Path(args.dir) / Path(item["image"]).with_suffix(".json")
        truth = json.loads(truth_file.read_text())["fields"]
        predicted = item["proposal"].get("fields", [])
        pairs = match_fields(predicted, truth)
        matched_p = {id(p) for p, _ in pairs}
        matched_t = {id(t) for _, t in pairs}

        missed = [t for t in truth if id(t) not in matched_t]
        extra = [p for p in predicted if id(p) not in matched_p]
        wrong = [(p, t) for p, t in pairs if p["type"] != t["type"]]

        print(f"== {item['image']} [{item['category']}]  found {len(pairs)}/{len(truth)}")
        if item["proposal"].get("error"):
            print(f"   ERROR: {item['proposal']['error']}")
        for t in missed:
            print(f"   MISSED  : {t['label']}  ({t['type']})")
        for p in extra:
            print(f"   EXTRA   : {p['label']}  ({p['type']})")
        for p, t in wrong:
            print(f"   WRONG TYPE: {t['label']}: expected {t['type']}, got {p['type']}")
        if not (missed or extra or wrong):
            print("   perfect")
        print()


if __name__ == "__main__":
    main()
