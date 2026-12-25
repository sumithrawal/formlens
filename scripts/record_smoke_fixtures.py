"""Record the CI smoke fixtures from a past live run (no model calls, no downloads).

    python -m scripts.record_smoke_fixtures

Needs, from earlier local runs: data/funsd/dataset.zip, data/cache/ (Stage 2 responses from
scripts.run_cascade_eval), data/cache/template_embeddings.json (scripts.run_template_eval) and
the champion calibrators in the MLflow registry. Writes tests/fixtures/recorded/:
  smoke_set.json            which forms, why each is in the set, model, FUNSD checksum
  stage2/<stem>.json        the real recorded Stage 2 response(s) per form, under replay keys
  embeddings.npz            CLIP image embeddings: the 149 train forms (the memory) + the 10 smoke forms
  ocr_calibration.json, vision_calibration.json   the fitted isotonic maps as plain numbers
Run it again only on purpose (new prompt, model or smoke set); then update the baseline (docs/ci-cd.md).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from app.cascade.calibration import PointsCalibrator
from app.cascade.cascade import prepare
from app.cascade.config import load_config
from app.cascade.ocr_stage import OcrStage
from app.cascade.replay import replay_key
from app.cascade.vision_stage import RETRY_NOTE, SYSTEM, VisionStage, build_prompt, load_vision_config
from scripts.load_funsd import SHA256
from scripts.run_ocr_eval import ZIP
from scripts.smoke_eval import FIXTURES, load_smoke_forms

MODEL = "meta/muse-ember-1.1"
EMB_CACHE = Path("data/cache/template_embeddings.json")

# 10 FUNSD test forms, chosen from the 2026-12-25 live run (Stage 2 at 0.90) to cover easy and hard cases.
SMOKE = [
    ("82491256", "easy: 6 of 7 fields machine-accepted, all correct"),
    ("83823750", "easy: 6 of 10 accepted, all correct"),
    ("83594639", "easy: 4 of 6 accepted, all correct"),
    ("83624198", "medium: 5 of 12 accepted, all correct"),
    ("86075409_5410", "medium: 15 fields, only 3 accepted"),
    ("82573104", "hard: a machine-accepted value is wrong (2 of 3 right)"),
    ("86263525", "hard: 4 of 5 accepted right, one wrong"),
    ("87332450", "hard: both accepted values are wrong"),
    ("87093315_87093318", "hard: 43 fields, the largest form; nothing confident enough, all to a person"),
    ("86079776_9777", "edge: a single field"),
]


def main() -> None:
    cfg, vcfg = load_config(), load_vision_config()
    spec = vcfg.model(MODEL)
    live = VisionStage(spec, vcfg)                       # only used to compute live cache keys
    from app.cascade import registry
    ocr_cal, _ = registry.load_champion(registry.OCR)
    vision_cal, _ = registry.load_champion(registry.vision_name(MODEL))
    ocr = OcrStage(calibrator=ocr_cal)
    out = FIXTURES
    (out / "stage2").mkdir(parents=True, exist_ok=True)
    for old in (out / "stage2").glob("*.json"):
        old.unlink()

    forms = load_smoke_forms(ZIP, [s for s, _ in SMOKE])
    for f in forms:
        run = prepare(f.image, f.fields, ocr, cfg.blur_threshold)
        todo = run.unresolved(cfg.threshold)
        recs = []
        if todo:
            body = live._body([], [x["name"] for x in todo])
            params = {k: v for k, v in body.items() if k != "messages"}
            prompt = build_prompt(todo)
            for attempt, text in enumerate((prompt, prompt + "\n\n" + RETRY_NOTE)):
                hit = live.cache.get(live._key(run.png, text, body))
                if hit is None:
                    if attempt == 0:
                        raise SystemExit(f"{f.stem}: no cached live response; run scripts.run_cascade_eval first")
                    break                                # no retry was needed
                recs.append({"attempt": attempt, "key": replay_key(f.stem, SYSTEM + "\n\n" + text, spec.model, params),
                             "response": hit})
        (out / "stage2" / f"{f.stem}.json").write_text(json.dumps(
            {"stem": f.stem, "model": MODEL, "fields_asked": [x["name"] for x in todo], "responses": recs},
            indent=1) + "\n")
        print(f"  {f.stem}: {len(todo)} fields to Stage 2, {len(recs)} recorded response(s)")

    emb = json.loads(EMB_CACHE.read_text())
    names = sorted(k for k in emb if k.startswith("train/")) + [f"test/{s}" for s, _ in SMOKE]
    np.savez_compressed(out / "embeddings.npz", names=np.array(names),
                        vectors=np.array([emb[n]["image"] for n in names], dtype=np.float32))
    PointsCalibrator.from_calibrator(ocr_cal).save(out / "ocr_calibration.json")         # CI has no registry:
    PointsCalibrator.from_calibrator(vision_cal).save(out / "vision_calibration.json")   # it replays these numbers
    (out / "smoke_set.json").write_text(json.dumps(
        {"model": MODEL, "funsd_sha256": SHA256, "forms": [{"stem": s, "why": w} for s, w in SMOKE]}, indent=1) + "\n")
    print(f"Wrote {out}/ ({len(names)} embeddings)")


if __name__ == "__main__":
    main()
