# FormLens

Photo of a form → proposed template → human review → validated entries in Postgres.
Run: `docker compose up -d`, `uvicorn app.main:app --reload`; test: `.venv/bin/pytest -q`
(3 DB tests skip without Postgres). Eval: `python -m eval.run_eval` (see README).

Rules: the AI proposes, a person approves; validation rules live in code (`app/validation.py`);
secrets only in `.env`, never in code or git.

## Cascade

Cost-aware extraction cascade (branch `cascade`): read the design before changing extraction.
- Design: `docs/DESIGN.md`; decision: `docs/adr/0001-extraction-cascade.md`
- Interfaces: `app/cascade/` (`Stage`, `FieldResult`, `load_config`); settings: `app/cascade/cascade.yaml`
- Accuracy floor: field F1 ≥ 0.95 on machine-accepted fields. Thresholds only mean something
  on calibrated confidences.
- Database: plain-SQL migrations in `db/migrations/`, applied by `python -m scripts.migrate`.
  Never edit an applied migration; add `NNN_name.sql`. Cascade tables: `documents`,
  `extraction_attempts` (append-only audit trail), `gold_values`, view `final_fields`.
- Benchmark: `python -m scripts.load_funsd` loads FUNSD (train/test split kept) into
  `documents` + `gold_values`. Queries to learn from: `docs/sql-cheatsheet.md`.
- Stage 0 `app/cascade/preprocess.py` (blur check, deskew; boxes follow via `map_box`),
  Stage 1 `app/cascade/ocr_stage.py` (Tesseract + label rule; needs apt `tesseract-ocr`).
  Value equality lives only in `app/cascade/normalize.py`; use `values_match` everywhere.
  Gold errata `data/funsd_errata.csv` (`app/cascade/errata.py`): reports show official (headline,
  used for every decision) and audited (biased upward: only model disagreements were checked).
- Calibration: `python -m scripts.fit_ocr_calibration` (train) -> `models/ocr_calibration.pkl`
  (git-ignored); eval: `python -m scripts.run_ocr_eval` (test; writes attempts, MLflow).
- Stage 2 `app/cascade/vision_stage.py` + `app/cascade/providers.py` (OpenAI-compatible providers from `cascade.yaml`;
  keys only via env/.env, never printed; cache in `data/cache/`, git-ignored). Routing for a
  document: `app/cascade/cascade.py`. Eval: `python -m scripts.run_cascade_eval [--plan]`.
  Stage 2 threshold and model are chosen on validation train forms (60 calibration + 40
  validation); the test split is report-only. `--plan` never calls a model.
- Tests never call the network: `httpx.MockTransport` + `tests/fixtures/vision/` (synthetic).
- Stage A `app/cascade/template_memory.py` (migration 003: `image_embedding` 512 CLIP,
  `text_embedding` 384 MiniLM, HNSW cosine; embeddings only on confirmed templates, enforced by
  CHECK). Eval: `python -m scripts.run_template_eval` (zones picked on leave-one-out train).
  Wired into `cascade.py` (`memory=`, `pick=`; reuse / partial / cold, every Stage A problem falls
  back to the caller's fields). Robustness: `python -m scripts.run_robustness_eval`.
- CI/CD: `docs/ci-cd.md`. `.github/workflows/ci.yml` (lint -> test -> eval-gate), `cd.yml` (image to
  ghcr.io). Eval gate `python -m scripts.smoke_eval` replays `tests/fixtures/recorded/` (a miss is an
  error, never a live call); fails only on regression vs baseline `reports/baseline.json` (floor 0.95 = reported target),
  baseline changed only on purpose
  (`scripts/record_smoke_fixtures.py` then `--write-baseline`). Lint: `ruff check .`. Install with
  `-c constraints.txt`; Stage A models are in `requirements-stage-a.txt`.
- Not built yet: a production (non-eval) cascade runner.
