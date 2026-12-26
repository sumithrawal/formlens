# BatchWatch

BatchWatch (v1.1.0) checks household medicine purchases against India's NSQ / spurious lists. Its extraction
engine is the FormLens cascade below; the Python package stays `app/`. The repository is
https://github.com/sumithrawal/batchwatch (renamed from formlens; the folder on the box stays `~/projects/formlens`),
and the image is `ghcr.io/sumithrawal/batchwatch`, public (`docs/ci-cd.md`). Release notes: `CHANGELOG.md`.

## FormLens engine

The extraction cascade BatchWatch reads purchases with, built and benchmarked on FUNSD (sections below).
The original form flow (template scan -> decision -> submissions, `app/extractor.py`, `app/validation.py`,
`eval/`) was removed in v1.1.0; migration 007 dropped `submissions` and `review_events`. Shared helpers
(`to_snake`, `FIELD_TYPES`) live in `app/common.py`.
Run: `docker compose up -d`, `uvicorn app.main:app --reload`; test: `.venv/bin/pytest -q`
(DB tests skip without Postgres).

Rules: the AI proposes, a person approves; secrets only in `.env`, never in code or git.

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
- Calibration: `python -m scripts.fit_ocr_calibration` (train) registers `formlens-ocr-calibration`
  and moves `champion`; eval: `python -m scripts.run_ocr_eval` (test; writes attempts, MLflow).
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
- MLflow (`docs/mlflow.md`): one experiment `formlens-cascade`, parent run per script + child per stage,
  via `app/cascade/tracking.py` (`Tracker`, `common_params`). Calibrators are in the registry
  (`app/cascade/registry.py`) and loaded by alias `champion`, never from a pkl. Eval matrix:
  `python -m scripts.build_eval_matrix` (reads MLflow only). UI: `scripts/mlflow_ui.sh` -> code-server `/proxy/5000/`.
- Consistency: `python -m scripts.run_consistency --plan` first; the live run is paid, refuses above `--max-inr`
  (₹30), and writes to `data/cache/consistency/<run>/`, never the eval cache.
- The cascade review API (`app/review.py`, `/documents`) was removed in v1.1.0; the API serves only BatchWatch
  routes (`app/main.py`, title BatchWatch). BatchWatch agent skill: `skills/match-review/` (reviews `/matches`; + 5-case eval, R15).
- Validation pack `docs/validation/` (validation-style, not a GAMP 5 / Part 11 claim): edit
  `requirements.yaml`, then `python -m scripts.build_validation_docs --junit <junit.xml>`; a requirement must
  name existing passing tests. Phase tags `phase-N` feed the change log.

## BatchWatch (branch `batch-watch`)

Household medicine purchases checked against India's NSQ / spurious drug lists; every possible match goes to
a person. Design and source research: `docs/alerts.md`.
- Alert lists: migration 004 `quality_alerts` (raw + normalised columns, natural key, trigram indexes).
  `python -m scripts.fetch_alerts` (polite, cached in `data/alerts/raw/`, git-ignored; manual files welcome)
  then `python -m scripts.load_alerts` (idempotent, report in `data/alerts/reports/`).
- Normalisation of batches and dates lives only in `app/alerts/normalise.py`; parsers in `app/alerts/sources.py`.
- Regulator content needs permission to reproduce: never commit downloaded lists; fixtures are synthetic.
- Monthly timer `deploy/systemd/batchwatch-alerts.timer` is not enabled; ask before installing it.
- Purchases (Phase 9, `docs/purchases.md`): migration 005 `purchases` (one row per medicine; no patient/doctor columns),
  `app/purchases/` (QR first via `qr.py`, never fetch a QR URL; Stage 0 photo steps in `app/cascade/preprocess.py`
  switched in `cascade.yaml` `purchases:`; bills redacted before storing or Stage 2). Batch/product/date normalisation
  for purchases also comes only from `app/alerts/normalise.py`. API `POST /purchases`, `GET /purchases/{id}`.
  Stage 2 for purchases is off (`vision_model: null`); confidences are uncalibrated, so nothing is machine-accepted.
  Real photos `data/photos/{bill,strip,carton,other,pdf}/<type>_<item>_<nn>_<shot>.jpg` (folder = input type,
  other/ skipped, `_original/` + `_unclear/` never read, `manifest.csv` gives source/tag, `groups.csv` from the names; `app/purchases/photos.py`) + labels `data/labels/` stay on the box (git-ignored); label with
  `python -m scripts.label_purchases`, eval `python -m scripts.run_purchase_eval [--synthetic] [--templates]`
  (MLflow `batchwatch-purchases`). Tests use generated fixtures only (`scripts/synth_purchases.py`).
- Matching (Phase 10, `docs/matching.md`): migration 006 `matches` (tier strong/possible/weak, reasons jsonb,
  UNIQUE pair), `match_events` (append-only, trigger blocks UPDATE/DELETE/TRUNCATE; corrections are new events),
  `matcher_runs` (watermarks). `app/matching/matcher.py` proposes only, never confirms; settings in `cascade.yaml`
  `matching:` (confusion-weighted batch cost, chosen on the planted validation split). Run
  `python -m scripts.run_matcher [--direction purchases|alerts] [--full]`; the monthly script runs the alerts
  direction after loading. Review API `/matches` (decision needs actor + reason; confirmed text carries the safety
  sentence). Eval `python -m scripts.run_matching_eval` builds planted rows in schema `bw_planted` from real alerts,
  drops it after (MLflow `batchwatch-matching`); never plant rows in the real tables.
- Evals (Phase 11, `docs/batchwatch-evals.md`): every number carries one data tag (real | planted | synthetic |
  generated; `app/evals/stats.py`, mixing raises `MixedTagsError`) and a 95% bootstrap interval (1,000 resamples,
  fixed seed) with n. Matrix rows are MLflow child runs tagged `bw_row` + `data_tag` in experiments `batchwatch-*`
  (`app/evals/rows.py`); `python -m scripts.build_eval_matrix --batchwatch` -> `reports/batchwatch_matrix.{md,csv}`,
  empty cells say pending/skipped with the command that fills them. End-to-end `python -m scripts.run_e2e_eval`
  (planted rows rendered by `scripts/e2e_render.py`, schema `bw_e2e`, dropped; `--photos data/photos` = real photos
  with their labelled batches planted). Alert parsing + freshness: `python -m scripts.run_alert_evals`. CI gate
  `python -m scripts.bw_gate` on the synthetic list `tests/fixtures/batchwatch/alerts.jsonl` (never real lists),
  baseline `reports/baseline.json["batchwatch"]`, tolerance in `docs/ci-cd.md`. Drawn synthetic photos go to
  `data/photos_synthetic/drawn/`; image-model photos (tag generated) to `data/photos_synthetic/gemini/<type>/` (sorted 2026-12-26, `manifest.csv`) with labels
  `data/labels/generated.jsonl`.
- Photo type (Phase 9b, `docs/photo-type.md`): `app/routing/photo_type.py` sits in front of `POST /purchases` (not PDFs).
  Shadow mode while only `models/photo_type/candidate/` exists: the declared type wins, the guess is logged in
  `preprocess_steps` + the response. With `champion/`: "other", low confidence or a contradicted declared type ->
  `status: needs_user_label`, nothing stored. Train/eval `python -m scripts.train_photo_type --tag synthetic|generated|real`
  (A CLIP zero-shot, B CLIP + logistic regression, C MobileNetV3-small; split 60/20/20 by group; T + threshold on
  validation; MLflow `batchwatch-photo-type`, registry `photo-type` alias candidate only). Champion needs a real-photo
  run that meets the rule written in the doc; never promote on synthetic/generated. Torch: `requirements-torch.txt`
  (CPU index, pinned). Tests use `tests/fixtures/photo_type/tiny/` only.
- Stage 0 rejection is never silent: `POST /purchases` returns `status: needs_retake` (blur score + advice) and stores
  nothing. `GET /matches` lists strong + possible by default (weak needs `tier=weak`). Risk notes: `docs/risk.md`.
