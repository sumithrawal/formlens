# Changelog

Format: one entry per release, newest first. Numbers come from `reports/`; each has its data tag.

## v1.1.0 (2026-12-26): BatchWatch only

The API now serves only BatchWatch. The parts of the FormLens era that BatchWatch, the CI gate and the FUNSD
benchmark never used are removed. The cascade and the FUNSD benchmark stay.

- Removed: the original form flow (`POST /templates/scan`, `GET /templates/{id}`, `POST /templates/{id}/decision`,
  `POST` and `GET /forms/{id}/submissions`), `app/extractor.py`, `app/validation.py`, `eval/`, and the cascade
  review API (`app/review.py`: `POST /documents`, `GET /documents/{id}/fields`, `POST /documents/{id}/fields/{name}/review`).
- Migration 007 drops the tables `submissions` and `review_events`. Back them up before deploying if you want their
  rows: a database that has used the form flow loses them. `form_templates` and the view `final_fields` stay.
- `to_snake` and `FIELD_TYPES` moved to `app/common.py`.
- The FastAPI app is titled BatchWatch, version 1.1.0 (pyproject.toml matches).
- `skills/match-review` replaces `skills/form-extraction-review`: it reviews `/matches`, shows both rows, the
  reasons and the photo, and never decides without a person's name and reason. Its 5-case eval has a deterministic
  grader. `docs/reviewer-guide.md` is rewritten for match review.
- Requirements: R3-R5 now cover the BatchWatch review flow, R13 the `POST /purchases` bad-upload test, and R15 the
  new skill. R7 keeps the Stage 2 provider key-leak tests. The engine's routing and attempt-audit claims moved to
  R29 and R30. 30 requirements, 28 functional, all passing.
- Tests: 504 before, 475 after.
- The GitHub repository is renamed from `sumithrawal/formlens` to `sumithrawal/batchwatch`, and every repository
  URL in the README, docs, `pyproject.toml` and CLAUDE.md now uses the new name. GitHub redirects the old URLs.
  The folder on the box stays `~/projects/formlens`.
- The image `ghcr.io/sumithrawal/batchwatch` is public, so `scripts/deploy.sh` pulls it without a `docker login`.

## v1.0.0 (2026-12-26): BatchWatch

First release under the name BatchWatch. The repository and Python package (`app/`) keep their names. The
image moves from `ghcr.io/sumithrawal/formlens` to `ghcr.io/sumithrawal/batchwatch`.

### Engine: the FormLens cascade (phases 0-7, PR #1)

- Stage 0 (OpenCV clean-up and blur check), Stage A (CLIP template memory in pgvector), Stage 1 (Tesseract with
  isotonic calibration) and Stage 2 (a vision model through any OpenAI-compatible API), with a person after them.
- FUNSD benchmark: machine-accepted accuracy 0.927 on validation, against a 0.95 target that is not met. 28% fewer
  fields for a person on test. Details: `docs/DESIGN.md`, `reports/eval_matrix.md`.
- CI/CD with a replay eval gate, MLflow tracking and registry, a validation pack, and the review API and agent skill.

### Phase 8: alert lists

- Migration 004 `quality_alerts`, a polite cached fetcher, and an idempotent loader with a report per run.
  Sources: the CDSCO portal, the CDSCO monthly PDFs, and the Maharashtra FDA page.
- One normaliser for batches, products and dates (`app/alerts/normalise.py`).
- First load: 9,537 rows (portal 7,609, PDFs 1,663, Maharashtra 265), 3 rejected. A reload adds 0.

### Phase 9: purchases

- Migration 005 `purchases`: one row per medicine, with no patient or doctor columns.
- QR first: Schedule H2 fields are parsed, and URLs are stored but never fetched.
- Stage 0 photo steps (perspective, deskew, glare masking, CLAHE), bills and strips through OCR, and PDF invoices
  through their text layer. Bill headers are redacted before storing.
- `POST /purchases` and `GET /purchases/{id}`.

### Phase 9b: photo type

- A bill / strip / carton / other classifier in front of `POST /purchases`, in shadow mode: the declared type
  decides, and the guess is logged.
- Compared: A CLIP zero-shot, B CLIP + logistic regression, C MobileNetV3-small. Candidate: C, registered as
  `photo-type` with alias `candidate`. A promotion rule for real photos was written before any result.
- The API image grows from 1.35 GB to 2.64 GB (CPU-only torch).

### Phase 10: matching

- Migration 006: `matches`, append-only `match_events`, and `matcher_runs` watermarks.
- Confusion-weighted batch distance with tiers (strong / possible / weak), and a re-check in both directions when
  new purchases or new lists arrive.
- The `/matches` review API: a decision needs an actor and a reason, and the default queue is strong + possible.
- max_cost 0.25 was chosen on the planted validation split; 0.5 was tested and rejected (21.86 vs 0.12 false
  alarms per 100 negatives).

### Phase 11: evaluation

- One data tag per number (real | planted | synthetic | generated) and 95% bootstrap intervals with n.
- The BatchWatch matrix is built from MLflow (`reports/batchwatch_matrix.md`).
- An end-to-end eval with outcomes caught / needs_retake / silently_missed. `POST /purchases` returns
  `needs_retake` instead of storing an unreadable photo.
- A replay gate on a synthetic alert list in CI: recall, false alarms and silently missed.

### Phase 12: release

- README rewritten for BatchWatch.
- New docs: `docs/risk.md`, `docs/intended-use.md`, `docs/privacy.md`.
- The validation traceability now covers BatchWatch (R16-R28).
- `scripts/demo.py` runs on synthetic fixtures only.
- Every end-to-end false alarm was inspected: one cause, no bug (`docs/batchwatch-evals.md`).
