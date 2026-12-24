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
- Not built yet: OCR, model calls, the cascade runner.
