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
- Phase 0 is design only: no OCR, model calls or DB changes until Phase 1.
