# Learning notes (moved from the old README)

## Lesson 1: your first SQL (do this in psql)

```bash
docker compose exec db psql -U formlens -d formlens
```

```sql
-- 1. look at the structure
\dt
\d form_templates

-- 2. read data
SELECT id, name, version, status FROM form_templates;

-- 3. filter and sort
SELECT name, status FROM form_templates WHERE status = 'confirmed' ORDER BY created_at DESC;

-- 4. count by group
SELECT status, count(*) FROM form_templates GROUP BY status;

-- 5. join two tables: each match with its purchase and alert
SELECT m.id, m.tier, m.status, p.batch_raw AS bought, a.batch_raw AS listed, a.kind
FROM matches m JOIN purchases p ON p.id = m.purchase_id JOIN quality_alerts a ON a.id = m.alert_id;

-- 6. dig into JSONB
SELECT reasons->'batch'->>'state' AS batch_state, count(*) FROM matches GROUP BY 1;
SELECT jsonb_array_elements(fields)->>'label' AS label FROM form_templates LIMIT 5;

-- 7. the metric for later: how often does a person confirm what the matcher proposed?
SELECT round(100.0 * count(*) FILTER (WHERE action = 'confirmed') / NULLIF(count(*), 0), 1) AS pct_confirmed
FROM match_events WHERE action IN ('confirmed', 'rejected');
```

Exercises:
- Write a query that lists each confirmed template with its number of fields
  (hint: `jsonb_array_length(fields)`).
- Find matches whose batch state is `near` and list both batches side by side.
- Run `EXPLAIN` on a query that filters `matches` by `purchase_id` and read the output.

## Milestone 2: measure it (MLflow)

The first FormLens eval (`eval/`, form-structure detection) was removed in v1.1.0. The evals now are the
BatchWatch ones (`docs/batchwatch-evals.md`, `python -m scripts.build_eval_matrix --batchwatch`) and the FUNSD
engine benchmark (`docs/DESIGN.md`, `reports/eval_matrix.md`). Compare runs in MLflow:
`scripts/mlflow_ui.sh` (`docs/mlflow.md`).

## Design rules you will see in the code

- The AI proposes; a person approves. The matcher only proposes; a person confirms or rejects with a reason.
- Normalisation lives in code (`app/alerts/normalise.py`), not in the model.
- Every proposal and decision is logged in `match_events`, append-only.
