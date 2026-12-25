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

-- 5. join two tables
SELECT t.name, count(s.id) AS entries
FROM form_templates t LEFT JOIN submissions s ON s.template_id = t.id
GROUP BY t.name;

-- 6. dig into JSONB
SELECT answers->>'full_name' AS name, (answers->>'age')::int AS age FROM submissions;
SELECT jsonb_array_elements(fields)->>'label' AS label FROM form_templates LIMIT 5;

-- 7. the metric for later: how often is the AI's schema accepted untouched?
SELECT round(100.0 * count(*) FILTER (WHERE action = 'correct') / count(*), 1) AS pct_accepted
FROM review_events;
```

Exercises:
- Write a query that lists each confirmed template with its number of fields
  (hint: `jsonb_array_length(fields)`).
- Find submissions where `age` is above 30.
- Run `EXPLAIN` on a query that filters `submissions` by `template_id` and read the output.

## Milestone 2: measure how well it reads forms (MLflow)

1. Put photos in `eval/forms/` and an answer key next to each, same name, `.json`:
   ```json
   {"category": "printed",
    "fields": [{"label": "Full name", "type": "text"}, {"label": "Date of birth", "type": "date"}]}
   ```
   Use categories `printed`, `neat_handwriting`, `messy_handwriting`. Aim for 3-5 forms.
   Delete the included `sample_clinic` case once you add your own.
2. Run each reader or prompt you want to compare:
   ```bash
   EXTRACTOR=openai python -m eval.run_eval --run-name openai-v1
   ```
3. Compare runs:
   ```bash
   mlflow ui --backend-store-uri sqlite:///mlflow.db     # http://localhost:5000
   ```

Metrics: precision (of fields listed, how many were real), recall (of real fields,
how many were found), F1, and type accuracy, overall and per category.
To test a new prompt, edit `PROMPT` in `app/extractor.py`, bump `PROMPT_VERSION`,
and rerun. MLflow records the version so you can compare runs.

## Design rules you will see in the code

- The AI proposes; a person approves. Nothing is saved from a scan until confirmed.
- Rules live in code (`validation.py`), not in the model.
- Every review decision is logged in `review_events` for MLflow metrics later.
- Old submissions stay tied to the template version they were collected under.

