# FormLens

Photo of a form → proposed schema → **you review it** → validated API → Postgres.

This is milestone 1 (stages 0-3 of the plan). Later stages add an MCP server,
a guarded analyst agent, MLflow evaluation, voice entry and a chatbot.

## Run it

```bash
docker compose up -d                 # Postgres 16 + pgvector
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -c constraints.txt   # pinned versions, same as CI
cp .env.example .env
python -m scripts.migrate            # create or update the tables (db/migrations/)
uvicorn app.main:app --reload        # http://localhost:8000/docs
pytest -q                            # DB tests skip if Postgres is not running
python -m scripts.load_funsd         # optional: FUNSD benchmark forms + answer key (data/funsd/, not in git)
sudo apt-get install -y tesseract-ocr   # Stage 1 OCR engine, then:
python -m scripts.fit_ocr_calibration   # learn OCR calibration from FUNSD train
python -m scripts.run_ocr_eval          # OCR on FUNSD test: threshold table, chart, MLflow
python -m scripts.run_cascade_eval --plan   # Stage 2 models: which have keys, calls still needed
python -m scripts.run_cascade_eval          # full cascade per model (needs OPENAI_API_KEY / META_API_KEY in .env)
pip install -r requirements-stage-a.txt     # Stage A models (CPU torch first: see the file)
python -m scripts.run_template_eval         # Stage A: FUNSD template memory, image vs text embedding (downloads ~700 MB of models once)
python -m scripts.run_robustness_eval       # Stage A: 120 OpenCV-degraded copies of 40 train forms vs the memory
python -m scripts.smoke_eval                # CI eval gate: 10 forms, recorded Stage 2, no network
ruff check .                                # lint, as CI runs it
```

CI/CD (lint, test, eval gate; image to ghcr.io; pull deploy on the box): see `docs/ci-cd.md`.

```bash
scripts/deploy.sh                           # on the box: pull the image, migrate, health check
```

`EXTRACTOR=stub` returns a fixed sample form, so everything works with no key or GPU.
To read real forms set `EXTRACTOR=openai` and put your key in `.env`
(`OPENAI_API_KEY=...`). Never paste the key into code, git or a chat.
`OPENAI_MODEL` can be any vision-capable model on your account. Or use
`EXTRACTOR=ollama` with a local vision model.

## Try the whole flow (in /docs or with curl)

1. `POST /templates/scan` with any image → a **draft** template comes back.
2. `POST /templates/{id}/decision` with `{"action": "correct"}`
   (or `edited` with corrected fields, or `rejected`).
3. `POST /forms/{id}/submissions` with `{"answers": {...}}` → validated and stored.
4. `GET /forms/{id}/submissions` → your data.

## How the pieces map to the flow diagram

| Step | File |
|---|---|
| 2 Clean image | `app/preprocess.py` |
| 3 Read fields | `app/extractor.py` |
| 4 Review template | `POST /templates/{id}/decision` in `app/main.py` |
| 5 Save template | `form_templates` in `db/migrations/001_initial.sql` |
| 6 Entry API | `app/validation.py` + `POST /forms/{id}/submissions` |
| 7 Store entries | `submissions` in `db/migrations/001_initial.sql` |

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

## Next milestones

1. Run the evals above on your real forms and compare models and prompts.
2. Template matching with pgvector (the `image_embedding` column is ready).
3. MCP server exposing `get_template`, `list_submissions`, `run_readonly_query`.
4. Guarded analyst agent using the `formlens_readonly` role.
5. MLflow runs for field accuracy, schema acceptance rate and SQL evals.
