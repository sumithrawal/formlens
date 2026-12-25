# FormLens

[![CI](https://github.com/sumithrawal/formlens/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/sumithrawal/formlens/actions/workflows/ci.yml)

FormLens reads scanned business forms (fax cover sheets, memos, registration and order forms,
as in the FUNSD benchmark) and turns each field into a value in Postgres. A person checks
anything the machine is not sure about.

It tries the cheapest reader first (Tesseract OCR), then a vision model, and uses a calibrated
confidence to decide, field by field, whether a value can be accepted without a person. On
FUNSD the result is short of the target:

- **Accuracy:** fields accepted without a person are right 0.927 of the time on validation,
  against a 0.95 target. The target is **not met**.
- **Cost:** at ₹0.83 per field checked by a person, the cascade costs ₹9.63 per correct
  document against ₹10.35 for a person checking every field: about 7% less.
- **Main gain:** fewer fields for a person to check (28% fewer on test), not money.

Reading the form is not the easy part either: the vision model gets 70% of fields right before
any threshold is applied.

## The cascade

```
 scan ─▶ Stage 0 ─▶ Stage A ───────▶ Stage 1 ─────▶ Stage 2 ──────▶ person
         clean up   template memory   OCR + rules    vision model    reviews what
         (OpenCV)   (pgvector)        (Tesseract)    (any OpenAI-    is still open
                                                      compatible API)
         blur check, "have we seen     read each      only the fields
         deskew      this layout?"     field, give    Stage 1 did not
                     decides WHICH     a calibrated   accept, with a
                     fields to read    confidence     calibrated confidence
```

- **Stage 0** marks blurred pages unreadable (a person is asked for a new scan) and straightens
  tilted pages.
- **Stage A** embeds the page (CLIP image embedding) and searches the confirmed templates with
  pgvector. It never reads a value.
  - **Automatic reuse of a stored template is off on FUNSD:** no distance cut-off kept reuse
    precision at 0.95, because FUNSD rarely repeats a layout.
  - **It shows a person the 3 closest templates** to pick from (10% of validation lookups);
    otherwise it falls back to proposing a new template.
  - **It finds the same page scanned again:** for all 120 degraded rescans in the robustness test
    the original came first. This is measured, but not yet wired up as a duplicate-upload check.
- **Stage 1** reads each field with Tesseract.
- **Stage 2** sends only the unresolved fields to a vision model, with a strict JSON schema.
- A field is **accepted** when its *calibrated* confidence is at or above the threshold;
  everything else goes to a **person**. The target is 0.95 accuracy on accepted fields.

Settings: `app/cascade/cascade.yaml`. Design and every decision: `docs/DESIGN.md`.

## Results

Benchmark: [FUNSD](https://guillaumejaume.github.io/FUNSD/), 199 scanned business forms
(149 train, 50 test; 47 test forms have a linked question and answer, 586 fields). Stage 2 model:
`meta/muse-ember-1.1`, the only provider with a key during this project. Thresholds are chosen
on validation (train forms 61-100, 540 fields), never on test.

Scores use the **official FUNSD gold** unless marked otherwise. "Audited" applies
`data/funsd_errata.csv` (21 gold values corrected against the scans). The audit only checked
fields where the model disagreed with the gold, so the audited score is biased upward.

| Stage 2 threshold | Validation accuracy (audited) | Test accuracy (audited) | Test fields to a person | Test ₹ per correct document | Meets 0.95 on validation |
|---|---|---|---|---|---|
| 0.70 | 0.894 (0.928) | 0.889 (0.913) | 35% | 7.11 | ❌ |
| 0.80 | 0.922 (0.973) | 0.917 (0.954) | 59% | 8.64 | ❌ |
| 0.85 | 0.927 (0.989) | 0.921 (0.976) | 72% | 9.63 | ❌ |
| 0.90 | 0.927 (0.989) | 0.921 (0.976) | 72% | 9.63 | ❌ |
| 0.95 and above | nothing accepted | nothing accepted | 100% | 10.49 | - |
| No model, a person reads every field | - | - | 100% | 10.35 | - |

No threshold meets the floor on validation with the official gold, so no Stage 2 threshold is
chosen and the floor is reported as a target, not enforced (see [CI/CD](#cicd)).

**Cost assumptions.** Model cost is notional: tokens × list price (USD per 1M tokens in
`cascade.yaml`) × ₹92.31 per USD. A person checking one field costs ₹0.83 (assumption: a
₹300/hour reviewer and about 10 seconds per field). "₹ per correct document" is total cost
divided by the number of documents whose every field ended up right.

### Evaluation matrix

`reports/eval_matrix.md` (and `.csv`, and a heatmap `.png`) puts every option side by side,
separately for validation and test: OCR only, the model at each threshold, the full cascade,
a person typing everything, and Stage A with image vs text embeddings. Columns: official and
audited accuracy, % auto-accepted, ₹ per document, ₹ per correct document, calibration error
(ECE), template hit@3, median latency and consistency. `python -m scripts.build_eval_matrix`
builds it from the MLflow runs, not from the CSVs, so every cell traces to one run, its params
and its git commit. CI builds the same matrix for the smoke set and keeps it as an artifact.

### Consistency

The same 40 validation forms were sent to the model a second time with the cache bypassed
(temperature 0, ₹6.84, `reports/consistency.md`):

- 97.0% of fields came back with the same value, and raw accuracy barely moved (0.700 → 0.704).
- The model's self-reported confidence was identical for only 34.8% of fields. As a result, 68
  of 540 fields switched between machine-accepted and person, and accepted-field accuracy at
  0.85 moved from 0.927 to 0.949.

So the confidence, not the value, is the unstable part, and a threshold choice within about 2
points of the floor is inside the run-to-run noise.

## What we found

- **OCR alone reads 31.4% of FUNSD fields correctly** (Tesseract 5.3.4, 586 test fields). The
  causes were not broken down.
- **Calibration is what keeps bad values out.** Tesseract's raw confidence is badly
  overconfident: expected calibration error 0.285 on test. Isotonic calibration fitted on train
  brings it to 0.083. On raw confidence, a 0.90 threshold would have accepted 61 test fields at
  64% accuracy; on calibrated confidence it accepts none, and they all move on to Stage 2.
- **Stage 2 gets close to the 0.95 floor but does not reach it.** Best validation accuracy is
  0.927 (179 fields accepted at 0.85 or 0.90). The model's top raw confidences (0.98, 0.99)
  are right only 91-94% of the time, so calibration caps them below 0.95, and nothing is accepted
  at 0.95.
- **Many "errors" are errors in the gold.** Of the 26 machine-accepted fields scored wrong on
  validation and test (threshold 0.85), the scan agrees with the model in 24. Most are FUNSD
  typos or answer boxes linked to the wrong question; 4 are gold values missing punctuation
  that a safe normaliser should not guess. One is ambiguous (the model gave only the first row of
  a column), and one is a real model error ("20192" for "20182"). This is why the
  audited score is shown, and also why it is biased.
- **The money saving is small; the real gain is reviewer time.** At ₹0.83 per field, the
  cascade at 0.85 costs ₹9.63 per correct document against ₹10.35 for a person reading every
  field, about 7% less. It does cut the fields a person reads by 28% (421 instead of 586 on
  test). The catch: 13 accepted values are wrong under the official gold, so fewer documents
  are fully correct (37 of 47).
- **Template memory has little to find on FUNSD, but it is robust.** FUNSD rarely repeats a
  layout: only 3 of 50 test forms have a train form with the same label set (Jaccard ≥ 0.8). So
  reuse stays off (no distance kept reuse precision at 0.95). On 120 OpenCV-degraded rescans
  of 40 train forms (rotate ±3°, blur, noise, JPEG q40, scale 0.7) the image embedding found the
  source form first every time (hit@1 = 1.00).
- **It could flag duplicate uploads.** A rotated, compressed or rescaled rescan lands within
  cosine distance 0.012 of its original, while the closest *different* form seen was 0.035.
  Blurred and noisy rescans reach 0.098, which overlaps, so this would flag likely duplicates
  for a person rather than delete anything.
- **pgvector's planner skips the HNSW index at this size, and it does not matter.** With 149
  FUNSD templates (253 rows in the table), `EXPLAIN ANALYZE` shows a sequential scan plus a
  top-3 sort, with an estimated cost of about 67 against about 206 for the index. Forcing the
  index ran in 0.17 ms against 0.41 ms, so the estimate is off, but both are well under 1 ms
  (`reports/template_lookup_explain.txt`). Also, the planner needs `ANALYZE` after a bulk load,
  or it plans on stale statistics.

## CI/CD

Every pull request runs `lint → test → eval-gate` (`.github/workflows/ci.yml`); every push
to main builds the API image and pushes it to `ghcr.io/sumithrawal/formlens` as `:<commit sha>`
and `:latest` (`cd.yml`). The box deploys by pulling (`scripts/deploy.sh`). Details, and how to
turn on branch protection: `docs/ci-cd.md`.

- **lint**: `ruff check .`.
- **test**: 319 tests against a real Postgres + pgvector service container, with Tesseract and
  the migrations. Tests never call a model or the network. The job also builds the
  traceability matrix for that run (`validation-docs` artifact; see [Validation](#validation)).
- **eval-gate**: `scripts/smoke_eval.py` runs the whole cascade on 10 FUNSD test forms (easy,
  hard, the largest form, a single-field form). Stages 0 and 1 run for real; Stage A runs real
  pgvector SQL; Stage 2 replays real recorded responses from `tests/fixtures/recorded/`. A
  missing recording is an error, never a live call, and the job uses no secrets.
  - It **fails** on a regression against `reports/baseline.json`: accepted accuracy drops, or ₹
    per correct document rises more than 10%.
  - It **reports** the 0.95 floor as a target (✅/❌), official and audited, in a PR comment. The
    floor becomes a hard check once a model meets it on validation.
  - The baseline changes only on purpose, in a commit that says why.
  - It also logs the smoke run to a throwaway MLflow store and keeps the smoke-set eval matrix
    as an artifact (`eval-matrix`). This is report-only.

## Experiment tracking (MLflow)

Every eval logs to one MLflow experiment, `formlens-cascade`: a parent run per script run, with
child runs per stage. Every run records the model, every threshold, the normaliser version, the
calibration versions, the git commit, the dataset checksum and the split. The OCR and vision
calibrators are versioned in the MLflow model registry, and everything loads the version with
the `champion` alias. To open the UI through code-server at `/proxy/5000/`, run
`scripts/mlflow_ui.sh`. Details: [docs/mlflow.md](docs/mlflow.md).

## Reviewing fields (API, guide, agent skill)

- **API** (`app/review.py`):
  - `GET /templates/{id}` returns `cascade_fields`: the fields that have label boxes, ready to submit.
  - `POST /documents` runs the cascade on a scan and stores every attempt.
  - `GET /documents/{id}/fields` returns each field's status, colour, confidence and reason.
  - `POST /documents/{id}/fields/{name}/review` lets a named person confirm or correct a field.
  - A below-threshold value is only ever returned as `suggested_value`, never as the final value.
- **Reviewer guide** ([docs/reviewer-guide.md](docs/reviewer-guide.md)): one page for a
  non-technical reviewer. It covers what green, blue, amber and red mean, what to check, and how
  to correct a field.
- **Agent skill** ([skills/form-extraction-review/](skills/form-extraction-review/SKILL.md)):
  teaches an AI agent to use the API. The agent explains which fields need review and why, and
  never marks a low-confidence field as final. It has examples and a 5-case eval with a grader.
  A fresh agent that saw only the skill, the examples and the case inputs (not the checks, the
  grader or the reference answers) passed all 5 cases. That is a small test: 5 cases, one run.

## Validation

[docs/validation/](docs/validation/README.md) holds:

- the intended use;
- 15 requirements (R1–R15);
- a traceability matrix (requirement → tests → result → evidence), regenerated by CI on every push;
- a change log built from git tags and the baseline history;
- the known limitations.

14 of the 15 are functional requirements, and every test mapped to them passes. The 15th (R2,
accuracy ≥ 0.95) is a performance target, and it is not met. This is validation-style
documentation, not a GAMP 5 / Part 11 compliance claim.

## How to run

```bash
docker compose up -d                        # Postgres 16 + pgvector on 127.0.0.1:5432
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -c constraints.txt
sudo apt-get install -y tesseract-ocr
cp .env.example .env                        # keys go here only, never in code or git
python -m scripts.migrate
pytest -q                                   # DB tests skip if Postgres is down
ruff check .
```

Evaluations (FUNSD is downloaded to `data/funsd/`, not committed):

```bash
python -m scripts.load_funsd                # FUNSD forms + gold values into Postgres
python -m scripts.fit_ocr_calibration       # Stage 1 calibration, fitted on train
python -m scripts.run_ocr_eval              # Stage 1 on test
python -m scripts.run_cascade_eval --plan   # no calls: which models have keys, calls still needed
python -m scripts.run_cascade_eval          # full cascade (paid calls; responses cached in data/cache/)
pip install -r requirements-stage-a.txt     # Stage A models (install CPU-only torch first: see the file)
python -m scripts.run_template_eval         # Stage A: image vs text embedding
python -m scripts.run_robustness_eval       # Stage A on degraded rescans
python -m scripts.smoke_eval                # the CI eval gate, locally
```

Then build the reports from MLflow (no model calls):

```bash
python -m scripts.run_consistency --plan    # no calls: calls needed and ₹ estimate (live run refuses above ₹30)
python -m scripts.build_eval_matrix         # reports/eval_matrix.{md,csv,png}
pytest --junitxml=reports/ci/junit.xml && python -m scripts.build_validation_docs --junit reports/ci/junit.xml
scripts/mlflow_ui.sh                        # MLflow UI on 127.0.0.1:5000 (open via code-server /proxy/5000/)
```

The API (`uvicorn app.main:app --reload`, docs at http://localhost:8000/docs):

- Templates (milestone 1): `POST /templates/scan` proposes a draft template from an image,
  `POST /templates/{id}/decision` confirms, edits or rejects it, and `POST /forms/{id}/submissions`
  validates and stores entries. `EXTRACTOR=stub` works with no key.
- Cascade: `/documents`, described in [Reviewing fields](#reviewing-fields-api-guide-agent-skill).
  It needs the registered calibrators (the eval steps above).

Older tutorial notes: `docs/learning-notes.md`.

## Limitations

- FUNSD is old US business paperwork (1980s-90s tobacco-industry documents); it rarely repeats
  a layout, and its gold has typos. Numbers on other forms will differ.
- One Stage 2 model was measured. `muse-spark-1.3` was skipped (projected ~₹325 against a ₹200
  budget), and no OpenAI key was available.
- Validation is 40 forms. With about 180 accepted fields, the 95% interval on accuracy is
  roughly ±4 points, so 0.927 and 0.95 are not far apart statistically.
- The audited score only corrects gold where the model disagreed, so it flatters the model.
- The human review cost (₹0.83 per field) is an assumption, not a measurement.
- Per-field-type thresholds in `cascade.yaml` (dates and numbers at 0.95) are not used yet; one
  threshold applies to every field.
- The FUNSD templates in Stage A's memory have no field regions, so a reused template would send
  every field to Stage 2. Templates can now carry label boxes (`GET /templates/{id}`), but nothing
  fills them in automatically yet.
- Stage 2's self-reported confidence changes between identical calls (34.8% identical), so
  routing is not fully repeatable.
- The cascade API (`/documents`) has no authentication or roles. It trusts the reviewer name it
  is given, so run it on localhost or behind an authenticating proxy.

## Next steps

1. Measure on forms that repeat a layout (for example one company's own order or registration
   forms), where Stage A could reuse templates.
2. Try a second Stage 2 model or provider, and calibrate each on the same validation forms.
3. Store field regions with each confirmed template, so stages 1 and 2 can read crops.
4. Time real reviewers, to replace the ₹0.83 per field assumption.
5. Wire per-field-type thresholds, and add authentication and roles to the review API.
6. Add skill eval cases from real reviewer sessions (bulk confirms, multi-line values, partial templates).
7. Once a model meets the floor on validation, make the floor a hard CI gate. Because confidence is
   noisy, require a margin above 0.95, or average over repeated runs.
8. Tried run-to-run agreement as a confidence signal; it didn't help (AUROC 0.54 vs 0.82). Of 509
   fields answered twice, the 14 that disagreed were almost all wrong, but all 14 were already
   below the threshold, and disagreement caught 12 of 131 wrong values against 118 for confidence.
