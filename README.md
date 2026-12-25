# FormLens

[![CI](https://github.com/sumithrawal/formlens/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/sumithrawal/formlens/actions/workflows/ci.yml)

FormLens reads scanned paper forms (a clinic intake sheet, an invoice, a memo) and turns each
field into a typed value in Postgres. A person checks anything the machine is not sure about.

The hard part is not reading the form; a large vision model can usually do that. The hard part
is knowing *which* values can be trusted without a person looking, and doing it at a cost that
beats paying a person to type everything. FormLens tries the cheapest reader first, uses a
calibrated confidence to decide whether to stop, and only escalates what is left.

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

- **Stage 0** rejects blurry photos (asks for a new one) and straightens tilted pages.
- **Stage A** embeds the page (CLIP image embedding) and looks for a confirmed template with
  pgvector. Close match: reuse its field list. Near match: a person picks one of the top 3.
  No match: today's flow (propose a template, a person confirms it). It never reads a value.
- **Stage 1** reads each field with Tesseract and checks it against the field type.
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

## What we found

- **OCR alone reads 31.4% of FUNSD fields correctly** (Tesseract 5.3.4, 586 test fields). Main
  causes: handwriting, multi-line answers, and labels with no answer read as values.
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
- **pgvector skips its HNSW index at this size, correctly.** With 149 templates, `EXPLAIN
  ANALYZE` shows a sequential scan plus a top-3 sort (estimated cost about 51, against 162-210 for
  the index); both run in well under 1 ms. The index only pays off at thousands of rows. Also,
  the planner needs `ANALYZE` after a bulk load, or it plans on stale statistics.

## CI/CD

Every pull request runs `lint → test → eval-gate` (`.github/workflows/ci.yml`); every push
to main builds the API image and pushes it to `ghcr.io/sumithrawal/formlens` as `:<commit sha>`
and `:latest` (`cd.yml`). The box deploys by pulling (`scripts/deploy.sh`). Details, and how to
turn on branch protection: `docs/ci-cd.md`.

- **lint**: `ruff check .`.
- **test**: 280 tests against a real Postgres + pgvector service container, with Tesseract and
  the migrations. Tests never call a model or the network.
- **eval-gate**: `scripts/smoke_eval.py` runs the whole cascade on 10 FUNSD test forms (easy,
  hard, the largest form, a single-field form). Stages 0 and 1 run for real; Stage A runs real
  pgvector SQL; Stage 2 replays real recorded responses from `tests/fixtures/recorded/`. A
  missing recording is an error, never a live call, and the job uses no secrets.
  - It **fails** on a regression against `reports/baseline.json`: accepted accuracy drops, or ₹
    per correct document rises more than 10%.
  - It **reports** the 0.95 floor as a target (✅/❌), official and audited, in a PR comment. The
    floor becomes a hard check once a model meets it on validation.
  - The baseline changes only on purpose, in a commit that says why.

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

The API (`uvicorn app.main:app --reload`, docs at http://localhost:8000/docs): `POST
/templates/scan` proposes a draft template from an image, `POST /templates/{id}/decision`
confirms, edits or rejects it, and `POST /forms/{id}/submissions` validates and stores entries.
`EXTRACTOR=stub` works with no key. Results are logged to MLflow (`mlflow ui --backend-store-uri
sqlite:///mlflow.db`). Older tutorial notes: `docs/learning-notes.md`.

## Limitations

- FUNSD is old US business paperwork, not clinic forms; it rarely repeats a layout, and its gold
  has typos. Numbers on real forms will differ.
- One Stage 2 model was measured. `muse-spark-1.3` was skipped (projected ~₹325 against a ₹200
  budget), and no OpenAI key was available.
- Validation is 40 forms. With about 180 accepted fields, the 95% interval on accuracy is
  roughly ±4 points, so 0.927 and 0.95 are not far apart statistically.
- The audited score only corrects gold where the model disagreed, so it flatters the model.
- The human review cost (₹0.83 per field) is an assumption, not a measurement.
- Per-field-type thresholds in `cascade.yaml` (dates and numbers at 0.95) are not used yet; one
  threshold applies to every field.
- Stored templates have no field regions, so a reused template sends every field to Stage 2.
- There is no production runner yet: the cascade runs inside the evals and the CI gate.

## Next steps

1. Measure on real, repeated forms (clinic intake sheets), where Stage A can reuse templates.
2. Try a second Stage 2 model or provider, and calibrate each on the same validation forms.
3. Store field regions with each confirmed template, so stages 1 and 2 can read crops.
4. Time real reviewers, to replace the ₹0.83 per field assumption.
5. Wire per-field-type thresholds and a production runner that writes the audit trail.
6. Once a model meets the floor on validation, make the floor a hard CI gate.
