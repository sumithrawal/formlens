# Cost-aware extraction cascade (Phase 0: design)

Status: design only. No OCR, model calls or database changes in this phase.
Decision record: [adr/0001-extraction-cascade.md](adr/0001-extraction-cascade.md).
Interfaces: `app/cascade/` (`Stage`, `FieldResult`, `cascade.yaml`).

## 1. Where we are today

> Phase 0 snapshot. The template flow described here (`app/extractor.py`, `POST /templates/{id}/decision`,
> `app/validation.py`, `eval/`) was removed in v1.1.0; BatchWatch never used it. `app/preprocess.py` stays.

- `app/preprocess.py` fixes EXIF rotation, autocontrasts, caps size at 1600 px, returns PNG.
- `app/extractor.py` sends the whole image to one vision model (stub / OpenAI / Ollama) and asks
  it for a **template**: field labels, types, options and a self-reported confidence.
- `normalize_proposal` cleans the JSON; a person confirms or edits it (`POST /templates/{id}/decision`).
- `app/validation.py` enforces types, required flags and choices in code for submitted answers.
- `eval/` scores proposed fields against hand-written keys (label match → precision, recall, F1,
  type accuracy) and logs runs to MLflow.

**Gap this design has to close:** the current system reads a form's *structure* and the eval
measures *field detection*. The cascade reads the *values* written on a filled form of a
known (or newly proposed) template, so the eval answer keys need values too (Phase 1).

## 2. Goal

Keep field-level F1 at or above **0.95** (the accuracy floor) while minimising
**cost per correctly extracted document**.

The floor is measured on **machine-accepted** fields, the ones not sent to a person.
If it were measured after human review, sending every field to a person would score 1.0 and
the floor would mean nothing. Human review is paid for in the cost metric instead.

## 3. Stages

Each document goes through the stages in order. After every field-reading stage, a field whose
calibrated confidence reaches the threshold is **resolved** and leaves the cascade; only the
**unresolved** fields go on to the next, more expensive stage.

| Stage | What it does | Cost | Produces |
|---|---|---|---|
| 0 preprocess | OpenCV: deskew, rotate/flip, grayscale, crop to the page, blur check | ~0 (CPU) | cleaned image |
| A template memory | pgvector similarity of the image embedding to confirmed templates | ~0 (one indexed query) | the field list (and later, field regions) |
| 1 OCR + rules | cheap OCR of the page or field regions; `validation.py`-style rules check each value | ~0 (CPU) | value + confidence per field |
| 2 vision model | GitHub Models `openai/gpt-4o`, asked **only** for the still-unresolved fields | per call | value + confidence per field |
| 3 human review | the existing confirm screen, showing only what is still unresolved | person's time | final value |

**Stage 0, preprocess** (notes ch 35, OpenCV preprocessing). Phone photos arrive tilted,
upside down, shadowed and with background around the page. Fixing geometry and contrast
first is the cheapest accuracy gain available: every later stage reads a cleaner image, and a
blur check (variance of the Laplacian) can reject an unreadable photo before any money is spent.

**Stage A, template memory** (notes ch 34, two-stage retrieval and cold start). Most forms a
clinic scans are the same few layouts. A cheap vector search ("have we confirmed a form that
looks like this?") narrows the problem before the expensive reader runs, which is the
retrieve-then-rerank pattern. Cold start: with no confirmed templates there is nothing to
match, so the document falls back to today's flow (the vision model proposes a template and a
person confirms it). Every confirmed form makes the memory better. `form_templates.image_embedding
vector(512)` already exists for this.

Stage A never produces a value. It decides *which fields to read*, so stages 1 and 2 ask
targeted questions ("read Date of birth") instead of "read everything".

**Stage 1, cheap OCR + rules.** OCR gives text and a per-word confidence. Rules then use what
we know about the field: a `date` field must parse as a date, a `choice` must match an option,
an `integer` must be digits. A value that fails its rule gets confidence 0 regardless of what
OCR said. The OCR engine (Tesseract, PaddleOCR or similar) is picked in Phase 1 by measuring it.

**Stage 2, vision model.** Only the unresolved fields go to `openai/gpt-4o` on GitHub Models,
with their names, types and options in the prompt. Fewer fields means a shorter answer and
fewer chances to be wrong. The model's JSON goes through the same rule check as stage 1.

**Stage 3, human review.** Whatever is still unresolved, plus anything that failed, is shown
on the existing confirm screen with the best guess pre-filled. A person's answer is final.

## 4. Routing and calibration

Routing is one rule per field: **accept if calibrated confidence ≥ threshold, else pass on.**
The threshold lives in `app/cascade/cascade.yaml`, with optional per-field-type overrides
(dates and numbers are worth a stricter bar than free text).

**Calibration** (notes ch 33, evals; ch 12 for the precision side). A confidence is
*calibrated* when it means what it says: of all fields given 0.9, about 90% are actually
right. Raw scores are not like this. OCR word scores and a model's self-reported confidence
(what the Phase 0 extractor asked for) are often overconfident. We calibrate each stage
separately on labelled eval forms. We bucket the raw scores, measure the real accuracy in each
bucket (a reliability diagram, summarised as expected calibration error), then fit a mapping
(isotonic or Platt) from raw score to real accuracy.

Once scores are calibrated, the threshold can be chosen: it is the lowest value at which
accepted fields still keep precision high enough to meet the 0.95 F1 floor. A lower threshold
accepts more fields early (cheaper); a higher one sends more to the next stage (more accurate,
dearer). Calibration needs a few hundred labelled field values per stage; the current three
eval forms are far too few, so collecting them is Phase 1 work.

## 5. Metrics

Reported per eval run (MLflow) and per stage. Notes ch 12 covers precision and recall, ch 33
covers evals.

- **Field precision / recall / F1**, on machine-accepted values against the answer key.
  Precision: of the values we accepted, how many were right. Recall: of the values on the
  form, how many we accepted correctly. F1 is the balance of the two.
- **Cost per document** (INR): model calls + human review time, at the rates in config.
- **Cost per correctly extracted document**: total cost ÷ documents whose final values are
  all correct. This is the number we minimise; it punishes both cheap-but-wrong and
  right-but-expensive.
- **% of fields resolved at each stage** (1, 2, 3), plus the stage A template hit rate.
- **Latency per stage** (p50 and p95, ms).

## 6. Failure modes

- **Rate limits (HTTP 429)** from GitHub Models: retry with exponential backoff and jitter,
  honouring `Retry-After`, up to a small cap (retries and total wait). After that, the fields
  go to human review instead of failing the document. Every retry is recorded as an attempt.
- **Bad JSON from the model**: try to parse; keep any fields that are valid and rule-checked.
  Retry once with a stricter reminder. Anything still missing or invalid gets confidence 0 and
  goes to human review. A model error never blocks the document.
- **Unreadable images**: undecodable files are rejected as today (`BadImage`, HTTP 400). A
  stage 0 blur or empty-page check asks for a new photo before any model spend. A page that
  passes but yields nothing readable sends all fields to human review.

## 7. Data to persist (audit trail)

Implemented in `db/migrations/002_cascade_tables.sql` (Phase 1); example queries in
[sql-cheatsheet.md](sql-cheatsheet.md). Stage names in the database and in `cascade.yaml` are
`ocr`, `vision`, `human`.

- **One extraction run per scanned document**: which template it matched (and how similar),
  the stored image, start and finish time, total cost, and the final outcome.
- **One attempt row per field per stage**, append-only, never updated: the run, the field,
  the stage, the raw and normalised value, the raw and calibrated confidence, cost in INR,
  model and model version, prompt version, latency, any error (rate limit, bad JSON) and a
  timestamp. This is what `FieldResult` carries.
- **The final value per field**: which attempt was accepted, or the person's value if it
  went to review, so eval can compare what each stage said with what was true.

This lets us answer "why does this record say X?", recompute metrics for a new threshold
offline, and fit calibration from real traffic.

## 8. Out of scope for now

Job queues and background workers, multi-tenant support, and a UI redesign. Phase 0 also
adds no OCR, no model calls and no database changes.

## 9. Next phases

1. Value answer keys for the eval forms (and many more forms), the audit-trail schema, and
   a calibration harness.
2. Stage 0 OpenCV preprocessing, measured against today's `preprocess.py`.
3. Stage 1 OCR + rules; calibrate; pick the first threshold.
4. Stage 2 GitHub Models call for unresolved fields, with retry and JSON handling.
5. Stage A template memory with pgvector (needs embeddings and, ideally, stored field regions).

### Phase 2 result (Stage 0 + Stage 1 on FUNSD test, 586 fields)

Tesseract 5.3.4 (psm 11) + the "right of label, else below" rule reads 31.6% of fields
correctly. Isotonic calibration fitted on train cuts expected calibration error on test from
0.284 to 0.084, but the highest calibrated confidence is ~0.74: at 0.70 OCR accepts 3.1% of
fields at 83% accuracy, and at the configured 0.90 it accepts none. On FUNSD, Stage 1 never
reaches the 0.95 floor; nearly every field goes to Stage 2. Main causes: multi-line answers
(the rule reads one line), handwriting, and labels with no linked answer being read as values.
Details: `scripts/run_ocr_eval.py`, `reports/ocr_threshold_curve.png`.

### Phase 3 (Stage 2 + full cascade): built, not yet run

`app/cascade/vision_stage.py` (stage logic) with `app/cascade/providers.py` (provider config,
list prices, authenticated HTTP client with backoff) calls any OpenAI-compatible chat-completions API: one call per
document with the unresolved fields, strict JSON schema, Pydantic check, one retry on bad
JSON, backoff on 429/5xx, then `rate_limited` → human. Responses are cached in `data/cache/`.
Providers and list prices live in `cascade.yaml`. As checked on 2026-12-25: GitHub Models
was retired on 2026-07-30; OpenAI's gpt-4o / gpt-4o-mini shut down on 2027-01-14 (named
replacement gpt-6-luna); Meta's Llama API docs now point to the Meta Model API (Muse models).
`scripts/run_cascade_eval.py --plan` shows which models can run and how many calls remain.
With the OCR threshold at 0.90, all 586 test fields reach Stage 2.

Known limits of this evaluation:
- Routing uses one threshold per stage (`threshold` for Stage 1, the swept value for
  Stage 2). The per-type overrides in `field_type_thresholds` (section 4) are not wired into
  `cascade.py` or the runner yet; FUNSD fields have no types, so nothing changes there.

How the Stage 2 threshold is chosen (three separate sets, so no number grades itself):
1. Calibration: the first 60 FUNSD train forms (`vision.calibration_forms`). The model's
   self-reported confidence is fitted to real accuracy here (isotonic), and nothing else.
2. Validation: the next 40 train forms (`vision.validation_forms`). The calibrated
   confidences are swept, and the cheapest threshold whose accepted-field accuracy is at or
   above the 0.95 floor is fixed. Models with no such threshold are dropped here.
3. Test: the FUNSD test split. Reported once, at the fixed threshold. Test numbers never
   change the threshold or the model choice. A model whose test accuracy at its fixed
   threshold falls under the floor is reported as failing, not quietly re-tuned.
4. Model choice also happens on validation: among models that passed, the lowest
   validation cost per correct document wins. Its test numbers are then reported as they are.
Started at 30/10; widened to 60/40 before the first live run because 10 validation forms gave
about ±4 points of noise on the 0.95 check. 40 forms is ~540 fields; with a few hundred
accepted fields the 95% interval is about ±2 points. The model ranking rests on the same
forms, so treat a near-tie as a tie and prefer the cheaper or more stable model.

First live run (2026-12-25, meta/muse-ember-1.1 only, 147 calls, ~₹26 notional):
- Best validation accuracy was 0.941 at threshold 0.90 (51 of 540 fields accepted), just under
  the 0.95 floor; at 0.95 and above no field is accepted. So no threshold was chosen.
- Ember is a reasoning model: about 5,000 output tokens per call on average (up to 34,000), mostly
  hidden reasoning, billed as output. That made muse-spark-1.3 project to ~₹325, over the
  ₹200 budget, so it was not run.

### Phase 4 (Stage A template memory): result, 2026-12-25

Built: migration 003 (`text_embedding vector(384)`, `dataset`, HNSW cosine indexes on both
embeddings, CHECK that only confirmed templates carry embeddings), `app/cascade/template_memory.py`
(CLIP ViT-B/32 image and all-MiniLM-L6-v2 text embeddings on CPU; `lookup` returns the top 3
confirmed templates by `<=>` and a zone), `scripts/run_template_eval.py`.

Method:
- Memory: the 149 FUNSD train forms, each a confirmed template from its gold labels (all
  "question" entities). A template's text embedding is its labels; a query page's text embedding
  is its OCR words, because a new page has no known labels.
- Ground truth: two forms are the same template if their label sets have Jaccard >= 0.8.
- Validation: leave-one-out over train (each train form queries the memory without itself).
  reuse = largest best-match distance keeping reuse precision >= 0.95; partial = largest
  distance with a true match in the top 3 for >= 50% of queries. Test: 50 test forms vs the
  full train memory at those fixed thresholds.

Result (`reports/template_memory_results.csv`, `template_memory_distances.png`):
- FUNSD has very few repeated layouts: only 17 of 149 train forms and 3 of 50 test forms have
  any true match (the median test form's best label overlap is Jaccard 0.22). So Stage A has
  little to find here; the numbers on 3 test forms are anecdotes, not rates.
- Image won on validation (MRR 0.72 vs 0.57; hit@3 0.76 vs 0.71). On test: hit@3 3/3,
  MRR 0.78 for image; 0/3 and 0.14 for text (OCR'd page words vs a clean label list match badly).
- No reuse threshold qualifies for either embedding (the very closest validation pairs include
  wrong matches), so reuse is off: 0% reuse, image 10% partial / 90% cold on test, text 100% cold.
  Notional saving is therefore ₹0 (assumption: ₹0.14 per avoided Stage 2 call, ember's average).
- EXPLAIN ANALYZE (`reports/template_lookup_explain.txt`): at 149 rows the planner chooses
  Seq Scan + top-N heapsort for both embeddings (estimated cost ~51 vs ~162-210 for the HNSW
  scan); forcing the index works and both run in well under 1 ms. Statistics matter: before
  ANALYZE, the planner thought the embedding columns were empty or knew nothing about them.
- Next: needs a dataset with repeated templates (real clinic scans) before reuse can be turned
  on; field regions per template would let stages 1/2 read crops.

### Phase 4b (Stage A wired in + robustness): result, 2026-12-25

Wiring: `prepare` / `run_document` take `memory=` (anything with `lookup(png)` and
`fields(template_id)`, e.g. `TemplateMemory`) and `pick=` (a person choosing among the top 3).
After Stage 0, `choose_template` decides: reuse -> the stored template's fields; partial -> the
person's pick, or today's fields if nobody picks; cold -> today's fields. A lookup error, a
template with no fields, a pick outside the candidates or an unreadable page also fall back to
today's fields. The decision (`DocumentRun.template`) keeps zone, distance and top 3 for the
audit. Stored FUNSD templates have no label boxes, so a reused template sends every field to
Stage 2 (OCR has no box to read from) until templates store field regions.

Robustness (`scripts/run_robustness_eval.py`, notes ch 35): 40 train forms x 3 OpenCV copies
(rotate +-3 deg, Gaussian blur sigma 1.5, noise sigma 25, JPEG q=40, scale 0.7; 24 per type),
each through Stage 0 and queried against the 149-form memory. True match = the source form
(plus Jaccard >= 0.8 partners).
- Image: hit@1 = 1.00 for every type. Median distance to the true match: rotate 0.001 (Stage 0
  deskews it back), jpeg 0.002, scale 0.004, blur 0.032, noise 0.041; the median nearest wrong
  form is 0.058-0.094. Blur and noise push the true match up to ~0.05-0.10, which overlaps the
  closest wrong forms seen elsewhere (min 0.035), though within each query the source still won.
- Text (OCR words): hit@1 0.43, hit@3 0.60; blur and scale hurt most (OCR loses words).
- Reuse threshold re-picked on the copies of 20 forms: image <= 0.0538 (60/60 correct); on the
  other 20 forms it reuses 54 of 60 copies, all correct. Text <= 0.361: 5 of 10 correct.
- Cross-check: the same image threshold on Phase 4's leave-one-out queries (different forms)
  would reuse 45 forms and only 8 are right (precision 0.18). Copies of the same page are much
  easier than a new fill of the same layout, so `cascade.yaml` keeps reuse off. The 0.0538
  number holds for "the same page scanned again", not for "a new form of a known layout".
- 3 of the 24 blurred copies fail Stage 0's blur check; in the cascade they would skip Stage A.

### Phase 5 (CI/CD), 2026-12-25

Pipeline details: `docs/ci-cd.md`. CI = lint -> test (Postgres + pgvector service, Tesseract,
migrations) -> eval-gate (`scripts/smoke_eval.py`: the full cascade on 10 FUNSD test forms with
Stage 2 replayed from recordings in `tests/fixtures/recorded/`; fails below the accuracy floor or
when ₹ per correct document rises > 10% over `reports/baseline.json`; the 0.95 floor is reported as
a target until a model meets it on validation). CD = build the API image on
every push to main and push it to ghcr.io as `:<sha>` and `:latest`.

Replay is keyed by form + prompt + model + params, not by image bytes (PNG bytes can differ
between OpenCV builds), and any miss is an error, never a live call. It works because Stage 1
accepts nothing at 0.90 on FUNSD, so the Stage 2 field list does not depend on Tesseract's exact
output; if OCR ever starts accepting fields, a small OCR change will show up as a replay miss.

Smoke accuracy is 0.886 < 0.95 (31 of 35 accepted fields right), matching the full test split, so
the target shows ❌ while the gate itself guards against regressions (docs/ci-cd.md explains why).

Deploy: push vs pull.
- Push deploy: CI connects to the server (SSH key or cloud credentials stored as a GitHub
  secret) and runs the deploy. Fast feedback in one place, but GitHub then holds a key into the
  box, and the box must be reachable from the internet on that port.
- Pull deploy (chosen): CI only publishes an image; the box fetches it (`scripts/deploy.sh`, at
  boot via `deploy/formlens-deploy.service`, or by hand). No inbound access and no box credentials
  in GitHub; fits a box that shuts down nightly and gets a new IP on boot. Cost: a deploy happens
  when the box pulls, not the moment main changes, and CI can't see whether the deploy worked
  (the health check runs on the box). Rollback = deploy an older `:<sha>` tag.

### Phase 6 (normaliser, refit, gold audit), 2026-12-25

Normaliser (`app/cascade/normalize.py`), from the error analysis: spaces beside a thousands
separator ("58 ,000"), a space as a thousands separator ("21 017", "$100 600"), spaces as date
separators ("11 18 83"), and a missing letter-digit space ("March3"). Not added: a digits-only
date rule ("11/1381"), and "." stays distinct from "," (311.455 is not 311,455). A number read
only through the space rule ("642 149") still matches the same text written another way ("642-149",
an ID), but never a different number. Across all 2,022 cached Stage 2 answers, 18 comparisons
became matches and 2 stopped matching: both are the model writing "," for a decimal point
("-14,165,00" for "-14, 165. 00"), which the old punctuation stripping had let through.

Refit (cache only, 0 calls): OCR raw accuracy 31.4%, ECE on test 0.285 -> 0.083. Vision
calibration now pools ember's raw 0.98/0.99 at 0.907/0.938, so 0.85 and 0.90 accept the same
179 validation fields at 0.927. No threshold meets 0.95 on validation, so the floor stays a
reported target. (The 0.980 at 0.90 estimated by rescoring alone did not survive the refit.)

Gold audit: `data/funsd_errata.csv`, 21 corrected gold values (typos, wrong links, ambiguous),
each with the evidence from the scan. Every report shows "official FUNSD" (headline, and the only
score used to choose thresholds, models or gate CI) and "audited". The audit only checked
machine-accepted fields where the model disagreed, so the audited score is biased upward. Audited,
validation reaches 0.989 at 0.85, which is a statement about FUNSD's gold, not a reason to pick a
threshold.

### Phase 7 (MLflow, eval matrix, consistency, validation pack, skill), 2026-12-25

- **MLflow:** one experiment, `formlens-cascade`. Each script run is a parent run, with nested
  child runs per stage and per matrix row. The same params go on every run: model, thresholds,
  normaliser version, calibration versions, git SHA, dataset checksum, split. The eval matrix is
  built from these runs, so a number cannot drift away from the run that produced it.
- **Calibrators:** they are now registry versions. Everything loads `@champion`, and the vision
  calibrator is registered only when it changes. Re-fitting reproduced the phase-6 calibrators
  exactly: the fixture JSONs are byte-identical.
- **Consistency:** run live once (₹6.84, 40 calls, the only paid step). The values are stable
  (97.0% the same), but the model's raw confidence is not (34.8% identical). 68 of 540 fields
  switched routing, and accepted accuracy moved 0.927 → 0.949. Consequence: a floor decision
  made from a single run near 0.95 is not reliable. When the floor becomes a hard gate, require a
  margin above it, or several runs.
- **Review API (`/documents`):** the first non-eval runner. Final means machine-accepted or
  reviewed by a named person. Anything else is a suggestion with a reason. (Removed in v1.1.0: BatchWatch
  reviews matches through `/matches` instead, `docs/reviewer-guide.md`.)
- **Validation pack:** requirements R1–R15 in YAML (re-numbered for BatchWatch in v1.1.0: the engine is now R1–R2, R6–R14, R29–R30), with traceability generated from a pytest
  junit file. CI fails if a requirement names a missing or failing test. R2 (the floor) is
  recorded as not met.

Open questions: which OCR engine; whether confirmed templates should store field regions
(bounding boxes) so stages 1 and 2 can read crops; human review cost per field in INR.
