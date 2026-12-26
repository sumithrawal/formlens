# BatchWatch

[![CI](https://github.com/sumithrawal/batchwatch/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/sumithrawal/batchwatch/actions/workflows/ci.yml)

India's drug regulator (CDSCO) publishes a list every month of medicines that state and central labs found Not
of Standard Quality (NSQ) or spurious, identified by product and batch number. To use it, a household has to find
the list, then compare the batch printed on each strip or bill by hand. People do this once, if at all, and nobody
goes back to check last month's purchases against this month's list. BatchWatch does that comparison and keeps
doing it.

## What it does

1. Fetches the CDSCO lists (portal and monthly PDFs, optionally Maharashtra FDA) to this box and loads them into Postgres.
2. Reads a photo of a bill, strip or carton, or a PDF invoice: QR code first, then OCR. The batch, product and expiry go into one row per medicine, with patient and doctor names redacted.
3. Matches every purchase against every listed batch, allowing for one likely OCR misread. It proposes strong, possible and weak matches, with reasons.
4. Re-checks all past purchases whenever a new list arrives.
5. Sends every match to a person, who confirms or rejects it on an append-only record.

> **Intended use / not for** ([docs/intended-use.md](docs/intended-use.md))
>
> - It flags possible matches for a person to confirm. It decides nothing by itself.
> - It is not medical advice. Don't stop a prescribed medicine on your own; show the match to your pharmacist or doctor.
> - It is not proof that a pack is genuine. No match only means the batch read is not on the lists loaded so far,
>   and a copied QR code still scans.
> - It is not proof that a pack is affected. A match is about the batch as read, and look-alike characters (O/0, I/1)
>   can make an unlisted batch read as a listed one.

## Headline numbers

All from [reports/batchwatch_matrix.md](reports/batchwatch_matrix.md), built from MLflow. Brackets are 95% bootstrap
intervals (1,000 resamples, fixed seed); n is the denominator. Data tags: **real** = the real lists; **planted** =
real alert rows turned into purchases with a known answer; **synthetic** = drawn images. Tags are never averaged
together. Most numbers below are planted or synthetic: no real photos are labelled yet.

| what | number | tag, n |
|---|---|---|
| Alert parsing: PDF batches also on the portal for the same month | 0.996 [0.993–0.999] | real, n=1,645 PDF batches |
| Matching recall, strong + possible (max_cost 0.25, test split) | 0.916 [0.907–0.925] | planted, n=3,612 positives |
| Matching false alarms per 100 clean purchases (test) | 0.09 [0.02–0.15] | planted, n=8,014 negatives |
| End to end, positives **silently missed** (read, stored, nothing said) | **0.063 [0.038–0.091]** | planted, n=300 positives (717 images) |
| End to end, positives asked to retake the photo (`needs_retake`) | 0.620 [0.559–0.679] | planted, n=300 |
| End to end, positives caught (strong or possible) | 0.317 [0.263–0.374] | planted, n=300 |
| End to end, false alarms per 100 clean purchases | 2.25 [1.19–3.47]; the hard negatives are adversarial by design (unlisted batches two look-alike characters from a listed one); the real-world rate is unknown until real data exists | planted, n=667 negatives |
| Freshness, our delay (fetch → re-check of past purchases), median | 0.31 days | real, n=9,537 rows |
| Freshness, regulator lag (alert month → first seen), median | 54.9 days, an upper bound from one month | real, n=1 month |
| Cost per purchase | ₹0 (Stage 2 vision model off) | – |

- Silently missed is the safety number: a missed positive that nobody is told about. A `needs_retake` is not
  silent, because `POST /purchases` returns the blur score and what to do, and stores nothing.
- The 15 end-to-end false alarms all have one cause. Each was a planted unlisted batch that differs from a listed
  one by two look-alike characters. Tesseract read one look-alike letter back as its digit (O→0, I→1, S→5), which
  left the read one cheap swap away from the listed batch: 13 became "possible". In 2, both swaps were read back,
  so the read was the listed batch itself: "strong". There were 0 false alarms from the other negative kinds and 0
  from OCR ghost rows. It is not a code bug ([docs/batchwatch-evals.md](docs/batchwatch-evals.md)).
- Pending (real photos not labelled yet). These rows say "pending" with the command that fills them:
  - purchase reading: `python -m scripts.label_purchases && python -m scripts.run_purchase_eval`
  - end to end: `python -m scripts.label_purchases && python -m scripts.run_e2e_eval --photos data/photos`
  - photo type: `python -m scripts.train_photo_type --tag real`

## Findings

- Batch alone is not an identity. 243 batch numbers appear on the lists for different products from different
  makers [real]. So matching uses batch and product together: an exact batch with a clearly different product is
  only "weak", and the default review queue leaves weak matches out.
- Confusion-weighted edit distance beats trigram similarity for batches [planted, test split]:
  - Confusion-weighted cost (0/O, 1/I/L, 5/S, 8/B, 2/Z, 6/G cost 0.25, at most one such swap): recall 0.916 at
    0.09 false alarms per 100.
  - Trigram similarity at its best setting under the same budget: recall 0.674 at 0.34 per 100.
  - Trigram loosened to reach recall 0.938: 30.58 false alarms per 100.
  - The reason: one misread character in a 7-character batch destroys about half its trigrams.
- Two cheap swaps (max_cost 0.5) were tested and rejected. It gives 21.86 false alarms per 100 against 0.12 on
  validation [planted], because it flags 99.4% of unlisted batches that are two look-alike characters from a
  listed one.
- Maharashtra lists rows the national portal doesn't [real]. 95 Maharashtra rows are not on the national
  portal (119 of its 213 NSQ batches are); 41 of the 95 were made from September 2025 on, probably not published nationally yet.
- The blur check dominates end-to-end loss, but mostly as retakes, not silent misses [planted]. Of 300
  positives, 186 were rejected as too blurry (needs retake) and 19 were silently missed: 10 with no batch found,
  9 misread beyond one swap. The threshold is untuned, and is not tuned on drawn images.
- Photo type: pipeline check on synthetic data (n=80); not a performance result; the model runs in shadow mode
  (the type the user declares wins, and the model's guess is only logged). C (MobileNetV3-small) is the candidate
  for practical reasons. C and B (CLIP + logistic regression) both scored macro F1 1.000 and tied on validation;
  C is 6.2 MB and runs in 25 ms (p50), while B needs CLIP, which is 607 MB, is not in the API image, and takes
  155 ms. A (CLIP zero-shot) scored 0.442. Drawn classes are easy. Promotion needs real photos and the rule
  written in advance in
  [docs/photo-type.md](docs/photo-type.md): beat B by 0.03 macro F1 with the interval above 0.

## How it fits together

```mermaid
flowchart LR
  L[CDSCO portal, CDSCO PDFs, Maharashtra FDA] -->|fetch_alerts, load_alerts| QA[(quality_alerts)]
  P[photo or PDF] --> PT[photo type: shadow mode, logs a guess]
  PT --> QR[QR code first]
  QR --> S0{Stage 0: blur check}
  S0 -->|too blurry| RT[needs_retake: nothing stored]
  S0 --> C[cascade: Stage A template, Stage 1 OCR; Stage 2 off]
  C --> PU[(purchases: redacted, no names)]
  PU --> M[matcher: both directions, watermarks]
  QA --> M
  M --> MA[(matches: strong / possible / weak)]
  MA --> H[person confirms or rejects, with a reason]
  H --> E[(match_events: append-only)]
```

## Engine benchmark: the FormLens cascade

BatchWatch reads purchases with the extraction cascade built first on FUNSD, a public set of 199 scanned business
forms: Stage 0 clean-up, Stage A template memory (CLIP in pgvector), Stage 1 Tesseract with calibration, Stage 2
a vision model, then a person. On FUNSD:

- Fields accepted without a person are right 0.927 of the time on validation (test 0.921), against a 0.95 target
  that is **not met**.
- It sends a person 28% fewer fields on test, at ₹9.63 against ₹10.35 per correct document.
- Tesseract alone reads 31.4% of fields correctly.

Details: [docs/DESIGN.md](docs/DESIGN.md), [reports/eval_matrix.md](reports/eval_matrix.md), and
[docs/validation/](docs/validation/README.md) (30 requirements: R1–R2, R6–R14 and R29–R30 the engine; R3–R5 and R15–R28 BatchWatch). For
purchases, Stage 2 is off and confidences are uncalibrated, so nothing on a purchase is machine-accepted: every
match goes to a person.

## Run it locally

```bash
docker compose up -d                          # Postgres 16 + pgvector on 127.0.0.1:5432
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -c constraints.txt
pip install -r requirements-torch.txt         # CPU-only torch + torchvision (photo type)
sudo apt-get install -y tesseract-ocr libzbar0t64
cp .env.example .env                          # keys go here only, never in code or git
python -m scripts.migrate
python -m scripts.demo                        # synthetic list + drawn bill -> match -> confirm -> audit trail
uvicorn app.main:app --reload                 # API docs at http://127.0.0.1:8000/docs
pytest -q && ruff check .
```

The demo uses only the synthetic fixture list, works in a private schema that it drops afterwards, makes no
network calls and costs ₹0. With real lists:

```bash
python -m scripts.fetch_alerts && python -m scripts.load_alerts   # polite, cached in data/alerts/raw/ (git-ignored)
python -m scripts.run_matcher --direction alerts                  # re-check past purchases against new rows
```

API (BatchWatch 1.1.0; these are its only routes):
- `GET /health`.
- `POST /purchases` (a file plus `input_type`: bill | strip | carton | pdf_invoice) returns `read`, `needs_retake`
  or, once a photo-type champion exists, `needs_user_label`. `GET /purchases/{id}` returns one purchase.
- `GET /matches` returns the review queue (strong + possible; `tier=weak` adds weak).
- `GET /matches/{id}` returns a match with both rows and its reasons; `GET /matches/{id}/crop` returns the stored,
  redacted photo; `POST /matches/{id}/decision` takes an actor and a reason.

Reviewing matches: [docs/reviewer-guide.md](docs/reviewer-guide.md) for people, and
[skills/match-review/](skills/match-review/SKILL.md) for an AI agent (it never decides without a person's name and
reason).

Deploy on the box: `scripts/deploy.sh` pulls `ghcr.io/sumithrawal/batchwatch`, migrates, and checks health
([docs/ci-cd.md](docs/ci-cd.md)).

## Run the evals

```bash
python -m scripts.run_alert_evals            # alert parsing + freshness [real]
python -m scripts.run_matching_eval          # planted matching; thresholds on validation, test once
python -m scripts.run_e2e_eval               # rendered planted bills and strips through the whole path (~20 min)
python -m scripts.synth_photo_types && python -m scripts.train_photo_type   # photo type [synthetic]
python -m scripts.build_eval_matrix --batchwatch                            # reports/batchwatch_matrix.{md,csv}
python -m scripts.bw_gate                    # the CI gate, locally (synthetic list only)
```

CI runs lint, tests (475, with Postgres, Tesseract and no network), and two replay gates: the FormLens smoke eval,
and the BatchWatch gate. The BatchWatch gate fails if recall drops more than 0.05, false alarms rise more than 1.0
per 100, or silently missed rises more than 0.05.

## Limits

- No real-photo numbers yet. Drawn bills and strips are an upper bound for phone photos.
- The blur threshold was set on scanned forms and has not been tuned for phone photos.
- Alerts without a batch number (51 of 9,537 rows) are never matched.
- "Strong" means the batch as read equals a listed batch, not that the printed batch does.
- The reviewer is self-declared: there is no login. Run it on localhost only.
- Redaction is a line-prefix rule. A name printed without a label, or misread, is not caught
  ([docs/privacy.md](docs/privacy.md)).
- The monthly fetch timer (`deploy/systemd/batchwatch-alerts.timer`) is written but not enabled.
- Every hazard, with its control and residual risk: [docs/risk.md](docs/risk.md).

## Licence and data permissions

- The repository has no licence file yet, so no rights are granted to others by default.
- PyMuPDF, used for PDF lists and invoices, is AGPL-3.0. That is fine for a private tool on your own box. Offering
  BatchWatch as a service to others would require releasing the source under the AGPL or replacing PyMuPDF.
- CDSCO's content "may not be reproduced partially or fully, without due permission", and Maharashtra FDA asks for
  permission by email. So no downloaded list is in this repository. Tests and CI use 147 invented rows
  (`tests/fixtures/batchwatch/alerts.jsonl`), and this README quotes only counts. Ask CDSCO before any wider use.
- Photos, labels, uploads and lists stay on the box and are git-ignored ([docs/privacy.md](docs/privacy.md)).

History: [CHANGELOG.md](CHANGELOG.md).
