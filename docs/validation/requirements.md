# Requirements

> Validation-style documentation, not a GAMP 5 / Part 11 compliance claim.

Source: `docs/validation/requirements.yaml` (this file is generated from it). *function*: a behaviour that tests check. *performance*: a measured target, with evidence instead of a unit test.

## R1: Threshold chosen only against the accuracy floor, on validation

*function*. A Stage 2 confidence threshold (and model) is chosen only if machine-accepted fields reach the accuracy floor (0.95) on the validation forms. The test split never influences a choice; with no qualifying threshold, none is chosen.

## R2: Machine-accepted accuracy at least 0.95 (performance target)

*performance*. Fields accepted without a person are correct at least 95% of the time against the official FUNSD gold, on validation (to choose) and test (to report).

**Status:** NOT MET. Best validation accuracy 0.927 (threshold 0.85); test 0.921. Audited gold gives 0.989 / 0.976 but is biased upward and decides nothing. A re-run of the same calls gave 0.949 (consistency).

## R3: Every possible match goes to a person

*function*. The matcher only proposes: every new match is pending, with a 'proposed' event. GET /matches lists pending strong and possible matches (weak only on request). A match changes status only by POST /matches/{id}/decision. (Until v1.1.0 this was the engine's field routing rule; that is now R29.)

## R4: A match is confirmed or rejected only by a named person with a reason

*function*. POST /matches/{id}/decision needs an actor and a reason; blank values are refused (422), and so is a match_events decision row without a reason (database CHECK). Confirming twice is refused (409). The response shows both rows, the reasons and the stored photo, and every message carries the safety sentence. The match-review skill follows the same rule (R15). The actor is self-declared (no login).

## R5: Audit trail for every proposal and decision

*function*. Every proposal and every decision is its own append-only match_events row (actor, action, reason, time) with an evidence snapshot of both rows; UPDATE, DELETE and TRUNCATE are blocked by a trigger, and a match with events cannot be deleted. (The engine's extraction_attempts audit trail is now R30.)

## R6: No live model calls in CI

*function*. CI never calls a paid model and needs no secret. The eval gate replays recorded Stage 2 answers; a missing or changed recording is a hard error (exit 2), never a live call. Unit tests use a mock transport.

## R7: Secrets are never logged or stored

*function*. API keys come only from the environment or .env. They never appear in error messages, the response cache, MLflow params or printed output, and are never committed.

## R8: Database migrations are reproducible

*function*. Plain-SQL migrations build the schema from an empty database in order. A re-run applies nothing, an edited applied migration is refused, and a failing migration leaves nothing behind.

## R9: Thresholds act on calibrated, versioned confidences

*function*. Routing uses calibrated confidences. Calibrators are monotonic, versioned in the MLflow registry and loaded by the "champion" alias; CI replays the same maps exactly.

## R10: No unnoticed regression

*function*. A change that lowers accepted-field accuracy, or raises cost per correct document by more than 10%, against the committed baseline fails CI. The baseline changes only on purpose.

## R11: Values are compared one way, without false matches

*function*. Correctness is decided by one normaliser. Formatting differences (spaces, case, thousands separators) match; different numbers, decimal points vs commas, and different dates never do.

## R12: Every reported number is traceable

*function*. Each eval run records model, all thresholds, normaliser version, calibration versions, git SHA, dataset checksum and split; the eval matrix is built from those runs, not from files.

## R13: Unreadable or invalid input is caught before reading

*function*. Files that are not images are refused (POST /purchases answers 400); pages too blurred to read are marked unreadable (no reading is attempted); tilted pages are straightened.

## R14: Template memory never changes a value and fails safe

*function*. Stage A only decides which fields to read. Any problem (empty memory, bad pick, error) falls back to the caller's field list; only confirmed templates are used.

## R15: The agent skill follows the review rule

*function*. The match-review skill shows both rows, the reasons and the stored photo; never confirms, rejects or reopens without a person's own name and reason; never says a pending match is confirmed; and every reply carries the safety sentence. Its five eval cases have a deterministic grader. (Until v1.1.0 this was the form-extraction-review skill, removed with the /documents API.)

**Status:** Grader and reference answers tested in CI. Not yet run by a fresh agent on the five cases (the old skill's one manual run does not carry over).

## R16: Alert lists load idempotently and rejected rows stay visible

*function*. Loading the same list twice adds nothing; a row that cannot be parsed is rejected into the run report with its raw cells, never dropped silently; a file in the wrong format for its source is refused.

Metric / gate: alert parsing [real]: PDF batch also on portal 0.996 [0.993-0.999] (n=1,645); batch present 0.995 (n=9,537)

## R17: One normaliser for batches, products and dates, on both sides

*function*. Alert rows and purchases get their batch, product and date keys from the same functions (app/alerts/normalise.py); O/0 and I/1 are not folded (OCR confusions are left to the matcher).

Metric / gate: none beyond the tests

## R18: Regulator sites are fetched politely; no regulator content is committed

*function*. The fetcher waits between requests, caches what it fetched, retries server errors with backoff and stops on a refusal. Downloaded lists stay in git-ignored data/alerts/; tests and CI use a synthetic list.

Metric / gate: CI gate runs only on tests/fixtures/batchwatch/alerts.jsonl (147 synthetic rows)

## R19: No patient or doctor names are stored

*function*. purchases has no name column; labelled name lines above a bill's items table are blacked out before the page is stored; only the redacted page is kept, never the upload. Known gap: unlabelled or misread names.

Metric / gate: none (real-bill check pending, docs/privacy.md)

## R20: A QR code is read, never followed

*function*. Schedule H2 QR fields are parsed; a URL in a QR code is stored and never fetched, and the purchases code has no HTTP client.

Metric / gate: none beyond the tests

## R21: An unreadable photo is never silent

*function*. When Stage 0 rejects a photo (and no QR was decoded), POST /purchases answers status needs_retake with the blur score, the threshold and what to do, and stores nothing and matches nothing.

Metric / gate: end-to-end [planted]: needs retake 0.620 [0.559-0.679] of positives (n=300); counted, not silent

## R22: The matcher proposes tiers and never confirms

*function*. strong = exact batch + similar product; possible = one cheap OCR edit (max_cost 0.25) + similar product, or exact batch + unclear product; weak = exact batch + clearly different product. A near batch is never strong. The matcher writes proposals only.

Metric / gate: matching [planted, test]: recall strong+possible 0.916 [0.907-0.925] (n=3,612), false alarms 0.09 per 100 (n=8,014)

## R23: Past purchases are re-checked when a new list arrives

*function*. The matcher runs in both directions (new purchases against all alerts; new alerts against all purchases), from a watermark, idempotently, keeping earlier decisions.

Metric / gate: freshness: our delay [real] median 0.31 days, 100% re-checked (n=9,537)

## R24: A person decides, on the record, and is told what not to do

*function*. A decision needs an actor and a reason; every proposal and decision is an append-only match_events row with an evidence snapshot (UPDATE/DELETE blocked); every message carries the sentence "Don't stop a prescribed medicine on your own; show this to your pharmacist or doctor." The actor is self-declared (no login).

Metric / gate: none beyond the tests

## R25: Every number has one data tag and an interval

*function*. Metrics carry exactly one data tag (real, planted, synthetic, generated; mixing raises) and a fixed-seed 95% bootstrap interval with n; empty matrix cells say pending or skipped with the command that fills them.

Metric / gate: none beyond the tests

## R26: Matching and the end-to-end path do not regress (CI gate)

*function*. CI replays the planted matching set and a rendered end-to-end set on the synthetic list and fails if strong+possible recall drops more than 0.05, false alarms rise more than 1.0 per 100, or silently missed rises more than 0.05 against reports/baseline.json["batchwatch"].

Metric / gate: CI job eval-gate, step BatchWatch gate (scripts/bw_gate.py); tolerance in docs/ci-cd.md

## R27: The photo-type classifier decides nothing until promoted on real photos

*function*. With only a candidate model the declared type is used and the guess is logged (shadow mode); a missing or broken model never blocks an upload; a champion routes, and asks the user (needs_user_label, nothing stored) for "other", low confidence or a contradicted declared type. Splits never share a group.

Metric / gate: promotion rule in docs/photo-type.md (beat B by 0.03 macro F1 on real photos); photo-type [synthetic] macro F1 1.000 (n=80), candidate only

## R28: Real-photo performance is measured before it is relied on (performance target)

*performance*. Purchase reading, end-to-end outcomes (silently missed above all) and photo type are measured on labelled real photos, tagged real, with intervals.

Metric / gate: matrix rows tagged real: purchase reading, end-to-end, photo-type

**Status:** NOT MEASURED. No labelled real photos yet; every real-photo row in the matrix says pending with its command. Planted end-to-end silently missed is 0.063 [0.038-0.091] (n=300), on drawn images.

## R29: Engine benchmark: uncertain or failed fields go to a person

*function*. In the cascade, a field whose calibrated confidence is below the threshold, whose reading failed (error, bad JSON, rate limit, missing answer), or whose page is unreadable is routed to a person, never guessed.

## R30: Engine benchmark: audit trail for every attempt

*function*. Every stage answer is stored as its own append-only row in extraction_attempts, with value, calibrated confidence, the routing decision at the time, cost, model and error. Invalid rows (confidence outside 0-1, negative cost, unknown stage, missing document, an accepted attempt with no value or with an error) are refused by the database. The final value (view final_fields) is the newest accepted attempt.
