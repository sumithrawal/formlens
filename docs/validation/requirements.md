# Requirements

> Validation-style documentation, not a GAMP 5 / Part 11 compliance claim.

Source: `docs/validation/requirements.yaml` (this file is generated from it). *function*: a behaviour that tests check. *performance*: a measured target, with evidence instead of a unit test.

## R1: Threshold chosen only against the accuracy floor, on validation

*function*. A Stage 2 confidence threshold (and model) is chosen only if machine-accepted fields reach the accuracy floor (0.95) on the validation forms. The test split never influences a choice; with no qualifying threshold, none is chosen.

## R2: Machine-accepted accuracy at least 0.95 (performance target)

*performance*. Fields accepted without a person are correct at least 95% of the time against the official FUNSD gold, on validation (to choose) and test (to report).

**Status:** NOT MET. Best validation accuracy 0.927 (threshold 0.85); test 0.921. Audited gold gives 0.989 / 0.976 but is biased upward and decides nothing. A re-run of the same calls gave 0.949 (consistency).

## R3: Uncertain or failed fields go to a person

*function*. A field whose calibrated confidence is below the threshold, whose reading failed (error, bad JSON, rate limit, missing answer), or whose page is unreadable is routed to a person, never guessed.

## R4: A low-confidence value is never presented or stored as final

*function*. The API returns a below-threshold value only as a suggestion. A field becomes final only by machine acceptance at or above the threshold, or by a review that names the reviewer. The database refuses an accepted attempt with no value or with an error.

## R5: Audit trail for every attempt

*function*. Every stage answer and every human review is stored as its own append-only row in extraction_attempts, with value, calibrated confidence, the routing decision at the time, cost, model and error. Invalid rows (confidence outside 0-1, negative cost, unknown stage, missing document) are refused by the database. The final value is the newest accepted attempt.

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

*function*. Files that are not images are refused; pages too blurred to read are marked unreadable (no reading is attempted); tilted pages are straightened.

## R14: Template memory never changes a value and fails safe

*function*. Stage A only decides which fields to read. Any problem (empty memory, bad pick, error) falls back to the caller's field list; only confirmed templates are used.

## R15: The agent skill follows the review rule

*function*. The form-extraction-review skill never marks a low-confidence field final, never records a review without a person's name, and explains why each open field needs review. Its five eval cases have a deterministic grader.

**Status:** Grader and reference answers tested in CI. Run manually once (2026-12-25) by a fresh agent that saw only SKILL.md, the examples and the case inputs: 5 of 5 cases pass. One run of 5 cases is weak evidence; it is not repeated in CI.
