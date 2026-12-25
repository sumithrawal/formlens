# Known limitations

> Validation-style documentation, not a GAMP 5 / Part 11 compliance claim.

Each item says what it affects and where the evidence is.

## Not met

- **Accuracy floor (R2).** Best validation accuracy of machine-accepted fields is 0.927 (test
  0.921) against the official FUNSD gold; the target is 0.95. No threshold is chosen. The audited
  gold gives 0.989, but only fields where the model disagreed were checked, so it is biased upward
  and is not used for any decision. (`reports/eval_matrix.md`)

## Measured, and worth knowing

- **Stage 2 is not fully repeatable.** Sending the same 40 validation forms again (temperature 0,
  cache bypassed) gave the same value for 97.0% of fields, but the same self-reported confidence
  for only 34.8%. As a result, 68 of 540 fields switched between machine-accepted and person, and
  accepted-field accuracy moved from 0.927 to 0.949. Threshold choices near the floor are within
  this noise. (`reports/consistency.md`)
- **OCR is weak on FUNSD.** Tesseract reads 31.4% of fields correctly; after calibration, nothing
  reaches the OCR threshold, so Stage 2 or a person handles every field. (`reports/ocr_threshold_table.csv`)
- **Cost saving is small.** At the best threshold, cost per correct document is about 7% below
  having a person type everything (₹9.63 vs ₹10.35 on test). The larger effect is 28% fewer
  fields for a person to read.
- **Template memory rarely helps on FUNSD.** Only 3 of 50 test forms have a true match, so its test
  hit@3 of 1.000 rests on 3 forms. (`reports/template_memory_results.csv`)

## Not built or not measured

- **No authentication or roles.** The API trusts the `reviewer` name it is given. Anyone who can
  reach the API can record a review. Run it on localhost or behind an authenticating proxy only.
- **No electronic signatures, retention policy or backup** for the audit trail. Append-only is
  enforced by how the code writes, not by database permissions on `extraction_attempts`.
- **The agent skill was tested once, by hand.** A fresh agent with only the skill, its examples
  and the case inputs passed 5 of 5 cases (2026-12-25). Five cases and one run are a small sample,
  and CI checks only the grader and the examples, not an agent.
- **Latency.** Stage 2 latency is from one live run (median 9.6 s per form, p90 26.1 s). The
  evals replay Stage 2 from a cache, so they do not measure it.
- **One benchmark, one model.** All results are FUNSD with `meta/muse-ember-1.1`. Other models in
  `cascade.yaml` were not run.
- **Human accuracy is assumed, not measured.** The all-human baseline and the routing costs treat
  a person as always right.
