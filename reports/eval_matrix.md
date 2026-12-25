# Evaluation matrix

Built by `python -m scripts.build_eval_matrix` from MLflow experiment `formlens-cascade`, newest child run per row. Model: `meta/muse-ember-1.1`.

No row meets the 0.95 accuracy floor on validation, so no threshold is chosen; the full cascade row uses the most accurate validation threshold.

## Validation

| Row | Official accuracy | Audited accuracy* | % auto-accepted | ₹/doc | ₹/correct doc | ECE | hit@3 | Median latency (s/doc) | Consistency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| OCR-only | – | – | 0.0% | 11.21 | 11.21 | 0.013 | – | 1.2 | – |
| meta/muse-ember-1.1 @ 0.50 | 0.826 | 0.852 | 80.0% | 2.42 | 8.08 | 0.052 | – | 10.9 | 97.0% |
| meta/muse-ember-1.1 @ 0.55 | 0.826 | 0.852 | 80.0% | 2.42 | 8.08 | 0.052 | – | 10.9 | 97.0% |
| meta/muse-ember-1.1 @ 0.60 | 0.837 | 0.863 | 78.5% | 2.59 | 8.63 | 0.052 | – | 10.9 | 97.0% |
| meta/muse-ember-1.1 @ 0.65 | 0.885 | 0.918 | 61.3% | 4.52 | 8.61 | 0.052 | – | 10.9 | 97.0% |
| meta/muse-ember-1.1 @ 0.70 | 0.894 | 0.928 | 59.4% | 4.73 | 9.00 | 0.052 | – | 10.9 | 97.0% |
| meta/muse-ember-1.1 @ 0.75 | 0.894 | 0.928 | 59.4% | 4.73 | 9.00 | 0.052 | – | 10.9 | 97.0% |
| meta/muse-ember-1.1 @ 0.80 | 0.922 | 0.973 | 40.6% | 6.84 | 10.53 | 0.052 | – | 10.9 | 97.0% |
| meta/muse-ember-1.1 @ 0.85 | 0.927 | 0.989 | 33.1% | 7.67 | 10.58 | 0.052 | – | 10.9 | 97.0% |
| meta/muse-ember-1.1 @ 0.90 | 0.927 | 0.989 | 33.1% | 7.67 | 10.58 | 0.052 | – | 10.9 | 97.0% |
| meta/muse-ember-1.1 @ 0.95 | – | – | 0.0% | 11.39 | 11.39 | 0.052 | – | 10.9 | 97.0% |
| meta/muse-ember-1.1 @ 0.97 | – | – | 0.0% | 11.39 | 11.39 | 0.052 | – | 10.9 | 97.0% |
| meta/muse-ember-1.1 @ 0.99 | – | – | 0.0% | 11.39 | 11.39 | 0.052 | – | 10.9 | 97.0% |
| Full cascade @ 0.85: best on validation, floor not met | 0.927 | 0.989 | 33.1% | 7.67 | 10.58 | 0.052 | 0.765 | 10.9 | 97.0% |
| All-human baseline | – | – | 0.0% | 11.21 | 11.21 | – | – | – | – |
| Stage A image | – | – | – | – | – | – | 0.765 | – | – |
| Stage A text | – | – | – | – | – | – | 0.706 | – | – |

## Test

| Row | Official accuracy | Audited accuracy* | % auto-accepted | ₹/doc | ₹/correct doc | ECE | hit@3 | Median latency (s/doc) | Consistency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| OCR-only | – | – | 0.0% | 10.35 | 10.35 | 0.083 | – | 1.1 | – |
| meta/muse-ember-1.1 @ 0.50 | 0.795 | 0.812 | 92.5% | 0.92 | 4.33 | 0.049 | – | 10.7 | – |
| meta/muse-ember-1.1 @ 0.55 | 0.795 | 0.812 | 92.5% | 0.92 | 4.33 | 0.049 | – | 10.7 | – |
| meta/muse-ember-1.1 @ 0.60 | 0.811 | 0.828 | 90.1% | 1.17 | 4.57 | 0.049 | – | 10.7 | – |
| meta/muse-ember-1.1 @ 0.65 | 0.868 | 0.890 | 69.8% | 3.27 | 7.32 | 0.049 | – | 10.7 | – |
| meta/muse-ember-1.1 @ 0.70 | 0.889 | 0.913 | 64.9% | 3.78 | 7.11 | 0.049 | – | 10.7 | – |
| meta/muse-ember-1.1 @ 0.75 | 0.889 | 0.913 | 64.9% | 3.78 | 7.11 | 0.049 | – | 10.7 | – |
| meta/muse-ember-1.1 @ 0.80 | 0.917 | 0.954 | 41.0% | 6.25 | 8.64 | 0.049 | – | 10.7 | – |
| meta/muse-ember-1.1 @ 0.85 | 0.921 | 0.976 | 28.2% | 7.58 | 9.63 | 0.049 | – | 10.7 | – |
| meta/muse-ember-1.1 @ 0.90 | 0.921 | 0.976 | 28.2% | 7.58 | 9.63 | 0.049 | – | 10.7 | – |
| meta/muse-ember-1.1 @ 0.95 | – | – | 0.0% | 10.49 | 10.49 | 0.049 | – | 10.7 | – |
| meta/muse-ember-1.1 @ 0.97 | – | – | 0.0% | 10.49 | 10.49 | 0.049 | – | 10.7 | – |
| meta/muse-ember-1.1 @ 0.99 | – | – | 0.0% | 10.49 | 10.49 | 0.049 | – | 10.7 | – |
| Full cascade @ 0.85: best on validation, floor not met | 0.921 | 0.976 | 28.2% | 7.58 | 9.63 | 0.049 | 1.000 | 10.7 | – |
| All-human baseline | – | – | 0.0% | 10.35 | 10.35 | – | – | – | – |
| Stage A image | – | – | – | – | – | – | 1.000 | – | – |
| Stage A text | – | – | – | – | – | – | 0.000 | – | – |

## Notes

- Official accuracy: accepted-field accuracy against the FUNSD gold; it decides every threshold.
  *Audited: with `data/funsd_errata.csv` applied; biased upward, because only fields where the
  model disagreed with the gold were checked. Report only.
- A row's fields not accepted by a machine go to a person at ₹0.83/field (assumption: ₹300/hour,
  ~10 s/field), counted in ₹/doc. The all-human row assumes a person is always right (not measured),
  so it has no accuracy. ₹ are notional (list price), whether or not the answer was cached.
- ECE: expected calibration error of the confidences that row's deciding stage uses (OCR rows: OCR;
  model rows: Stage 2). OCR calibration is fitted on all train forms, so its validation ECE is
  in-sample. hit@3: Stage A template memory; the full cascade row shows the chosen (image) memory.
  FUNSD rarely repeats a layout: 17 of 149 validation and 3 of 50 test forms have a true match,
  so test hit@3 rests on 3 forms.
- Latency: Stage 0+1 measured in the eval run, plus the Stage 2 median measured once, live, in
  the consistency run (the evals answer Stage 2 from the cache, which takes no time).
- Consistency: share of fields with the same value when the 40 validation forms were sent again
  with the cache bypassed (temperature 0). Measured once, on validation.
- Thresholds at or above 0.95 accept nothing from the model: everything goes to a person.

Source runs' git SHAs: `5b8e3972025d`. Per-cell run ids: the CSV.
