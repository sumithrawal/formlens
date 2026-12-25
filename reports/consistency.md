# Stage 2 consistency (meta/muse-ember-1.1, temperature 0)

40 validation forms, 540 fields answered in both runs. Run 1: cached answers (the ones every eval uses). Run 2: fresh calls, cache bypassed, run 3b89a724f431.

| Measure | Value |
|---|---|
| Same value after normalisation | 97.0% |
| Same characters | 94.8% |
| Same raw confidence | 34.8% |
| Fields that switch between machine-accepted and person (threshold 0.85) | 68 |
| Raw Stage 2 accuracy, run 1 / run 2 | 0.700 / 0.704 (+0.004) |
| Accepted-field accuracy at 0.85, run 1 / run 2 | 0.927 (179) / 0.949 (157) (+0.022) |
| Live calls / retries | 40 / 0 |
| Cost (notional, list price) | ₹6.84 |
| Stage 2 latency per form, median / p90 | 9.6 s / 26.1 s |

Accuracy uses the official FUNSD gold. Per-field detail: `reports/consistency.csv`.
