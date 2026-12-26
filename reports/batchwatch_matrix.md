# BatchWatch evaluation matrix

Built by `python -m scripts.build_eval_matrix --batchwatch` from MLflow experiments `batchwatch-*` (newest child run per row and data tag). Data tags are never averaged together: real, planted (real alert rows turned into purchases with a known answer), synthetic (drawn images), generated (image-model images). Brackets: 95% bootstrap interval, 1,000 resamples, fixed seed; n = items in the denominator.

| Row | Data tag | largest n | Metrics [95% CI] (n each) | Cost ₹/item | Latency s/item | Git SHA |
|---|---|---:|---|---:|---:|---|
| alert parsing | real | 9537 | PDF batch also on portal 0.996 [0.993–0.999] (n=1645)<br>expiry parsed 0.996 [0.995–0.997] (n=9345)<br>batch present 0.995 [0.993–0.996] (n=9537) | 0.00 | – | `dc4f485a2fdf` |
| purchase reading: bill | real | – | pending: no real data: `python -m scripts.label_purchases && python -m scripts.run_purchase_eval` | – | – | – |
| purchase reading: bill | synthetic | 44 | batch acc 1.000 [1.000–1.000] (n=44)<br>exp acc 0.932 [0.860–1.000] (n=44)<br>product acc 0.977 [0.923–1.000] (n=44) | 0.00 | 1.76 | `dc4f485a2fdf` |
| purchase reading: bill | generated | – | skipped: no data/labels/generated.jsonl yet: `python -m scripts.run_purchase_eval --generated` | – | – | – |
| purchase reading: strip | real | – | pending: no real data: `python -m scripts.label_purchases && python -m scripts.run_purchase_eval` | – | – | – |
| purchase reading: strip | synthetic | 6 | batch acc 1.000 [1.000–1.000] (n=6)<br>exp acc 1.000 [1.000–1.000] (n=6)<br>product acc 1.000 [1.000–1.000] (n=6) | 0.00 | 1.16 | `dc4f485a2fdf` |
| purchase reading: strip | generated | – | skipped: no data/labels/generated.jsonl yet: `python -m scripts.run_purchase_eval --generated` | – | – | – |
| purchase reading: carton | real | – | pending: no real data: `python -m scripts.label_purchases && python -m scripts.run_purchase_eval` | – | – | – |
| purchase reading: carton | synthetic | 6 | batch acc 1.000 [1.000–1.000] (n=6)<br>exp acc 1.000 [1.000–1.000] (n=6)<br>product acc 1.000 [1.000–1.000] (n=6) | 0.00 | 1.01 | `dc4f485a2fdf` |
| purchase reading: carton | generated | – | skipped: no data/labels/generated.jsonl yet: `python -m scripts.run_purchase_eval --generated` | – | – | – |
| purchase reading: pdf_invoice | real | – | pending: no real data: `python -m scripts.label_purchases && python -m scripts.run_purchase_eval` | – | – | – |
| purchase reading: pdf_invoice | synthetic | 9 | batch acc 1.000 [1.000–1.000] (n=9)<br>exp acc 1.000 [1.000–1.000] (n=9)<br>product acc 1.000 [1.000–1.000] (n=9) | 0.00 | 0.25 | `dc4f485a2fdf` |
| purchase reading: pdf_invoice | generated | – | skipped: no data/labels/generated.jsonl yet: `python -m scripts.run_purchase_eval --generated` | – | – | – |
| matching | planted | 6275 | recall strong 0.673 [0.659–0.688] (n=3612)<br>recall possible 0.243 [0.229–0.257] (n=3612)<br>recall strong+possible 0.916 [0.907–0.925] (n=3612)<br>recall any tier 0.916 [0.907–0.925] (n=3612)<br>false alarms /100 clean 0.64 [0.45–0.84] (n=6275) | 0.00 | 0.0017 | `dc4f485a2fdf` |
| end-to-end: bill | planted | 258 | recall strong 0.316 [0.233–0.406] (n=152)<br>recall possible 0.013 [0.000–0.034] (n=152)<br>recall strong+possible 0.329 [0.243–0.428] (n=152)<br>recall any tier 0.329 [0.243–0.428] (n=152)<br>false alarms /100 clean 0.78 [0.00–1.98] (n=258) | 0.00 | 1.91 | `dc4f485a2fdf` |
| end-to-end: bill | real | – | pending: no real data: `python -m scripts.label_purchases && python -m scripts.run_e2e_eval --photos data/photos` | – | – | – |
| end-to-end: strip | planted | 265 | recall strong 0.236 [0.173–0.311] (n=148)<br>recall possible 0.041 [0.013–0.077] (n=148)<br>recall strong+possible 0.277 [0.209–0.351] (n=148)<br>recall any tier 0.277 [0.209–0.351] (n=148)<br>false alarms /100 clean 0.00 [0.00–0.00] (n=265) | 0.00 | 2.16 | `dc4f485a2fdf` |
| end-to-end: strip | real | – | pending: no real data: `python -m scripts.label_purchases && python -m scripts.run_e2e_eval --photos data/photos` | – | – | – |
| end-to-end: all | planted | 523 | recall strong 0.277 [0.222–0.333] (n=300)<br>recall possible 0.027 [0.010–0.048] (n=300)<br>recall strong+possible 0.303 [0.247–0.362] (n=300)<br>recall any tier 0.303 [0.247–0.362] (n=300)<br>false alarms /100 clean 0.38 [0.00–0.98] (n=523) | 0.00 | 2.08 | `dc4f485a2fdf` |
| end-to-end: all | real | – | pending: no real data: `python -m scripts.label_purchases && python -m scripts.run_e2e_eval --photos data/photos` | – | – | – |
| freshness | real | 9537 | days fetch→re-check (median) 0.31 [0.31–0.31] (n=9537)<br>days alert month→re-check (median) 55.2 [55.2–55.2] (n=308)<br>alerts re-checked 1.000 [1.000–1.000] (n=9537) | 0.00 | – | `dc4f485a2fdf` |
| photo-type | real | – | pending 9b: `Phase 9b (photo-type classifier) is not built yet` | – | – | – |

## Notes

- alert parsing: cross-checks between sources (PDF vs portal, parse rates), not accuracy against a gold label; no hand-labelled gold exists for the lists.
- matching (planted): rows without images, Phase 10 test split, thresholds chosen on validation.
- end-to-end (planted): the same planted rows printed on drawn bills and strips, degraded (blur, rotation, perspective, glare, JPEG), then Stage 0 → OCR → purchases → matcher. Drawn text: an upper bound for photos.
- false alarms /100 clean: strong or possible matches on purchases that are on no list, per 100 such purchases. Recall counts a positive once, at its best tier.
- Cost is 0 everywhere: Stage 2 (paid vision) is off for purchases. Latency: median per item (reading: per upload; matching: matcher seconds per purchase).
- Run ids per cell: the CSV.
