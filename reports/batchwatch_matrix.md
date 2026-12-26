# BatchWatch evaluation matrix

Built by `python -m scripts.build_eval_matrix --batchwatch` from MLflow experiments `batchwatch-*` (newest child run per row and data tag). Data tags are never averaged together: real, planted (real alert rows turned into purchases with a known answer), synthetic (drawn images), generated (image-model images). Brackets: 95% bootstrap interval, 1,000 resamples, fixed seed; n = items in the denominator.

| Row | Data tag | largest n | Metrics [95% CI] (n each) | Cost ₹/item | Latency s/item | Git SHA |
|---|---|---:|---|---:|---:|---|
| alert parsing | real | 9537 | PDF batch also on portal 0.996 [0.993–0.999] (n=1645)<br>expiry parsed 0.996 [0.995–0.997] (n=9345)<br>batch present 0.995 [0.993–0.996] (n=9537) | 0.00 | – | `bb6a1aef2434` |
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
| purchase reading: strip · whatsapp | real | – | pending: no labelled WhatsApp photos (recompressed, metadata stripped): `python -m scripts.label_purchases && python -m scripts.run_purchase_eval` | – | – | – |
| matching | planted | 8014 | recall strong 0.673 [0.659–0.688] (n=3612)<br>recall possible 0.243 [0.229–0.257] (n=3612)<br>recall strong+possible 0.916 [0.907–0.925] (n=3612)<br>recall any tier 0.916 [0.907–0.925] (n=3612)<br>false alarms /100 clean 0.09 [0.02–0.15] (n=8014) | 0.00 | 0.0027 | `bb6a1aef2434` |
| end-to-end: bill | planted | 351 | SILENTLY MISSED 0.041 [0.013–0.076] (n=147)<br>needs retake 0.612 [0.524–0.702] (n=147)<br>caught 0.347 [0.261–0.431] (n=147)<br>recall strong 0.320 [0.236–0.401] (n=147)<br>recall possible 0.027 [0.006–0.058] (n=147)<br>recall strong+possible 0.347 [0.261–0.431] (n=147)<br>recall any tier 0.347 [0.261–0.431] (n=147)<br>false alarms /100 clean 2.56 [1.13–4.30] (n=351) | 0.00 | 1.88 | `bb6a1aef2434` |
| end-to-end: bill | real | – | pending: no real data: `python -m scripts.label_purchases && python -m scripts.run_e2e_eval --photos data/photos` | – | – | – |
| end-to-end: strip | planted | 316 | SILENTLY MISSED 0.085 [0.041–0.133] (n=153)<br>needs retake 0.627 [0.549–0.703] (n=153)<br>caught 0.288 [0.217–0.360] (n=153)<br>recall strong 0.248 [0.181–0.320] (n=153)<br>recall possible 0.039 [0.013–0.072] (n=153)<br>recall strong+possible 0.288 [0.217–0.360] (n=153)<br>recall any tier 0.288 [0.217–0.360] (n=153)<br>false alarms /100 clean 1.90 [0.62–3.45] (n=316) | 0.00 | 2.86 | `bb6a1aef2434` |
| end-to-end: strip | real | – | pending: no real data: `python -m scripts.label_purchases && python -m scripts.run_e2e_eval --photos data/photos` | – | – | – |
| end-to-end: all | planted | 667 | SILENTLY MISSED 0.063 [0.038–0.091] (n=300)<br>needs retake 0.620 [0.559–0.679] (n=300)<br>caught 0.317 [0.263–0.374] (n=300)<br>recall strong 0.283 [0.228–0.338] (n=300)<br>recall possible 0.033 [0.014–0.056] (n=300)<br>recall strong+possible 0.317 [0.263–0.374] (n=300)<br>recall any tier 0.317 [0.263–0.374] (n=300)<br>false alarms /100 clean 2.25 [1.19–3.47] (n=667) | 0.00 | 2.3 | `bb6a1aef2434` |
| end-to-end: all | real | – | pending: no real data: `python -m scripts.label_purchases && python -m scripts.run_e2e_eval --photos data/photos` | – | – | – |
| freshness: our delay | real | 9537 | days fetch→re-check (median) 0.31 [0.31–0.31] (n=9537)<br>alerts re-checked 1.000 [1.000–1.000] (n=9537) | 0.00 | – | `bb6a1aef2434` |
| freshness: regulator lag | real | 1 | days alert month→first seen (median, upper bound) 54.9 [54.9–54.9] (n=1) | – | – | `bb6a1aef2434` |
| photo-type | real | – | pending: no real photos in data/photos/{bill,strip,carton,other}/: `sort photos into data/photos/{bill,strip,carton,other}/ && python -m scripts.train_photo_type --tag real` | – | – | – |
| photo-type | synthetic | 80 | macro F1 1.000 [1.000–1.000] (n=80)<br>asked the user 0.250 [0.125–0.375] (n=80)<br>ECE after T 0.000 [0.000–0.000] (n=80)<br>accuracy 1.000 [1.000–1.000] (n=80)<br>ece_before 0.000 [0.000–0.000] (n=80)<br>recall_bill 1.000 [1.000–1.000] (n=20)<br>recall_carton 1.000 [1.000–1.000] (n=20)<br>recall_other 1.000 [1.000–1.000] (n=20)<br>recall_strip 1.000 [1.000–1.000] (n=20) | 0.00 | 0.0251 | `4e51cc2bc8bd` |
| photo-type | generated | – | skipped: data/photos_synthetic/gemini/ has 26 images and no 'other' class yet: `python -m scripts.train_photo_type --tag generated` | – | – | – |

## Notes

- alert parsing: cross-checks between sources (PDF vs portal, parse rates), not accuracy against a gold label; no hand-labelled gold exists for the lists.
- matching (planted): rows without images, Phase 10 test split, thresholds chosen on validation.
- end-to-end (planted): the same planted rows printed on drawn bills and strips, degraded (blur, rotation, perspective, glare, JPEG), then Stage 0 → OCR → purchases → matcher. Drawn text: an upper bound for photos.
- false alarms /100 clean: strong or possible matches on purchases that are on no list, per 100 such purchases. Recall counts a positive once, at its best tier.
- end-to-end outcomes: every positive is caught (strong/possible, in the default queue), needs retake (Stage 0 rejected the photo and POST /purchases said so) or SILENTLY MISSED (read, stored, nothing said: the safety number). Weak-only matches count as silently missed: the default queue leaves weak out.
- freshness: our delay = fetch → our re-check of past purchases (per alert row); regulator lag = alert month → the first fetch that saw it (per month; an upper bound, the lists carry no publication date; months from the first backfill left out except its newest).
- Cost is 0 everywhere: Stage 2 (paid vision) is off for purchases. Latency: median per item (reading: per upload; matching: matcher seconds per purchase).
- Run ids per cell: the CSV.
