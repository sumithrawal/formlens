## Photo type: A / B / C on the **synthetic** test split (n = 80 images, 40 groups; manifest `reports/photo_type/manifest_synthetic.csv`)

| method | macro F1 | accuracy | recall bill | recall strip | recall carton | recall other | ECE before | ECE after (T) | asked the user | routed right | p50 / p90 ms | size MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A CLIP zero-shot | 0.442 [0.307–0.562] (n=80) | 0.475 [0.350–0.600] (n=80) | 1.000 [1.000–1.000] (n=20) | 0.400 [0.200–0.600] (n=20) | 0.250 [0.062–0.500] (n=20) | 0.250 [0.000–0.545] (n=20) | 0.285 [0.192–0.386] (n=80) | 0.148 [0.084–0.248] (n=80) (T=2.41) | 0.713 [0.575–0.838] (n=80) | 0.870 [0.625–1.000] (n=23) | 149.0 / 174.4 (n=80) | 0.01 + CLIP 606.7 |
| B CLIP + logistic regression | 1.000 [1.000–1.000] (n=80) | 1.000 [1.000–1.000] (n=80) | 1.000 [1.000–1.000] (n=20) | 1.000 [1.000–1.000] (n=20) | 1.000 [1.000–1.000] (n=20) | 1.000 [1.000–1.000] (n=20) | 0.019 [0.011–0.031] (n=80) | 0.019 [0.011–0.031] (n=80) (T=1.00) | 0.250 [0.125–0.375] (n=80) | 1.000 [1.000–1.000] (n=60) | 154.9 / 180.4 (n=80) | 0.01 + CLIP 606.7 |
| C MobileNetV3-small fine-tuned **(candidate)** | 1.000 [1.000–1.000] (n=80) | 1.000 [1.000–1.000] (n=80) | 1.000 [1.000–1.000] (n=20) | 1.000 [1.000–1.000] (n=20) | 1.000 [1.000–1.000] (n=20) | 1.000 [1.000–1.000] (n=20) | 0.000 [0.000–0.000] (n=80) | 0.000 [0.000–0.000] (n=80) (T=1.00) | 0.250 [0.125–0.375] (n=80) | 1.000 [1.000–1.000] (n=60) | 25.1 / 28.0 (n=80) | 6.22 |

Data tag **synthetic** on every number; 95% bootstrap intervals over groups (1000 resamples, seed 11), n = images. Chosen on validation (n = 80): temperature, threshold (routed photos >= 95% right), B's C, C's epoch, and the candidate (validation macro F1).

Paired test macro-F1 difference vs B (promotion rule 1 needs >= +0.03 and the interval above 0): A - B = -0.558 [-0.693–-0.438] (n=80); C - B = 0.000 [0.000–0.000] (n=80)

**A confusion matrix (test; rows = truth, columns = guess; bill, strip, carton, other)**

| truth \ guess | bill | strip | carton | other |
|---|---:|---:|---:|---:|
| bill | 20 | 0 | 0 | 0 |
| strip | 6 | 8 | 6 | 0 |
| carton | 11 | 4 | 5 | 0 |
| other | 6 | 2 | 7 | 5 |

Validation macro F1 0.545; threshold 0.791; prompts: {"bill": ["a photo of a pharmacy bill", "a photo of a printed chemist's invoice listing medicines"], "strip": ["a photo of a foil blister strip of tablets", "a close-up photo of a medicine blister pack"], "carton": ["a photo of a medicine carton box", "a photo of a cardboard box of tablets"], "other": ["a photo of a shop or restaurant receipt", "a photo of a page of text", "a photo of a random scene"]}

**B confusion matrix (test; rows = truth, columns = guess; bill, strip, carton, other)**

| truth \ guess | bill | strip | carton | other |
|---|---:|---:|---:|---:|
| bill | 20 | 0 | 0 | 0 |
| strip | 0 | 20 | 0 | 0 |
| carton | 0 | 0 | 20 | 0 |
| other | 0 | 0 | 0 | 20 |

Validation macro F1 1.000; threshold 0.686; logistic regression C=100.0 (chosen on validation); validation had no errors, so T kept at 1 (nothing to calibrate on)

**C confusion matrix (test; rows = truth, columns = guess; bill, strip, carton, other)**

| truth \ guess | bill | strip | carton | other |
|---|---:|---:|---:|---:|
| bill | 20 | 0 | 0 | 0 |
| strip | 0 | 20 | 0 | 0 |
| carton | 0 | 0 | 20 | 0 |
| other | 0 | 0 | 0 | 20 |

Validation macro F1 1.000; threshold 1.000; best epoch 17 of 22 (early stopping on validation loss, patience 5); validation had no errors, so T kept at 1 (nothing to calibrate on)
