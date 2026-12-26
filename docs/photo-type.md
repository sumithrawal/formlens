# Photo type (Phase 9b): bill / strip / carton / other, in front of the purchase pipeline

A purchase photo goes to one of three readers (bill, strip, carton; `app/purchases/pipeline.py`). The
photo-type classifier guesses which. While it has not been proven on real photos, it decides nothing.

## The promotion rule (written 2026-12-26, before any real-photo result)

The registry model `photo-type` has two aliases. **candidate** = the best method of the latest training
run (shadow mode). **champion** = allowed to route. A candidate becomes champion only after one run on **real**
photos (`--tag real`, test split scored once) where all of these hold:

1. If the candidate is not B (CLIP + logistic regression), its test macro F1 is at least **B's + 0.03**, and the
   95% paired bootstrap interval of the difference (same groups resampled for both) lies above 0.
2. Whatever the method: test macro F1 ≥ **0.90**, and no class recall below **0.85** (lower bound reported).
3. Among photos it would route on its own (bill/strip/carton, confidence ≥ the validation threshold), at least
   **95%** are right on test. Its "asked the user" share is reported next to it, so the price is visible.
4. The test split has ≥ 30 images per class from ≥ 15 groups. Below that the intervals are too wide to rely
   on, and it stays candidate.

Why B is the bar: it reuses Stage A's CLIP, which is already on the box, plus a few KB of head. A new
network has to be clearly better to be worth its own weights and upkeep. 0.03 is about the half-width of
a macro-F1 interval at 30 images per class. A smaller gain could be noise.

Promotion is by hand: `MlflowClient().set_registered_model_alias("photo-type", "champion", <version>)`, then
export that version's files to `models/photo_type/champion/`. Nothing promotes automatically. Synthetic
and generated runs never count.

## Concepts

- **Transfer learning (ch 20-21, PyTorch):** MobileNetV3-small keeps its ImageNet features and gets a new
  4-output head (`nn.Linear`). The whole net is fine-tuned at a small learning rate (AdamW 3e-4). The network
  already knows edges, text and foil; it only learns which mix means which type.
- **Training loop (ch 20):** forward pass → cross-entropy loss → `loss.backward()` → `opt.step()`, in batches
  of 16. `net.eval()` and `torch.no_grad()` for validation, so dropout and batch-norm behave as they do at
  inference.
- **Augmentation, training only (ch 21):** random crop, rotation, colour jitter and grayscale make each epoch
  show slightly different photos. Validation and test use the same fixed resize and centre crop as the API.
  Augmenting them would score a different task.
- **Early stopping:** after every epoch, measure validation loss. Keep the best weights, and stop after 5 epochs
  with no gain. Validation picks the epoch; test never sees training decisions.
- **OpenCV preprocessing (ch 35):** `cv2.imdecode` → BGR→RGB → resize the short side to 256 (`INTER_AREA`) →
  centre-crop 224 → ImageNet mean/std. The same function (`photo_type.to_input`) is used in training and in
  the API, so the two can't drift apart.
- **CLIP zero-shot (A):** compare the image embedding with text embeddings of prompts ("a photo of a foil
  blister strip of tablets"). No training at all: it is the floor any trained model must beat.
- **Linear probe (B):** logistic regression on the 512 CLIP numbers. Training is cheap, and C (the
  regularisation) is chosen on validation.
- **Temperature scaling:** one number T divides the logits. It is fitted on validation to minimise log loss,
  so "0.9 confident" means right about 90% of the time. It never changes which class wins. **ECE** (expected
  calibration error) = the gap between confidence and accuracy, averaged over 10 confidence bins; it is
  reported before and after T.
- **"Ask the user" threshold:** the lowest confidence at which the photos it would route alone are ≥ 95%
  right on validation. Below it, or for "other", the app asks.
- **Shadow mode:** the new model runs on every upload and its guess is logged (`preprocess_steps`, and the
  response's `photo_type`), but the user's declared type is what is used. Later, the logged guesses can be
  compared with what people declared, on real traffic, before the model is allowed to decide. Turning it on
  can't hurt anyone.

## How it runs

- `app/routing/photo_type.py`. Modes come from the exported model directory (`PHOTO_TYPE_DIR`, default
  `models/photo_type/`, git-ignored):
  - `champion/`: routes. "other", low confidence, or a confident guess that disagrees with the declared
    type → `POST /purchases` returns `status: needs_user_label` and stores nothing.
  - only `candidate/`: shadow mode.
  - neither: the declared type wins.
  - A missing or broken model never blocks an upload.
- PDFs skip it: the declared `pdf_invoice` is a file type, not a guess.
- Files: `meta.json` (kind, labels, temperature, threshold, data tag, registry version) + `weights.pt` (torch)
  or `clip.npz` (A/B heads; needs `sentence-transformers` and CLIP's weights, which the API image doesn't have).
  The API reads files, not MLflow.
- Data: `python -m scripts.synth_photo_types` draws 50 items × 2 shots per class into
  `data/photos_synthetic/drawn/` (tag synthetic). "other" = non-medical receipts, plain text pages, random
  scenes. Real photos: `data/photos/{bill,strip,carton,other}/` (tag real). Generated: `data/photos_synthetic/gemini/`.
- Train and evaluate: `python -m scripts.train_photo_type --tag synthetic|generated|real`. Split 60/20/20 by group
  (per label, fixed seed 26), manifest `reports/photo_type/manifest_<tag>.csv` (the real one is git-ignored).
  MLflow experiment `batchwatch-photo-type`: one matrix row per method (`photo-type: A|B|C`) plus `photo-type` for
  the candidate, and a `register` run that logs the pyfunc model, registers `photo-type`, and sets alias
  `candidate`.
- Tests: `tests/test_photo_type.py` uses `tests/fixtures/photo_type/tiny/`, two convolutions with random weights,
  10 KB (`python -m scripts.make_photo_type_fixture`). CI never trains or downloads weights.
- Install: `pip install -r requirements-torch.txt` (CPU index, torch 2.16.0+cpu, torchvision 0.29.2+cpu, pinned).

## First run: synthetic, a pipeline check only (2026-12-26)

`python -m scripts.synth_photo_types && python -m scripts.train_photo_type` on 400 drawn images (50 items × 2 shots ×
4 classes). Test = 80 images in 40 groups (20 per class). Tag **synthetic**; full table in
`reports/photo_type/photo_type_synthetic.md`.

| method (synthetic, test n = 80) | macro F1 | asked the user | ECE before → after | p50 / p90 ms (CPU, 1 image) | size MB |
|---|---|---|---|---|---|
| A CLIP zero-shot | 0.442 [0.307–0.562] | 0.713 | 0.285 → 0.148 (T 2.41) | 155 / 184 | 0.01 + CLIP 607 |
| B CLIP + logistic regression | 1.000 [1.000–1.000] | 0.250 | 0.019 → 0.019 (T 1) | 157 / 187 | 0.01 + CLIP 607 |
| C MobileNetV3-small (candidate) | 1.000 [1.000–1.000] | 0.250 | 0.000 → 0.000 (T 1) | 25 / 28 | 6.2 |

- What it shows: the code runs end to end (split, three methods, temperature, threshold, test once, MLflow,
  registry `photo-type` @candidate). What it does not show: anything about real photos. Drawn classes differ in
  layout and colour far more than real ones, so B and C are perfect, and "asked the user" = 0.25 is just the
  "other" class.
- A: zero-shot calls most strips and cartons "bill". That is the gap the trained models close.
- B and C tie on validation (1.000). The tie goes to C because it is the only one the API image can run (no
  CLIP in the image), and it is 6× faster. Promotion still needs the real-photo rule above.
- With no validation errors, T stays 1: log loss keeps falling as T → 0, so there is nothing to calibrate on.
- API image (`docker build`, local, same Dockerfile apart from the torch layer): 1.35 GB → 2.64 GB on disk
  (+1.29 GB), 360 MB → 632 MB compressed. torch alone is 862 MB installed, with no CUDA packages. The model
  files are not in the image; with none mounted, the router runs in mode "none" (declared type).
