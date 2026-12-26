# BatchWatch evals (Phase 11)

One matrix for every stage, every number with its data tag, an interval and n.

```
alert lists ─ alert parsing (real) ─┐
photos ─ purchase reading (real | synthetic | generated) ─┐
planted rows ─ matching (planted) ────────────────────────┼─> reports/batchwatch_matrix.{md,csv}
planted rows → drawn photos → Stage 0 → OCR → purchases → matcher ─ end-to-end (planted)
matcher_runs ─ freshness (real) ─────────────────────────┘      (python -m scripts.build_eval_matrix --batchwatch)
```

## Data tags

| tag | what | where |
|---|---|---|
| real | from the world: WhatsApp photos, the downloaded alert lists, real matcher runs | `data/photos/`, `quality_alerts` |
| planted | real alert rows turned into purchases whose answer we know | schemas `bw_planted`, `bw_e2e` (dropped) |
| synthetic | invented contents: drawn bills/strips, the CI fixture alert list | `data/photos_synthetic/drawn/`, `tests/fixtures/batchwatch/` |
| generated | pictures made by an image model (Gemini) | `data/photos_synthetic/`, labels `data/labels/generated.jsonl` |

Rule: one number never spans two tags. `app/evals/stats.one_tag()` raises `MixedTagsError`, and
every matrix row is logged with exactly one tag. Generated images look real but are not; mixing them
into "real" would turn a picture of an invented bill into evidence about real bills.

## Intervals

Bootstrap (ch 06 stats): resample the independent units with replacement 1,000 times (seed 11) and
recompute the rate each time; the middle 95% of those rates is the interval. The unit is an image in the
end-to-end eval (items on one bill share its blur), and a purchase or an alert row elsewhere. Rates are
ratio of sums, so a 3-item bill counts as 3 items. Small n shows as a wide interval, not as a footnote.

## End-to-end (`python -m scripts.run_e2e_eval`)

Planted rows from Phase 10 (seed 10, the same validation/test split by batch group; the test split is
reported because the matcher thresholds were chosen on validation). The bill or strip prints the batch
the way a shop would (clean, separators, brand instead of generic, no expiry, the leading zero), and
the real OCR makes the reading mistakes. Half the items go on strips (one per image), half on bills of
1–3 items, mixed with clean purchases and hard negatives (the next batch number, the same number on
another product). Each image gets one condition:

| condition | share | rotation | blur σ (px at 1600 px) | glare blobs | noise σ | JPEG quality |
|---|---:|---:|---:|---:|---:|---:|
| mild | 40% | ±2° | 0.6 | 0 | 3 | 85 |
| moderate | 40% | ±5° | 1.2 | 1 | 5 | 70 |
| harsh | 20% | ±9° | 2.0 | 2 | 8 | 50 |

Every positive has exactly one outcome:

- **caught**: a strong or possible match to its alert, so it is in the default review queue.
- **needs_retake**: Stage 0 rejected the photo. `POST /purchases` answers `status: needs_retake` with the
  blur score and what to do, and stores nothing. The user knows to take the photo again. These images are
  also re-read once with the check off, to show what the threshold costs.
- **silently_missed**: read and stored, with no strong or possible match, so the user is told nothing. This is
  **the headline safety number**, and the gate fails if it rises. Where it was lost:
  - not read: no batch found. OCR ran, but no row with a batch lines up with the item.
  - misread beyond matcher. A batch was read, but it is not within one cheap edit of the listed batch.
  - product mismatch. The batch reached the alert, and the product score kept it from being proposed.
  - weak only. It was proposed as weak, which `GET /matches` leaves out unless `tier=weak`.

`--photos data/photos` runs the same harness on the labelled real photos (tag real). Half the photo
groups (by a hash, so all shots of one item land together) get their own labelled batch and product
planted as an alert row; those are the positives, and the rest are clean purchases. This is the one
command that fills the real end-to-end cells once the photos are labelled.

## Freshness (`python -m scripts.run_alert_evals`)

Two rows, because two different parties cause the delay:

- **Our delay (fetch → re-check)**, per alert row: days from fetching the file to the first finished
  alerts-direction matcher run whose watermark covers the row. This is what we control (the monthly timer).
  It is pending until an alerts-direction run exists.
- **Regulator lag (alert month → publication)**, per alert month: days from the start of the month to the
  first fetch that saw its rows. The lists carry no publication date, so this is an upper bound: the list
  was public by then. Months that arrived with the first backfill only say when the backfill ran, so they
  are left out, except the newest month of that backfill. It gets one value per month once the timer runs.

## The CI gate

`python -m scripts.bw_gate` is the replay gate (CI/CD): the same frozen inputs every run, compared with
`reports/baseline.json["batchwatch"]`. The tolerance and why it was chosen: `docs/ci-cd.md`.

## Spec changes (Phase 11 follow-up, 2026-12-26)

- `POST /purchases` returns `status: needs_retake` (reason blur, blur score, threshold, advice) when Stage 0
  rejects a photo and no QR code was decoded. It stores no row and no image and runs no match. A readable
  upload returns `status: read`.
- End-to-end outcomes are caught / needs_retake / silently_missed, each with an interval. The gate also fails
  on silently_missed rising by more than 0.05.
- Weak-only matches count as silently missed, because the default review queue (strong + possible) leaves weak
  out.
- Freshness is two rows: our delay and regulator lag.
- Planted set: `hard_2swap` negatives (`docs/matching.md`). The planted e2e and CI sets include them too.
- The blur threshold was not tuned.

## Spec changes in Phase 11

- The e2e eval prints only real-world print variations; Phase 10's simulated OCR swaps are left to the
  real OCR.
- "Not read" is split into Stage 0 rejected and no batch found, because they need different fixes:
  photo guidance versus OCR.
- The CI set is tagged **synthetic**, not planted: its alert rows are invented, because the
  regulator lists may not be committed.
- The real end-to-end eval plants the labelled batches of the real photos as alerts. Recalled real
  batches will hardly ever be photographed, so this is the only way to get real end-to-end recall.
- `read_photo` now takes `blur_threshold` from the purchases config (default 100, unchanged), so the
  diagnostic re-read can turn it off.
- The drawn synthetic set moved to `data/photos_synthetic/drawn/`, so it can't mix with the Gemini
  images in `data/photos_synthetic/`.
- `smoke_eval --write-baseline` keeps the `batchwatch` part of `reports/baseline.json`.
- `build_planted_set` is split into `plan()` / `insert()` with a schema argument. With default arguments
  it plants the same rows as in Phase 10.

## First full run (2026-12-26, commit dc4f485)

Matrix: `reports/batchwatch_matrix.md`. End-to-end, 300 test-split alert groups (300 positives, 523 clean
purchases, 616 images), Stage 2 off, ₹0, about 2 s per image:

| input | recall strong+possible | false alarms /100 clean |
|---|---|---|
| bill | 0.329 [0.243–0.428] (n=152) | 0.78 [0.00–1.98] (n=258) |
| strip | 0.277 [0.209–0.351] (n=148) | 0.00 [0.00–0.00] (n=265) |
| all | 0.303 [0.247–0.362] (n=300) | 0.38 [0.00–0.98] (n=523) |

Where the 209 missed positives went: Stage 0 rejected 189, no batch found 7, misread beyond the
matcher 13, product mismatch 0. By condition: mild 0.82 (n=111), moderate 0.00 (n=121), harsh 0.00
(n=68). Stage 0 rejected 389 of 616 images. With the blur check off, 24 of the 189 rejected positives
would have had a batch within the matcher's reach, so the check costs at most 24/300 = 8 points of
recall here. Whether to lower it is a question for real photos, not for drawn ones.

Planted matching without images (Phase 10, reproduced exactly): 0.916 [0.907–0.925] (n=3,612),
0.64 [0.45–0.84] false alarms per 100 (n=6,275).

Freshness: one alerts-direction run so far (2026-12-26). That run re-checked every row 0.31 days after
the files were fetched, and the November 2026 list 55 days after the month began. With one run the
interval has no spread. It gets one value per month once the monthly timer runs.

## Every end-to-end false alarm, inspected (2026-12-26)

Planted test run at `bb6a1ae` (rerun with `--keep`, same numbers): 15 clean purchase rows got a strong or possible
match, the 2.25 per 100 (n = 667) in the matrix. Each one was traced: the image, what OCR read, the listed batch it
matched, and why.

| image | type | printed (planted, unlisted) | OCR read | listed batch matched | tier | why |
|---|---|---|---|---|---|---|
| 58 | strip | TDBZ40O9 | TDBZ4009 | TDB24009 | possible | O read as 0; Z/2 left (cost 0.25) |
| 151 | strip | S-I99/2S | S-199/2S | S-199/25 | possible | I read as 1; S/5 left |
| 233 | strip | CDLAN8OO5 | CDLAN8005 | CDLAN8005 | **strong** | both O read as 0: exact |
| 255 | strip | 8GL25O945 | 8GL250945 | BGL250945 | possible | O→0; 8/B left |
| 261 | strip | TL104AOG0 | TL104A0G0 | TL104A060 (2 rows: PDF + portal) | possible | O→0; G/6 left |
| 287 | strip | 12S0813 | 1250813 | L250813 | possible | S→5; 1/L left |
| 530 | bill | MTZ5O990 | MTZ50990 | MT250990 | possible | O→0; Z/2 left |
| 591 | bill | E1T1I04 | E1T1104 | ELT1104 (2 rows) | possible | I→1; 1/L left |
| 596 | bill | M25800OO1 | M25800001 | M25800001 | **strong** | both O read as 0: exact |
| 597 | bill | 53I-76L | 531-76L | 531-761 | possible | I→1; L/1 left |
| 614 | bill | CLF- 2ZO13 | CLF- 2Z013 | CLF- 22013 | possible | O→0; Z/2 left |
| 666 | bill | CZT-2I0L | CZT-210L | CZT-2101 | possible | I→1; L/1 left |
| 673 | bill | C21F943OL1 | C21F9430L1 | C21F943011 | possible | O→0; L/1 left |
| 685 | bill | NTK-I8O04 | NTK-I8004 | NTK-18004 | possible | O→0; I/1 left |
| 692 | bill | 4O1B3 | 401B3 | 40183 (2 rows) | possible | O→0; B/8 left |

One cause for all 15. Every one is a `hard_2swap` negative: an unlisted batch made from a listed one by turning
two characters into their look-alikes (0→O, 1→I/L, 5→S, 8→B, 2→Z, 6→G), with the same product. Printed in these
fonts, a letter and its digit partner look nearly the same, and Tesseract reads one of them back as the digit (O→0,
I→1, S→5). That leaves the read one cheap swap from the listed batch, so the match is "possible" (13 cases). In 2
cases both swaps were read back, so the read was exactly the listed batch: "strong". All were mild-condition
images. There were 0 false alarms from the other negative kinds (easy, hard_edit, other_product) and 0 from OCR
ghost rows. So the rise from Phase 11's 0.38 per 100 is entirely the new negative kind.

**Not a bug.** Our code does not fold letters into digits (`batch_norm` leaves O/0 and I/1 alone, by design). The
digits came from Tesseract reading glyphs that really are ambiguous. On paper, these "negatives" are
indistinguishable from a listed batch with a misread, and sending them to a person is the intended trade-off: the
same rule catches 0.243 of positives only as "possible". Nothing was changed, nothing was tuned, and the eval was
not re-run, so the matrix stands. The two strong ones are a risk note, not a fix: "strong" means "the batch we
read is the listed batch", not "the printed batch is". See `docs/risk-notes.md`.
