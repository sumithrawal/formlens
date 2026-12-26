# BatchWatch Phase 9: purchases (bills, strips, cartons, PDF invoices)

A photo or PDF of a medicine purchase becomes one `purchases` row per medicine (migration 005). The
`batch_norm` column is the key that a later phase matches against `quality_alerts.batch_norm`. Every
possible match goes to a person: nothing in this phase decides that a medicine is bad.

```
POST /purchases  (file + input_type = bill | strip | carton | pdf_invoice)   GET /purchases/{id}
```
Both are localhost-only and need no login, like the rest of the app. For now the input type comes from the upload; Phase 9b adds a classifier.

## 1. The pipeline (`app/purchases/pipeline.py`)

| step | bill | strip | carton | pdf_invoice |
|---|---|---|---|---|
| clean (EXIF rotate, grey) | yes | yes | yes | (text layer) |
| QR decode, on the cleaned photo | yes | yes | yes | no |
| perspective correction | yes | | | |
| deskew | yes | | yes | |
| highlight masking (glare) | | yes | | |
| CLAHE | | yes | yes | |
| redact patient / doctor lines | yes | | | not stored |
| Stage A pharmacy template | yes (zones off) | | | |
| Stage 1 OCR + rules | header + items table | label panel | label panel | `find_tables` |
| Stage 2 vision | only if `purchases.vision_model` is set (off) | same | same | scanned pages only |

Every step that ran is listed in `purchases.preprocess_steps` (for example `["qr: url (opencv)", "clean",
"deskew 0.50", "clahe"]`), so a bad read can be traced to what was done to the photo. Each Stage 0 step is
switched on per input type in `cascade.yaml` under `purchases.preprocess`.

`read_path` is the path by which the row's batch, the matching key, was read: `qr`, `table` (PDF text
layer), `ocr`, `vision`, or `manual` (no batch was read, so a person must enter it). Per-field paths and
confidences are in `field_confidence`, for example `{"batch": {"path": "ocr", "confidence": 0.91, "calibrated": false}}`.

**Confidences are raw, not calibrated.** There are no labelled purchases to fit a calibrator on yet.
The CLAUDE.md rule "thresholds only mean something on calibrated confidences" applies, so nothing here is
machine-accepted. Every row goes to a person (Phase 12).

### Concepts (with the course chapter)
- **QR decoding (ch 35 OpenCV).** `cv2.QRCodeDetector` finds the three finder squares, warps the code
  flat and decodes it with Reed-Solomon error correction. A decoded payload is therefore either right or
  unread, never "probably right" (QR fields get confidence 1.0). pyzbar (zbar) is the fallback decoder.
- **Perspective correction (ch 35).** Canny edges, then `findContours`, then `approxPolyDP`: the largest convex
  4-cornered contour covering ≥ 20 % of the photo is the paper. `getPerspectiveTransform` +
  `warpPerspective` map its corners to a rectangle, so a bill photographed at an angle reads like a scan.
- **CLAHE (ch 35).** Histogram equalisation done per tile with a clip limit. It raises local contrast
  (faint embossed batch numbers on foil) without blowing out regions that are already bright.
- **Highlight masking (ch 35).** Near-white pixels (≥ 240) on a foil strip are glare. They are dilated into a mask and
  filled from their surroundings (`cv2.inpaint`, Telea), so the OCR does not read glare edges as strokes. If more than 25 %
  of the image is near-white, it is a white background, not glare, and the image is left alone.
- **Table extraction (ch 30 tables).** A PDF invoice from billing software has a text layer, so
  `pymupdf` `find_tables` returns cells directly (`read_path=table`, no OCR). The header row gives each column a
  role (product / batch / exp / qty / mrp). On a bill photo there is no ruling, so the items table is rebuilt from OCR
  words. The line naming ≥ 3 of the columns sets each column's left x, and every word goes to the right-most column
  whose title starts left of it, until a "Total" line.

## 2. QR codes on Indian medicine packs (research)

**What the law requires.** G.S.R. 823(E), 17 Nov 2022, inserted Rule 96(1)(xxiii) and **Schedule H2** into
the Drugs Rules, 1945. From **1 Aug 2023** the top 300 brands listed in Schedule H2 must carry a
barcode or QR code on the primary package label (or, if space is short, on the secondary label), storing or
linking to:

1. unique product identification code (UPIC)
2. proper and generic name of the drug
3. brand name
4. name and address of the manufacturer
5. batch number
6. date of manufacturing
7. date of expiry
8. manufacturing licence number

- Source: IDMA, *FAQs on QR code* (21 Jul 2023), quoting the notification:
  https://idma-assn.org/admin/assets/new-web/pdf/Final%20FAQs%20on%20QR%20code%2021.07.2023.pdf
- **No payload format is prescribed.** The UPIC is "decided by the manufacturer as per their SOP", and the code may store the
  data or link to it. So real codes come in several shapes, and the parser (`app/purchases/qr.py`) handles all of them:
  GS1 element strings (`(01)` GTIN, `(10)` batch, `(11)` mfg YYMMDD, `(17)` expiry YYMMDD, `(21)` serial, bracketed or
  raw with FNC1), `key: value` text, JSON, or a URL.
- **Extension (2026).** G.S.R. 506(E), 22 Jun 2026 (Drugs (Seventh Amendment) Rules, 2026; draft G.S.R. 757(E),
  16 Oct 2025), splits Schedule H2 into Table 1 (the 300 brands) and Table 2. Table 2 adds all vaccines, anticancer and
  NDPS drugs from 1 Jul 2027, and all antimicrobials from 1 Jul 2028. The data elements are unchanged.
  - Sources: the gazette text as reproduced at
    https://thehealthmaster.com/wp-content/uploads/2024/11/GSR-506E-dt-22-06-2026-Notification-regarding-Schedule-H2-drugs-insertion-of-Table-1-and-Table-2-regarding-Vaccines-Antimicrobials-NDPS-and-Anticancer-drugs.pdf
    and a vendor summary at https://acviss.com/schedule-h2-qr-code-2026-pharma-compliance/
  - I did not read this one on egazette.gov.in itself. Check the gazette copy before relying on the dates.
- **What it means for BatchWatch.**
  - Most packs bought today (anything outside the 300 brands, and older stock) have no code, so OCR stays the main path.
  - A pack with a code whose payload has fields gives an error-corrected batch and expiry. A payload counts as "fields" when ≥ 2
    known fields are present, and the QR then wins over OCR for every field it carries.
  - The MRP is not one of the eight elements, so it always comes from the printed label.
- **Note.** A copied QR still scans, so the code is a record of what the maker printed, not proof that the pack is genuine.
- **URLs are never fetched.** Many makers encode a verification URL. It is stored in `purchases.qr_url` and the row is
  read by OCR as usual. No HTTP client is imported anywhere in `app/purchases/` (a test checks this, and another runs
  the pipeline with sockets disabled). Opening a URL from a pack would tell a third party what a household bought, and
  the page could say anything.

## 3. Bills and pharmacy templates

- **Fields.** Header: pharmacy name, drug licence no. (D.L. No.), bill / invoice no., date (day-first, via
  `normalise.parse_bill_date`). Items, one row each: product, batch, expiry, qty, MRP.
- **Stage A (`app/purchases/templates.py`).** A shop prints every bill from the same software, so its layout repeats.
  Each pharmacy's layout is a confirmed template in `form_templates`: dataset `batchwatch-bill`, its CLIP image
  embedding, and the shop's fixed values (name, licence) as field defaults. Lookups only consider bill templates.
  On a `reuse` hit, the template fills the header fields that OCR missed (path `template`).
- **Zones are off** (`purchases.template_memory: {reuse: 0.0, partial: 0.0}`) until real repeat bills are labelled. The
  synthetic result below shows why: CLIP's distances do not separate shops cleanly.
- **Hit rate (synthetic).** 4 shops × 4 bills. The first bill of each shop is registered and the other 12 are looked up.
  Top-1 is the right shop for 11 of 12 (0.917). The largest same-shop distance is 0.129, above the smallest other-shop
  distance of 0.124, so no single threshold separates them. The run is in a rolled-back transaction, so no templates are kept.

## 4. Privacy

- **No name columns.** There is no column for a patient, customer or doctor name. A test fails if one is added.
- **Redaction.** On bills, lines starting "Patient", "Customer", "Name of patient", "Dr.", "Doctor", "Prescribed by",
  "Ref. by" or "Consultant" are blacked out. This happens before Stage 2 would see the page and before it is stored.
  - Only above the items table, because "Dr." inside the table is usually a maker ("Dr. Reddy's").
  - Limit: it is a line-prefix rule on OCR text. A name printed without a label, or misread by OCR, is not caught.
    Check the stored pages of your first real bills.
- **What is stored.** Only the redacted, preprocessed page, as `uploads/purchases/<sha256>.png` (git-ignored). The
  original upload bytes are not kept. PDFs are not stored at all, because their text layer would still contain the names.
- **Re-uploads.** The same file uploaded twice returns the same rows (`UNIQUE (photo_sha256, line_no)`).

## 5. Evaluation

- Photos go in `data/photos/{bill,strip,carton,other,pdf}/`, named `<type>_<item>_<nn>_<shot>.jpg`; labels go in
  `data/labels/purchases.jsonl`. Both stay on this box (git-ignored).
  - The folder is the input type (`pdf/` = pdf_invoice). `other/` is never labelled or evaluated; it is kept for the
    Phase 9b classifier. Files outside these folders are listed and skipped.
  - `data/photos/groups.csv` (rewritten by both scripts) gives each photo its group `<type>_<item>_<nn>`: shots of the
    same item. They must stay together when the data is split later. A name that doesn't fit the pattern is its own group.
  - Labels are keyed by the path under `data/photos/`. The eval takes the input type from the folder, not the label.
- **Label:** `python -m scripts.label_purchases`. It writes a preview to `data/labels/preview.png` (open it in code-server),
  asks for each field with no suggestions, and appends one JSON line per photo.
- **Run:** `python -m scripts.run_purchase_eval`. Add `--templates` for the pharmacy hit rate. Use `--synthetic` to run on
  generated data. Stage 2 runs only with `--vision MODEL --max-inr N`.
- **Output:** per input type and per field (exact batch, expiry month, product, mfg, MRP, qty, bill header), the read_path
  mix, ₹ per purchase and latency p50 / p90. Logged to MLflow experiment `batchwatch-purchases`; reports go in
  `reports/purchases/` (git-ignored).
- **Matching rules:** batch must be exactly equal after `batch_norm`; expiry and mfg must be the same month; product is
  `product_norm` equal or contained.

**Synthetic result** (`--synthetic`, 31 uploads; rendered text on drawn bills, so this shows the code runs end to end,
not how real photos read):

| type | uploads | batch | expiry | product | mrp | header (name / DL / no. / date) | read_path | ₹ | p50 / p90 ms |
|---|---|---|---|---|---|---|---|---|---|
| bill | 16 | 44/44 | 41/44 | 43/44 | 44/44 | 16/16 each | ocr 100 % | 0 | 1651 / 1805 |
| strip | 6 | 6/6 | 6/6 | 6/6 | 6/6 | - | ocr 83 %, qr 17 % | 0 | 1089 / 1147 |
| carton | 6 | 6/6 | 6/6 | 6/6 | 3/6 | - | ocr 67 %, qr 33 % | 0 | 908 / 1043 |
| pdf_invoice | 3 | 9/9 | 9/9 | 9/9 | 9/9 | 3/3 each | table 100 % | 0 | 232 / 413 |

The misses are real OCR errors: "MoR-P." for "M.R.P.", and an expiry merged into the batch column. One carton batch
OCR misread (`SMPQ9222` for `SMP09222`) was saved by the pack's QR code.

## 6. Tests (synthetic fixtures only; CI needs no real photos)

- `tests/test_purchases_qr.py`: payload shapes, GS1 dates, generated QR codes with fields and with a URL, the pyzbar
  fallback, the never-fetch check (sockets disabled), and that QR fields win.
- `tests/test_purchases_preprocess.py`: quad finding and warp, steps switchable and logged, glare filling, CLAHE.
- `tests/test_purchases_read.py`: a generated bill photo (header, items, redaction), strip and carton, expiry formats
  through the shared parser, a text-layer PDF invoice.
- `tests/test_purchases_store.py`: the same normaliser functions (identity), equal norms in both tables in Postgres,
  no name columns, idempotent saves, API POST / GET.
- Generator: `scripts/synth_purchases.py`. Every shop, product, batch, patient and doctor in it is invented.
