# BatchWatch: privacy and data permissions

BatchWatch handles photos of pharmacy bills. A bill can show who bought a medicine, who prescribed it, and so
what someone is being treated for. The design follows data minimisation, as in India's Digital Personal Data
Protection Act 2023 (DPDP): keep only what the check needs, keep it on the box, and delete it when asked. This
is a description of the design, not a legal opinion.

## What is stored, and what is not

| data | stored? | where | why |
|---|---|---|---|
| patient, customer or doctor name | **no**: there is no column for it (a test fails if one is added) | – | not needed to match a batch |
| product, brand, batch, mfg and expiry dates, MRP, quantity, pharmacy name and licence, invoice number, bill date, QR payload | yes | `purchases` (Postgres on 127.0.0.1) | needed to match and to show the reviewer |
| the original upload (photo or PDF bytes) | no | – | could contain names |
| the redacted, preprocessed page of a photo | yes | `uploads/purchases/<sha256>.png` (git-ignored) | the reviewer compares it with the listed batch |
| PDF invoices | rows only, no file | – | a PDF's text layer would still hold the names |
| matches and decisions | yes, append-only | `matches`, `match_events` | the record of who decided what, and why |
| real photos for evaluation | yes, on this box only | `data/photos/`, `data/labels/` (git-ignored) | to measure on real photos |

- **Redaction:** on bills, lines above the items table that start with "Patient", "Customer", "Name of patient",
  "Dr.", "Doctor", "Prescribed by", "Ref. by" or "Consultant" are blacked out. That happens before the page is
  stored and before any model could see it. Stage 2 (the paid vision model) is off for purchases.
- **The known gap:** redaction is a line-prefix rule on OCR text. A name printed without a label, a handwritten
  name, a stamp, or a label line that OCR misread is not caught. Lines inside the items table are not redacted,
  because "Dr." there is usually a maker ("Dr. Reddy's"). Look at the stored pages of your first real bills.
  The risk is in `docs/risk.md` (name leak).
- **Nothing leaves the box.** No API calls are made for purchases (Stage 2 off, ₹0). QR URLs are stored, never
  fetched. The API listens on 127.0.0.1 only. Photos, labels, uploads, lists and the MLflow store are git-ignored.
  The real-photo manifest of the photo-type eval (`reports/photo_type/manifest_real.csv`) is git-ignored too.

## Delete on request

1. Delete the purchase rows of the upload (`DELETE FROM purchases WHERE photo_sha256 = '<sha>'`) and its file
   `uploads/purchases/<sha>.png`.
2. **Known gap:** a purchase with a match cannot be deleted this way. `match_events` is append-only (a trigger
   blocks UPDATE and DELETE), its evidence snapshot holds a copy of the purchase row (product, batch, expiry,
   shop; no names), and `matches` references the purchase. Deleting it today needs a database owner to drop
   the trigger for one transaction. There is no endpoint for this yet. Before anyone else's data is stored, a
   documented erasure path is needed, for example replacing the snapshot with a tombstone event.
3. Evaluation photos: delete the file from `data/photos/` and its line from `data/labels/`.

## Regulator content

- CDSCO's copyright policy says its content "may not be reproduced partially or fully, without due
  permission". Maharashtra FDA allows reproduction after permission is asked by email (`docs/alerts.md`).
- So no downloaded list is committed. Lists are fetched to `data/alerts/raw/` on this box. Every test and the CI
  gate use a synthetic list (`tests/fixtures/batchwatch/alerts.jsonl`, 147 invented rows). The README quotes
  only counts, never rows.
- Before any wider use, ask CDSCO for permission (`dci@nic.in`).

## Licences

- PyMuPDF (PDF tables and invoices) is AGPL-3.0. That is fine for this private tool on your own box. If BatchWatch
  is ever offered to others as a network service, either release the source under the AGPL or replace PyMuPDF.
- torch and torchvision (BSD-style licences), CLIP ViT-B/32 (MIT) and MobileNetV3 ImageNet weights
  (torchvision, BSD-3-Clause) are used as downloaded.
