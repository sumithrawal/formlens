# BatchWatch, Phase 8: the alert-list pipeline

BatchWatch checks a household's medicine purchases against India's published lists of
Not of Standard Quality (NSQ) and spurious drug batches. This phase builds the list side:
fetch → cache → parse → normalise → `quality_alerts`, with a validation report per run.
Matching purchases against it comes later. Every possible match will go to a person.

```
fetch_alerts.py ──> data/alerts/raw/<source>/<file> + .meta.json   (or: you drop a file there)
load_alerts.py  ──> app/alerts/sources.py (parse) ─> app/alerts/normalise.py ─> quality_alerts
                └─> data/alerts/reports/load_<time>.md / .json      (loaded, rejected + why)
```

## 1. The sources (researched 2026-12-25)

| | CDSCO portal | CDSCO monthly PDFs | Maharashtra FDA page |
|---|---|---|---|
| Where | `cdscoonline.gov.in/CDSCO/viewPublicNSQDrug` | `cdsco.gov.in` → Notifications → Alerts | `fda.maharashtra.gov.in/nsq-alerts/` |
| Format | HTML page that loads **JSON** (`aaData`) from `publicNsqDrugTable` (latest month) and `filteredNsqDrugTable?month=Nov-2026&source=All&tab=nsq` (any month); spurious list via `filteredSpuriousDrugTable` | PDF behind an HTML iframe (`download_file_division.jsp?num_id=…`); text layer with ruled tables; some notices are scans | One HTML table (WordPress page), 273 rows, no paging |
| Fields | product, brand, batch, mfg date, expiry, manufacturer + address, NSQ result (reason), reporting source (State Lab / CDSCO Labs), lab or state, reporting month. The spurious list adds dosage form, route, firm's reply, remarks | S.No, product, batch, mfg date, expiry, manufactured by, NSQ result, reporting lab. The spurious list adds "drawn by", firm's reply, remarks | Sr. No., product, batch, mfg date, exp date, manufactured by, reason. **No month, no lab**. NSQ and spurious mixed, cosmetics included |
| Frequency | Monthly. Reporting years 2019-2026 are listed; Nov 2026 had 305 NSQ rows on 25 Dec | Monthly until **June 2025**. A scanned notice dated 28 Aug 2025 says NSQ alerts moved to the new link | Updated in place ("Last Updated 21.12.2026"). Cumulative |
| Batch numbers | As typed: `PSV-02/26`, `B 0426009 D`, `(N)252286`, kits `325-864AB;PartA:325-864A,PartB;325-864B`, `Not Mentioned` | The same, plus cell wraps inside the number (`SCF/24/004⏎9`), `B.no:` prefixes, two batches per cell | The same, plus `NOT MENTIONED ON SAMPLE` and one batch turned into a date by a spreadsheet (`26-Jan`) |
| Dates | Clean `Mon-YYYY` (one null) | Central labs `MM/YYYY`, state labs `Mon-YY`, also `Apr/2026`, `Apr--2026`, `12-09-2024`, `NM` | A mix: `Mar-26`; `1/10/2025` (d/m) **and** `10/1/2025` (m/d) in one table; `25-02-26` and `25-Oct`, which a spreadsheet made from "Feb-25" / "Oct-25"; `(AS PER FORM 18) 09/2027 (AS PER SAMPLE) 09/2024` |
| robots.txt | none (404) | none (404) | allows everything except `/wp-admin/` |
| Terms | CDSCO copyright policy: contents "may not be reproduced partially or fully, without due permission"; source must be acknowledged; hyperlinking needs prior permission | same site, same policy | "may be reproduced free of charge after taking proper permission by sending a mail"; accurately, source acknowledged |

**Choice: the CDSCO portal is the primary source.** It is national and structured. It
already holds the state-lab results, including Maharashtra's FDAL Mumbai, and has every
month since 2019. The PDFs are used only as an archive and to cross-check the parser, since
they stopped in June 2025. The Maharashtra page is optional (`--source mh_fda`): it has no
month or lab, and its dates are damaged. But it is **not** a subset of the portal: only 119 of
its 213 NSQ batch numbers are on the portal (section 7). Keep it as a second source; whether to
fetch it monthly is your call (`BATCHWATCH_FETCH_MH=1`).

**Automated access.** Nothing forbids reading these public pages (no robots.txt rules against
it). But both regulators require permission to *reproduce* their content. So the design is:
- **Personal use only.** Data is cached in `data/alerts/` (git-ignored) and never republished.
  Only counts and short format examples are committed. Test fixtures are synthetic rows in the
  real layouts.
- **Low rate.** One request every 5 s (minimum 2). An honest user agent with no personal
  details. Cached files are not fetched again, except the last 3 months. A 403 or 429 stops
  the run.
- **Manual files are first-class.** Download a file in the browser, save it under
  `data/alerts/raw/<source>/`, and run `python -m scripts.load_alerts`. Without a `.meta.json`
  sidecar, the file time stands in for the fetch time. Use this if you would rather not run the
  fetcher, or if permission is ever refused.
- Asking CDSCO for permission (`dci@nic.in`) before any wider use is the right next step. That
  is your call.

## 2. Table `quality_alerts` (migration 004)

Raw + normalised pairs: `product_raw/product_norm`, `batch_raw/batch_norm`, `mfg_raw/mfg_date`,
`exp_raw/exp_date`, plus `brand_raw`, `manufacturer`, `reason`, `lab`, `kind` (nsq | spurious),
`source`, `source_url`, `alert_month`, `fetched_at`, and `raw_sha256` (which cached file).
- **Natural key** `UNIQUE NULLS NOT DISTINCT (source, kind, product_norm, batch_norm, lab, alert_month)`.
  The loader inserts with `ON CONFLICT DO NOTHING`, so a re-load adds nothing. The same alert from
  two regulators is kept as two rows, each with its own evidence.
- **Indexes:**
  - btree on `batch_norm`, for an exact match;
  - trigram GIN on `batch_norm`, so an OCR misread of one character is still found;
  - trigram GIN on `product_norm`, for bill spellings;
  - `alert_month`, to re-check purchases when a new month arrives.
- **CHECKs:** `batch_norm` is `[A-Z0-9]+` or NULL; `alert_month` is the 1st of a month.

## 3. Normalisation rules (`app/alerts/normalise.py`, the only place)

- **Batch:** NFKC, upper case, drop every character that is not a letter or digit (not only
  spaces and dashes), and drop leading zeros. The portal stores some batches as numbers:
  `04010026` in the PDF is `4010026` on the portal. The raw value is kept. The batch is NULL when the list
  says "Not mentioned" and the like. A cell with several batches gives one row per batch.
  `O`/`0` are **not** folded.
- **Dates:**
  - Month precision is stored as the 1st of the month.
  - A d/m vs m/d ambiguity is settled only when one part is 1, since month-only dates are typed
    as day 1. Otherwise the result is `None` with rule `ambiguous`.
  - The two spreadsheet repairs (`25-02-26`, `25-Oct`) run only for the Maharashtra source.
  - Every parse returns the rule it used, and the report counts them.
- **Product:** lower case, punctuation removed (except in `5%` and `2.5`), pharmacopoeia marks
  (IP, USP, BP) dropped, brand appended. Bills print brands and lists lead with generics, so the
  trigram index needs both.

Concepts, by chapter of the course notes:
- ch 30, tables: PDF tables are recovered from ruling lines. Cells that spill onto extra rows or
  pages are merged back by the serial-number column.
- ch 04/06, cleaning: keep raw beside clean. Normalise in exactly one module. When a value is
  ambiguous, return *missing with a reason* instead of a guess.

## 4. Rejected vs loaded

A row is **rejected** only when loading it would be wrong:
- no product name;
- the batch was destroyed by a spreadsheet (`26-Jan`);
- the row is narrower than the header;
- the file is not the format of its source.

An imperfect row is **loaded and counted as a warning**: no batch, an unparseable or ambiguous
date, or expiry not after manufacture. A missing alert is worse than an imprecise one. Every
rejected row is in the report with its raw cells, so a person can add it by hand.

**Scanned pages** (no text layer) go through cascade Stage 0 (blur check, deskew) and Stage 1
(Tesseract words). The text is put in the report for a person; rows are **not** loaded
automatically. The cascade reads one value per labelled field, and an alert table has no fixed
template. Stage 2 (paid vision model) is not called. The only scanned page found so far is the
Aug 2025 notice, which holds no alert rows.

## 5. Running it

```
python -m scripts.migrate
python -m scripts.fetch_alerts                     # portal, all years (first run ~200 requests)
python -m scripts.fetch_alerts --source cdsco_pdf --pdf-limit 40
python -m scripts.fetch_alerts --source mh_fda
python -m scripts.load_alerts                      # report: data/alerts/reports/
```

### Monthly timer (written, NOT enabled)

`deploy/systemd/batchwatch-alerts.{service,timer}`:
- runs `scripts/alerts_monthly.sh` (portal fetch, then migrate, then load) on the 28th at 10:00 UTC;
- `Persistent=true`, so a run missed while the box was off happens at the next boot;
- Maharashtra is added only with `BATCHWATCH_FETCH_MH=1`.

To install, when you decide to:
```
sudo cp deploy/systemd/batchwatch-alerts.{service,timer} /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now batchwatch-alerts.timer
systemctl list-timers batchwatch-alerts.timer        # next run
journalctl -u batchwatch-alerts.service              # last run's output
```
It needs the Postgres container running (`docker compose up -d db`). If the database is down,
the fetch still caches the files, the load step fails visibly in the journal, and the next run
loads everything.

## 6. Licence note

PyMuPDF (`find_tables`) is AGPL-3.0. That is fine for this private tool run on your own box. If
BatchWatch is ever offered to others as a service, either release the source under AGPL or
switch to pdfplumber (MIT), which has a similar table API.

## 7. First load (2026-12-25/26)

Fetch: 206 requests in about 17 min, 152 files, no refusals. The 111 portal files are
NSQ + spurious for each reporting month, January 2019 to November 2026 (95 months). There are
40 PDFs (newest 40 entries on the Alerts page: January 2024 to June 2025) and 1 Maharashtra page.

| source | files | rows parsed | loaded | repeats in source | rejected |
|---|---|---|---|---|---|
| cdsco_portal | 111 | 7,650 | 7,609 | 41 | 0 |
| cdsco_pdf | 40 | 1,673 | 1,663 | 10 | 2 |
| mh_fda | 1 | 272 | 265 | 7 | 1 |

A second load adds 0 rows. 9,537 rows hold 7,362 distinct batch numbers.

**Rejected rows (3):**
- two PDF rows whose cells are shifted one column (the product sits in the batch column);
- one Maharashtra batch that a spreadsheet turned into "26-Jan".

All three are in the report with their raw cells.

**Checks:**
- **PDF parser against the portal:** 1,639 of 1,645 distinct PDF batches (99.6%) are on the
  portal for the same month. Before leading zeros were dropped, it was 1,623.
- **Maharashtra against the portal:** 119 of 213 NSQ batches are on the portal. Of the 95
  Maharashtra-only rows, 41 were made from September 2025 on (probably not on the portal yet),
  and about 13 look like cosmetics.
- **Batch alone is not an identity:** 243 batch numbers appear for different products from
  different makers. Matching must use batch and product together; a batch-only hit is at most
  "possible".
- **Dates left unparsed:** 8 manufacturing and 36 expiry values, for example "5 Yrs from the
  date of Mfg." and kits with two dates. They are stored as NULL, with the raw text kept.
