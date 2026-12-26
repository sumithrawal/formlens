# BatchWatch Phase 10: matching, re-check, review, audit trail

A purchase (`purchases`, Phase 9) and an alert (`quality_alerts`, Phase 8) that share a batch number
become a **candidate match** for a person to confirm or reject. The matcher never confirms anything.

```
POST /purchases               -> saves the rows, then matches the new purchases against every alert
scripts/alerts_monthly.sh     -> fetch, load, then: python -m scripts.run_matcher --direction alerts
GET  /matches?status=pending  -> the review queue (strong first, then possible, then weak; by score)
GET  /matches/{id}            -> both rows, the reasons, the audit events, the crop link, the message
GET  /matches/{id}/crop       -> the purchase's stored (redacted) page
POST /matches/{id}/decision   -> {"action": "confirm" | "reject" | "reopen", "reason": "...", "actor": "..."}
```
Localhost only, and there is no login yet. A decision names its reviewer in `actor` and needs a reason.

## 1. Tables (migration 006)

- **`matches`**: one row per (purchase, alert) pair, unique. It holds the tier, a score (for ordering only), reasons
  (jsonb: which fields agreed or disagreed and by how much, plus the thresholds used), the status
  (pending / confirmed / rejected) and the `run_id` of the matcher run that proposed it.
- **`match_events`**: the audit trail. One row per action (`proposed`, `confirmed`, `rejected`, `reopened`), with
  the actor, the reason, the time (`clock_timestamp()`) and an evidence snapshot.
  - The snapshot holds both rows as they were, the stored page path, and the tier, score, reasons and status before the change.
  - A trigger blocks UPDATE, DELETE and TRUNCATE, so corrections are new events.
  - Foreign keys stop a match, purchase or alert with events from being deleted.
  - A decision without a reason fails a CHECK.
- **`matcher_runs`**: one row per run, with the direction, the watermark it started from and reached, the counts,
  the settings, and the start and finish times.

## 2. How a candidate is found and tiered (`app/matching/matcher.py`)

1. **Candidates.** One query on the other table: `batch_norm` exact (btree), `batch_norm = ANY(cheap-swap variants)`
   (btree), or `batch_norm % batch` (pg_trgm GIN, similarity ≥ 0.3). It is deliberately loose; the tier decides.
2. **Features per pair.**
   - Batch: exact or not, trigram similarity, and the confusion-weighted cost. Swapping 0/O, 1/I/L, 5/S, 8/B, 2/Z or
     6/G costs 0.25; any other edit costs 1.
   - Product: pg_trgm similarity / word similarity between the `product_key`s (`product_norm` without dosage-form and
     unit words, from `app/alerts/normalise.py`), including the brand.
   - Expiry: agree / disagree / unknown. This is supporting evidence only: it moves the score, never the tier.
3. **Tiers** (settings in `cascade.yaml` → `matching`):
   - **strong**: batch exact and product similar (≥ 0.8)
   - **possible**: batch one cheap edit away (cost ≤ 0.25) and product similar, **or** batch exact and product unclear
     (0.2-0.8, or no product read)
   - **weak**: batch exact and product clearly different (< 0.2). Usually another maker reusing the number.
   - **not proposed**: a near batch whose product is not similar, or any ordinary edit (the next batch off the line).
4. **Saving.** `INSERT … ON CONFLICT (purchase_id, alert_id) DO NOTHING`, plus a `proposed` event in the same
   statement.
   - A re-run never duplicates a pair and never resets a decision.
   - A re-run with new thresholds does not rewrite old pending matches; their reasons record the thresholds used.

**Directions and watermarks.**
- `purchases`: purchases with id above the last finished run's watermark, against all alerts.
- `alerts`: alert rows above it, against all purchases.

Together they cover every pair. A pair found by both directions is one row. Ids are bigserial, so "newer" means a
higher id. An advisory lock per direction stops two runs from overlapping and skipping each other's rows.
`--full` ignores the watermark (idempotent).

### Concepts
- **SQL joins and indexes.**
  - A btree index answers `=` and `= ANY(array)` directly.
  - A GIN trigram index answers `%` (similar text) without reading the whole table.
  - With `OR` between them, Postgres runs all three index scans and combines the results (BitmapOr), as the plan below shows.
  - The review queue is a three-way join (matches → purchases, matches → quality_alerts) on primary keys.
- **Audit trail (Part 11 11.10(e), ch 36).** Audit trails must be secure, computer-generated and time-stamped. They
  record the date and time of operator entries and actions, and a change must not obscure what was recorded before.
  Here that is the append-only `match_events` with actor, reason, time and an evidence snapshot. This is a design
  reference, not a compliance claim: there is no login, so "actor" is self-declared.

## 3. Evaluation (`scripts/build_planted_set.py`, `scripts/run_matching_eval.py`)

**The planted set.**
- It is built from the **real** 9,537 alert rows, in a separate schema `bw_planted`. Migrations 004-006 are run
  inside it and the alerts are copied with their ids.
- The schema is dropped afterwards. The real tables were checked unchanged (9,537 alerts, 0 purchases, 0 matches).
- Groups are alert rows sharing a `batch_norm` (≥ 4 characters), split in half by hash, so the PDF and portal copies
  of one alert never straddle validation and test.

What each group produces:

| kind | what | validation | test |
|---|---|---|---|
| positive | the listed batch with damage: clean, ocr_swap, ocr_swap2, punct, brand, no_expiry, leading_zero (real cases only) | 3,605 | 3,612 |
| hard_edit | same product, batch one ordinary edit away (e.g. last digit +1), on no list | 1,758 | 1,783 |
| other_product | the listed batch number on an unrelated product | 924 | 880 |
| easy | a listed product with a fresh batch far from every list entry | 3,605 | 3,612 |

**Threshold rule.** Thresholds were chosen on validation only: the highest strong+possible recall with ≤ 1 false
alarm per 100 negative purchases, ties going to fewer review items.
- A false alarm is a strong or possible match on a negative. A weak match on an `other_product` purchase is reported
  separately, because by design that is what weak is for.
- The test split was scored once.
- About 36 % of the planted purchases are positives, so the "review items per 100" figure is for that mix. For a real
  household, use the per-negative rates.

**Test results (validation in brackets):**

| method | settings (chosen on validation) | strong | possible | strong+possible recall | false alarms / 100 negatives | weak / 100 negatives | review items / 100 purchases |
|---|---|---|---|---|---|---|---|
| **confusion-weighted** (chosen) | one cheap swap (≤ 0.25), product ≥ 0.8 similar, < 0.2 different | 0.673 | 0.243 | **0.916** (0.920) | **0.64** (0.76) | 13.4 | 54.4 |
| confusion, two swaps (≤ 0.5) | same product thresholds | 0.673 | 0.326 | **0.999** (0.998) | 0.64 (0.76) | 13.4 | 58.2 |
| trigram, within the false-alarm limit | similarity ≥ 0.7, product ≥ 0.4 | 0.673 | 0.001 | 0.674 (0.666) | 0.96 (0.95) | 13.4 | 43.5 |
| trigram, best recall (any false alarms) | similarity ≥ 0.3, product ≥ 0.8 | 0.673 | 0.265 | 0.938 (0.942) | **28.3** (28.2) | 13.9 | 133.9 |

Recall by damage on test (confusion, chosen):
- clean, punct, brand, no_expiry and leading_zero (4 cases): all 1.000
- ocr_swap: 0.997
- ocr_swap2: 0.000 (needs two swaps, beyond the rule; the two-swap setting gets 0.993)

False alarms by negative kind on test (confusion):
- hard_edit 0, easy 0, other_product 4.55 per 100 (product "unclear" with an exact number)
- Weak matches on other_product: 95 per 100, as intended

**Chosen: confusion-weighted.**
- At the same false-alarm budget, trigram similarity cannot accept a single misread character. One substitution
  in a 7-character batch destroys about half its trigrams, so a near batch scores about 0.4-0.5, the same as a
  genuinely different batch.
- To reach 94 % recall, trigram must drop to 0.3, and then it flags 99 % of the "next batch" hard negatives
  (28 false alarms per 100 negatives).
- The confusion cost separates the two cases: a likely misread costs 0.25, the next batch costs 1.
- Trigram stays where it is good: product names.

**Two swaps (follow-up, 2026-12-26).** Phase 10 had no negative two cheap swaps from a listed batch, so 0.5 looked
free. The planted set now has one (`hard_2swap`: the same product, a batch two swaps from the listed one, on no
list and not one swap from any listed batch; its own random stream, so the other rows are unchanged). Same
rule, thresholds on validation, test scored once:

| setting (test) | recall strong+possible | false alarms /100 negatives | of which hard_2swap flagged | queue items /100 purchases |
|---|---:|---:|---:|---:|
| max_cost 0.25 (kept) | 0.916 | 0.09 | 0.0% | 36.3 |
| max_cost 0.5 | 0.999 | 21.65 | 99.4% | 58.5 |

- A batch two confusable characters from a listed one is, to the matcher, the same as a double OCR misread of
  it: 0.5 flags nearly every one. How many such batches real purchases hold is unknown.
- If 0.5 is ever chosen, a two-swap match can only be "possible": `tier()` gives "strong" only to the exact
  listed batch (`test_two_swap_match_is_possible_at_most`).
- Ties are now broken by the default review queue (strong + possible), not by all proposed matches. That moved
  `product_different` from 0.2 to 0.3 on validation: same recall, and test false alarms fell from 0.64 to 0.11 per
  100 of the Phase 10 negatives (fewer "same number, other product" cases land in possible; they are weak).
- The headline false-alarm rate (0.09) is lower than Phase 10's partly because the 3,502 new negatives add to
  the denominator and never fire at 0.25. Compare per kind: `reports/matching/`.

**The default queue.** `GET /matches?status=pending` lists strong and possible only; weak needs `tier=weak`.
On the planted test (0.25): 46.3 proposed matches per 100 purchases, 36.3 in the default queue. The planted set
is half positives, so these are not real-world review loads; they show the share weak takes (about a fifth).

**Leading zeros** (`batch_norm` drops them because the portal stores some batches as numbers):
- On the real lists, dropping zeros joins 31 batch groups.
  - 29 of the row pairs it joins are the same product: the PDF and portal copies of one alert, which is what it is for.
  - 54 are different products that now share a number ("0001" and "1").
- On the planted test: with the chosen settings, 15 true matches exist only because of zero-dropping. It adds
  4 extra weak matches and 0 extra strong/possible false alarms.
- Kept: it costs a few weak review items and saves real matches.

**EXPLAIN ANALYZE** of the candidate query on the real `quality_alerts` (batch `S1Z2509`, 27 cheap-swap variants):
- The plan is a Bitmap Heap Scan over a BitmapOr of three index scans:
  - `quality_alerts_batch_norm` for `=` (0 rows)
  - `quality_alerts_batch_norm` for `= ANY(27 variants)` (1 row)
  - `quality_alerts_batch_trgm` for `%` (10 rows, 9 removed on recheck)
- 80 buffers, 0.53 ms execution, 0.40 ms planning. No sequential scan.
- Over the whole eval: 19,779 purchases, 60,005 candidate pairs, about 2.6 minutes in total, including product
  scoring and the build.

MLflow experiment `batchwatch-matching` (one parent run, one child per method). Report: `reports/matching/` (git-ignored).
