# BatchWatch: risk file

Written in the style of ISO 14971 (hazard → harm → cause → control → verification → residual risk). It is a
working risk file for a private tool, not a certified risk-management process: BatchWatch is not a medical
device and makes no clinical claim (`docs/intended-use.md`). Numbers come from `reports/batchwatch_matrix.md` and
the docs named; each has its data tag and n.

Residual risk is rated **low / medium / high** for one household using it as intended (a person reviews every
match, and nobody acts on a match without a pharmacist or doctor).

| # | Hazard | Harm | Cause | Control | Verification (metric / test) | Residual risk |
|---|---|---|---|---|---|---|
| 1 | **Silent miss**: a listed batch is bought and nothing is said | an NSQ or spurious medicine keeps being taken | OCR misreads the batch beyond one cheap edit, no batch is found, the product score blocks it, or it is only "weak" (left out of the default queue) | Rejected photos are never silent (`needs_retake`). Confusion-weighted matching absorbs one cheap misread. Every new list re-checks past purchases. The CI gate fails if silently missed rises more than 0.05 | silently missed 0.063 [0.038–0.091] (n=300) [planted]; CI gate `scripts/bw_gate.py`; `test_miss_is_put_where_it_happened`, `test_gate_fails_on_recall_drop_or_false_alarm_rise` | **medium**: measured on drawn images only; the real-photo rate is pending |
| 2 | **False alarm** leads someone to stop a medicine | an untreated condition | An unlisted batch reads as a listed one: look-alike characters (O/0, I/1, S/5), or one batch number shared by different products | Matches are only proposed; confirming needs a named person and a reason. Every message says "Don't stop a prescribed medicine on your own; show this to your pharmacist or doctor." A near batch is never "strong". Weak (batch listed for another product) is not in the default queue | false alarms 2.25 [1.19–3.47] per 100 clean purchases (n=667) [planted]: all 15 traced to look-alike characters, 2 of them "strong" (`docs/batchwatch-evals.md`); `test_safety_text`, `test_two_swap_match_is_possible_at_most`, `test_decision_api_and_audit` | **medium**: "strong" says the batch *read* is listed, not the printed one. Needed: the review screen shows the batch crop beside the listed batch |
| 3 | **Late list**: an alert reaches us after the medicine is bought or used | the same as a silent miss, for a while | The regulator publishes weeks after the alert month; our fetch runs monthly | Purchases are kept and re-checked when a new list loads (alerts direction, watermark) | our delay (fetch → re-check) median 0.31 days (n=9,537 rows) [real]; regulator lag 54.9 days, an upper bound from one month (n=1) [real]; `test_alert_watermark_reads_only_new_rows`, `test_freshness_is_split_into_our_delay_and_regulator_lag` | **medium**: regulator lag is outside our control. The monthly timer is not enabled yet |
| 4 | **Name leak from bills** | exposure of what someone is treated for | A name printed without a label, handwritten, stamped or misread escapes the line-prefix redaction | No name columns. Header lines with a name label are blacked out before storing. Original uploads and PDFs are not stored. Everything is local and git-ignored | `test_migration_has_no_patient_or_doctor_columns`, `test_bill_patient_and_doctor_are_redacted_from_the_stored_page`, `test_redaction_only_above_the_items_table`, `test_save_is_idempotent_and_stores_only_the_redacted_page` | **medium**: the known gap in `docs/privacy.md`; check the stored pages of the first real bills |
| 5 | **Batch collision across products** | a false alarm (5a) or a missed one (5b) | 243 batch numbers appear for different products from different makers [real, `docs/alerts.md`] | Batch and product together decide the tier. Same batch with a clearly different product is "weak", not in the default queue | other-product negatives: 0.8 false alarms per 100 [planted, test]; `test_tiers`, `test_purchase_direction_tiers_and_reasons` | **low**: weak matches are listed on request (`tier=weak`) |
| 6 | **Product-only alerts never matched** | a listed product is bought and nothing is said | The matcher looks purchases up by batch; 51 of 9,537 rows (0.5%) have no usable batch [real] | None yet. Stated in the README and intended use | count from `quality_alerts` (2026-12-26); `test_missing_batch_is_none` | **medium**: possible control: show product-only alerts as information, never as a match |
| 7 | **Self-declared reviewer** (no login) | a confirm or reject that can't be attributed; a wrong decision with nobody accountable | `actor` is free text; the API trusts it | Localhost only. Every decision needs an actor and a reason, and is kept append-only with an evidence snapshot | `test_match_events_cannot_be_changed`, `test_decision_api_and_audit` | **medium** for one household; **high** for any shared use. Rules out any Part 11-style claim until there is authentication |
| 8 | **Untuned blur threshold** | silent misses rise if too loose; retakes pile up and people give up if too strict | The threshold (variance of the Laplacian 100) was set on FUNSD scans, not phone photos | It must not be tuned on drawn or generated images. A rejection answers `needs_retake` with the score and advice, and stores nothing | needs retake 0.620 [0.559–0.679] of positives (n=300) [planted]; `test_blurry_upload_returns_needs_retake_and_stores_nothing` | **medium**: tune on labelled real photos and report both retakes and silent misses |
| 9 | **QR taken as proof of authenticity** | a counterfeit pack trusted because its QR scans | A copied QR code scans like the real one | QR fields only help read the batch. URLs are stored, never fetched. Docs and intended use say a scan proves nothing | `test_url_in_qr_is_stored_never_fetched_and_ocr_continues`, `test_no_http_client_in_purchases_code` | **low** for BatchWatch's own claims; the user can still misread a scan as a check |
| 10 | **Photo-type model not validated on real photos** | a photo sent to the wrong reader: a misread or a missed batch | The candidate was trained and tested on drawn images only (macro F1 1.000, n=80 [synthetic]) | Shadow mode: the declared type always decides; the guess is only logged. Promotion needs a real-photo run that meets the rule written in advance (`docs/photo-type.md`). A missing or broken model never blocks an upload | `test_shadow_mode_keeps_the_declared_type_whatever_the_guess`, `test_missing_or_broken_model_never_blocks_uploads`, `test_champion_asks_the_user` | **low** while in shadow mode |

## Notes behind the table

- **#2, the false alarms:** every end-to-end false alarm was inspected (`docs/batchwatch-evals.md`). One cause
  explains all 15: Tesseract read a look-alike letter back as its digit, turning a planted unlisted batch into
  one cheap swap from a listed batch (13 possible) or into the listed batch itself (2 strong). It is not a code
  bug: on paper these glyphs really are ambiguous. That is why a match is only ever a proposal.
- **#2, rejected setting:** two cheap swaps (max_cost 0.5) were measured and rejected: 21.86 against 0.12 false
  alarms per 100 negatives on validation [planted].
- **#6:** the matcher selects `batch_norm IS NOT NULL` only. A product-only alert says "this product had a problem",
  not "your strip is affected", so if it is ever shown, it must not look like a match.
- **#7:** `POST /matches/{id}/decision` takes `actor` as free text. Before any shared use, take the actor from an
  authenticated session.
- **#8:** a rejection is never silent: `POST /purchases` returns `needs_retake` and stores nothing. On the
  rendered set, 24 of 189 rejected positives (Phase 11 run) would have been readable with the check off.

## Review

Revisit this file when real photos are labelled (rows 1, 4, 8, 10), when the monthly timer is enabled (row 3),
and before anyone other than the household uses it (rows 4, 7).
