# Risk notes for the Phase 12 risk file

Collected while building; Phase 12 turns them into the risk file (hazard, cause, effect, control, residual risk).

## Product-only alerts are never matched

- The matcher looks purchases up by batch only. An alert row without a usable batch ("Not mentioned",
  blank) can never produce a match.
- On the loaded lists: 51 of 9,537 rows (0.5%) have no batch (2026-12-26).
- Effect: a purchase of a product named on such a row gets no warning, even though the regulator flagged
  that product.
- Possible control (not built): show product-only alerts as information, never as a match. Batch is the
  identity, so a product-only hit says "this product had a problem", not "your strip is affected".

## The reviewer is self-declared

- `POST /matches/{id}/decision` takes `actor` as free text. There is no login, the same as the rest of
  the app (localhost only).
- The audit trail (`match_events`, append-only) records who said they decided, not who did.
- Effect: a confirm or reject can't be attributed to a verified person. This rules out any Part 11-style
  claim (ch 36).
- Control needed before any shared use: authentication, with the actor taken from the session.

## The blur threshold is untuned

- Stage 0 rejects a photo when the variance of the Laplacian is below 100. That value was set on FUNSD
  scans, not on phone photos of bills or strips.
- On the rendered end-to-end set it rejects most moderate and harsh images
  (`docs/batchwatch-evals.md`). Re-read with the check off, a minority of those would have been read.
- A rejection is never silent: `POST /purchases` returns `needs_retake` with the score and what to do,
  and stores nothing.
- It must not be tuned on drawn or generated images. Tune it on labelled real photos, and report both
  sides: retakes asked for, and silent misses let through.

## "Strong" is about what was read, not what is printed

- A strong match means the batch OCR read equals a listed batch and the product agrees. When a printed batch
  differs from a listed one only by look-alike characters (O/0, I/1, S/5), OCR can read it as the listed batch.
  In the end-to-end eval, 2 of 667 clean purchases became strong this way, and 13 became possible
  (`docs/batchwatch-evals.md`, "Every end-to-end false alarm, inspected").
- Effect: an unaffected strip can be shown as a strong match, and a reviewer who trusts the tier may tell the
  household its medicine is on the list.
- Control in place: nothing is confirmed without a person (`/matches` decision needs actor + reason), and the
  stored image is in the evidence snapshot. Needed for Phase 12: the review screen shows the photo crop of the
  batch next to the listed batch, and the reviewer is asked to compare the characters, not the tier.
