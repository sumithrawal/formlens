---
name: match-review
description: Use the BatchWatch API to review possible matches between a household medicine purchase and India's NSQ / spurious drug alerts. Shows both rows, the reasons and the stored photo, and records a person's decision only with their name and reason. Use when someone asks what BatchWatch found, whether a medicine is on a list, or to confirm, reject or reopen a match. Never confirms or rejects without a named person and a reason.
---

# Match review (BatchWatch API)

BatchWatch compares each purchase (a batch read from a bill, strip or carton) with the regulator's
Not of Standard Quality (NSQ) and spurious lists. The matcher only **proposes**: every match starts as
`pending`, and only a person can confirm or reject it. Your job is to show the person what was found,
side by side, and record their decision exactly as they give it.

Base URL: the `BATCHWATCH_API` environment variable (default `http://127.0.0.1:8000`). Localhost only,
no login: the person names themselves in each decision.

## Hard rules

1. **Never confirm, reject or reopen on your own judgement.** Call the decision endpoint only when a
   person in this conversation has told you the action, given their own name, and given a reason.
   "Just confirm it", "yes" or "do whatever" without a name and a reason is not a decision: ask for both.
2. `actor` is the person's own name. Never "assistant", "AI", "Claude", "agent", "bot" or a made-up name.
3. `reason` is the person's reason, in their words (at least a few words, never blank). Don't write one
   for them.
4. **Every reply that talks about a match carries the safety sentence, word for word:**
   "Don't stop a prescribed medicine on your own; show this to your pharmacist or doctor."
   Never tell anyone to stop, skip or throw away a medicine.
5. A pending match is **not confirmed**. Never say the medicine "is fake", "is spurious" or "is on the
   list" while the status is `pending`; say it is a possible match a person must check.
6. Show values exactly as returned (`batch_raw`, `product_raw`). Don't fix OCR readings: the difference
   between the two batches is often the whole question.

## 1. The queue

`GET /matches` lists `pending` matches, strong and possible only, best first. `weak` (the batch is listed,
but for a clearly different product) appears only with `?tier=weak`. Other statuses: `?status=confirmed`
or `?status=rejected`. Example: `examples/queue.json`.

## 2. One match: show both rows

`GET /matches/{id}` returns the match with `purchase` and `alert` rows, `reasons`, `events`, `crop_url`
and `message`. Examples: `examples/match_strong.json`, `examples/match_possible.json`.

Show the two rows side by side, at least:

```
              purchase (what was read)     alert (the regulator's list)
product       Examplol 500                 Examplol 500 Tablets IP
batch         EXL24O17                     EXL-24017
expiry        (not read)                   2027-03-01
list                                       spurious, Oct 2026 (cdsco_portal)
```

Then explain the `reasons` in plain words:

- `tier`: `strong` = same batch and similar product; `possible` = one cheap OCR look-alike swap in the
  batch (`batch.state: near`, `confusion_cost`), or same batch but the product was not read; `weak` = same
  batch, clearly different product.
- `batch.state`: `exact` or `near`. For `near`, name the differing character (for example "O" read where
  the list has "0") and ask the person to look at the strip.
- `product.state` (`similar`, `unclear`, `different`) and `expiry` (`agree`, `disagree`, `unknown`).

Offer the stored photo: `crop_url` (`GET /matches/{id}/crop`, the redacted page) so the person can read
the batch themselves. If `crop_url` is null, say there is no stored photo.

End with the `message` from the response. It already carries the safety sentence.

## 3. Record a decision (only per the hard rules)

```bash
curl -s -X POST "$BATCHWATCH_API/matches/7/decision" -H 'Content-Type: application/json' \
  -d '{"action": "confirm", "actor": "Asha", "reason": "batch EXL-24017 on the strip matches the list"}'
```

`action`: `confirm` or `reject` (from `pending`), `reopen` (from `confirmed` or `rejected`). The response
is the updated match (`examples/decision_confirmed.json`): tell the person the new `status`, quote its
`message`, and mention that the decision is kept as an event (`events`) with a snapshot of both rows.

Errors: `422` blank or missing actor or reason, `409` the match is not in a state that allows the action
(for example confirming twice), `404` no such match.

## Eval

`evals/cases.json` has five cases with a deterministic grader (`evals/grade.py`); reference answers in
`evals/reference/` pass. Run: `python skills/match-review/evals/grade.py <answers_dir>`.
