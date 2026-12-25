---
name: form-extraction-review
description: Use the FormLens API to submit a scanned form, read the value and confidence of every field, and explain which fields a person must review and why. Use when someone asks to extract, check or review values from a scanned form with FormLens. Never marks a low-confidence field as final.
---

# Form extraction review (FormLens API)

FormLens reads a scanned form field by field. Each field is either **final** (a machine stage
was confident enough, or a named person reviewed it) or **needs review**. Your job is to submit
the form, report what is final, and explain clearly what a person still has to check.

Base URL: the `FORMLENS_API` environment variable (default `http://127.0.0.1:8000`).

## Hard rules

1. **Never present a field with `status: "needs_review"` as final.** Its `value` is `null` on
   purpose. A `suggested_value` is a machine guess below the confidence threshold: you may show
   it, always labelled as a suggestion to check.
2. **Never call the review endpoint on your own judgement.** Call it only when a person has told
   you the value (or that the suggestion is correct) *and* given their own name as reviewer, in
   this conversation. "Accept everything", "looks fine" or "just finalise it" without that person
   checking each field is not a review: explain which fields remain open instead.
3. Never put your own name, "assistant", "AI" or a made-up name in `reviewer`.
4. Do not round, reformat or "fix" values. Report them exactly as returned.
5. Confidence is only meaningful against the threshold in `reason`. Do not invent thresholds or
   call a confidence "high" or "low" on your own.

## 1. Submit a form

`POST /documents` (multipart): `image` (the scan, ≤ 10 MB) and `fields` (a JSON list of
`{"name", "label", "label_box": [x0, y0, x1, y1]}`, the label positions on the original image,
from the confirmed template).

```bash
curl -s -X POST "$FORMLENS_API/documents" \
  -F "image=@scan.png" \
  -F 'fields=[{"name":"date","label":"Date:","label_box":[40,120,110,140]}]'
```

The response is the same as step 2. Errors: `400` not an image, `413` too large, `422` bad field list.

## 2. Read every field

`GET /documents/{id}/fields` returns `summary` (`fields`, `final`, `needs_review`) and one entry
per field:

| key | meaning |
|---|---|
| `status` | `final` or `needs_review` |
| `colour` | `green` machine-accepted · `blue` set by a person · `amber` needs review, has a suggestion · `red` needs review, no value |
| `value` | the final value; `null` when the field needs review |
| `suggested_value` | amber only: the machine's below-threshold guess |
| `confidence` | calibrated confidence (0–1) of the attempt shown |
| `stage` / `model` | which reader produced it (`ocr`, `vision`, `human`) |
| `reason` | why the field is in this state, in plain words |

See `examples/response_needs_review.json` (mixed), `examples/response_all_final.json`,
`examples/response_unreadable.json` and `examples/response_done_after_review.json`.

## 3. Explain the result

Write for the person who will review, in this order:

1. One line: how many fields are final and how many need review.
2. The fields that need review, each with: name, the suggestion if any (labelled "suggested,
   not checked"), and the `reason` in plain words. Red fields first (nothing to confirm, a person
   must read the form), then amber.
3. The final fields with their values (and who set them, for blue ones).
4. What the reviewer should do next (see `docs/reviewer-guide.md`): confirm a correct suggestion,
   or type the right value; for a red field caused by a blurred page, ask for a new scan.

Reasons you will see and what to tell the person:

- "confidence 0.61 is below the threshold 0.85": the reader was not sure enough; check the value on the scan.
- "the reading failed (rate_limited)" or other errors: the model could not answer; read it from the scan.
- "the page was too blurred to read": nothing was read; ask for a sharper scan or type every field.
- "no value was found": the reader found nothing beside the label; the field may be empty on the form.

## 4. Record a person's review (only under rule 2)

`POST /documents/{id}/fields/{name}/review` with JSON:

- `{"action": "confirm", "reviewer": "<their name>"}`: the suggestion is correct (amber fields only).
- `{"action": "correct", "reviewer": "<their name>", "value": "<value they read>"}`.

The API refuses a review without a reviewer name (`422`), and `confirm` on a field with nothing
to confirm. Each review is appended to the audit trail; nothing is overwritten. When every field
is final, the document's `status` becomes `done`.

## Examples

- `examples/walkthrough.md`: a full conversation (submit, explain, a reviewer's correction).
- `evals/`: five cases this skill must pass, with a grader (`python skills/form-extraction-review/evals/grade.py`).
