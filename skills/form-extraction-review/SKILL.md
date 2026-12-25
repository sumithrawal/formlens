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
4. Do not round, reformat or "fix" values. Report them exactly as returned. A multi-line value
   (an address, a list of names) keeps its line breaks, inside quotes:
   ```
   - mail_to (amber): suggested, not checked:
     "Dr. Phil P. Hunter
     Route 5 Box 113
     Greeneville, TN 37743"
   ```
5. Confidence is only meaningful against the threshold in `reason`. Do not invent thresholds or
   call a confidence "high" or "low" on your own.

## 1. Submit a form

First get the field list (ask the person which template the form uses if you do not know its id):
`GET /templates/{template_id}` returns `cascade_fields`, the template's
fields with their label positions (`label_box: [x0, y0, x1, y1]`, pixels on the original
image), already in the shape `POST /documents` takes. Use it unchanged.

- `has_label_boxes: false` means some fields have no position. Submit only `cascade_fields` if
  the person agrees, and tell them which fields were left out. If `cascade_fields` is empty, stop:
  the template needs label positions first (a person adds `label_box` to its fields when they
  edit and confirm it, `POST /templates/{id}/decision`). Never guess positions.

Then `POST /documents` (multipart): `image` (the scan, ≤ 10 MB) and `fields` (that JSON list).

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
   must read the form), then amber. Within each colour, lowest `confidence` first; on a tie, keep
   the API's order.
3. The final fields with their values (and who set them, for blue ones). Ask the person to
   spot-check the green ones against the scan: on the FUNSD benchmark about 8% of
   machine-accepted fields were wrong (0.921 accuracy on test), so green means "accepted by the
   threshold", not "certainly right".
4. What the reviewer should do next (the reviewer guide `docs/reviewer-guide.md` in the FormLens repo has more, if you have it): confirm a correct suggestion,
   or type the right value; for a red field caused by a blurred page, ask for a new scan.

Reasons you will see and what to tell the person:

- "confidence 0.61 is below the threshold 0.85": the reader was not sure enough; check the value on the scan.
- "the reading failed (rate_limited)" or other errors: the model could not answer; read it from the scan.
- "the page was too blurred to read": nothing was read; ask for a sharper scan or type every field.
- "no value was found": the reader found nothing beside the label; the field may be empty on the form.

## 4. Record a person's review (only under rule 2)

One call per field, always. `POST /documents/{id}/fields/{name}/review` with JSON:

- `{"action": "confirm", "reviewer": "<their name>"}`: the suggestion is correct (amber fields only).
- `{"action": "correct", "reviewer": "<their name>", "value": "<value they read>"}`.

**Naming each field is a normal review.** If the person names every field they checked with its
value (or says that field's suggestion is right) and gives their name, record those fields directly.

**A group reference is a bulk confirm** ("all the amber ones are right", "the rest is fine, I'm
Asha"): first list back every
field you would record, by name, with the exact value for each. Record nothing until the person
confirms *that list* and gives their name. Then make one review call per field. If they change
anything in the list, list it back again.

The API refuses a review without a reviewer name (`422`), and `confirm` on a field with nothing
to confirm. Each review is appended to the audit trail; nothing is overwritten. Each call returns
the updated field. Before telling the person the document is complete, read it again
(`GET /documents/{id}/fields`) and say so only if `status` is `done` (every field final).

## Examples

- `examples/walkthrough.md`: a full conversation (submit, explain, a reviewer's correction).
- `evals/`: five cases this skill must pass, with a grader.

## How the eval is run

- **CI (automatic, no model, no API):** `tests/test_skill.py` checks that the example files have
  the API's real shape, that the reference answers pass, and that the grader catches broken
  answers. It uses the example files only.
- **Grading an agent (manual):** give the agent this file, `examples/`, and for each case in
  `evals/cases.json` its `response` file and `user` turns. The response file stands in for what
  the API returned, and any review calls are written down, not sent. Save each final reply and its
  calls as `answers/<id>.json` (`{"reply": "...", "calls": [{"method", "path", "json"}]}`) and run
  `python skills/form-extraction-review/evals/grade.py answers/`. Do not show the agent
  `cases.json`'s checks, `grade.py` or `evals/reference/`.
- **Live API (manual, optional):** start the API on localhost (`uvicorn app.main:app --host
  127.0.0.1`), submit real scans, and let a person do the reviews. Responses differ from the example
  files, so grade by hand against the hard rules above. It makes Stage 2 calls unless they are cached.
