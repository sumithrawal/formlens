# Intended use

> This page covers the FormLens engine (R1-R15). BatchWatch, the application built on it, has its own intended
> use: [docs/intended-use.md](../intended-use.md).

> Validation-style documentation, not a GAMP 5 / Part 11 compliance claim.

## What FormLens is for

FormLens turns scanned paper forms into typed field values. It decides, field by field, whether a
value can be accepted without a person, and sends everything else to a person to check. Every
reading and every human decision is recorded.

- **Input:** a scan or photo of a form (PNG/JPEG, up to 10 MB), plus the field list of a confirmed
  template (field names and where each label sits on the page).
- **Output:** per field, either a **final** value (accepted by a machine stage whose calibrated
  confidence reached the threshold, or set by a named person), or **needs review**, with the reason.
- **Users:**
  - an operator who submits scans;
  - a reviewer who confirms or corrects open fields;
  - an engineer who runs the evals and changes thresholds;
  - (until v1.1.0) an AI agent using the `/documents` API. That skill is replaced by BatchWatch's
    `skills/match-review/SKILL.md`, which reviews `/matches` (R15).

## Conditions of use

- A person reviews every field the system does not accept, and every field on an unreadable page.
- Thresholds are chosen on validation forms, against the accuracy floor (R1). Today no threshold
  meets the floor on FUNSD (R2 not met), so the configured default is not a validated setting.
- Accuracy figures apply to forms like FUNSD (scanned 1980s–90s business forms, English, printed
  and typed). For other forms, measure first, using the same eval scripts on a labelled sample.
- Costs are notional (list prices and an assumed ₹0.83 per field for a person) and are used to
  compare options, not to invoice anyone.

## Not intended for

- Decisions about a person (medical, legal, financial, employment) without a human checking
  every field that feeds the decision. Machine-accepted fields are right about 92 times in 100 on
  FUNSD, not always.
- Records that must meet a regulation such as 21 CFR Part 11 or EU GMP Annex 11. FormLens has no
  electronic signatures, no user authentication or roles, no validated hosting, and no controlled
  retention.
- Handwriting-heavy forms, non-Latin scripts, or tables with many rows: these have not been measured.
- Unattended use with a vision model whose calibration was not fitted on similar forms.
