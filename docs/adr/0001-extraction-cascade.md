# ADR 0001: Read form values with a cost-aware cascade

- Status: proposed
- Date: 2026-12-23
- Details: [../DESIGN.md](../DESIGN.md)

## Context

FormLens sends each form image to one vision model. To read filled-in values at scale we
need field-level F1 of at least 0.95 at the lowest cost per correctly extracted document.
Most scans repeat a few known layouts, many fields are easy (printed or neat), and the
vision model is the main cost and is rate limited on GitHub Models.

## Decision

Use a cascade: preprocess (OpenCV) → template memory (pgvector) → cheap OCR + rules →
vision model (`openai/gpt-4o`) for low-confidence fields only → human review. Each field
leaves the cascade as soon as its calibrated confidence reaches a configured threshold.
Every attempt at every stage is stored as an audit trail.

## Alternatives considered

- **One vision call per form** (today's approach). Simplest and strong on messy handwriting,
  but every field of every form pays model price and waits on rate limits, including easy
  ones. Its self-reported confidence is uncalibrated, so we can't tell when to trust it.
- **OCR only.** Nearly free and fast, but weak on handwriting, ticks and layout. On our
  messy-handwriting forms it would miss the 0.95 floor, sending most fields to people,
  whose time costs more than a model call.

## Consequences

- Cost tracks difficulty: easy fields cost almost nothing; only hard fields pay for the model.
- Accuracy is governed by one number per field type, but only if confidences are calibrated.
  That needs a labelled eval set with values, which we don't have yet.
- More moving parts: four stages to test, tune and monitor, and per-stage metrics to watch.
- The audit trail adds a table that grows with every field attempt.
- Rate limits degrade the system to human review rather than to failure.
