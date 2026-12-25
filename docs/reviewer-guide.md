# Reviewer guide

You check the fields that the machine was not sure about. You do not need to know how
FormLens works inside. This page covers what the colours mean, what to check, and how to correct a field.

## What the colours mean

Every field on a form has one of four colours.

| Colour | Status | What it means | What you do |
|---|---|---|---|
| Green | Final | The machine read it and was confident enough to accept it. | Nothing. Glance at it only if something looks odd. |
| Blue | Final | A person (maybe you) already checked or typed it. The reviewer's name is recorded. | Nothing. |
| Amber | Needs review | The machine has a **suggestion**, but it was not confident enough. | Compare the suggestion with the paper form. Confirm it or type the right value. |
| Red | Needs review | The machine has **no value**: the page was too blurred, the reader failed, or the box looked empty. | Read the field from the form and type it. If the whole page is red because it is blurred, ask for a new scan. |

A form is **done** when every field is green or blue.

## What "confidence" means

Each machine reading comes with a confidence between 0 and 1. It has been adjusted so that it
works like a probability. For example, of all the fields at about 0.90, about 9 in 10 were right
when we tested. A field is accepted automatically only when its confidence reaches the
**threshold** (for example 0.85). The reason shown next to each field states its confidence and
the threshold, for example "confidence 0.61 is below the threshold 0.85".

Even green fields are not perfect. In testing, about 92 in 100 machine-accepted fields matched the
benchmark's answer, and when we looked at the misses by hand, most were mistakes in the benchmark's
own answer key. That is why amber and red fields come to you rather than being guessed.

## What to check on an amber field

1. Find the field on the scan (the field's label is printed next to it).
2. Compare the suggestion **character by character**: digits (1 and 7, 0 and 8), decimal
   points versus commas (1.000 is not 1,000), dates (day and month order), and names.
3. Check it is the answer to the **right question**. The machine sometimes reads the box next
   to the one you want.
4. If it matches exactly, **confirm** it. If anything differs, **correct** it: type the value as
   written on the form.

Do not tidy values up. Type what the form says, including its own format (for example "11/03/99").

## How to correct a field

In whatever screen or assistant you use, choose **Confirm** (the suggestion is right) or
**Correct** (type the right value), and give **your name**. A review without a name is refused.

Behind the scenes this is one API call per field:

```
POST /documents/{id}/fields/{name}/review
{"action": "confirm", "reviewer": "Your Name"}
{"action": "correct", "reviewer": "Your Name", "value": "what the form says"}
```

Every reading and every review is kept: a correction is added as a new entry, and nothing is
overwritten or deleted. Anyone can later see who set a value, when, and what the machine had suggested.

## When to stop and ask

- The page is blurred, cut off or upside down: ask for a new scan instead of guessing.
- The form has two answers for one question, or none: type what is there and tell whoever handles
  the form. Do not choose one answer silently.
- An assistant tells you a field is "final" but it shows as amber or red: it is not final. Check it yourself.
