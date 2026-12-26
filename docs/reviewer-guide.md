# Reviewer guide

You check the matches BatchWatch found between a medicine you bought and the regulator's Not of Standard
Quality (NSQ) or spurious lists. You do not need to know how BatchWatch works inside. This page covers what
a match shows, what to check, and how to record your decision.

BatchWatch never decides on its own. Every match starts as **pending**, and only a person can confirm or
reject it.

Don't stop a prescribed medicine on your own; show this to your pharmacist or doctor.

## What a match shows

`GET /matches` lists pending matches, best first. Each match shows two rows side by side:

- **purchase:** what was read from your bill, strip or carton (product, batch, expiry);
- **alert:** the regulator's list entry (product, batch, expiry, NSQ or spurious, month, source).

It also shows the **reasons** and, when one was stored, the **photo** of your purchase (`crop_url`, with
personal details on bills blacked out).

| Tier | What it means | What you do |
|---|---|---|
| Strong | Same batch, similar product name. | Check the batch on the pack itself, then confirm or reject. |
| Possible | The batch differs by one look-alike character (for example the letter O and the digit 0), or the product was not read. | Read the batch on the pack character by character. This is often a reading mistake. |
| Weak | Same batch number, clearly different product. Not in the default list; ask for `tier=weak`. | Usually reject: batch numbers repeat across makers. |

## What to check

1. Find the batch on the strip or carton (often "B. No." or "Batch"), not only on the bill.
2. Compare it with the alert's batch **character by character**: 0 and O, 1 and I, 5 and S, 8 and B.
3. Compare the product and strength (for example 500 mg against 650 mg), and the maker if the list names one.
4. Compare the expiry date if both rows have one.

## How to record a decision

Choose **confirm** (it is the listed batch) or **reject** (it is not). Give **your name** and **your reason**
in your own words. A decision without either is refused. If you change your mind later, **reopen** it with
a reason.

Behind the scenes this is one API call:

```
POST /matches/{id}/decision
{"action": "confirm", "actor": "Your Name", "reason": "batch EXL-24017 on the strip matches the list"}
{"action": "reject",  "actor": "Your Name", "reason": "the strip says EXL24D17, a different batch"}
```

Every proposal and every decision is kept as its own event, with a snapshot of both rows. Nothing is
overwritten or deleted, so anyone can later see who decided, when, why, and what the rows said then.

## When to stop and ask

- The photo is blurred or the batch is cut off: look at the pack itself, or take a new photo.
- A match is confirmed: keep the pack and the bill, and show them to your pharmacist or doctor. Don't stop
  the medicine on your own.
- An assistant tells you a pending match "is fake" or "is on the list": it is not confirmed. Check it yourself.
