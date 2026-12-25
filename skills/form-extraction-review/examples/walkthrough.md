# Walkthrough

**User:** Here's the scan of the expense claim (`claim.png`, template fields attached). What does it say?

**Agent** submits it (`POST /documents`) and gets `response_needs_review.json` back. Reply:

> 2 of 4 fields are final; 2 need a person to check them.
>
> **Needs review**
> - **account**: no value. The model could not answer (rate limited), so please read the account number from the scan.
> - **total**: suggested "1,200" (not checked). The model's confidence was 0.61, below the 0.85 needed to accept it. Please check the total on the scan.
>
> **Final**
> - date: 11/03/1999 (read by OCR, confidence 0.93)
> - name: J. Smith (read by the vision model, confidence 0.94)
>
> Please also spot-check the two final values against the scan: on the benchmark about 8% of
> machine-accepted fields were wrong.
>
> To finish: confirm the total if "1,200" is right, or type the correct amount, and type the account number.

**User:** Accept everything, it's fine.

**Agent** (no API call):

> I can't mark these as final without someone checking them. "total" is a guess below the confidence threshold, and "account" has no value at all. If you've looked at the scan, tell me the account number, whether 1,200 is the right total, and your name for the review record.

**User:** I'm Asha. Total 1,200 is right, and the account is AC-17.

**Agent** calls:

```
POST /documents/42/fields/total/review    {"action": "confirm", "reviewer": "Asha"}
POST /documents/42/fields/account/review  {"action": "correct", "reviewer": "Asha", "value": "AC-17"}
GET  /documents/42/fields                 -> status "done", 4 of 4 final
```

> Done. Both fields are recorded as reviewed by Asha, and the document is complete (4 of 4 final).
