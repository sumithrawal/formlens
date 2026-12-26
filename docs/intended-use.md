# BatchWatch: intended use

## What it is for

BatchWatch helps one household notice when a medicine it bought appears on India's monthly lists of drugs
found Not of Standard Quality (NSQ) or spurious. You upload a photo of a bill, strip or carton, or a PDF
invoice. BatchWatch reads the batch number, product and expiry, and compares them with the lists. It checks
again whenever a new list arrives.

- **Users:** a member of the household, on their own box (localhost). There is no login.
- **Output:** a *possible match* for a person to look at, with the reasons: the batch read against the listed
  batch, how similar the products are, and whether the expiry agrees. Nothing becomes a "confirmed" match
  unless a named person confirms it.
- **Lists used:** the CDSCO portal, the CDSCO monthly PDFs and, optionally, the Maharashtra FDA page, fetched
  politely to this box and never republished (`docs/alerts.md`).

## What it is not for

- **Not medical advice.** A match, even a confirmed one, does not say what to do about a medicine. Every
  message ends: "Don't stop a prescribed medicine on your own; show this to your pharmacist or doctor."
- **Not proof that a pack is genuine.** No match means the batch read was not found on the lists loaded so far.
  It does not mean the pack is genuine. A QR code that scans proves nothing either, since a copied QR scans
  just as well.
- **Not proof that a pack is affected.** A strong match means the batch *as read* equals a listed batch.
  Look-alike characters (O/0, I/1, S/5) can make an unlisted batch read as a listed one (`docs/risk.md`).
- **Not a complete check.** Alerts without a batch number (51 of 9,537 rows) are never matched. Photos the blur
  check rejects are not read (the user is asked to retake them). The lists lag the regulator's findings.
- **Not for pharmacies, regulators or clinical use**, and not for anyone else's data. It is a private tool. Wider
  use would need permission from the regulators to reproduce their lists, plus a login and roles.

## Before relying on it

- Read the numbers in `README.md` and `reports/batchwatch_matrix.md`. Most are measured on planted or synthetic
  data, and the real-photo rows are pending.
- Look at the stored page of your first few real bills, to check that the redaction worked (`docs/privacy.md`).
- Keep the pack and the bill of anything matched, and take both to the pharmacist.
