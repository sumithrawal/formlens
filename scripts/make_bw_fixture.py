"""Write the synthetic alert list the CI gate plants from: tests/fixtures/batchwatch/alerts.jsonl.

    python -m scripts.make_bw_fixture            # fixed seed; re-running gives the same file

Regulator lists may not be reproduced, so CI never sees them. These rows are invented in the shapes the
real lists have: portal rows, PDF copies of some of them (a few printing a leading zero the portal
drops), one cell with two batches, and batch numbers reused by a different product and maker.
Product names are common generic names with made-up strengths and makers; every batch is random.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

OUT = Path("tests/fixtures/batchwatch/alerts.jsonl")
GENERICS = ["Paracetamol Tablets IP", "Amoxicillin Capsules IP", "Pantoprazole Gastro-resistant Tablets IP",
            "Metformin Hydrochloride Tablets IP", "Cetirizine Tablets IP", "Azithromycin Tablets IP",
            "Ibuprofen Tablets IP", "Omeprazole Capsules IP", "Atorvastatin Tablets IP", "Amlodipine Tablets IP",
            "Ciprofloxacin Tablets IP", "Diclofenac Sodium Tablets IP", "Ranitidine Tablets IP",
            "Calcium Carbonate and Vitamin D3 Tablets IP", "Ondansetron Tablets IP", "Cough Syrup",
            "Telmisartan Tablets IP", "Montelukast Sodium Tablets IP", "Levocetirizine Tablets IP",
            "Domperidone Tablets IP", "Folic Acid Tablets IP", "Ferrous Sulphate Tablets IP"]
MAKERS = ["Sample Pharma Pvt Ltd", "Example Labs", "Demo Remedies", "Placeholder Healthcare", "Mock Biotech"]
LABS = ["CDL, Kolkata", "RDTL, Chandigarh", "CDTL, Mumbai", "RDTL, Guwahati", "CDTL, Hyderabad"]
STYLES = ["{L}{L}{d}{d}{d}{d}{d}", "{L}{L}{d}{d}{d}{d}{L}", "{d}{d}{d}-{d}{d}{d}", "{L}{L}{L}{d}{d}{d}{d}{d}",
          "{L}{d}{d}{d}{d}{d}", "{d}{L}{L}{d}{d}{d}{d}", "{L}{L}{d}{d}/{d}{d}{d}"]


def batch(rng: random.Random) -> str:
    out = []
    style = rng.choice(STYLES)
    i = 0
    while i < len(style):
        if style.startswith("{L}", i):
            out.append(rng.choice("ABCDEFGHJKLMNPRSTUVWXYZ"))
            i += 3
        elif style.startswith("{d}", i):
            out.append(rng.choice("0123456789"))
            i += 3
        else:
            out.append(style[i])
            i += 1
    return "".join(out)


def make(seed: int = 2026, n: int = 120) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        y, m = rng.choice([2025, 2026]), rng.randint(1, 12)
        ey, em = y + rng.choice([1, 2, 3]), rng.randint(1, 12)
        strength = rng.choice(["250 mg", "500 mg", "650 mg", "40 mg", "10 mg", "5 mg", "100 ml"])
        rows.append({"kind": "spurious" if i % 15 == 0 else "nsq",
                     "product_raw": f"{rng.choice(GENERICS)} {strength}",
                     "brand_raw": None, "batch_raw": batch(rng), "exp_raw": f"{em:02d}/{ey}",
                     "manufacturer": rng.choice(MAKERS), "reason": rng.choice(["Assay", "Dissolution", "Description"]),
                     "lab": rng.choice(LABS), "source": "cdsco_portal", "alert_month": f"{y}-{m:02d}-01",
                     "fetched_at": "2026-12-25T20:50:00+00:00"})
    for r in rng.sample(rows, 20):          # PDF copies; a few print the zero the portal dropped
        b = r["batch_raw"]
        rows.append({**r, "source": "cdsco_pdf", "batch_raw": ("0" + b) if rng.random() < 0.3 and b[0].isalpha() else b})
    two = rows[3]
    rows.append({**two, "batch_raw": f"{two['batch_raw']}, {batch(rng)}", "lab": "CDTL, Chennai"})   # two batches, one cell
    for r in rng.sample(rows[:n], 6):        # makers reuse numbers: same batch, different product and maker
        rows.append({**r, "product_raw": f"{rng.choice(GENERICS)} 20 mg", "manufacturer": "Other Maker Ltd",
                     "lab": "RDTL, Guwahati"})
    return rows


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = make()
    OUT.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    print(f"{OUT}: {len(rows)} synthetic alert rows")


if __name__ == "__main__":
    main()
