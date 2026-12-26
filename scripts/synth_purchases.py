"""Synthetic purchases: bills, strips, cartons (with QR codes) and PDF invoices, with labels.

    python -m scripts.synth_purchases --out data/photos_synthetic/drawn      # 4 shops x 4 bills + strips + cartons + PDFs

Every shop, product, batch, patient and doctor here is invented. The images are drawn, then made
to look photographed (perspective, rotation, blur, noise, foil glare), so they exercise the
pipeline but say nothing about real photos: rendered text is far easier to OCR than a crumpled
thermal bill. Tests use small ones; the eval smoke run uses the full set (labelled "synthetic").
Labels use the same format as data/labels/purchases.jsonl (scripts/label_purchases.py).
"""
from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_M = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"

PRODUCTS = [
    ("Examplol 500 Tablets", "EXL"), ("Testamide 40 Tablets", "TST"), ("Placebin Syrup 100ml", "PLB"),
    ("Mockacillin 250 Capsules", "MCK"), ("Fakeazole Cream 15g", "FKZ"), ("Dummyprazole 20 Tablets", "DMZ"),
    ("Samplofen 400 Tablets", "SMP"), ("Inventin D3 Sachet", "INV"),
]


@dataclass(frozen=True)
class Shop:
    name: str
    licence: str
    address: str
    font_size: int
    columns: tuple[str, ...]          # column order in the items table
    header_left: bool


SHOPS = [
    Shop("Sample Medicals", "MH-PZ1-204518", "12 Example Road, Pune", 26, ("product", "batch", "exp", "qty", "mrp"), True),
    Shop("Demo Pharmacy", "KA-B12-778201", "4 Test Street, Bengaluru", 24, ("product", "qty", "batch", "exp", "mrp"), False),
    Shop("Fictive Chemists", "DL-WZ3-110945", "88 Mock Lane, Delhi", 28, ("product", "batch", "qty", "exp", "mrp"), True),
    Shop("Placeholder Drug House", "TN-CH2-600114", "7 Invented Nagar, Chennai", 25,
         ("product", "exp", "batch", "mrp", "qty"), False),
]
COL_TITLE = {"product": "Product", "batch": "Batch", "exp": "Exp", "qty": "Qty", "mrp": "MRP"}
COL_W = {"product": 380, "batch": 250, "exp": 120, "qty": 80, "mrp": 130}


def _batch(rng: random.Random, prefix: str) -> str:
    style = rng.choice(["{p}{n:05d}", "{p}-{n:04d}", "{y}{p}{n:03d}", "{p}{y}{m}{n:03d}"])
    return style.format(p=prefix, n=rng.randint(1, 99999) % (10 ** 5), y=rng.choice(["24", "25", "26"]),
                        m=rng.choice("ABCDEFGHJKL"))


def _item(rng: random.Random) -> dict:
    name, prefix = rng.choice(PRODUCTS)
    mm, yy = rng.randint(1, 12), rng.choice([2027, 2028, 2029])
    return {"product": name, "batch": _batch(rng, prefix), "mfg": None, "exp": f"{mm:02d}/{yy % 100:02d}",
            "qty": rng.choice([1, 2, 3, 10]), "mrp": round(rng.uniform(20, 480), 2)}


def _photo(img: np.ndarray, rng: random.Random, strength: float = 1.0) -> np.ndarray:
    """Paper on a dark table: random perspective, a little blur and sensor noise."""
    h, w = img.shape[:2]
    pad = int(0.12 * max(h, w))
    canvas = np.full((h + 2 * pad, w + 2 * pad, 3), (40, 45, 50), np.uint8)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    j = lambda: rng.uniform(-0.06, 0.06) * w * strength  # noqa: E731
    dst = np.float32([[pad + j(), pad + j()], [pad + w + j(), pad + j()], [pad + w + j(), pad + h + j()],
                      [pad + j(), pad + h + j()]])
    m = cv2.getPerspectiveTransform(src, dst)
    canvas = cv2.warpPerspective(img, m, (canvas.shape[1], canvas.shape[0]), dst=canvas,
                                 borderMode=cv2.BORDER_TRANSPARENT)
    canvas = cv2.GaussianBlur(canvas, (3, 3), 0.6 * strength)
    noise = np.random.default_rng(rng.randint(0, 10 ** 6)).normal(0, 4 * strength, canvas.shape)
    return np.clip(canvas.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def bill(shop: Shop, items: list[dict], *, invoice_no: str, date: str, rng: random.Random,
         photo: bool = True, col_w: dict[str, int] | None = None) -> tuple[np.ndarray, dict]:
    COL_W = {**globals()["COL_W"], **(col_w or {})}  # noqa: N806  (wider columns for long real product names)
    width = sum(COL_W[c] for c in shop.columns) + 80
    height = 520 + 60 * len(items)
    im = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(im)
    f, fb = ImageFont.truetype(FONT, shop.font_size), ImageFont.truetype(FONT_B, shop.font_size + 10)
    x0 = 40 if shop.header_left else width // 2 - 260
    y = 30
    d.text((x0, y), shop.name.upper(), font=fb, fill="black")
    y += shop.font_size + 24
    d.text((x0, y), shop.address, font=f, fill="black")
    y += shop.font_size + 12
    d.text((x0, y), f"D.L. No: {shop.licence}", font=f, fill="black")
    y += shop.font_size + 24
    d.text((40, y), f"Bill No: {invoice_no}", font=f, fill="black")
    d.text((width - 340, y), f"Date: {date}", font=f, fill="black")
    y += shop.font_size + 14
    d.text((40, y), "Patient: Test Person", font=f, fill="black")
    y += shop.font_size + 10
    d.text((40, y), "Dr. Example Doctor", font=f, fill="black")
    y += shop.font_size + 24
    d.line((30, y - 8, width - 30, y - 8), fill="black", width=2)
    x = 40
    for c in shop.columns:
        d.text((x, y), COL_TITLE[c], font=f, fill="black")
        x += COL_W[c]
    y += shop.font_size + 16
    d.line((30, y - 6, width - 30, y - 6), fill="black", width=1)
    for it in items:
        x = 40
        for c in shop.columns:
            v = it[c]
            d.text((x, y), f"{v:.2f}" if c == "mrp" else str(v), font=f, fill="black")
            x += COL_W[c]
        y += shop.font_size + 22
    d.line((30, y, width - 30, y), fill="black", width=1)
    total = sum(it["mrp"] * it["qty"] for it in items)
    d.text((width - 360, y + 16), f"Total: {total:.2f}", font=fb, fill="black")
    img = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
    label = {"input_type": "bill", "pharmacy_name": shop.name, "pharmacy_licence": shop.licence,
             "invoice_no": invoice_no, "purchase_date": date, "items": items}
    return (_photo(img, rng) if photo else img), label


def qr_image(payload: str, module_px: int = 6) -> np.ndarray:
    q = cv2.QRCodeEncoder.create().encode(payload)
    q = cv2.resize(q, None, fx=module_px, fy=module_px, interpolation=cv2.INTER_NEAREST)
    return cv2.copyMakeBorder(q, 4 * module_px, 4 * module_px, 4 * module_px, 4 * module_px,
                              cv2.BORDER_CONSTANT, value=255)


def h2_payload(it: dict, mfg: str) -> str:
    """A Schedule H2-style "key: value" payload with the eight required particulars."""
    return "\n".join([f"UPIC: 89{random.Random(it['batch']).randint(10 ** 9, 10 ** 10 - 1)}",
                      f"Generic Name: {it['product']}", f"Brand Name: {it['product'].split()[0]}",
                      "Manufacturer: Sample Pharma Pvt Ltd, Baddi", f"Batch No: {it['batch']}",
                      f"Mfg Date: {mfg}", f"Exp Date: {it['exp_full']}", "Mfg Lic No: HP/25/0001"])


def label_panel(it: dict, mfg: str, *, w: int = 900, h: int = 520, foil: bool, rng: random.Random,
                qr: str | None = None) -> np.ndarray:
    """A strip's or carton's printed panel: product, B.No., MFD, EXP, MRP (and maybe a QR)."""
    if foil:   # brushed-metal gradient
        g = np.tile(np.linspace(150, 205, w, dtype=np.float32), (h, 1))
        g += np.random.default_rng(rng.randint(0, 10 ** 6)).normal(0, 5, (h, w))
        im = Image.fromarray(np.clip(g, 0, 255).astype(np.uint8)).convert("RGB")
    else:
        im = Image.new("RGB", (w, h), (236, 240, 245))
    d = ImageDraw.Draw(im)
    ink = (25, 30, 90) if foil else "black"
    d.text((40, 40), it["product"], font=ImageFont.truetype(FONT_B, 44), fill=ink)
    fm = ImageFont.truetype(FONT_M, 34)
    d.text((40, 150), f"B.No.: {it['batch']}", font=fm, fill=ink)
    d.text((40, 210), f"MFD.: {mfg}", font=fm, fill=ink)
    d.text((40, 270), f"EXP.: {it['exp_full']}", font=fm, fill=ink)
    d.text((40, 330), f"M.R.P. Rs. {it['mrp']:.2f}", font=fm, fill=ink)
    d.text((40, 400), "Mfd. by: Sample Pharma Pvt. Ltd., Baddi", font=ImageFont.truetype(FONT, 24), fill=ink)
    img = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
    qw = 0
    if qr:
        q = cv2.cvtColor(qr_image(qr, 5), cv2.COLOR_GRAY2BGR)
        qh, qw = q.shape[:2]
        if qh < h and qw < w // 2:
            img[h - qh - 20:h - 20, w - qw - 20:w - 20] = q
    if foil:   # specular glare blobs, kept off the text column and off the QR code
        right = w - 60 - (qw + 40 if qr else 0)
        for _ in range(3):
            cx, cy = rng.randint(w // 2 + 80, max(w // 2 + 81, right)), rng.randint(40, h - 40)
            cv2.ellipse(img, (cx, cy), (rng.randint(30, 70), rng.randint(12, 30)), rng.uniform(0, 180), 0, 360,
                        (255, 255, 255), -1)
        img = cv2.GaussianBlur(img, (5, 5), 0)
    return img


def strip_or_carton(kind: str, rng: random.Random, qr_mode: str | None = None) -> tuple[np.ndarray, dict]:
    it = _item(rng)
    mfg_m, exp_y = rng.randint(1, 12), int("20" + it["exp"][-2:])
    fmt = rng.choice(["mm/yy", "mm/yyyy", "mon-yy"])
    mon = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
    em = int(it["exp"][:2])
    as_fmt = {"mm/yy": lambda m, y: f"{m:02d}/{y % 100:02d}", "mm/yyyy": lambda m, y: f"{m:02d}/{y}",
              "mon-yy": lambda m, y: f"{mon[m - 1]}-{y % 100:02d}"}[fmt]
    mfg = as_fmt(mfg_m, exp_y - 2)
    it = {**it, "exp_full": as_fmt(em, exp_y), "mfg": mfg}
    payload = None
    if qr_mode == "fields":
        payload = h2_payload(it, mfg)
    elif qr_mode == "url":
        payload = f"https://verify.example.invalid/p/{it['batch']}"
    img = label_panel(it, mfg, foil=(kind == "strip"), rng=rng, qr=payload)
    item = {"product": it["product"], "batch": it["batch"], "mfg": mfg, "exp": it["exp_full"], "qty": None,
            "mrp": it["mrp"]}
    return _photo(img, rng, 0.6), {"input_type": kind, "items": [item], "qr": qr_mode}


def pdf_invoice(shop: Shop, items: list[dict], *, invoice_no: str, date: str) -> tuple[bytes, dict]:
    import pymupdf
    doc = pymupdf.open()
    p = doc.new_page(width=595, height=842)
    p.insert_text((40, 50), shop.name.upper(), fontsize=16)
    p.insert_text((40, 70), shop.address, fontsize=10)
    p.insert_text((40, 86), f"D.L. No: {shop.licence}", fontsize=10)
    p.insert_text((40, 110), f"Invoice No: {invoice_no}", fontsize=10)
    p.insert_text((380, 110), f"Date: {date}", fontsize=10)
    p.insert_text((40, 126), "Patient: Test Person   Dr. Example Doctor", fontsize=10)
    cols, widths = ["Product", "Batch", "Exp", "Qty", "MRP"], [210, 100, 60, 50, 70]
    y = 150
    for row in [cols] + [[it["product"], it["batch"], it["exp"], str(it["qty"]), f"{it['mrp']:.2f}"] for it in items]:
        x = 40
        for wd, text in zip(widths, row):
            r = pymupdf.Rect(x, y, x + wd, y + 20)
            p.draw_rect(r, color=(0, 0, 0), width=0.5)
            p.insert_text((x + 3, y + 14), text, fontsize=9)
            x += wd
        y += 20
    label = {"input_type": "pdf_invoice", "pharmacy_name": shop.name, "pharmacy_licence": shop.licence,
             "invoice_no": invoice_no, "purchase_date": date, "items": items}
    return doc.tobytes(), label


def make_set(out: Path, seed: int = 7, bills_per_shop: int = 4, strips: int = 6, cartons: int = 6,
             pdfs: int = 3) -> Path:
    """Write images + labels (out/labels.jsonl). Returns the labels path."""
    rng = random.Random(seed)
    out.mkdir(parents=True, exist_ok=True)
    labels = []
    for si, shop in enumerate(SHOPS):
        for b in range(bills_per_shop):
            items = [_item(rng) for _ in range(rng.randint(2, 4))]
            img, lab = bill(shop, items, invoice_no=f"{si + 1}{b + 101:04d}",
                            date=f"{rng.randint(1, 28):02d}/{rng.randint(1, 11):02d}/2026", rng=rng)
            name = f"bill_shop{si + 1}_{b + 1:02d}.jpg"
            cv2.imwrite(str(out / name), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
            labels.append({"photo": name, **lab, "shop": f"shop{si + 1}"})
    for kind, n in (("strip", strips), ("carton", cartons)):
        for i in range(n):
            qr_mode = ["fields", "url", None][i % 3] if kind == "carton" else (["fields", None][i % 2] if i < 2 else None)
            img, lab = strip_or_carton(kind, rng, qr_mode)
            name = f"{kind}_{i + 1:02d}.jpg"
            cv2.imwrite(str(out / name), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
            labels.append({"photo": name, **lab})
    for i in range(pdfs):
        shop = SHOPS[i % len(SHOPS)]
        data, lab = pdf_invoice(shop, [_item(rng) for _ in range(3)], invoice_no=f"INV-{i + 1:03d}",
                                date=f"{i + 3:02d}/12/2026")
        name = f"invoice_{i + 1:02d}.pdf"
        (out / name).write_bytes(data)
        labels.append({"photo": name, **lab})
    path = out / "labels.jsonl"
    path.write_text("".join(json.dumps(x) + "\n" for x in labels))
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/photos_synthetic/drawn"))
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    print(make_set(a.out, a.seed))


if __name__ == "__main__":
    main()
