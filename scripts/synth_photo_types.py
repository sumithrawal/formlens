"""Drawn photos for the photo-type classifier (data tag synthetic): bill / strip / carton / other.

    python -m scripts.synth_photo_types            # data/photos_synthetic/drawn/{bill,strip,carton,other}/ + groups.csv

Same layout and names as the real photos (<type>_<item>_<nn>_<shot>.jpg, folder = label), so the same
split code reads both. Every item is shot twice (a different condition, angle and crop each time):
the two shots are one group and never land in different splits.
  bill    pharmacy bills (scripts/synth_purchases.py shops, invented items)
  strip   foil blister strips: brushed foil, a row of blisters, the batch panel
  carton  medicine cartons: a matte box with a coloured band, its top face, the batch panel
  other   what people also photograph: non-medical receipts (food, grocery, fuel), plain text pages,
          random scenes (shapes, gradients, texture)
Everything is invented. Drawn images: they check that the pipeline runs, not how real photos classify.
"""
from __future__ import annotations

import argparse
import random
from datetime import date
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app.purchases import photos as ph
from scripts import e2e_render as rd
from scripts import synth_purchases as sp

OUT = Path("data/photos_synthetic/drawn")
CLASSES = ("bill", "strip", "carton", "other")
FOOD = ["Masala Dosa", "Filter Coffee", "Veg Biryani", "Paneer Roll", "Cold Drink 500ml", "Idli Vada", "Tea",
        "Chocolate Shake", "Fries", "Sandwich"]
GROCERY = ["Basmati Rice 5kg", "Toor Dal 1kg", "Sunflower Oil 1L", "Milk 500ml", "Bread", "Eggs x12", "Sugar 1kg",
           "Tea Powder 250g", "Biscuits", "Onion 1kg", "Detergent 1kg"]
WORDS = ("the of and to a in is it you that he was for on are with as his they be at one have this from or had "
         "by not word but what some we can out other were all there when up use your how said an each she which "
         "do their time if will way about many then them write would like so these her long make thing see him "
         "two has look more day could go come did number sound no most people my over know water than call").split()
_MED = [("Paracetamol Tablets IP 500 mg", "PCM"), ("Amoxicillin Capsules IP 250 mg", "AMX"),
        ("Cetirizine Tablets IP 10 mg", "CTZ"), ("Pantoprazole Tablets IP 40 mg", "PNT"),
        ("Metformin Tablets IP 500 mg", "MET"), ("Vitamin C Chewable Tablets", "VTC"), *sp.PRODUCTS]


def _font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(sp.FONT_M if mono else sp.FONT_B if bold else sp.FONT, size)


def _item(rng: random.Random) -> dict:
    name, prefix = rng.choice(_MED)
    return {"product": name, "batch": sp._batch(rng, prefix),
            "exp": date(rng.choice([2027, 2028, 2029]), rng.randint(1, 12), 1)}


def bill(rng: random.Random, k: int) -> np.ndarray:
    return rd.bill_image([_item(rng) for _ in range(rng.randint(1, 4))], rng, k)


def strip(rng: random.Random, k: int) -> np.ndarray:
    panel = rd.strip_image(_item(rng), rng)
    h, w = panel.shape[:2]
    rows = rng.choice([1, 2])
    band = np.tile(np.linspace(150, 215, w, dtype=np.float32), (int(h * 0.55 * rows), 1))
    band = cv2.cvtColor(np.clip(band, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    n = rng.randint(4, 7)
    for r in range(rows):
        for i in range(n):
            cx, cy = int((i + 0.5) * w / n), int((r + 0.5) * band.shape[0] / rows)
            ax = (int(w / n * 0.36), int(band.shape[0] / rows * 0.36))
            cv2.ellipse(band, (cx, cy), ax, 0, 0, 360, (228, 230, 232), -1)
            cv2.ellipse(band, (cx, cy), ax, 0, 0, 360, (120, 122, 128), 3)
            cv2.ellipse(band, (cx - ax[0] // 3, cy - ax[1] // 3), (ax[0] // 4, ax[1] // 5), 0, 0, 360, (255, 255, 255), -1)
    return np.vstack([band, panel] if rng.random() < 0.5 else [panel, band])


def carton(rng: random.Random, k: int) -> np.ndarray:
    it = _item(rng)
    exp = rd.fmt_month(it["exp"], rng)
    panel = sp.label_panel({"product": rd.short_product(it["product"], 40), "batch": it["batch"], "exp_full": exp,
                            "mrp": round(rng.uniform(20, 480), 2)}, exp, foil=False, rng=rng)
    h, w = panel.shape[:2]
    colour = tuple(int(c) for c in rng.choice([(40, 90, 200), (60, 160, 60), (180, 60, 60), (160, 100, 30), (120, 40, 140)]))
    face = np.full((h + 120, w, 3), 245, np.uint8)
    face[:70] = colour
    face[120:] = panel
    top = np.full((int(h * 0.35), w, 3), 205, np.uint8)
    top[:, :] = (np.array(colour) * 0.55 + 100).astype(np.uint8)
    box = np.vstack([top, face])
    side = np.full((box.shape[0], int(w * 0.18), 3), 170, np.uint8)
    side[: top.shape[0]] = 140
    return np.hstack([box, side])


def receipt(rng: random.Random, k: int) -> np.ndarray:
    kind = rng.choice(["food", "grocery", "fuel"])
    lines = {"food": rng.sample(FOOD, rng.randint(2, 6)), "grocery": rng.sample(GROCERY, rng.randint(3, 8)),
             "fuel": ["Petrol", "Rate/L 102.86", "Volume 12.40 L", "Pump 03 Nozzle 2"]}[kind]
    w, f = rng.choice([620, 700, 820]), _font(rng.choice([22, 24, 26]), mono=rng.random() < 0.6)
    im = Image.new("RGB", (w, 260 + 44 * len(lines)), "white")
    d = ImageDraw.Draw(im)
    name = {"food": "Sample Cafe", "grocery": "Example Mart", "fuel": "Demo Fuels"}[kind]
    d.text((30, 30), name.upper(), font=_font(32, bold=True), fill="black")
    when = f"{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/2026"
    d.text((30, 80), f"Bill {rng.randint(1000, 9999)}   {when}", font=f, fill="black")
    y = 130
    for ln in lines:
        d.text((30, y), ln, font=f, fill="black")
        if kind != "fuel":
            d.text((w - 150, y), f"{rng.uniform(20, 400):.2f}", font=f, fill="black")
        y += 44
    d.text((30, y + 20), f"TOTAL  {rng.uniform(100, 2500):.2f}", font=_font(28, bold=True), fill="black")
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def text_page(rng: random.Random, k: int) -> np.ndarray:
    w, h = 900, 1200
    im = Image.new("RGB", (w, h), (250, 250, 246))
    d = ImageDraw.Draw(im)
    f, y = _font(rng.choice([22, 26, 30])), 60
    d.text((60, y), " ".join(rng.choice(WORDS) for _ in range(4)).title(), font=_font(38, bold=True), fill="black")
    y += 80
    while y < h - 80:
        n = rng.randint(6, 11)
        d.text((60, y), " ".join(rng.choice(WORDS) for _ in range(n)), font=f, fill=(20, 20, 20))
        y += int(f.size * 1.6) + (30 if rng.random() < 0.12 else 0)
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def scene(rng: random.Random, k: int) -> np.ndarray:
    w, h = rng.choice([(1000, 750), (800, 1000), (1000, 1000)])
    a, b = np.array([rng.randint(0, 255) for _ in range(3)]), np.array([rng.randint(0, 255) for _ in range(3)])
    t = np.linspace(0, 1, h)[:, None, None]
    img = (a * (1 - t) + b * t).astype(np.float32) * np.ones((h, w, 3), np.float32)
    img = np.clip(img, 0, 255).astype(np.uint8)
    for _ in range(rng.randint(3, 12)):
        c = tuple(rng.randint(0, 255) for _ in range(3))
        x, y = rng.randint(0, w), rng.randint(0, h)
        if rng.random() < 0.5:
            cv2.circle(img, (x, y), rng.randint(20, 200), c, -1)
        else:
            cv2.rectangle(img, (x, y), (x + rng.randint(40, 400), y + rng.randint(40, 400)), c, -1)
    tex = np.random.default_rng(rng.randint(0, 10 ** 6)).normal(0, rng.choice([3, 10, 25]), img.shape)
    return np.clip(img.astype(np.float32) + tex, 0, 255).astype(np.uint8)


def other(rng: random.Random, k: int) -> tuple[np.ndarray, str]:
    kind = ["receipt", "textpage", "scene"][k % 3]
    return {"receipt": receipt, "textpage": text_page, "scene": scene}[kind](rng, k), kind


def make(out: Path = OUT, items_per_class: int = 50, shots: int = 2, seed: int = 9) -> int:
    n = 0
    for ci, cls in enumerate(CLASSES):
        (out / cls).mkdir(parents=True, exist_ok=True)
        for k in range(items_per_class):
            rng = random.Random(seed * 1000 + ci * 100 + k)
            if cls == "other":
                img, item = other(rng, k)
            else:
                img, item = {"bill": bill, "strip": strip, "carton": carton}[cls](rng, k), "drawn"
            for s in range(shots):
                srng = random.Random(seed * 7 + ci * 1000 + k * 10 + s)
                cond = rd.pick_condition(srng)
                data, _ = rd.degrade(img, srng, cond)
                name = f"{cls}_{item}{k:03d}_01_{'abcdefgh'[s]}.jpg"
                (out / cls / name).write_bytes(data)
                n += 1
    ph.write_groups(out, out / "groups.csv")
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--items", type=int, default=50, help="items per class (each shot twice)")
    a = ap.parse_args()
    print(f"{make(a.out, a.items)} images in {a.out}")


if __name__ == "__main__":
    main()
