"""Render planted purchases onto synthetic bill and strip images, then make them look photographed.

Every image gets one "condition" (mild / moderate / harsh) that sets all its damage at once:
rotation, perspective, Gaussian blur, specular glare (white blobs that can land on text), sensor
noise and a JPEG round trip (WhatsApp-style quality). The parameters are returned with the image so
a miss can be traced to what was done to it. Fixed seed in, same bytes out.

These are drawn images with clean fonts: easier than a crumpled thermal bill. They test that the
stages fit together and where items get lost, not how often a real photo is read.
"""
from __future__ import annotations

import random
from datetime import date

import cv2
import numpy as np
from PIL import ImageFont

from scripts import synth_purchases as sp

CONDITIONS = {   # name: (weight, rotation deg, perspective jitter, blur sigma, glare blobs, noise sigma, JPEG quality)
    "mild": (0.4, 2.0, 0.03, 0.6, 0, 3.0, 85),
    "moderate": (0.4, 5.0, 0.05, 1.2, 1, 5.0, 70),
    "harsh": (0.2, 9.0, 0.08, 2.0, 2, 8.0, 50),
}
LONG_SIDE = 1600   # drawings are scaled to about what Stage 0 keeps of a phone photo (it caps pages at 1600 px)
_MON = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


def pick_condition(rng: random.Random) -> str:
    names = list(CONDITIONS)
    return rng.choices(names, weights=[CONDITIONS[c][0] for c in names])[0]


def fmt_month(d: date | None, rng: random.Random) -> str:
    if d is None:
        return ""
    return rng.choice([f"{d.month:02d}/{d.year % 100:02d}", f"{d.month:02d}/{d.year}",
                       f"{_MON[d.month - 1]}-{d.year % 100:02d}", f"{_MON[d.month - 1]}.{d.year}"])


def short_product(name: str, limit: int = 40) -> str:
    """Bills cut long names; keep whole words up to `limit` characters."""
    name = " ".join(name.split())
    if len(name) <= limit:
        return name
    cut = name[:limit].rsplit(" ", 1)[0]
    return cut or name[:limit]


def degrade(img: np.ndarray, rng: random.Random, condition: str) -> tuple[bytes, dict]:
    _, rot, persp, blur, glare, noise, quality = CONDITIONS[condition]
    f = LONG_SIDE / (max(img.shape[:2]) * 1.24)       # the photo (with the table around it) ends up ~1600 px
    img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    h, w = img.shape[:2]
    pad = int(0.12 * max(h, w))
    canvas = np.full((h + 2 * pad, w + 2 * pad, 3), (40, 45, 50), np.uint8)
    angle = rng.uniform(-rot, rot)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    j = lambda: rng.uniform(-persp, persp) * w  # noqa: E731
    dst = np.float32([[pad + j(), pad + j()], [pad + w + j(), pad + j()], [pad + w + j(), pad + h + j()],
                      [pad + j(), pad + h + j()]])
    m = cv2.getPerspectiveTransform(src, dst)
    canvas = cv2.warpPerspective(img, m, (canvas.shape[1], canvas.shape[0]), dst=canvas, borderMode=cv2.BORDER_TRANSPARENT)
    r = cv2.getRotationMatrix2D((canvas.shape[1] / 2, canvas.shape[0] / 2), angle, 1.0)
    canvas = cv2.warpAffine(canvas, r, (canvas.shape[1], canvas.shape[0]), borderValue=(40, 45, 50))
    blobs = []
    for _ in range(glare):
        cx, cy = rng.randint(pad, pad + w), rng.randint(pad, pad + h)
        ax = (rng.randint(w // 14, w // 7), rng.randint(h // 30, h // 12))
        layer = canvas.copy()
        cv2.ellipse(layer, (cx, cy), ax, rng.uniform(0, 180), 0, 360, (255, 255, 255), -1)
        layer = cv2.GaussianBlur(layer, (0, 0), 6)
        a = rng.uniform(0.6, 0.9)
        canvas = cv2.addWeighted(layer, a, canvas, 1 - a, 0)
        blobs.append([cx - pad, cy - pad, *ax])
    canvas = cv2.GaussianBlur(canvas, (0, 0), blur)
    nz = np.random.default_rng(rng.randint(0, 10 ** 6)).normal(0, noise, canvas.shape)
    canvas = np.clip(canvas.astype(np.float32) + nz, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return buf.tobytes(), {"condition": condition, "rotation": round(angle, 2), "perspective": persp, "blur": blur,
                           "glare": blobs, "noise": noise, "jpeg_quality": quality}


def bill_image(items: list[dict], rng: random.Random, shop_i: int) -> np.ndarray:
    """items: {product, batch, exp (date|None)} -> a drawn bill (BGR), before degrade()."""
    shop = sp.SHOPS[shop_i % len(sp.SHOPS)]
    rows = [{"product": short_product(it["product"]), "batch": it["batch"], "exp": fmt_month(it["exp"], rng),
             "qty": rng.choice([1, 2, 3, 10]), "mrp": round(rng.uniform(20, 480), 2)} for it in items]
    font = ImageFont.truetype(sp.FONT, shop.font_size)
    widths = {"product": max(sp.COL_W["product"], int(max(font.getlength(r["product"]) for r in rows)) + 40),
              "batch": max(sp.COL_W["batch"], int(max(font.getlength(r["batch"]) for r in rows)) + 40)}
    img, _ = sp.bill(shop, rows, invoice_no=f"E{rng.randint(1000, 99999)}",
                     date=f"{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/2026", rng=rng, photo=False, col_w=widths)
    return img


def strip_image(item: dict, rng: random.Random) -> np.ndarray:
    exp = fmt_month(item["exp"], rng)
    mfg = fmt_month(date(item["exp"].year - 2, item["exp"].month, 1), rng) if item["exp"] else ""
    product = short_product(item["product"], 48)
    w = max(900, int(ImageFont.truetype(sp.FONT_B, 44).getlength(product)) + 80)
    it = {"product": product, "batch": item["batch"], "exp_full": exp, "mrp": round(rng.uniform(20, 480), 2)}
    # drawn on plain stock, then tinted to brushed foil here: label_panel's foil mode blurs the whole panel
    # to soften its glare, and degrade() adds blur and glare itself
    img = sp.label_panel(it, mfg, w=w, foil=False, rng=rng).astype(np.float32)
    g = np.tile(np.linspace(0.62, 0.86, img.shape[1], dtype=np.float32), (img.shape[0], 1))[..., None]
    return np.clip(img * g, 0, 255).astype(np.uint8)
