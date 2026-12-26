"""Label your purchase photos: shows each photo, asks for the fields, appends to data/labels/purchases.jsonl.

    python -m scripts.label_purchases                     # every photo not yet labelled
    python -m scripts.label_purchases --only strip        # one folder

Layout (app/purchases/photos.py): data/photos/{bill,strip,carton,other,pdf}/<type>_<item>_<nn>_<shot>.jpg.
The folder is the input type (pdf/ = pdf_invoice); other/ is skipped. Files outside these folders are
listed and skipped. data/photos/groups.csv (same <type>_<item>_<nn> = same item) is rewritten each run.
Labels are keyed by the path under data/photos/, e.g. "strip/strip_dolo650_01_a.jpg".

Showing the photo: a downscaled copy is written to data/labels/preview.png; open it in code-server
(it refreshes when it changes). Nothing is read for you (no suggestions), so the labels are your own
reading, not the model's. Type the value exactly as printed; Enter = not on the photo; "-" = can't read.
Photos and labels stay on this box (git-ignored). Do not type patient or doctor names: there is no field for them.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from app.purchases import photos as ph

PHOTOS, LABELS = ph.ROOT, Path("data/labels/purchases.jsonl")
ITEM = [("product", "product / brand as printed"), ("batch", "batch no."), ("mfg", "mfg date (e.g. 03/2025)"),
        ("exp", "expiry (e.g. 02/27, MAR-27)"), ("mrp", "MRP ₹ (number)"), ("qty", "qty (bills only)")]
HEADER = [("pharmacy_name", "pharmacy name"), ("pharmacy_licence", "D.L. no."), ("invoice_no", "bill / invoice no."),
          ("purchase_date", "bill date (DD/MM/YYYY)")]


def preview(path: Path, out: Path) -> None:
    if path.suffix.lower() == ".pdf":
        import pymupdf
        img = cv2.imdecode(np.frombuffer(pymupdf.open(path)[0].get_pixmap(dpi=110).tobytes("png"), np.uint8), cv2.IMREAD_COLOR)
    else:
        img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"cannot read {path}")
    s = 1400 / max(img.shape[:2])
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out), img)


def ask(prompt: str, number: bool = False):
    while True:
        v = input(f"  {prompt}: ").strip()
        if v in ("", "-"):
            return None if v == "" else "?"
        if not number:
            return v
        try:
            return float(v.replace(",", ""))
        except ValueError:
            print("    a number, please")


def label_one(photo: ph.Photo) -> dict:
    kind = photo.input_type
    rec: dict = {"photo": photo.photo, "input_type": kind, "group": photo.group, "items": []}
    if kind in ("bill", "pdf_invoice"):
        for k, p in HEADER:
            rec[k] = ask(p)
    while True:
        print(f"  item {len(rec['items']) + 1}")
        it = {k: ask(p, number=k in ("mrp", "qty")) for k, p in ITEM if kind in ("bill", "pdf_invoice") or k != "qty"}
        rec["items"].append(it)
        if kind not in ("bill", "pdf_invoice") or input("  another item? [y/N] ").strip().lower() != "y":
            break
    rec["notes"] = input("  notes (glare, crumpled, Hindi text...): ").strip() or None
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photos", type=Path, default=PHOTOS)
    ap.add_argument("--labels", type=Path, default=LABELS)
    ap.add_argument("--only", choices=[f for f in ph.FOLDERS if f != "other"], help="label one folder")
    a = ap.parse_args()
    a.labels.parent.mkdir(parents=True, exist_ok=True)
    print(f"groups: {ph.write_groups(a.photos)}")
    found, loose = ph.discover(a.photos)
    if loose:
        print(f"skipped {len(loose)} file(s) outside {sorted(set(ph.FOLDERS))}/, e.g. {loose[0]!r}")
    for p in found:
        if p.warning:
            print(f"  note: {p.photo}: {p.warning}")
    done = {json.loads(x)["photo"] for x in a.labels.read_text().splitlines() if x.strip()} if a.labels.exists() else set()
    todo = [p for p in found if p.photo not in done and (a.only is None or p.photo.startswith(a.only + "/"))]
    print(f"{len(todo)} to label, {len(done)} done. Preview: {a.labels.parent / 'preview.png'}")
    for i, p in enumerate(todo, 1):
        print(f"\n[{i}/{len(todo)}] {p.photo}  ({p.input_type}, group {p.group})")
        preview(a.photos / p.photo, a.labels.parent / "preview.png")
        if input("  label it? [Y/n/q] ").strip().lower() in ("n", "q"):
            if input("  quit? [y/N] ").strip().lower() == "y":
                break
            continue
        rec = label_one(p)
        with a.labels.open("a") as f:          # append one line at a time: quitting keeps what you did
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("done")


if __name__ == "__main__":
    main()
