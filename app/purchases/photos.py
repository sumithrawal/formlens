"""The real-photo layout: data/photos/{bill,strip,carton,other,pdf}/<type>_<item>_<nn>_<shot>.<ext>

The folder gives the input type (pdf/ -> pdf_invoice). other/ (not a purchase document) is listed in
groups.csv, for the Phase 9b classifier, but never labelled or evaluated. <type>_<item>_<nn> is the
group: several shots of the same item belong together, so they must never be split across train and
test later (a model would be graded on a photo of something it has already seen).

Folders starting with "_" (_original/: the untouched originals; _unclear/: not yet decided) are never read.
manifest.csv (new name, original name, tag, source, sha256), written when the photos were sorted, gives each
photo its source (e.g. whatsapp: recompressed, metadata stripped) so the eval can report it separately.

Everything under data/photos/ stays on this box (git-ignored), groups.csv included.
"""
from __future__ import annotations

import csv
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path

ROOT = Path("data/photos")
FOLDERS = {"bill": "bill", "strip": "strip", "carton": "carton", "pdf": "pdf_invoice", "other": "other"}
EXT = {".jpg", ".jpeg", ".png", ".webp", ".pdf"}
# <type>_<item>_<nn>_<shot>: item may itself contain underscores; nn is digits; shot is the last token.
_NAME = re.compile(r"^(?P<type>[a-z]+)_(?P<item>.+)_(?P<nn>\d+)_(?P<shot>[A-Za-z0-9]+)$")


@dataclass(frozen=True)
class Photo:
    photo: str            # path relative to the photos root, e.g. "strip/strip_dolo650_01_a.jpg" (the label key)
    input_type: str       # from the folder
    group: str            # <type>_<item>_<nn>
    item: str
    nn: str
    shot: str
    warning: str = ""     # name not in the pattern, or its <type> disagrees with the folder
    source: str = ""      # from manifest.csv (whatsapp, gemini, ...); "" if not listed
    tag: str = ""         # data tag from manifest.csv; "" if not listed


def parse(path: Path, root: Path) -> Photo:
    folder = path.parent.name
    kind = FOLDERS[folder]
    m = _NAME.match(path.stem)
    if not m:
        return Photo(path.relative_to(root).as_posix(), kind, path.stem, path.stem, "", "",
                     "name not <type>_<item>_<nn>_<shot>: the file is its own group")
    warn = "" if m["type"] == folder else f"name says {m['type']!r}, folder says {folder!r}: the folder wins"
    return Photo(path.relative_to(root).as_posix(), kind, f"{m['type']}_{m['item']}_{m['nn']}",
                 m["item"], m["nn"], m["shot"], warn)


def manifest(root: Path = ROOT) -> dict[str, dict[str, str]]:
    """{photo path relative to root: manifest row}; empty without root/manifest.csv."""
    f = root / "manifest.csv"
    return {r["photo"]: r for r in csv.DictReader(f.open())} if f.exists() else {}


def discover(root: Path = ROOT, include_other: bool = False) -> tuple[list[Photo], list[str]]:
    """(photos in the type folders, sorted; files outside them, which are skipped). "_" folders are ignored."""
    photos, loose = [], []
    man = manifest(root)
    for p in sorted(root.rglob("*")) if root.exists() else []:
        if not p.is_file() or p.suffix.lower() not in EXT:
            continue
        rel = p.relative_to(root)
        if rel.parts[0].startswith("_"):
            continue
        if len(rel.parts) != 2 or rel.parts[0] not in FOLDERS:
            loose.append(rel.as_posix())
            continue
        if rel.parts[0] == "other" and not include_other:
            continue
        ph = parse(p, root)
        m = man.get(ph.photo)
        photos.append(replace(ph, source=m["source"], tag=m["tag"]) if m else ph)
    return photos, loose


def write_groups(root: Path = ROOT, out: Path | None = None) -> Path:
    """groups.csv: one row per photo (other/ included), with its group; rewritten on every call."""
    photos, _ = discover(root, include_other=True)
    out = out or root / "groups.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(Photo.__dataclass_fields__))
        w.writeheader()
        for ph in photos:
            w.writerow(asdict(ph))
    return out
