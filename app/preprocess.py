"""Basic image cleanup before the vision model sees the photo.

Kept simple on purpose. Deskewing (OpenCV) is a good stage-2 upgrade.
"""
from __future__ import annotations

import io

from PIL import Image, ImageOps, UnidentifiedImageError

MAX_SIDE = 1600  # large enough to read small print, small enough to be fast


class BadImage(ValueError):
    pass


def clean_image(data: bytes) -> bytes:
    """Fix phone rotation, boost contrast, cap the size, return PNG bytes."""
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise BadImage("file is not a readable image") from exc

    img = ImageOps.exif_transpose(img).convert("RGB")
    img = ImageOps.autocontrast(img, cutoff=1)
    if max(img.size) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE))
    out = io.BytesIO()
    img.save(out, format="PNG")
    return out.getvalue()
