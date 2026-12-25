"""Stage 0: make the page easier to read, and refuse pages that can't be read.

Steps: app/preprocess.clean_image (decode, EXIF rotation, autocontrast, size cap) ->
grayscale -> blur check -> deskew. Every geometric change is tracked in one affine matrix,
so boxes known in the original image (template label boxes) can be moved onto the output.
"""
from __future__ import annotations

import io
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageOps

from app.preprocess import clean_image

MAX_SKEW_DEG = 5.0   # scanned forms are rarely tilted more; wider searches find false angles
SKEW_STEP_DEG = 0.25
MIN_SKEW_DEG = 0.25  # below this, rotating only adds interpolation blur


@dataclass(frozen=True)
class Preprocessed:
    gray: np.ndarray        # cleaned, deskewed grayscale page (uint8)
    png: bytes              # the same page as PNG, for stages that take bytes
    blur_score: float       # variance of the Laplacian; low = blurry
    readable: bool          # False: skip OCR and models, send to a person / ask for a new photo
    angle: float            # degrees rotated to straighten the page
    matrix: np.ndarray      # 2x3 affine: input-image coordinates -> output coordinates


def blur_score(gray: np.ndarray) -> float:
    """Variance of the Laplacian: sharp edges give big second derivatives, blur flattens them."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def estimate_skew(gray: np.ndarray) -> float:
    """Angle (degrees) to rotate by so text lines run horizontally.

    Projection profile: try each angle, sum ink per row. When lines are level the rows
    alternate sharply between ink and gaps, so the profile is "spikiest" at the right angle.
    """
    scale = 600 / gray.shape[1] if gray.shape[1] > 600 else 1.0
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    _, ink = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    h, w = ink.shape
    best_angle, best_score = 0.0, -1.0
    for angle in np.arange(-MAX_SKEW_DEG, MAX_SKEW_DEG + 1e-9, SKEW_STEP_DEG):
        m = cv2.getRotationMatrix2D((w / 2, h / 2), float(angle), 1.0)
        rows = cv2.warpAffine(ink, m, (w, h), flags=cv2.INTER_NEAREST).sum(axis=1, dtype=np.float64)
        score = float(np.sum(np.diff(rows) ** 2))
        if score > best_score:
            best_angle, best_score = float(angle), score
    return best_angle


def map_box(box: tuple[float, float, float, float], matrix: np.ndarray) -> tuple[int, int, int, int]:
    """Move an (x0, y0, x1, y1) box through the affine matrix; returns its bounding box."""
    x0, y0, x1, y1 = box
    corners = np.array([[x0, y0, 1], [x1, y0, 1], [x0, y1, 1], [x1, y1, 1]], dtype=np.float64)
    pts = corners @ matrix.T
    return (int(round(pts[:, 0].min())), int(round(pts[:, 1].min())),
            int(round(pts[:, 0].max())), int(round(pts[:, 1].max())))


def preprocess(data: bytes, blur_threshold: float = 100.0) -> Preprocessed:
    """Raises app.preprocess.BadImage for files that aren't images at all."""
    cleaned = clean_image(data)
    original = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
    gray = cv2.imdecode(np.frombuffer(cleaned, np.uint8), cv2.IMREAD_GRAYSCALE)
    scale = gray.shape[1] / original.size[0]   # clean_image may have shrunk the page
    matrix = np.array([[scale, 0, 0], [0, scale, 0]], dtype=np.float64)

    score = blur_score(gray)                   # measured before rotation, which itself blurs
    if score < blur_threshold:
        return Preprocessed(gray, cleaned, score, False, 0.0, matrix)

    angle = estimate_skew(gray)
    if abs(angle) >= MIN_SKEW_DEG:
        h, w = gray.shape
        rot = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        gray = cv2.warpAffine(gray, rot, (w, h), flags=cv2.INTER_LINEAR, borderValue=255)
        matrix = rot @ np.vstack([matrix, [0, 0, 1]])   # scale first, then rotate
    else:
        angle = 0.0
    ok, buf = cv2.imencode(".png", gray)
    return Preprocessed(gray, buf.tobytes(), score, True, angle, matrix)
