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


# ---------- Stage 0 additions for phone photos (BatchWatch purchases) ----------
# Each step is switched on per input type in cascade.yaml (purchases.preprocess) and every
# step that runs is logged, so a bad read can be traced to what was done to the photo.

def order_quad(pts: np.ndarray) -> np.ndarray:
    """Corners as top-left, top-right, bottom-right, bottom-left (sum / difference trick)."""
    pts = pts.reshape(4, 2).astype(np.float32)
    s, d = pts.sum(axis=1), np.diff(pts, axis=1).ravel()
    return np.array([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]], dtype=np.float32)


def find_document_quad(gray: np.ndarray, min_area_frac: float = 0.2) -> np.ndarray | None:
    """The largest 4-cornered contour covering at least min_area_frac of the photo: the bill.

    Edges (Canny) are closed with a dilation so a paper edge broken by shadows still forms one
    contour; approxPolyDP simplifies each contour and only 4-point convex shapes qualify.
    """
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.dilate(cv2.Canny(blur, 50, 150), np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    area = gray.shape[0] * gray.shape[1]
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        if cv2.contourArea(c) < min_area_frac * area:
            break
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return order_quad(approx)
    return None


def warp_quad(gray: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Perspective-correct the quadrilateral into an upright rectangle (warpPerspective)."""
    tl, tr, br, bl = quad
    w = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    h = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    m = cv2.getPerspectiveTransform(quad, dst)
    return cv2.warpPerspective(gray, m, (w, h), flags=cv2.INTER_CUBIC, borderValue=255)


def clahe(gray: np.ndarray, clip_limit: float = 2.0, tile: int = 8) -> np.ndarray:
    """Contrast Limited Adaptive Histogram Equalisation: local contrast, so embossed or faint
    print on foil stands out without blowing up the bright areas (the clip limit caps it)."""
    return cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile)).apply(gray)


def mask_highlights(gray: np.ndarray, threshold: int = 240, grow: int = 5,
                    max_frac: float = 0.25) -> tuple[np.ndarray, float]:
    """Find specular glare (near-white blobs on foil) and fill it from its surroundings.

    Returns the image and the fraction of pixels filled. Above max_frac the "glare" is probably
    a white background, so nothing is changed (fraction reported as 0).
    """
    mask = (gray >= threshold).astype(np.uint8) * 255
    frac = float(mask.mean() / 255)
    if frac == 0 or frac > max_frac:
        return gray, 0.0
    mask = cv2.dilate(mask, np.ones((grow, grow), np.uint8))
    return cv2.inpaint(gray, mask, 3, cv2.INPAINT_TELEA), frac


@dataclass(frozen=True)
class PhotoPrep:
    gray: np.ndarray
    png: bytes
    blur_score: float
    readable: bool
    steps: tuple[str, ...]          # e.g. ("perspective", "deskew 1.25", "clahe", "highlight_mask 3.1%")


def preprocess_photo(data: bytes, input_type: str, cfg: dict, blur_threshold: float = 100.0) -> PhotoPrep:
    """Stage 0 for a purchase photo. cfg = cascade.yaml purchases.preprocess: per step,
    {enabled, types, ...params}. A step runs when enabled and input_type is in its types."""
    def on(step: str) -> dict | None:
        s = cfg.get(step) or {}
        return s if s.get("enabled", False) and input_type in s.get("types", []) else None

    cleaned = clean_image(data)
    gray = cv2.imdecode(np.frombuffer(cleaned, np.uint8), cv2.IMREAD_GRAYSCALE)
    steps = ["clean"]
    if (s := on("perspective")) is not None:
        quad = find_document_quad(gray, s.get("min_area_frac", 0.2))
        if quad is not None:
            gray = warp_quad(gray, quad)
            steps.append("perspective")
        else:
            steps.append("perspective: no page outline found")
    score = blur_score(gray)
    if score < blur_threshold:
        steps.append(f"blur check failed ({score:.0f} < {blur_threshold:.0f})")
        ok, buf = cv2.imencode(".png", gray)
        return PhotoPrep(gray, buf.tobytes(), score, False, tuple(steps))
    if on("deskew") is not None:
        angle = estimate_skew(gray)
        if abs(angle) >= MIN_SKEW_DEG:
            h, w = gray.shape
            gray = cv2.warpAffine(gray, cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0), (w, h),
                                  flags=cv2.INTER_LINEAR, borderValue=255)
            steps.append(f"deskew {angle:.2f}")
    if (s := on("highlight_mask")) is not None:      # before CLAHE, which would brighten glare edges
        gray, frac = mask_highlights(gray, s.get("threshold", 240), s.get("grow", 5), s.get("max_frac", 0.25))
        steps.append(f"highlight_mask {frac:.1%}" if frac else "highlight_mask: none found")
    if (s := on("clahe")) is not None:
        gray = clahe(gray, s.get("clip_limit", 2.0), s.get("tile", 8))
        steps.append("clahe")
    ok, buf = cv2.imencode(".png", gray)
    return PhotoPrep(gray, buf.tobytes(), score, True, tuple(steps))
