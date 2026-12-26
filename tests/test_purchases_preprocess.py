"""Stage 0 additions: perspective correction, CLAHE, highlight masking; switchable and logged."""
import random

import cv2
import numpy as np

from app.cascade import preprocess as pp
from app.purchases.pipeline import load_purchase_config
from scripts.synth_purchases import SHOPS, _item, bill, strip_or_carton

CFG = load_purchase_config()["preprocess"]


def _bill_photo():
    rng = random.Random(3)
    img, _ = bill(SHOPS[0], [_item(rng) for _ in range(2)], invoice_no="1", date="01/02/2026", rng=rng)
    return img


def test_document_quad_found_and_warped_to_upright_page():
    img = _bill_photo()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    quad = pp.find_document_quad(gray)
    assert quad is not None
    out = pp.warp_quad(gray, quad)
    # the dark table is gone: the corrected page is almost all paper
    assert (out > 200).mean() > 0.85 and (gray > 200).mean() < 0.75


def test_no_quad_on_a_plain_image():
    assert pp.find_document_quad(np.full((400, 400), 255, np.uint8)) is None


def test_steps_run_per_type_and_are_logged():
    data = cv2.imencode(".jpg", _bill_photo())[1].tobytes()
    assert "perspective" in pp.preprocess_photo(data, "bill", CFG).steps
    off = {**CFG, "perspective": {**CFG["perspective"], "enabled": False}}
    assert "perspective" not in pp.preprocess_photo(data, "bill", off).steps
    img, _ = strip_or_carton("strip", random.Random(2))
    steps = pp.preprocess_photo(cv2.imencode(".png", img)[1].tobytes(), "strip", CFG).steps
    assert "clahe" in steps and any(s.startswith("highlight_mask") for s in steps)
    assert "perspective" not in steps


def test_highlight_mask_fills_glare_and_ignores_white_background():
    g = np.full((200, 200), 150, np.uint8)
    cv2.circle(g, (100, 100), 15, 255, -1)
    out, frac = pp.mask_highlights(g)
    assert 0 < frac < 0.05 and out[100, 100] < 200
    white = np.full((200, 200), 250, np.uint8)
    out, frac = pp.mask_highlights(white)
    assert frac == 0 and (out == white).all()


def test_clahe_raises_local_contrast():
    g = np.tile(np.linspace(120, 140, 256, dtype=np.uint8), (256, 1))
    assert pp.clahe(g).std() > g.std()
