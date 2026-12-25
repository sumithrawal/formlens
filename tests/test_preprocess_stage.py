import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from app.cascade.preprocess import estimate_skew, map_box, preprocess
from app.preprocess import BadImage

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def _page() -> np.ndarray:
    img = Image.new("L", (800, 1000), 255)
    d = ImageDraw.Draw(img)
    font = ImageFont.truetype(FONT, 22)
    for i in range(25):
        d.text((60, 60 + i * 36), "Name: Asha Rao   Date: 3/4/99   Amount 1234", font=font, fill=0)
    return np.array(img)


def _png(gray: np.ndarray) -> bytes:
    return cv2.imencode(".png", gray)[1].tobytes()


def test_sharp_page_is_readable_and_blurred_page_is_not():
    page = _page()
    assert preprocess(_png(page)).readable
    blurred = preprocess(_png(cv2.GaussianBlur(page, (15, 15), 0)))
    assert not blurred.readable and blurred.blur_score < 100


@pytest.mark.parametrize("tilt", [-3.0, 2.0])
def test_deskew_finds_the_tilt(tilt):
    page = _page()
    h, w = page.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), tilt, 1.0)
    tilted = cv2.warpAffine(page, m, (w, h), borderValue=255)
    assert estimate_skew(tilted) == pytest.approx(-tilt, abs=0.5)
    assert preprocess(_png(tilted)).angle == pytest.approx(-tilt, abs=0.5)


def test_straight_page_is_not_rotated():
    out = preprocess(_png(_page()))
    assert out.angle == 0.0
    assert map_box((10, 20, 110, 40), out.matrix) == (10, 20, 110, 40)


def test_map_box_follows_scaling():
    big = cv2.resize(_page(), (2400, 3000))            # clean_image caps pages at 1600 px
    out = preprocess(_png(big))
    assert out.gray.shape[0] == 1600
    assert map_box((300, 600, 900, 900), out.matrix) == pytest.approx((160, 320, 480, 480), abs=2)


def test_not_an_image_is_rejected():
    with pytest.raises(BadImage):
        preprocess(b"not an image")
