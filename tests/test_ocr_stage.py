import shutil

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from app.cascade.ocr_stage import OcrStage, Word, pick_value, raw_confidence
from app.cascade.store import save_attempts
from app.cascade.types import FieldResult, Stage

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
needs_tesseract = pytest.mark.skipif(shutil.which("tesseract") is None, reason="tesseract not installed")


def w(text, x0, y0, x1, y1, conf=0.9):
    return Word(text, conf, (x0, y0, x1, y1))


# ---------- the label -> value rule, on hand-made word boxes ----------
NAME = (10, 10, 60, 30)


def test_right_of_label_wins_over_line_below():
    words = [w("Name:", *NAME), w("Asha", 70, 10, 110, 30), w("Rao", 118, 10, 150, 30),
             w("Other", 10, 40, 60, 60)]
    p = pick_value(NAME, words, [NAME], 800)
    assert (p.text, p.rule) == ("Asha Rao", "right")


def test_far_right_is_marked_unsure():
    p = pick_value(NAME, [w("Asha", 300, 10, 340, 30)], [NAME], 800)
    assert (p.text, p.rule) == ("Asha", "right_far")
    assert raw_confidence(p) == pytest.approx(0.9 * 0.8)


def test_below_is_the_fallback():
    p = pick_value(NAME, [w("Asha", 12, 40, 52, 60), w("Rao", 58, 40, 90, 60)], [NAME], 800)
    assert (p.text, p.rule) == ("Asha Rao", "below")


def test_stops_at_the_next_label_and_never_reads_labels():
    date = (200, 10, 250, 30)
    words = [w("Asha", 70, 10, 110, 30), w("Date:", *date), w("3/4/99", 260, 10, 320, 30)]
    assert pick_value(NAME, words, [NAME, date], 800).text == "Asha"


def test_nothing_nearby_gives_none_and_zero_confidence():
    p = pick_value(NAME, [w("far", 700, 600, 750, 620)], [NAME], 800)
    assert p is None and raw_confidence(p) == 0.0


# ---------- the real stage, on a small synthetic image ----------
def _form():
    img = Image.new("L", (900, 300), 255)
    d = ImageDraw.Draw(img)
    font = ImageFont.truetype(FONT, 30)
    boxes = {}
    for label, xy, value, vxy in [("Name:", (30, 40), "Asha Rao", (180, 40)),
                                  ("Date:", (30, 150), "12/05/1999", (30, 200))]:
        d.text(xy, label, font=font, fill=0)
        d.text(vxy, value, font=font, fill=0)
        boxes[label] = d.textbbox(xy, label, font=font)
    return cv2.imencode(".png", np.array(img))[1].tobytes(), boxes


@needs_tesseract
def test_stage_reads_values_beside_and_below_labels():
    png, boxes = _form()
    stage = OcrStage()
    assert isinstance(stage, Stage)
    fields = [{"name": "name", "label_box": boxes["Name:"]}, {"name": "date", "label_box": boxes["Date:"]},
              {"name": "no_box"}]
    name, date, no_box = stage.run(png, fields)
    assert name.value == "Asha Rao" and name.raw["rule"] == "right"
    assert date.value == "12/05/1999" and date.raw["rule"] == "below"
    assert no_box.value is None and no_box.error == "no_label_box"
    assert all(r.stage == "ocr" and r.cost_inr == 0 and r.model.startswith("tesseract-") for r in (name, date))


@needs_tesseract
def test_calibrator_is_applied():
    png, boxes = _form()
    (r,) = OcrStage(calibrator=lambda raw: 0.42).run(png, [{"name": "name", "label_box": boxes["Name:"]}])
    assert r.confidence == 0.42 and r.raw["raw_confidence"] > 0.42


# ---------- results become valid extraction_attempts rows ----------
@needs_tesseract
def test_stage_results_are_stored_as_valid_rows(conn):
    png, boxes = _form()
    results = OcrStage(calibrator=lambda raw: 0.95).run(
        png, [{"name": "name", "label_box": boxes["Name:"]}, {"name": "missing"}])
    # a failed read with a high confidence must still not be "accepted" (DB CHECK would refuse it)
    results.append(FieldResult("ghost", None, 0.99, 0.0, "ocr", "tesseract-test"))
    doc = conn.execute("INSERT INTO documents (image_path) VALUES ('t.png') RETURNING id").fetchone()[0]
    assert save_attempts(conn, doc, results, threshold=0.9, extra_raw={"run_id": "t1"}) == 3
    rows = conn.execute(
        """SELECT field_name, value, accepted, raw->>'run_id', raw->>'rule'
           FROM extraction_attempts WHERE document_id = %s ORDER BY field_name""", (doc,)).fetchall()
    assert rows == [("ghost", None, False, "t1", None),
                    ("missing", None, False, "t1", None),
                    ("name", "Asha Rao", True, "t1", "right")]
    assert conn.execute("SELECT value FROM final_fields WHERE document_id = %s", (doc,)).fetchall() == [("Asha Rao",)]
