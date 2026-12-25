"""Stage A wired into the cascade, and the robustness eval's pure pieces.
No network, no model downloads: fake memories and tiny fake embeddings."""
import random

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from app.cascade.cascade import TemplateChoice, add_vision, choose_template, prepare, run_document
from app.cascade.template_memory import (DIMS, LookupResult, Match, TemplateMemory, ZoneThresholds,
                                         load_template_config, store_template, zone_for)
from app.cascade.types import FieldResult
from scripts.run_robustness_eval import (TYPES, CopyResult, degrade, plan_copies, split_forms, summarise)
from scripts.run_template_eval import Query, pick_thresholds

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
T = ZoneThresholds(reuse=0.1, partial=0.3)
TODAY = [{"name": "proposed", "label": "Proposed", "type": "text", "label_box": [10, 10, 50, 20]}]
STORED = {"t1": [{"name": "date", "label": "Date", "type": "date"}],
          "t2": [{"name": "name", "label": "Name", "type": "text"}],
          "empty": []}


class FakeMemory:
    """Returns matches at the given distances (best first); zone from T."""
    def __init__(self, *matches, fail=False, fail_fields=False):
        self.matches = [Match(tid, tid, d) for tid, d in matches]
        self.fail, self.fail_fields, self.calls = fail, fail_fields, 0

    def lookup(self, png):
        self.calls += 1
        if self.fail:
            raise ConnectionError("db down")
        return LookupResult("image", self.matches, zone_for(self.matches[0].distance if self.matches else None, T))

    def fields(self, template_id):
        if self.fail_fields:
            raise ConnectionError("db down")
        return STORED.get(template_id, [])


class EchoOcr:
    """Records which fields it was asked for; resolves none."""
    name = "ocr"

    def __init__(self):
        self.asked = None

    def run(self, png, fields):
        self.asked = [f["name"] for f in fields]
        return [FieldResult(f["name"], None, 0.0, 0.0, "ocr", error="no_label_box") for f in fields]


class EchoVision(EchoOcr):
    name = "vision"


def page_png(blur=False):
    img = Image.new("L", (800, 1000), 255)
    d = ImageDraw.Draw(img)
    font = ImageFont.truetype(FONT, 22)
    for i in range(25):
        d.text((60, 60 + i * 36), "Name: Asha Rao   Date: 3/4/99   Amount 1234", font=font, fill=0)
    g = np.array(img)
    if blur:
        g = cv2.GaussianBlur(g, (15, 15), 0)
    return cv2.imencode(".png", g)[1].tobytes()


# ---------- choose_template: zones and fallbacks ----------

def test_reuse_uses_the_stored_template_fields():
    c = choose_template(b"png", TODAY, FakeMemory(("t1", 0.05), ("t2", 0.2)))
    assert (c.zone, c.source, c.template_id, c.fields) == ("reuse", "memory", "t1", STORED["t1"])
    assert c.distance == 0.05 and [m.template_id for m in c.candidates] == ["t1", "t2"]


def test_partial_with_a_person_pick_uses_the_picked_template():
    seen = []
    c = choose_template(b"png", TODAY, FakeMemory(("t1", 0.2), ("t2", 0.25)),
                        pick=lambda ms: seen.append([m.template_id for m in ms]) or "t2")
    assert seen == [["t1", "t2"]]
    assert (c.zone, c.source, c.template_id, c.fields) == ("partial", "person", "t2", STORED["t2"])


@pytest.mark.parametrize("pick, reason", [(None, "no template picked"),
                                          (lambda ms: None, "no template picked"),
                                          (lambda ms: "not-shown", "picked id not among candidates")])
def test_partial_without_a_valid_pick_falls_back_to_todays_flow(pick, reason):
    c = choose_template(b"png", TODAY, FakeMemory(("t1", 0.2)), pick=pick)
    assert (c.zone, c.source, c.fields, c.reason) == ("partial", "fallback", TODAY, reason)


def test_cold_falls_back_and_keeps_the_candidates_for_the_audit():
    c = choose_template(b"png", TODAY, FakeMemory(("t1", 0.9)))
    assert (c.zone, c.source, c.fields) == ("cold", "fallback", TODAY)
    assert c.distance == 0.9 and len(c.candidates) == 1


def test_empty_memory_is_a_cold_start():
    c = choose_template(b"png", TODAY, FakeMemory())
    assert (c.zone, c.source, c.distance) == ("cold", "fallback", None)


@pytest.mark.parametrize("memory, zone, reason", [
    (None, "cold", "no template memory"),
    (FakeMemory(("t1", 0.05), fail=True), "cold", "lookup failed: ConnectionError"),
    (FakeMemory(("t1", 0.05), fail_fields=True), "reuse", "template fields failed: ConnectionError"),
    (FakeMemory(("empty", 0.05)), "reuse", "template has no fields"),
])
def test_stage_a_problems_fall_back_to_todays_flow(memory, zone, reason):
    c = choose_template(b"png", TODAY, memory)
    assert (c.zone, c.source, c.fields, c.reason) == (zone, "fallback", TODAY, reason)


def test_fallback_fields_are_copies():
    c = choose_template(b"png", TODAY, None)
    c.fields[0]["name"] = "changed"
    assert TODAY[0]["name"] == "proposed"


# ---------- the cascade path ----------

def test_without_memory_the_cascade_is_unchanged():
    ocr = EchoOcr()
    run = prepare(page_png(), TODAY, ocr)
    assert run.template is None and ocr.asked == ["proposed"]


def test_reuse_makes_ocr_and_vision_read_the_template_fields():
    ocr, vision = EchoOcr(), EchoVision()
    run = run_document(page_png(), TODAY, ocr, 0.9, vision, memory=FakeMemory(("t1", 0.05)))
    assert run.template.source == "memory"
    assert ocr.asked == ["date"] and vision.asked == ["date"]
    assert [f["name"] for f in run.fields] == ["date"]
    assert add_vision(run, vision, 0.9).template is run.template   # carried through


def test_cold_runs_todays_flow_with_boxes_moved_to_the_cleaned_page():
    ocr = EchoOcr()
    run = prepare(page_png(), TODAY, ocr, memory=FakeMemory(("t1", 0.9)))
    assert run.template.zone == "cold" and ocr.asked == ["proposed"]
    assert run.fields[0]["label_box"] == run.template.fields[0]["label_box"]


def test_unreadable_page_skips_stage_a_and_ocr():
    ocr, mem = EchoOcr(), FakeMemory(("t1", 0.05))
    run = prepare(page_png(blur=True), TODAY, ocr, memory=mem)
    assert not run.readable and mem.calls == 0 and ocr.asked is None
    assert (run.template.zone, run.template.reason) == ("cold", "unreadable page")


def test_template_memory_fields_reads_only_confirmed_templates(conn):
    emb = {"image": [1.0] + [0.0] * (DIMS["image"] - 1), "text": [1.0] + [0.0] * (DIMS["text"] - 1)}
    tid = store_template(conn, "tm-fields", ["Date:", "Name"], image_embedding=emb["image"],
                         text_embedding=emb["text"])
    mem = TemplateMemory(conn, None, load_template_config(), "image")
    assert [f["name"] for f in mem.fields(tid)] == ["date", "name"]
    conn.execute("UPDATE form_templates SET status = 'superseded', image_embedding = NULL, "
                 "text_embedding = NULL WHERE id = %s", (tid,))
    assert mem.fields(tid) == []


# ---------- robustness eval: degradations (OpenCV) ----------

@pytest.fixture
def gray():
    return cv2.imdecode(np.frombuffer(page_png(), np.uint8), cv2.IMREAD_GRAYSCALE)


@pytest.mark.parametrize("kind", TYPES)
def test_each_degradation_changes_the_page_and_is_repeatable(gray, kind):
    a, note = degrade(gray, kind, random.Random(1))
    b, _ = degrade(gray, kind, random.Random(1))
    assert a.dtype == np.uint8 and note
    assert np.array_equal(a, b)                     # same seed, same copy
    assert a.shape != gray.shape or not np.array_equal(a, gray)


def test_scale_and_rotate_shapes(gray):
    h, w = gray.shape
    assert degrade(gray, "scale", random.Random(0))[0].shape == (round(h * 0.7), round(w * 0.7))
    img, note = degrade(gray, "rotate", random.Random(0))
    assert img.shape == gray.shape and note in ("+3 deg", "-3 deg")


def test_unknown_degradation_is_refused(gray):
    with pytest.raises(ValueError):
        degrade(gray, "smudge", random.Random(0))


def test_plan_gives_each_form_different_types_and_balances_them():
    plan = plan_copies([f"f{i}" for i in range(40)])
    assert len(plan) == 120
    for s in {p[0] for p in plan}:
        assert len({t for f, _, t in plan if f == s}) == 3
    assert {t: sum(1 for p in plan if p[2] == t) for t in TYPES} == {t: 24 for t in TYPES}
    first_half = plan_copies([f"f{i}" for i in range(20)])
    assert {t: sum(1 for p in first_half if p[2] == t) for t in TYPES} == {t: 12 for t in TYPES}
    with pytest.raises(ValueError):
        plan_copies(["a"], copies=6)


def test_split_is_by_form_with_no_overlap():
    stems = [f"f{i}" for i in range(40)]
    a, b = split_forms(stems)
    assert len(a) == len(b) == 20 and not set(a) & set(b) and set(a) | set(b) == set(stems)


# ---------- robustness eval: summaries and the re-picked threshold ----------

def copy(stem, kind, ranked, true=None):
    return CopyResult(stem, 0, kind, Query(stem, ranked, frozenset(true or {stem})))


def test_true_and_nearest_wrong_distances():
    r = copy("a", "blur", [("x", 0.02), ("a", 0.03), ("y", 0.05)])
    assert (r.true_distance, r.wrong_distance) == (0.03, 0.02)
    r2 = copy("a", "blur", [("b", 0.01), ("a", 0.03), ("y", 0.05)], true={"a", "b"})   # Jaccard partner
    assert (r2.true_distance, r2.wrong_distance, r2.query.first_true_rank()) == (0.01, 0.05, 1)


def test_summarise_hit_rates_and_margins():
    rs = [copy("a", "jpeg", [("a", 0.01), ("x", 0.06)]),
          copy("b", "jpeg", [("x", 0.02), ("y", 0.03), ("b", 0.04)]),
          copy("c", "jpeg", [("x", 0.02), ("y", 0.03), ("z", 0.035), ("c", 0.05)])]
    s = summarise(rs)
    assert s["copies"] == 3
    assert s["hit_at_1"] == pytest.approx(1 / 3) and s["hit_at_3"] == pytest.approx(2 / 3)
    assert s["true_dist_median"] == 0.04 and s["wrong_dist_min"] == 0.02
    assert s["median_margin"] == pytest.approx(-0.02)
    assert summarise([])["hit_at_1"] is None


def test_reuse_threshold_picked_on_one_half_is_scored_on_the_other():
    pick = [copy(f"p{i}", "noise", [(f"p{i}", 0.01 * (i + 1)), ("w", 0.5)]).query for i in range(5)]
    pick.append(copy("p9", "noise", [("w", 0.08), ("p9", 0.09)]).query)   # first wrong at 0.08
    th, _ = pick_thresholds(pick, 0.95, 0.5)
    assert th.reuse == pytest.approx(0.05)                                 # stops before the wrong one
    report = [copy("r1", "blur", [("r1", 0.04)]).query, copy("r2", "blur", [("w", 0.045)]).query,
              copy("r3", "blur", [("r3", 0.2)]).query]
    zones = [zone_for(q.best_distance, ZoneThresholds(th.reuse, th.reuse)) for q in report]
    assert zones == ["reuse", "reuse", "cold"]
