from dataclasses import FrozenInstanceError

import pytest

from app.cascade import FieldResult, Stage, load_config


def fr(**kw):
    base = {"field": "age", "value": "34", "confidence": 0.9, "cost_inr": 0.0, "stage": "ocr"}
    return FieldResult(**{**base, **kw})


# ---------- FieldResult ----------
def test_field_result_defaults_and_timestamp_is_utc():
    r = fr()
    assert r.model is None and r.error is None
    assert r.created_at.tzinfo is not None


@pytest.mark.parametrize("conf", [-0.01, 1.01])
def test_confidence_must_be_0_to_1(conf):
    with pytest.raises(ValueError, match="confidence"):
        fr(confidence=conf)


def test_negative_cost_rejected():
    with pytest.raises(ValueError, match="cost_inr"):
        fr(cost_inr=-1)


def test_field_and_stage_required():
    with pytest.raises(ValueError):
        fr(field="")
    with pytest.raises(ValueError):
        fr(stage="")


def test_field_result_is_immutable():
    with pytest.raises(FrozenInstanceError):
        fr().value = "35"


def test_is_resolved():
    assert fr(confidence=0.9).is_resolved(0.9)
    assert not fr(confidence=0.89).is_resolved(0.9)
    assert not fr(value=None, confidence=1.0).is_resolved(0.5)
    assert not fr(error="bad_json", confidence=1.0).is_resolved(0.5)


def test_stage_protocol_shape():
    class Dummy:
        name = "ocr"

        def run(self, image_png, fields):
            return [fr(field=f["name"]) for f in fields]

    assert isinstance(Dummy(), Stage)


# ---------- config ----------
def test_shipped_config_loads():
    cfg = load_config()
    assert cfg.stages[0] == "preprocess" and cfg.stages[-1] == "human"
    assert 0 < cfg.threshold <= 1
    assert cfg.accuracy_floor_f1 == 0.95
    assert cfg.blur_threshold == 100


def test_threshold_for_uses_override_then_default(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("threshold: 0.8\nfield_type_thresholds: {date: 0.97}\n"
                 "stages: [preprocess, ocr, human]\n")
    cfg = load_config(p)
    assert cfg.threshold_for("date") == 0.97
    assert cfg.threshold_for("text") == 0.8


@pytest.mark.parametrize(
    "body, msg",
    [
        ("threshold: 1.5\nstages: [preprocess, human]", "threshold"),
        ("threshold: yes\nstages: [preprocess, human]", "threshold"),
        ("threshold: 0.9\nstages: []", "non-empty"),
        ("threshold: 0.9\nstages: [preprocess, magic, human]", "unknown stages"),
        ("threshold: 0.9\nstages: [preprocess, vision, vision, human]", "repeat"),
        ("threshold: 0.9\nstages: [preprocess, human, vision]", "end with human"),
        ("threshold: 0.9\nfield_type_thresholds: {photo: 0.9}\nstages: [preprocess, human]",
         "unknown field type"),
        ("threshold: 0.9\npreprocess: {blur_threshold: -1}\nstages: [preprocess, human]", "blur_threshold"),
    ],
)
def test_bad_configs_rejected(tmp_path, body, msg):
    p = tmp_path / "c.yaml"
    p.write_text(body)
    with pytest.raises(ValueError, match=msg):
        load_config(p)
