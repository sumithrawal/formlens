"""The eval runner's pieces (scripts/run_cascade_eval.py), without network or database."""
import json
import os

import httpx
import pytest

from app.cascade.cascade import DocumentRun
from app.cascade.types import FieldResult
from app.cascade.vision_stage import ModelSpec, VisionConfig, VisionStage, load_vision_config
from scripts.run_cascade_eval import (Doc, calibrate_runs, choose_model, choose_threshold, load_dotenv,
                                      needs_call, pick_models,
                                      pick_on_validation, sweep, vision_pass)

SPEC = ModelSpec("test/model", "test", "m-1", "https://example.invalid/v1", "TEST_VISION_KEY", 1.0, 2.0)
GOOD = json.dumps({"a": {"value": "x", "confidence": 0.9}})
RATE, BAD = (429, None), (200, "not json")


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_VISION_KEY", "sk-test-secret")
    return VisionConfig(models=[SPEC], usd_inr=100.0, human_review_inr_per_field=5.0, max_retries=0,
                        cache_dir=str(tmp_path / "cache"))


def stage_for(cfg, *responses):
    queue, seen = list(responses), []

    def handler(request):
        seen.append(request)
        status, content = queue.pop(0)
        return httpx.Response(status, json={"choices": [{"message": {"content": content}}],
                                            "usage": {"prompt_tokens": 1000, "completion_tokens": 200}})

    return VisionStage(SPEC, cfg, transport=httpx.MockTransport(handler), sleep=lambda s: None), seen


def result(stage="ocr", value=None, conf=0.0, **kw):
    return FieldResult(field="a", value=value, confidence=conf, cost_inr=0.0, stage=stage, **kw)


def doc(n, readable=True, ocr_conf=0.0):
    fields = [{"name": "a", "label": "A:"}]
    ocr = {"a": result(value="x", conf=ocr_conf)} if readable else {}
    return Doc(n, f"{n}.png", fields, {"a": "x"}, DocumentRun(fields, readable, f"page{n}".encode(), ocr))


# ---------- clean stop and resume ----------
def test_vision_pass_stops_cleanly_and_counts_what_is_left(cfg):
    docs = [doc(1), doc(2), doc(3)]
    stage, seen = stage_for(cfg, (200, GOOD), RATE)
    out = []
    assert vision_pass(stage, docs, 0.9, out) == "rate_limited"
    assert len(out) == 1 and len(seen) == 2                      # doc 3 was never attempted
    assert needs_call(stage, docs, 0.9) == 2 and len(seen) == 2  # counting makes no call

    stage, seen = stage_for(cfg, (200, GOOD), (200, GOOD))       # resume next day
    out = []
    assert vision_pass(stage, docs, 0.9, out) is None
    assert len(out) == 3 and len(seen) == 2 and stage.stats.cache_hits == 1
    assert needs_call(stage, docs, 0.9) == 0


@pytest.mark.parametrize("status,reason", [(401, "auth_error"), (403, "auth_error"), (503, "rate_limited")])
def test_vision_pass_stop_reasons(cfg, status, reason):
    stage, _ = stage_for(cfg, (status, None))
    assert vision_pass(stage, [doc(1)], 0.9, []) == reason


def test_vision_pass_stops_without_a_key(cfg, monkeypatch):
    monkeypatch.delenv("TEST_VISION_KEY")
    stage, seen = stage_for(cfg)
    assert vision_pass(stage, [doc(1)], 0.9, []) == "no_api_key" and seen == []


def test_vision_pass_carries_on_past_bad_json(cfg):
    stage, seen = stage_for(cfg, BAD, BAD, (200, GOOD))
    out = []
    assert vision_pass(stage, [doc(1), doc(2)], 0.9, out) is None
    assert len(out) == 2 and len(seen) == 3 and out[0].vision["a"].error == "bad_json"


def test_resolved_and_unreadable_pages_need_no_call(cfg):
    docs = [doc(1, ocr_conf=0.99), doc(2, readable=False)]
    stage, seen = stage_for(cfg)
    assert needs_call(stage, docs, 0.9) == 0
    out = []
    assert vision_pass(stage, docs, 0.9, out) is None
    assert seen == [] and len(out) == 2 and out[0].vision == {}


def test_needs_call_counts_a_pending_json_retry(cfg):
    """First answer was bad (cached), then the retry hit the limit: that form still needs a call."""
    stage, _ = stage_for(cfg, BAD, RATE)
    assert vision_pass(stage, [doc(1)], 0.9, []) == "rate_limited"
    assert needs_call(stage, [doc(1)], 0.9) == 1


# ---------- calibration and sweep ----------
def test_calibrate_runs_maps_raw_and_leaves_failures_at_zero():
    good = result("vision", "x", 0.5, raw={"raw_confidence": 0.5})
    failed = result("vision", error="bad_json", raw={"raw_confidence": 0.0})
    runs = [DocumentRun([], True, ocr={}, vision={"a": good}), DocumentRun([], True, ocr={}, vision={"a": failed})]
    seen = []
    out = calibrate_runs(runs, lambda raw: seen.append(raw) or 1.7)
    assert out[0].vision["a"].confidence == 1.0 and seen == [0.5]        # clamped; failure not calibrated
    assert out[1].vision["a"].confidence == 0.0
    assert runs[0].vision["a"].confidence == 0.5                          # input unchanged


def test_sweep_with_nothing_accepted(cfg):
    run = DocumentRun([], True, ocr={"a": result()}, vision={})
    row = sweep([run], [{"a": "x"}], 0.9, cfg, "test/model")[0]
    assert row["accepted_accuracy"] is None and row["human"] == 1 and row["pct_human"] == 1.0
    assert row["human_inr_per_doc"] == 5.0 and row["total_inr_per_doc"] == 5.0


def test_sweep_wrong_value_means_no_correct_doc(cfg):
    run = DocumentRun([], True, ocr={"a": result(value="wrong", conf=1.0)}, vision={})
    row = sweep([run], [{"a": "x"}], 0.9, cfg, "test/model")[0]
    assert row["accepted_accuracy"] == 0.0 and row["correct_docs"] == 0 and row["inr_per_correct_doc"] is None


def row(t, acc, total=1.0, per_correct=1.0):
    return {"stage2_threshold": t, "accepted_accuracy": acc, "total_inr_per_doc": total,
            "inr_per_correct_doc": per_correct}


def test_choose_threshold_edges():
    assert choose_threshold([], 0.95) is None
    assert choose_threshold([row(0.5, None)], 0.95) is None
    assert choose_threshold([row(0.9, 0.95), row(0.8, 0.95)], 0.95)["stage2_threshold"] == 0.8  # floor inclusive, tie
    assert choose_threshold([row(0.5, 0.96, total=3.0), row(0.9, 0.99, total=2.0)], 0.95)["stage2_threshold"] == 0.9


def test_choose_model_edges():
    assert choose_model({}) is None
    assert choose_model({"a": row(0.5, 1.0, per_correct=None)}) is None
    assert choose_model({"a": None, "b": row(0.5, 1.0, per_correct=9.0), "c": row(0.5, 1.0, per_correct=3.0)}) == "c"


# ---------- threshold on validation, numbers on test ----------
def test_threshold_comes_from_validation_rows_only():
    val = [row(0.7, 0.96, total=2.0), row(0.9, 0.99, total=3.0)]
    test = [row(0.7, 0.80, total=9.0), row(0.9, 0.99, total=1.0)]    # on test alone 0.9 would win
    picked_val, picked_test = pick_on_validation(val, test, 0.95)
    assert picked_val is val[0]
    assert picked_test is test[0]          # same threshold, even though it misses the floor on test


def test_no_validation_threshold_means_no_pick():
    test = [row(0.7, 1.0), row(0.9, 1.0)]
    assert pick_on_validation([row(0.7, 0.90), row(0.9, None)], test, 0.95) == (None, None)


def test_test_numbers_affect_neither_threshold_nor_winner():
    val = {
        "a": [row(0.7, 0.97, total=1.0, per_correct=5.0), row(0.9, 0.99, total=2.0, per_correct=1.0)],
        "b": [row(0.7, 0.97, per_correct=4.0)],
        "c": [row(0.7, 0.50, per_correct=0.1)],                 # cheapest, but never reaches the floor
    }
    tests = {   # two very different test outcomes; "a" and "c" look best in the first one
        "kind": {"a": [row(0.7, 1.0, per_correct=0.5), row(0.9, 1.0, per_correct=0.4)],
                 "b": [row(0.7, 0.2, per_correct=99.0)], "c": [row(0.7, 1.0, per_correct=0.01)]},
        "harsh": {"a": [row(0.7, 0.1, per_correct=99.0), row(0.9, 0.1, per_correct=99.0)],
                  "b": [row(0.7, 1.0, per_correct=0.5)], "c": [row(0.7, 0.1, per_correct=99.0)]},
    }
    for test in tests.values():
        picks, winner = pick_models({m: (val[m], test[m]) for m in val}, 0.95)
        assert winner == "b"
        assert picks["a"] == (val["a"][0], test["a"][0])        # test row at the validation threshold
        assert picks["b"] == (val["b"][0], test["b"][0]) and picks["c"] == (None, None)


def test_no_winner_when_no_model_validates():
    assert pick_models({"c": ([row(0.7, 0.5)], [row(0.7, 1.0)])}, 0.95) == ({"c": (None, None)}, None)


def test_shipped_train_split():
    v = load_vision_config()
    assert (v.calibration_forms, v.validation_forms) == (60, 40)


# ---------- .env ----------
def test_load_dotenv_keeps_existing_values_and_prints_nothing(tmp_path, monkeypatch, capsys):
    for name in ("T_NEW", "T_OLD", "T_QUOTED", "T_COMMENTED"):
        monkeypatch.setenv(name, "")            # registers cleanup
        monkeypatch.delenv(name)
    monkeypatch.setenv("T_OLD", "from-shell")
    env = tmp_path / ".env"
    env.write_text("T_NEW=abc\nT_OLD=from-file\n T_QUOTED = 'q v' \n# T_COMMENTED=1\nnot a line\n")
    load_dotenv(str(env))
    assert (os.environ["T_NEW"], os.environ["T_OLD"], os.environ["T_QUOTED"]) == ("abc", "from-shell", "q v")
    assert "T_COMMENTED" not in os.environ
    load_dotenv(str(tmp_path / "missing"))
    assert capsys.readouterr().out == ""
