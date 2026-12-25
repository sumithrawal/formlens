"""Replay (CI fixtures), the JSON calibrator and the smoke eval gate. No network, no models."""
import json
from pathlib import Path

import numpy as np
import pytest

from app.cascade.calibration import Calibrator, PointsCalibrator
from app.cascade.cascade import DocumentRun
from app.cascade.replay import ReplayEmbedder, ReplayMiss, ReplayProvider, ReplayStore, ReplayVisionStage, memory_rows, replay_key
from app.cascade.types import FieldResult
from app.cascade.vision_stage import SYSTEM, ModelSpec, VisionConfig, build_prompt
from scripts.smoke_eval import FIXTURES, ZIP, gate, markdown, meets_floor, score

SPEC = ModelSpec("test/model", "test", "m-1", "https://example.invalid/v1", "TEST_VISION_KEY", 1.0, 2.0)
CFG = VisionConfig(models=[SPEC], usd_inr=100.0, human_review_inr_per_field=5.0, max_retries=0,
                   backoff_base_s=1.0, max_wait_s=30.0, cache_dir="unused")
FIELDS = [{"name": "name", "label": "Name:"}, {"name": "date", "label": "Date:"}]
OK = json.loads((Path(__file__).parent / "fixtures" / "vision" / "ok.json").read_text())


# ---------- calibrator as plain numbers ----------

def test_points_calibrator_matches_isotonic_everywhere(tmp_path):
    rng = np.random.default_rng(0)
    raw = rng.uniform(0, 1, 300)
    cal = Calibrator.fit(raw, rng.uniform(0, 1, 300) < raw)
    pts = PointsCalibrator.from_calibrator(cal)
    pts.save(tmp_path / "c.json")
    back = PointsCalibrator.load(tmp_path / "c.json")
    xs = np.linspace(-0.5, 1.5, 2001)                  # includes values outside the fitted range
    assert np.allclose(cal.many(xs), back.many(xs), atol=0) and back(0.5) == pytest.approx(cal(0.5))


def test_points_calibrator_rejects_bad_points():
    with pytest.raises(ValueError):
        PointsCalibrator([], [])


# ---------- replay ----------

def recording(tmp_path, stem="formA", fields=FIELDS, response=OK):
    """A one-form recording, keyed the way ReplayVisionStage looks it up."""
    stage = ReplayVisionStage(SPEC, CFG, ReplayStore(tmp_path))
    body = stage._body([], [f["name"] for f in fields])
    params = {k: v for k, v in body.items() if k != "messages"}
    key = replay_key(stem, SYSTEM + "\n\n" + build_prompt(fields), SPEC.model, params)
    (tmp_path / "stage2").mkdir(exist_ok=True)
    (tmp_path / "stage2" / f"{stem}.json").write_text(json.dumps({"responses": [{"key": key, "response": response}]}))
    return ReplayStore(tmp_path)


def test_replay_answers_from_the_recording_without_a_call(tmp_path, monkeypatch):
    monkeypatch.delenv("TEST_VISION_KEY", raising=False)     # no key needed: nothing is sent
    store = recording(tmp_path)
    store.bind(b"page-bytes", "formA")
    stage = ReplayVisionStage(SPEC, CFG, store)
    res = {r.field: r for r in stage.run(b"page-bytes", FIELDS)}
    assert res["name"].value == "Asha Rao" and res["date"].value == "12/05/1999"
    assert stage.stats.calls == 0 and stage.stats.cache_hits == 1
    assert res["name"].raw["notional_cost_inr"] > 0           # costs still come from the recorded usage


def test_a_changed_field_list_is_a_hard_miss(tmp_path):
    store = recording(tmp_path)
    store.bind(b"page-bytes", "formA")
    with pytest.raises(ReplayMiss):
        ReplayVisionStage(SPEC, CFG, store).run(b"page-bytes", FIELDS[:1])


def test_an_unbound_page_is_a_hard_miss(tmp_path):
    with pytest.raises(ReplayMiss):
        ReplayVisionStage(SPEC, CFG, recording(tmp_path)).run(b"other-bytes", FIELDS)


def test_replay_never_writes_and_never_calls(tmp_path):
    stage = ReplayVisionStage(SPEC, CFG, recording(tmp_path))
    with pytest.raises(ReplayMiss):
        stage.cache.put("k", {})
    with pytest.raises(ReplayMiss):
        ReplayProvider().chat({})


def test_replay_embedder_by_form(tmp_path):
    np.savez_compressed(tmp_path / "embeddings.npz", names=np.array(["train/a", "test/q"]),
                        vectors=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))
    store = ReplayStore(tmp_path)
    store.bind(b"png", "q")
    emb = ReplayEmbedder(store)
    assert emb.image(b"png") == [0.0, 1.0]
    assert memory_rows(store) == [("a", [1.0, 0.0])]
    with pytest.raises(ReplayMiss):
        emb.text("words")
    with pytest.raises(ReplayMiss):
        store.embedding("test/missing")


# ---------- scoring and the gate ----------

def vrun(**fields):
    """A DocumentRun whose Stage 2 read each field as (value, confidence)."""
    vision = {k: FieldResult(k, v, c, 0.0, "vision", raw={"notional_cost_inr": 0.5}) for k, (v, c) in fields.items()}
    return DocumentRun([{"name": k} for k in fields], True, b"", {}, vision)


def test_score_routes_and_costs_like_the_eval():
    runs = [vrun(a=("x", 0.95), b=("y", 0.5)), vrun(a=("wrong", 0.99))]
    s = score(runs, [{"a": "x", "b": "y"}, {"a": "right"}], 0.9, 0.9, human_inr=5.0)
    assert (s["accepted"], s["accepted_correct"], s["human"], s["correct_docs"]) == (2, 1, 1, 1)
    assert s["accepted_accuracy"] == 0.5 and s["model_inr"] == 1.5
    assert s["inr_per_correct_doc"] == pytest.approx(1.5 + 5.0)


BASE = {"accepted_accuracy": 0.90, "inr_per_correct_doc": 10.0}


@pytest.mark.parametrize("acc, cost, n_fails", [
    (0.90, 10.0, 0), (0.90, 11.0, 0),            # +10% exactly is allowed
    (0.95, 9.0, 0),                              # better on both: pass
    (0.90, 11.01, 1),                            # cost regression
    (0.8999, 10.0, 1),                           # any accuracy drop
    (0.85, 12.0, 2),
    (None, 10.0, 0),                             # nothing machine-accepted: no accuracy to compare
])
def test_gate_fails_only_on_regression(acc, cost, n_fails):
    assert len(gate({"accepted_accuracy": acc, "inr_per_correct_doc": cost}, BASE)) == n_fails


def test_below_the_floor_is_not_a_failure_by_itself():
    cur = {"accepted_accuracy": 0.886, "inr_per_correct_doc": 9.64}
    assert gate(cur, {"accepted_accuracy": 0.886, "inr_per_correct_doc": 9.64}) == []
    assert meets_floor(cur, 0.95) is False and meets_floor({"accepted_accuracy": 0.97}, 0.95) is True
    assert meets_floor({"accepted_accuracy": None}, 0.95) is None


def test_gate_needs_a_baseline_and_keeps_a_correct_document():
    assert any("baseline" in x for x in gate({"accepted_accuracy": 0.99, "inr_per_correct_doc": 1.0}, None))
    assert any("undefined" in x for x in gate({"accepted_accuracy": None, "inr_per_correct_doc": None}, BASE))


def test_markdown_shows_the_target_and_the_gate():
    cur = {"accepted_accuracy": 0.886, "inr_per_correct_doc": 9.64, "live_calls": 0}
    md = markdown(cur, BASE, 0.95, [])
    assert "accepted-field accuracy ≥ 0.95: ❌ not met official" in md and "**Gate: PASS**" in md
    md = markdown({**cur, "accepted_accuracy": 0.97}, BASE, 0.95, ["too dear"])
    assert "✅ met" in md and "**Gate: FAIL**" in md and "- too dear" in md
    assert "| Accepted-field accuracy (official FUNSD) | 0.9700 | 0.9000 |" in md


# ---------- the committed fixtures ----------

def test_committed_fixtures_are_complete():
    manifest = json.loads((FIXTURES / "smoke_set.json").read_text())
    stems = [f["stem"] for f in manifest["forms"]]
    assert len(stems) == len(set(stems)) == 10 and all(f["why"] for f in manifest["forms"])
    store = ReplayStore(FIXTURES)
    assert len(store.responses) >= 10
    for s in stems:
        rec = json.loads((FIXTURES / "stage2" / f"{s}.json").read_text())
        assert rec["responses"] and rec["model"] == manifest["model"]
        assert len(store.embedding(f"test/{s}")) == 512
    assert len(memory_rows(store)) == 149
    text = "".join(p.read_text() for p in (FIXTURES / "stage2").glob("*.json"))
    assert "Bearer" not in text and "sk-" not in text                 # recordings carry no secrets


# ---------- end to end (CI fetches FUNSD; locally it needs data/funsd/dataset.zip) ----------

@pytest.mark.skipif(not ZIP.exists(), reason="FUNSD zip not downloaded")
def test_smoke_run_reproduces_the_baseline(conn):
    from scripts.smoke_eval import run_smoke
    result = run_smoke(conn)
    base = json.loads(Path("reports/baseline.json").read_text())
    assert result["live_calls"] == 0 and result["replayed_responses"] == base["replayed_responses"]
    for k in ("accepted", "accepted_correct", "human", "correct_docs", "accepted_accuracy", "inr_per_correct_doc"):
        assert result[k] == base[k], k


def test_errata_swap_only_listed_fields(tmp_path):
    from app.cascade.errata import audited, load_errata
    f = tmp_path / "e.csv"
    f.write_text("# comment line\nsplit,form,field,official_gold,audited_gold,kind,evidence\n"
                 "test,formA,date,B-17-88,8-17-88,typo,scan reads 8-17-88\n")
    e = load_errata(f)
    assert e == {("formA", "date"): "8-17-88"}
    assert audited({"date": "B-17-88", "to": "x"}, "formA", e) == {"date": "8-17-88", "to": "x"}
    assert audited({"date": "B-17-88"}, "formB", e) == {"date": "B-17-88"}
    assert load_errata(tmp_path / "missing.csv") == {}


def test_committed_errata_file_is_well_formed():
    from app.cascade.errata import ERRATA, load_errata
    e = load_errata(ERRATA)
    assert len(e) == 21 and all(v for v in e.values())
