"""MLflow conventions, the calibration registry, the eval matrix and the consistency measure.

MLflow runs against a throwaway sqlite file in tmp_path: no server, no network.
"""
import pytest

from app.cascade import registry
from app.cascade.calibration import Calibrator
from app.cascade.tracking import EXPERIMENT, MATRIX_METRICS, Tracker, common_params
from scripts import build_eval_matrix as bem
from scripts.run_consistency import compare


@pytest.fixture
def mlflow_uri(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    monkeypatch.chdir(tmp_path)          # artifacts (./mlruns) land in tmp_path too
    import mlflow
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")   # MLflow keeps the URI process-wide
    mlflow.set_experiment(EXPERIMENT)        # ... and the active experiment id: reset both to this db
    yield tmp_path
    mlflow.set_tracking_uri("")


def test_common_params_carry_everything_needed_to_trace_a_number():
    p = common_params("test", "meta/muse-ember-1.1", 0.85, {"ocr": 3, "vision": 1})
    for k in ("model", "split", "git_sha", "dataset_sha256", "normaliser_version", "calibration_version",
              "threshold_default", "stage2_threshold", "blur_threshold", "accuracy_floor",
              "template_reuse_image", "template_partial_image"):
        assert k in p, k
    assert p["calibration_version"] == "ocr=v3, vision=v1" and p["stage2_threshold"] == 0.85


def test_params_never_contain_a_secret(monkeypatch):
    monkeypatch.setenv("META_API_KEY", "sk-test-secret-value-123")
    p = common_params("test", "meta/muse-ember-1.1", 0.85, {"ocr": 1})
    assert not any("sk-test-secret-value-123" in str(v) for v in p.values())
    assert not any("key" in k.lower() and "api" in k.lower() for k in p)


def test_disabled_tracker_does_nothing():
    t = Tracker("x", enabled=False)
    with t.parent("p", {"a": 1}) as run:
        assert run is None
        with t.child("stage", {"split": "test"}, matrix_row="r") as c:
            assert c is None
            t.metrics({"a": 1.0})
            t.artifacts("does-not-exist")


def test_parent_and_nested_children_with_matrix_tags(mlflow_uri):
    import mlflow
    t = Tracker("unit")
    with t.parent("parent", {"split": "validation+test"}) as p:
        with t.child("stage2-vision", {"split": "test"}, matrix_row="m @ 0.85"):
            t.metrics({"official_accuracy": 0.9, "skipped": None, "flag": True})
    runs = mlflow.search_runs([mlflow.get_experiment_by_name(EXPERIMENT).experiment_id], output_format="list")
    child = next(r for r in runs if r.data.tags.get("level") == "child")
    assert child.data.tags["mlflow.parentRunId"] == p.info.run_id
    assert child.data.tags["matrix_row"] == "m @ 0.85" and child.data.tags["split"] == "test"
    assert child.data.metrics == {"official_accuracy": 0.9}       # None and bool are not metrics


def test_register_moves_champion_and_load_uses_it(mlflow_uri):
    import mlflow
    a = Calibrator.fit([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1])
    b = Calibrator.fit([0.1, 0.2, 0.8, 0.9], [0, 1, 1, 1])
    with mlflow.start_run():
        v1 = registry.register(a, "unit-cal")
    with mlflow.start_run():
        v2 = registry.register(b, "unit-cal")
    cal, v = registry.load_champion("unit-cal")
    assert (v1, v2, v) == (1, 2, 2)
    assert cal.many([0.15]) == pytest.approx(b.many([0.15]))


def test_missing_champion_is_a_clear_error(mlflow_uri):
    with pytest.raises(LookupError, match="champion"):
        registry.load_champion("never-registered")


def test_vision_names_are_valid_registry_names():
    assert registry.vision_name("meta/muse-ember-1.1") == "formlens-vision-calibration-meta-muse-ember-1.1"


def _found():
    def run(metrics, params=None):
        return {"metrics": metrics, "params": params or {}, "run_id": "r", "git_sha": "abc"}
    return {
        ("OCR-only", "test"): run({"pct_auto_accepted": 0.0, "inr_per_doc": 10.0, "median_latency_s": 1.0}),
        ("m @ 0.85", "test"): run({"official_accuracy": 0.92, "ocr_median_latency_s": 1.0}),
        ("Full cascade", "test"): run({"official_accuracy": 0.92, "ocr_median_latency_s": 1.0},
                                      {"stage2_threshold": "0.85", "threshold_choice": "best on validation (floor not met)"}),
        ("Stage A image", "test"): run({"hit_at_3": 1.0}),
        ("consistency", "validation"): run({"consistency": 0.97, "stage2_median_latency_s": 9.0}),
    }


def test_matrix_rows_in_order_with_derived_cells(monkeypatch):
    monkeypatch.setattr(bem, "MODEL", "m")
    rows = bem.assemble(_found(), "test")
    names = [r["row"] for r in rows]
    assert names[0] == "OCR-only" and names[1] == "m @ 0.85" and names[2].startswith("Full cascade @ 0.85")
    assert names[-3:] == ["All-human baseline", "Stage A image", "Stage A text"]
    full = rows[2]
    assert full["median_latency_s"] == 10.0 and full["hit_at_3"] == 1.0
    assert full["consistency"] is None                             # consistency is measured on validation only
    assert rows[-1]["hit_at_3"] is None and rows[-1]["run_id"] == ""   # never logged -> empty, not invented


def test_matrix_markdown_has_every_column_and_the_audit_note(monkeypatch):
    monkeypatch.setattr(bem, "MODEL", "m")
    md = bem.markdown({"test": bem.assemble(_found(), "test")}, _found())
    for _, header, _, _ in bem.COLUMNS:
        assert header in md
    assert "biased upward" in md and "## Test" in md
    assert {k for k, *_ in bem.COLUMNS} <= set(MATRIX_METRICS) | {"median_latency_s"}


def _pair(v1, v2, gold, c1=0.9, c2=0.9, e1=None, e2=None, r1=0.99, r2=0.99):
    return {"value1": v1, "value2": v2, "gold": gold, "cal1": c1, "cal2": c2, "error1": e1, "error2": e2,
            "raw1": r1, "raw2": r2}


def test_consistency_counts_same_values_and_accuracy_difference():
    pairs = [_pair("1,000", "1000", "1000"),            # same after normalisation, not same characters
             _pair("A", "A", "A"),
             _pair("B", "C", "C", c2=0.5),             # changed answer, and it flips to a person
             _pair("D", None, "D", e2="rate_limited")]  # failed in run 2: not compared
    r = compare(pairs, 0.85)
    assert r["compared"] == 3 and r["consistency"] == pytest.approx(2 / 3)
    assert r["pct_identical_exact"] == pytest.approx(1 / 3)
    assert r["routing_flips"] == 1
    assert r["raw_accuracy_run1"] == pytest.approx(3 / 4) and r["raw_accuracy_run2"] == pytest.approx(3 / 3)
    assert r["accepted_run2"] == 2 and r["accepted_accuracy_run2"] == 1.0



def test_logged_dataset_checksum_is_the_one_the_loader_verifies():
    from app.cascade.tracking import FUNSD_SHA256
    from scripts.load_funsd import SHA256
    assert FUNSD_SHA256 == SHA256
