"""Phase 11: data tags (mixing raises), bootstrap intervals, the e2e harness, the CI gate, the matrix.
Synthetic data only: the fixture alert list is invented (scripts/make_bw_fixture.py)."""
import random
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import psycopg
import pytest

from app.evals.rows import Row
from app.evals.stats import MixedTagsError, bootstrap_median, bootstrap_rate, one_tag
from app.matching import matcher
from scripts import build_eval_matrix as bem
from scripts import bw_gate
from scripts import e2e_render as rd
from scripts import run_e2e_eval as e2e
from scripts.run_purchase_eval import matrix_rows as purchase_rows

FIXTURE = Path("tests/fixtures/batchwatch/alerts.jsonl")
ST = matcher.Settings(method="confusion", max_cost=0.25, product_similar=0.8, product_different=0.2)


# ---------- the tag rule ----------
def test_one_tag_accepts_a_single_tag():
    assert one_tag(["real", "real"]) == "real"


@pytest.mark.parametrize("tags", [["real", "generated"], ["planted", "synthetic"], ["real", "synthetic", "real"]])
def test_mixing_tags_raises(tags):
    with pytest.raises(MixedTagsError):
        one_tag(tags)


def test_unknown_or_missing_tag_raises():
    with pytest.raises(ValueError):
        one_tag(["realish"])
    with pytest.raises(MixedTagsError):
        one_tag([])
    with pytest.raises(ValueError):
        Row("matching", "gemini", "test", {})


def test_purchase_rows_refuse_mixed_tags():
    base = {"input_type": "strip", "scores": {"batch": [True]}, "cost_inr": 0.0, "latency_ms": 100}
    with pytest.raises(MixedTagsError):
        purchase_rows([{**base, "data_tag": "real"}, {**base, "data_tag": "generated"}], "real")
    rows = purchase_rows([{**base, "data_tag": "generated"}], "generated")
    assert rows[0].data_tag == "generated" and rows[0].rates["batch_accuracy"].value == 1.0


# ---------- bootstrap ----------
def test_bootstrap_is_fixed_seed_and_brackets_the_rate():
    x = [1] * 70 + [0] * 30
    a, b = bootstrap_rate(x), bootstrap_rate(x)
    assert a == b and a.value == 0.7 and a.n == 100
    assert a.lo < 0.7 < a.hi and 0.55 < a.lo and a.hi < 0.85


def test_bootstrap_ratio_of_sums_over_clusters():
    r = bootstrap_rate([2, 0, 1], [2, 2, 1])            # 3 of 5 items, 3 images
    assert r.value == 0.6 and r.n == 5 and r.units == 3
    assert bootstrap_rate([], []).value is None
    assert bootstrap_median([1.0, 2.0, 3.0]).value == 2.0


# ---------- the e2e harness ----------
def test_render_is_deterministic_and_degrades():
    item = {"product": "Paracetamol Tablets IP 500 mg", "batch": "AB12345", "exp": date(2027, 5, 1)}
    out = []
    for _ in range(2):
        rng = random.Random(3)
        out.append(rd.degrade(rd.strip_image(item, rng), rng, "harsh"))
    assert out[0][0] == out[1][0] and out[0][1]["jpeg_quality"] == 50 and len(out[0][1]["glare"]) == 2


def test_align_pairs_batches_by_confusion_distance():
    rows = [{"batch_norm": "XY999"}, {"batch_norm": "8NG022"}, {"batch_norm": None}]
    assert e2e.align(rows, ["BNG022", "XY999", "QQ111"]) == [1, 0, 2]      # the leftover pairs in print order
    assert e2e.align(rows[:2], ["BNG022", "XY999", "QQ111"]) == [1, 0, None]


def _case(read_norm, matches, truth=(7,), rejected=False):
    specs = [{"kind": "positive", "damage": "clean", "batch_raw": "BNG022", "truth": list(truth)},
             {"kind": "easy", "damage": None, "batch_raw": "ZZ123", "truth": []}]
    images = [{"id": 0, "input_type": "bill", "items": [0, 1]}]
    rows = [{"id": 1, "batch_norm": read_norm}, {"id": 2, "batch_norm": "ZZ123"}]
    reads = {0: {"rows": rows, "params": {"condition": "mild"}, "latency_ms": 5, "rejected": rejected,
                 "diag": [{"batch_norm": None}] if rejected else None}}
    items, _ = e2e.score(images, specs, reads, matches, {7: "BNG022", 9: "ZZ123"}, ST)
    return items


@pytest.mark.parametrize("read,matches,miss", [
    ("BNG022", {1: [(7, "strong")]}, None),                       # found
    ("8NG022", {1: [(7, "possible")]}, None),                     # misread, absorbed by the matcher
    (None, {}, "not read: no batch found"),
    ("QQ999", {}, "misread beyond matcher"),
    ("BNG022", {}, "product mismatch"),                           # batch reached, product kept it from proposing
    ("BNG022", {1: [(7, "weak")]}, "weak only"),                  # proposed, but not in the default queue
])
def test_miss_is_put_where_it_happened(read, matches, miss):
    pos = _case(read, matches)[0]
    assert pos.get("miss") == miss
    assert pos["outcome"] == ("caught" if miss is None else "silently_missed")


def test_stage0_rejection_and_false_alarms_are_counted():
    items = _case(None, {2: [(9, "strong")]}, rejected=True)
    assert items[0]["outcome"] == "needs_retake" and "miss" not in items[0]
    assert items[0]["readable_without_blur_check"] is False
    assert items[1]["false_alarm"] is True                         # a clean purchase with a strong match


def test_e2e_end_to_end_on_the_fixture(fresh_db_url):
    with psycopg.connect(fresh_db_url) as conn:
        res = e2e.run(conn, groups=3, workers=1, alerts_fixture=FIXTURE)
        assert conn.execute("SELECT count(*) FROM public.purchases").fetchone()[0] == 0     # never the real tables
        assert conn.execute("SELECT count(*) FROM pg_namespace WHERE nspname = %s", (e2e.SCHEMA,)).fetchone()[0] == 0
    a = res["by_type"]["all"]
    assert res["data_tag"] == "synthetic" and res["cost_inr"] == 0.0
    assert a["positives"] == res["kinds"]["positive"] == 3
    out = Counter(x["outcome"] for x in res["_items"] if x["kind"] == "positive")
    assert sum(out.values()) == 3 and set(out) <= set(e2e.OUTCOMES)
    assert sum(a["misses"].values()) == out["silently_missed"] and set(a["misses"]) <= set(e2e.MISS_KINDS)
    assert np.isclose(a["caught"].value + a["needs_retake"].value + a["silently_missed"].value, 1.0)
    assert a["recall_strong_possible"].n == 3 and a["false_alarms_per_100"].n == a["clean"]


# ---------- the gate ----------
def _cur(recall, fa, silent=0.1):
    part = {"recall_strong_possible": {"value": recall}, "false_alarms_per_100": {"value": fa}}
    return {"matching": part, "end_to_end": {**part, "silently_missed": {"value": silent}}}


def test_gate_passes_on_the_baseline_and_within_tolerance():
    base = {**_cur(0.9, 0.01), "tolerance": {"recall_drop": 0.05, "fa_rise_per_100": 1.0}}
    assert bw_gate.gate(_cur(0.9, 0.01), base) == []
    assert bw_gate.gate(_cur(0.86, 0.019), base) == []            # -0.04 recall, +0.9 per 100


def test_gate_fails_on_recall_drop_or_false_alarm_rise():
    base = {**_cur(0.9, 0.01), "tolerance": {"recall_drop": 0.05, "fa_rise_per_100": 1.0}}
    assert any("dropped" in f for f in bw_gate.gate(_cur(0.84, 0.01), base))
    assert any("rose" in f for f in bw_gate.gate(_cur(0.9, 0.025), base))
    assert any("silently_missed rose" in f for f in bw_gate.gate(_cur(0.9, 0.01, silent=0.16), base))
    assert bw_gate.gate(_cur(0.9, 0.01, silent=0.14), base) == []
    assert bw_gate.gate(_cur(0.9, 0.01), None)                    # no baseline: fail, create one on purpose


def test_committed_baseline_has_the_batchwatch_gate():
    import json
    b = json.loads(Path("reports/baseline.json").read_text())["batchwatch"]
    assert b["tolerance"] == bw_gate.TOLERANCE
    assert all(b["matching"][k]["value"] is not None for k in bw_gate.GATED)
    assert all(b["end_to_end"][k]["value"] is not None for k in bw_gate.GATED_E2E)


# ---------- the matrix ----------
def test_matrix_shows_pending_cells_with_their_command():
    cells = bem.bw_cells({})
    real = [c for c in cells if c["data_tag"] == "real" and c["row"].startswith("purchase reading")]
    assert real and all(c["status"].startswith("pending: no") and "run_purchase_eval" in c["command"] for c in real)
    assert any(c["row"] == "purchase reading: strip · whatsapp" for c in real)
    gen = [c for c in cells if c["data_tag"] == "generated"]
    assert gen and all(c["status"].startswith("skipped") for c in gen)
    pt_cells = {c["data_tag"]: c for c in cells if c["row"] == "photo-type"}
    assert set(pt_cells) == {"real", "synthetic", "generated"}
    assert pt_cells["real"]["status"].startswith("pending") and "--tag real" in pt_cells["real"]["command"]
    assert "pending: no real data" in bem.bw_markdown(cells)


def test_matrix_formats_a_measured_row_with_interval_and_n():
    found = {("matching", "planted"): {"metrics": {"recall_strong_possible": 0.9, "recall_strong_possible_lo": 0.88,
                                                   "recall_strong_possible_hi": 0.92, "recall_strong_possible_n": 400,
                                                   "cost_inr": 0.0, "latency_s": 0.001},
                                       "params": {"note": ""}, "run_id": "r1", "git_sha": "abc123", "split": "test"}}
    cell = next(c for c in bem.bw_cells(found) if c["row"] == "matching")
    assert cell["status"] == "measured" and cell["n"] == 400
    assert "recall strong+possible 0.900 [0.880–0.920] (n=400)" in bem.bw_markdown([cell])


# ---------- freshness ----------
def test_freshness_is_split_into_our_delay_and_regulator_lag(fresh_db_url):
    from scripts.run_alert_evals import freshness_rows
    t0 = datetime(2026, 12, 1, tzinfo=timezone.utc)
    with psycopg.connect(fresh_db_url) as conn:
        for i, (b, month) in enumerate([("AB1234", "2026-10-01"), ("CD5678", "2026-11-01")]):
            conn.execute("""INSERT INTO quality_alerts (kind, product_raw, product_norm, batch_raw, batch_norm, source,
                                alert_month, fetched_at, raw_sha256) VALUES ('nsq', 'X Tablets', 'X TABLETS', %s, %s,
                                'cdsco_portal', %s, %s, 'fixture')""", (b, b, month, t0 + timedelta(hours=i)))
        conn.execute("""INSERT INTO quality_alerts (kind, product_raw, product_norm, batch_raw, batch_norm, source,
                            alert_month, fetched_at, raw_sha256) VALUES ('nsq', 'X Tablets', 'X TABLETS', 'EF9012',
                            'EF9012', 'cdsco_portal', '2026-12-01', %s, 'fixture')""",
                     (datetime(2027, 1, 20, tzinfo=timezone.utc),))
        rows = {r.bw_row: r for r in freshness_rows(conn)}
        assert set(rows) == {"freshness: regulator lag"}                # no re-check yet: our delay is pending
        hi = conn.execute("SELECT max(id) FROM quality_alerts").fetchone()[0]
        conn.execute("INSERT INTO matcher_runs (direction, watermark_from, watermark, settings, finished_at) "
                     "VALUES ('alerts', 0, %s, '{}', %s)", (hi, datetime(2027, 1, 22, tzinfo=timezone.utc)))
        rows = {r.bw_row: r for r in freshness_rows(conn)}
    lag = rows["freshness: regulator lag"]
    # October came in with the backfill (left out); November is the backfill's newest (30 days), December a
    # regular fetch (19 days)
    assert lag.params["months"] == "2026-11,2026-12" and lag.params["backfill_months_left_out"] == 1
    assert lag.rates["regulator_lag_days_median"].n == 2
    ours = rows["freshness: our delay"]
    assert ours.data_tag == "real" and ours.rates["rechecked"].value == 1.0 and ours.rates["rechecked"].n == 3
    assert np.isclose(ours.rates["days_fetch_to_recheck_median"].value, 52 - 1 / 24, atol=1e-3)   # 52 d, 52 d - 1 h, 2 d


# ---------- a rejected photo is never silent ----------
def test_blurry_upload_returns_needs_retake_and_stores_nothing(fresh_db_url, tmp_path, monkeypatch):
    import cv2
    from fastapi.testclient import TestClient
    from psycopg.rows import dict_row

    from app import main
    from app.db import get_conn
    from app.purchases import pipeline, store
    monkeypatch.setattr(store, "STORE_DIR", tmp_path)
    rng = random.Random(1)
    img = rd.strip_image({"product": "Paracetamol Tablets IP 500 mg", "batch": "AB12345", "exp": date(2027, 5, 1)}, rng)
    data = cv2.imencode(".jpg", cv2.GaussianBlur(img, (0, 0), 4))[1].tobytes()

    def conn():
        with psycopg.connect(fresh_db_url, row_factory=dict_row) as c:
            yield c
    main.app.dependency_overrides[get_conn] = conn
    try:
        r = TestClient(main.app).post("/purchases", files={"file": ("s.jpg", data)}, data={"input_type": "strip"})
    finally:
        main.app.dependency_overrides.clear()
    body = r.json()
    assert r.status_code == 200 and body["status"] == "needs_retake"
    assert body["reason"]["reason"] == "blur" and body["reason"]["blur_score"] < body["reason"]["blur_threshold"]
    assert body["reason"]["advice"] == pipeline.RETAKE_ADVICE and "ids" not in body
    with psycopg.connect(fresh_db_url) as c:
        assert c.execute("SELECT count(*) FROM purchases").fetchone()[0] == 0
        assert c.execute("SELECT count(*) FROM matcher_runs").fetchone()[0] == 0
    assert list(tmp_path.iterdir()) == []                             # no stored image either
