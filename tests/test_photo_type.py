"""Phase 9b: photo-type split, routing (shadow and champion) and the tiny fixture model. No training, no download."""
from __future__ import annotations

import random
import shutil
from datetime import date
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.routing import photo_type as pt
from scripts import train_photo_type as tp

TINY = Path("tests/fixtures/photo_type/tiny")


def _jpg(seed: int = 0) -> bytes:
    img = np.random.default_rng(seed).integers(0, 255, (300, 400, 3), dtype=np.uint8)
    return cv2.imencode(".jpg", img)[1].tobytes()


def _pred(label: str, conf: float) -> pt.Prediction:
    rest = (1 - conf) / 3
    return pt.Prediction(label, conf, {k: (conf if k == label else rest) for k in pt.LABELS}, 1.0)


# ---------- split ----------
def test_no_group_is_in_two_splits_and_split_is_60_20_20_and_fixed():
    rng = random.Random(3)
    groups = {f"{lab}_item{i}_01": lab for lab in pt.LABELS for i in range(rng.randint(20, 40))}
    a, b = tp.split_groups(groups), tp.split_groups(dict(reversed(list(groups.items()))))
    assert a == b                                                           # fixed seed, order-independent
    for lab in pt.LABELS:
        gs = [g for g, v in groups.items() if v == lab]
        counts = {s: sum(a[g] == s for g in gs) for s in ("train", "validation", "test")}
        assert abs(counts["train"] - 0.6 * len(gs)) <= 1 and abs(counts["validation"] - 0.2 * len(gs)) <= 1


def test_collect_keeps_shots_of_one_item_together(tmp_path):
    for lab in pt.LABELS:
        (tmp_path / lab).mkdir()
        for k in range(6):
            for shot in "ab":
                (tmp_path / lab / f"{lab}_it{k}_01_{shot}.jpg").write_bytes(_jpg(k))
    items = tp.collect(tmp_path)
    assert len(items) == 48
    by_group: dict[str, set[str]] = {}
    for it in items:
        by_group.setdefault(it.group, set()).add(it.split)
    assert all(len(s) == 1 for s in by_group.values())                      # no group in two splits
    m = tp.write_manifest(items, "synthetic", tmp_path / "rep")
    assert m.read_text().splitlines()[0] == "photo,label,group,split,data_tag,sha256"


# ---------- calibration ----------
def test_temperature_scaling_lowers_nll_and_keeps_the_class():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 400)
    logits = rng.normal(0, 1, (400, 4))
    logits[np.arange(400), y] += 1.0
    logits *= 6                                                             # overconfident
    t = pt.fit_temperature(logits, y)
    assert t > 1.5 and pt.nll(logits, y, t) < pt.nll(logits, y, 1.0)
    assert (pt.softmax(logits, t).argmax(1) == logits.argmax(1)).all()
    assert pt.ece(pt.softmax(logits, t), y) < pt.ece(pt.softmax(logits), y)


def test_threshold_on_validation_meets_the_routing_precision():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 3, 300)
    conf = rng.uniform(0.3, 1.0, 300)
    pred = np.where(rng.uniform(size=300) < conf, y, (y + 1) % 3)           # higher confidence, more often right
    probs = np.full((300, 4), 0.0)
    probs[np.arange(300), pred] = conf
    probs[:, 3] = 1 - conf
    t = tp.pick_threshold(probs, y)
    m = (probs.max(1) >= t) & (probs.argmax(1) != 3)
    assert t < 1.01 and (probs.argmax(1)[m] == y[m]).mean() >= tp.ROUTE_PRECISION


# ---------- routing rule ----------
def test_shadow_mode_keeps_the_declared_type_whatever_the_guess():
    for guess in pt.LABELS:
        for conf in (0.1, 0.99):
            d = pt.route("strip", _pred(guess, conf), mode="shadow", threshold=0.8)
            assert d.status == "routed" and d.input_type == "strip" and d.guess == guess    # guess only logged


def test_no_classifier_keeps_the_declared_type():
    d = pt.route("carton", None, mode="none", threshold=1.0)
    assert d.status == "routed" and d.input_type == "carton" and d.guess is None


@pytest.mark.parametrize("label", ["bill", "strip", "carton"])
def test_champion_routes_each_readable_label(label):
    d = pt.route(label, _pred(label, 0.97), mode="champion", threshold=0.8)
    assert d.status == "routed" and d.input_type == label
    d = pt.route(None, _pred(label, 0.97), mode="champion", threshold=0.8)
    assert d.status == "routed" and d.input_type == label


@pytest.mark.parametrize("declared,guess,conf,why", [
    ("bill", "other", 0.99, "something other"),          # other -> ask
    ("bill", "bill", 0.55, "below"),                     # low confidence -> ask
    ("bill", "strip", 0.97, "you said bill"),            # confident disagreement -> ask
])
def test_champion_asks_the_user(declared, guess, conf, why):
    d = pt.route(declared, _pred(guess, conf), mode="champion", threshold=0.8)
    assert d.status == "needs_user_label" and d.input_type is None and why in d.reason


# ---------- the tiny fixture model ----------
def test_tiny_fixture_loads_and_predicts():
    m = pt.PhotoTypeModel.from_dir(TINY)
    p = m.predict(_jpg())
    assert p.label in pt.LABELS and np.isclose(sum(p.probs.values()), 1, atol=1e-3)
    assert (TINY / "weights.pt").stat().st_size < 50_000


def test_candidate_dir_means_shadow_mode(tmp_path):
    shutil.copytree(TINY, tmp_path / "candidate")
    d = pt.classify(_jpg(), "bill", root=tmp_path)
    assert d.mode == "shadow" and d.input_type == "bill" and d.guess in pt.LABELS


def test_champion_dir_routes_by_the_classifier(tmp_path):
    shutil.copytree(TINY, tmp_path / "champion")
    m = pt.PhotoTypeModel.from_dir(tmp_path / "champion")
    p = m.predict(_jpg())
    d = pt.classify(_jpg(), p.label, root=tmp_path)
    assert d.mode == "champion"
    want = "routed" if p.label != "other" and p.confidence >= m.threshold else "needs_user_label"
    assert d.status == want


def test_missing_or_broken_model_never_blocks_uploads(tmp_path):
    (tmp_path / "champion").mkdir()
    (tmp_path / "champion" / "meta.json").write_text('{"kind": "torch", "arch": "nope", "labels": []}')
    d = pt.classify(_jpg(), "strip", root=tmp_path)
    assert d.mode == "none" and d.input_type == "strip"


# ---------- POST /purchases ----------
def _post(fresh_db_url, data, input_type, route=None):
    import psycopg
    from fastapi.testclient import TestClient
    from psycopg.rows import dict_row

    from app import main
    from app.db import get_conn
    from app.purchases import api

    def conn():
        with psycopg.connect(fresh_db_url, row_factory=dict_row) as c:
            yield c
    main.app.dependency_overrides[get_conn] = conn
    if route:
        main.app.dependency_overrides[api.get_photo_router] = lambda: route
    try:
        return TestClient(main.app).post("/purchases", files={"file": ("p.jpg", data)}, data={"input_type": input_type})
    finally:
        main.app.dependency_overrides.clear()


def test_upload_in_shadow_mode_logs_the_guess_and_reads_the_declared_type(fresh_db_url, tmp_path, monkeypatch):
    import psycopg

    from app.purchases import store
    from scripts import e2e_render as rd
    monkeypatch.setattr(store, "STORE_DIR", tmp_path / "store")
    shutil.copytree(TINY, tmp_path / "pt" / "candidate")
    monkeypatch.setattr(pt, "ROOT", tmp_path / "pt")
    img = rd.strip_image({"product": "Paracetamol Tablets IP 500 mg", "batch": "AB12345", "exp": date(2027, 5, 1)},
                         random.Random(1))
    body = _post(fresh_db_url, cv2.imencode(".jpg", img)[1].tobytes(), "strip").json()
    assert body["photo_type"]["mode"] == "shadow" and body["photo_type"]["input_type"] == "strip"
    assert body["status"] in ("read", "needs_retake") and body["input_type"] == "strip"
    if body["status"] == "read":
        with psycopg.connect(fresh_db_url) as c:
            steps = c.execute("SELECT preprocess_steps FROM purchases").fetchone()[0]
        assert steps[0].startswith("photo_type shadow:")


def test_champion_unsure_returns_needs_user_label_and_stores_nothing(fresh_db_url, tmp_path, monkeypatch):
    import psycopg

    from app.purchases import store
    monkeypatch.setattr(store, "STORE_DIR", tmp_path)

    def unsure(data, declared):
        return pt.route(declared, _pred("bill", 0.4), mode="champion", threshold=0.8)
    r = _post(fresh_db_url, _jpg(), "bill", route=unsure)
    body = r.json()
    assert r.status_code == 200 and body["status"] == "needs_user_label" and "below" in body["photo_type"]["reason"]
    with psycopg.connect(fresh_db_url) as c:
        assert c.execute("SELECT count(*) FROM purchases").fetchone()[0] == 0
    assert list(tmp_path.iterdir()) == []
