"""Stage A template memory. No network and no model downloads: tiny fake embeddings
(a few non-zero numbers padded to 512 / 384) stand in for CLIP and MiniLM."""
import math

import psycopg
import pytest

from app.cascade.template_memory import (DIMS, LookupResult, TemplateMemory, ZoneThresholds, jaccard,
                                         label_set, load_template_config, lookup_vector, store_template,
                                         to_pgvector, zone_for)
from scripts.run_template_eval import Form, Query, metrics, pick_thresholds, true_matches

T = ZoneThresholds(reuse=0.1, partial=0.3)


def vec(kind, *head):
    """A fake embedding: the given leading numbers, zeros after."""
    return list(head) + [0.0] * (DIMS[kind] - len(head))


def at_angle(kind, degrees):
    """Unit vector at an angle from (1, 0): cosine distance = 1 - cos(angle)."""
    r = math.radians(degrees)
    return vec(kind, math.cos(r), math.sin(r))


# ---------- zones ----------

@pytest.mark.parametrize("d, zone", [(0.0, "reuse"), (0.1, "reuse"), (0.1001, "partial"),
                                     (0.3, "partial"), (0.31, "cold"), (2.0, "cold"), (None, "cold")])
def test_zone_for(d, zone):
    assert zone_for(d, T) == zone


@pytest.mark.parametrize("reuse, partial", [(0.4, 0.3), (-0.1, 0.2), (0.1, 2.5)])
def test_zone_thresholds_must_be_ordered_and_in_range(reuse, partial):
    with pytest.raises(ValueError):
        ZoneThresholds(reuse, partial)


# ---------- ground truth ----------

def test_label_set_normalises_labels():
    assert label_set(["Date:", "DATE", " To: ", "", "   "]) == frozenset({"date", "to"})


def test_jaccard():
    a, b = frozenset("abcd"), frozenset("abce")
    assert jaccard(a, b) == pytest.approx(3 / 5)
    assert jaccard(a, a) == 1.0
    assert jaccard(frozenset(), frozenset()) == 0.0


def form(stem, *labels):
    return Form("train", stem, label_set(labels), list(labels))


def test_true_matches_use_the_jaccard_threshold_and_skip_self():
    q = form("q", "a", "b", "c", "d", "e")
    memory = [q,
              form("same", "a", "b", "c", "d", "e"),          # J = 1.0
              form("close", "a", "b", "c", "d", "e", "f"),    # J = 5/6 = 0.83
              form("edge", "a", "b", "c", "d"),               # J = 4/5 = 0.80 (counts)
              form("far", "a", "b", "c", "x", "y")]           # J = 3/7
    assert true_matches(q, memory, 0.8) == {"same", "close", "edge"}
    assert true_matches(q, memory, 0.9) == {"same"}


# ---------- metrics and threshold choice ----------

def q(stem, ranked, true=()):
    return Query(stem, ranked, frozenset(true))


def test_metrics():
    qs = [q("a", [("A", 0.05), ("x", 0.4)], {"A"}),          # reuse, correct, rank 1
          q("b", [("x", 0.08), ("B", 0.2)], {"B"}),          # reuse, WRONG, rank 2
          q("c", [("x", 0.2), ("y", 0.3), ("z", 0.4), ("C", 0.5)], {"C"}),   # partial, rank 4 (miss @3)
          q("d", [("x", 0.9)])]                               # cold, no true match anywhere
    m = metrics(qs, T)
    assert m["queries"] == 4 and m["queries_with_true_match"] == 3
    assert m["hit_rate_at_3"] == pytest.approx(2 / 3)
    assert m["mrr"] == pytest.approx((1 + 1 / 2 + 1 / 4) / 3)
    assert (m["pct_reuse"], m["pct_partial"], m["pct_cold"]) == (0.5, 0.25, 0.25)
    assert (m["reuse_decisions"], m["correct_reuses"], m["reuse_precision"]) == (2, 1, 0.5)


def test_metrics_without_any_true_match_are_none_not_zero():
    m = metrics([q("a", [("x", 0.5)])], T)
    assert m["hit_rate_at_3"] is None and m["mrr"] is None and m["reuse_precision"] is None


def test_pick_thresholds_takes_the_largest_distance_that_keeps_precision():
    qs = [q("a", [("A", 0.02)], {"A"}), q("b", [("B", 0.05)], {"B"}),
          q("c", [("x", 0.07), ("C", 0.1)], {"C"}),      # first wrong best match: 2/3 < 0.95
          q("d", [("x", 0.5)])]
    t, why = pick_thresholds(qs, min_precision=0.95, min_hit_rate=0.5)
    assert t.reuse == 0.05                              # 2/2 correct up to 0.05, 2/3 at 0.07
    assert t.partial == 0.5                             # hits: 1/1, 2/2, 3/3, 3/4 = 0.75 >= 0.5
    assert "2/2" in why["reuse"]


def test_pick_thresholds_never_reuses_when_nothing_qualifies():
    qs = [q("a", [("x", 0.01)], {"A"}), q("b", [("y", 0.02)], {"B"})]
    t, _ = pick_thresholds(qs, 0.95, 0.5)
    assert t.reuse == 0.0 and t.partial == 0.0
    assert zone_for(0.01, t) == "cold"


# ---------- config ----------

def test_shipped_config_loads():
    cfg = load_template_config()
    assert cfg.embedding in ("image", "text") and cfg.top_k == 3 and cfg.jaccard_match == 0.8
    assert set(cfg.zones) == {"image", "text"}


def test_bad_config_is_refused(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("template_memory:\n  embedding: audio\n  jaccard_match: 0.8\n"
                 "  reuse_min_precision: 0.95\n  partial_min_hit_rate: 0.5\n")
    with pytest.raises(ValueError, match="embedding"):
        load_template_config(p)


def test_vector_length_is_checked():
    with pytest.raises(ValueError, match="512"):
        to_pgvector([1.0, 0.0], "image")


# ---------- database: lookup ----------

def add(conn, name, image_deg=None, text_deg=None, status="confirmed"):
    tid = store_template(conn, name, ["Date:", "Name:"],
                         image_embedding=at_angle("image", image_deg) if image_deg is not None else None,
                         text_embedding=at_angle("text", text_deg) if text_deg is not None else None,
                         dataset="test")
    if status != "confirmed":
        conn.execute("UPDATE form_templates SET status = %s, image_embedding = NULL, "
                     "text_embedding = NULL WHERE id = %s", (status, tid))
    return tid


def test_lookup_returns_top_3_ordered_by_cosine_distance(conn):
    for name, deg in [("t40", 40), ("t5", 5), ("t80", 80), ("t20", 20), ("t60", 60)]:
        add(conn, name, image_deg=deg)
    r = lookup_vector(conn, "image", at_angle("image", 0), T, k=3)
    assert [m.name for m in r.matches] == ["t5", "t20", "t40"]
    assert [m.distance for m in r.matches] == sorted(m.distance for m in r.matches)
    assert r.matches[0].distance == pytest.approx(1 - math.cos(math.radians(5)), abs=1e-5)
    assert r.zone == "reuse"                            # 1 - cos 5° = 0.004


def test_zone_follows_the_best_distance(conn):
    add(conn, "t30", image_deg=30)                       # 1 - cos 30° = 0.134 -> partial
    assert lookup_vector(conn, "image", at_angle("image", 0), T).zone == "partial"
    assert lookup_vector(conn, "image", at_angle("image", 120), T).zone == "cold"


def test_only_confirmed_templates_match(conn):
    add(conn, "draft", image_deg=0, status="draft")
    add(conn, "rejected", image_deg=0, status="rejected")
    keep = add(conn, "confirmed", image_deg=50)
    r = lookup_vector(conn, "image", at_angle("image", 0), T)
    assert [m.template_id for m in r.matches] == [keep]


def test_embeddings_on_an_unconfirmed_template_are_refused(conn):
    tid = add(conn, "t", image_deg=0)
    with pytest.raises(psycopg.errors.CheckViolation):
        conn.execute("UPDATE form_templates SET status = 'superseded' WHERE id = %s", (tid,))


def test_empty_memory_is_a_cold_start(conn):
    conn.execute("UPDATE form_templates SET image_embedding = NULL, text_embedding = NULL")
    r = lookup_vector(conn, "image", at_angle("image", 0), T)
    assert r.matches == [] and r.best is None and r.zone == "cold"


def test_exclude_leaves_a_template_out(conn):
    a = add(conn, "a", image_deg=0)
    add(conn, "b", image_deg=45)
    r = lookup_vector(conn, "image", at_angle("image", 0), T, exclude=[a])
    assert [m.name for m in r.matches] == ["b"]


def test_text_and_image_embeddings_are_searched_separately(conn):
    add(conn, "image_close", image_deg=0, text_deg=90)
    add(conn, "text_close", image_deg=90, text_deg=0)
    assert lookup_vector(conn, "image", at_angle("image", 0), T).best.name == "image_close"
    assert lookup_vector(conn, "text", at_angle("text", 0), T).best.name == "text_close"


def test_storing_again_refreshes_instead_of_duplicating(conn):
    a = add(conn, "same", image_deg=0)
    b = add(conn, "same", image_deg=60)
    assert a == b
    assert conn.execute("SELECT count(*) FROM form_templates WHERE name = 'same'").fetchone()[0] == 1


class FakeEmbedder:
    def __init__(self):
        self.calls = []

    def image(self, png):
        self.calls.append("image")
        return at_angle("image", 0)

    def text(self, text):
        self.calls.append(("text", text))
        return at_angle("text", 0)


def test_template_memory_lookup_uses_the_configured_embedding(conn):
    add(conn, "a", image_deg=10, text_deg=70)
    cfg = load_template_config()
    fake = FakeEmbedder()
    r = TemplateMemory(conn, fake, cfg, kind="text").lookup(b"png", text="Date: Name:")
    assert isinstance(r, LookupResult) and r.kind == "text" and fake.calls == [("text", "Date: Name:")]
    r = TemplateMemory(conn, fake, cfg, kind="image").lookup(b"png")
    assert r.kind == "image" and fake.calls[-1] == "image"
