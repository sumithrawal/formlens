"""The real-photo folder layout and groups.csv, on empty files in a temp folder (no real photos)."""
import csv

import pytest

from app.purchases import photos as ph
from scripts.run_purchase_eval import real_labels


@pytest.fixture
def root(tmp_path):
    for rel in ["bill/bill_apollo_01_a.jpg", "bill/bill_apollo_01_b.jpg", "strip/strip_dolo_650_02_a.jpg",
                "carton/strip_pan40_01_a.jpg", "pdf/pdf_medplus_01_a.pdf", "other/other_receipt_01_a.jpg",
                "strip/IMG_2041.jpg", "loose.jpg", "strip/notes.txt"]:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes(b"")
    return tmp_path


def test_discover_types_from_folders_and_skips(root):
    found, loose = ph.discover(root)
    by = {p.photo: p for p in found}
    assert set(by) == {"bill/bill_apollo_01_a.jpg", "bill/bill_apollo_01_b.jpg", "strip/strip_dolo_650_02_a.jpg",
                       "carton/strip_pan40_01_a.jpg", "pdf/pdf_medplus_01_a.pdf", "strip/IMG_2041.jpg"}
    assert loose == ["loose.jpg"]
    assert by["pdf/pdf_medplus_01_a.pdf"].input_type == "pdf_invoice"
    assert by["bill/bill_apollo_01_a.jpg"].group == by["bill/bill_apollo_01_b.jpg"].group == "bill_apollo_01"
    d = by["strip/strip_dolo_650_02_a.jpg"]
    assert (d.item, d.nn, d.shot, d.group) == ("dolo_650", "02", "a", "strip_dolo_650_02")
    assert by["carton/strip_pan40_01_a.jpg"].input_type == "carton" and "folder wins" in by["carton/strip_pan40_01_a.jpg"].warning
    assert by["strip/IMG_2041.jpg"].group == "IMG_2041" and by["strip/IMG_2041.jpg"].warning


def test_groups_csv_includes_other(root):
    out = ph.write_groups(root)
    rows = list(csv.DictReader(out.open()))
    assert out == root / "groups.csv" and len(rows) == 7
    assert {"photo": "other/other_receipt_01_a.jpg", "input_type": "other", "group": "other_receipt_01"}.items() \
        <= next(r for r in rows if r["photo"].startswith("other/")).items()


def test_eval_takes_type_from_folder_and_drops_unknown(root):
    labels = [{"photo": "carton/strip_pan40_01_a.jpg", "input_type": "strip", "items": []},
              {"photo": "other/other_receipt_01_a.jpg", "input_type": "bill", "items": []},
              {"photo": "Gemini.png", "input_type": "strip", "items": []}]
    out = real_labels(labels, root)
    assert out == [{"photo": "carton/strip_pan40_01_a.jpg", "input_type": "carton", "group": "strip_pan40_01", "items": [],
                    "source": ""}]
    assert (root / "groups.csv").exists()


def test_underscore_folders_are_never_read_and_manifest_gives_source(root):
    for rel in ["_original/WhatsApp Image.jpeg", "_unclear/strip_maybe_01_a.png", "_unclear/strip/strip_x_01_a.png"]:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(b"")
    (root / "manifest.csv").write_text("photo,original,tag,source,sha256\n"
                                       "strip/strip_dolo_650_02_a.jpg,WhatsApp Image.jpeg,real,whatsapp,x\n"
                                       "_unclear/strip_maybe_01_a.png,y.png,unclear,unknown,z\n")
    found, loose = ph.discover(root, include_other=True)
    assert not any(p.photo.startswith("_") for p in found) and not any(x.startswith("_") for x in loose)
    by = {p.photo: p for p in found}
    assert (by["strip/strip_dolo_650_02_a.jpg"].source, by["strip/strip_dolo_650_02_a.jpg"].tag) == ("whatsapp", "real")
    assert by["bill/bill_apollo_01_a.jpg"].source == ""


def test_purchase_rows_split_by_source():
    from scripts.run_purchase_eval import matrix_rows
    r = {"data_tag": "real", "scores": {"batch": [1]}, "cost_inr": 0.0, "latency_ms": 100}
    rows = matrix_rows([{**r, "input_type": "strip", "source": "whatsapp"}, {**r, "input_type": "strip", "source": ""}],
                       "real")
    assert [x.bw_row for x in rows] == ["purchase reading: strip", "purchase reading: strip · whatsapp"]
    assert rows[1].rates["batch_accuracy"].n == 1
