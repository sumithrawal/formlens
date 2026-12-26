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
    assert out == [{"photo": "carton/strip_pan40_01_a.jpg", "input_type": "carton", "group": "strip_pan40_01", "items": []}]
    assert (root / "groups.csv").exists()
