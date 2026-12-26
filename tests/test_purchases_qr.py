"""QR first: payload shapes, decoding generated codes, and a URL that is never fetched. Synthetic only."""
import socket

import cv2
import pytest

from app.alerts import normalise as n
from app.purchases import pipeline, qr
from scripts.synth_purchases import qr_image

H2 = ("UPIC: 8901234567\nGeneric Name: Examplol Tablets IP\nBrand Name: Examfine 5\n"
      "Manufacturer: Sample Pharma Pvt Ltd, Baddi\nBatch No: EX24A17\nMfg Date: 03/2025\n"
      "Exp Date: 02/2027\nMfg Lic No: HP/25/0001")


def test_key_value_payload_has_all_schedule_h2_fields():
    r = qr.parse_payload(H2)
    assert r.kind == "fields"
    assert r.fields == {"upic": "8901234567", "product": "Examplol Tablets IP", "brand": "Examfine 5",
                        "manufacturer": "Sample Pharma Pvt Ltd, Baddi", "batch": "EX24A17", "mfg": "03/2025",
                        "exp": "02/2027", "licence": "HP/25/0001"}


@pytest.mark.parametrize("payload", ["(01)08901234567890(17)270531(10)AB1234(21)S99",
                                     "010890123456789017270531" "10AB1234\x1d21S99"])
def test_gs1_payloads_bracketed_and_raw(payload):
    r = qr.parse_payload(payload)
    assert r.kind == "fields"
    assert r.fields["gtin"] == "08901234567890" and r.fields["batch"] == "AB1234" and r.fields["serial"] == "S99"
    assert n.parse_gs1_date(r.fields["exp"]).value.isoformat() == "2027-05-31"


def test_gs1_day_00_means_the_month():
    assert n.parse_gs1_date("270500").value.isoformat() == "2027-05-01"
    assert n.parse_gs1_date("271399").value is None


def test_json_payload_and_one_stray_pair_is_not_fields():
    assert qr.parse_payload('{"batch_no": "X1", "expiry": "05/27"}').fields == {"batch": "X1", "exp": "05/27"}
    assert qr.parse_payload("Note: keep cool").kind == "text"


def test_url_payload():
    r = qr.parse_payload("https://verify.example.invalid/p?id=1")
    assert r.kind == "url" and r.url == "https://verify.example.invalid/p?id=1" and r.fields == {}


def test_decode_generated_qr_with_fields_and_with_url():
    got = qr.decode(qr_image(H2))
    assert len(got) == 1 and got[0].kind == "fields" and got[0].fields["batch"] == "EX24A17"
    got = qr.decode(qr_image("https://verify.example.invalid/x"))
    assert got[0].kind == "url" and got[0].decoder == "opencv"


def test_pyzbar_fallback_when_opencv_finds_nothing(monkeypatch):
    if qr._pyzbar is None:
        pytest.skip("libzbar not installed")

    class Blind:
        def detectAndDecodeMulti(self, img):
            return False, (), None, None

        def detectAndDecode(self, img):
            return "", None, None
    monkeypatch.setattr(qr.cv2, "QRCodeDetector", Blind)
    got = qr.decode(qr_image("https://verify.example.invalid/y"))
    assert got and got[0].decoder == "pyzbar" and got[0].kind == "url"


def _carton_with(payload: str) -> bytes:
    import random

    from scripts.synth_purchases import label_panel
    it = {"product": "Examplol 500 Tablets", "batch": "EXL-12345", "exp_full": "03/2028", "mrp": 120.5}
    img = label_panel(it, "04/2026", foil=False, rng=random.Random(1), qr=payload)
    return cv2.imencode(".png", img)[1].tobytes()


def test_url_in_qr_is_stored_never_fetched_and_ocr_continues(monkeypatch):
    def no_network(*a, **k):
        raise AssertionError("network used")
    monkeypatch.setattr(socket, "socket", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)
    res = pipeline.read_upload(_carton_with("https://verify.example.invalid/p/EXL12345"), "carton",
                               pipeline.load_purchase_config())
    row = res.rows[0]
    assert row["qr_url"] == "https://verify.example.invalid/p/EXL12345"
    assert row["read_path"] == "ocr" and row["batch_norm"] == "EXL12345"      # read from the label, not the URL
    assert res.steps[0] == "qr: url (opencv)"


def test_qr_fields_win_and_set_read_path():
    payload = H2.replace("EX24A17", "EXL-12345")
    res = pipeline.read_upload(_carton_with(payload), "carton", pipeline.load_purchase_config())
    row = res.rows[0]
    assert row["read_path"] == "qr" and row["batch_norm"] == "EXL12345"
    assert row["field_confidence"]["batch"]["path"] == "qr"
    assert row["exp_date"].isoformat() == "2027-02-01"          # the QR's expiry beats the printed one
    assert row["mrp"] == pytest.approx(120.5)                    # the QR has no MRP: OCR fills it


def test_no_http_client_in_purchases_code():
    import pathlib
    src = " ".join(p.read_text() for p in pathlib.Path("app/purchases").glob("*.py"))
    for mod in ("httpx", "requests", "urllib.request", "aiohttp"):
        assert f"import {mod}" not in src and f"from {mod}" not in src
