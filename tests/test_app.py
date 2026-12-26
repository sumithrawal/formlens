"""The API app: health, its name, and only the routes BatchWatch serves (no database needed)."""
from fastapi.testclient import TestClient

from app.main import app


def test_health():
    assert TestClient(app).get("/health").json() == {"status": "ok"}


def test_title_and_version():
    assert (app.title, app.version) == ("BatchWatch", "1.1.0")


def test_only_the_batchwatch_routes_are_served():
    assert set(app.openapi()["paths"]) == {"/health", "/purchases", "/purchases/{purchase_id}", "/matches",
                                           "/matches/{match_id}", "/matches/{match_id}/crop",
                                           "/matches/{match_id}/decision"}
