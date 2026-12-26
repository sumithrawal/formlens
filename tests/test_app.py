"""The API app: health, and only the routes BatchWatch serves (no database needed)."""
from fastapi.testclient import TestClient

from app.main import app


def test_health():
    assert TestClient(app).get("/health").json() == {"status": "ok"}


def test_the_removed_form_flow_is_gone():
    paths = set(app.openapi()["paths"])
    assert {"/health", "/purchases", "/matches", "/matches/{match_id}/decision"} <= paths
    assert not {p for p in paths if p.startswith(("/templates", "/forms"))}
