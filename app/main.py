"""BatchWatch API: POST /purchases, GET /purchases/{id}, /matches (review queue and decisions), GET /health.

Removed in v1.1.0 (BatchWatch never used them; CHANGELOG.md): the original FormLens form flow
(/templates/scan, /templates/{id}/decision, /forms/{id}/submissions) and the cascade review API (/documents).
The FormLens cascade itself stays: BatchWatch reads purchases with it, and the FUNSD benchmark measures it.
"""
from __future__ import annotations

from fastapi import FastAPI

from .matching.api import router as matches_router
from .purchases.api import router as purchases_router

app = FastAPI(title="BatchWatch", version="1.1.0")
app.include_router(purchases_router)   # /purchases (app/purchases/api.py)
app.include_router(matches_router)     # /matches (app/matching/api.py)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
