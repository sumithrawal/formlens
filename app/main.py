"""BatchWatch API: /purchases, /matches, /health; the FormLens cascade review API /documents (app/review.py).

The original FormLens form flow (POST /templates/scan, /templates/{id}/decision, /forms/{id}/submissions)
was removed in v1.1.0: BatchWatch never used it (CHANGELOG.md).
"""
from __future__ import annotations

from fastapi import FastAPI

from .matching.api import router as matches_router
from .purchases.api import router as purchases_router
from .review import router as review_router

app = FastAPI(title="FormLens", version="0.1.0")
app.include_router(review_router)   # cascade: /documents (app/review.py)
app.include_router(purchases_router)   # BatchWatch: /purchases (app/purchases/api.py)
app.include_router(matches_router)   # BatchWatch: /matches (app/matching/api.py)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
