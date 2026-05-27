"""
FastAPI inference service for СберАвтоподписка conversion prediction.

Start with:
    uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload

POST /predict  →  { "probability": 0.34, "prediction": 0 }
GET  /health   →  { "status": "ok" }
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional

from src.model import load_model, predict_proba

app = FastAPI(
    title="СберАвтоподписка — Conversion Predictor",
    description="Predicts probability of a target action during a website session.",
    version="1.0.0",
)

# Load model once at startup
_model, _feature_cols = None, None


@app.on_event("startup")
def _load():
    global _model, _feature_cols
    _model, _feature_cols = load_model()
    print("Model loaded successfully.")


# ── Input schema ──────────────────────────────────────────────────────────────

class SessionInput(BaseModel):
    # Session / UTM fields
    visit_number:   int   = Field(1, ge=1,  description="Visit number for this client")
    utm_source:     str   = Field("(unknown)")
    utm_medium:     str   = Field("(unknown)")
    device_category: str  = Field("desktop", description="mobile / desktop / tablet")
    device_browser: str   = Field("Chrome")
    geo_city:       str   = Field("(unknown)")

    # Temporal
    hour:           Optional[int] = Field(None, ge=0, le=23)
    day_of_week:    Optional[int] = Field(None, ge=0, le=6)

    # Hit-level aggregates (can be omitted — defaults to 0)
    hit_count:      int   = Field(1, ge=1)
    unique_pages:   int   = Field(1, ge=1)
    session_duration_s: float = Field(0.0, ge=0)


# ── Response schema ───────────────────────────────────────────────────────────

class PredictionOutput(BaseModel):
    probability: float = Field(..., description="P(target action) ∈ [0, 1]")
    prediction:  int   = Field(..., description="1 = likely to convert, 0 = unlikely")
    threshold:   float = 0.5


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _model is not None}


@app.post("/predict", response_model=PredictionOutput)
def predict(session: SessionInput):
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    ORGANIC_MEDIUMS = {"organic", "referral", "(none)"}

    # Build the same features as features.py
    session_dict = {
        "visit_number":          session.visit_number,
        "utm_source":            session.utm_source,
        "utm_medium":            session.utm_medium,
        "device_category":       session.device_category,
        "device_browser":        session.device_browser,
        "geo_city":              session.geo_city,
        "hour":                  session.hour,
        "day_of_week":           session.day_of_week,
        "is_weekend":            int((session.day_of_week or 0) >= 5),
        "is_organic":            int(session.utm_medium.lower() in ORGANIC_MEDIUMS),
        "is_paid":               int(session.utm_medium.lower() not in ORGANIC_MEDIUMS),
        "is_moscow":             int(session.geo_city.lower() == "moscow"),
        "is_russia":             0,   # unknown from API input
        "is_mobile":             int(session.device_category.lower() == "mobile"),
        "is_desktop":            int(session.device_category.lower() == "desktop"),
        "is_tablet":             int(session.device_category.lower() == "tablet"),
        "is_android":            0,
        "is_ios":                0,
        "is_returning":          int(session.visit_number > 1),
        "hit_count":             session.hit_count,
        "unique_pages":          session.unique_pages,
        "session_duration_s":    session.session_duration_s,
        "log_hit_count":         np.log1p(session.hit_count),
        "log_duration":          np.log1p(session.session_duration_s),
        "log_unique_pages":      np.log1p(session.unique_pages),
    }

    prob = predict_proba(_model, _feature_cols, session_dict)
    return PredictionOutput(
        probability=round(prob, 4),
        prediction=int(prob >= 0.5),
    )
