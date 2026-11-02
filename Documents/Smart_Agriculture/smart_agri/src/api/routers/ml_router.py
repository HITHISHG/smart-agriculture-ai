"""
src/api/routers/ml_router.py
────────────────────────────────────────────────────────────────
POST /api/v1/predict/ml
  – Accept farm sensor features
  – Return predicted yield, SHAP top-5, confidence interval
  – Store result in ml_predictions table
"""

from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from loguru import logger

from src.db import SessionLocal, MLPrediction, get_session
from sqlalchemy.orm import Session

router = APIRouter()


# ── Request / Response schemas ────────────────────────────────

class MLPredictRequest(BaseModel):
    farm_id:    int     = Field(1,   description="Farm identifier")
    crop_type:  str     = Field("Rice", description="Crop name")
    soil_type:  str     = Field("Loamy")
    temperature:float   = Field(29.0,  ge=-10, le=55)
    humidity:   float   = Field(70.0,  ge=0,   le=100)
    rainfall:   float   = Field(5.0,   ge=0)
    soil_pH:    float   = Field(6.5,   ge=3.0, le=10.0)
    soil_N:     float   = Field(150.0, ge=0)
    soil_P:     float   = Field(30.0,  ge=0)
    soil_K:     float   = Field(200.0, ge=0)
    growing_degree_days:   Optional[float] = Field(None)
    drought_stress_index:  Optional[float] = Field(None, ge=0, le=1)
    pest_pressure:         Optional[float] = Field(None, ge=0, le=1)
    nutrient_score:        Optional[float] = Field(None, ge=0, le=1)
    model_name: str     = Field("best", description="rf | xgb | lgbm | best")

    model_config = {"json_schema_extra": {"example": {
        "farm_id": 1, "crop_type": "Rice", "soil_type": "Loamy",
        "temperature": 29.5, "humidity": 72.0, "rainfall": 6.5,
        "soil_pH": 6.4, "soil_N": 150.0, "soil_P": 32.0, "soil_K": 210.0,
        "model_name": "best"
    }}}


class MLPredictResponse(BaseModel):
    farm_id:          int
    crop_type:        str
    model_used:       str
    predicted_yield:  float
    unit:             str  = "kg/ha"
    confidence_interval: List[float]
    shap_top5:        Dict[str, float]
    stored_id:        Optional[int] = None
    timestamp:        str


# ── Route ─────────────────────────────────────────────────────

@router.post("/ml", response_model=MLPredictResponse)
async def predict_ml(
    req:     MLPredictRequest,
    session: Session = Depends(get_session),
) -> MLPredictResponse:
    """
    Predict crop yield using the best trained ML model.
    Falls back to rule-based estimate if model files are missing.
    """
    features = req.model_dump(exclude={"model_name"})

    try:
        from src.ml_models.predict_ml import predict_single
        result = predict_single(features, model_name=req.model_name)
        predicted = result["predicted_yield"]
        model_used = result["model"]
        shap_top5  = result["shap_top5"]
        ci         = result["confidence_interval"]

    except FileNotFoundError:
        logger.warning("ML model not found – using rule-based fallback.")
        predicted  = _rule_based_yield(features)
        model_used = "rule-based-fallback"
        shap_top5  = {}
        ci         = [predicted * 0.85, predicted * 1.15]

    except Exception as exc:
        logger.error(f"ML prediction error: {exc}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")

    # ── Persist ───────────────────────────────────────────────
    record = MLPrediction(
        farm_id         = req.farm_id,
        crop_type       = req.crop_type,
        model_name      = model_used,
        predicted_yield = predicted,
        confidence_low  = ci[0],
        confidence_high = ci[1],
    )
    record.set_shap(shap_top5)
    try:
        session.add(record)
        session.commit()
        session.refresh(record)
        stored_id = record.id
    except Exception as db_exc:
        logger.warning(f"DB write failed: {db_exc}")
        session.rollback()
        stored_id = None

    return MLPredictResponse(
        farm_id           = req.farm_id,
        crop_type         = req.crop_type,
        model_used        = model_used,
        predicted_yield   = predicted,
        confidence_interval = ci,
        shap_top5         = shap_top5,
        stored_id         = stored_id,
        timestamp         = datetime.utcnow().isoformat(),
    )


# ── Fallback helper ───────────────────────────────────────────

def _rule_based_yield(f: dict) -> float:
    """
    Simple agronomic formula as fallback when no model is available.
    Based on FAO Penman-Monteith simplified heuristic.
    """
    base_yields = {
        "Rice": 3500, "Wheat": 3000, "Maize": 5000,
        "Sugarcane": 60000, "Cotton": 1800, "Soybean": 2500,
        "Tomato": 30000, "Potato": 25000, "Barley": 2800, "Millet": 2000,
    }
    base    = base_yields.get(f.get("crop_type", "Rice"), 3000)
    n_score = min(f.get("soil_N", 150) / 200, 1.0)
    d_score = 1.0 - 0.5 * f.get("drought_stress_index", 0.2)
    p_score = 1.0 - 0.4 * f.get("pest_pressure", 0.1)
    return round(base * n_score * d_score * p_score, 2)
