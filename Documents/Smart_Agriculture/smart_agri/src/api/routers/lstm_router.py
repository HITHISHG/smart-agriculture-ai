"""
src/api/routers/lstm_router.py
────────────────────────────────────────────────────────────────
POST /api/v1/predict/lstm
  – Accept 90-day weather time-series
  – Return predicted yield from LSTM+Attention model
"""

from __future__ import annotations

from datetime import datetime
from typing import List, Optional

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from loguru import logger

router = APIRouter()

WEATHER_FEATURES = ["t_min", "t_max", "t_mean", "humidity",
                    "rainfall", "solar_rad", "wind_speed", "gdd"]
SEQ_LEN = 90


# ── Schemas ───────────────────────────────────────────────────

class DayWeather(BaseModel):
    t_min:      float = Field(..., description="Min temperature °C")
    t_max:      float = Field(..., description="Max temperature °C")
    t_mean:     float = Field(..., description="Mean temperature °C")
    humidity:   float = Field(..., ge=0, le=100)
    rainfall:   float = Field(..., ge=0)
    solar_rad:  float = Field(..., ge=0)
    wind_speed: float = Field(..., ge=0)
    gdd:        float = Field(..., ge=0)


class LSTMPredictRequest(BaseModel):
    farm_id:  int               = Field(1)
    sequence: List[DayWeather]  = Field(
        ...,
        min_length=SEQ_LEN,
        max_length=SEQ_LEN,
        description=f"Exactly {SEQ_LEN} days of weather data"
    )


class LSTMPredictResponse(BaseModel):
    farm_id:         int
    predicted_yield: float
    unit:            str  = "kg/ha"
    model:           str  = "LSTM+Attention"
    sequence_length: int
    timestamp:       str


# ── Route ─────────────────────────────────────────────────────

@router.post("/lstm", response_model=LSTMPredictResponse)
async def predict_lstm(req: LSTMPredictRequest) -> LSTMPredictResponse:
    """
    Predict crop yield from a 90-day weather sequence using
    the trained Bidirectional LSTM + Multi-Head Attention model.
    """
    # Convert pydantic list → numpy array
    seq = np.array(
        [[getattr(d, f) for f in WEATHER_FEATURES] for d in req.sequence],
        dtype=np.float32,
    )  # shape: (90, 8)

    try:
        from src.dl_models.lstm_attention import predict_lstm as lstm_pred
        predicted = lstm_pred(sequence=seq, scaler=None)

    except FileNotFoundError:
        logger.warning("LSTM model not found – returning heuristic estimate.")
        predicted = _heuristic_yield_from_sequence(seq)

    except Exception as exc:
        logger.error(f"LSTM prediction error: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))

    return LSTMPredictResponse(
        farm_id         = req.farm_id,
        predicted_yield = round(float(predicted), 2),
        sequence_length = len(req.sequence),
        timestamp       = datetime.utcnow().isoformat(),
    )


def _heuristic_yield_from_sequence(seq: np.ndarray) -> float:
    """Simple mean-based heuristic fallback."""
    mean_temp   = float(seq[:, 2].mean())
    mean_rain   = float(seq[:, 4].mean())
    total_gdd   = float(seq[:, 7].sum())
    base = 3000.0
    t_factor = 1.0 - abs(mean_temp - 26) * 0.02
    r_factor = min(mean_rain / 5.0, 1.2)
    return round(base * t_factor * r_factor * (total_gdd / 1200), 2)
