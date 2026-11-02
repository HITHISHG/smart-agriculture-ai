"""
src/api/routers/dl_router.py
────────────────────────────────────────────────────────────────
POST /predict/lstm   – 90-day weather sequence → yield
POST /predict/cnn    – image upload → healthy/stressed/pest
"""

from __future__ import annotations

import io
import tempfile
from pathlib import Path
from typing import List, Optional

import numpy as np
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from pydantic import BaseModel, Field
from loguru import logger
from sqlalchemy.orm import Session

from src.db import CNNPrediction, get_session

router = APIRouter()


# ── LSTM schemas ──────────────────────────────────────────────

class LSTMPredictRequest(BaseModel):
    """
    weather_sequence: 90 rows × 10 features
    [t_min, t_max, t_mean, humidity, rainfall, solar_rad,
     wind_speed, gdd, sin_doy, cos_doy]
    """
    farm_id:          int            = 1
    weather_sequence: List[List[float]] = Field(
        ..., description="90×10 weather feature matrix"
    )


class LSTMPredictResponse(BaseModel):
    farm_id:         int
    predicted_yield: float
    model:           str = "BiLSTM+Attention"


@router.post("/lstm", response_model=LSTMPredictResponse)
async def predict_lstm(request: LSTMPredictRequest):
    seq = np.array(request.weather_sequence, dtype=np.float32)
    if seq.shape != (90, 10):
        raise HTTPException(
            status_code=422,
            detail=f"Expected shape (90, 10), got {seq.shape}",
        )
    try:
        from src.dl_models.lstm_attention import predict_sequence
        pred = predict_sequence(seq)
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return LSTMPredictResponse(farm_id=request.farm_id, predicted_yield=round(pred, 2))


# ── CNN schemas ───────────────────────────────────────────────

class CNNPredictResponse(BaseModel):
    predicted_class: str
    confidence:      float
    prob_healthy:    float
    prob_stressed:   float
    prob_pest:       float
    saved_id:        Optional[int] = None


@router.post("/cnn", response_model=CNNPredictResponse)
async def predict_cnn(
    file: UploadFile = File(..., description="Crop leaf image (JPG/PNG)"),
    farm_id: int = 1,
    db: Session = Depends(get_session),
):
    # Validate content type
    if file.content_type not in {"image/jpeg", "image/png", "image/jpg"}:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported media type: {file.content_type}",
        )

    contents = await file.read()
    # Write to temp file (torchvision requires a path or PIL image)
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        tmp.write(contents)
        tmp_path = Path(tmp.name)

    try:
        from src.dl_models.cnn_transfer import predict_image
        result = predict_image(tmp_path)
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.error(f"CNN inference failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        tmp_path.unlink(missing_ok=True)

    # Persist
    record = CNNPrediction(
        farm_id=farm_id,
        image_filename=file.filename or "upload.jpg",
        predicted_class=result["predicted_class"],
        confidence=result["confidence"],
        prob_healthy=result["prob_healthy"],
        prob_stressed=result["prob_stressed"],
        prob_pest=result["prob_pest"],
    )
    db.add(record)
    db.commit()
    db.refresh(record)

    return CNNPredictResponse(**result, saved_id=record.id)
